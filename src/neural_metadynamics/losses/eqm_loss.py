"""Equilibrium Matching (EqM, 2510.02300) & Energy Minimization Search (EMS, 2612.07853) losses.

Uses single shared `encode_scene()` per batch and combines auxiliary forwards into one call.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from neural_metadynamics.model.energy_transformer import EnergyTransformer


@dataclass(frozen=True, slots=True)
class EqMLossConfig:
    """Nested Constrained EqM + EMS-contrastive + boundary-margin loss weights."""

    eqm_scale: float = 0.65
    contrastive_weight: float = 0.15
    contrastive_temperature: float = 1.0
    margin_weight: float = 0.20
    margin: float = 1.75
    traj_anchor_weight: float = 1.5


@dataclass(frozen=True, slots=True)
class EqMLossOutput:
    total: Tensor
    eqm: Tensor
    contrastive: Tensor
    margin: Tensor
    pos_energy: Tensor
    neg_energy: Tensor
    neg_ranked_higher: Tensor


def compute_eqm_ems_loss(
    model: EnergyTransformer,
    obstacles: Tensor,
    obstacle_mask: Tensor,
    clean_z: Tensor,
    negative_z: Tensor | None = None,
    *,
    neg_valid_mask: Tensor | None = None,
    cfg: EqMLossConfig | None = None,
    eps: Tensor | None = None,
    gamma: Tensor | None = None,
    create_graph: bool = True,
) -> EqMLossOutput:
    """Compute exact Equilibrium Matching + shared-corruption Contrastive + clean-margin loss.

    Reversed-gamma orientation (equivalent to EqM 2510.02300 via gamma <-> 1 - gamma):
      gamma = 0 -> clean valid trajectory z*, gamma = 1 -> standard Gaussian noise eps.
      Target gradient: grad_z E_theta(x, z_gamma) -> eqm_scale * gamma * (eps - z*).
    """
    cfg = cfg or EqMLossConfig()
    with torch.autocast(device_type=clean_z.device.type, enabled=False):
        target_dtype = model.energy_head.weight.dtype
        clean_f = clean_z.to(dtype=target_dtype)
        obs_f = obstacles.to(dtype=target_dtype)
        bsz = clean_f.shape[0]
        if eps is None:
            eps = torch.randn_like(clean_f)
        if gamma is None:
            gamma = torch.rand((bsz, 1, 1), device=clean_f.device, dtype=target_dtype)

        # Encode scene obstacles & per-block K/V ONCE (graph stays attached during training!)
        ctx = model.encode_scene(obs_f, obstacle_mask)

        # Decoupled Constrained EqM: supervise smooth conformational flow on `e_traj` so EqM
        # never flattens the bounded learned contact wall `e_obs` inside narrow corridors!
        z_gamma = torch.lerp(clean_f, eps, gamma).detach().requires_grad_(True)
        e_traj_zg, e_obs_zg = model.energy_components_from_context(ctx, z_gamma.unsqueeze(1))
        e_traj_pos = e_traj_zg[:, 0]
        e_pos = e_traj_pos + e_obs_zg[:, 0]
        grad_z = torch.autograd.grad(e_traj_pos.sum(), z_gamma, create_graph=create_graph)[0]
        target = cfg.eqm_scale * gamma * (eps - clean_f)
        loss_eqm = (grad_z - target).square().mean()

        has_neg = negative_z is not None and negative_z.numel() > 0 and negative_z.shape[1] > 0

        zero = torch.zeros((), device=clean_f.device, dtype=target_dtype)
        loss_cl = zero
        loss_margin = zero
        pos_e_mean = e_pos.detach().mean()
        neg_e_mean = zero
        neg_rank_rate = zero

        need_cl = has_neg and cfg.contrastive_weight > 0.0
        need_mg = has_neg and cfg.margin_weight > 0.0

        if has_neg and (need_cl or need_mg):
            assert negative_z is not None
            neg_f = negative_z.to(dtype=target_dtype)
            j_neg = neg_f.shape[1]
            v_mask = (
                neg_valid_mask.to(device=clean_f.device, dtype=torch.bool)
                if neg_valid_mask is not None
                else torch.ones((bsz, j_neg), device=clean_f.device, dtype=torch.bool)
            )

            # Combine auxiliary candidate forwards into ONE batched context evaluation!
            aux_parts: list[Tensor] = []
            splits: list[int] = []
            if need_cl:
                z_gamma_neg = torch.lerp(neg_f, eps.unsqueeze(1), gamma.unsqueeze(1))
                aux_parts.append(z_gamma_neg)
                splits.append(j_neg)
            if need_mg:
                aux_parts.append(clean_f.unsqueeze(1))
                splits.append(1)
                aux_parts.append(neg_f)
                splits.append(j_neg)

            aux_all = torch.cat(aux_parts, dim=1)
            if create_graph:
                e_aux_traj, e_aux_obs = model.energy_components_from_context(ctx, aux_all)
            else:
                with torch.no_grad():
                    e_aux_traj, e_aux_obs = model.energy_components_from_context(ctx, aux_all)
            e_aux = e_aux_traj + e_aux_obs
            parts_out = e_aux.split(splits, dim=1)
            traj_parts_out = e_aux_traj.split(splits, dim=1)
            obs_parts_out = e_aux_obs.split(splits, dim=1)
            cursor = 0
            if need_cl:
                e_neg = parts_out[cursor]
                cursor += 1
                neg_logits = (-e_neg / cfg.contrastive_temperature).masked_fill(~v_mask, -1e9)
                pos_logit = (-e_pos / cfg.contrastive_temperature).unsqueeze(1)
                logits = torch.cat([pos_logit, neg_logits], dim=1)
                labels = torch.zeros(bsz, dtype=torch.long, device=clean_f.device)
                has_any_valid = v_mask.any(dim=1)
                valid_f = has_any_valid.to(dtype=target_dtype)
                per_row = F.cross_entropy(logits, labels, reduction="none")
                loss_cl = (per_row * valid_f).sum() / valid_f.sum().clamp(min=1.0)
                if not need_mg:
                    vm_f = v_mask.to(dtype=target_dtype)
                    denom = vm_f.sum().clamp(min=1.0)
                    neg_e_mean = (e_neg.detach() * vm_f).sum() / denom
                    neg_rank_rate = ((e_neg.detach() > e_pos.detach().unsqueeze(1)).to(dtype=target_dtype) * vm_f).sum() / denom
            if need_mg:
                e_clean = parts_out[cursor][:, 0]
                e_invalid = parts_out[cursor + 1]
                traj_clean = traj_parts_out[cursor][:, 0]
                obs_clean = obs_parts_out[cursor][:, 0]
                obs_invalid = obs_parts_out[cursor + 1]
                vm_f = v_mask.to(dtype=target_dtype)
                # Total energy margin + saturating contact-wall margin synced to cfg.margin
                obs_margin = max(0.5, cfg.margin - 0.05)
                hinge_tot = F.relu(cfg.margin + e_clean.unsqueeze(1) - e_invalid).square()
                hinge_obs = F.relu(obs_margin + obs_clean.unsqueeze(1) - obs_invalid).square()
                # Anchor BOTH e_obs(clean_z) -> 0 and e_traj(clean_z) -> 0 (exact analytical EqM
                # equilibrium gauge E_traj(z*) = 0, eliminating long-horizon ||h_out|| gauge drift
                # that otherwise overwhelms the bounded contact wall on OOD scenes!).
                loss_margin = (
                    ((hinge_tot + 1.5 * hinge_obs) * vm_f).sum() / vm_f.sum().clamp(min=1.0)
                    + 1.5 * obs_clean.square().mean()
                    + cfg.traj_anchor_weight * traj_clean.square().mean()
                )
                denom = vm_f.sum().clamp(min=1.0)
                pos_e_mean = e_clean.detach().mean()
                neg_e_mean = (e_invalid.detach() * vm_f).sum() / denom
                neg_rank_rate = (
                    ((e_invalid.detach() > e_clean.detach().unsqueeze(1)).to(dtype=target_dtype) * vm_f).sum()
                    / denom
                )

        total = loss_eqm + cfg.contrastive_weight * loss_cl + cfg.margin_weight * loss_margin
        return EqMLossOutput(
            total=total,
            eqm=loss_eqm,
            contrastive=loss_cl,
            margin=loss_margin,
            pos_energy=pos_e_mean,
            neg_energy=neg_e_mean,
            neg_ranked_higher=neg_rank_rate,
        )
