"""Equilibrium Matching (EqM, 2510.02300) & Energy Minimization Search (EMS, 2612.07853) losses."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from neural_metadynamics.model.energy_transformer import EnergyTransformer


@dataclass(frozen=True, slots=True)
class EqMLossConfig:
    """Nested EqM + EMS-contrastive + clean-margin loss weights."""

    eqm_scale: float = 1.0
    contrastive_weight: float = 0.10
    contrastive_temperature: float = 1.0
    margin_weight: float = 0.05
    margin: float = 0.25


@dataclass(frozen=True, slots=True)
class EqMLossOutput:
    total: Tensor
    eqm: Tensor
    contrastive: Tensor
    margin: Tensor


def compute_eqm_ems_loss(
    model: EnergyTransformer,
    obstacles: Tensor,
    obstacle_mask: Tensor,
    clean_z: Tensor,
    negative_z: Tensor | None = None,
    *,
    cfg: EqMLossConfig | None = None,
    eps: Tensor | None = None,
    gamma: Tensor | None = None,
) -> EqMLossOutput:
    """Compute exact Equilibrium Matching + shared-corruption Contrastive + clean-margin loss.

    Convention: gamma = 0 is clean valid trajectory z*, gamma = 1 is standard Gaussian noise eps.
    Target gradient: grad_z E_theta(x, z_gamma) -> eqm_scale * gamma * (eps - z*),
    so gradient descent -grad_z E_theta points strictly toward z* with magnitude vanishing at gamma=0.
    """
    cfg = cfg or EqMLossConfig()
    with torch.autocast(device_type=clean_z.device.type, enabled=False):
        clean_f = clean_z.float()
        obs_f = obstacles.float()
        bsz = clean_f.shape[0]
        if eps is None:
            eps = torch.randn_like(clean_f)
        if gamma is None:
            gamma = torch.rand((bsz, 1, 1), device=clean_f.device, dtype=clean_f.dtype)

        z_gamma = torch.lerp(clean_f, eps, gamma).detach().requires_grad_(True)
        e_pos = model(obs_f, obstacle_mask, z_gamma)
        grad_z = torch.autograd.grad(e_pos.sum(), z_gamma, create_graph=True)[0]
        target = cfg.eqm_scale * gamma * (eps - clean_f)
        loss_eqm = (grad_z - target).square().mean()

        zero = torch.zeros((), device=clean_f.device, dtype=clean_f.dtype)
        loss_cl = zero
        loss_margin = zero

        if negative_z is not None and negative_z.numel() > 0:
            neg_f = negative_z.float()
            if cfg.contrastive_weight > 0.0:
                z_gamma_neg = torch.lerp(neg_f, eps.unsqueeze(1), gamma.unsqueeze(1))
                e_neg = model.forward_candidates(obs_f, obstacle_mask, z_gamma_neg)
                logits = -torch.cat([e_pos.unsqueeze(1), e_neg], dim=1) / cfg.contrastive_temperature
                labels = torch.zeros(bsz, dtype=torch.long, device=clean_f.device)
                loss_cl = F.cross_entropy(logits, labels)

            if cfg.margin_weight > 0.0:
                e_clean = model(obs_f, obstacle_mask, clean_f)
                e_invalid = model.forward_candidates(obs_f, obstacle_mask, neg_f)
                loss_margin = F.relu(cfg.margin + e_clean.unsqueeze(1) - e_invalid).square().mean()

        total = loss_eqm + cfg.contrastive_weight * loss_cl + cfg.margin_weight * loss_margin
        return EqMLossOutput(total=total, eqm=loss_eqm, contrastive=loss_cl, margin=loss_margin)
