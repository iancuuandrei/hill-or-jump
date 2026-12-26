"""Permutation-equivariant Barrier Geometry Network predicting anisotropic escape & persistence."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True, slots=True)
class BarrierPrediction:
    """Dimension-agnostic outputs in the candidate basis V: [B, C_signed, D]."""

    direction_logits: Tensor  # [B, C_signed]
    radius_logits: Tensor  # [B, C_signed, R]
    write_logit: Tensor  # [B]
    basis_weights: Tensor  # [B, C_signed, rank]
    widths: Tensor  # [B, rank]
    amplitude: Tensor  # [B]
    lifetime: Tensor  # [B]
    jump_fraction: Tensor  # [B] in [0, 1]
    success_logit: Tensor  # [B] predicted probability of post-intervention solve
    return_risk_logit: Tensor  # [B] predicted probability of returning without memory


class BarrierGeometryNet(nn.Module):
    """Permutation-equivariant set network reading nonlocal radial probes + curvature features.

    Contains NO candidate-index positional encoding, so permuting candidate directions strictly
    permutes direction_logits, radius_logits, and basis_weights while leaving global scalars invariant.
    """

    def __init__(
        self,
        *,
        num_radii: int = 4,
        candidate_scalar_dim: int = 6,
        global_context_dim: int = 4,
        hidden: int = 64,
        rank: int = 2,
        min_width: float = 0.03,
        max_width: float = 0.55,
        max_amplitude: float = 4.0,
        min_lifetime: float = 4.0,
        max_lifetime: float = 128.0,
    ) -> None:
        super().__init__()
        self.num_radii = num_radii
        self.global_context_dim = global_context_dim
        self.rank = rank
        self.min_width = min_width
        self.max_width = max_width
        self.max_amplitude = max_amplitude
        self.min_lifetime = min_lifetime
        self.max_lifetime = max_lifetime

        self.radial_mlp = nn.Sequential(
            nn.Linear(4, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.cand_encoder = nn.Sequential(
            nn.Linear(hidden + candidate_scalar_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.set_q1 = nn.Linear(hidden, hidden)
        self.set_k1 = nn.Linear(hidden, hidden)
        self.set_v1 = nn.Linear(hidden, hidden)
        self.set_ln1 = nn.LayerNorm(hidden)
        self.set_mlp1 = nn.Sequential(nn.Linear(hidden, hidden * 2), nn.SiLU(), nn.Linear(hidden * 2, hidden))
        self.set_ln2 = nn.LayerNorm(hidden)

        self.dir_head = nn.Linear(hidden, 1)
        self.rad_head = nn.Linear(hidden, num_radii)
        self.basis_head = nn.Linear(hidden, rank)
        # Learnable positive residual priors on observed probe energy drop (-delta_e):
        # strictly permutation-equivariant and O(D)-invariant, anchored at the probe_and_jump policy.
        self.dir_prior_scale = nn.Parameter(torch.tensor(1.5))
        self.rad_prior_scale = nn.Parameter(torch.tensor(1.5))
        nn.init.normal_(self.dir_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.dir_head.bias)
        nn.init.normal_(self.rad_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.rad_head.bias)
        self.global_head = nn.Sequential(
            nn.Linear(hidden * 2 + global_context_dim, hidden),
            nn.SiLU(),
            # write_logit, rank widths, amplitude, lifetime, jump_frac, success_logit, return_risk_logit
            nn.Linear(hidden, 1 + rank + 5),
        )

    def forward(
        self,
        radial_features: Tensor,
        candidate_scalars: Tensor,
        *,
        global_context: Tensor | None = None,
        cand_mask: Tensor | None = None,
    ) -> BarrierPrediction:
        """
        radial_features: [B, M_dir, R, 4]
        candidate_scalars: [B, M_dir, candidate_scalar_dim]
        global_context: optional [B, global_context_dim] (rem_work_frac, active_records, grad_rms, stag_steps)
        cand_mask: optional [B, M_dir] bool (True = evaluated valid candidate)
        """
        bsz, m_dir, _, _ = radial_features.shape
        r_h = self.radial_mlp(radial_features).mean(dim=2)  # [B, M_dir, H]
        h = self.cand_encoder(torch.cat([r_h, candidate_scalars], dim=-1))

        h_n = self.set_ln1(h)
        q, k, v = self.set_q1(h_n), self.set_k1(h_n), self.set_v1(h_n)
        scale = q.shape[-1] ** -0.5
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        if cand_mask is not None:
            scores = scores.masked_fill(~cand_mask.unsqueeze(1), -1e9)
        attn = torch.softmax(scores, dim=-1)
        h = h + torch.matmul(attn, v)
        h = h + self.set_mlp1(self.set_ln2(h))

        # Residual over observed probe energy drop (-delta_e = -radial_features[..., 0])
        # Guarantees BarrierGeometryNet refines rather than destroys nonlocal energy-drop selection.
        neg_drop = -radial_features[..., 0]  # [B, M_dir, R_in]
        r_in = neg_drop.shape[-1]
        dir_prior = neg_drop.max(dim=-1).values  # [B, M_dir]
        dir_logits = F.softplus(self.dir_prior_scale) * dir_prior + self.dir_head(h).squeeze(-1)  # [B, M_dir]
        rad_delta = self.rad_head(h)  # [B, M_dir, num_radii]
        if r_in == self.num_radii:
            rad_logits = F.softplus(self.rad_prior_scale) * neg_drop + rad_delta
        else:
            rad_prior = torch.zeros_like(rad_delta)
            r_use = min(r_in, self.num_radii)
            rad_prior[..., :r_use] = neg_drop[..., :r_use]
            rad_logits = F.softplus(self.rad_prior_scale) * rad_prior + rad_delta
        basis_w = self.basis_head(h)  # [B, M_dir, rank]
        if cand_mask is not None:
            dir_logits = dir_logits.masked_fill(~cand_mask, -1e9)
            basis_w = basis_w * cand_mask.to(dtype=basis_w.dtype).unsqueeze(-1)
            mask_f = cand_mask.to(dtype=h.dtype).unsqueeze(-1)
            denom = mask_f.sum(dim=1).clamp(min=1.0)
            mean_pool = (h * mask_f).sum(dim=1) / denom
            max_pool = h.masked_fill(~cand_mask.unsqueeze(-1), -1e9).max(dim=1).values
        else:
            mean_pool = h.mean(dim=1)
            max_pool = h.max(dim=1).values

        if global_context is None:
            g_ctx = torch.zeros((bsz, self.global_context_dim), device=h.device, dtype=h.dtype)
        else:
            g_ctx = global_context.to(device=h.device, dtype=h.dtype)

        pooled = torch.cat([mean_pool, max_pool, g_ctx], dim=-1)
        g_out = self.global_head(pooled)
        write_logit = g_out[:, 0]
        raw_widths = g_out[:, 1 : 1 + self.rank]
        widths = self.min_width + (self.max_width - self.min_width) * torch.sigmoid(raw_widths)
        amplitude = self.max_amplitude * torch.sigmoid(g_out[:, 1 + self.rank])
        lifetime = self.min_lifetime + (self.max_lifetime - self.min_lifetime) * torch.sigmoid(
            g_out[:, 2 + self.rank]
        )
        jump_fraction = torch.sigmoid(g_out[:, 3 + self.rank])
        success_logit = g_out[:, 4 + self.rank]
        return_risk_logit = g_out[:, 5 + self.rank]

        return BarrierPrediction(
            direction_logits=dir_logits,
            radius_logits=rad_logits,
            write_logit=write_logit,
            basis_weights=basis_w,
            widths=widths,
            amplitude=amplitude,
            lifetime=lifetime,
            jump_fraction=jump_fraction,
            success_logit=success_logit,
            return_risk_logit=return_risk_logit,
        )

    @staticmethod
    def build_precision_factor(
        basis_directions: Tensor,
        basis_weights: Tensor,
        widths: Tensor,
    ) -> Tensor:
        """Map basis directions [B, M_dir, D] + weights [B, M_dir, r] + widths [B, r] -> L [B, D, r].

        Safely handles rank-deficient combinations by zeroing degenerate orthogonalized columns.
        """
        raw_cols = torch.einsum("bmd,bmr->bdr", basis_directions, basis_weights)  # [B, D, r]
        cols: list[Tensor] = []
        for idx in range(raw_cols.shape[-1]):
            v = raw_cols[:, :, idx]
            for prev in cols:
                v = v - (v * prev).sum(dim=-1, keepdim=True) * prev
            norm = v.norm(dim=-1, keepdim=True)
            v_unit = torch.where(norm > 1e-5, v / norm.clamp(min=1e-5), torch.zeros_like(v))
            cols.append(v_unit)
        q_mat = torch.stack(cols, dim=-1)  # [B, D, r]
        return q_mat / widths.unsqueeze(1).clamp(min=1e-4)
