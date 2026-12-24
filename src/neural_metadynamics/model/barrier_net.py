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
        self.rank = rank
        self.min_width = min_width
        self.max_width = max_width
        self.max_amplitude = max_amplitude
        self.min_lifetime = min_lifetime
        self.max_lifetime = max_lifetime

        # Radial profile encoder: per-radius features (delta_E, radius, slope, proj_distort) -> 4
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
        # 2 permutation-equivariant DeepSets / Set-Attention blocks
        self.set_q1 = nn.Linear(hidden, hidden)
        self.set_k1 = nn.Linear(hidden, hidden)
        self.set_v1 = nn.Linear(hidden, hidden)
        self.set_ln1 = nn.LayerNorm(hidden)
        self.set_mlp1 = nn.Sequential(nn.Linear(hidden, hidden * 2), nn.SiLU(), nn.Linear(hidden * 2, hidden))
        self.set_ln2 = nn.LayerNorm(hidden)

        self.dir_head = nn.Linear(hidden, 1)
        self.rad_head = nn.Linear(hidden, num_radii)
        self.basis_head = nn.Linear(hidden, rank)
        self.global_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1 + rank + 3),  # write_logit, rank widths, amplitude, lifetime, jump_frac
        )

    def forward(
        self,
        radial_features: Tensor,
        candidate_scalars: Tensor,
    ) -> BarrierPrediction:
        """
        radial_features: [B, M_dir, R, 4]
        candidate_scalars: [B, M_dir, candidate_scalar_dim]
        """
        r_h = self.radial_mlp(radial_features).mean(dim=2)  # [B, M_dir, H]
        h = self.cand_encoder(torch.cat([r_h, candidate_scalars], dim=-1))  # [B, M_dir, H]

        # Set self-attention (strictly permutation equivariant)
        h_n = self.set_ln1(h)
        q, k, v = self.set_q1(h_n), self.set_k1(h_n), self.set_v1(h_n)
        scale = q.shape[-1] ** -0.5
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
        h = h + torch.matmul(attn, v)
        h = h + self.set_mlp1(self.set_ln2(h))

        dir_logits = self.dir_head(h).squeeze(-1)  # [B, M_dir]
        rad_logits = self.rad_head(h)  # [B, M_dir, R]
        basis_w = self.basis_head(h)  # [B, M_dir, rank]

        pooled = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)  # [B, 2H]
        g_out = self.global_head(pooled)
        write_logit = g_out[:, 0]
        raw_widths = g_out[:, 1 : 1 + self.rank]
        widths = self.min_width + (self.max_width - self.min_width) * torch.sigmoid(raw_widths)
        amplitude = self.max_amplitude * torch.sigmoid(g_out[:, 1 + self.rank])
        lifetime = self.min_lifetime + (self.max_lifetime - self.min_lifetime) * torch.sigmoid(
            g_out[:, 2 + self.rank]
        )
        jump_fraction = torch.sigmoid(g_out[:, 3 + self.rank])

        return BarrierPrediction(
            direction_logits=dir_logits,
            radius_logits=rad_logits,
            write_logit=write_logit,
            basis_weights=basis_w,
            widths=widths,
            amplitude=amplitude,
            lifetime=lifetime,
            jump_fraction=jump_fraction,
        )

    @staticmethod
    def build_precision_factor(
        basis_directions: Tensor,
        basis_weights: Tensor,
        widths: Tensor,
    ) -> Tensor:
        """Map basis directions [B, M_dir, D] + weights [B, M_dir, r] + widths [B, r] -> L [B, D, r]."""
        raw_cols = torch.einsum("bmd,bmr->bdr", basis_directions, basis_weights)  # [B, D, r]
        # Gram-Schmidt orthogonalization per batch element (differentiable, rank r <= 4)
        cols: list[Tensor] = []
        for idx in range(raw_cols.shape[-1]):
            v = raw_cols[:, :, idx]
            for prev in cols:
                v = v - (v * prev).sum(dim=-1, keepdim=True) * prev
            v = F.normalize(v, dim=-1, eps=1e-6)
            cols.append(v)
        q_mat = torch.stack(cols, dim=-1)  # [B, D, r]
        return q_mat / widths.unsqueeze(1).clamp(min=1e-4)
