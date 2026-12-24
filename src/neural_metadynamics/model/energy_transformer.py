"""Smooth SE(2)-invariant Energy Transformer with global and compact-support local attention."""

from __future__ import annotations

import math
from typing import Literal, cast

import torch
import torch.nn as nn
from torch import Tensor

AttentionMode = Literal["global", "local_bump"]


def smooth_compact_bump(t: Tensor) -> Tensor:
    """C^infty compact-support bump: exp(-t / (1 - t)) for 0 <= t < 1, strictly 0 for t >= 1."""
    clamped = t.clamp(min=0.0, max=1.0 - 1e-6)
    inside = t < (1.0 - 1e-6)
    val = torch.exp(-clamped / (1.0 - clamped))
    return torch.where(inside, val, torch.zeros_like(val))


def canonical_trajectory_tokens(z: Tensor) -> tuple[Tensor, Tensor]:
    """Build [B, 2P-1, 12] smooth waypoint + segment tokens and [B, 2P-1, 2] anchor coordinates.

    z: [B, K, 2] interior straight-line residuals in canonical frame (start=(-1,0), goal=(1,0)).
    """
    bsz, k, _ = z.shape
    device, dtype = z.device, z.dtype
    alphas = torch.linspace(1.0 / (k + 1), k / (k + 1), k, device=device, dtype=dtype)
    base_x = -1.0 + 2.0 * alphas
    base = torch.stack([base_x, torch.zeros_like(base_x)], dim=-1)[None, :, :]  # [1, K, 2]
    interior = base + z  # [B, K, 2]
    start = torch.tensor([-1.0, 0.0], device=device, dtype=dtype).view(1, 1, 2).expand(bsz, 1, 2)
    goal = torch.tensor([1.0, 0.0], device=device, dtype=dtype).view(1, 1, 2).expand(bsz, 1, 2)
    path = torch.cat([start, interior, goal], dim=1)  # [B, P, 2], P = K + 2
    p = k + 2

    # Displacements
    seg_vec = path[:, 1:] - path[:, :-1]  # [B, P-1, 2]
    seg_len = torch.sqrt((seg_vec * seg_vec).sum(dim=-1, keepdim=True) + 1e-6)  # [B, P-1, 1]
    seg_dir = seg_vec / seg_len
    seg_mid = 0.5 * (path[:, 1:] + path[:, :-1])  # [B, P-1, 2]

    # Waypoint features [B, P, 12]
    prev_disp = torch.cat([torch.zeros_like(seg_vec[:, :1]), seg_vec], dim=1)
    next_disp = torch.cat([seg_vec, torch.zeros_like(seg_vec[:, :1])], dim=1)
    second_diff = next_disp - prev_disp
    pos_idx = torch.linspace(-1.0, 1.0, p, device=device, dtype=dtype).view(1, p, 1).expand(bsz, p, 1)
    is_start = torch.zeros((bsz, p, 1), device=device, dtype=dtype)
    is_start[:, 0, 0] = 1.0
    is_goal = torch.zeros((bsz, p, 1), device=device, dtype=dtype)
    is_goal[:, -1, 0] = 1.0
    is_seg = torch.zeros((bsz, p, 1), device=device, dtype=dtype)
    wp_feats = torch.cat(
        [path, prev_disp, next_disp, second_diff, pos_idx, is_start, is_goal, is_seg], dim=-1
    )  # 2+2+2+2+1+1+1+1 = 12

    # Segment features [B, P-1, 12]
    prev_dir = torch.cat([seg_dir[:, :1], seg_dir[:, :-1]], dim=1)
    next_dir = torch.cat([seg_dir[:, 1:], seg_dir[:, -1:]], dim=1)
    turn = next_dir - prev_dir
    seg_pos = torch.linspace(-1.0, 1.0, p - 1, device=device, dtype=dtype).view(1, p - 1, 1).expand(bsz, p - 1, 1)
    zeros_1 = torch.zeros((bsz, p - 1, 1), device=device, dtype=dtype)
    ones_1 = torch.ones((bsz, p - 1, 1), device=device, dtype=dtype)
    seg_feats = torch.cat(
        [seg_mid, seg_vec, seg_dir, turn, seg_len, seg_pos, zeros_1, ones_1], dim=-1
    )  # 2+2+2+2+1+1+1+1 = 12

    tokens = torch.cat([wp_feats, seg_feats], dim=1)  # [B, 2P-1, 12]
    anchors = torch.cat([path, seg_mid], dim=1)  # [B, 2P-1, 2]
    return tokens, anchors


def canonical_obstacle_tokens(
    obstacles: Tensor, *, anchors_per_capsule: int = 3
) -> tuple[Tensor, Tensor]:
    """Build unoriented, endpoint-order-invariant obstacle tokens [B, N*A, 8] and anchors [B, N*A, 2].

    obstacles: [B, N, 5] in canonical coordinates (ax, ay, bx, by, r).
    Uses symmetric quadratic moments (ux^2, uy^2, ux*uy) instead of sorted endpoints so swapping
    (a, b) leaves every token strictly unchanged without discontinuities.
    """
    a = obstacles[..., :2]  # [B, N, 2]
    b = obstacles[..., 2:4]
    r = obstacles[..., 4:5]  # [B, N, 1]
    mid = 0.5 * (a + b)
    diff = b - a
    length = torch.sqrt((diff * diff).sum(dim=-1, keepdim=True) + 1e-6)
    u = diff / length  # unit axis (up to sign)
    # Symmetric unoriented axis tensor: ux^2 - uy^2, 2*ux*uy (invariant under u -> -u!)
    axis_cos2 = u[..., 0:1].square() - u[..., 1:2].square()
    axis_sin2 = 2.0 * u[..., 0:1] * u[..., 1:2]

    if anchors_per_capsule <= 1:
        anchor_pts = mid.unsqueeze(2)  # [B, N, 1, 2]
    else:
        ts = torch.linspace(0.0, 1.0, anchors_per_capsule, device=obstacles.device, dtype=obstacles.dtype)
        # [B, N, A, 2]
        anchor_pts = a.unsqueeze(2) + ts.view(1, 1, -1, 1) * diff.unsqueeze(2)

    a_cnt = anchor_pts.shape[2]
    mid_exp = mid.unsqueeze(2).expand(-1, -1, a_cnt, -1)
    r_exp = r.unsqueeze(2).expand(-1, -1, a_cnt, -1)
    len_exp = length.unsqueeze(2).expand(-1, -1, a_cnt, -1)
    c2_exp = axis_cos2.unsqueeze(2).expand(-1, -1, a_cnt, -1)
    s2_exp = axis_sin2.unsqueeze(2).expand(-1, -1, a_cnt, -1)
    # 2 (anchor) + 2 (mid) + 1 (r) + 1 (len) + 2 (unoriented axis) = 8
    feats = torch.cat([anchor_pts, mid_exp, r_exp, len_exp, c2_exp, s2_exp], dim=-1)
    bsz, n_obs = obstacles.shape[0], obstacles.shape[1]
    return feats.reshape(bsz, n_obs * a_cnt, 8), anchor_pts.reshape(bsz, n_obs * a_cnt, 2)


class ExplicitSelfAttention(nn.Module):
    """Explicit matmul + softmax attention preserving exact PyTorch double-backward & HVP."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if width % heads != 0:
            raise ValueError(f"width={width} must be divisible by heads={heads}")
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, x: Tensor) -> Tensor:
        bsz, seq, _ = x.shape
        qkv = self.qkv(x).view(bsz, seq, 3, self.heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, T, D]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq, self.width)
        return cast(Tensor, self.proj(out))


class RelativeObstacleCrossAttention(nn.Module):
    """Trajectory-to-obstacle cross-attention with relative geometry & optional compact-support bump."""

    def __init__(
        self,
        width: int,
        heads: int,
        *,
        attention_mode: AttentionMode = "global",
        support_radius: float = 0.20,
    ) -> None:
        super().__init__()
        if width % heads != 0:
            raise ValueError(f"width={width} must be divisible by heads={heads}")
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.attention_mode = attention_mode
        self.support_radius = support_radius

        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.rel_bias = nn.Sequential(
            nn.Linear(4, width // 2),
            nn.SiLU(),
            nn.Linear(width // 2, heads),
        )
        self.rel_val = nn.Sequential(
            nn.Linear(4, width // 2),
            nn.SiLU(),
            nn.Linear(width // 2, width),
        )
        self.proj = nn.Linear(width, width)

    def forward(
        self,
        traj_h: Tensor,
        traj_anchors: Tensor,
        obs_h: Tensor,
        obs_anchors: Tensor,
        obs_radii: Tensor,
        obs_mask: Tensor,
    ) -> Tensor:
        """
        traj_h: [B, T, W], traj_anchors: [B, T, 2]
        obs_h: [B, M, W], obs_anchors: [B, M, 2], obs_radii: [B, M, 1], obs_mask: [B, M] (True=valid)
        """
        bsz, t_len, _ = traj_h.shape
        m_len = obs_h.shape[1]

        # Relative geometry: [B, T, M, 4] -> (dx, dy, dist, signed_gap)
        delta = traj_anchors.unsqueeze(2) - obs_anchors.unsqueeze(1)  # [B, T, M, 2]
        dist_sq = (delta * delta).sum(dim=-1, keepdim=True)  # [B, T, M, 1]
        dist = torch.sqrt(dist_sq + 1e-6)
        signed_gap = dist - obs_radii.unsqueeze(1)  # [B, T, M, 1]
        rel_feat = torch.cat([delta, dist, signed_gap], dim=-1)  # [B, T, M, 4]

        q = self.q_proj(traj_h).view(bsz, t_len, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(obs_h).view(bsz, m_len, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(obs_h).view(bsz, m_len, self.heads, self.head_dim).transpose(1, 2)

        scale = 1.0 / math.sqrt(self.head_dim)
        logits = torch.matmul(q, k.transpose(-2, -1)) * scale  # [B, H, T, M]
        bias = self.rel_bias(rel_feat).permute(0, 3, 1, 2)  # [B, H, T, M]
        scores = logits + bias

        mask_f = obs_mask.to(dtype=traj_h.dtype).view(bsz, 1, 1, m_len)
        rv = self.rel_val(rel_feat).view(bsz, t_len, m_len, self.heads, self.head_dim)
        rv = rv.permute(0, 3, 1, 2, 4)  # [B, H, T, M, D]
        v_eff = v.unsqueeze(2) + rv  # [B, H, T, M, D]

        if self.attention_mode == "local_bump":
            # Smooth compact-support bump with fixed null-token denominator (strict zero outside R).
            # Distance measured from capsule surface (clamped >= 0) so radius-inflated obstacles vanish outside R.
            eff_gap = torch.clamp(signed_gap.squeeze(-1), min=0.0)  # [B, T, M]
            t_norm = (eff_gap / self.support_radius).square()  # [B, T, M]
            bump = smooth_compact_bump(t_norm).unsqueeze(1) * mask_f  # [B, 1, T, M]
            # Clip scores safely so exp never overflows while preserving C^infty smoothness
            w_raw = bump * torch.exp(scores.clamp(min=-20.0, max=20.0))
            attn = w_raw / (1.0 + w_raw.sum(dim=-1, keepdim=True))  # [B, H, T, M]
        else:
            # Global attention with fixed null-token option when all obstacles are masked
            neg_inf = torch.full_like(scores, -1e9)
            masked_scores = torch.where(obs_mask.view(bsz, 1, 1, m_len), scores, neg_inf)
            zero_null = torch.zeros((bsz, self.heads, t_len, 1), device=scores.device, dtype=scores.dtype)
            cat_scores = torch.cat([masked_scores, zero_null], dim=-1)
            attn = torch.softmax(cat_scores, dim=-1)[..., :-1] * mask_f

        out = (attn.unsqueeze(-1) * v_eff).sum(dim=3)  # [B, H, T, D]
        out = out.transpose(1, 2).reshape(bsz, t_len, self.width)
        return cast(Tensor, self.proj(out))


class EnergyTransformerBlock(nn.Module):
    """Pre-LN smooth Transformer block with self-attention, relative obstacle cross-attn, and SiLU MLP."""

    def __init__(
        self,
        width: int,
        heads: int,
        mlp_mult: float = 2.667,
        *,
        attention_mode: AttentionMode = "global",
        support_radius: float = 0.20,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(width)
        self.self_attn = ExplicitSelfAttention(width, heads)
        self.ln2 = nn.LayerNorm(width)
        self.cross_attn = RelativeObstacleCrossAttention(
            width, heads, attention_mode=attention_mode, support_radius=support_radius
        )
        self.ln3 = nn.LayerNorm(width)
        hidden = int(round(width * mlp_mult))
        self.mlp = nn.Sequential(
            nn.Linear(width, hidden),
            nn.SiLU(),
            nn.Linear(hidden, width),
        )

    def forward(
        self,
        traj_h: Tensor,
        traj_anchors: Tensor,
        obs_h: Tensor,
        obs_anchors: Tensor,
        obs_radii: Tensor,
        obs_mask: Tensor,
    ) -> Tensor:
        traj_h = traj_h + cast(Tensor, self.self_attn(self.ln1(traj_h)))
        traj_h = traj_h + cast(
            Tensor,
            self.cross_attn(
                self.ln2(traj_h), traj_anchors, obs_h, obs_anchors, obs_radii, obs_mask
            ),
        )
        traj_h = traj_h + cast(Tensor, self.mlp(self.ln3(traj_h)))
        return traj_h


class EnergyTransformer(nn.Module):
    """Explicit scalar Energy Transformer E_theta(x, z) trained via Equilibrium Matching (EqM/EMS).

    Strictly enforces FP32 execution for exact double-backward and HVP fidelity.
    """

    def __init__(
        self,
        *,
        width: int = 96,
        layers: int = 4,
        heads: int = 4,
        out_dim: int = 32,
        attention_mode: AttentionMode = "global",
        support_radius: float = 0.20,
        anchors_per_capsule: int = 3,
    ) -> None:
        super().__init__()
        self.width = width
        self.layers = layers
        self.heads = heads
        self.attention_mode = attention_mode
        self.support_radius = support_radius
        self.anchors_per_capsule = anchors_per_capsule

        self.traj_embed = nn.Sequential(
            nn.Linear(12, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.obs_embed = nn.Sequential(
            nn.Linear(8, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.blocks = nn.ModuleList(
            [
                EnergyTransformerBlock(
                    width,
                    heads,
                    attention_mode=attention_mode,
                    support_radius=support_radius,
                )
                for _ in range(layers)
            ]
        )
        self.final_ln = nn.LayerNorm(width)
        self.energy_head = nn.Linear(width, out_dim)

    def forward(self, obstacles: Tensor, obstacle_mask: Tensor, z: Tensor) -> Tensor:
        """Return scalar energy [B] in FP32.

        obstacles: [B, N, 5] in canonical frame.
        obstacle_mask: [B, N] bool (True = active obstacle).
        z: [B, K, 2] interior straight-line residuals in canonical frame.
        """
        with torch.autocast(device_type=z.device.type, enabled=False):
            z_f = z.float()
            obs_f = obstacles.float()
            traj_in, traj_anchors = canonical_trajectory_tokens(z_f)
            obs_in, obs_anchors = canonical_obstacle_tokens(
                obs_f, anchors_per_capsule=self.anchors_per_capsule
            )
            a_cnt = self.anchors_per_capsule
            obs_mask_exp = (
                obstacle_mask.unsqueeze(-1).expand(-1, -1, a_cnt).reshape(z.shape[0], -1)
            )
            obs_radii_exp = (
                obs_f[..., 4:5]
                .unsqueeze(2)
                .expand(-1, -1, a_cnt, -1)
                .reshape(z.shape[0], -1, 1)
            )

            traj_h = self.traj_embed(traj_in)
            obs_h = self.obs_embed(obs_in)
            for block in self.blocks:
                traj_h = block(
                    traj_h, traj_anchors, obs_h, obs_anchors, obs_radii_exp, obs_mask_exp
                )
            h_out = self.energy_head(self.final_ln(traj_h))  # [B, 2P-1, out_dim]
            # Mean over token axis so energy magnitude stays consistent across K in {8, 16, 32}
            return cast(Tensor, 0.5 * h_out.square().sum(dim=-1).mean(dim=-1))

    def forward_candidates(
        self, obstacles: Tensor, obstacle_mask: Tensor, z_cands: Tensor
    ) -> Tensor:
        """Evaluate [B, J, K, 2] candidate trajectories against shared scene obstacles -> [B, J]."""
        bsz, j_cnt, k, d = z_cands.shape
        n_obs = obstacles.shape[1]
        obs_rep = obstacles.unsqueeze(1).expand(bsz, j_cnt, n_obs, 5).reshape(bsz * j_cnt, n_obs, 5)
        mask_rep = obstacle_mask.unsqueeze(1).expand(bsz, j_cnt, n_obs).reshape(bsz * j_cnt, n_obs)
        e = self.forward(obs_rep, mask_rep, z_cands.reshape(bsz * j_cnt, k, d))
        return e.view(bsz, j_cnt)


class ArmEnergyTransformer(nn.Module):
    """Smooth explicit scalar Energy Transformer for 6-DOF planar articulated arm trajectories."""

    def __init__(self, *, width: int = 96, layers: int = 4, heads: int = 4, out_dim: int = 32) -> None:
        super().__init__()
        self.q_embed = nn.Sequential(nn.Linear(19, width), nn.SiLU(), nn.Linear(width, width))
        self.obs_embed = nn.Sequential(nn.Linear(8, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList([ExplicitSelfAttention(width, heads) for _ in range(layers)])
        self.lns = nn.ModuleList([nn.LayerNorm(width) for _ in range(layers)])
        self.mlps = nn.ModuleList(
            [
                nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2), nn.SiLU(), nn.Linear(width * 2, width))
                for _ in range(layers)
            ]
        )
        self.final_ln = nn.LayerNorm(width)
        self.head = nn.Linear(width, out_dim)

    def forward(
        self,
        start_q: Tensor,
        goal_q: Tensor,
        obstacles: Tensor,
        obstacle_mask: Tensor,
        z_q: Tensor,
    ) -> Tensor:
        """z_q: [B, K, 6] joint-space residual from straight-line joint interpolation."""
        with torch.autocast(device_type=z_q.device.type, enabled=False):
            z_f = z_q.float()
            bsz, k, _ = z_f.shape
            alphas = torch.linspace(1.0 / (k + 1), k / (k + 1), k, device=z_f.device, dtype=z_f.dtype)
            base = start_q.float().unsqueeze(1) + alphas.view(1, k, 1) * (goal_q - start_q).float().unsqueeze(1)
            q_full = torch.cat([start_q.float().unsqueeze(1), base + z_f, goal_q.float().unsqueeze(1)], dim=1)
            dq_prev = torch.cat([torch.zeros_like(q_full[:, :1]), q_full[:, 1:] - q_full[:, :-1]], dim=1)
            dq_next = torch.cat([q_full[:, 1:] - q_full[:, :-1], torch.zeros_like(q_full[:, :1])], dim=1)
            pos = torch.linspace(-1.0, 1.0, k + 2, device=z_f.device, dtype=z_f.dtype).view(1, k + 2, 1).expand(bsz, k + 2, 1)
            q_feat = torch.cat([q_full / math.pi, dq_prev, dq_next, pos], dim=-1)  # 6+6+6+1=19
            h_q = self.q_embed(q_feat)
            obs_in, _ = canonical_obstacle_tokens(obstacles.float(), anchors_per_capsule=1)
            h_o = self.obs_embed(obs_in) * obstacle_mask.float().unsqueeze(-1)
            h = torch.cat([h_q, h_o], dim=1)
            for ln, attn, mlp in zip(self.lns, self.blocks, self.mlps, strict=True):
                h = h + attn(ln(h))
                h = h + mlp(h)
            out = self.head(self.final_ln(h[:, : k + 2]))
            return cast(Tensor, 0.5 * out.square().sum(dim=-1).mean(dim=-1))
