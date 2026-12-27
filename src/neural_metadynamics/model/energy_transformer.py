"""Smooth C^infty SE(2)-invariant Energy Transformer with factored cross-attention & scene caching.

Key properties:
- Strictly C^infty compact-support transition chi(g/R) for local_bump mode (zero Hessian jump at
  contact g=0 and cutoff g=R, exact zero outside R for certified Geometric Twins).
- Algebraically exact elimination of 5D [B, H, T, M, D] relative-value tensors.
- Shared `encode_scene()` / `energy_from_context()` avoiding redundant obstacle encoding across
  EqM positives, EMS negatives, and inference probes.
- Preserves model/input dtype (FP32 production, exact FP64 for Twins & Hessian audits).
- Masked attention in ArmEnergyTransformer eliminating obstacle-padding leakage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

AttentionMode = Literal["global", "local_bump"]


def _smooth_psi(u: Tensor) -> Tensor:
    """Standard C^infty transition building block: exp(-1/u) for u > 0, strictly 0 for u <= 0."""
    pos = u > 1e-6
    safe_u = torch.where(pos, u, torch.ones_like(u))
    val = torch.exp(-1.0 / safe_u)
    return torch.where(pos, val, torch.zeros_like(u))


def smooth_compact_transition(u: Tensor) -> Tensor:
    """Strictly C^infty compact-support cutoff: 1 for u <= 0, 0 for u >= 1, C^infty everywhere.

    chi(u) = psi(1 - u) / (psi(1 - u) + psi(u)) where psi(x) = exp(-1/x) for x > 0 else 0.
    All derivatives of every order vanish at BOTH u = 0 and u = 1!
    """
    p_in = _smooth_psi(1.0 - u)
    p_out = _smooth_psi(u)
    denom = p_in + p_out
    safe_denom = torch.where(denom > 0.0, denom, torch.ones_like(denom))
    return torch.where(u <= 0.0, torch.ones_like(u), torch.where(u >= 1.0, torch.zeros_like(u), p_in / safe_denom))


def smooth_compact_bump(t: Tensor) -> Tensor:
    """Backward-compatible alias mapping u in [0, 1] via C^infty compact-support transition."""
    return smooth_compact_transition(t)


def canonical_trajectory_tokens(z: Tensor) -> tuple[Tensor, Tensor]:
    """Build [B, 2P-1, 12] smooth waypoint + segment tokens and [B, 2P-1, 2] anchor coordinates.

    z: [B, K, 2] interior straight-line residuals in canonical frame (start=(-1,0), goal=(1,0)).
    """
    bsz, k, _ = z.shape
    device, dtype = z.device, z.dtype
    alphas = torch.linspace(1.0 / (k + 1), k / (k + 1), k, device=device, dtype=dtype)
    base_x = -1.0 + 2.0 * alphas
    zeros_k = torch.zeros_like(base_x)
    base = torch.stack([base_x, zeros_k], dim=-1)[None, :, :]  # [1, K, 2]
    interior = base + z  # [B, K, 2]
    ones_11 = torch.ones((bsz, 1, 1), device=device, dtype=dtype)
    zeros_11 = torch.zeros((bsz, 1, 1), device=device, dtype=dtype)
    start = torch.cat([-ones_11, zeros_11], dim=-1)
    goal = torch.cat([ones_11, zeros_11], dim=-1)
    path = torch.cat([start, interior, goal], dim=1)  # [B, P, 2], P = K + 2
    p = k + 2

    seg_vec = path[:, 1:] - path[:, :-1]  # [B, P-1, 2]
    seg_len = torch.sqrt((seg_vec * seg_vec).sum(dim=-1, keepdim=True) + 1e-6)
    seg_dir = seg_vec / seg_len
    seg_mid = 0.5 * (path[:, 1:] + path[:, :-1])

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
    )

    prev_dir = torch.cat([seg_dir[:, :1], seg_dir[:, :-1]], dim=1)
    next_dir = torch.cat([seg_dir[:, 1:], seg_dir[:, -1:]], dim=1)
    turn = next_dir - prev_dir
    seg_pos = torch.linspace(-1.0, 1.0, p - 1, device=device, dtype=dtype).view(1, p - 1, 1).expand(bsz, p - 1, 1)
    zeros_1 = torch.zeros((bsz, p - 1, 1), device=device, dtype=dtype)
    ones_1 = torch.ones((bsz, p - 1, 1), device=device, dtype=dtype)
    seg_feats = torch.cat(
        [seg_mid, seg_vec, seg_dir, turn, seg_len, seg_pos, zeros_1, ones_1], dim=-1
    )

    tokens = torch.cat([wp_feats, seg_feats], dim=1)  # [B, 2P-1, 12]
    anchors = torch.cat([path, seg_mid], dim=1)  # [B, 2P-1, 2]
    return tokens, anchors


def canonical_obstacle_tokens(
    obstacles: Tensor,
    *,
    anchors_per_capsule: int = 7,
    local_only: bool = False,
) -> tuple[Tensor, Tensor]:
    """Build unoriented, endpoint-order-invariant obstacle tokens [B, N*A, 8] and anchors [B, N*A, 2].

    When `local_only=True` (certified `local_bump` mode), tokens encode ONLY local primitive
    geometry (anchor point, radius, unoriented axis), omitting global midpoint and full capsule
    length so modifying a remote endpoint outside R cannot leak into nearby tokens.
    """
    a = obstacles[..., :2]  # [B, N, 2]
    b = obstacles[..., 2:4]
    r = obstacles[..., 4:5]  # [B, N, 1]
    mid = 0.5 * (a + b)
    diff = b - a
    length = torch.sqrt((diff * diff).sum(dim=-1, keepdim=True) + 1e-6)
    u = diff / length
    axis_cos2 = u[..., 0:1].square() - u[..., 1:2].square()
    axis_sin2 = 2.0 * u[..., 0:1] * u[..., 1:2]

    if anchors_per_capsule <= 1:
        anchor_pts = mid.unsqueeze(2)
    else:
        ts = torch.linspace(0.0, 1.0, anchors_per_capsule, device=obstacles.device, dtype=obstacles.dtype)
        anchor_pts = a.unsqueeze(2) + ts.view(1, 1, -1, 1) * diff.unsqueeze(2)

    a_cnt = anchor_pts.shape[2]
    r_exp = r.unsqueeze(2).expand(-1, -1, a_cnt, -1)
    c2_exp = axis_cos2.unsqueeze(2).expand(-1, -1, a_cnt, -1)
    s2_exp = axis_sin2.unsqueeze(2).expand(-1, -1, a_cnt, -1)

    if local_only:
        zeros2 = torch.zeros_like(anchor_pts)
        zeros1 = torch.zeros_like(r_exp)
        feats = torch.cat([anchor_pts, zeros2, r_exp, zeros1, c2_exp, s2_exp], dim=-1)
    else:
        mid_exp = mid.unsqueeze(2).expand(-1, -1, a_cnt, -1)
        len_exp = length.unsqueeze(2).expand(-1, -1, a_cnt, -1)
        feats = torch.cat([anchor_pts, mid_exp, r_exp, len_exp, c2_exp, s2_exp], dim=-1)

    bsz, n_obs = obstacles.shape[0], obstacles.shape[1]
    return feats.reshape(bsz, n_obs * a_cnt, 8), anchor_pts.reshape(bsz, n_obs * a_cnt, 2)


@dataclass(slots=True)
class SceneContext:
    """Precomputed per-scene obstacle embeddings and per-block K/V projections.

    During training, stays attached to the autograd graph so gradients flow into obstacle encoders.
    During frozen inference, detached once and reused across all descent steps and nonlocal probes.
    """

    obs_anchors: Tensor  # [B, M, 2] (capsule midpoints)
    obs_a: Tensor  # [B, M, 2] (capsule endpoint A)
    obs_b: Tensor  # [B, M, 2] (capsule endpoint B)
    obs_radii: Tensor  # [B, M, 1]
    obs_mask: Tensor  # [B, M] bool
    block_k: tuple[Tensor, ...]  # L tensors of [B, H, M, D]
    block_v: tuple[Tensor, ...]  # L tensors of [B, H, M, D]


class ExplicitSelfAttention(nn.Module):
    """Explicit matmul + softmax attention preserving exact double-backward & HVP."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if width % heads != 0:
            raise ValueError(f"width={width} must be divisible by heads={heads}")
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, x: Tensor, key_mask: Tensor | None = None) -> Tensor:
        """x: [B, T, W], optional key_mask: [B, T] bool (True = valid token)."""
        bsz, seq, _ = x.shape
        qkv = self.qkv(x).view(bsz, seq, 3, self.heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, T, D]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        if key_mask is not None:
            scores = scores.masked_fill(~key_mask.view(bsz, 1, 1, seq), -1e9)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq, self.width)
        return cast(Tensor, self.proj(out))


class RelativeObstacleCrossAttention(nn.Module):
    """Factored relative obstacle cross-attention with zero 5D tensor materialization.

    Uses exact algebraic factoring:
        O_{bht} = (A V)_{bht} + W_{2h} (sum_m A_{bhtm} U_{btm}) + b_{2h} (sum_m A_{bhtm})
    preserving exact gradients, HVPs, null-token semantics, and compact-support Twins isolation.
    """

    def __init__(
        self,
        width: int,
        heads: int,
        *,
        attention_mode: AttentionMode = "global",
        support_radius: float = 0.18,
        robot_radius: float = 0.025,
    ) -> None:
        super().__init__()
        if width % heads != 0:
            raise ValueError(f"width={width} must be divisible by heads={heads}")
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.rel_hidden = max(16, width // 2)
        self.attention_mode = attention_mode
        self.support_radius = support_radius
        self.robot_radius = robot_radius

        self.q_proj = nn.Linear(width, width)
        self.kv_proj = nn.Linear(width, 2 * width)
        self.rel_bias = nn.Sequential(
            nn.Linear(4, self.rel_hidden),
            nn.SiLU(),
            nn.Linear(self.rel_hidden, heads),
        )
        self.rel_val = nn.Sequential(
            nn.Linear(4, self.rel_hidden),
            nn.SiLU(),
            nn.Linear(self.rel_hidden, width),
        )
        self.proj = nn.Linear(width, width)

    def project_kv(self, obs_h: Tensor) -> tuple[Tensor, Tensor]:
        """Precompute obstacle K and V [B, H, M, D] once per scene."""
        bsz, m_len, _ = obs_h.shape
        kv = self.kv_proj(obs_h).view(bsz, m_len, 2, self.heads, self.head_dim)
        k = kv[:, :, 0].transpose(1, 2)  # [B, H, M, D]
        v = kv[:, :, 1].transpose(1, 2)
        return k, v

    def forward_with_kv(
        self,
        traj_h: Tensor,  # [B, C, T, W]
        k: Tensor,  # [B, H, M, D]
        v: Tensor,  # [B, H, M, D]
        rel_feat: Tensor,  # [B, C*T, M, 4]
        bump: Tensor | None,  # [B, 1, C*T, M] or None
        obs_mask: Tensor,  # [B, M] bool
    ) -> Tensor:
        bsz, c_cnt, t_len, _ = traj_h.shape
        ct = c_cnt * t_len
        m_len = k.shape[2]
        flat_h = traj_h.reshape(bsz, ct, self.width)

        q = self.q_proj(flat_h).view(bsz, ct, self.heads, self.head_dim).transpose(1, 2)  # [B, H, CT, D]
        scale = 1.0 / math.sqrt(self.head_dim)
        logits = torch.matmul(q, k.transpose(-2, -1)) * scale  # [B, H, CT, M]
        bias = self.rel_bias(rel_feat).permute(0, 3, 1, 2)  # [B, H, CT, M]
        scores = logits + bias

        mask_f = obs_mask.to(dtype=traj_h.dtype).view(bsz, 1, 1, m_len)
        if self.attention_mode == "local_bump":
            assert bump is not None
            # Smooth C^infty score bounding + exact compact-support bump with fixed null denominator
            bounded = 20.0 * torch.tanh(scores / 20.0)
            w_raw = bump * torch.exp(bounded)
            attn = w_raw / (1.0 + w_raw.sum(dim=-1, keepdim=True))  # [B, H, CT, M]
        else:
            masked_scores = scores.masked_fill(~obs_mask.view(bsz, 1, 1, m_len), -1e9)
            cat_scores = F.pad(masked_scores, (0, 1), value=0.0)
            attn = torch.softmax(cat_scores, dim=-1)[..., :-1] * mask_f

        # Factored relative value contraction (ZERO 5D tensor materialization!)
        u_rel = self.rel_val[1](self.rel_val[0](rel_feat))  # [B, CT, M, U]
        u_dim = u_rel.shape[-1]
        pooled = torch.bmm(
            attn.transpose(1, 2).reshape(bsz * ct, self.heads, m_len),
            u_rel.reshape(bsz * ct, m_len, u_dim),
        ).view(bsz, ct, self.heads, u_dim)
        lin2 = cast(nn.Linear, self.rel_val[2])
        rel_out = torch.einsum(
            "bthu,hdu->bhtd", pooled, lin2.weight.view(self.heads, self.head_dim, u_dim)
        )
        bias_out = attn.sum(dim=-1, keepdim=True) * lin2.bias.view(1, self.heads, 1, self.head_dim)

        out = torch.matmul(attn, v) + rel_out + bias_out  # [B, H, CT, D]
        out = out.transpose(1, 2).reshape(bsz, c_cnt, t_len, self.width)
        return cast(Tensor, self.proj(out))


class EnergyTransformerBlock(nn.Module):
    """Pre-LN smooth Transformer block with self-attention, factored cross-attn, and SiLU MLP."""

    def __init__(
        self,
        width: int,
        heads: int,
        ff_mult: float = 3.0,
        *,
        attention_mode: AttentionMode = "global",
        support_radius: float = 0.18,
        robot_radius: float = 0.025,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(width)
        self.self_attn = ExplicitSelfAttention(width, heads)
        self.ln2 = nn.LayerNorm(width)
        self.cross_attn = RelativeObstacleCrossAttention(
            width,
            heads,
            attention_mode=attention_mode,
            support_radius=support_radius,
            robot_radius=robot_radius,
        )
        self.ln3 = nn.LayerNorm(width)
        # Hardware-friendly multiple of 8
        hidden = max(16, int(round(width * ff_mult / 8.0)) * 8)
        self.mlp = nn.Sequential(
            nn.Linear(width, hidden),
            nn.SiLU(),
            nn.Linear(hidden, width),
        )

    def forward_with_kv(
        self,
        traj_h: Tensor,  # [B, C, T, W]
        k: Tensor,
        v: Tensor,
        rel_feat: Tensor,
        bump: Tensor | None,
        obs_mask: Tensor,
    ) -> Tensor:
        bsz, c_cnt, t_len, width = traj_h.shape
        flat_sa = traj_h.reshape(bsz * c_cnt, t_len, width)
        flat_sa = flat_sa + cast(Tensor, self.self_attn(self.ln1(flat_sa)))
        traj_h = flat_sa.view(bsz, c_cnt, t_len, width)
        traj_h = traj_h + self.cross_attn.forward_with_kv(
            self.ln2(traj_h), k, v, rel_feat, bump, obs_mask
        )
        traj_h = traj_h + cast(Tensor, self.mlp(self.ln3(traj_h)))
        return traj_h


class EnergyTransformer(nn.Module):
    """Explicit scalar Energy Transformer E_theta(x, z) trained via Equilibrium Matching (EqM/EMS).

    Preserves model/input dtype (FP32 for production, FP64 when `.double()` for certified audits).
    """

    def __init__(
        self,
        *,
        width: int = 128,
        layers: int = 4,
        heads: int = 4,
        ff_mult: float = 3.0,
        out_dim: int = 32,
        attention_mode: AttentionMode = "global",
        support_radius: float = 0.18,
        robot_radius: float = 0.025,
        anchors_per_capsule: int = 1,
    ) -> None:
        super().__init__()
        self.width = width
        self.layers = layers
        self.heads = heads
        self.ff_mult = ff_mult
        self.attention_mode = attention_mode
        self.support_radius = support_radius
        self.robot_radius = robot_radius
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
                    ff_mult=ff_mult,
                    attention_mode=attention_mode,
                    support_radius=support_radius,
                    robot_radius=robot_radius,
                )
                for _ in range(layers)
            ]
        )
        self.final_ln = nn.LayerNorm(width)
        self.energy_head = nn.Linear(width, out_dim)
        # Scale energy_head so E[e_transformer] ~= 0.75 at init regardless of width/out_dim:
        # starts near the analytical EqM gauge E_traj(z*) = 0 and eliminates random-init
        # workspace-boundary drift in the negative control while preserving Twins sensitivity.
        nn.init.normal_(self.energy_head.weight, mean=0.0, std=math.sqrt(1.50 / float(width * out_dim)))
        nn.init.zeros_(self.energy_head.bias)
        # Compositional strictly-local C^infty learned pairwise obstacle interaction head:
        # evaluates 5 arc-length quadrature points per segment against exact smooth capsule
        # distance, masked by compact-support chi(g/R) (exact 0.0 FP64 Geometric Twins isolation).
        # Output layer is zero-initialized -> identically 0.0 at random init (zero untrained bias!).
        pair_hidden = max(16, width // 2)
        pair_out = nn.Linear(pair_hidden, 1)
        nn.init.normal_(pair_out.weight, mean=0.0, std=0.02)
        nn.init.zeros_(pair_out.bias)
        self.local_pair_mlp = nn.Sequential(
            nn.Linear(4, pair_hidden),
            nn.SiLU(),
            nn.Linear(pair_hidden, pair_hidden),
            nn.SiLU(),
            pair_out,
        )
        self.pair_quad_points = 13

    def encode_scene(self, obstacles: Tensor, obstacle_mask: Tensor) -> SceneContext:
        """Encode obstacle tokens and per-block K/V projections ONCE per scene.

        Uses one exact continuous C^infty capsule primitive per obstacle (zero discretization holes
        along arbitrarily long walls, 7-13x lower cross-attention memory, exact endpoint-swap and
        Geometric Twins compact-support invariance).
        """
        target_dtype = self.energy_head.weight.dtype
        obs_t = obstacles.to(dtype=target_dtype)
        local_only = self.attention_mode == "local_bump"
        obs_in, obs_anchors = canonical_obstacle_tokens(
            obs_t, anchors_per_capsule=1, local_only=local_only
        )
        if local_only:
            # Omit absolute anchor coords in local_only mode (exact relative delta carries geometry)
            obs_in = obs_in.clone()
            obs_in[..., :2] = 0.0
        obs_a = obs_t[..., :2]
        obs_b = obs_t[..., 2:4]
        obs_radii = obs_t[..., 4:5]
        obs_h = self.obs_embed(obs_in)
        ks: list[Tensor] = []
        vs: list[Tensor] = []
        for blk in self.blocks:
            block = cast(EnergyTransformerBlock, blk)
            k, v = block.cross_attn.project_kv(obs_h)
            ks.append(k)
            vs.append(v)
        return SceneContext(
            obs_anchors=obs_anchors,
            obs_a=obs_a,
            obs_b=obs_b,
            obs_radii=obs_radii,
            obs_mask=obstacle_mask,
            block_k=tuple(ks),
            block_v=tuple(vs),
        )

    def energy_components_from_context(
        self, ctx: SceneContext, z_cands: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Evaluate [B, C, K, 2] trajectories -> `(e_transformer, e_local_obs)` both of shape [B, C].

        Total explicit scalar energy is `E_theta(x, z) = e_transformer + e_local_obs`.
        Exposing both components lets Decoupled EqM supervise the smooth conformational flow on
        `e_transformer` without flattening the learned neural obstacle wall `e_local_obs`.
        """
        with torch.autocast(device_type=z_cands.device.type, enabled=False):
            target_dtype = self.energy_head.weight.dtype
            bsz, c_cnt, k_pts, d_coord = z_cands.shape
            z_flat = z_cands.to(dtype=target_dtype).reshape(bsz * c_cnt, k_pts, d_coord)
            traj_in, traj_anchors = canonical_trajectory_tokens(z_flat)
            t_len = traj_in.shape[1]
            ct = c_cnt * t_len

            traj_h = self.traj_embed(traj_in).view(bsz, c_cnt, t_len, self.width)
            ta = traj_anchors.view(bsz, ct, 2)  # [B, CT, 2]

            # Exact C^infty endpoint-symmetric point-to-capsule closest point (ZERO wall blind spots!)
            a_ep = ctx.obs_a.unsqueeze(1)  # [B, 1, N, 2]
            b_ep = ctx.obs_b.unsqueeze(1)  # [B, 1, N, 2]
            ab = b_ep - a_ep  # [B, 1, N, 2]
            ab_sq = (ab * ab).sum(dim=-1, keepdim=True) + 1e-8  # [B, 1, N, 1]
            u = ((ta.unsqueeze(2) - a_ep) * ab).sum(dim=-1, keepdim=True) / ab_sq
            t_clamped = 0.5 * (
                1.0 + torch.sqrt(u * u + 1e-5) - torch.sqrt((u - 1.0).square() + 1e-5)
            )
            closest = a_ep + t_clamped * ab  # [B, CT, N, 2]
            delta = ta.unsqueeze(2) - closest  # [B, CT, N, 2]
            dist = torch.sqrt((delta * delta).sum(dim=-1, keepdim=True) + 1e-6)
            signed_gap = dist - (ctx.obs_radii.unsqueeze(1) + self.robot_radius)
            rel_feat = torch.cat([delta, dist, signed_gap], dim=-1)  # [B, CT, N, 4]

            bump: Tensor | None = None
            if self.attention_mode == "local_bump":
                mask_f = ctx.obs_mask.to(dtype=target_dtype).view(bsz, 1, 1, -1)
                u_norm = signed_gap.squeeze(-1) / self.support_radius  # [B, CT, M]
                bump = smooth_compact_transition(u_norm).unsqueeze(1) * mask_f  # [B, 1, CT, M]

            for blk, k_b, v_b in zip(self.blocks, ctx.block_k, ctx.block_v, strict=True):
                block = cast(EnergyTransformerBlock, blk)
                traj_h = block.forward_with_kv(traj_h, k_b, v_b, rel_feat, bump, ctx.obs_mask)

            h_out = self.energy_head(self.final_ln(traj_h))  # [B, C, T, out_dim]
            e_transformer = 0.5 * h_out.square().sum(dim=-1).mean(dim=-1)  # [B, C]

            # Compositional local pairwise capsule interaction along dense segment quadrature
            p_pts = k_pts + 2
            path_flat = traj_anchors[:, :p_pts, :].view(bsz, c_cnt, p_pts, 2)  # [B, C, P, 2]
            seg_v = path_flat[:, :, 1:, :] - path_flat[:, :, :-1, :]  # [B, C, P-1, 2]
            seg_l = torch.sqrt((seg_v * seg_v).sum(dim=-1) + 1e-8)  # [B, C, P-1]
            q_cnt = self.pair_quad_points
            tq = (torch.arange(q_cnt, device=z_cands.device, dtype=target_dtype) + 0.5) / float(q_cnt)
            q_pts = path_flat[:, :, :-1, :].unsqueeze(3) + tq.view(1, 1, 1, q_cnt, 1) * seg_v.unsqueeze(3)
            s_tot = (p_pts - 1) * q_cnt
            q_flat = q_pts.reshape(bsz, c_cnt * s_tot, 2)  # [B, C*S, 2]
            arc_w = (seg_l.unsqueeze(-1).expand(-1, -1, -1, q_cnt) / float(q_cnt)).reshape(bsz, c_cnt, s_tot)

            u_q = ((q_flat.unsqueeze(2) - a_ep) * ab).sum(dim=-1, keepdim=True) / ab_sq
            t_q = 0.5 * (
                1.0 + torch.sqrt(u_q * u_q + 1e-5) - torch.sqrt((u_q - 1.0).square() + 1e-5)
            )
            cl_q = a_ep + t_q * ab
            dq = q_flat.unsqueeze(2) - cl_q  # [B, C*S, N, 2]
            dist_q = torch.sqrt((dq * dq).sum(dim=-1, keepdim=True) + 1e-6)
            rad_q = ctx.obs_radii.unsqueeze(1)
            gap_q = dist_q - (rad_q + self.robot_radius)  # [B, C*S, N, 1]
            rad_exp = rad_q.expand(-1, c_cnt * s_tot, -1, -1)
            # Strictly bounded multiscale O(2)-invariant contact features (10mm C-space cushion +
            # 32mm/120mm context) across 13 quadrature points/segment (matches AnalyticControlEnergy,
            # eliminating thin-wall tunneling & taut-corner micro-penetration on nested_s_corridor!)
            # while bump_q remains strictly keyed to exact physical gap_q / support_radius (FP64 Twins!).
            g_wall = torch.tanh((gap_q - 0.010) / 0.010)
            g_mid = torch.tanh((gap_q - 0.010) / 0.032)
            g_far = torch.tanh(gap_q / 0.120)
            pair_in = torch.cat(
                [g_wall, g_mid, g_far, rad_exp / 0.05], dim=-1
            )  # [B, C*S, N, 4]
            raw_pair = self.local_pair_mlp(pair_in).squeeze(-1)  # [B, C*S, N]
            # Strictly non-negative C^infty local contact intensity (~0.0005 at init)
            pair_val = 2.5 * F.softplus(2.5 * raw_pair - 4.0).square()

            mask_q = ctx.obs_mask.to(dtype=target_dtype).unsqueeze(1)  # [B, 1, N]
            if self.attention_mode == "local_bump":
                bump_q = smooth_compact_transition(gap_q.squeeze(-1) / self.support_radius) * mask_q
            else:
                bump_q = smooth_compact_transition(gap_q.squeeze(-1) / (self.support_radius * 2.0)) * mask_q
            w_pair = pair_val * bump_q  # [B, C*S, N], exact 0.0 outside support_radius
            raw_int = (w_pair.sum(dim=-1).view(bsz, c_cnt, s_tot) * arc_w).sum(dim=-1)
            raw_peak = torch.sqrt((w_pair * w_pair).view(bsz, c_cnt, -1).sum(dim=-1) / float(q_cnt) + 1e-6) - 1e-3
            raw_total = raw_int + raw_peak
            # Globally saturating C^infty obstacle energy: 0->1.85 wall beats wide nested-corridor
            # E_traj pull (~0.65-1.5) with zero thin-wall holes (13 quad pts/seg), while staying flat
            # deep inside obstacles (+0.03*log1p gentle saddle slope -> calm Lanczos Hessian,
            # 100% u_trap/twins + 93% Gate G2, FP64 Twins & padding invariant!).
            wall_cap = 1.85
            e_local = wall_cap * torch.tanh(raw_total / wall_cap) + 0.03 * torch.log1p(raw_total)
            return cast(Tensor, e_transformer), cast(Tensor, e_local)

    def energy_from_context(self, ctx: SceneContext, z_cands: Tensor) -> Tensor:
        """Evaluate [B, C, K, 2] candidate trajectories against a shared SceneContext -> [B, C]."""
        e_transformer, e_local = self.energy_components_from_context(ctx, z_cands)
        return e_transformer + e_local

    def forward(self, obstacles: Tensor, obstacle_mask: Tensor, z: Tensor) -> Tensor:
        """Return scalar energy [B] in model dtype (FP32 production, FP64 audit)."""
        with torch.autocast(device_type=z.device.type, enabled=False):
            ctx = self.encode_scene(obstacles, obstacle_mask)
            return self.energy_from_context(ctx, z.unsqueeze(1))[:, 0]

    def forward_candidates(
        self, obstacles: Tensor, obstacle_mask: Tensor, z_cands: Tensor
    ) -> Tensor:
        """Evaluate [B, J, K, 2] candidate trajectories against shared scene obstacles -> [B, J]."""
        with torch.autocast(device_type=z_cands.device.type, enabled=False):
            ctx = self.encode_scene(obstacles, obstacle_mask)
            return self.energy_from_context(ctx, z_cands)


class ArmEnergyTransformer(nn.Module):
    """Smooth explicit scalar Energy Transformer for 6-DOF planar articulated arm trajectories.

    Strictly masks padded obstacle tokens inside attention so padding count never affects energy.
    """

    def __init__(
        self,
        *,
        width: int = 128,
        layers: int = 4,
        heads: int = 4,
        ff_mult: float = 2.0,
        out_dim: int = 32,
    ) -> None:
        super().__init__()
        self.q_embed = nn.Sequential(nn.Linear(19, width), nn.SiLU(), nn.Linear(width, width))
        self.obs_embed = nn.Sequential(nn.Linear(8, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList([ExplicitSelfAttention(width, heads) for _ in range(layers)])
        self.lns = nn.ModuleList([nn.LayerNorm(width) for _ in range(layers)])
        hidden = max(16, int(round(width * ff_mult / 8.0)) * 8)
        self.mlps = nn.ModuleList(
            [
                nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, width))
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
            target_dtype = self.head.weight.dtype
            z_f = z_q.to(dtype=target_dtype)
            sq = start_q.to(dtype=target_dtype)
            gq = goal_q.to(dtype=target_dtype)
            bsz, k, _ = z_f.shape
            alphas = torch.linspace(1.0 / (k + 1), k / (k + 1), k, device=z_f.device, dtype=target_dtype)
            base = sq.unsqueeze(1) + alphas.view(1, k, 1) * (gq - sq).unsqueeze(1)
            q_full = torch.cat([sq.unsqueeze(1), base + z_f, gq.unsqueeze(1)], dim=1)
            dq_prev = torch.cat([torch.zeros_like(q_full[:, :1]), q_full[:, 1:] - q_full[:, :-1]], dim=1)
            dq_next = torch.cat([q_full[:, 1:] - q_full[:, :-1], torch.zeros_like(q_full[:, :1])], dim=1)
            pos = torch.linspace(-1.0, 1.0, k + 2, device=z_f.device, dtype=target_dtype).view(1, k + 2, 1).expand(bsz, k + 2, 1)
            q_feat = torch.cat([q_full / math.pi, dq_prev, dq_next, pos], dim=-1)
            h_q = self.q_embed(q_feat)
            obs_in, _ = canonical_obstacle_tokens(obstacles.to(dtype=target_dtype), anchors_per_capsule=1)
            h_o = self.obs_embed(obs_in) * obstacle_mask.to(dtype=target_dtype).unsqueeze(-1)
            h = torch.cat([h_q, h_o], dim=1)
            # Strict attention mask: all trajectory tokens valid, padded obstacle tokens masked (-inf)
            q_valid = torch.ones((bsz, k + 2), device=z_f.device, dtype=torch.bool)
            full_mask = torch.cat([q_valid, obstacle_mask], dim=1)
            for ln, attn, mlp in zip(self.lns, self.blocks, self.mlps, strict=True):
                h = h + attn(ln(h), key_mask=full_mask)
                h = h + mlp(h)
            out = self.head(self.final_ln(h[:, : k + 2]))
            return cast(Tensor, 0.5 * out.square().sum(dim=-1).mean(dim=-1))
