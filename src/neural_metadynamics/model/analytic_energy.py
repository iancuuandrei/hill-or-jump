"""Smooth C^infty analytic control energy separating representation error from optimization error."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from neural_metadynamics.model.energy_transformer import smooth_compact_transition


class AnalyticControlEnergy(nn.Module):
    """Strictly C^infty analytic energy E_analytic(x, z) using fixed quadrature & smooth barriers.

    Preserves input dtype (FP32 production, FP64 certified Twins/Hessian audits).
    """

    def __init__(
        self,
        *,
        w_stretch: float = 0.25,
        w_bend: float = 0.12,
        w_obstacle: float = 3.0,
        w_bounds: float = 1.5,
        robot_radius: float = 0.025,
        quad_points: int = 5,
        capsule_samples: int = 9,
        barrier_scale: float = 0.12,
        compact_support_radius: float | None = None,
        bound_limit: float = 1.25,
    ) -> None:
        super().__init__()
        self.w_stretch = w_stretch
        self.w_bend = w_bend
        self.w_obstacle = w_obstacle
        self.w_bounds = w_bounds
        self.robot_radius = robot_radius
        self.quad_points = quad_points
        self.capsule_samples = capsule_samples
        self.barrier_scale = barrier_scale
        self.compact_support_radius = compact_support_radius
        self.bound_limit = bound_limit

    def forward(self, obstacles: Tensor, obstacle_mask: Tensor, z: Tensor) -> Tensor:
        with torch.autocast(device_type=z.device.type, enabled=False):
            dtype = z.dtype if z.dtype in (torch.float32, torch.float64) else torch.float32
            z_f = z.to(dtype=dtype)
            obs_f = obstacles.to(dtype=dtype)
            bsz, k, _ = z_f.shape
            device = z_f.device

            alphas = torch.linspace(1.0 / (k + 1), k / (k + 1), k, device=device, dtype=dtype)
            base_x = -1.0 + 2.0 * alphas
            base = torch.stack([base_x, torch.zeros_like(base_x)], dim=-1)[None, :, :]
            start = torch.tensor([-1.0, 0.0], device=device, dtype=dtype).view(1, 1, 2).expand(bsz, 1, 2)
            goal = torch.tensor([1.0, 0.0], device=device, dtype=dtype).view(1, 1, 2).expand(bsz, 1, 2)
            path = torch.cat([start, base + z_f, goal], dim=1)  # [B, P, 2]

            seg = path[:, 1:] - path[:, :-1]
            e_stretch = seg.square().sum(dim=-1).mean(dim=-1)
            bend = path[:, 2:] - 2.0 * path[:, 1:-1] + path[:, :-2]
            e_bend = bend.square().sum(dim=-1).mean(dim=-1)

            tq = torch.linspace(0.1, 0.9, self.quad_points, device=device, dtype=dtype)
            pts = path[:, :-1].unsqueeze(2) + tq.view(1, 1, -1, 1) * seg.unsqueeze(2)
            pts = pts.reshape(bsz, -1, 2)

            tc = torch.linspace(0.0, 1.0, self.capsule_samples, device=device, dtype=dtype)
            a = obs_f[..., :2]
            b = obs_f[..., 2:4]
            c_pts = a.unsqueeze(2) + tc.view(1, 1, -1, 1) * (b - a).unsqueeze(2)
            c_pts = c_pts.reshape(bsz, -1, 2)
            c_rad = obs_f[..., 4:5].unsqueeze(2).expand(-1, -1, self.capsule_samples, -1).reshape(bsz, -1)
            c_mask = obstacle_mask.unsqueeze(-1).expand(-1, -1, self.capsule_samples).reshape(bsz, -1).to(dtype=dtype)

            delta = pts.unsqueeze(2) - c_pts.unsqueeze(1)
            dist = torch.sqrt((delta * delta).sum(dim=-1) + 1e-6)
            clearance = dist - (c_rad.unsqueeze(1) + self.robot_radius)

            if self.compact_support_radius is not None:
                # Strictly C^infty compactly supported barrier vanishing identically for clearance >= R
                bump = smooth_compact_transition(clearance / self.compact_support_radius)
                pen_in = F.softplus(-clearance / self.barrier_scale, beta=2.0).square()
                barrier = bump * (1.0 + pen_in)
            else:
                barrier = torch.exp(-clearance / self.barrier_scale)

            e_obs = (barrier * c_mask.unsqueeze(1)).sum(dim=-1).mean(dim=-1) / float(self.capsule_samples)

            # Paired smooth C^infty one-sided boundary walls (no abs() kink at 0!)
            lim = self.bound_limit - 0.05
            ex_pos = F.softplus((path - lim) * 12.0) / 12.0
            ex_neg = F.softplus((-path - lim) * 12.0) / 12.0
            e_bnd = (ex_pos.square() + ex_neg.square()).sum(dim=-1).mean(dim=-1)

            return (
                self.w_stretch * e_stretch
                + self.w_bend * e_bend
                + self.w_obstacle * e_obs
                + self.w_bounds * e_bnd
            )
