"""Instrumented energy oracle with cached SceneContext, dtype preservation, and Haar adapter."""

from __future__ import annotations

from typing import Protocol, cast

import torch
import torch.nn as nn
from torch import Tensor

from neural_metadynamics.inference.budget import OracleBudgetCounter
from neural_metadynamics.model.analytic_energy import AnalyticControlEnergy
from neural_metadynamics.model.energy_transformer import EnergyTransformer, SceneContext


class HVPFunc(Protocol):
    """Typed callable for cached-graph Hessian-vector products."""

    def __call__(self, v: Tensor, *, retain: bool = True) -> Tensor: ...


def _infer_model_dtype(model: nn.Module, fallback: torch.dtype) -> torch.dtype:
    for p in model.parameters():
        if p.is_floating_point():
            return p.dtype
    return fallback if fallback in (torch.float32, torch.float64) else torch.float32


class InstrumentedEnergyOracle:
    """Single authorized gateway from inference solvers to a frozen scalar energy model.

    Automatically caches `SceneContext` when wrapping an `EnergyTransformer` (eliminating redundant
    obstacle K/V projections across all descent steps and nonlocal probes) and preserves model dtype
    (FP32 production or FP64 certified audit).
    """

    def __init__(
        self,
        model: nn.Module,
        obstacles: Tensor,
        obstacle_mask: Tensor,
        budget: OracleBudgetCounter,
        *,
        canonical_robot_radius: float | None = None,
    ) -> None:
        self.model = model
        self.dtype = _infer_model_dtype(model, obstacles.dtype)
        self.obstacles = obstacles.detach().to(dtype=self.dtype)
        self.obstacle_mask = obstacle_mask.detach()
        self.budget = budget
        self.canonical_robot_radius = canonical_robot_radius
        self._scene_ctx: SceneContext | None = None
        if isinstance(model, EnergyTransformer) and self.obstacles.shape[0] == 1:
            with torch.no_grad():
                self._scene_ctx = model.encode_scene(self.obstacles, self.obstacle_mask)

    def _eval_model(self, z: Tensor) -> Tensor:
        bsz = int(z.shape[0])
        if self._scene_ctx is not None and isinstance(self.model, EnergyTransformer):
            ctx = self._scene_ctx
            if ctx.obs_anchors.device != z.device:
                with torch.no_grad():
                    self._scene_ctx = self.model.encode_scene(
                        self.obstacles.to(z.device), self.obstacle_mask.to(z.device)
                    )
                    ctx = self._scene_ctx
            # Evaluate all B candidate trajectories against the single cached scene context!
            return self.model.energy_from_context(ctx, z.unsqueeze(0))[0]
        obs = self._expand_obs(bsz, z.device)
        mask = self._expand_mask(bsz, z.device)
        if self.canonical_robot_radius is not None and (
            isinstance(self.model, AnalyticControlEnergy)
            or isinstance(getattr(self.model, "base_model", None), AnalyticControlEnergy)
        ):
            return cast(
                Tensor,
                self.model(obs, mask, z, canonical_robot_radius=self.canonical_robot_radius),
            )
        return cast(Tensor, self.model(obs, mask, z))

    def energy(self, z: Tensor, *, strict: bool = True) -> Tensor:
        """Evaluate scalar energy E(x, z) for [B, K, d] -> [B] (charges B energy rows)."""
        bsz = int(z.shape[0])
        self.budget.charge(energy=bsz, strict=strict)
        with torch.no_grad(), torch.autocast(device_type=z.device.type, enabled=False):
            return self._eval_model(z.to(dtype=self.dtype)).detach()

    def energy_and_grad(
        self, z: Tensor, *, create_graph: bool = False, strict: bool = True
    ) -> tuple[Tensor, Tensor]:
        """Evaluate E(x, z) and grad_z E(x, z) (charges B energy + B gradient rows)."""
        bsz = int(z.shape[0])
        self.budget.charge(energy=bsz, gradient=bsz, joint_eg=bsz, strict=strict)
        with torch.autocast(device_type=z.device.type, enabled=False):
            z_req = z.detach().to(dtype=self.dtype).requires_grad_(True)
            e = self._eval_model(z_req)
            g = torch.autograd.grad(e.sum(), z_req, create_graph=create_graph)[0]
            if create_graph:
                return e, g
            return e.detach(), g.detach()

    def hvp_context(
        self, z: Tensor, *, strict: bool = True
    ) -> tuple[Tensor, Tensor, HVPFunc]:
        """Build a cached-graph gradient context so each HVP costs only B HVP rows."""
        bsz = int(z.shape[0])
        self.budget.charge(energy=bsz, gradient=bsz, joint_eg=bsz, strict=strict)
        with torch.autocast(device_type=z.device.type, enabled=False):
            z_req = z.detach().to(dtype=self.dtype).requires_grad_(True)
            e = self._eval_model(z_req)
            g = torch.autograd.grad(e.sum(), z_req, create_graph=True)[0]

        def hvp_fn(v: Tensor, *, retain: bool = True) -> Tensor:
            self.budget.charge(hvp=bsz, strict=strict)
            with torch.autocast(device_type=z_req.device.type, enabled=False):
                hv = torch.autograd.grad(
                    g,
                    z_req,
                    grad_outputs=v.detach().to(dtype=self.dtype).reshape_as(z_req),
                    retain_graph=retain,
                )[0]
            return hv.detach()

        return e.detach(), g.detach(), hvp_fn

    def _expand_obs(self, bsz: int, device: torch.device) -> Tensor:
        obs = self.obstacles.to(device=device, dtype=self.dtype)
        if obs.shape[0] == bsz:
            return obs
        if obs.shape[0] == 1:
            return obs.expand(bsz, -1, -1)
        raise ValueError(f"Obstacle batch {obs.shape[0]} incompatible with z batch {bsz}")

    def _expand_mask(self, bsz: int, device: torch.device) -> Tensor:
        mask = self.obstacle_mask.to(device)
        if mask.shape[0] == bsz:
            return mask
        if mask.shape[0] == 1:
            return mask.expand(bsz, -1)
        raise ValueError(f"Mask batch {mask.shape[0]} incompatible with z batch {bsz}")
