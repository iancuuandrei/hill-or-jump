"""Instrumented FP32 energy oracle enforcing strict OracleBudgetCounter accounting."""

from __future__ import annotations

from typing import Protocol, cast

import torch
import torch.nn as nn
from torch import Tensor

from neural_metadynamics.inference.budget import OracleBudgetCounter


class HVPFunc(Protocol):
    """Typed callable for cached-graph Hessian-vector products."""

    def __call__(self, v: Tensor, *, retain: bool = True) -> Tensor: ...


class InstrumentedEnergyOracle:
    """Single authorized gateway from inference solvers to a frozen scalar energy model."""

    def __init__(
        self,
        model: nn.Module,
        obstacles: Tensor,
        obstacle_mask: Tensor,
        budget: OracleBudgetCounter,
    ) -> None:
        self.model = model
        self.obstacles = obstacles.detach().float()
        self.obstacle_mask = obstacle_mask.detach()
        self.budget = budget

    def energy(self, z: Tensor, *, strict: bool = True) -> Tensor:
        """Evaluate scalar energy E(x, z) for [B, K, d] -> [B] (charges B energy rows)."""
        bsz = int(z.shape[0])
        self.budget.charge(energy=bsz, strict=strict)
        with torch.no_grad(), torch.autocast(device_type=z.device.type, enabled=False):
            obs = self._expand_obs(bsz, z.device)
            mask = self._expand_mask(bsz, z.device)
            return cast(Tensor, self.model(obs, mask, z.float())).detach()

    def energy_and_grad(
        self, z: Tensor, *, create_graph: bool = False, strict: bool = True
    ) -> tuple[Tensor, Tensor]:
        """Evaluate E(x, z) and grad_z E(x, z) (charges B energy + B gradient rows)."""
        bsz = int(z.shape[0])
        self.budget.charge(energy=bsz, gradient=bsz, strict=strict)
        with torch.autocast(device_type=z.device.type, enabled=False):
            z_req = z.detach().float().requires_grad_(True)
            obs = self._expand_obs(bsz, z.device)
            mask = self._expand_mask(bsz, z.device)
            e = cast(Tensor, self.model(obs, mask, z_req))
            g = torch.autograd.grad(e.sum(), z_req, create_graph=create_graph)[0]
            if create_graph:
                return e, g
            return e.detach(), g.detach()

    def hvp_context(
        self, z: Tensor, *, strict: bool = True
    ) -> tuple[Tensor, Tensor, HVPFunc]:
        """Build a cached-graph gradient context so each HVP costs only B HVP rows."""
        bsz = int(z.shape[0])
        self.budget.charge(energy=bsz, gradient=bsz, strict=strict)
        with torch.autocast(device_type=z.device.type, enabled=False):
            z_req = z.detach().float().requires_grad_(True)
            obs = self._expand_obs(bsz, z.device)
            mask = self._expand_mask(bsz, z.device)
            e = cast(Tensor, self.model(obs, mask, z_req))
            g = torch.autograd.grad(e.sum(), z_req, create_graph=True)[0]

        def hvp_fn(v: Tensor, *, retain: bool = True) -> Tensor:
            self.budget.charge(hvp=bsz, strict=strict)
            with torch.autocast(device_type=z_req.device.type, enabled=False):
                hv = torch.autograd.grad(
                    g,
                    z_req,
                    grad_outputs=v.detach().float().reshape_as(z_req),
                    retain_graph=retain,
                )[0]
            return hv.detach()

        return e.detach(), g.detach(), hvp_fn

    def _expand_obs(self, bsz: int, device: torch.device) -> Tensor:
        obs = self.obstacles.to(device)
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
