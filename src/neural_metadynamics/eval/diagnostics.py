"""Adversarial integrity diagnostics: Gate G2 (search vs model failure), NN-Retrieval, and Haar O(D)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from neural_metadynamics.data.generate import TrajectoryDataset
from neural_metadynamics.envs.scene import Scene2D
from neural_metadynamics.eval.crucial_cloning import relax_to_basin_attractor
from neural_metadynamics.inference.solvers import verify_canonical_z


@dataclass(frozen=True, slots=True)
class GateG2Report:
    """Separates search failures (E_theta ranks a valid ref below stuck point) from model failures."""

    total_failed_scenes: int
    search_failures: int
    model_failures: int
    search_failure_fraction: float
    passes_70pct_gate: bool


def diagnose_search_vs_model_failures(
    model: nn.Module,
    scenes: list[Scene2D],
    stuck_zs: list[Tensor],
    expert_zs: list[Tensor],
    *,
    device: torch.device | None = None,
) -> GateG2Report:
    """Audit Gate G2: >= 70% of base GD failures must be search failures before memory tests."""
    dev = device or torch.device("cpu")
    search_fail = 0
    model_fail = 0
    for sc, z_stuck, z_ref in zip(scenes, stuck_zs, expert_zs, strict=True):
        obs = torch.tensor(sc.to_canonical_obstacles(), dtype=torch.float32, device=dev).unsqueeze(0)
        mask = torch.ones((1, sc.obstacles.shape[0]), dtype=torch.bool, device=dev)
        z_ref_rel = relax_to_basin_attractor(model, obs, mask, z_ref.to(dev), steps=25)
        ref_valid, _ = verify_canonical_z(sc, z_ref_rel)
        with torch.no_grad():
            e_stuck = float(model(obs, mask, z_stuck.to(dev)).item())
            e_ref = float(model(obs, mask, z_ref_rel).item())
        if ref_valid and e_ref < e_stuck:
            search_fail += 1
        else:
            model_fail += 1
    tot = search_fail + model_fail
    frac = search_fail / float(max(1, tot))
    return GateG2Report(
        total_failed_scenes=tot,
        search_failures=search_fail,
        model_failures=model_fail,
        search_failure_fraction=frac,
        passes_70pct_gate=(frac >= 0.70),
    )


def evaluate_nn_retrieval_control(
    train_ds: TrajectoryDataset,
    eval_scenes: list[Scene2D],
) -> float:
    """Anti-memorization control (Gate G4): copy closest canonical training scene's expert trajectory."""
    tr_obs = train_ds.canonical_obstacles  # [N_tr, M_tr, 5]
    tr_mask = train_ds.obstacle_masks  # [N_tr, M_tr]
    # Compact permutation-invariant obstacle summary per training example: mean + std of active obs
    tr_feats = np.zeros((tr_obs.shape[0], 10), dtype=np.float64)
    for i in range(tr_obs.shape[0]):
        active = tr_obs[i, tr_mask[i]]
        if active.shape[0] > 0:
            tr_feats[i, :5] = active.mean(axis=0)
            tr_feats[i, 5:] = active.std(axis=0)

    solved = 0
    for sc in eval_scenes:
        c_obs = sc.to_canonical_obstacles()
        feat = np.zeros(10, dtype=np.float64)
        if c_obs.shape[0] > 0:
            feat[:5] = c_obs.mean(axis=0)
            feat[5:] = c_obs.std(axis=0)
        nn_idx = int(np.argmin(np.linalg.norm(tr_feats - feat[None, :], axis=1)))
        z_copy = torch.from_numpy(train_ds.clean_z[nn_idx]).unsqueeze(0)
        ok, _ = verify_canonical_z(sc, z_copy)
        solved += int(ok)
    return solved / float(max(1, len(eval_scenes)))


class HaarOrthogonalEnergyWrapper(nn.Module):
    """Hidden Haar-distributed Q in O(D) reparameterization y = Q z killing coordinate shortcuts."""

    def __init__(self, base_model: nn.Module, dim: int, *, seed: int = 2026) -> None:
        super().__init__()
        self.base_model = base_model
        gen = torch.Generator().manual_seed(seed)
        g_mat = torch.randn((dim, dim), dtype=torch.float32, generator=gen)
        q_mat, r_mat = torch.linalg.qr(g_mat)
        signs = torch.sign(torch.diag(r_mat))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        self.register_buffer("q_orth", q_mat * signs.unsqueeze(0))

    def to_optimizer_coords(self, z: Tensor) -> Tensor:
        q: Tensor = self.q_orth  # type: ignore[assignment]
        return (z.reshape(z.shape[0], -1) @ q.T).view_as(z)

    def to_physical_coords(self, y: Tensor) -> Tensor:
        q: Tensor = self.q_orth  # type: ignore[assignment]
        return (y.reshape(y.shape[0], -1) @ q).view_as(y)

    def forward(self, obstacles: Tensor, obstacle_mask: Tensor, y: Tensor) -> Tensor:
        z = self.to_physical_coords(y)
        return self.base_model(obstacles, obstacle_mask, z)  # type: ignore[no-any-return]
