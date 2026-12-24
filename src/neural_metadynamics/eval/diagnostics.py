"""Adversarial integrity diagnostics: Gate G2 (search vs model failure), NN-Retrieval, and Haar O(D)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from neural_metadynamics.data.generate import TrajectoryDataset
from neural_metadynamics.envs.scene import Scene2D
from neural_metadynamics.eval.crucial_cloning import quench_to_basin
from neural_metadynamics.inference.budget import OracleBudgetCounter
from neural_metadynamics.inference.oracle import InstrumentedEnergyOracle
from neural_metadynamics.inference.solvers import SolverConfig, run_solver, verify_canonical_z


@dataclass(frozen=True, slots=True)
class GateG2Report:
    """Separates search failures (E_theta ranks a relaxed valid ref below stuck point) from model failures."""

    total_scenes: int
    base_gd_solved: int
    total_failed_scenes: int
    search_failures: int
    model_failures: int
    unresolved_references: int
    search_failure_fraction: float
    passes_70pct_gate: bool


def diagnose_search_vs_model_failures(
    model: nn.Module,
    scenes: list[Scene2D],
    stuck_zs: list[Tensor],
    expert_zs_list: Sequence[Sequence[Tensor] | Tensor],
    *,
    clearance_eps: float = 1e-5,
    device: torch.device | None = None,
) -> GateG2Report:
    """Audit Gate G2: >= 70% of base GD failures must be search failures before memory tests.

    Evaluates ALL available certified references per failed scene via deterministic L-BFGS quench.
    """
    dev = device or torch.device("cpu")
    dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.float32)
    search_fail = 0
    model_fail = 0
    unresolved = 0

    for sc, z_stuck, refs in zip(scenes, stuck_zs, expert_zs_list, strict=True):
        obs = torch.tensor(sc.to_canonical_obstacles(), dtype=dtype, device=dev).unsqueeze(0)
        mask = torch.ones((1, sc.obstacles.shape[0]), dtype=torch.bool, device=dev)
        ref_list = [refs] if isinstance(refs, Tensor) else list(refs)
        with torch.no_grad():
            e_stuck = float(model(obs, mask, z_stuck.to(device=dev, dtype=dtype)).item())

        found_lower_valid = False
        any_converged = False
        for z_ref in ref_list:
            q_ref = quench_to_basin(model, obs, mask, z_ref.to(device=dev, dtype=dtype), scene=sc, max_evals=96)
            if q_ref.converged:
                any_converged = True
            ref_valid, _ = verify_canonical_z(sc, q_ref.attractor, clearance_eps=clearance_eps)
            if ref_valid and q_ref.energy < e_stuck:
                found_lower_valid = True
                break
        if found_lower_valid:
            search_fail += 1
        else:
            model_fail += 1
            if not any_converged:
                unresolved += 1

    tot = search_fail + model_fail
    frac = search_fail / float(max(1, tot))
    return GateG2Report(
        total_scenes=tot,
        base_gd_solved=0,
        total_failed_scenes=tot,
        search_failures=search_fail,
        model_failures=model_fail,
        unresolved_references=unresolved,
        search_failure_fraction=frac,
        passes_70pct_gate=(frac >= 0.70),
    )


def run_automated_gate_g2(
    model: nn.Module,
    val_ds: TrajectoryDataset,
    *,
    max_work: float = 256.0,
    max_steps: int = 200,
    cfg: SolverConfig | None = None,
    device: torch.device | None = None,
) -> GateG2Report:
    """End-to-end automated Gate G2 qualification runner on a validation TrajectoryDataset."""
    dev = device or torch.device("cpu")
    cfg = cfg or SolverConfig()
    dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.float32)

    # Group all expert trajectories by scene root
    root_refs: dict[int, list[Tensor]] = {}
    for row_i, root_i in enumerate(val_ds.row_to_root_idx.tolist()):
        root_refs.setdefault(root_i, []).append(
            torch.from_numpy(val_ds.clean_z[row_i]).unsqueeze(0).to(dtype=dtype)
        )

    failed_scenes: list[Scene2D] = []
    stuck_zs: list[Tensor] = []
    refs_for_failed: list[list[Tensor]] = []
    gd_solved = 0
    k_pts = int(val_ds.clean_z.shape[1])

    for root_i, sc in enumerate(val_ds.scenes):
        refs = root_refs.get(root_i, [])
        if not refs:
            continue
        obs = torch.tensor(sc.to_canonical_obstacles(), dtype=dtype, device=dev).unsqueeze(0)
        mask = torch.ones((1, sc.obstacles.shape[0]), dtype=torch.bool, device=dev)
        budget = OracleBudgetCounter(max_work=max_work)
        oracle = InstrumentedEnergyOracle(model, obs, mask, budget)
        z0 = torch.zeros((1, k_pts, 2), dtype=dtype, device=dev)
        res = run_solver("ems_gd", sc, oracle, z0, cfg=cfg, seed=101 + root_i, max_steps=max_steps)
        if res.solved:
            gd_solved += 1
        else:
            failed_scenes.append(sc)
            stuck_zs.append(res.final_z)
            refs_for_failed.append(refs)

    if not failed_scenes:
        return GateG2Report(
            total_scenes=len(val_ds.scenes),
            base_gd_solved=gd_solved,
            total_failed_scenes=0,
            search_failures=0,
            model_failures=0,
            unresolved_references=0,
            search_failure_fraction=1.0,
            passes_70pct_gate=True,
        )

    rep = diagnose_search_vs_model_failures(
        model, failed_scenes, stuck_zs, refs_for_failed, clearance_eps=cfg.clearance_eps, device=dev
    )
    return GateG2Report(
        total_scenes=len(val_ds.scenes),
        base_gd_solved=gd_solved,
        total_failed_scenes=rep.total_failed_scenes,
        search_failures=rep.search_failures,
        model_failures=rep.model_failures,
        unresolved_references=rep.unresolved_references,
        search_failure_fraction=rep.search_failure_fraction,
        passes_70pct_gate=rep.passes_70pct_gate,
    )


def evaluate_nn_retrieval_control(
    train_ds: TrajectoryDataset,
    eval_scenes: list[Scene2D],
    *,
    clearance_eps: float = 1e-5,
) -> float:
    """Anti-memorization control (Gate G4): copy closest canonical training scene's expert trajectory."""
    tr_obs = train_ds.canonical_obstacles
    tr_mask = train_ds.obstacle_masks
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
        ok, _ = verify_canonical_z(sc, z_copy, clearance_eps=clearance_eps)
        solved += int(ok)
    return solved / float(max(1, len(eval_scenes)))


class HaarOrthogonalEnergyWrapper(nn.Module):
    """Hidden Haar-distributed Q in O(D) reparameterization y = Q z killing coordinate shortcuts."""

    def __init__(self, base_model: nn.Module, dim: int, *, seed: int = 2026) -> None:
        super().__init__()
        self.base_model = base_model
        gen = torch.Generator().manual_seed(seed)
        g_mat = torch.randn((dim, dim), dtype=torch.float64, generator=gen)
        q_mat, r_mat = torch.linalg.qr(g_mat)
        signs = torch.sign(torch.diag(r_mat))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        self.register_buffer("q_orth", (q_mat * signs.unsqueeze(0)).float())

    def to_optimizer_coords(self, z: Tensor) -> Tensor:
        q = cast(Tensor, self.q_orth).to(device=z.device, dtype=z.dtype)
        return (z.reshape(z.shape[0], -1) @ q.T).view_as(z)

    def to_physical_coords(self, y: Tensor) -> Tensor:
        q = cast(Tensor, self.q_orth).to(device=y.device, dtype=y.dtype)
        return (y.reshape(y.shape[0], -1) @ q).view_as(y)

    def forward(self, obstacles: Tensor, obstacle_mask: Tensor, y: Tensor) -> Tensor:
        z = self.to_physical_coords(y)
        return self.base_model(obstacles, obstacle_mask, z)  # type: ignore[no-any-return]
