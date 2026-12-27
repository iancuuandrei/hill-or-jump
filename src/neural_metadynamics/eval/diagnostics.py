"""Adversarial integrity diagnostics: Gate G2 (search vs model), Gate G3 (kick shortcut),
Gate G4 (NN-Retrieval), Random-Init Negative Control, and Haar O(D) wrapper.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from neural_metadynamics.data.generate import TrajectoryDataset
from neural_metadynamics.envs.scene import Scene2D
from neural_metadynamics.eval.crucial_cloning import quench_to_basin
from neural_metadynamics.inference.budget import OracleBudgetCounter
from neural_metadynamics.inference.oracle import InstrumentedEnergyOracle
from neural_metadynamics.inference.solvers import (
    CoordinateAdapter,
    SolverConfig,
    run_solver,
    verify_canonical_z,
)
from neural_metadynamics.model.analytic_energy import AnalyticControlEnergy
from neural_metadynamics.model.energy_transformer import EnergyTransformer


@dataclass(frozen=True, slots=True)
class GateG2Report:
    """Separates search failures (converged valid ref ranked below stuck state) from model failures."""

    total_scenes: int
    base_gd_solved: int
    total_failed_scenes: int
    search_failures: int
    model_failures: int
    unresolved_references: int
    search_failure_fraction: float
    passes_70pct_gate: bool
    # Strict quenched-stuck control (compares converged ref energy vs quenched stuck energy)
    quenched_search_failures: int = 0
    quenched_search_failure_fraction: float = 0.0
    passes_quenched_70pct_gate: bool = False


@dataclass(frozen=True, slots=True)
class GateG3Report:
    """Gate G3: constant arch kick must NOT beat isotropic random kick of equal norm by > 2 pp."""

    total_scenes: int
    constant_kick_solve_rate: float
    random_kick_solve_rate: float
    constant_minus_random: float
    passes_2pp_gate: bool


@dataclass(frozen=True, slots=True)
class RandomInitControlReport:
    """Negative control: untrained EnergyTransformer must NOT let Probe-and-Jump solve scenes via templates."""

    total_scenes: int
    gd_solve_rate: float
    probe_and_jump_solve_rate: float
    probe_minus_gd: float
    passes_null_control: bool


def diagnose_search_vs_model_failures(
    model: nn.Module,
    scenes: list[Scene2D],
    stuck_zs: list[Tensor],
    expert_zs_list: Sequence[Sequence[Tensor] | Tensor],
    *,
    clearance_eps: float = 1e-5,
    quench_evals: int = 384,
    device: torch.device | None = None,
) -> GateG2Report:
    """Audit Gate G2: >= 70% of base GD failures must be certified search failures before memory tests.

    Fixes Astra P0 & Opus P1:
    - REQUIRES `q_ref.converged` before accepting any reference as a search-failure witness!
    - Also quenches `z_stuck` and reports BOTH unquenched-stuck and quenched-stuck fractions.
    """
    dev = device or torch.device("cpu")
    dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.float32)
    q_model: nn.Module = (
        copy.deepcopy(model).to(device=dev, dtype=torch.float64).eval()
        if isinstance(model, EnergyTransformer) and dtype != torch.float64
        else model
    )
    search_fail = 0
    quenched_search_fail = 0
    model_fail = 0
    unresolved = 0

    for sc, z_stuck, refs in zip(scenes, stuck_zs, expert_zs_list, strict=True):
        obs = torch.tensor(sc.to_canonical_obstacles(), dtype=dtype, device=dev).unsqueeze(0)
        mask = torch.ones((1, sc.obstacles.shape[0]), dtype=torch.bool, device=dev)
        ref_list = [refs] if isinstance(refs, Tensor) else list(refs)
        _, _, c_scale = sc.canonical_frame()
        canon_r = sc.robot_radius * c_scale
        with torch.no_grad():
            if isinstance(model, AnalyticControlEnergy):
                e_stuck = float(
                    model(obs, mask, z_stuck.to(device=dev, dtype=dtype), canonical_robot_radius=canon_r).item()
                )
            else:
                e_stuck = float(model(obs, mask, z_stuck.to(device=dev, dtype=dtype)).item())

        q_stuck = quench_to_basin(
            q_model, obs, mask, z_stuck.to(device=dev, dtype=dtype), scene=sc, max_evals=quench_evals
        )
        stuck_quench_valid = (
            verify_canonical_z(sc, q_stuck.attractor, clearance_eps=clearance_eps)[0]
            if q_stuck.converged
            else False
        )

        # If quenching z_stuck itself converges to a VALID strictly-lower attractor, GD merely ran
        # out of budget before descending its own valid basin -> certified search failure!
        found_lower_valid = bool(stuck_quench_valid and q_stuck.energy < e_stuck)
        found_lower_quenched = bool(stuck_quench_valid and q_stuck.energy < e_stuck)
        any_converged = bool(stuck_quench_valid)
        if not (found_lower_valid and found_lower_quenched):
            for z_ref in ref_list:
                q_ref = quench_to_basin(
                    q_model, obs, mask, z_ref.to(device=dev, dtype=dtype), scene=sc, max_evals=quench_evals
                )
                if not q_ref.converged:
                    continue
                any_converged = True
                ref_valid, _ = verify_canonical_z(sc, q_ref.attractor, clearance_eps=clearance_eps)
                if ref_valid and q_ref.energy < e_stuck:
                    found_lower_valid = True
                if ref_valid and q_stuck.converged and q_ref.energy < q_stuck.energy:
                    found_lower_quenched = True
                if found_lower_valid and found_lower_quenched:
                    break
        if found_lower_valid:
            search_fail += 1
        else:
            model_fail += 1
            if not any_converged:
                unresolved += 1
        if found_lower_quenched:
            quenched_search_fail += 1

    tot = search_fail + model_fail
    frac = search_fail / float(max(1, tot))
    q_frac = quenched_search_fail / float(max(1, tot))
    return GateG2Report(
        total_scenes=tot,
        base_gd_solved=0,
        total_failed_scenes=tot,
        search_failures=search_fail,
        model_failures=model_fail,
        unresolved_references=unresolved,
        search_failure_fraction=frac,
        passes_70pct_gate=(frac >= 0.70 and q_frac >= 0.70),
        quenched_search_failures=quenched_search_fail,
        quenched_search_failure_fraction=q_frac,
        passes_quenched_70pct_gate=(q_frac >= 0.70),
    )


def run_automated_gate_g2(
    model: nn.Module,
    val_ds: TrajectoryDataset,
    *,
    max_work: float = 256.0,
    max_steps: int = 200,
    cfg: SolverConfig | None = None,
    quench_evals: int = 384,
    device: torch.device | None = None,
) -> GateG2Report:
    """End-to-end automated Gate G2 qualification runner on a validation TrajectoryDataset."""
    dev = device or torch.device("cpu")
    cfg = cfg or SolverConfig()
    dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.float32)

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
        _, _, c_scale = sc.canonical_frame()
        oracle = InstrumentedEnergyOracle(
            model, obs, mask, budget, canonical_robot_radius=sc.robot_radius * c_scale
        )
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
            quenched_search_failures=0,
            quenched_search_failure_fraction=1.0,
            passes_quenched_70pct_gate=True,
        )

    rep = diagnose_search_vs_model_failures(
        model,
        failed_scenes,
        stuck_zs,
        refs_for_failed,
        clearance_eps=cfg.clearance_eps,
        quench_evals=quench_evals,
        device=dev,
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
        quenched_search_failures=rep.quenched_search_failures,
        quenched_search_failure_fraction=rep.quenched_search_failure_fraction,
        passes_quenched_70pct_gate=rep.passes_quenched_70pct_gate,
    )


def run_gate_g3_constant_vs_random_kick(
    model: nn.Module,
    scenes: list[Scene2D],
    *,
    k_waypoints: int = 8,
    max_work: float = 128.0,
    kick_norm: float = 0.65,
    cfg: SolverConfig | None = None,
    seed: int = 2026,
    device: torch.device | None = None,
) -> GateG3Report:
    """Gate G3: verify a scene-independent constant kick does not beat a matched-norm random kick by > 2 pp."""
    dev = device or torch.device("cpu")
    cfg = cfg or SolverConfig()
    dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.float32)

    # Fixed unit lateral arch direction (classic coordinate shortcut probe)
    t = torch.arange(1, k_waypoints + 1, device=dev, dtype=dtype) / float(k_waypoints + 1)
    const_dir = torch.zeros((1, k_waypoints, 2), device=dev, dtype=dtype)
    const_dir[0, :, 1] = torch.sin(np.pi * t)
    const_kick = const_dir * (kick_norm / const_dir.norm().clamp(min=1e-8))

    gen = torch.Generator(device=dev).manual_seed(seed)
    c_solved = 0
    r_solved = 0
    for i, sc in enumerate(scenes):
        obs = torch.tensor(sc.to_canonical_obstacles(), dtype=dtype, device=dev).unsqueeze(0)
        mask = torch.ones((1, sc.obstacles.shape[0]), dtype=torch.bool, device=dev)
        _, _, c_scale = sc.canonical_frame()
        canon_r = sc.robot_radius * c_scale
        adapter = CoordinateAdapter(
            sc, model, residual_bound=cfg.residual_bound,
            use_workspace_projection=cfg.use_workspace_projection, clearance_eps=cfg.clearance_eps,
        )
        # Constant kick + GD
        b_c = OracleBudgetCounter(max_work=max_work)
        o_c = InstrumentedEnergyOracle(model, obs, mask, b_c, canonical_robot_radius=canon_r)
        res_c = run_solver("ems_gd", sc, o_c, adapter.project(const_kick), cfg=cfg, seed=seed + i)
        c_solved += int(res_c.solved)

        # Matched-norm isotropic random kick + GD
        r_vec = torch.randn((1, k_waypoints, 2), device=dev, dtype=dtype, generator=gen)
        r_kick = r_vec * (kick_norm / r_vec.norm().clamp(min=1e-8))
        b_r = OracleBudgetCounter(max_work=max_work)
        o_r = InstrumentedEnergyOracle(model, obs, mask, b_r, canonical_robot_radius=canon_r)
        res_r = run_solver("ems_gd", sc, o_r, adapter.project(r_kick), cfg=cfg, seed=seed + i)
        r_solved += int(res_r.solved)

    n = max(1, len(scenes))
    c_sr = c_solved / float(n)
    r_sr = r_solved / float(n)
    diff = c_sr - r_sr
    return GateG3Report(
        total_scenes=len(scenes),
        constant_kick_solve_rate=c_sr,
        random_kick_solve_rate=r_sr,
        constant_minus_random=diff,
        passes_2pp_gate=(diff <= 0.02 + 1e-9),
    )


def run_random_init_control(
    model_kwargs: dict[str, Any],
    scenes: list[Scene2D],
    *,
    k_waypoints: int = 8,
    max_work: float = 128.0,
    cfg: SolverConfig | None = None,
    seed: int = 99901,
    device: torch.device | None = None,
) -> RandomInitControlReport:
    """Negative control (Opus P0 #1): untrained EnergyTransformer must NOT let Probe-and-Jump solve scenes."""
    dev = device or torch.device("cpu")
    cfg = cfg or SolverConfig()
    torch.manual_seed(seed)
    untrained = EnergyTransformer(**model_kwargs).to(dev).eval()
    gd_ok = 0
    pj_ok = 0
    for i, sc in enumerate(scenes):
        obs = torch.tensor(sc.to_canonical_obstacles(), dtype=torch.float32, device=dev).unsqueeze(0)
        mask = torch.ones((1, sc.obstacles.shape[0]), dtype=torch.bool, device=dev)
        z0 = torch.zeros((1, k_waypoints, 2), dtype=torch.float32, device=dev)
        r_gd = run_solver(
            "ems_gd", sc, InstrumentedEnergyOracle(untrained, obs, mask, OracleBudgetCounter(max_work=max_work)),
            z0, cfg=cfg, seed=seed + i,
        )
        r_pj = run_solver(
            "probe_and_jump", sc, InstrumentedEnergyOracle(untrained, obs, mask, OracleBudgetCounter(max_work=max_work)),
            z0, cfg=cfg, seed=seed + i,
        )
        gd_ok += int(r_gd.solved)
        pj_ok += int(r_pj.solved)
    n = max(1, len(scenes))
    gd_sr = gd_ok / float(n)
    pj_sr = pj_ok / float(n)
    diff = pj_sr - gd_sr
    return RandomInitControlReport(
        total_scenes=len(scenes),
        gd_solve_rate=gd_sr,
        probe_and_jump_solve_rate=pj_sr,
        probe_minus_gd=diff,
        passes_null_control=(pj_sr <= max(0.15, gd_sr + 0.05) and diff <= 0.10),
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

    def forward(
        self,
        obstacles: Tensor,
        obstacle_mask: Tensor,
        y: Tensor,
        *,
        canonical_robot_radius: float | None = None,
    ) -> Tensor:
        z = self.to_physical_coords(y)
        if canonical_robot_radius is not None and isinstance(self.base_model, AnalyticControlEnergy):
            return cast(
                Tensor,
                self.base_model(obstacles, obstacle_mask, z, canonical_robot_radius=canonical_robot_radius),
            )
        return self.base_model(obstacles, obstacle_mask, z)  # type: ignore[no-any-return]
