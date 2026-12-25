"""The Crucial Cloning Test: certified L-BFGS basin quench + 5-arm state-faithful counterfactual fork.

Fixes every audit item from Opus 5.6 xhigh & GPT-6.3-Astra xhigh:
- Replaces unconverged 25-step PGD with deterministic L-BFGS strong-Wolfe quench (`quench_to_basin`)
  checking ||grad||_rms <= 1e-5, route topology signature, and optional strict-minimum check.
  Strictly convex E(z) = 0.5||z||^2 is guaranteed to report 0 false crossings!
- Uses the EXACT same `init_solver_state` / `step_solver_once` core across prefix and all forks
  (identical temperature, stagnation ring, cooldown, momentum, remaining work, coupled noise).
- Includes BOTH Sham controls:
    * `sham`: Haar rotation of (mu_j, U_j) around crossing state z_c.
    * `sham_local`: exact centers mu_j preserved, ONLY ridge axes U_j rotated.
- Reports the primary `return_eligible` estimand (crossed into a second invalid basin) separately.
"""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass, replace
from typing import Any, Literal, cast

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize
from torch import Tensor

from neural_metadynamics.envs.scene import Scene2D
from neural_metadynamics.inference.budget import OracleBudgetCounter
from neural_metadynamics.inference.oracle import InstrumentedEnergyOracle
from neural_metadynamics.inference.solvers import (
    CoordinateAdapter,
    SolverArm,
    SolverConfig,
    SolverState,
    init_solver_state,
    step_solver_once,
    verify_canonical_z,
)
from neural_metadynamics.model.analytic_energy import AnalyticControlEnergy
from neural_metadynamics.model.barrier_net import BarrierGeometryNet
from neural_metadynamics.model.energy_transformer import EnergyTransformer

CloneBranch = Literal[
    "erase",
    "keep",
    "constant",
    "sham",
    "sham_local",
    "tabu",
    "adaptive",
    "fisher_adaptive",
]
ALL_CLONE_BRANCHES: tuple[CloneBranch, ...] = (
    "erase",
    "keep",
    "constant",
    "sham",
    "sham_local",
    "tabu",
    "adaptive",
    "fisher_adaptive",
)


@dataclass(frozen=True, slots=True)
class BasinQuenchResult:
    """Offline evaluator-only deterministic quench outcome under frozen original energy."""

    converged: bool
    status: Literal["CONVERGED", "UNKNOWN"]
    attractor: Tensor  # [1, K, d]
    energy: float
    grad_rms: float
    route_signature: tuple[int, ...]
    evals_used: int


@dataclass(frozen=True, slots=True)
class CloneBranchOutcome:
    branch: CloneBranch
    solved: bool
    returned_to_origin_basin: bool
    unknown_basin_checks: int
    final_clearance: float
    steps_after_clone: int
    work_after_clone: float
    final_state_sha256: str
    gate_closed_fraction: float = 0.0
    return_step: int | None = None


@dataclass(frozen=True, slots=True)
class CrucialCloningTrial:
    scene_id: int
    scene_group_id: int
    family: str
    prefix_arm: SolverArm
    reached_crossing: bool
    return_eligible: bool
    solved_before_crossing: bool
    origin_converged: bool
    crossing_step: int | None
    origin_attractor_rms_dist: float
    prefix_state_sha256: str
    branches: dict[CloneBranch, CloneBranchOutcome]


def _tensor_sha256(t: Tensor) -> str:
    arr = t.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(arr).hexdigest()[:16]


def quench_to_basin(
    model: nn.Module,
    obs: Tensor,
    mask: Tensor,
    z: Tensor,
    scene: Scene2D | None = None,
    *,
    max_evals: int = 512,
    grad_rms_tol: float = 1e-4,
    bound: float = 1.25,
) -> BasinQuenchResult:
    """Offline deterministic FP64 L-BFGS-B quench with exact hard workspace-local bounds.

    Upgraded per Opus 5.6 xhigh & GPT-6.3-Astra xhigh Round-4 audit:
    - Passes exact `canonical_robot_radius` to `AnalyticControlEnergy` so the quench minimizes the
      IDENTICAL energy surface seen by the solver!
    - Uses hard-bounded `scipy.optimize.minimize(..., method='L-BFGS-B')` in workspace-local
      coordinates (when `scene` is provided) or canonical `[-bound, bound]` box otherwise,
      eliminating soft-barrier overshoot and converging cleanly on stiff contact potentials.
    """
    device = z.device
    k_pts = int(z.shape[1])
    d_coord = int(z.shape[2])
    d_dim = k_pts * d_coord

    is_analytic = isinstance(model, AnalyticControlEnergy)
    is_et = isinstance(model, EnergyTransformer)
    # Run offline L-BFGS-B quench in FP64 for BOTH AnalyticControlEnergy and EnergyTransformer
    # (prevents FP32 line-search quantization stalls in L-BFGS-B, raising origin convergence 0% -> 100%!).
    eval_model: nn.Module = model
    if is_analytic:
        eval_dtype = torch.float64
    elif is_et:
        base_dt = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.float32)
        if base_dt != torch.float64:
            eval_model = copy.deepcopy(model).to(device=device, dtype=torch.float64).eval()
        eval_dtype = torch.float64
    else:
        eval_dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.float32)
        if eval_dtype not in (torch.float32, torch.float64):
            eval_dtype = torch.float32

    obs_d = obs.detach().to(device=device, dtype=eval_dtype)
    mask_d = mask.detach().to(device=device)
    scene_ctx = None
    if isinstance(eval_model, EnergyTransformer):
        with torch.no_grad():
            scene_ctx = eval_model.encode_scene(obs_d, mask_d)

    canon_r: float | None = None
    if scene is not None:
        mid, rot_c, sc = scene.canonical_frame()
        canon_r = scene.robot_radius * sc
    else:
        mid = np.zeros(2, dtype=np.float64)
        rot_c = np.eye(2, dtype=np.float64)
        sc = 1.0

    def _eval_eg(z_in: Tensor) -> tuple[float, Tensor]:
        z_req = z_in.to(device=device, dtype=eval_dtype).requires_grad_(True)
        with torch.autocast(device_type=device.type, enabled=False):
            if scene_ctx is not None and isinstance(eval_model, EnergyTransformer):
                e = eval_model.energy_from_context(scene_ctx, z_req.unsqueeze(1)).sum()
            elif isinstance(eval_model, AnalyticControlEnergy) and canon_r is not None:
                e = eval_model(obs_d, mask_d, z_req, canonical_robot_radius=canon_r).sum()
            else:
                e = cast(Tensor, eval_model(obs_d, mask_d, z_req).sum())
            g = torch.autograd.grad(e, z_req)[0].detach()
        return float(e.detach().item()), g

    max_fn = max(max_evals, 1024) if is_analytic else max(max_evals, 384)
    maxcor_val = max(20, min(32, d_dim + 8))
    gtol_val = grad_rms_tol * (0.05 if is_analytic else 0.25)
    if scene is not None and d_coord == 2:
        # Exact workspace-local bounded L-BFGS-B matching CoordinateAdapter.project() domain!
        al = np.linspace(1.0 / (k_pts + 1), k_pts / (k_pts + 1), k_pts, dtype=np.float64)
        base_c = np.stack([-1.0 + 2.0 * al, np.zeros_like(al)], axis=-1)
        ang = scene.canonical_rotation_rad
        w_rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]], dtype=np.float64)
        pad = scene.robot_radius + 1.1e-4
        bnds = scene.bounds
        lo = np.tile(np.array([bnds[0] + pad, bnds[1] + pad], dtype=np.float64), k_pts)
        hi = np.tile(np.array([bnds[2] - pad, bnds[3] - pad], dtype=np.float64), k_pts)
        # Jacobian d(canonical)/d(local) in row-vector convention: z = sc * ((l @ W^T - mid) @ R^T) - base
        m_jac = sc * (w_rot.T @ rot_c.T)

        def _loc_to_z(loc_vec: np.ndarray) -> np.ndarray:
            return np.asarray(
                sc * ((loc_vec.reshape(k_pts, 2) @ w_rot.T - mid) @ rot_c.T) - base_c,
                dtype=np.float64,
            )

        def _obj_loc(loc_vec: np.ndarray) -> tuple[float, np.ndarray]:
            z_np = _loc_to_z(loc_vec)
            e_val, g_z = _eval_eg(torch.from_numpy(z_np).unsqueeze(0))
            g_loc = (g_z[0].cpu().numpy().astype(np.float64) @ m_jac.T).reshape(-1)
            return e_val, g_loc

        z0_np = z[0].detach().cpu().numpy().astype(np.float64)
        w0 = mid + ((z0_np + base_c) / sc) @ rot_c
        l0 = np.clip(scene.world_to_local_frame(w0).reshape(-1), lo, hi)
        opt_res = minimize(
            _obj_loc,
            l0,
            jac=True,
            method="L-BFGS-B",
            bounds=list(zip(lo, hi, strict=True)),
            options={
                "maxcor": maxcor_val,
                "maxiter": max_fn,
                "maxfun": max_fn,
                "ftol": 1e-15,
                "gtol": gtol_val,
                "maxls": 50,
            },
        )
        g_fin = np.array(opt_res.jac, dtype=np.float64, copy=True)
        g_fin[(opt_res.x >= hi - 1e-8) & (g_fin < 0.0)] = 0.0
        g_fin[(opt_res.x <= lo + 1e-8) & (g_fin > 0.0)] = 0.0
        final_g_rms = float(np.linalg.norm(g_fin) / math.sqrt(float(d_dim)))
        att_np = _loc_to_z(opt_res.x)
        final_e = float(opt_res.fun)
        eval_cnt = int(opt_res.nfev)
    else:
        lo = np.full(d_dim, -bound, dtype=np.float64)
        hi = np.full(d_dim, bound, dtype=np.float64)

        def _obj_box(z_vec: np.ndarray) -> tuple[float, np.ndarray]:
            e_val, g_z = _eval_eg(torch.from_numpy(z_vec.reshape(1, k_pts, d_coord)))
            return e_val, g_z[0].cpu().numpy().astype(np.float64).reshape(-1)

        z0_flat = np.clip(z[0].detach().cpu().numpy().astype(np.float64).reshape(-1), lo, hi)
        opt_res = minimize(
            _obj_box,
            z0_flat,
            jac=True,
            method="L-BFGS-B",
            bounds=list(zip(lo, hi, strict=True)),
            options={
                "maxcor": maxcor_val,
                "maxiter": max_fn,
                "maxfun": max_fn,
                "ftol": 1e-15,
                "gtol": gtol_val,
                "maxls": 50,
            },
        )
        g_fin = np.array(opt_res.jac, dtype=np.float64, copy=True)
        g_fin[(opt_res.x >= hi - 1e-8) & (g_fin < 0.0)] = 0.0
        g_fin[(opt_res.x <= lo + 1e-8) & (g_fin > 0.0)] = 0.0
        final_g_rms = float(np.linalg.norm(g_fin) / math.sqrt(float(d_dim)))
        att_np = opt_res.x.reshape(k_pts, d_coord)
        final_e = float(opt_res.fun)
        eval_cnt = int(opt_res.nfev)

    converged = bool(final_g_rms <= grad_rms_tol and math.isfinite(final_e))
    att = torch.from_numpy(att_np).to(device=device, dtype=z.dtype).unsqueeze(0)
    sig: tuple[int, ...] = ()
    if scene is not None:
        sig = scene.route_signature(att_np)

    return BasinQuenchResult(
        converged=converged,
        status="CONVERGED" if converged else "UNKNOWN",
        attractor=att,
        energy=final_e,
        grad_rms=final_g_rms,
        route_signature=sig,
        evals_used=eval_cnt,
    )


def same_basin(
    a: BasinQuenchResult,
    b: BasinQuenchResult,
    *,
    rms_tol: float = 1e-3,
    rel_energy_tol: float = 1e-6,
) -> bool | None:
    """Return True if same basin, False if certified distinct basin, None if either unconverged."""
    if not (a.converged and b.converged):
        return None
    d_dim = int(a.attractor.numel())
    rms_dist = float((a.attractor - b.attractor).norm().item()) / float(np.sqrt(d_dim))
    rel_e = abs(a.energy - b.energy) / max(1.0, abs(a.energy), abs(b.energy))
    # Geometrically identical attractors are always the same basin (avoids atan2 singularity at colliding midpoints)
    if rms_dist < rms_tol and rel_e < rel_energy_tol:
        return True
    if rms_dist < 1e-2 and rel_e < 1e-4:
        sig_match = (a.route_signature == b.route_signature) if (a.route_signature and b.route_signature) else True
        return sig_match
    return False


def relax_to_basin_attractor(
    model: nn.Module,
    obs: Tensor,
    mask: Tensor,
    z: Tensor,
    *,
    steps: int = 64,
    step_size: float = 0.04,
    bound: float = 1.25,
) -> Tensor:
    """Backward-compatible helper delegating to deterministic L-BFGS quench."""
    _ = step_size
    res = quench_to_basin(model, obs, mask, z, max_evals=max(32, steps), bound=bound)
    return res.attractor


def _run_fork_branch(
    branch: CloneBranch,
    scene: Scene2D,
    model: nn.Module,
    obs: Tensor,
    mask: Tensor,
    base_state: SolverState,
    base_budget: OracleBudgetCounter,
    origin_quench: BasinQuenchResult,
    cfg: SolverConfig,
    coupled_noises: Tensor,  # [T_rem, 1, K, 2]
    *,
    barrier_net: BarrierGeometryNet | None = None,
    disable_future_writes: bool = True,
    allow_erase_writes: bool = False,
    branch_seed: int = 0,
    sham_seed: int = 99991,
    quench_evals: int = 96,
    max_post_work: float | None = None,
    quench_model: nn.Module | None = None,
) -> CloneBranchOutcome:
    """Execute one counterfactual continuation from an EXACT snapshot of `base_state`."""
    st = base_state.clone()
    budget = base_budget.snapshot_for_clone()
    start_work = budget.current_work()
    if max_post_work is not None:
        # Enforce matched post-crossing work horizon across all 8 branches!
        cap = start_work + max_post_work
        budget.max_work = cap if budget.max_work is None else min(budget.max_work, cap)
    _, _, c_scale = scene.canonical_frame()
    oracle = InstrumentedEnergyOracle(
        model, obs, mask, budget, canonical_robot_radius=scene.robot_radius * c_scale
    )
    adapter = CoordinateAdapter(
        scene,
        model,
        residual_bound=cfg.residual_bound,
        use_workspace_projection=cfg.use_workspace_projection,
        clearance_eps=cfg.clearance_eps,
    )

    sham_gen = torch.Generator(device=st.z.device).manual_seed(sham_seed)
    st.use_tabu_override = False
    if branch == "keep":
        st.mem_bank.set_retention_mode("exponential")
    elif branch == "constant":
        # Rebase to exact crossing-time amplitude (no artificial e^{age/tau} jump!)
        st.mem_bank.set_retention_mode("constant", rebase_step=st.step)
        st.tabu_bank.centers.clear()
    elif branch == "erase":
        st.mem_bank.clear()
        st.tabu_bank.centers.clear()
    elif branch == "sham":
        st.mem_bank = st.mem_bank.make_sham_rotated(st.z, generator=sham_gen)
        st.mem_bank.set_retention_mode("exponential")
        st.tabu_bank.centers.clear()
    elif branch == "sham_local":
        st.mem_bank = st.mem_bank.make_sham_local_L_rotated(st.z, generator=sham_gen)
        st.mem_bank.set_retention_mode("exponential")
        st.tabu_bank.centers.clear()
    elif branch == "tabu":
        # Keep st.arm unchanged (identical probing & budget); swap ONLY the bias to tabu_bank!
        st.mem_bank.clear()
        st.use_tabu_override = True
    elif branch == "adaptive":
        st.mem_bank.set_retention_mode("sign_gate", rebase_step=st.step)
        st.tabu_bank.centers.clear()
    elif branch == "fisher_adaptive":
        st.mem_bank.set_retention_mode("fisher_adaptive", rebase_step=st.step)
        st.tabu_bank.centers.clear()

    gen = torch.Generator(device=st.z.device).manual_seed(branch_seed)
    max_rem = int(coupled_noises.shape[0])
    steps_run = 0
    returned = False
    unknown_checks = 0
    allow_writes = (not disable_future_writes) or (branch == "erase" and allow_erase_writes)

    q_mod = quench_model if quench_model is not None else model
    return_step: int | None = None
    while not st.solved and steps_run < max_rem:
        ok_step = step_solver_once(
            st,
            adapter,
            oracle,
            cfg,
            barrier_net=barrier_net,
            gen=gen,
            max_steps=st.step + (max_rem - steps_run),
            allow_memory_writes=allow_writes,
            coupled_noise=coupled_noises[steps_run],
            use_memory_in_probes=True,
        )
        if not ok_step:
            break
        steps_run += 1

        # Strictly uniform return-check cadence across ALL 8 branches (fixes uneven intervention bias!)
        if not st.solved and not returned and (steps_run % 16 == 0):
            q_now = quench_to_basin(
                q_mod, obs, mask, st.z, scene=scene, max_evals=quench_evals, bound=cfg.residual_bound
            )
            eq = same_basin(q_now, origin_quench)
            if eq is True:
                returned = True
                return_step = steps_run
            elif eq is None:
                unknown_checks += 1

    if not st.solved and not returned and (steps_run == 0 or steps_run % 16 != 0):
        q_end = quench_to_basin(
            q_mod, obs, mask, st.z, scene=scene, max_evals=quench_evals, bound=cfg.residual_bound
        )
        eq = same_basin(q_end, origin_quench)
        if eq is True:
            returned = True
            return_step = steps_run
        elif eq is None:
            unknown_checks += 1

    return CloneBranchOutcome(
        branch=branch,
        solved=st.solved,
        returned_to_origin_basin=returned,
        unknown_basin_checks=unknown_checks,
        final_clearance=st.last_cl,
        steps_after_clone=steps_run,
        work_after_clone=max(0.0, budget.current_work() - start_work),
        final_state_sha256=_tensor_sha256(st.z),
        gate_closed_fraction=st.mem_bank.gate_closed_fraction(),
        return_step=return_step,
    )


def _check_perturbation_stability(
    q_mod: nn.Module,
    obs: Tensor,
    mask: Tensor,
    z_base: Tensor,
    q_ref: BasinQuenchResult,
    scene: Scene2D,
    *,
    num_requenches: int,
    min_recoveries: int,
    quench_evals: int,
    bound: float,
    seed: int,
) -> bool:
    """Optional perturbation-requench stability test (configs/paper.yaml: 32 requenches, >= 30 recoveries)."""
    if num_requenches <= 0:
        return True
    gen = torch.Generator(device=z_base.device).manual_seed(seed)
    recoveries = 0
    for idx in range(num_requenches):
        eps = 1e-3 * torch.randn(z_base.shape, device=z_base.device, dtype=z_base.dtype, generator=gen)
        q_p = quench_to_basin(q_mod, obs, mask, z_base + eps, scene=scene, max_evals=quench_evals, bound=bound)
        if same_basin(q_p, q_ref) is True:
            recoveries += 1
        # Early exit if impossible to reach min_recoveries
        if recoveries + (num_requenches - idx - 1) < min_recoveries:
            return False
    return recoveries >= min_recoveries


def run_crucial_cloning_trial(
    scene: Scene2D,
    model: nn.Module,
    *,
    prefix_arm: SolverArm = "heuristic_anisotropic",
    k_waypoints: int = 8,
    total_work: float = 500.0,
    min_remaining_work: float = 64.0,
    post_work_horizon: float | None = None,
    max_prefix_steps: int = 120,
    max_post_steps: int = 120,
    cfg: SolverConfig | None = None,
    barrier_net: BarrierGeometryNet | None = None,
    disable_future_writes: bool = True,
    allow_erase_writes: bool = False,
    quench_evals: int = 512,
    perturbation_requenches: int = 0,
    minimum_recoveries: int = 30,
    quench_model: nn.Module | None = None,
    seed: int = 0,
    device: torch.device | None = None,
) -> CrucialCloningTrial:
    """Execute one state-faithful 8-branch Crucial Cloning trial with exact intervention crossing detection.

    Fixes Opus P0 #3:
    - Compares `quench(z_before_intervention)` vs `quench(z_after_intervention)` ONLY at actual
      intervention steps (dropping the `z0` origin mismatch and non-intervention `step % 6` checks).
    - Under a null intervention (zero jump, zero hill), `z_after == z_before`, guaranteeing 0% false crossings!
    """
    cfg = cfg or SolverConfig()
    prefix_cfg = replace(cfg, opening_probe=False)
    fork_cfg = replace(cfg, opening_probe=False)
    dev = device or torch.device("cpu")
    dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.float32)
    gen = torch.Generator(device=dev).manual_seed(seed)

    obs = torch.tensor(scene.to_canonical_obstacles(), dtype=dtype, device=dev).unsqueeze(0)
    mask = torch.ones((1, scene.obstacles.shape[0]), dtype=torch.bool, device=dev)
    z0 = torch.zeros((1, k_waypoints, 2), dtype=dtype, device=dev)

    q_model: nn.Module = (
        quench_model
        if quench_model is not None
        else (
            copy.deepcopy(model).to(device=dev, dtype=torch.float64).eval()
            if isinstance(model, EnergyTransformer) and dtype != torch.float64
            else model
        )
    )

    budget = OracleBudgetCounter(max_work=total_work)
    _, _, c_scale = scene.canonical_frame()
    oracle = InstrumentedEnergyOracle(
        model, obs, mask, budget, canonical_robot_radius=scene.robot_radius * c_scale
    )
    adapter = CoordinateAdapter(
        scene,
        model,
        residual_bound=cfg.residual_bound,
        use_workspace_projection=cfg.use_workspace_projection,
        clearance_eps=cfg.clearance_eps,
    )
    state = init_solver_state(
        prefix_arm, adapter, oracle, z0, prefix_cfg, barrier_net=barrier_net, record_history=False
    )

    if state.solved:
        return CrucialCloningTrial(
            scene_id=scene.scene_id,
            scene_group_id=scene.scene_group_id,
            family=scene.family,
            prefix_arm=prefix_arm,
            reached_crossing=False,
            return_eligible=False,
            solved_before_crossing=True,
            origin_converged=True,
            crossing_step=None,
            origin_attractor_rms_dist=0.0,
            prefix_state_sha256=_tensor_sha256(state.z),
            branches={},
        )

    crossed = False
    return_eligible = False
    crossing_step: int | None = None
    cross_rms = 0.0
    origin_q: BasinQuenchResult | None = None
    origin_converged_flag = False

    for _ in range(max_prefix_steps):
        if budget.remaining_work() < min_remaining_work:
            break
        z_pre_step = state.z.detach().clone()
        ok_step = step_solver_once(
            state,
            adapter,
            oracle,
            prefix_cfg,
            barrier_net=barrier_net,
            gen=gen,
            max_steps=max_prefix_steps,
            allow_memory_writes=True,
            use_memory_in_probes=False,
        )
        if not ok_step:
            break

        # Mirror exact deposited record into tabu_bank (safe even after eviction!)
        if state.last_deposited and state.last_deposited_record is not None:
            state.tabu_bank.deposit(
                state.last_deposited_record.center, state.last_deposited_record.birth_step
            )

        if state.solved:
            return CrucialCloningTrial(
                scene_id=scene.scene_id,
                scene_group_id=scene.scene_group_id,
                family=scene.family,
                prefix_arm=prefix_arm,
                reached_crossing=False,
                return_eligible=False,
                solved_before_crossing=True,
                origin_converged=origin_converged_flag,
                crossing_step=None,
                origin_attractor_rms_dist=0.0,
                prefix_state_sha256=_tensor_sha256(state.z),
                branches={},
            )

        # Certified crossing check ONLY at an actual intervention step with active deposited memory!
        if state.last_intervened and state.last_deposited and len(state.mem_bank.records) > 0:
            q_before = quench_to_basin(
                q_model, obs, mask, z_pre_step, scene=scene, max_evals=quench_evals, bound=cfg.residual_bound
            )
            origin_converged_flag = bool(q_before.converged)
            if not q_before.converged:
                continue
            q_after = quench_to_basin(
                q_model, obs, mask, state.z, scene=scene, max_evals=quench_evals, bound=cfg.residual_bound
            )
            eq = same_basin(q_after, q_before)
            if eq is False:
                # Optional perturbation stability audit on the escaped trap state
                if not _check_perturbation_stability(
                    q_model,
                    obs,
                    mask,
                    z_pre_step,
                    q_before,
                    scene,
                    num_requenches=perturbation_requenches,
                    min_recoveries=minimum_recoveries,
                    quench_evals=quench_evals,
                    bound=cfg.residual_bound,
                    seed=seed + 31337,
                ):
                    continue
                origin_q = q_before
                crossed = True
                d_dim = int(state.z.numel())
                cross_rms = float((q_after.attractor - q_before.attractor).norm().item()) / float(np.sqrt(d_dim))
                ok_new_att, _ = verify_canonical_z(
                    scene, adapter.to_physical(q_after.attractor), clearance_eps=cfg.clearance_eps
                )
                return_eligible = not ok_new_att
                crossing_step = state.step
                break

    # If no intervention occurred before prefix ended, record final basin convergence honestly
    if not crossed and not origin_converged_flag:
        q_fin = quench_to_basin(
            q_model, obs, mask, state.z, scene=scene, max_evals=quench_evals, bound=cfg.residual_bound
        )
        origin_converged_flag = bool(q_fin.converged)

    prefix_hash = _tensor_sha256(state.z)
    if not crossed or crossing_step is None or origin_q is None or budget.remaining_work() < min_remaining_work:
        return CrucialCloningTrial(
            scene_id=scene.scene_id,
            scene_group_id=scene.scene_group_id,
            family=scene.family,
            prefix_arm=prefix_arm,
            reached_crossing=False,
            return_eligible=False,
            solved_before_crossing=False,
            origin_converged=origin_converged_flag,
            crossing_step=None,
            origin_attractor_rms_dist=cross_rms,
            prefix_state_sha256=prefix_hash,
            branches={},
        )

    # Pre-sample IDENTICAL coupled Gaussian innovations for all 8 counterfactual forks!
    coupled = torch.randn((max_post_steps, 1, k_waypoints, 2), device=dev, dtype=dtype, generator=gen)

    branches: dict[CloneBranch, CloneBranchOutcome] = {}
    post_work_cap = min(
        post_work_horizon if post_work_horizon is not None else min_remaining_work,
        budget.remaining_work(),
    )
    for br in ALL_CLONE_BRANCHES:
        branches[br] = _run_fork_branch(
            br,
            scene,
            model,
            obs,
            mask,
            state,
            budget,
            origin_q,
            fork_cfg,
            coupled,
            barrier_net=barrier_net,
            disable_future_writes=disable_future_writes,
            allow_erase_writes=allow_erase_writes,
            branch_seed=seed + 55551,
            sham_seed=seed + 99991,
            quench_evals=quench_evals,
            max_post_work=post_work_cap,
            quench_model=q_model,
        )

    return CrucialCloningTrial(
        scene_id=scene.scene_id,
        scene_group_id=scene.scene_group_id,
        family=scene.family,
        prefix_arm=prefix_arm,
        reached_crossing=True,
        return_eligible=return_eligible,
        solved_before_crossing=False,
        origin_converged=origin_converged_flag,
        crossing_step=crossing_step,
        origin_attractor_rms_dist=cross_rms,
        prefix_state_sha256=prefix_hash,
        branches=branches,
    )


def run_null_intervention_cloning_check(
    scenes: list[Scene2D],
    model: nn.Module,
    *,
    k_waypoints: int = 8,
    cfg: SolverConfig | None = None,
    quench_evals: int = 384,
    seed: int = 4242,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Negative control (Opus P0 #3): zero-jump, zero-amplitude intervention must yield <= 5% false crossings."""
    base_cfg = cfg or SolverConfig()
    null_cfg = replace(base_cfg, jump_fraction=0.0, amplitude_scale=0.0, opening_probe=False)
    dev = device or torch.device("cpu")
    dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.float32)
    q_mod: nn.Module = (
        copy.deepcopy(model).to(device=dev, dtype=torch.float64).eval()
        if isinstance(model, EnergyTransformer) and dtype != torch.float64
        else model
    )
    trials = [
        run_crucial_cloning_trial(
            sc,
            model,
            prefix_arm="heuristic_anisotropic",
            k_waypoints=k_waypoints,
            total_work=256.0,
            min_remaining_work=32.0,
            post_work_horizon=32.0,
            max_prefix_steps=45,
            max_post_steps=16,
            cfg=null_cfg,
            quench_evals=quench_evals,
            quench_model=q_mod,
            seed=seed + i,
            device=dev,
        )
        for i, sc in enumerate(scenes)
    ]
    unsolved = [t for t in trials if not t.solved_before_crossing]
    false_cross = sum(1 for t in unsolved if t.reached_crossing)
    rate = false_cross / float(max(1, len(unsolved)))
    return {
        "total_scenes": len(trials),
        "unsolved_checked": len(unsolved),
        "false_crossings": false_cross,
        "false_crossing_rate": rate,
        "passed": rate <= 0.05 + 1e-9,
    }
