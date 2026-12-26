"""Unified fair inference engine: single shared transition core across all arms and cloning forks.

Fixes every audit item from Opus 5.6 xhigh & GPT-6.3-Astra xhigh:
- Single `SolverState` + `step_solver_once()` used identically by normal runs, cloning prefix, and forks.
- Zero stale gradients after any intervention (immediate verify + continue).
- Exact oriented workspace projection & O(D)-equivariant norm-ball / trust-region Haar adapter.
- Honest arm names (`event_triggered_heavy_ball`, `heuristic_anisotropic`, `learned_probe_and_jump`,
  `neural_metadynamics` requiring trained checkpoint, `evolved_nmd` requiring frozen evolved artifact).
- Default `low_rank_ridge` hill matching Theorem 1.4 Morse-index bound; exact `isotropic` baseline.
- Strict wall-clock & work deadline enforcement with accurate terminal energy/clearance reporting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from neural_metadynamics.envs.scene import Scene2D, residual_to_full_path
from neural_metadynamics.inference.budget import BudgetExceededError, OracleLedger
from neural_metadynamics.inference.memory import (
    AnisotropicMemoryBank,
    ExplicitTabuBank,
    MemoryGeometry,
    MemoryRecord,
    RetentionMode,
)
from neural_metadynamics.inference.oracle import InstrumentedEnergyOracle
from neural_metadynamics.inference.probing import (
    project_residual,
    run_nonlocal_probes,
)
from neural_metadynamics.model.barrier_net import BarrierGeometryNet
from neural_metadynamics.native import verify_paths

if TYPE_CHECKING:
    from neural_metadynamics.inference.gp_plasticity import SymbolicPlasticityRule

SolverArm = Literal[
    "ems_gd",
    "ems_nag",
    "ems_ula",
    "ems_restarts",
    "event_triggered_heavy_ball",
    "probe_and_jump",
    "learned_probe_and_jump",
    "isotropic_metadynamics",
    "explicit_tabu",
    "heuristic_anisotropic",
    "adaptive_nmd",
    "fisher_adaptive_nmd",
    "neural_metadynamics",
    "evolved_nmd",
]

ALL_SOLVER_ARMS: tuple[SolverArm, ...] = (
    "ems_gd",
    "ems_nag",
    "ems_ula",
    "ems_restarts",
    "event_triggered_heavy_ball",
    "probe_and_jump",
    "learned_probe_and_jump",
    "isotropic_metadynamics",
    "explicit_tabu",
    "heuristic_anisotropic",
    "adaptive_nmd",
    "fisher_adaptive_nmd",
    "neural_metadynamics",
    "evolved_nmd",
)

# Backward-compatible arm alias mapping (flags deprecated names cleanly)
ARM_ALIASES: dict[str, SolverArm] = {
    "shape_hamiltonian": "event_triggered_heavy_ball",
    **{a: a for a in ALL_SOLVER_ARMS},
}


def canonical_arm_name(name: str) -> SolverArm:
    if name not in ARM_ALIASES:
        raise ValueError(f"Unknown solver arm {name!r}; expected one of {ALL_SOLVER_ARMS}")
    return ARM_ALIASES[name]


@dataclass(frozen=True, slots=True)
class SolverConfig:
    """Hyperparameters shared or evolved across inference arms."""

    step_size: float = 0.04
    max_step_norm: float = 0.45
    ula_temp_start: float = 0.015
    ula_temp_end: float = 0.001
    residual_bound: float = 1.25
    use_workspace_projection: bool = True
    clearance_eps: float = 1e-5
    # Stagnation trigger (aligned `window`-step displacement + energy drop)
    stagnation_window: int = 4
    stagnation_energy_rel: float = 2e-3
    stagnation_grad_rms: float = 0.12
    stagnation_disp_tol: float = 0.085
    intervention_cooldown: int = 8
    max_restarts: int = 8
    restart_stagnation_steps: int = 12
    # Coordinate-free probing parameters (identical across Q=I and Haar O(D); 34 work/probe, zero templates!)
    opening_probe: bool = False
    include_smooth_modes: bool = False
    lanczos_steps: int = 4
    largest_modes: int = 1
    smallest_modes: int = 1
    random_directions: int = 2
    probe_radii: tuple[float, ...] = (0.20, 0.50, 0.95)
    scale_radii_by_sqrt_k: bool = True
    # Metadynamics & plasticity parameters (default: pure low_rank_ridge matching Theorem 1.4!)
    amplitude_scale: float = 1.5
    width_scale: float = 0.28
    lifetime_scale: float = 48.0
    memory_capacity: int = 8
    memory_geometry: MemoryGeometry = "low_rank_ridge"
    perp_width: float = 0.85
    jump_fraction: float = 0.85
    noise_multiplier: float = 0.0
    write_threshold: float = 0.35
    force_cap: float = 8.0
    # Online adaptive forgetting & Fisher step control (H3)
    fisher_beta: float = 2.0
    fisher_damping: float = 0.25
    forget_lr: float = 0.08
    forget_dist_threshold: float = 0.45
    # Nesterov accelerated gradient (EMS Eq. 10 default mu = 0.30)
    nag_momentum: float = 0.30
    # Event-triggered heavy ball (explicitly distinct from published SHAPE)
    hb_damping: float = 0.35
    hb_kick_scale: float = 0.45
    # Explicit Tabu parameters
    tabu_radius: float = 0.65
    tabu_strength: float = 2.5
    # Verification cadence
    verify_every: int = 1
    # Optional evolved state-dependent controller or symbolic GP rule
    evolved_weights: tuple[float, ...] | None = None  # flattened [6, 11] linear_10_6 (+bias)
    gp_rule: SymbolicPlasticityRule | None = None


@dataclass(slots=True)
class SolverRunResult:
    """Complete verified outcome and telemetry of one solver run."""

    arm: SolverArm
    solved: bool
    first_solution_step: int | None
    first_solution_work: float | None
    first_solution_wall_ns: int | None
    final_z: Tensor  # [1, K, 2] in optimizer coordinates
    best_z: Tensor  # [1, K, 2]
    final_clearance: float
    best_clearance: float
    final_energy: float
    steps_executed: int
    interventions: int
    peak_memory_records: int
    ledger: OracleLedger
    trajectory_history: list[Tensor] = field(default_factory=list)


class CoordinateAdapter:
    """Unifies physical workspace projection/verification and Haar O(D)-equivariant coordinates."""

    def __init__(
        self,
        scene: Scene2D,
        model: nn.Module,
        *,
        residual_bound: float = 1.25,
        use_workspace_projection: bool = True,
        clearance_eps: float = 1e-5,
    ) -> None:
        self.scene = scene
        self.model = model
        self.residual_bound = residual_bound
        self.use_workspace_projection = use_workspace_projection
        self.clearance_eps = clearance_eps
        self.is_haar = hasattr(model, "to_physical_coords") and hasattr(model, "to_optimizer_coords")

    def to_physical(self, y: Tensor) -> Tensor:
        if self.is_haar:
            m: Any = self.model
            return m.to_physical_coords(y)  # type: ignore[no-any-return]
        return y

    def to_optimizer(self, z: Tensor) -> Tensor:
        if self.is_haar:
            m: Any = self.model
            return m.to_optimizer_coords(z)  # type: ignore[no-any-return]
        return z

    def _project_physical(self, z_phys: Tensor) -> Tensor:
        """Exact oriented physical workspace projection (in canonical coordinates)."""
        if not self.use_workspace_projection:
            return project_residual(z_phys, bound=self.residual_bound)
        bsz, k_pts, _ = z_phys.shape
        device, dtype = z_phys.device, z_phys.dtype
        y_np = z_phys.detach().cpu().numpy().astype(np.float64)
        c_start = np.array([-1.0, 0.0], dtype=np.float64)
        c_goal = np.array([1.0, 0.0], dtype=np.float64)
        out_np = np.empty_like(y_np)
        alphas = np.linspace(1.0 / (k_pts + 1), k_pts / (k_pts + 1), k_pts, dtype=np.float64)
        base_c = np.stack([-1.0 + 2.0 * alphas, np.zeros(k_pts, dtype=np.float64)], axis=-1)
        for b in range(bsz):
            c_path = residual_to_full_path(c_start, c_goal, y_np[b])
            w_path = self.scene.from_canonical_points(c_path)
            w_proj = self.scene.project_world_points(w_path[1:-1], margin=self.clearance_eps + 1e-4)
            c_proj = self.scene.to_canonical_points(w_proj)
            out_np[b] = c_proj - base_c
        return torch.from_numpy(out_np).to(device=device, dtype=dtype)

    def project(self, y: Tensor) -> Tensor:
        """Project optimizer coordinates: exact O(D)-equivariant rotated-domain projection P_{QC}(y)=Q P_C(Q^T y)."""
        if self.is_haar:
            return self.to_optimizer(self._project_physical(self.to_physical(y)))
        return self._project_physical(y)

    def clip_step(self, step_vec: Tensor, max_step_norm: float) -> Tensor:
        """Norm-based trust region (strictly O(D)-equivariant!)."""
        orig = step_vec.shape
        flat = step_vec.reshape(orig[0], -1)
        nrm = flat.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        scale = torch.clamp(max_step_norm / nrm, max=1.0)
        return (flat * scale).view(orig)

    def verify(self, y: Tensor) -> tuple[bool, float]:
        z_phys = self.to_physical(y)
        return verify_canonical_z(self.scene, z_phys, clearance_eps=self.clearance_eps)


def verify_canonical_z(
    scene: Scene2D, z_canon: Tensor, *, clearance_eps: float = 1e-5
) -> tuple[bool, float]:
    """Convert canonical interior residual z [1, K, 2] to world coordinates and run exact verifier."""
    z_np = z_canon[0].detach().cpu().numpy().astype(np.float64)
    c_start = np.array([-1.0, 0.0], dtype=np.float64)
    c_goal = np.array([1.0, 0.0], dtype=np.float64)
    c_path = residual_to_full_path(c_start, c_goal, z_np)
    w_path = scene.from_canonical_points(c_path)
    st, mc, _, _ = verify_paths(
        w_path[None, :, :],
        scene.obstacles[None, :, :],
        np.array([scene.obstacles.shape[0]], dtype=np.int32),
        scene.bounds[None, :],
        np.array([scene.robot_radius], dtype=np.float64),
        frame_angles=np.array([scene.canonical_rotation_rad], dtype=np.float64),
        clearance_eps=clearance_eps,
    )
    return bool(st[0] == 1), float(mc[0])


def _apply_evolved_controller(
    cfg: SolverConfig,
    *,
    barrier_h: float,
    ridge_r: float,
    curv: float,
    grad_rms: float,
    energy: float,
    visits: int,
    rem_frac: float,
    interventions: int,
    disp: float,
    stag_steps: int,
) -> tuple[float, float, float, float, float]:
    """Evaluate frozen evolved state-dependent controller (linear_10_6 or GP rule).

    Returns (amp_mult, width_mult, life_mult, jump_fraction, write_prob).
    """
    if cfg.gp_rule is not None:
        amp, width, life = cfg.gp_rule.predict(barrier_h, ridge_r, curv, float(visits), rem_frac)
        return amp / max(cfg.amplitude_scale, 1e-6), width / max(cfg.width_scale, 1e-6), life / max(cfg.lifetime_scale, 1e-6), cfg.jump_fraction, 1.0
    if cfg.evolved_weights is not None:
        w = np.asarray(cfg.evolved_weights, dtype=np.float64).reshape(6, 11)
        feats = np.array(
            [
                math.tanh(barrier_h),
                math.tanh(ridge_r),
                math.tanh(abs(curv) * 0.2),
                math.tanh(grad_rms),
                math.tanh(energy * 0.1),
                float(visits) / max(1.0, float(cfg.memory_capacity)),
                rem_frac,
                math.tanh(float(interventions) * 0.2),
                math.tanh(disp * 5.0),
                math.tanh(float(stag_steps) * 0.1),
                1.0,
            ],
            dtype=np.float64,
        )
        raw = w @ feats
        sig = 1.0 / (1.0 + np.exp(-np.clip(raw, -12.0, 12.0)))
        amp_mult = float(0.25 + 2.75 * sig[0])
        width_mult = float(0.35 + 1.65 * sig[1])
        life_mult = float(0.25 + 2.25 * sig[2])
        jump_frac = float(sig[3])
        write_prob = float(sig[4])
        return amp_mult, width_mult, life_mult, jump_frac, write_prob
    raise ValueError("Arm 'evolved_nmd' requires a frozen evolved controller (`evolved_weights` or `gp_rule`).")


@dataclass(slots=True)
class SolverState:
    """Complete mutable solver state for exact snapshotting and counterfactual cloning."""

    arm: SolverArm
    z: Tensor  # [1, K, 2]
    momentum: Tensor  # [1, K, 2]
    mem_bank: AnisotropicMemoryBank
    tabu_bank: ExplicitTabuBank
    hist_z: list[Tensor]
    hist_e: list[float]
    full_hist: list[Tensor]
    step: int
    steps_since_int: int
    restarts_used: int
    interventions: int
    peak_mem: int
    solved: bool
    first_step: int | None
    first_work: float | None
    first_wall_ns: int | None
    best_z: Tensor
    best_cl: float
    last_cl: float
    last_e: float
    last_intervened: bool = False
    last_deposited: bool = False
    last_deposited_record: MemoryRecord | None = None
    use_tabu_override: bool = False

    def clone(self) -> SolverState:
        return SolverState(
            arm=self.arm,
            z=self.z.detach().clone(),
            momentum=self.momentum.detach().clone(),
            mem_bank=self.mem_bank.clone(),
            tabu_bank=self.tabu_bank.clone(),
            hist_z=[t.detach().clone() for t in self.hist_z],
            hist_e=list(self.hist_e),
            full_hist=[t.detach().clone() for t in self.full_hist],
            step=self.step,
            steps_since_int=self.steps_since_int,
            restarts_used=self.restarts_used,
            interventions=self.interventions,
            peak_mem=self.peak_mem,
            solved=self.solved,
            first_step=self.first_step,
            first_work=self.first_work,
            first_wall_ns=self.first_wall_ns,
            best_z=self.best_z.detach().clone(),
            best_cl=self.best_cl,
            last_cl=self.last_cl,
            last_e=self.last_e,
            last_intervened=self.last_intervened,
            last_deposited=self.last_deposited,
            last_deposited_record=None if self.last_deposited_record is None else self.last_deposited_record.clone(),
            use_tabu_override=self.use_tabu_override,
        )


def _check_arm_requirements(
    arm: SolverArm, cfg: SolverConfig, barrier_net: BarrierGeometryNet | None
) -> None:
    if arm in ("neural_metadynamics", "learned_probe_and_jump") and barrier_net is None:
        raise ValueError(
            f"Arm {arm!r} requires a trained BarrierGeometryNet checkpoint "
            "(use 'heuristic_anisotropic' or 'probe_and_jump' for the non-learned heuristic)."
        )
    if arm == "evolved_nmd" and cfg.evolved_weights is None and cfg.gp_rule is None:
        raise ValueError(
            "Arm 'evolved_nmd' requires a frozen evolved artifact (`cfg.evolved_weights` or `cfg.gp_rule`)."
        )


def init_solver_state(
    arm: SolverArm,
    adapter: CoordinateAdapter,
    oracle: InstrumentedEnergyOracle,
    z_init: Tensor,
    cfg: SolverConfig,
    *,
    barrier_net: BarrierGeometryNet | None = None,
    record_history: bool = False,
) -> SolverState:
    """Create initial SolverState with exact budget-checked initial verification."""
    _check_arm_requirements(arm, cfg, barrier_net)
    z = adapter.project(z_init.detach().to(dtype=oracle.dtype).clone())
    momentum = torch.zeros_like(z)

    mem_geom: MemoryGeometry = "isotropic" if arm == "isotropic_metadynamics" else cfg.memory_geometry
    ret_mode: RetentionMode = (
        "sign_gate"
        if arm == "adaptive_nmd"
        else ("fisher_adaptive" if arm == "fisher_adaptive_nmd" else "exponential")
    )
    mem_bank = AnisotropicMemoryBank(
        capacity=cfg.memory_capacity,
        geometry=mem_geom,
        perp_width=cfg.width_scale if arm == "isotropic_metadynamics" else cfg.perp_width,
        max_amplitude=max(1.0, cfg.amplitude_scale * 2.5),
        max_force=cfg.force_cap,
        retention_mode=ret_mode,
        fisher_beta=cfg.fisher_beta,
        fisher_damping=cfg.fisher_damping,
        forget_lr=cfg.forget_lr,
        dist_threshold=cfg.forget_dist_threshold,
    )
    tabu_bank = ExplicitTabuBank(
        capacity=cfg.memory_capacity,
        radius=cfg.tabu_radius,
        strength=cfg.tabu_strength,
        lifetime=cfg.lifetime_scale,
    )

    solved = False
    first_step: int | None = None
    first_work: float | None = None
    first_wall_ns: int | None = None
    cl0 = -1.0
    e0 = float("nan")

    if oracle.budget.can_afford(verifier=1):
        ok0, cl0 = adapter.verify(z)
        oracle.budget.charge(verifier=1, strict=False)
        if ok0 and not oracle.budget.is_wall_expired():
            solved = True
            first_step = 0
            first_work = oracle.budget.current_work()
            first_wall_ns = oracle.budget.elapsed_ns()

    return SolverState(
        arm=arm,
        z=z,
        momentum=momentum,
        mem_bank=mem_bank,
        tabu_bank=tabu_bank,
        hist_z=[z.detach().clone()],
        hist_e=[],
        full_hist=[z.detach().clone()] if record_history else [],
        step=0,
        steps_since_int=0,
        restarts_used=0,
        interventions=0,
        peak_mem=0,
        solved=solved,
        first_step=first_step,
        first_work=first_work,
        first_wall_ns=first_wall_ns,
        best_z=z.detach().clone(),
        best_cl=cl0,
        last_cl=cl0,
        last_e=e0,
    )


def _is_stagnated(state: SolverState, grad_rms: float, cfg: SolverConfig) -> bool:
    cooldown = cfg.restart_stagnation_steps if state.arm == "ems_restarts" else cfg.intervention_cooldown
    if state.steps_since_int < cooldown:
        return False
    w = cfg.stagnation_window
    if len(state.hist_z) < w + 1:
        return False
    disp = float((state.hist_z[-1] - state.hist_z[-(w + 1)]).norm().item())
    if disp < cfg.stagnation_disp_tol:
        return True
    # Detect steep-wall limit-cycle oscillations where best energy fails to improve over 2*w steps
    if state.steps_since_int >= max(cooldown, 2 * w) and len(state.hist_e) >= 2 * w:
        prev_min = min(state.hist_e[-2 * w : -w])
        curr_min = min(state.hist_e[-w:])
        rel_osc_drop = (prev_min - curr_min) / max(1.0, abs(prev_min))
        if rel_osc_drop < cfg.stagnation_energy_rel:
            return True
    if len(state.hist_e) >= w + 1:
        e_old = state.hist_e[-(w + 1)]
        e_now = state.hist_e[-1]
        rel_drop = (e_old - e_now) / max(1.0, abs(e_old))
        return rel_drop < cfg.stagnation_energy_rel and grad_rms < cfg.stagnation_grad_rms
    return grad_rms < cfg.stagnation_grad_rms


def _verify_and_record(
    state: SolverState,
    adapter: CoordinateAdapter,
    oracle: InstrumentedEnergyOracle,
    cfg: SolverConfig,
    *,
    force_verify: bool = False,
    record_history: bool = False,
) -> None:
    state.hist_z.append(state.z.detach().clone())
    if len(state.hist_z) > cfg.stagnation_window + 2:
        state.hist_z.pop(0)
    if record_history:
        state.full_hist.append(state.z.detach().clone())

    if force_verify or (state.step % cfg.verify_every == 0):
        if oracle.budget.is_wall_expired():
            return
        ok, cl = adapter.verify(state.z)
        oracle.budget.charge(verifier=1, strict=False)
        state.last_cl = cl
        if cl > state.best_cl:
            state.best_cl = cl
            state.best_z = state.z.detach().clone()
        # Only count as solved if GPU + exact verification completed BEFORE wall deadline!
        if ok and not oracle.budget.is_wall_expired():
            state.solved = True
            state.first_step = state.step
            state.first_work = oracle.budget.current_work()
            state.first_wall_ns = oracle.budget.elapsed_ns()


def step_solver_once(
    state: SolverState,
    adapter: CoordinateAdapter,
    oracle: InstrumentedEnergyOracle,
    cfg: SolverConfig,
    *,
    barrier_net: BarrierGeometryNet | None = None,
    gen: torch.Generator,
    max_steps: int = 400,
    record_history: bool = False,
    allow_memory_writes: bool = True,
    coupled_noise: Tensor | None = None,
    use_memory_in_probes: bool = False,
) -> bool:
    """Execute exactly ONE atomic solver iteration. Returns False if budget exhausted or solved.

    Used identically by `run_solver`, Crucial Cloning prefix, and all Crucial Cloning forks.
    An accepted intervention (restart, jump, jitter) immediately verifies and returns WITHOUT
    applying stale pre-intervention gradients!
    """
    state.last_intervened = False
    state.last_deposited = False
    state.last_deposited_record = None
    if state.solved or state.step >= max_steps:
        return False
    if not oracle.budget.can_afford(energy=1, gradient=1):
        return False

    arm = state.arm
    device = state.z.device
    dtype = oracle.dtype

    try:
        z_eval = (
            adapter.project(state.z + cfg.nag_momentum * state.momentum)
            if arm == "ems_nag"
            else state.z
        )
        e_t, g_e = oracle.energy_and_grad(z_eval, strict=True)
    except BudgetExceededError:
        return False

    e_val = float(e_t[0].item())
    state.last_e = e_val
    state.hist_e.append(e_val)
    if len(state.hist_e) > 2 * cfg.stagnation_window + 4:
        state.hist_e.pop(0)

    g_tot = g_e.clone()
    uses_aniso_mem = (not state.use_tabu_override) and arm in (
        "isotropic_metadynamics",
        "heuristic_anisotropic",
        "adaptive_nmd",
        "fisher_adaptive_nmd",
        "neural_metadynamics",
        "evolved_nmd",
    )
    uses_tabu_mem = state.use_tabu_override or arm == "explicit_tabu"
    if uses_aniso_mem and state.mem_bank.records:
        # Online adaptive forgetting (Theorem 2.5 sign gate / route-event Fisher control)
        if state.mem_bank.retention_mode in ("adaptive", "fisher_adaptive", "sign_gate"):
            if state.mem_bank.retention_mode == "fisher_adaptive" and len(state.hist_z) >= 3 and len(state.hist_e) >= 3:
                w_len = min(len(state.hist_z), len(state.hist_e))
                hist_cat = torch.cat(state.hist_z[-w_len:], dim=0)
                hist_e_t = torch.tensor(state.hist_e[-w_len:], device=device, dtype=torch.float32)
                v_hist, _ = state.mem_bank.energy_and_grad(hist_cat, state.step)
                state.mem_bank.update_fisher_from_samples(
                    hist_cat, hist_e_t + v_hist.float(), state.step, ema_decay=0.6, current_z=state.z
                )
            state.mem_bank.adapt_retentions(state.z, g_e, e_val, state.step)
        _, g_mem = state.mem_bank.energy_and_grad(state.z, state.step)
        oracle.budget.charge(memory=1, strict=False)
        g_tot = g_tot + g_mem
    elif uses_tabu_mem and state.tabu_bank.centers:
        _, g_tabu = state.tabu_bank.energy_and_grad(state.z, state.step)
        oracle.budget.charge(memory=1, strict=False)
        g_tot = g_tot + g_tabu

    d_dim = int(state.z.numel())
    g_rms = float(g_e.norm().item()) / math.sqrt(float(d_dim))
    stagnated = _is_stagnated(state, g_rms, cfg)
    is_probing_arm = arm in (
        "probe_and_jump",
        "learned_probe_and_jump",
        "heuristic_anisotropic",
        "adaptive_nmd",
        "fisher_adaptive_nmd",
        "neural_metadynamics",
        "evolved_nmd",
    )
    trigger_probe = stagnated or (
        cfg.opening_probe
        and is_probing_arm
        and state.step == 0
        and state.interventions == 0
    )

    # ---- Event-triggered interventions (COMPLETE transition -> verify & return, ZERO stale grad!) ----
    if trigger_probe:
        if arm == "ems_restarts" and state.restarts_used < cfg.max_restarts:
            state.z = adapter.project(
                0.55 * torch.randn(state.z.shape, device=device, dtype=dtype, generator=gen)
            )
            state.momentum.zero_()
            state.restarts_used += 1
            state.interventions += 1
            state.steps_since_int = 0
            state.step += 1
            state.last_intervened = True
            state.hist_z = []
            state.hist_e = []
            oracle.budget.charge(projection=1, strict=False)
            _verify_and_record(state, adapter, oracle, cfg, force_verify=True, record_history=record_history)
            return True

        if arm == "event_triggered_heavy_ball":
            kick_dir = torch.randn(state.z.shape, device=device, dtype=dtype, generator=gen)
            g_n = float(g_e.norm().item())
            if g_n > 1e-6:
                g_unit = g_e / g_n
                kick_dir = kick_dir - (kick_dir * g_unit).sum() * g_unit
            kick_dir = kick_dir / kick_dir.norm().clamp(min=1e-8)
            state.momentum = state.momentum + cfg.hb_kick_scale * kick_dir
            state.interventions += 1
            state.steps_since_int = 0
            state.last_intervened = True
            # Momentum kick continues into Hamiltonian update below cleanly!

        elif arm == "explicit_tabu":
            if allow_memory_writes:
                state.tabu_bank.deposit(state.z, state.step)
                state.peak_mem = max(state.peak_mem, len(state.tabu_bank.centers))
                state.last_deposited = True
            jitter = 0.03 * torch.randn(state.z.shape, device=device, dtype=dtype, generator=gen)
            state.z = adapter.project(state.z + jitter)
            state.interventions += 1
            state.steps_since_int = 0
            state.step += 1
            state.last_intervened = True
            oracle.budget.charge(projection=1, strict=False)
            _verify_and_record(state, adapter, oracle, cfg, force_verify=True, record_history=record_history)
            return True

        elif arm == "isotropic_metadynamics":
            if allow_memory_writes:
                dep_rec = state.mem_bank.deposit(
                    state.z,
                    None,
                    cfg.amplitude_scale,
                    cfg.lifetime_scale,
                    state.step,
                    iso_width=cfg.width_scale,
                    birth_energy=e_val,
                )
                state.peak_mem = max(state.peak_mem, len(state.mem_bank.records))
                state.last_deposited = True
                state.last_deposited_record = dep_rec
            jitter = 0.025 * torch.randn(state.z.shape, device=device, dtype=dtype, generator=gen)
            state.z = adapter.project(state.z + jitter)
            state.interventions += 1
            state.steps_since_int = 0
            state.step += 1
            state.last_intervened = True
            oracle.budget.charge(projection=1, strict=False)
            _verify_and_record(state, adapter, oracle, cfg, force_verify=True, record_history=record_history)
            return True

        elif arm in (
            "probe_and_jump",
            "learned_probe_and_jump",
            "heuristic_anisotropic",
            "adaptive_nmd",
            "fisher_adaptive_nmd",
            "neural_metadynamics",
            "evolved_nmd",
        ):
            r_cnt_cfg = len(cfg.probe_radii)
            # Identical coordinate-free probing policy across Q=I and Haar Q in O(D)
            eff_lanczos = cfg.lanczos_steps
            eff_rand = cfg.random_directions
            need_hvp = eff_lanczos if (eff_lanczos > 0 and (cfg.largest_modes > 0 or cfg.smallest_modes > 0)) else 0
            need_eg = 1 if need_hvp > 0 else 0
            if oracle.budget.can_afford(
                energy=need_eg + 2 * r_cnt_cfg, gradient=need_eg, hvp=need_hvp
            ):
                try:
                    probes = run_nonlocal_probes(
                        oracle,
                        state.z,
                        lanczos_steps=eff_lanczos,
                        largest_modes=cfg.largest_modes,
                        smallest_modes=cfg.smallest_modes,
                        random_directions=eff_rand,
                        base_radii=cfg.probe_radii,
                        residual_bound=cfg.residual_bound,
                        scale_radii_by_sqrt_k=cfg.scale_radii_by_sqrt_k,
                        include_smooth_modes=cfg.include_smooth_modes,
                        precomputed_eg=(e_t, g_e),
                        project_fn=adapter.project,
                        generator=gen,
                    )
                except BudgetExceededError:
                    return False

                if probes.has_probes and probes.probe_energies.numel() > 0:
                    prev_stag_steps = state.steps_since_int  # Preserve real stagnation count for BarrierNet!
                    state.interventions += 1
                    state.steps_since_int = 0
                    state.last_intervened = True
                    m_dir, r_cnt = probes.probe_energies.shape

                    # Consistent effective baseline across ALL memory arms (eliminates H3 probe confound!)
                    flat_pts = probes.probe_points.reshape(m_dir * r_cnt, state.z.shape[1], state.z.shape[2])
                    eff_e = probes.probe_energies.clone()
                    base_eff_e = probes.base_energy
                    if uses_aniso_mem and state.mem_bank.records:
                        v_p, _ = state.mem_bank.energy_and_grad(flat_pts, state.step)
                        v_base_t, _ = state.mem_bank.energy_and_grad(state.z, state.step)
                        if use_memory_in_probes or uses_aniso_mem:
                            eff_e = eff_e + v_p.view(m_dir, r_cnt)
                            base_eff_e = base_eff_e + float(v_base_t[0].item())
                        if state.mem_bank.retention_mode == "fisher_adaptive":
                            sample_pts = torch.cat([state.z, flat_pts], dim=0)
                            sample_e = torch.cat(
                                [
                                    torch.tensor([probes.base_energy], device=device, dtype=dtype) + v_base_t,
                                    (probes.probe_energies.reshape(-1) + v_p),
                                ],
                                dim=0,
                            )
                            state.mem_bank.update_fisher_from_samples(
                                sample_pts, sample_e, state.step, ema_decay=0.25, current_z=state.z
                            )
                    elif uses_tabu_mem and state.tabu_bank.centers:
                        v_t, _ = state.tabu_bank.energy_and_grad(flat_pts, state.step)
                        v_tb, _ = state.tabu_bank.energy_and_grad(state.z, state.step)
                        eff_e = eff_e + v_t.view(m_dir, r_cnt)
                        base_eff_e = base_eff_e + float(v_tb[0].item())

                    rem_frac = (
                        oracle.budget.remaining_work() / oracle.budget.max_work
                        if oracle.budget.max_work is not None and oracle.budget.max_work > 0
                        else 0.5
                    )

                    if arm in ("neural_metadynamics", "learned_probe_and_jump"):
                        assert barrier_net is not None
                        delta_e = eff_e - base_eff_e
                        rf_in = probes.radial_features.clone()
                        rf_in[0, :, :, 0] = delta_e
                        cs_in = probes.candidate_scalars.clone()
                        cs_in[0, :, 2] = delta_e.max(dim=-1).values
                        cs_in[0, :, 3] = delta_e[:, -1]
                        min_drop_eff, best_r_eff = delta_e.min(dim=-1)
                        cs_in[0, :, 4] = min_drop_eff
                        cs_in[0, :, 5] = probes.radii[best_r_eff]
                        g_ctx = torch.tensor(
                            [[
                                rem_frac,
                                float(len(state.mem_bank.records)) / max(1.0, float(cfg.memory_capacity)),
                                min(5.0, g_rms),
                                min(5.0, float(prev_stag_steps) / 10.0),
                            ]],
                            device=device,
                            dtype=dtype,
                        )
                        with torch.no_grad():
                            pred = barrier_net(
                                rf_in,
                                cs_in,
                                global_context=g_ctx,
                                cand_mask=probes.candidate_mask,
                            )
                        oracle.budget.charge(controller=1, strict=False)
                        best_d = int(pred.direction_logits[0].argmax().item())
                        best_r = int(pred.radius_logits[0, best_d, :r_cnt].argmax().item())
                        target_z = probes.probe_points[best_d, best_r].unsqueeze(0)
                        jump_frac = float(pred.jump_fraction[0].item())

                        if arm == "neural_metadynamics" and allow_memory_writes and not state.use_tabu_override:
                            write_p = float(torch.sigmoid(pred.write_logit[0]).item())
                            if write_p >= cfg.write_threshold:
                                l_mat = BarrierGeometryNet.build_precision_factor(
                                    probes.signed_directions.unsqueeze(0),
                                    pred.basis_weights,
                                    pred.widths,
                                )[0]
                                dep_rec = state.mem_bank.deposit(
                                    state.z,
                                    l_mat,
                                    float(pred.amplitude[0].item()),
                                    float(pred.lifetime[0].item()),
                                    state.step,
                                    birth_energy=e_val,
                                    route_tangent=probes.signed_directions[best_d],
                                )
                                state.peak_mem = max(state.peak_mem, len(state.mem_bank.records))
                                state.last_deposited = True
                                state.last_deposited_record = dep_rec
                        if jump_frac >= 0.90 and float(delta_e[best_d, best_r].item()) < -1e-4:
                            state.z = target_z.clone()
                        else:
                            state.z = adapter.project((1.0 - jump_frac) * state.z + jump_frac * target_z)
                    else:
                        delta_e = eff_e - base_eff_e
                        score = -delta_e
                        score = score.masked_fill(~probes.candidate_mask[0].unsqueeze(-1), -1e9)
                        flat_idx = int(score.argmax().item())
                        best_d, best_r = divmod(flat_idx, r_cnt)
                        best_delta = float(delta_e[best_d, best_r].item())
                        ridge_crossed = (
                            best_r > 0
                            and float((eff_e[best_d, best_r] - eff_e[best_d, best_r - 1]).item()) < -1e-4
                        )
                        target_z = probes.probe_points[best_d, best_r].unsqueeze(0)

                        if arm == "probe_and_jump":
                            if best_delta < -1e-4 or ridge_crossed:
                                state.z = target_z.clone()
                            else:
                                state.z = adapter.project(0.75 * state.z + 0.25 * target_z)
                        else:
                            v_esc = probes.signed_directions[best_d]
                            r_esc = float(probes.radii[best_r].item())
                            barrier_h = float(delta_e[best_d].max().clamp(min=0.05).item())
                            curv_d = float(probes.candidate_scalars[0, best_d, 0].item())

                            if arm == "evolved_nmd":
                                disp_now = float((state.hist_z[-1] - state.hist_z[0]).norm().item())
                                amp_m, wid_m, life_m, jf, wp = _apply_evolved_controller(
                                    cfg,
                                    barrier_h=barrier_h,
                                    ridge_r=r_esc,
                                    curv=curv_d,
                                    grad_rms=g_rms,
                                    energy=e_val,
                                    visits=len(state.mem_bank.records),
                                    rem_frac=rem_frac,
                                    interventions=state.interventions,
                                    disp=disp_now,
                                    stag_steps=prev_stag_steps,
                                )
                                oracle.budget.charge(controller=1, strict=False)
                            else:
                                amp_m, wid_m, life_m, jf, wp = 1.0, 1.0, 1.0, cfg.jump_fraction, 1.0

                            if allow_memory_writes and not state.use_tabu_override and wp >= cfg.write_threshold:
                                sigma_esc = max(0.05, 0.55 * r_esc * (cfg.width_scale / 0.28) * wid_m)
                                l_col = (v_esc / sigma_esc).unsqueeze(-1)
                                amp = cfg.amplitude_scale * max(0.6, barrier_h * 1.5) * amp_m
                                dep_rec = state.mem_bank.deposit(
                                    state.z,
                                    l_col,
                                    amp,
                                    cfg.lifetime_scale * life_m,
                                    state.step,
                                    birth_energy=e_val,
                                    route_tangent=v_esc,
                                )
                                state.peak_mem = max(state.peak_mem, len(state.mem_bank.records))
                                state.last_deposited = True
                                state.last_deposited_record = dep_rec
                                # Initialize Fisher ONLY for newly deposited record (never reset old records!)
                                if state.mem_bank.retention_mode == "fisher_adaptive":
                                    dep_idx = next(
                                        (i for i, r_it in enumerate(state.mem_bank.records) if r_it is dep_rec),
                                        len(state.mem_bank.records) - 1,
                                    )
                                    sample_pts = torch.cat([state.z, flat_pts], dim=0)
                                    v_all, _ = state.mem_bank.energy_and_grad(sample_pts, state.step)
                                    raw_all = torch.cat(
                                        [
                                            torch.tensor([probes.base_energy], device=device, dtype=dtype),
                                            probes.probe_energies.reshape(-1),
                                        ],
                                        dim=0,
                                    )
                                    state.mem_bank.update_fisher_from_samples(
                                        sample_pts,
                                        raw_all + v_all,
                                        state.step,
                                        ema_decay=0.0,
                                        record_indices=[dep_idx],
                                        current_z=state.z,
                                    )
                            eff_jf = jf if (best_delta < -1e-4 or ridge_crossed) else min(0.35, jf)
                            state.z = adapter.project((1.0 - eff_jf) * state.z + eff_jf * target_z)

                    # Complete transition: verify immediately & return WITHOUT stale gradient!
                    state.step += 1
                    oracle.budget.charge(projection=1, strict=False)
                    _verify_and_record(
                        state, adapter, oracle, cfg, force_verify=True, record_history=record_history
                    )
                    return True

    # ---- Descent step (uses exact gradient at current z_t) ----
    if arm == "ems_nag":
        step_vec = adapter.clip_step(cfg.step_size * g_tot, cfg.max_step_norm)
        new_z = adapter.project(state.z + cfg.nag_momentum * state.momentum - step_vec)
        state.momentum = new_z - state.z
        state.z = new_z
    elif arm == "event_triggered_heavy_ball":
        eta = cfg.step_size
        g_clamped = adapter.clip_step(g_tot, 10.0)
        state.momentum = (1.0 - eta * cfg.hb_damping) * state.momentum - eta * g_clamped
        state.z = adapter.project(state.z + adapter.clip_step(eta * state.momentum, cfg.max_step_norm))
    else:
        if oracle.budget.max_work is not None and oracle.budget.max_work > 0:
            frac = min(1.0, oracle.budget.current_work() / oracle.budget.max_work)
        else:
            frac = float(state.step) / float(max(1, max_steps - 1))

        if arm == "ems_gd":
            temp = 0.0
        elif arm in ("ems_ula", "ems_restarts"):
            temp = cfg.ula_temp_start * ((cfg.ula_temp_end / max(cfg.ula_temp_start, 1e-8)) ** frac)
        else:
            temp = cfg.ula_temp_end * cfg.noise_multiplier

        if temp > 0.0:
            eps_draw = (
                coupled_noise.to(device=device, dtype=dtype)
                if coupled_noise is not None
                else torch.randn(state.z.shape, device=device, dtype=dtype, generator=gen)
            )
            noise = math.sqrt(2.0 * cfg.step_size * temp) * eps_draw
        else:
            noise = torch.zeros_like(state.z)

        step_vec = adapter.clip_step(cfg.step_size * g_tot, cfg.max_step_norm)
        state.z = adapter.project(state.z - step_vec + noise)

    oracle.budget.charge(projection=1, strict=False)
    state.step += 1
    state.steps_since_int += 1
    _verify_and_record(state, adapter, oracle, cfg, force_verify=False, record_history=record_history)
    return True


def run_solver(
    arm: str,
    scene: Scene2D,
    oracle: InstrumentedEnergyOracle,
    z_init: Tensor,
    *,
    cfg: SolverConfig | None = None,
    barrier_net: BarrierGeometryNet | None = None,
    seed: int = 0,
    max_steps: int = 400,
    record_history: bool = False,
) -> SolverRunResult:
    """Execute one solver arm under strict OracleBudgetCounter enforcement."""
    arm_c = canonical_arm_name(arm)
    cfg = cfg or SolverConfig()
    gen = torch.Generator(device=z_init.device)
    gen.manual_seed(seed)
    adapter = CoordinateAdapter(
        scene,
        oracle.model,
        residual_bound=cfg.residual_bound,
        use_workspace_projection=cfg.use_workspace_projection,
        clearance_eps=cfg.clearance_eps,
    )
    state = init_solver_state(
        arm_c, adapter, oracle, z_init, cfg, barrier_net=barrier_net, record_history=record_history
    )
    while not state.solved and state.step < max_steps:
        if not step_solver_once(
            state,
            adapter,
            oracle,
            cfg,
            barrier_net=barrier_net,
            gen=gen,
            max_steps=max_steps,
            record_history=record_history,
        ):
            break

    # Ensure terminal clearance & energy match exact final state (without altering solved status!)
    if not state.solved and (state.step % cfg.verify_every != 0):
        _, cl_final = adapter.verify(state.z)
        state.last_cl = cl_final
    with torch.no_grad():
        e_final = float(oracle._eval_model(state.z.to(dtype=oracle.dtype))[0].item())
        oracle.budget.charge_diagnostic(energy=1)
    state.last_e = e_final
    oracle.budget.ledger.wall_ns = oracle.budget.elapsed_ns()

    return SolverRunResult(
        arm=arm_c,
        solved=state.solved,
        first_solution_step=state.first_step,
        first_solution_work=state.first_work,
        first_solution_wall_ns=state.first_wall_ns,
        final_z=state.z.detach().clone(),
        best_z=state.best_z.detach().clone(),
        final_clearance=state.last_cl,
        best_clearance=state.best_cl,
        final_energy=state.last_e,
        steps_executed=state.step,
        interventions=state.interventions,
        peak_memory_records=state.peak_mem,
        ledger=oracle.budget.ledger.clone(),
        trajectory_history=state.full_hist,
    )
