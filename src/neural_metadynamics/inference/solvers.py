"""All 9 fair inference arms sharing identical OracleBudgetCounter, state, and exact verifier."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch
from torch import Tensor

from neural_metadynamics.envs.scene import Scene2D, residual_to_full_path
from neural_metadynamics.inference.budget import BudgetExceededError, OracleLedger
from neural_metadynamics.inference.memory import (
    AnisotropicMemoryBank,
    ExplicitTabuBank,
    MemoryGeometry,
)
from neural_metadynamics.inference.oracle import InstrumentedEnergyOracle
from neural_metadynamics.inference.probing import project_residual, run_nonlocal_probes
from neural_metadynamics.model.barrier_net import BarrierGeometryNet
from neural_metadynamics.native import verify_paths

SolverArm = Literal[
    "ems_gd",
    "ems_nag",
    "ems_ula",
    "ems_restarts",
    "shape_hamiltonian",
    "probe_and_jump",
    "isotropic_metadynamics",
    "explicit_tabu",
    "neural_metadynamics",
    "evolved_nmd",
]

ALL_SOLVER_ARMS: tuple[SolverArm, ...] = (
    "ems_gd",
    "ems_nag",
    "ems_ula",
    "ems_restarts",
    "shape_hamiltonian",
    "probe_and_jump",
    "isotropic_metadynamics",
    "explicit_tabu",
    "neural_metadynamics",
    "evolved_nmd",
)


@dataclass(frozen=True, slots=True)
class SolverConfig:
    """Hyperparameters shared or evolved across inference arms."""

    step_size: float = 0.04
    ula_temp_start: float = 0.015
    ula_temp_end: float = 0.001
    residual_bound: float = 1.20
    stagnation_window: int = 8
    stagnation_disp_tol: float = 0.015
    stagnation_grad_tol: float = 0.15
    intervention_cooldown: int = 10
    max_restarts: int = 8
    restart_stagnation_steps: int = 16
    # Probing parameters (shared identically between probe_and_jump & neural_metadynamics)
    lanczos_steps: int = 6
    largest_modes: int = 2
    smallest_modes: int = 2
    random_directions: int = 2
    probe_radii: tuple[float, ...] = (0.04, 0.10, 0.20, 0.35)
    # Metadynamics & evolved plasticity parameters
    amplitude_scale: float = 1.5
    width_scale: float = 0.28
    lifetime_scale: float = 48.0
    memory_capacity: int = 8
    memory_geometry: MemoryGeometry = "localized_low_rank"
    perp_width: float = 0.85
    jump_fraction: float = 0.55
    noise_multiplier: float = 0.15
    write_threshold: float = 0.35
    force_cap: float = 8.0
    # Nesterov accelerated gradient (EMS-NAG strong momentum baseline)
    nag_momentum: float = 0.85
    # Hamiltonian (SHAPE-inspired) parameters
    ham_damping: float = 0.35
    ham_kick_scale: float = 0.45
    # Explicit Tabu parameters
    tabu_radius: float = 0.65
    tabu_strength: float = 2.5
    # Verification cadence
    verify_every: int = 1


@dataclass(slots=True)
class SolverRunResult:
    """Complete verified outcome and telemetry of one solver run."""

    arm: SolverArm
    solved: bool
    first_solution_step: int | None
    first_solution_work: float | None
    first_solution_wall_ns: int | None
    final_z: Tensor  # [1, K, 2]
    best_z: Tensor  # [1, K, 2]
    final_clearance: float
    best_clearance: float
    final_energy: float
    steps_executed: int
    interventions: int
    peak_memory_records: int
    ledger: OracleLedger
    trajectory_history: list[Tensor] = field(default_factory=list)


def verify_canonical_z(scene: Scene2D, z_canon: Tensor) -> tuple[bool, float]:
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
    )
    return bool(st[0] == 1), float(mc[0])


def _stagnated(
    history_z: list[Tensor],
    grad_norm: float,
    cfg: SolverConfig,
    steps_since_last: int,
) -> bool:
    if steps_since_last < cfg.intervention_cooldown:
        return False
    if len(history_z) < cfg.stagnation_window:
        return False
    disp = float((history_z[-1] - history_z[-cfg.stagnation_window]).norm().item())
    return disp < cfg.stagnation_disp_tol or grad_norm < cfg.stagnation_grad_tol


def run_solver(
    arm: SolverArm,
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
    cfg = cfg or SolverConfig()
    device = z_init.device
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    z = project_residual(z_init.detach().float().clone(), bound=cfg.residual_bound)
    momentum = torch.zeros_like(z)
    mem_bank = AnisotropicMemoryBank(
        capacity=cfg.memory_capacity,
        geometry=cfg.memory_geometry,
        perp_width=cfg.perp_width,
        max_amplitude=max(1.0, cfg.amplitude_scale * 2.5),
        max_force=cfg.force_cap,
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

    ok0, cl0 = verify_canonical_z(scene, z)
    oracle.budget.charge(verifier=1, strict=False)
    best_z = z.clone()
    best_cl = cl0
    last_cl = cl0
    last_e = float("inf")
    if ok0:
        solved = True
        first_step = 0
        first_work = oracle.budget.ledger.scalar_work(oracle.budget.hvp_weight)
        first_wall_ns = oracle.budget.elapsed_ns()

    hist_recent: list[Tensor] = [z.detach().clone()]
    full_hist: list[Tensor] = [z.detach().clone()] if record_history else []
    interventions = 0
    peak_mem = 0
    steps_since_int = 0
    restarts_used = 0
    step = 0

    while not solved and step < max_steps:
        if not oracle.budget.can_afford(energy=1, gradient=1):
            break
        try:
            z_eval = project_residual(z + cfg.nag_momentum * momentum, bound=cfg.residual_bound) if arm == "ems_nag" else z
            e_t, g_e = oracle.energy_and_grad(z_eval, strict=True)
        except BudgetExceededError:
            break
        last_e = float(e_t[0].item())
        g_tot = g_e.clone()

        # Memory / tabu force
        if arm in ("isotropic_metadynamics", "neural_metadynamics", "evolved_nmd") and mem_bank.records:
            _, g_mem = mem_bank.energy_and_grad(z, step)
            oracle.budget.charge(memory=1, strict=False)
            g_tot = g_tot + g_mem
        elif arm == "explicit_tabu" and tabu_bank.centers:
            _, g_tabu = tabu_bank.energy_and_grad(z, step)
            oracle.budget.charge(memory=1, strict=False)
            g_tot = g_tot + g_tabu

        g_norm = float(g_e.norm().item())
        stagnated = _stagnated(hist_recent, g_norm, cfg, steps_since_int)

        # ---- Event-triggered interventions ----
        if stagnated:
            if arm == "ems_restarts" and restarts_used < cfg.max_restarts:
                z = project_residual(
                    0.55 * torch.randn(z.shape, device=device, dtype=torch.float32, generator=gen),
                    bound=cfg.residual_bound,
                )
                momentum.zero_()
                restarts_used += 1
                interventions += 1
                steps_since_int = 0
                hist_recent = [z.detach().clone()]
            elif arm == "shape_hamiltonian":
                # Event-triggered Port-Hamiltonian momentum kick along orthogonal escape direction
                kick_dir = torch.randn(z.shape, device=device, dtype=torch.float32, generator=gen)
                if g_norm > 1e-6:
                    # Prefer orthogonal to current stagnant gradient to cross transverse ridge
                    g_unit = g_e / g_norm
                    kick_dir = kick_dir - (kick_dir * g_unit).sum() * g_unit
                kick_dir = kick_dir / kick_dir.norm().clamp(min=1e-8)
                momentum = momentum + cfg.ham_kick_scale * kick_dir
                interventions += 1
                steps_since_int = 0
            elif arm == "explicit_tabu":
                tabu_bank.deposit(z, step)
                jitter = 0.03 * torch.randn(z.shape, device=device, dtype=torch.float32, generator=gen)
                z = project_residual(z + jitter, bound=cfg.residual_bound)
                interventions += 1
                peak_mem = max(peak_mem, len(tabu_bank.centers))
                steps_since_int = 0
            elif arm == "isotropic_metadynamics":
                d_dim = int(z.numel())
                l_iso = (1.0 / max(cfg.width_scale, 0.05)) * torch.eye(d_dim, device=device, dtype=torch.float32)
                mem_bank.deposit(z, l_iso, cfg.amplitude_scale, cfg.lifetime_scale, step)
                jitter = 0.025 * torch.randn(z.shape, device=device, dtype=torch.float32, generator=gen)
                z = project_residual(z + jitter, bound=cfg.residual_bound)
                interventions += 1
                peak_mem = max(peak_mem, len(mem_bank.records))
                steps_since_int = 0
            elif arm in ("probe_and_jump", "neural_metadynamics", "evolved_nmd"):
                min_needed = 2 + 2 * cfg.lanczos_steps + 2 * len(cfg.probe_radii)
                if oracle.budget.can_afford(energy=min_needed):
                    probes = run_nonlocal_probes(
                        oracle,
                        z,
                        lanczos_steps=cfg.lanczos_steps,
                        largest_modes=cfg.largest_modes,
                        smallest_modes=cfg.smallest_modes,
                        random_directions=cfg.random_directions,
                        base_radii=cfg.probe_radii,
                        residual_bound=cfg.residual_bound,
                        generator=gen,
                    )
                    interventions += 1
                    steps_since_int = 0
                    m_dir, r_cnt = probes.probe_energies.shape

                    if barrier_net is not None and arm in ("neural_metadynamics", "evolved_nmd"):
                        with torch.no_grad():
                            pred = barrier_net(probes.radial_features, probes.candidate_scalars)
                        oracle.budget.charge(controller=1, strict=False)
                        best_d = int(pred.direction_logits[0].argmax().item())
                        best_r = int(pred.radius_logits[0, best_d].argmax().item())
                        target_z = probes.probe_points[best_d, best_r].unsqueeze(0)
                        jump_frac = float(pred.jump_fraction[0].item()) * (
                            cfg.jump_fraction if arm == "evolved_nmd" else 1.0
                        )
                        write_p = float(torch.sigmoid(pred.write_logit[0]).item())
                        if write_p >= cfg.write_threshold:
                            l_mat = BarrierGeometryNet.build_precision_factor(
                                probes.signed_directions.unsqueeze(0),
                                pred.basis_weights,
                                pred.widths * (cfg.width_scale / 0.28),
                            )[0]
                            mem_bank.deposit(
                                z,
                                l_mat,
                                float(pred.amplitude[0].item()) * cfg.amplitude_scale,
                                float(pred.lifetime[0].item()) * (cfg.lifetime_scale / 48.0),
                                step,
                            )
                            peak_mem = max(peak_mem, len(mem_bank.records))
                        z = project_residual(
                            (1.0 - jump_frac) * z + jump_frac * target_z,
                            bound=cfg.residual_bound,
                        )
                    else:
                        # Nonlocal barrier-crossing heuristic using identical probe evaluations:
                        # Prefer probes that descend after crossing a barrier (or lowest probe energy).
                        delta_e = probes.probe_energies - probes.base_energy  # [M_dir, R]
                        # Score rewards low terminal/post-barrier energy AND escaping away from z
                        score = -delta_e + 0.05 * probes.radii.view(1, r_cnt)
                        flat_idx = int(score.argmax().item())
                        best_d, best_r = divmod(flat_idx, r_cnt)
                        target_z = probes.probe_points[best_d, best_r].unsqueeze(0)

                        if arm == "probe_and_jump":
                            # Pure memoryless jump to chosen nonlocal probe!
                            z = target_z.clone()
                        else:
                            # Anisotropic rank-1/rank-2 basin reshaping aligned with chosen escape direction
                            v_esc = probes.signed_directions[best_d]
                            r_esc = float(probes.radii[best_r].item())
                            sigma_esc = max(0.05, 0.55 * r_esc * (cfg.width_scale / 0.28))
                            l_col = (v_esc / sigma_esc).unsqueeze(-1)
                            # Estimate local curvature along v_esc via probe energy rise
                            barrier_h = float(delta_e[best_d].max().clamp(min=0.05).item())
                            amp = cfg.amplitude_scale * max(0.6, barrier_h * 1.5)
                            mem_bank.deposit(z, l_col, amp, cfg.lifetime_scale, step)
                            peak_mem = max(peak_mem, len(mem_bank.records))
                            jf = cfg.jump_fraction
                            z = project_residual(
                                (1.0 - jf) * z + jf * target_z,
                                bound=cfg.residual_bound,
                            )

        # ---- Descent step ----
        if arm == "ems_nag":
            step_vec = (cfg.step_size * g_tot).clamp(-0.25, 0.25)
            momentum = cfg.nag_momentum * momentum - step_vec
            z = project_residual(z + momentum, bound=cfg.residual_bound)
        elif arm == "shape_hamiltonian":
            eta = cfg.step_size
            momentum = (1.0 - eta * cfg.ham_damping) * momentum - eta * g_tot.clamp(-10.0, 10.0)
            z = project_residual(z + eta * momentum, bound=cfg.residual_bound)
        else:
            frac = float(step) / float(max(1, max_steps - 1))
            if arm == "ems_gd":
                temp = 0.0
            elif arm in ("ems_ula", "ems_restarts"):
                temp = cfg.ula_temp_start * ((cfg.ula_temp_end / max(cfg.ula_temp_start, 1e-8)) ** frac)
            else:
                temp = cfg.ula_temp_end * cfg.noise_multiplier
            noise = (
                math.sqrt(2.0 * cfg.step_size * temp)
                * torch.randn(z.shape, device=device, dtype=torch.float32, generator=gen)
                if temp > 0.0
                else torch.zeros_like(z)
            )
            step_vec = (cfg.step_size * g_tot).clamp(-0.25, 0.25)
            z = project_residual(z - step_vec + noise, bound=cfg.residual_bound)

        oracle.budget.charge(projection=1, strict=False)
        step += 1
        steps_since_int += 1
        hist_recent.append(z.detach().clone())
        if len(hist_recent) > cfg.stagnation_window + 2:
            hist_recent.pop(0)
        if record_history:
            full_hist.append(z.detach().clone())

        if step % cfg.verify_every == 0:
            ok, cl = verify_canonical_z(scene, z)
            oracle.budget.charge(verifier=1, strict=False)
            last_cl = cl
            if cl > best_cl:
                best_cl = cl
                best_z = z.clone()
            if ok:
                solved = True
                first_step = step
                first_work = oracle.budget.ledger.scalar_work(oracle.budget.hvp_weight)
                first_wall_ns = oracle.budget.elapsed_ns()
                break

    oracle.budget.ledger.wall_ns = oracle.budget.elapsed_ns()
    return SolverRunResult(
        arm=arm,
        solved=solved,
        first_solution_step=first_step,
        first_solution_work=first_work,
        first_solution_wall_ns=first_wall_ns,
        final_z=z.detach().clone(),
        best_z=best_z.detach().clone(),
        final_clearance=last_cl,
        best_clearance=best_cl,
        final_energy=last_e,
        steps_executed=step,
        interventions=interventions,
        peak_memory_records=peak_mem,
        ledger=oracle.budget.ledger.clone(),
        trajectory_history=full_hist,
    )
