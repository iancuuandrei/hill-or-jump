"""The Crucial Cloning Test: causal 4-arm fork isolating persistent memory from escape jump."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
from torch import Tensor

from neural_metadynamics.envs.scene import Scene2D
from neural_metadynamics.inference.budget import BudgetExceededError, OracleBudgetCounter
from neural_metadynamics.inference.memory import AnisotropicMemoryBank, ExplicitTabuBank
from neural_metadynamics.inference.oracle import InstrumentedEnergyOracle
from neural_metadynamics.inference.probing import project_residual, run_nonlocal_probes
from neural_metadynamics.inference.solvers import SolverConfig, verify_canonical_z

CloneBranch = Literal["keep", "erase", "sham", "tabu"]


@dataclass(frozen=True, slots=True)
class CloneBranchOutcome:
    branch: CloneBranch
    solved: bool
    returned_to_origin_basin: bool
    final_clearance: float
    steps_after_clone: int
    work_after_clone: float


@dataclass(frozen=True, slots=True)
class CrucialCloningTrial:
    scene_id: int
    scene_group_id: int
    family: str
    reached_crossing: bool
    return_eligible: bool
    solved_before_crossing: bool
    crossing_step: int | None
    origin_attractor_dist_at_cross: float
    branches: dict[CloneBranch, CloneBranchOutcome]


def relax_to_basin_attractor(
    model: nn.Module,
    obs: Tensor,
    mask: Tensor,
    z: Tensor,
    *,
    steps: int = 35,
    step_size: float = 0.04,
    bound: float = 1.20,
) -> Tensor:
    """Offline zero-memory PGD relaxation R(z) identifying the basin of attraction of z."""
    cur = project_residual(z.detach().float().clone(), bound=bound)
    for _ in range(steps):
        z_req = cur.detach().requires_grad_(True)
        with torch.autocast(device_type=z.device.type, enabled=False):
            e = model(obs, mask, z_req)
            g = torch.autograd.grad(e.sum(), z_req)[0]
        cur = project_residual(cur - (step_size * g).clamp(-0.2, 0.2), bound=bound)
    return cur.detach()


def _run_cloned_continuation(
    branch: CloneBranch,
    scene: Scene2D,
    model: nn.Module,
    obs: Tensor,
    mask: Tensor,
    z_cross: Tensor,
    origin_attractor: Tensor,
    mem_bank: AnisotropicMemoryBank,
    tabu_bank: ExplicitTabuBank,
    step_start: int,
    remaining_work: float,
    cfg: SolverConfig,
    coupled_noises: Tensor,  # [T_rem, 1, K, 2] shared across ALL 4 forks!
    basin_tol: float = 0.22,
    allow_second_escape: bool = True,
    second_escape_seed: int = 0,
) -> CloneBranchOutcome:
    """Run one post-crossing continuation (with optional non-degenerate second-escape policy)."""
    budget = OracleBudgetCounter(max_work=remaining_work)
    oracle = InstrumentedEnergyOracle(model, obs, mask, budget)
    z = z_cross.detach().clone()
    solved, cl = verify_canonical_z(scene, z)
    returned = False
    step = step_start
    steps_run = 0
    steps_since_int = 0
    max_rem = int(coupled_noises.shape[0])
    hist: list[Tensor] = [z.clone()]
    gen2 = torch.Generator(device=z.device).manual_seed(second_escape_seed)

    while not solved and steps_run < max_rem:
        if not budget.can_afford(energy=1, gradient=1):
            break
        try:
            _, g_e = oracle.energy_and_grad(z, strict=True)
        except BudgetExceededError:
            break
        g_tot = g_e.clone()
        if branch in ("keep", "sham") and mem_bank.records:
            _, g_m = mem_bank.energy_and_grad(z, step)
            g_tot = g_tot + g_m
        elif branch == "tabu" and tabu_bank.centers:
            _, g_t = tabu_bank.energy_and_grad(z, step)
            g_tot = g_tot + g_t

        # Non-degenerate second escape when trapped in a second invalid basin (K1 safeguard):
        # Under plain deterministic GD, B^c is forward-invariant so Erase cannot return without
        # noise or a second escape attempt!
        if allow_second_escape and steps_since_int >= cfg.intervention_cooldown and len(hist) >= cfg.stagnation_window:
            disp = float((hist[-1] - hist[-cfg.stagnation_window]).norm().item())
            if disp < cfg.stagnation_disp_tol or float(g_e.norm().item()) < cfg.stagnation_grad_tol:
                min_needed = 2 + 2 * cfg.lanczos_steps + 2 * len(cfg.probe_radii)
                if budget.can_afford(energy=min_needed):
                    probes = run_nonlocal_probes(
                        oracle, z,
                        lanczos_steps=cfg.lanczos_steps,
                        largest_modes=cfg.largest_modes,
                        smallest_modes=cfg.smallest_modes,
                        random_directions=cfg.random_directions,
                        base_radii=cfg.probe_radii,
                        residual_bound=cfg.residual_bound,
                        generator=gen2,
                    )
                    # Evaluate probes under branch-specific effective energy so Keep/Sham/Tabu deflect returns!
                    eff_e = probes.probe_energies.clone()
                    m_d, r_c = eff_e.shape
                    flat_pts = probes.probe_points.reshape(m_d * r_c, z.shape[1], z.shape[2])
                    if branch in ("keep", "sham") and mem_bank.records:
                        v_p, _ = mem_bank.energy_and_grad(flat_pts, step)
                        eff_e = eff_e + v_p.view(m_d, r_c)
                    elif branch == "tabu" and tabu_bank.centers:
                        v_t, _ = tabu_bank.energy_and_grad(flat_pts, step)
                        eff_e = eff_e + v_t.view(m_d, r_c)
                    delta_e = eff_e - probes.base_energy
                    score = -delta_e + 0.05 * probes.radii.view(1, r_c)
                    bd, br = divmod(int(score.argmax().item()), r_c)
                    target_z = probes.probe_points[bd, br].unsqueeze(0)
                    z = project_residual(
                        (1.0 - cfg.jump_fraction) * z + cfg.jump_fraction * target_z,
                        bound=cfg.residual_bound,
                    )
                    steps_since_int = 0

        temp = max(cfg.ula_temp_end * cfg.noise_multiplier, 0.002)
        noise = math.sqrt(2.0 * cfg.step_size * temp) * coupled_noises[steps_run]
        z = project_residual(z - (cfg.step_size * g_tot).clamp(-0.25, 0.25) + noise, bound=cfg.residual_bound)
        step += 1
        steps_run += 1
        steps_since_int += 1
        hist.append(z.clone())

        ok, cl = verify_canonical_z(scene, z)
        if ok:
            solved = True
            break

        # Periodic offline basin-return diagnostic (does not affect solver decisions!)
        if steps_run % 15 == 0 and not returned:
            att = relax_to_basin_attractor(model, obs, mask, z, steps=20, step_size=cfg.step_size)
            if float((att - origin_attractor).norm().item()) < basin_tol:
                returned = True

    if not solved and not returned:
        att = relax_to_basin_attractor(model, obs, mask, z, steps=25, step_size=cfg.step_size)
        if float((att - origin_attractor).norm().item()) < basin_tol:
            returned = True

    return CloneBranchOutcome(
        branch=branch,
        solved=solved,
        returned_to_origin_basin=returned,
        final_clearance=cl,
        steps_after_clone=steps_run,
        work_after_clone=budget.ledger.scalar_work(budget.hvp_weight),
    )


def run_crucial_cloning_trial(
    scene: Scene2D,
    model: nn.Module,
    *,
    k_waypoints: int = 8,
    total_work: float = 500.0,
    max_prefix_steps: int = 120,
    max_post_steps: int = 120,
    basin_tol: float = 0.22,
    cfg: SolverConfig | None = None,
    allow_second_escape: bool = True,
    seed: int = 0,
    device: torch.device | None = None,
) -> CrucialCloningTrial:
    """Execute one paired 4-arm Crucial Cloning trial on a single scene (K1 return-eligible protocol)."""
    cfg = cfg or SolverConfig()
    dev = device or torch.device("cpu")
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    obs = torch.tensor(scene.to_canonical_obstacles(), dtype=torch.float32, device=dev).unsqueeze(0)
    mask = torch.ones((1, scene.obstacles.shape[0]), dtype=torch.bool, device=dev)

    z = torch.zeros((1, k_waypoints, 2), dtype=torch.float32, device=dev)
    origin_attractor = relax_to_basin_attractor(model, obs, mask, z, steps=40, step_size=cfg.step_size)

    ok_att, _ = verify_canonical_z(scene, origin_attractor)
    if ok_att:
        return CrucialCloningTrial(
            scene_id=scene.scene_id,
            scene_group_id=scene.scene_group_id,
            family=scene.family,
            reached_crossing=False,
            return_eligible=False,
            solved_before_crossing=True,
            crossing_step=None,
            origin_attractor_dist_at_cross=0.0,
            branches={},
        )

    budget = OracleBudgetCounter(max_work=total_work)
    oracle = InstrumentedEnergyOracle(model, obs, mask, budget)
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

    hist: list[Tensor] = [z.clone()]
    steps_since_int = 0
    crossed = False
    return_eligible = False
    crossing_step: int | None = None
    cross_dist = 0.0

    for step in range(max_prefix_steps):
        if not budget.can_afford(energy=1, gradient=1):
            break
        _, g_e = oracle.energy_and_grad(z, strict=True)
        g_tot = g_e.clone()
        if mem_bank.records:
            _, g_m = mem_bank.energy_and_grad(z, step)
            g_tot = g_tot + g_m

        g_norm = float(g_e.norm().item())
        disp = float((hist[-1] - hist[-min(len(hist), cfg.stagnation_window)]).norm().item())
        if (
            steps_since_int >= cfg.intervention_cooldown
            and len(hist) >= cfg.stagnation_window
            and (disp < cfg.stagnation_disp_tol or g_norm < cfg.stagnation_grad_tol)
        ):
            min_needed = 2 + 2 * cfg.lanczos_steps + 2 * len(cfg.probe_radii)
            if budget.can_afford(energy=min_needed):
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
                delta_e = probes.probe_energies - probes.base_energy
                r_cnt = probes.radii.shape[0]
                score = -delta_e + 0.05 * probes.radii.view(1, r_cnt)
                best_d, best_r = divmod(int(score.argmax().item()), r_cnt)
                v_esc = probes.signed_directions[best_d]
                r_esc = float(probes.radii[best_r].item())
                sigma_esc = max(0.05, 0.55 * r_esc * (cfg.width_scale / 0.28))
                barrier_h = float(delta_e[best_d].max().clamp(min=0.05).item())
                mem_bank.deposit(
                    z,
                    (v_esc / sigma_esc).unsqueeze(-1),
                    cfg.amplitude_scale * max(0.6, barrier_h * 1.5),
                    cfg.lifetime_scale,
                    step,
                )
                tabu_bank.deposit(z, step)
                target_z = probes.probe_points[best_d, best_r].unsqueeze(0)
                z = project_residual(
                    (1.0 - cfg.jump_fraction) * z + cfg.jump_fraction * target_z,
                    bound=cfg.residual_bound,
                )
                steps_since_int = 0

        temp = cfg.ula_temp_end * cfg.noise_multiplier
        noise = math.sqrt(2.0 * cfg.step_size * temp) * torch.randn(
            z.shape, device=dev, dtype=torch.float32, generator=gen
        )
        z = project_residual(z - (cfg.step_size * g_tot).clamp(-0.25, 0.25) + noise, bound=cfg.residual_bound)
        hist.append(z.clone())
        steps_since_int += 1

        ok, _ = verify_canonical_z(scene, z)
        if ok:
            return CrucialCloningTrial(
                scene_id=scene.scene_id,
                scene_group_id=scene.scene_group_id,
                family=scene.family,
                reached_crossing=False,
                return_eligible=False,
                solved_before_crossing=True,
                crossing_step=None,
                origin_attractor_dist_at_cross=0.0,
                branches={},
            )

        # Check offline whether we crossed out of the origin basin after at least one memory write
        if mem_bank.records and (step % 4 == 0 or steps_since_int <= 2):
            att = relax_to_basin_attractor(model, obs, mask, z, steps=25, step_size=cfg.step_size)
            dist_orig = float((att - origin_attractor).norm().item())
            if dist_orig > basin_tol:
                crossed = True
                ok_new_basin, _ = verify_canonical_z(scene, att)
                return_eligible = not ok_new_basin
                crossing_step = step + 1
                cross_dist = dist_orig
                break

    if not crossed or crossing_step is None or budget.remaining_work() < 4.0:
        return CrucialCloningTrial(
            scene_id=scene.scene_id,
            scene_group_id=scene.scene_group_id,
            family=scene.family,
            reached_crossing=False,
            return_eligible=False,
            solved_before_crossing=False,
            crossing_step=None,
            origin_attractor_dist_at_cross=cross_dist,
            branches={},
        )

    # Pre-sample IDENTICAL coupled Gaussian innovations for all 4 post-crossing branches!
    coupled = torch.randn((max_post_steps, 1, k_waypoints, 2), device=dev, dtype=torch.float32, generator=gen)
    rem_work = budget.remaining_work()

    keep_mem = mem_bank.clone()
    erase_mem = mem_bank.clone()
    erase_mem.clear()
    sham_gen = torch.Generator(device=dev)
    sham_gen.manual_seed(seed + 99991)
    sham_mem = mem_bank.make_sham_rotated(z, generator=sham_gen)
    tabu_clone = tabu_bank.clone()

    branches: dict[CloneBranch, CloneBranchOutcome] = {
        "keep": _run_cloned_continuation(
            "keep", scene, model, obs, mask, z, origin_attractor, keep_mem, tabu_clone,
            crossing_step, rem_work, cfg, coupled, basin_tol=basin_tol,
            allow_second_escape=allow_second_escape, second_escape_seed=seed + 55551,
        ),
        "erase": _run_cloned_continuation(
            "erase", scene, model, obs, mask, z, origin_attractor, erase_mem, tabu_clone,
            crossing_step, rem_work, cfg, coupled, basin_tol=basin_tol,
            allow_second_escape=allow_second_escape, second_escape_seed=seed + 55551,
        ),
        "sham": _run_cloned_continuation(
            "sham", scene, model, obs, mask, z, origin_attractor, sham_mem, tabu_clone,
            crossing_step, rem_work, cfg, coupled, basin_tol=basin_tol,
            allow_second_escape=allow_second_escape, second_escape_seed=seed + 55551,
        ),
        "tabu": _run_cloned_continuation(
            "tabu", scene, model, obs, mask, z, origin_attractor, erase_mem, tabu_clone,
            crossing_step, rem_work, cfg, coupled, basin_tol=basin_tol,
            allow_second_escape=allow_second_escape, second_escape_seed=seed + 55551,
        ),
    }

    return CrucialCloningTrial(
        scene_id=scene.scene_id,
        scene_group_id=scene.scene_group_id,
        family=scene.family,
        reached_crossing=True,
        return_eligible=return_eligible,
        solved_before_crossing=False,
        crossing_step=crossing_step,
        origin_attractor_dist_at_cross=cross_dist,
        branches=branches,
    )
