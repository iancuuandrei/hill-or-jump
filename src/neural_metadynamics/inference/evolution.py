"""CMA-ES evolutionary optimization of Neural Metadynamics plasticity parameters."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from neural_metadynamics.envs.scene import Scene2D
from neural_metadynamics.inference.budget import OracleBudgetCounter
from neural_metadynamics.inference.oracle import InstrumentedEnergyOracle
from neural_metadynamics.inference.solvers import SolverConfig, run_solver
from neural_metadynamics.model.barrier_net import BarrierGeometryNet

# 8 bounded continuous plasticity hyperparameters evolved by CMA-ES on heterogeneous validation scenes:
# [log_amp, log_width, log_lifetime, jump_fraction, noise_mult, stag_disp_tol, cooldown_norm, force_cap_norm]
PARAM_BOUNDS: tuple[tuple[float, float], ...] = (
    (-1.0, 1.5),   # log amplitude_scale -> [0.37, 4.48]
    (-2.5, -0.3),  # log width_scale     -> [0.08, 0.74]
    (1.4, 4.8),    # log lifetime_scale  -> [4.0, 121.5]
    (0.0, 1.0),    # jump_fraction       -> [0.0, 1.0]
    (0.0, 1.5),    # noise_multiplier    -> [0.0, 1.5]
    (0.005, 0.06), # stagnation_disp_tol -> [0.005, 0.06]
    (4.0, 24.0),   # intervention_cooldown -> [4, 24]
    (2.0, 16.0),   # force_cap           -> [2.0, 16.0]
)


def vector_to_solver_config(theta: np.ndarray, base: SolverConfig | None = None) -> SolverConfig:
    base = base or SolverConfig()
    clipped = np.array(
        [np.clip(float(theta[i]), lo, hi) for i, (lo, hi) in enumerate(PARAM_BOUNDS)],
        dtype=np.float64,
    )
    return replace(
        base,
        amplitude_scale=float(np.exp(clipped[0])),
        width_scale=float(np.exp(clipped[1])),
        lifetime_scale=float(np.exp(clipped[2])),
        jump_fraction=float(clipped[3]),
        noise_multiplier=float(clipped[4]),
        stagnation_disp_tol=float(clipped[5]),
        intervention_cooldown=int(round(clipped[6])),
        force_cap=float(clipped[7]),
    )


@dataclass(frozen=True, slots=True)
class EvolutionResult:
    best_vector: list[float]
    best_config: SolverConfig
    best_fitness: float
    best_solve_rate: float
    generations: int
    evaluations: int
    history: list[dict[str, float]]


def evolve_plasticity_cmaes(
    model: nn.Module,
    val_scenes: list[Scene2D],
    *,
    k_waypoints: int = 8,
    max_work: float = 500.0,
    max_steps: int = 200,
    population: int = 8,
    generations: int = 12,
    seed: int = 2026,
    device: torch.device | None = None,
    barrier_net: BarrierGeometryNet | None = None,
    base_cfg: SolverConfig | None = None,
) -> EvolutionResult:
    """Evolve inference-time plasticity parameters on a heterogeneous validation panel via CMA-ES.

    Strictly isolated from held-out test scenes. Uses common paired validation scenes and fixed seeds
    across candidates within each generation to minimize fitness variance.
    """
    import cma

    base_cfg = base_cfg or SolverConfig()

    dev = device or torch.device("cpu")
    x0 = np.array(
        [
            np.log(base_cfg.amplitude_scale),
            np.log(base_cfg.width_scale),
            np.log(base_cfg.lifetime_scale),
            base_cfg.jump_fraction,
            base_cfg.noise_multiplier,
            base_cfg.stagnation_disp_tol,
            float(base_cfg.intervention_cooldown),
            base_cfg.force_cap,
        ],
        dtype=np.float64,
    )
    lo = [b[0] for b in PARAM_BOUNDS]
    hi = [b[1] for b in PARAM_BOUNDS]
    es: Any = cma.CMAEvolutionStrategy(
        x0.tolist(),
        0.35,
        {"popsize": population, "seed": seed, "bounds": [lo, hi], "verbose": -9},
    )

    best_vec = x0.copy()
    best_fit = float("inf")
    best_sr = 0.0
    evals = 0
    history: list[dict[str, float]] = []

    # Pre-build canonical obstacles once for validation panel
    obs_tensors = [
        (
            torch.tensor(sc.to_canonical_obstacles(), dtype=torch.float32, device=dev).unsqueeze(0),
            torch.ones((1, sc.obstacles.shape[0]), dtype=torch.bool, device=dev),
        )
        for sc in val_scenes
    ]

    for gen_idx in range(generations):
        solutions = es.ask()
        fits: list[float] = []
        gen_srs: list[float] = []
        for cand in solutions:
            cfg = vector_to_solver_config(np.asarray(cand, dtype=np.float64), base_cfg)
            solved_cnt = 0
            work_sum = 0.0
            for s_idx, sc in enumerate(val_scenes):
                obs_t, mask_t = obs_tensors[s_idx]
                budget = OracleBudgetCounter(max_work=max_work)
                oracle = InstrumentedEnergyOracle(model, obs_t, mask_t, budget)
                z0 = torch.zeros((1, k_waypoints, 2), dtype=torch.float32, device=dev)
                res = run_solver(
                    "evolved_nmd",
                    sc,
                    oracle,
                    z0,
                    cfg=cfg,
                    barrier_net=barrier_net,
                    seed=seed + s_idx * 17,
                    max_steps=max_steps,
                )
                solved_cnt += int(res.solved)
                work_sum += res.first_solution_work if res.first_solution_work is not None else max_work
            sr = solved_cnt / float(max(1, len(val_scenes)))
            mean_work_frac = (work_sum / float(max(1, len(val_scenes)))) / max_work
            # Minimize (-solve_rate + small work tie-breaker)
            fitness = -sr + 0.05 * mean_work_frac
            fits.append(fitness)
            gen_srs.append(sr)
            evals += 1
            if fitness < best_fit:
                best_fit = fitness
                best_vec = np.asarray(cand, dtype=np.float64).copy()
                best_sr = sr
        es.tell(solutions, fits)
        history.append(
            {
                "generation": float(gen_idx),
                "mean_solve_rate": float(np.mean(gen_srs)),
                "best_gen_solve_rate": float(np.max(gen_srs)),
                "best_so_far_solve_rate": best_sr,
            }
        )

    return EvolutionResult(
        best_vector=best_vec.tolist(),
        best_config=vector_to_solver_config(best_vec, base_cfg),
        best_fitness=best_fit,
        best_solve_rate=best_sr,
        generations=generations,
        evaluations=evals,
        history=history,
    )
