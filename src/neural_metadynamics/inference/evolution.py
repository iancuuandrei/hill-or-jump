"""CMA-ES evolutionary optimization of state-dependent linear_10_6 plasticity controllers."""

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

# Paper-specified state-dependent linear_10_6 controller (6 outputs x (10 features + 1 bias) = 66 weights)
CONTROLLER_DIM = 6 * 11


def weights_to_solver_config(theta: np.ndarray, base: SolverConfig | None = None) -> SolverConfig:
    """Attach bounded state-dependent linear_10_6 weights to SolverConfig."""
    base = base or SolverConfig()
    clipped = np.clip(np.asarray(theta, dtype=np.float64).reshape(CONTROLLER_DIM), -3.0, 3.0)
    return replace(base, evolved_weights=tuple(float(x) for x in clipped))


@dataclass(frozen=True, slots=True)
class EvolutionResult:
    mean_vector: list[float]  # Contract-compliant deployed distribution mean!
    best_vector: list[float]
    deployed_config: SolverConfig  # Built from mean_vector (not noisy best-ever!)
    best_config: SolverConfig
    mean_solve_rate: float
    best_solve_rate: float
    generations: int
    evaluations: int
    history: list[dict[str, float]]


def evolve_plasticity_cmaes(
    model: nn.Module,
    evo_train_scenes: list[Scene2D],
    *,
    k_waypoints: int = 8,
    max_work: float = 256.0,
    max_steps: int = 200,
    population: int = 12,
    generations: int = 16,
    initial_sigma: float = 0.30,
    seed: int = 131,
    device: torch.device | None = None,
    barrier_net: BarrierGeometryNet | None = None,
    base_cfg: SolverConfig | None = None,
) -> EvolutionResult:
    """Evolve the 66-parameter state-dependent `linear_10_6` controller via CMA-ES.

    - Strictly separated from held-out validation & test scenes (uses dedicated `evo_train_scenes`).
    - All 66 parameters share uniform [-3, 3] scale (eliminating sigma0 scale mismatch!).
    - Lexicographic fitness: work tie-breaker coefficient is strictly < 0.25 / len(scenes), so a
      lower solve rate can NEVER beat a higher solve rate!
    - Deploys the final CMA-ES distribution mean (not noisy best-ever) per evaluation contract!
    """
    import cma

    base_cfg = base_cfg or SolverConfig()
    dev = device or torch.device("cpu")
    dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.float32)

    # Neutral initialization matching heuristic baseline (zero weights, zero biases)
    x0 = np.zeros(CONTROLLER_DIM, dtype=np.float64)
    es: Any = cma.CMAEvolutionStrategy(
        x0.tolist(),
        initial_sigma,
        {"popsize": population, "seed": seed, "bounds": [-3.0, 3.0], "verbose": -9},
    )

    obs_tensors = [
        (
            torch.tensor(sc.to_canonical_obstacles(), dtype=dtype, device=dev).unsqueeze(0),
            torch.ones((1, sc.obstacles.shape[0]), dtype=torch.bool, device=dev),
        )
        for sc in evo_train_scenes
    ]
    n_sc = max(1, len(evo_train_scenes))
    # Strict lexicographic tie-breaker: even max work saves strictly < 0.25 of a single solved episode
    tie_weight = 0.20 / float(n_sc)

    def eval_vec(vec: np.ndarray) -> tuple[float, float]:
        cfg = weights_to_solver_config(vec, base_cfg)
        solved_cnt = 0
        work_sum = 0.0
        for s_idx, sc in enumerate(evo_train_scenes):
            obs_t, mask_t = obs_tensors[s_idx]
            budget = OracleBudgetCounter(max_work=max_work)
            oracle = InstrumentedEnergyOracle(model, obs_t, mask_t, budget)
            z0 = torch.zeros((1, k_waypoints, 2), dtype=dtype, device=dev)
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
        sr = solved_cnt / float(n_sc)
        mean_work_frac = (work_sum / float(n_sc)) / max(1.0, max_work)
        return -sr + tie_weight * mean_work_frac, sr

    best_vec = x0.copy()
    best_fit = float("inf")
    best_sr = 0.0
    evals = 0
    history: list[dict[str, float]] = []

    for gen_idx in range(generations):
        solutions = es.ask()
        fits: list[float] = []
        gen_srs: list[float] = []
        for cand in solutions:
            arr = np.asarray(cand, dtype=np.float64)
            fit, sr = eval_vec(arr)
            fits.append(fit)
            gen_srs.append(sr)
            evals += 1
            if fit < best_fit:
                best_fit = fit
                best_vec = arr.copy()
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

    mean_vec = np.clip(np.asarray(es.mean, dtype=np.float64), -3.0, 3.0)
    _, mean_sr = eval_vec(mean_vec)
    evals += 1

    return EvolutionResult(
        mean_vector=mean_vec.tolist(),
        best_vector=best_vec.tolist(),
        deployed_config=weights_to_solver_config(mean_vec, base_cfg),
        best_config=weights_to_solver_config(best_vec, base_cfg),
        mean_solve_rate=mean_sr,
        best_solve_rate=best_sr,
        generations=generations,
        evaluations=evals,
        history=history,
    )
