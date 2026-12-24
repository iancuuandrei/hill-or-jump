"""Command-line interface for Neural Metadynamics (`nmd` and specialized sub-entrypoints)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from neural_metadynamics import __version__
from neural_metadynamics.data import TRAIN_FAMILIES, build_eqm_dataset, generate_scene_panel
from neural_metadynamics.envs import make_geometric_twins_fixture
from neural_metadynamics.eval import run_crucial_cloning_trial
from neural_metadynamics.inference import (
    InstrumentedEnergyOracle,
    OracleBudgetCounter,
    SolverArm,
    SolverConfig,
    run_solver,
)
from neural_metadynamics.inference.evolution import evolve_plasticity_cmaes
from neural_metadynamics.model import AnalyticControlEnergy, EnergyTransformer
from neural_metadynamics.native import focused_sat_solve, is_native_available
from neural_metadynamics.training import TrainEnergyConfig, train_energy_transformer


def _cmd_doctor() -> int:
    info = {
        "version": __version__,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "native_cpp20_available": is_native_available(),
    }
    print(json.dumps(info, indent=2))
    return 0


def _cmd_smoke(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    dev = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_scenes = generate_scene_panel(
        TRAIN_FAMILIES, args.scenes_per_family, split="train", seed=args.seed, group_id_offset=0
    )
    val_scenes = generate_scene_panel(
        TRAIN_FAMILIES, max(2, args.scenes_per_family // 2), split="val", seed=args.seed + 100, group_id_offset=1000
    )
    test_scenes = generate_scene_panel(
        ("u_trap_rotated", "nested_s_corridor", "narrow_passage", "deceptive_corridor"),
        args.test_per_family,
        split="test",
        seed=args.seed + 200,
        ood=True,
        group_id_offset=2000,
    )
    twin_a, twin_b = make_geometric_twins_fixture(scene_group_id=3000, split="ood_family")
    test_scenes.extend([twin_a, twin_b])

    train_ds = build_eqm_dataset(train_scenes, k_waypoints=8, max_experts=2, seed=args.seed)
    val_ds = build_eqm_dataset(val_scenes, k_waypoints=8, max_experts=1, seed=args.seed + 1)

    print(
        f"[smoke] RRT-Connect built {train_ds.accepted_scenes}/{train_ds.attempted_scenes} train scenes "
        f"({train_ds.clean_z.shape[0]} experts); training EqM on {dev} for {args.train_steps} steps...",
        file=sys.stderr,
        flush=True,
    )
    model = EnergyTransformer(width=48, layers=2, heads=4, attention_mode="global")
    tr_res = train_energy_transformer(
        model,
        train_ds,
        val_ds,
        cfg=TrainEnergyConfig(steps=args.train_steps, batch_size=16, seed=args.seed),
        device=dev,
    )
    print(
        f"[smoke] EqM trained ({time.perf_counter() - t0:.1f}s), final val loss={tr_res.final_val_loss:.4f}; "
        f"evaluating {len(test_scenes)} OOD test scenes across 9 arms on {dev if args.eval_cuda else 'cpu'}...",
        file=sys.stderr,
        flush=True,
    )
    ema = tr_res.ema_model.eval()
    # Batch-1 sequential inference avoids WDDM GPU sync & OpenMP spin-wait thrashing
    eval_dev = dev if args.eval_cuda else torch.device("cpu")
    if eval_dev.type == "cpu":
        torch.set_num_threads(1)
    ema_eval = ema.to(eval_dev).eval()

    # Evaluate all primary arms (including EMS-NAG!) on analytic + learned energy at matched work budget
    arms: tuple[SolverArm, ...] = (
        "ems_gd",
        "ems_nag",
        "ems_ula",
        "ems_restarts",
        "shape_hamiltonian",
        "probe_and_jump",
        "isotropic_metadynamics",
        "explicit_tabu",
        "neural_metadynamics",
    )
    analytic = AnalyticControlEnergy(compact_support_radius=0.32).to(eval_dev).eval()
    results_summary: dict[str, Any] = {
        "train_device": str(dev),
        "eval_device": str(eval_dev),
        "device": str(dev),
        "native_cpp20": is_native_available(),
        "train_accepted_scenes": train_ds.accepted_scenes,
        "train_attempted_scenes": train_ds.attempted_scenes,
        "final_val_eqm_loss": tr_res.final_val_loss,
        "learned_eqm_arms": {},
        "analytic_arms": {},
    }

    for label, energy_mod in (("learned_eqm_arms", ema_eval), ("analytic_arms", analytic)):
        arm_stats: dict[str, dict[str, float]] = {}
        for arm in arms:
            solved_cnt = 0
            work_vals: list[float] = []
            for idx, sc in enumerate(test_scenes):
                obs = torch.tensor(sc.to_canonical_obstacles(), dtype=torch.float32, device=eval_dev).unsqueeze(0)
                mask = torch.ones((1, sc.obstacles.shape[0]), dtype=torch.bool, device=eval_dev)
                budget = OracleBudgetCounter(max_work=args.work_budget)
                oracle = InstrumentedEnergyOracle(energy_mod, obs, mask, budget)
                z0 = torch.zeros((1, 8, 2), dtype=torch.float32, device=eval_dev)
                res = run_solver(
                    arm, sc, oracle, z0, cfg=SolverConfig(), seed=args.seed + idx * 13, max_steps=140
                )
                solved_cnt += int(res.solved)
                work_vals.append(res.first_solution_work if res.first_solution_work is not None else args.work_budget)
            arm_stats[arm] = {
                "solve_rate": solved_cnt / float(len(test_scenes)),
                "rmst_work": float(np.mean(work_vals)),
            }
        results_summary[label] = arm_stats

    # Run Crucial Cloning Test on nested_s_corridor scenes using analytic energy
    nested_scenes = [sc for sc in test_scenes if sc.family == "nested_s_corridor"]
    clone_trials = [
        run_crucial_cloning_trial(sc, analytic, total_work=args.work_budget, seed=args.seed + i, device=eval_dev)
        for i, sc in enumerate(nested_scenes)
    ]
    crossed = [t for t in clone_trials if t.reached_crossing]
    clone_summary: dict[str, Any] = {
        "total_trials": len(clone_trials),
        "reached_crossing": len(crossed),
        "branch_solve_rates": {},
        "branch_return_rates": {},
    }
    if crossed:
        for b in ("keep", "erase", "sham", "tabu"):
            clone_summary["branch_solve_rates"][b] = float(
                np.mean([int(t.branches[b].solved) for t in crossed])  # type: ignore[index]
            )
            clone_summary["branch_return_rates"][b] = float(
                np.mean([int(t.branches[b].returned_to_origin_basin) for t in crossed])  # type: ignore[index]
            )
    results_summary["crucial_cloning_nested"] = clone_summary
    results_summary["elapsed_s"] = round(time.perf_counter() - t0, 2)

    out_path = out_dir / "smoke_summary.json"
    out_path.write_text(json.dumps(results_summary, indent=2), encoding="utf-8")
    print(json.dumps(results_summary, indent=2))
    return 0


def _cmd_sat(args: argparse.Namespace) -> int:
    rng = np.random.default_rng(args.seed)
    n, m = args.variables, int(round(4.26 * args.variables))
    solved_fixed, solved_evolved = 0, 0
    for idx in range(args.formulas):
        # Planted 3-SAT for fast diagnostic check
        truth = rng.integers(0, 2, size=n + 1)
        clauses = np.zeros((m, 3), dtype=np.int32)
        for c in range(m):
            vs = rng.choice(np.arange(1, n + 1), size=3, replace=False)
            signs = rng.choice([-1, 1], size=3)
            if not any((truth[v] == (1 if s > 0 else 0)) for v, s in zip(vs, signs, strict=True)):
                pick = int(rng.integers(0, 3))
                signs[pick] = 1 if truth[vs[pick]] == 1 else -1
            clauses[c] = vs * signs
        _, _, _, ok0 = focused_sat_solve(clauses, n, flip_limit=args.flips, seed=args.seed + idx, policy=0)
        _, _, _, ok1 = focused_sat_solve(clauses, n, flip_limit=args.flips, seed=args.seed + idx, policy=1)
        solved_fixed += int(ok0)
        solved_evolved += int(ok1)
    print(
        json.dumps(
            {
                "variables": n,
                "clauses": m,
                "formulas": args.formulas,
                "fixed_solve_rate": solved_fixed / float(args.formulas),
                "evolved_solve_rate": solved_evolved / float(args.formulas),
                "native_cpp20": is_native_available(),
            },
            indent=2,
        )
    )
    return 0


def _cmd_evolve(args: argparse.Namespace) -> int:
    dev = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    val_scenes = generate_scene_panel(
        ("u_trap_rotated", "nested_s_corridor", "narrow_passage", "deceptive_corridor"),
        args.scenes_per_family,
        split="val",
        seed=args.seed,
        ood=True,
    )
    energy = AnalyticControlEnergy().to(dev).eval()
    res = evolve_plasticity_cmaes(
        energy,
        val_scenes,
        max_work=args.work_budget,
        population=args.population,
        generations=args.generations,
        seed=args.seed,
        device=dev,
    )
    print(
        json.dumps(
            {
                "best_solve_rate": res.best_solve_rate,
                "best_fitness": res.best_fitness,
                "evaluations": res.evaluations,
                "best_vector": res.best_vector,
            },
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nmd", description="Neural Metadynamics CLI")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("doctor", help="Check Python, PyTorch CUDA, and C++20 native backend")

    p_smoke = sub.add_parser("smoke", help="Run full end-to-end smoke benchmark")
    p_smoke.add_argument("--out-dir", default="runs/smoke")
    p_smoke.add_argument("--scenes-per-family", type=int, default=8)
    p_smoke.add_argument("--test-per-family", type=int, default=4)
    p_smoke.add_argument("--train-steps", type=int, default=80)
    p_smoke.add_argument("--work-budget", type=float, default=350.0)
    p_smoke.add_argument("--seed", type=int, default=13)
    p_smoke.add_argument("--cpu", action="store_true")
    p_smoke.add_argument("--eval-cuda", action="store_true")

    p_sat = sub.add_parser("sat", help="Run FocusedSAT C++20 diagnostic benchmark")
    p_sat.add_argument("--variables", type=int, default=64)
    p_sat.add_argument("--formulas", type=int, default=30)
    p_sat.add_argument("--flips", type=int, default=2000)
    p_sat.add_argument("--seed", type=int, default=42)

    p_evo = sub.add_parser("evolve", help="Run CMA-ES plasticity evolution on heterogeneous scenes")
    p_evo.add_argument("--scenes-per-family", type=int, default=3)
    p_evo.add_argument("--work-budget", type=float, default=400.0)
    p_evo.add_argument("--population", type=int, default=6)
    p_evo.add_argument("--generations", type=int, default=5)
    p_evo.add_argument("--seed", type=int, default=42)
    p_evo.add_argument("--cpu", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "doctor" or args.command is None:
        return _cmd_doctor()
    if args.command == "smoke":
        return _cmd_smoke(args)
    if args.command == "sat":
        return _cmd_sat(args)
    if args.command == "evolve":
        return _cmd_evolve(args)
    parser.print_help()
    return 1


def main_generate() -> int:
    return main(["smoke"])


def main_train() -> int:
    return main(["smoke"])


def main_eval() -> int:
    return main(["smoke"])


def main_clone() -> int:
    return main(["smoke"])


def main_evolve() -> int:
    return main(["evolve"])


def main_sat() -> int:
    return main(["sat"])


def main_report() -> int:
    return main(["doctor"])


if __name__ == "__main__":
    raise SystemExit(main())
