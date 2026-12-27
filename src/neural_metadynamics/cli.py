"""Command-line interface (`nmd` / `hoj`) for Neural Metadynamics (Hill-or-Jump)."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from neural_metadynamics.data.generate import (
    ALL_2D_FAMILIES,
    OOD_FAMILIES,
    TRAIN_FAMILIES,
    build_eqm_dataset,
    generate_scene_panel,
)
from neural_metadynamics.data.shards import (
    download_hf_dataset_shards,
    save_dataset_shard,
    upload_hf_dataset_shards,
)
from neural_metadynamics.envs.ogbench_pointmaze import (
    PointMazeSize,
    build_pointmaze_spec,
    is_ogbench_installed,
    sample_pointmaze_problems,
    verify_pointmaze_paths_exact,
)
from neural_metadynamics.inference.evolution import evolve_plasticity_cmaes
from neural_metadynamics.inference.gp_plasticity import evolve_symbolic_plasticity
from neural_metadynamics.model.analytic_energy import AnalyticControlEnergy
from neural_metadynamics.native import focused_sat_solve, is_native_available, load_native_lib
from neural_metadynamics.pipeline import run_config_pipeline


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def cmd_doctor(_: argparse.Namespace) -> int:
    lib = load_native_lib(required=False)
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "native_cpp20_available": is_native_available(),
        "native_abi_version": hex(int(lib.nmd_abi_version())) if lib is not None else None,
        "ogbench_installed": is_ogbench_installed(),
    }
    print(json.dumps(info, indent=2))
    return 0


def cmd_generate_data(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    t0 = time.perf_counter()
    tr_sc = generate_scene_panel(
        TRAIN_FAMILIES, args.train_per_family, split="train", seed=args.seed, ood=False, group_id_offset=0
    )
    va_sc = generate_scene_panel(
        TRAIN_FAMILIES, args.val_per_family, split="val", seed=args.seed + 1000, ood=False, group_id_offset=1_000_000
    )
    tr_ds = build_eqm_dataset(
        tr_sc, k_waypoints=args.waypoints, max_experts=args.experts, num_negatives=args.negatives, seed=args.seed
    )
    va_ds = build_eqm_dataset(
        va_sc, k_waypoints=args.waypoints, max_experts=2, num_negatives=args.negatives, seed=args.seed + 1000
    )
    save_dataset_shard(tr_ds, out_dir, split_name="train", metadata={"seed": args.seed})
    save_dataset_shard(va_ds, out_dir, split_name="val", metadata={"seed": args.seed + 1000})
    elapsed = time.perf_counter() - t0
    summary: dict[str, Any] = {
        "train_examples": int(tr_ds.clean_z.shape[0]),
        "val_examples": int(va_ds.clean_z.shape[0]),
        "verified_neg_rate": float(tr_ds.neg_valid_mask.mean()),
        "elapsed_s": elapsed,
        "out_dir": str(out_dir),
    }
    if args.hf_repo:
        summary["hf_commit_url"] = upload_hf_dataset_shards(out_dir, args.hf_repo)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_download_hf(args: argparse.Namespace) -> int:
    path = download_hf_dataset_shards(args.hf_repo, Path(args.out_dir), revision=args.revision)
    print(json.dumps({"downloaded_to": str(path), "repo_id": args.hf_repo}, indent=2))
    return 0


def cmd_pipeline(args: argparse.Namespace) -> int:
    summary = run_config_pipeline(
        Path(args.config),
        Path(args.out_dir),
        device_override=None if args.device == "auto" else args.device,
        resume=not args.fresh,
        reuse_shards=args.reuse_shards,
        run_ogbench=not args.skip_ogbench,
        run_evolution=args.with_evolution,
    )
    print(json.dumps(summary, indent=2))
    return 0


def cmd_smoke(args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    cfg_path = Path(args.config) if args.config else (repo_root / "configs" / "smoke.yaml")
    summary = run_config_pipeline(
        cfg_path,
        Path(args.out_dir),
        device_override=None if args.device == "auto" else args.device,
        resume=False,
        run_ogbench=True,
        run_evolution=False,
    )
    # Also write smoke_summary.json alias for figure generator convenience
    out_file = Path(args.out_dir) / "smoke_summary.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Smoke pipeline complete -> {out_file}")
    return 0


def cmd_ogbench(args: argparse.Namespace) -> int:
    sizes: tuple[PointMazeSize, ...] = ("medium", "large", "giant") if args.size == "all" else (args.size,)
    report: dict[str, Any] = {"ogbench_installed": is_ogbench_installed(), "mazes": {}}
    for sz in sizes:
        spec = build_pointmaze_spec(sz, task_kind=args.task)
        probs = sample_pointmaze_problems(spec, args.count, seed=args.seed)
        ok_cnt = 0
        clears = []
        for _, _, p_astar in probs:
            st, mc = verify_pointmaze_paths_exact(spec, p_astar[None, :, :])
            ok_cnt += int(st[0] == 1)
            clears.append(float(mc[0]))
        report["mazes"][sz] = {
            "env_id": spec.env_id,
            "wall_boxes": int(spec.wall_boxes.shape[0]),
            "problems": len(probs),
            "astar_box_verified_rate": ok_cnt / float(max(1, len(probs))),
            "astar_mean_clearance": float(np.mean(clears)) if clears else 0.0,
        }
    print(json.dumps(report, indent=2))
    return 0


def cmd_sat_benchmark(args: argparse.Namespace) -> int:
    rng = np.random.default_rng(args.seed)
    n_vars = args.variables
    n_clauses = int(round(4.26 * n_vars))
    solved_fixed = 0
    solved_evolved = 0
    t0 = time.perf_counter()
    for i in range(args.formulas):
        truth = rng.integers(0, 2, size=n_vars + 1)
        clauses = np.zeros((n_clauses, 3), dtype=np.int32)
        for c in range(n_clauses):
            vs = rng.choice(np.arange(1, n_vars + 1), size=3, replace=False)
            lits = np.array([int(v if rng.random() < 0.5 else -v) for v in vs], dtype=np.int32)
            if not any(truth[abs(int(lit))] == (1 if lit > 0 else 0) for lit in lits):
                k = int(rng.integers(0, 3))
                lits[k] = -lits[k]
            clauses[c] = lits
        _, _, _, ok0 = focused_sat_solve(clauses, n_vars, flip_limit=args.flips, seed=100 + i, policy=0)
        _, _, _, ok1 = focused_sat_solve(clauses, n_vars, flip_limit=args.flips, seed=100 + i, policy=1)
        solved_fixed += int(ok0)
        solved_evolved += int(ok1)
    dt = time.perf_counter() - t0
    print(
        json.dumps(
            {
                "variables": n_vars,
                "clauses": n_clauses,
                "formulas": args.formulas,
                "flip_limit": args.flips,
                "fixed_solve_rate": solved_fixed / float(args.formulas),
                "evolved_solve_rate": solved_evolved / float(args.formulas),
                "elapsed_s": dt,
            },
            indent=2,
        )
    )
    return 0


def cmd_evolve(args: argparse.Namespace) -> int:
    dev = _resolve_device(args.device)
    evo_scenes = generate_scene_panel(
        OOD_FAMILIES[:2], args.scenes_per_family, split="evo_train", seed=args.seed, ood=True
    )
    model = AnalyticControlEnergy(compact_support_radius=0.18, robot_radius=0.025).to(dev)
    if args.mode == "gp":
        gp_res = evolve_symbolic_plasticity(
            model,
            evo_scenes,
            max_work=args.work_budget,
            population=args.population,
            generations=args.generations,
            seed=args.seed,
            device=dev,
        )
        print(
            json.dumps(
                {
                    "mode": "gp",
                    "best_solve_rate": gp_res.best_solve_rate,
                    "best_mean_work": gp_res.best_mean_work,
                    "evaluations": gp_res.evaluations,
                    "formula": gp_res.best_rule.pretty_print(),
                },
                indent=2,
            )
        )
    else:
        res = evolve_plasticity_cmaes(
            model,
            evo_scenes,
            max_work=args.work_budget,
            population=args.population,
            generations=args.generations,
            seed=args.seed,
            device=dev,
        )
        print(
            json.dumps(
                {
                    "mode": "cma_es_linear_10_6",
                    "mean_solve_rate": res.mean_solve_rate,
                    "best_solve_rate": res.best_solve_rate,
                    "evaluations": res.evaluations,
                    "history": res.history,
                },
                indent=2,
            )
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="nmd", description="Hill-or-Jump / Neural Metadynamics research CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Inspect hardware, CUDA, C++20 native core, and OGBench availability")

    sp_gen = sub.add_parser("generate-data", help="Generate SHA-256 dataset shards with C++20 RRT-Connect")
    sp_gen.add_argument("--out-dir", default="results/shards")
    sp_gen.add_argument("--train-per-family", type=int, default=256)
    sp_gen.add_argument("--val-per-family", type=int, default=64)
    sp_gen.add_argument("--waypoints", type=int, default=8)
    sp_gen.add_argument("--experts", type=int, default=2)
    sp_gen.add_argument("--negatives", type=int, default=4)
    sp_gen.add_argument("--seed", type=int, default=1702)
    sp_gen.add_argument("--hf-repo", default=None, help="Optional HF dataset repo_id to upload shards")

    sp_dl = sub.add_parser("download-hf", help="Download pre-generated dataset shards from Hugging Face Hub")
    sp_dl.add_argument("--hf-repo", required=True)
    sp_dl.add_argument("--out-dir", default="results/shards")
    sp_dl.add_argument("--revision", default=None)

    sp_pipe = sub.add_parser("pipeline", help="Run full resumable YAML-configured experiment pipeline")
    sp_pipe.add_argument("--config", required=True, help="Path to configs/{smoke,dev,paper}.yaml")
    sp_pipe.add_argument("--out-dir", default="results/run")
    sp_pipe.add_argument("--device", default="auto")
    sp_pipe.add_argument("--fresh", action="store_true")
    sp_pipe.add_argument("--reuse-shards", action="store_true", help="With --fresh, keep validated Stage-1 shards while resetting checkpoints")
    sp_pipe.add_argument("--skip-ogbench", action="store_true")
    sp_pipe.add_argument("--with-evolution", action="store_true")

    sp_smoke = sub.add_parser("smoke", help="Run fast end-to-end verification pipeline (configs/smoke.yaml)")
    sp_smoke.add_argument("--config", default=None)
    sp_smoke.add_argument("--out-dir", default="results")
    sp_smoke.add_argument("--device", default="auto")

    sp_og = sub.add_parser("ogbench", help="Run external OGBench PointMaze exact-box & A* ceiling diagnostics")
    sp_og.add_argument("--size", choices=("medium", "large", "giant", "all"), default="all")
    sp_og.add_argument("--task", choices=("stitch", "navigate"), default="stitch")
    sp_og.add_argument("--count", type=int, default=32)
    sp_og.add_argument("--seed", type=int, default=2026)

    sp_sat = sub.add_parser("sat", help="Run FocusedSAT C++20 diagnostic benchmark")
    sp_sat.add_argument("--variables", type=int, default=64)
    sp_sat.add_argument("--formulas", type=int, default=30)
    sp_sat.add_argument("--flips", type=int, default=3000)
    sp_sat.add_argument("--seed", type=int, default=1)

    sp_evo = sub.add_parser("evolve", help="Evolve state-dependent linear_10_6 (CMA-ES) or symbolic GP rule")
    sp_evo.add_argument("--mode", choices=("cma", "gp"), default="cma")
    sp_evo.add_argument("--scenes-per-family", type=int, default=4)
    sp_evo.add_argument("--population", type=int, default=6)
    sp_evo.add_argument("--generations", type=int, default=4)
    sp_evo.add_argument("--work-budget", type=float, default=256.0)
    sp_evo.add_argument("--seed", type=int, default=131)
    sp_evo.add_argument("--device", default="cpu")

    return p


def main(argv: list[str] | None = None) -> int:
    _ = ALL_2D_FAMILIES  # keep exported families referenced cleanly
    # Prevent Windows libgomp (C++20 native) vs PyTorch libiomp5 OpenMP spin-wait thrashing
    if platform.system() == "Windows":
        torch.set_num_threads(1)
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "doctor": cmd_doctor,
        "generate-data": cmd_generate_data,
        "download-hf": cmd_download_hf,
        "pipeline": cmd_pipeline,
        "smoke": cmd_smoke,
        "ogbench": cmd_ogbench,
        "sat": cmd_sat_benchmark,
        "evolve": cmd_evolve,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
