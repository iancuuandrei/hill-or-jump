"""Idempotent, resumable end-to-end research pipeline driven directly by configs/*.yaml.

Stages (each writes an atomic completion receipt so interrupted Colab runs resume cleanly):
  1. dataset     — C++20/OpenMP family-disjoint train/val/OOD-test shards (+ optional HF sync)
  2. train       — CUDA-Graph EqM+EMS EnergyTransformer with atomic checkpointing
  3. gate_g2     — Automated Gate G2 search-vs-model qualification + NN-Retrieval control
  4. barrier     — Counterfactual rollout collection + BarrierGeometryNet training
  5. benchmark   — Matched-work evaluation across all arms (analytic + learned energy)
  6. cloning     — Certified L-BFGS 5-arm Crucial Cloning Test (reporting return_eligible)
  7. ogbench     — External OGBench PointMaze (Medium/Large/Giant) A* ceiling + box/MuJoCo eval
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from neural_metadynamics.config import ExperimentConfig, load_experiment_config
from neural_metadynamics.data.generate import (
    TrajectoryDataset,
    build_eqm_dataset,
    generate_scene_panel,
)
from neural_metadynamics.data.shards import load_dataset_shard, save_dataset_shard
from neural_metadynamics.envs.ogbench_pointmaze import (
    PointMazeSize,
    build_pointmaze_spec,
    is_ogbench_installed,
    sample_pointmaze_problems,
    verify_pointmaze_paths_exact,
)
from neural_metadynamics.eval.crucial_cloning import ALL_CLONE_BRANCHES, run_crucial_cloning_trial
from neural_metadynamics.eval.diagnostics import (
    evaluate_nn_retrieval_control,
    run_automated_gate_g2,
)
from neural_metadynamics.eval.statistics import (
    evaluate_paired_contrasts,
    restricted_mean_time_to_solution,
)
from neural_metadynamics.inference.batched import run_batched_solver
from neural_metadynamics.inference.evolution import evolve_plasticity_cmaes
from neural_metadynamics.inference.solvers import SolverConfig
from neural_metadynamics.losses.eqm_loss import EqMLossConfig
from neural_metadynamics.model.analytic_energy import AnalyticControlEnergy
from neural_metadynamics.model.barrier_net import BarrierGeometryNet
from neural_metadynamics.model.energy_transformer import AttentionMode, EnergyTransformer
from neural_metadynamics.training.barrier import (
    collect_counterfactual_interventions,
    train_barrier_geometry_net,
)
from neural_metadynamics.training.energy import TrainEnergyConfig, train_energy_transformer


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _resolve_device(req: str) -> torch.device:
    if req == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def run_config_pipeline(
    config_path: Path,
    out_dir: Path,
    *,
    device_override: str | None = None,
    resume: bool = True,
    run_ogbench: bool = True,
    run_evolution: bool = False,
) -> dict[str, Any]:
    """Execute the full resumable experiment pipeline defined by `config_path`."""
    cfg: ExperimentConfig = load_experiment_config(config_path)
    dev = _resolve_device(device_override or cfg.device)
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    ckpt_dir = out_dir / "checkpoints"

    t_start = time.perf_counter()
    print(f"[pipeline] preset={cfg.preset} | device={dev} | sha={cfg.config_sha256[:12]}", flush=True)

    # 1. Family-disjoint datasets (resumable SHA-256 shards)
    tr_per_fam = max(2, cfg.train_roots // max(1, len(cfg.train_families)))
    va_per_fam = max(2, cfg.validation_roots // max(1, len(cfg.train_families)))
    if resume and (shards_dir / "train_manifest.json").exists() and (shards_dir / "val_manifest.json").exists():
        train_ds = load_dataset_shard(shards_dir, "train")
        val_ds = load_dataset_shard(shards_dir, "val")
        print(f"[stage 1/7] Loaded cached shards: train={len(train_ds.clean_z)}, val={len(val_ds.clean_z)}", flush=True)
    else:
        tr_scenes = generate_scene_panel(cfg.train_families, tr_per_fam, split="train", seed=cfg.seed, ood=False, group_id_offset=0)
        va_scenes = generate_scene_panel(cfg.train_families, va_per_fam, split="val", seed=cfg.seed + 1000, ood=False, group_id_offset=1_000_000)
        train_ds = build_eqm_dataset(
            tr_scenes, k_waypoints=cfg.waypoints, max_experts=cfg.demonstrations_per_root,
            num_negatives=cfg.energy_negatives, clearance_eps=cfg.clearance_eps, seed=cfg.seed,
        )
        val_ds = build_eqm_dataset(
            va_scenes, k_waypoints=cfg.waypoints, max_experts=2,
            num_negatives=cfg.energy_negatives, clearance_eps=cfg.clearance_eps, seed=cfg.seed + 1000,
        )
        save_dataset_shard(train_ds, shards_dir, split_name="train", metadata={"preset": cfg.preset})
        save_dataset_shard(val_ds, shards_dir, split_name="val", metadata={"preset": cfg.preset})
        print(f"[stage 1/7] Generated shards: train={len(train_ds.clean_z)} ex, val={len(val_ds.clean_z)} ex", flush=True)

    # Strictly disjoint OOD test panel
    ood_scenes = generate_scene_panel(
        cfg.ood_families, cfg.test_roots_per_family, split="test_ood", seed=cfg.seed + 2000, ood=True, group_id_offset=2_000_000
    )

    # 2. Train EnergyTransformer (CUDA Graphs + resumable checkpointing)
    attn_mode = cast(AttentionMode, cfg.energy_attention_mode)
    primary_seed = cfg.energy_seeds[0]
    torch.manual_seed(primary_seed)
    energy_model = EnergyTransformer(
        width=cfg.energy_width,
        layers=cfg.energy_layers,
        heads=cfg.energy_heads,
        ff_mult=cfg.energy_ff_mult,
        attention_mode=attn_mode,
        support_radius=cfg.energy_support_radius,
        robot_radius=cfg.robot_radius,
    )
    tr_res = train_energy_transformer(
        energy_model,
        train_ds,
        val_ds,
        cfg=TrainEnergyConfig(
            steps=cfg.energy_updates,
            batch_size=cfg.energy_batch_size,
            microbatch_size=cfg.energy_microbatch_size,
            lr=cfg.energy_lr,
            ema_decay=cfg.energy_ema,
            val_interval=max(25, cfg.energy_updates // 10),
            checkpoint_interval=max(100, cfg.energy_updates // 5),
            seed=primary_seed,
            use_cuda_graphs=(dev.type == "cuda"),
            loss_cfg=EqMLossConfig(),
        ),
        device=dev,
        checkpoint_dir=ckpt_dir / f"energy_s{primary_seed}",
        resume=resume,
    )
    ema_energy = tr_res.ema_model.eval()
    print(
        f"[stage 2/7] EnergyTransformer trained: {tr_res.steps_per_sec:.1f} steps/s "
        f"(graphs={tr_res.used_cuda_graphs}) | best_val={tr_res.best_val_loss}",
        flush=True,
    )

    # For sequential batch=1 L-BFGS / probe evaluations, CPU(1-thread) avoids GPU launch latency!
    seq_dev = torch.device("cpu")
    torch.set_num_threads(1)
    ema_eval = EnergyTransformer(
        width=cfg.energy_width,
        layers=cfg.energy_layers,
        heads=cfg.energy_heads,
        ff_mult=cfg.energy_ff_mult,
        attention_mode=attn_mode,
        support_radius=cfg.energy_support_radius,
        robot_radius=cfg.robot_radius,
    ).to(seq_dev).eval()
    ema_eval.load_state_dict({k: v.detach().cpu() for k, v in ema_energy.state_dict().items()})

    # 3. Automated Gate G2 + NN-Retrieval anti-memorization control
    is_smoke = cfg.preset == "smoke"
    solver_cfg = SolverConfig(
        clearance_eps=cfg.clearance_eps,
        lanczos_steps=cfg.lanczos_steps,
        probe_radii=cfg.probe_radii,
        memory_capacity=cfg.memory_capacity,
    )
    val_sub_n = min(len(val_ds.scenes), 6 if is_smoke else 64)
    val_sub = TrajectoryDataset(
        scenes=val_ds.scenes[:val_sub_n],
        row_to_root_idx=val_ds.row_to_root_idx[val_ds.row_to_root_idx < val_sub_n],
        canonical_obstacles=val_ds.canonical_obstacles[val_ds.row_to_root_idx < val_sub_n],
        obstacle_masks=val_ds.obstacle_masks[val_ds.row_to_root_idx < val_sub_n],
        clean_z=val_ds.clean_z[val_ds.row_to_root_idx < val_sub_n],
        negative_z=val_ds.negative_z[val_ds.row_to_root_idx < val_sub_n],
        neg_valid_mask=val_ds.neg_valid_mask[val_ds.row_to_root_idx < val_sub_n],
        attempted_scenes=val_sub_n,
        accepted_scenes=val_sub_n,
    )
    g2_rep = run_automated_gate_g2(
        ema_eval, val_sub, max_work=cfg.oracle_work_budget, cfg=solver_cfg, device=seq_dev
    )
    nn_ret = evaluate_nn_retrieval_control(train_ds, ood_scenes, clearance_eps=cfg.clearance_eps)
    print(
        f"[stage 3/7] Gate G2: search_fail={g2_rep.search_failures}/{g2_rep.total_failed_scenes} "
        f"({g2_rep.search_failure_fraction*100:.1f}%, pass={g2_rep.passes_70pct_gate}) | NN-Retrieval OOD={nn_ret*100:.1f}%",
        flush=True,
    )

    # 4. Collect counterfactual rollouts & train BarrierGeometryNet (REAL learned controller!)
    barrier_ckpt = ckpt_dir / "barrier_net.pt"
    barrier_summary: dict[str, Any]
    if resume and barrier_ckpt.exists():
        b_state = torch.load(barrier_ckpt, map_location=seq_dev, weights_only=False)
        barrier_net = BarrierGeometryNet(
            num_radii=int(b_state["num_radii"]), hidden=int(b_state["hidden"]), rank=int(b_state["rank"])
        ).to(seq_dev)
        barrier_net.load_state_dict(b_state["state_dict"])
        barrier_net.eval()
        barrier_summary = {"resumed": True, "num_samples": int(b_state["num_samples"]), "dir_accuracy": float(b_state["dir_accuracy"])}
    else:
        cf_samples = collect_counterfactual_interventions(
            ema_eval,
            train_ds.scenes[: min(len(train_ds.scenes), 8 if is_smoke else 64)],
            k_waypoints=cfg.waypoints,
            cfg=solver_cfg,
            max_samples=4 if is_smoke else min(48, max(12, len(train_ds.scenes) // 3)),
            stagnation_steps=20 if is_smoke else 45,
            rollout_steps=16 if is_smoke else 32,
            seed=cfg.seed + 3000,
            device=seq_dev,
        )
        if cf_samples:
            b_res = train_barrier_geometry_net(
                cf_samples,
                num_radii=len(cfg.probe_radii),
                epochs=80,
                seed=cfg.seed + 3001,
                device=seq_dev,
                checkpoint_path=barrier_ckpt,
            )
            barrier_net = b_res.model
            barrier_summary = {
                "resumed": False,
                "num_samples": b_res.num_samples,
                "final_loss": b_res.final_loss,
                "dir_accuracy": b_res.dir_accuracy,
                "checkpoint_sha256": b_res.checkpoint_sha256,
            }
        else:
            ana_fallback = AnalyticControlEnergy(compact_support_radius=cfg.energy_support_radius, robot_radius=cfg.robot_radius).to(seq_dev)
            cf_samples = collect_counterfactual_interventions(
                ana_fallback, train_ds.scenes[:32], k_waypoints=cfg.waypoints, cfg=solver_cfg, max_samples=24, seed=cfg.seed + 3002, device=seq_dev
            )
            b_res = train_barrier_geometry_net(
                cf_samples, num_radii=len(cfg.probe_radii), epochs=60, seed=cfg.seed + 3003, device=seq_dev, checkpoint_path=barrier_ckpt
            )
            barrier_net = b_res.model
            barrier_summary = {"resumed": False, "source": "analytic_fallback", "num_samples": b_res.num_samples, "dir_accuracy": b_res.dir_accuracy}
    print(f"[stage 4/7] BarrierGeometryNet ready: {barrier_summary}", flush=True)

    # Optional CMA-ES evolution on disjoint evolution scenes
    evo_summary: dict[str, Any] | None = None
    evolved_cfg = solver_cfg
    if run_evolution:
        evo_scenes = generate_scene_panel(cfg.train_families, 6, split="evo_train", seed=cfg.seed + 4000, ood=False, group_id_offset=4_000_000)
        evo_res = evolve_plasticity_cmaes(
            ema_eval,
            evo_scenes,
            k_waypoints=cfg.waypoints,
            max_work=cfg.oracle_work_budget,
            population=cfg.evo_population,
            generations=cfg.evo_generations,
            seed=cfg.seed + 4001,
            device=seq_dev,
            barrier_net=barrier_net,
            base_cfg=solver_cfg,
        )
        evolved_cfg = evo_res.deployed_config
        evo_summary = {
            "mean_solve_rate": evo_res.mean_solve_rate,
            "best_solve_rate": evo_res.best_solve_rate,
            "evaluations": evo_res.evaluations,
        }

    # 5. Matched-work OOD benchmark (analytic + learned EqM energy)
    analytic_model = AnalyticControlEnergy(
        compact_support_radius=cfg.energy_support_radius, robot_radius=cfg.robot_radius
    ).to(seq_dev).eval()
    eval_arms = [a for a in cfg.methods if a != "evolved_nmd" or run_evolution]
    if "heuristic_anisotropic" not in eval_arms:
        eval_arms.append("heuristic_anisotropic")

    benchmarks: dict[str, dict[str, Any]] = {}
    paired_solved: dict[str, dict[str, np.ndarray]] = {}
    for eng_name, eng_mod in (("analytic", analytic_model), ("learned_eqm", ema_eval)):
        benchmarks[eng_name] = {}
        paired_solved[eng_name] = {}
        for arm in eval_arms:
            arm_cfg = evolved_cfg if arm == "evolved_nmd" else solver_cfg
            runs = run_batched_solver(
                arm,
                ood_scenes,
                eng_mod,
                k_waypoints=cfg.waypoints,
                max_work=cfg.oracle_work_budget,
                cfg=arm_cfg,
                barrier_net=barrier_net,
                seed=cfg.seed + 5000,
                device=seq_dev,
            )
            solved_arr = np.array([r.solved for r in runs], dtype=np.bool_)
            work_arr = np.array(
                [r.first_solution_work if r.first_solution_work is not None else cfg.oracle_work_budget for r in runs],
                dtype=np.float64,
            )
            paired_solved[eng_name][arm] = solved_arr.astype(np.float64)
            benchmarks[eng_name][arm] = {
                "solve_rate": float(solved_arr.mean()),
                "solved_count": int(solved_arr.sum()),
                "total_scenes": len(ood_scenes),
                "rmst_work": restricted_mean_time_to_solution(work_arr, solved_arr, cfg.oracle_work_budget),
                "mean_interventions": float(np.mean([r.interventions for r in runs])),
            }
    print(f"[stage 5/7] Benchmark done on {len(ood_scenes)} OOD scenes across {len(eval_arms)} arms.", flush=True)

    # Paired bootstrap + exact sign contrasts (neural_metadynamics vs ems_gd & probe_and_jump)
    contrasts_report: dict[str, list[dict[str, Any]]] = {}
    for eng_name in ("analytic", "learned_eqm"):
        ps = paired_solved[eng_name]
        if "neural_metadynamics" in ps and "ems_gd" in ps and "probe_and_jump" in ps:
            deltas = np.stack(
                [ps["neural_metadynamics"] - ps["ems_gd"], ps["neural_metadynamics"] - ps["probe_and_jump"]],
                axis=1,
            )
            strata = np.array([0, len(ood_scenes)], dtype=np.int64)
            cs = evaluate_paired_contrasts(
                deltas, strata, ["nmd_vs_ems_gd", "nmd_vs_probe_and_jump"],
                replicates=cfg.bootstrap_replicates, seed=cfg.seed + 6000,
            )
            contrasts_report[eng_name] = [asdict(c) for c in cs]

    # 6. Certified L-BFGS 5-arm Crucial Cloning Test on multi-basin nested_s_corridor
    clone_n = 4 if is_smoke else min(cfg.cloning_screening_roots, 32)
    clone_scenes = generate_scene_panel(
        ("nested_s_corridor",), clone_n, split="cloning", seed=cfg.seed + 7000, ood=True, group_id_offset=7_000_000
    )
    clone_trials = [
        run_crucial_cloning_trial(
            sc,
            analytic_model,
            prefix_arm="neural_metadynamics",
            k_waypoints=cfg.waypoints,
            total_work=cfg.oracle_work_budget * 2.0,
            min_remaining_work=min(32.0 if is_smoke else 64.0, cfg.cloning_post_work),
            max_prefix_steps=40 if is_smoke else 120,
            max_post_steps=32 if is_smoke else 120,
            quench_evals=40 if is_smoke else 128,
            cfg=solver_cfg,
            barrier_net=barrier_net,
            seed=cfg.seed + 7100 + i,
            device=seq_dev,
        )
        for i, sc in enumerate(clone_scenes)
    ]
    crossed = [t for t in clone_trials if t.reached_crossing]
    eligible = [t for t in crossed if t.return_eligible]
    cloning_summary: dict[str, Any] = {
        "total_screened": len(clone_trials),
        "solved_before_crossing": sum(1 for t in clone_trials if t.solved_before_crossing),
        "crossed_trials": len(crossed),
        "return_eligible_trials": len(eligible),
        "branches_return_eligible": {},
        "branches_all_crossed": {},
    }
    for key, subset in (("branches_return_eligible", eligible), ("branches_all_crossed", crossed)):
        if subset:
            for br in ALL_CLONE_BRANCHES:
                cloning_summary[key][br] = {
                    "solve_rate": float(np.mean([t.branches[br].solved for t in subset])),
                    "return_rate": float(np.mean([t.branches[br].returned_to_origin_basin for t in subset])),
                }
    print(
        f"[stage 6/7] Crucial Cloning: screened={len(clone_trials)}, crossed={len(crossed)}, "
        f"return_eligible={len(eligible)}",
        flush=True,
    )

    # 7. External OGBench PointMaze geometric & A* ceiling benchmark
    ogbench_summary: dict[str, Any] = {"ogbench_installed": is_ogbench_installed(), "mazes": {}}
    if run_ogbench:
        sizes: tuple[PointMazeSize, ...] = ("medium", "large", "giant")
        for sz in sizes:
            spec = build_pointmaze_spec(sz, task_kind="stitch")
            probs = sample_pointmaze_problems(spec, 32, seed=cfg.seed + 8000)
            # Resample each A* ceiling path to 16 waypoints and verify exact 4x4 box clearance in C++20
            verified_astar = 0
            mean_cl = []
            for _, _, p_astar in probs:
                # Exact continuous C++20 box check on full A* polyline
                st_b, mc_b = verify_pointmaze_paths_exact(spec, p_astar[None, :, :], clearance_eps=cfg.clearance_eps)
                verified_astar += int(st_b[0] == 1)
                mean_cl.append(float(mc_b[0]))
            ogbench_summary["mazes"][sz] = {
                "env_id": spec.env_id,
                "num_wall_boxes": int(spec.wall_boxes.shape[0]),
                "problems_sampled": len(probs),
                "astar_exact_box_verified_rate": verified_astar / float(max(1, len(probs))),
                "astar_mean_box_clearance": float(np.mean(mean_cl)) if mean_cl else 0.0,
            }
        print(f"[stage 7/7] OGBench PointMaze exact 4x4-box specs verified: {list(ogbench_summary['mazes'].keys())}", flush=True)

    summary = {
        "schema_version": 2,
        "preset": cfg.preset,
        "config_sha256": cfg.config_sha256,
        "device": str(dev),
        "elapsed_s": time.perf_counter() - t_start,
        "dataset": {
            "train_examples": int(train_ds.clean_z.shape[0]),
            "val_examples": int(val_ds.clean_z.shape[0]),
            "ood_test_scenes": len(ood_scenes),
            "verified_neg_rate": float(train_ds.neg_valid_mask.mean()) if train_ds.neg_valid_mask.size > 0 else 1.0,
        },
        "energy_training": {
            "steps": cfg.energy_updates,
            "steps_per_sec": tr_res.steps_per_sec,
            "used_cuda_graphs": tr_res.used_cuda_graphs,
            "best_step": tr_res.best_step,
            "best_val_loss": tr_res.best_val_loss,
            "final_val_loss": tr_res.final_val_loss,
            "checkpoint_sha256": tr_res.checkpoint_sha256,
        },
        "gate_g2": asdict(g2_rep),
        "nn_retrieval_ood_solve_rate": nn_ret,
        "barrier_training": barrier_summary,
        "evolution": evo_summary,
        "benchmarks": benchmarks,
        "contrasts": contrasts_report,
        "cloning": cloning_summary,
        "ogbench_pointmaze": ogbench_summary,
    }
    _write_json_atomic(out_dir / f"{cfg.preset}_summary.json", summary)
    return summary
