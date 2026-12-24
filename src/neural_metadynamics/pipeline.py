"""Idempotent, resumable end-to-end research pipeline driven directly by configs/*.yaml.

Stages (each writes an atomic completion receipt so interrupted Colab runs resume cleanly):
  1. dataset     — C++20/OpenMP family-disjoint train/val/OOD-test shards (+ optional HF sync)
  2. train       — Multi-seed CUDA-Graph EqM+EMS EnergyTransformer with atomic checkpointing
  3. gate_g2     — Automated Gate G2 search-vs-model qualification (enforced on confirmatory runs)
                   + NN-Retrieval anti-memorization control
  4. barrier     — Counterfactual rollout collection + BarrierGeometryNet training
  5. benchmark   — Matched-work & matched-wall OOD evaluation across all arms (root-clustered
                   & family-stratified paired bootstrap + exact sign contrasts)
  6. cloning     — Certified FP64 bounded L-BFGS-B 8-branch Crucial Cloning Test + Viability Gate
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
from neural_metadynamics.eval.crucial_cloning import (
    ALL_CLONE_BRANCHES,
    CrucialCloningTrial,
    run_crucial_cloning_trial,
)
from neural_metadynamics.eval.diagnostics import (
    GateG2Report,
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


def _stratified_scene_indices(scenes: list[Any], target_n: int) -> list[int]:
    """Deterministic family-stratified selection (avoids prefix bias)."""
    if target_n >= len(scenes):
        return list(range(len(scenes)))
    by_fam: dict[str, list[int]] = {}
    for i, sc in enumerate(scenes):
        by_fam.setdefault(str(sc.family), []).append(i)
    fams = sorted(by_fam.keys())
    selected: list[int] = []
    pos = {f: 0 for f in fams}
    while len(selected) < target_n:
        progressed = False
        for f in fams:
            if len(selected) >= target_n:
                break
            if pos[f] < len(by_fam[f]):
                selected.append(by_fam[f][pos[f]])
                pos[f] += 1
                progressed = True
        if not progressed:
            break
    return sorted(selected)


def _subset_trajectory_dataset(ds: TrajectoryDataset, root_indices: list[int]) -> TrajectoryDataset:
    """Slice TrajectoryDataset cleanly to a family-stratified list of root scene indices."""
    old_to_new = {old_i: new_i for new_i, old_i in enumerate(root_indices)}
    keep_rows = np.array([int(r) in old_to_new for r in ds.row_to_root_idx], dtype=np.bool_)
    new_r2r = np.array([old_to_new[int(r)] for r in ds.row_to_root_idx[keep_rows]], dtype=np.int32)
    return TrajectoryDataset(
        scenes=[ds.scenes[i] for i in root_indices],
        row_to_root_idx=new_r2r,
        canonical_obstacles=ds.canonical_obstacles[keep_rows],
        obstacle_masks=ds.obstacle_masks[keep_rows],
        clean_z=ds.clean_z[keep_rows],
        negative_z=ds.negative_z[keep_rows],
        neg_valid_mask=ds.neg_valid_mask[keep_rows],
        attempted_scenes=len(root_indices),
        accepted_scenes=len(root_indices),
    )


def _cluster_paired_deltas_by_root(
    scenes: list[Any], col_arrays: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate scene-level paired deltas to independent root clusters, stratified by family.

    Twin members sharing `(family, scene_group_id)` are averaged into a single root observation,
    preventing double-counting of coupled twin pairs and constructing exact family stratum offsets.
    """
    n_cols = len(col_arrays)
    by_fam_root: dict[str, dict[int, list[int]]] = {}
    for idx, sc in enumerate(scenes):
        fam = str(sc.family)
        gid = int(sc.scene_group_id)
        by_fam_root.setdefault(fam, {}).setdefault(gid, []).append(idx)

    rows: list[np.ndarray] = []
    offsets: list[int] = [0]
    for fam in sorted(by_fam_root.keys()):
        roots = by_fam_root[fam]
        for gid in sorted(roots.keys()):
            idxs = roots[gid]
            row = np.array([float(np.mean(col[idxs])) for col in col_arrays], dtype=np.float64)
            rows.append(row)
        offsets.append(len(rows))
    if not rows:
        return np.zeros((0, n_cols), dtype=np.float64), np.array([0], dtype=np.int64)
    return np.stack(rows, axis=0), np.array(offsets, dtype=np.int64)


def _evaluate_cloning_contrasts(
    subset: list[CrucialCloningTrial],
    *,
    replicates: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Compute root-clustered, family-stratified paired contrasts across Crucial Cloning branches."""
    if not subset:
        return []
    pair_specs: list[tuple[str, str, str]] = [
        ("H1_keep_vs_erase", "keep", "erase"),
        ("S1_keep_vs_sham", "keep", "sham"),
        ("S1b_keep_vs_sham_local", "keep", "sham_local"),
        ("S2_keep_vs_tabu", "keep", "tabu"),
        ("H3_adaptive_vs_keep", "adaptive", "keep"),
        ("H3_fisher_vs_keep", "fisher_adaptive", "keep"),
        ("H3_adaptive_vs_constant", "adaptive", "constant"),
    ]
    c_names: list[str] = []
    c_cols: list[np.ndarray] = []
    for cname, b_hi, b_lo in pair_specs:
        hi_arr = np.array(
            [1.0 if t.branches[cast(Any, b_hi)].solved else 0.0 for t in subset], dtype=np.float64
        )
        lo_arr = np.array(
            [1.0 if t.branches[cast(Any, b_lo)].solved else 0.0 for t in subset], dtype=np.float64
        )
        c_names.append(cname)
        c_cols.append(hi_arr - lo_arr)
    deltas, strata = _cluster_paired_deltas_by_root(subset, c_cols)
    if deltas.shape[0] == 0:
        return []
    cs = evaluate_paired_contrasts(deltas, strata, c_names, replicates=replicates, seed=seed)
    return [asdict(c) for c in cs]


def run_config_pipeline(
    config_path: Path,
    out_dir: Path,
    *,
    device_override: str | None = None,
    resume: bool = True,
    run_ogbench: bool = True,
    run_evolution: bool = False,
    enforce_gate_g2: bool | None = None,
    run_wall_budget: bool | None = None,
) -> dict[str, Any]:
    """Execute the full resumable experiment pipeline defined by `config_path`."""
    cfg: ExperimentConfig = load_experiment_config(config_path)
    dev = _resolve_device(device_override or cfg.device)
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    ckpt_dir = out_dir / "checkpoints"
    strict_g2 = cfg.confirmatory if enforce_gate_g2 is None else enforce_gate_g2
    do_wall_eval = ("wall" in cfg.budgets) if run_wall_budget is None else run_wall_budget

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
        tr_scenes = generate_scene_panel(
            cfg.train_families, tr_per_fam, split="train", seed=cfg.seed, ood=False, group_id_offset=0
        )
        va_scenes = generate_scene_panel(
            cfg.train_families, va_per_fam, split="val", seed=cfg.seed + 1000, ood=False, group_id_offset=1_000_000
        )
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

    # 2. Train EnergyTransformer across ALL configured `cfg.energy_seeds` (CUDA Graphs + resume)
    attn_mode = cast(AttentionMode, cfg.energy_attention_mode)
    seq_dev = torch.device("cpu")
    torch.set_num_threads(1)

    ema_models_by_seed: dict[int, EnergyTransformer] = {}
    energy_training_by_seed: dict[str, dict[str, Any]] = {}
    for e_seed in cfg.energy_seeds:
        torch.manual_seed(e_seed)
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
                seed=e_seed,
                use_cuda_graphs=(dev.type == "cuda"),
                loss_cfg=EqMLossConfig(),
            ),
            device=dev,
            checkpoint_dir=ckpt_dir / f"energy_s{e_seed}",
            resume=resume,
        )
        ema_cpu = EnergyTransformer(
            width=cfg.energy_width,
            layers=cfg.energy_layers,
            heads=cfg.energy_heads,
            ff_mult=cfg.energy_ff_mult,
            attention_mode=attn_mode,
            support_radius=cfg.energy_support_radius,
            robot_radius=cfg.robot_radius,
        ).to(seq_dev).eval()
        ema_cpu.load_state_dict({k: v.detach().cpu() for k, v in tr_res.ema_model.state_dict().items()})
        ema_models_by_seed[e_seed] = ema_cpu
        energy_training_by_seed[str(e_seed)] = {
            "seed": e_seed,
            "steps": cfg.energy_updates,
            "steps_per_sec": tr_res.steps_per_sec,
            "used_cuda_graphs": tr_res.used_cuda_graphs,
            "best_step": tr_res.best_step,
            "best_val_loss": tr_res.best_val_loss,
            "final_val_loss": tr_res.final_val_loss,
            "checkpoint_sha256": tr_res.checkpoint_sha256,
        }
        print(
            f"[stage 2/7] EnergyTransformer seed={e_seed} trained: {tr_res.steps_per_sec:.1f} steps/s "
            f"(graphs={tr_res.used_cuda_graphs}) | best_val={tr_res.best_val_loss}",
            flush=True,
        )

    primary_seed = cfg.energy_seeds[0]
    ema_eval = ema_models_by_seed[primary_seed]

    # 3. Automated Gate G2 (across all seeds!) + NN-Retrieval anti-memorization control
    is_smoke = cfg.preset == "smoke"
    solver_cfg = SolverConfig(
        clearance_eps=cfg.clearance_eps,
        lanczos_steps=cfg.lanczos_steps,
        probe_radii=cfg.probe_radii,
        memory_capacity=cfg.memory_capacity,
    )
    val_sub_n = min(len(val_ds.scenes), 6 if is_smoke else 64)
    val_sub = _subset_trajectory_dataset(val_ds, _stratified_scene_indices(val_ds.scenes, val_sub_n))
    g2_by_seed: dict[str, GateG2Report] = {}
    for e_seed in cfg.energy_seeds:
        g2_by_seed[str(e_seed)] = run_automated_gate_g2(
            ema_models_by_seed[e_seed], val_sub, max_work=cfg.oracle_work_budget, cfg=solver_cfg, device=seq_dev
        )
    g2_rep = g2_by_seed[str(primary_seed)]
    g2_all_passed = all(rep.passes_70pct_gate for rep in g2_by_seed.values())
    nn_ret = evaluate_nn_retrieval_control(train_ds, ood_scenes, clearance_eps=cfg.clearance_eps)
    print(
        f"[stage 3/7] Gate G2 (primary s{primary_seed}): search_fail={g2_rep.search_failures}/{g2_rep.total_failed_scenes} "
        f"({g2_rep.search_failure_fraction*100:.1f}%, pass={g2_rep.passes_70pct_gate}, all_seeds_pass={g2_all_passed}) "
        f"| NN-Retrieval OOD={nn_ret*100:.1f}%",
        flush=True,
    )

    if strict_g2 and not g2_all_passed:
        blocked_summary: dict[str, Any] = {
            "schema_version": 3,
            "status": "STOPPED_GATE_G2",
            "preset": cfg.preset,
            "config_sha256": cfg.config_sha256,
            "device": str(dev),
            "elapsed_s": time.perf_counter() - t_start,
            "gate_g2_enforced": True,
            "gate_g2_passed": False,
            "gate_g2_blocked": True,
            "gate_g2": asdict(g2_rep),
            "gate_g2_by_seed": {k: asdict(v) for k, v in g2_by_seed.items()},
            "nn_retrieval_ood_solve_rate": nn_ret,
            "energy_training": energy_training_by_seed[str(primary_seed)],
            "energy_training_by_seed": energy_training_by_seed,
        }
        _write_json_atomic(out_dir / f"{cfg.preset}_summary.json", blocked_summary)
        print("[stage 3/7] STOP: Confirmatory Gate G2 failed (<70% search failures). Halting per CLAIM_AUDIT.", flush=True)
        return blocked_summary

    # 4. Collect counterfactual rollouts & train BarrierGeometryNet (family-stratified!)
    barrier_ckpt = ckpt_dir / "barrier_net.pt"
    barrier_summary: dict[str, Any]
    if resume and barrier_ckpt.exists():
        b_state = torch.load(barrier_ckpt, map_location=seq_dev, weights_only=False)
        barrier_net = BarrierGeometryNet(
            num_radii=int(b_state["num_radii"]), hidden=int(b_state["hidden"]), rank=int(b_state["rank"])
        ).to(seq_dev)
        barrier_net.load_state_dict(b_state["state_dict"])
        barrier_net.eval()
        barrier_summary = {
            "resumed": True,
            "num_samples": int(b_state["num_samples"]),
            "dir_accuracy": float(b_state["dir_accuracy"]),
        }
    else:
        cf_indices = _stratified_scene_indices(train_ds.scenes, min(len(train_ds.scenes), 9 if is_smoke else 64))
        cf_scenes = [train_ds.scenes[i] for i in cf_indices]
        cf_samples = collect_counterfactual_interventions(
            ema_eval,
            cf_scenes,
            k_waypoints=cfg.waypoints,
            cfg=solver_cfg,
            max_samples=6 if is_smoke else min(48, max(12, len(train_ds.scenes) // 3)),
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
            ana_fallback = AnalyticControlEnergy(
                compact_support_radius=cfg.energy_support_radius, robot_radius=cfg.robot_radius
            ).to(seq_dev)
            cf_samples = collect_counterfactual_interventions(
                ana_fallback, train_ds.scenes[:32], k_waypoints=cfg.waypoints, cfg=solver_cfg,
                max_samples=24, seed=cfg.seed + 3002, device=seq_dev,
            )
            b_res = train_barrier_geometry_net(
                cf_samples, num_radii=len(cfg.probe_radii), epochs=60,
                seed=cfg.seed + 3003, device=seq_dev, checkpoint_path=barrier_ckpt,
            )
            barrier_net = b_res.model
            barrier_summary = {
                "resumed": False,
                "source": "analytic_fallback",
                "num_samples": b_res.num_samples,
                "dir_accuracy": b_res.dir_accuracy,
            }
    print(f"[stage 4/7] BarrierGeometryNet ready: {barrier_summary}", flush=True)

    # Optional CMA-ES evolution on disjoint evolution scenes
    evo_summary: dict[str, Any] | None = None
    evolved_cfg = solver_cfg
    if run_evolution:
        evo_scenes = generate_scene_panel(
            cfg.train_families, 6, split="evo_train", seed=cfg.seed + 4000, ood=False, group_id_offset=4_000_000
        )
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

    # 5. Matched-work & matched-wall OOD benchmark (analytic + every learned energy seed)
    analytic_model = AnalyticControlEnergy(
        compact_support_radius=cfg.energy_support_radius, robot_radius=cfg.robot_radius
    ).to(seq_dev).eval()
    eval_arms = [a for a in cfg.methods if a != "evolved_nmd" or run_evolution]
    if "heuristic_anisotropic" not in eval_arms:
        eval_arms.append("heuristic_anisotropic")

    def _run_panel_eval(
        eng_mod: torch.nn.Module,
        scenes_panel: list[Any],
        *,
        work_cap: float,
        wall_s: float | None = None,
        eval_seed: int,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray]]:
        arm_metrics: dict[str, dict[str, Any]] = {}
        arm_solved: dict[str, np.ndarray] = {}
        fams_unique = sorted({str(sc.family) for sc in scenes_panel})
        for arm in eval_arms:
            arm_cfg = evolved_cfg if arm == "evolved_nmd" else solver_cfg
            runs = run_batched_solver(
                arm,
                scenes_panel,
                eng_mod,
                k_waypoints=cfg.waypoints,
                max_work=work_cap,
                max_wall_s=wall_s,
                cfg=arm_cfg,
                barrier_net=barrier_net,
                seed=eval_seed,
                device=seq_dev,
            )
            solved_arr = np.array([r.solved for r in runs], dtype=np.bool_)
            work_arr = np.array(
                [r.first_solution_work if r.first_solution_work is not None else work_cap for r in runs],
                dtype=np.float64,
            )
            wall_ms_arr = np.array([float(r.ledger.wall_ns) / 1e6 for r in runs], dtype=np.float64)
            per_fam = {
                f: float(np.mean([r.solved for r, sc in zip(runs, scenes_panel, strict=True) if str(sc.family) == f]))
                for f in fams_unique
            }
            arm_solved[arm] = solved_arr.astype(np.float64)
            arm_metrics[arm] = {
                "solve_rate": float(solved_arr.mean()),
                "solved_count": int(solved_arr.sum()),
                "total_scenes": len(scenes_panel),
                "per_family_solve_rate": per_fam,
                "rmst_work": restricted_mean_time_to_solution(work_arr, solved_arr, work_cap),
                "mean_wall_ms": float(np.mean(wall_ms_arr)),
                "mean_interventions": float(np.mean([r.interventions for r in runs])),
            }
        return arm_metrics, arm_solved

    def _compute_benchmark_contrasts(
        scenes_panel: list[Any], ps: dict[str, np.ndarray], seed_offset: int
    ) -> list[dict[str, Any]]:
        pair_specs: list[tuple[str, str, str]] = [
            ("H2_probe_vs_ems_gd", "probe_and_jump", "ems_gd"),
            ("H2_probe_vs_ems_restarts", "probe_and_jump", "ems_restarts"),
            ("S3_nmd_vs_learned_jump", "neural_metadynamics", "learned_probe_and_jump"),
            ("S3_nmd_vs_probe_and_jump", "neural_metadynamics", "probe_and_jump"),
            ("H3_adaptive_vs_heuristic", "adaptive_nmd", "heuristic_anisotropic"),
            ("H3_fisher_vs_heuristic", "fisher_adaptive_nmd", "heuristic_anisotropic"),
        ]
        c_names: list[str] = []
        c_cols: list[np.ndarray] = []
        for cname, a_hi, a_lo in pair_specs:
            if a_hi in ps and a_lo in ps:
                c_names.append(cname)
                c_cols.append(ps[a_hi] - ps[a_lo])
        if not c_cols:
            return []
        deltas, strata = _cluster_paired_deltas_by_root(scenes_panel, c_cols)
        cs = evaluate_paired_contrasts(
            deltas, strata, c_names, replicates=cfg.bootstrap_replicates, seed=cfg.seed + seed_offset
        )
        return [asdict(c) for c in cs]

    benchmarks: dict[str, dict[str, Any]] = {}
    benchmarks_by_seed: dict[str, dict[str, Any]] = {}
    contrasts_report: dict[str, list[dict[str, Any]]] = {}
    contrasts_by_seed: dict[str, list[dict[str, Any]]] = {}

    ana_metrics, ana_solved = _run_panel_eval(
        analytic_model, ood_scenes, work_cap=cfg.oracle_work_budget, eval_seed=cfg.seed + 5000
    )
    benchmarks["analytic"] = ana_metrics
    contrasts_report["analytic"] = _compute_benchmark_contrasts(ood_scenes, ana_solved, 6000)

    for s_idx, e_seed in enumerate(cfg.energy_seeds):
        s_metrics, s_solved = _run_panel_eval(
            ema_models_by_seed[e_seed], ood_scenes, work_cap=cfg.oracle_work_budget, eval_seed=cfg.seed + 5000 + s_idx
        )
        benchmarks_by_seed[str(e_seed)] = s_metrics
        contrasts_by_seed[str(e_seed)] = _compute_benchmark_contrasts(ood_scenes, s_solved, 6100 + s_idx)

    benchmarks["learned_eqm"] = benchmarks_by_seed[str(primary_seed)]
    contrasts_report["learned_eqm"] = contrasts_by_seed[str(primary_seed)]

    # Optional matched wall-clock budget evaluation (Budget B)
    benchmarks_wall: dict[str, Any] = {}
    if do_wall_eval:
        if cfg.wall_budget_ms is not None:
            wall_s = cfg.wall_budget_ms / 1000.0
        else:
            # Calibrate from primary ems_gd mean wall time (minimum 20 ms)
            gd_ms = float(benchmarks["learned_eqm"].get("ems_gd", {}).get("mean_wall_ms", 60.0))
            wall_s = max(0.020, gd_ms / 1000.0)
        wall_panel = (
            ood_scenes
            if cfg.confirmatory
            else [ood_scenes[i] for i in _stratified_scene_indices(ood_scenes, min(len(ood_scenes), 24))]
        )
        w_ana, _ = _run_panel_eval(
            analytic_model, wall_panel, work_cap=cfg.oracle_work_budget * 4.0, wall_s=wall_s, eval_seed=cfg.seed + 5500
        )
        w_eqm, _ = _run_panel_eval(
            ema_eval, wall_panel, work_cap=cfg.oracle_work_budget * 4.0, wall_s=wall_s, eval_seed=cfg.seed + 5501
        )
        benchmarks_wall = {
            "wall_budget_ms": wall_s * 1000.0,
            "panel_scenes": len(wall_panel),
            "analytic": w_ana,
            "learned_eqm": w_eqm,
        }

    print(
        f"[stage 5/7] Benchmark done on {len(ood_scenes)} OOD scenes across {len(eval_arms)} arms "
        f"({len(cfg.energy_seeds)} energy seed(s), wall_eval={do_wall_eval}).",
        flush=True,
    )

    # 6. Certified 8-branch Crucial Cloning Test across configured families with early stop & Viability Gate
    clone_fams = cfg.cloning_families or ("u_trap_rotated", "nested_s_corridor", "geometric_twins")
    per_fam_screen = max(1, (cfg.cloning_screening_roots + len(clone_fams) - 1) // len(clone_fams))
    if is_smoke:
        per_fam_screen = max(2, min(per_fam_screen, 3))
    clone_scenes_all = generate_scene_panel(
        clone_fams, per_fam_screen, split="cloning", seed=cfg.seed + 7000, ood=True, group_id_offset=7_000_000
    )
    # Interleave families deterministically so early-stopping at target_forks stays balanced!
    interleaved_idx = _stratified_scene_indices(clone_scenes_all, len(clone_scenes_all))
    clone_scenes = [clone_scenes_all[i] for i in interleaved_idx]

    clone_trials: list[CrucialCloningTrial] = []
    seen_crossed_roots: set[tuple[str, int]] = set()
    eligible_count = 0
    for i, sc in enumerate(clone_scenes):
        if eligible_count >= cfg.cloning_target_forks:
            break
        root_key = (str(sc.family), int(sc.scene_group_id))
        if root_key in seen_crossed_roots:
            continue
        tr = run_crucial_cloning_trial(
            sc,
            analytic_model,
            prefix_arm="heuristic_anisotropic",
            k_waypoints=cfg.waypoints,
            total_work=max(cfg.oracle_work_budget * 2.0, cfg.cloning_post_work * 3.0),
            min_remaining_work=min(32.0 if is_smoke else 64.0, cfg.cloning_post_work),
            max_prefix_steps=45 if is_smoke else 120,
            max_post_steps=36 if is_smoke else 120,
            quench_evals=512,
            cfg=solver_cfg,
            barrier_net=barrier_net,
            seed=cfg.seed + 7100 + i,
            device=seq_dev,
        )
        clone_trials.append(tr)
        if tr.reached_crossing:
            seen_crossed_roots.add(root_key)
            if tr.return_eligible:
                eligible_count += 1

    crossed = [t for t in clone_trials if t.reached_crossing]
    eligible = [t for t in crossed if t.return_eligible]
    origin_conv_rate = (
        float(np.mean([t.origin_converged for t in clone_trials])) if clone_trials else 0.0
    )

    cloning_summary: dict[str, Any] = {
        "families": list(clone_fams),
        "target_forks": cfg.cloning_target_forks,
        "total_screened": len(clone_trials),
        "origin_convergence_rate": origin_conv_rate,
        "solved_before_crossing": sum(1 for t in clone_trials if t.solved_before_crossing),
        "crossed_trials": len(crossed),
        "return_eligible_trials": len(eligible),
        "branches_return_eligible": {},
        "branches_all_crossed": {},
        "contrasts_return_eligible": _evaluate_cloning_contrasts(
            eligible, replicates=cfg.bootstrap_replicates, seed=cfg.seed + 7500
        ),
        "contrasts_all_crossed": _evaluate_cloning_contrasts(
            crossed, replicates=cfg.bootstrap_replicates, seed=cfg.seed + 7501
        ),
    }
    for key, subset in (("branches_return_eligible", eligible), ("branches_all_crossed", crossed)):
        if subset:
            for br in ALL_CLONE_BRANCHES:
                cloning_summary[key][br] = {
                    "solve_rate": float(np.mean([t.branches[br].solved for t in subset])),
                    "return_rate": float(np.mean([t.branches[br].returned_to_origin_basin for t in subset])),
                    "mean_unknown_checks": float(np.mean([t.branches[br].unknown_basin_checks for t in subset])),
                    "mean_gate_closed_fraction": float(
                        np.mean([t.branches[br].gate_closed_fraction for t in subset])
                    ),
                }

    # Explicit Cloning Viability Gate (audit safeguard preventing silent vacuous cloning)
    primary_br = cloning_summary["branches_return_eligible"] or cloning_summary["branches_all_crossed"]
    erase_sr = float(primary_br.get("erase", {}).get("solve_rate", 0.0)) if primary_br else 0.0
    adapt_gate_frac = (
        float(primary_br.get("adaptive", {}).get("mean_gate_closed_fraction", 0.0)) if primary_br else 0.0
    )
    cloning_summary["viability_gate"] = {
        "origin_convergence_rate": origin_conv_rate,
        "origin_converged_ok": origin_conv_rate >= 0.95,
        "crossed_trials": len(crossed),
        "return_eligible_trials": len(eligible),
        "erase_solve_rate": erase_sr,
        "erase_off_floor_and_ceiling": 0.0 < erase_sr < 1.0,
        "adaptive_gate_closed_fraction": adapt_gate_frac,
        "passed": bool(origin_conv_rate >= 0.95 and len(crossed) > 0),
    }
    print(
        f"[stage 6/7] Crucial Cloning: screened={len(clone_trials)}, origin_conv={origin_conv_rate*100:.1f}%, "
        f"crossed={len(crossed)}, return_eligible={len(eligible)}, gate_closed={adapt_gate_frac*100:.1f}%",
        flush=True,
    )

    # 7. External OGBench PointMaze geometric & A* ceiling benchmark
    ogbench_summary: dict[str, Any] = {"ogbench_installed": is_ogbench_installed(), "mazes": {}}
    if run_ogbench:
        sizes: tuple[PointMazeSize, ...] = ("medium", "large", "giant")
        for sz in sizes:
            spec = build_pointmaze_spec(sz, task_kind="stitch")
            probs = sample_pointmaze_problems(spec, 32, seed=cfg.seed + 8000)
            verified_astar = 0
            mean_cl = []
            for _, _, p_astar in probs:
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
        "schema_version": 3,
        "status": "COMPLETED",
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
        "energy_training": energy_training_by_seed[str(primary_seed)],
        "energy_training_by_seed": energy_training_by_seed,
        "gate_g2_enforced": strict_g2,
        "gate_g2_passed": g2_all_passed,
        "gate_g2_blocked": not g2_all_passed,
        "gate_g2": asdict(g2_rep),
        "gate_g2_by_seed": {k: asdict(v) for k, v in g2_by_seed.items()},
        "nn_retrieval_ood_solve_rate": nn_ret,
        "barrier_training": barrier_summary,
        "evolution": evo_summary,
        "benchmarks": benchmarks,
        "benchmarks_by_seed": benchmarks_by_seed,
        "benchmarks_wall": benchmarks_wall,
        "contrasts": contrasts_report,
        "contrasts_by_seed": contrasts_by_seed,
        "cloning": cloning_summary,
        "ogbench_pointmaze": ogbench_summary,
    }
    _write_json_atomic(out_dir / f"{cfg.preset}_summary.json", summary)
    return summary
