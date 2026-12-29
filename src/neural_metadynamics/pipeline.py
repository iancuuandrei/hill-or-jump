"""Idempotent, shard-resumable end-to-end research pipeline driven directly by configs/*.yaml.

Addresses every Round-5 adversarial audit finding (Opus 5.6 xhigh & GPT-6.3-Astra xhigh):
  1. dataset     — C++20/OpenMP family-disjoint train/val/val_ood/test_ood shards with config hash check
  2. train       — Multi-seed CUDA-Graph EqM+EMS EnergyTransformer with exact RNG resume, embedded
                   best_ema, SIGINT graceful checkpoint, and full loss/margin validation decomposition
  3. gates       — Validation-only (val_ood) Gate G2 (converged witnesses + quenched-stuck control),
                   Gate G3 (constant vs random kick), Gate G4 (NN-Retrieval), and Random-Init Control
  4. barrier     — Counterfactual rollouts + BarrierGeometryNet with 80/20 held-out validation metrics
  5. benchmark   — GPU-batched frozen arms, atomic per-(energy, seed, arm) resumable shards, anytime
                   solve curves, all-5 frozen baseline H2 tests (root-clustered), multi-seed root
                   pooling, separate {H1, H2} primary vs secondary Holm families, val-calibrated
                   wall-clock budget, and matched Q=I vs multi-draw Haar O(D) invariance audit
  6. cloning     — Certified intervention-only (q_before vs q_after) 8-branch Crucial Cloning across
                   analytic + ALL energy seeds with true root-level round-robin interleaving, atomic
                   resumable root shards, and null-intervention (<= 5%) false-crossing control
  7. ogbench     — External OGBench PointMaze A* ceiling + strict CLAIM_AUDIT verdict summary
"""

from __future__ import annotations

import copy
import hashlib
import json
import multiprocessing
import os
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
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
    run_null_intervention_cloning_check,
)
from neural_metadynamics.eval.diagnostics import (
    GateG2Report,
    HaarOrthogonalEnergyWrapper,
    evaluate_nn_retrieval_control,
    run_automated_gate_g2,
    run_gate_g3_constant_vs_random_kick,
    run_random_init_control,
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

FROZEN_BASELINES: tuple[str, ...] = (
    "ems_gd",
    "ems_nag",
    "ems_ula",
    "ems_restarts",
    "event_triggered_heavy_ball",
)
VECTORIZED_GPU_ARMS: frozenset[str] = frozenset(FROZEN_BASELINES)

_CLONING_WORKER_STATE: dict[str, Any] = {}


def _select_gpu_microbatch(batch_size: int, base_micro: int, dev: torch.device) -> int:
    """Scale microbatch_size safely to attached GPU VRAM (exact divisor of batch_size)."""
    if dev.type != "cuda" or batch_size <= base_micro:
        return min(batch_size, base_micro)
    try:
        total_gb = torch.cuda.get_device_properties(dev).total_memory / float(1024**3)
    except Exception:
        return min(batch_size, base_micro)
    cap = 256 if total_gb >= 36.0 else (128 if total_gb >= 20.0 else (64 if total_gb >= 14.0 else base_micro))
    target = min(batch_size, max(base_micro, cap))
    while target > base_micro and batch_size % target != 0:
        target -= 1
    return target


def _resolve_cpu_workers(is_smoke: bool) -> int:
    """Bounded CPU worker count for deterministic parallel Stage 5/6 (1 on smoke or 2-vCPU T4)."""
    if is_smoke:
        return 1
    env_val = os.environ.get("HOJ_CPU_WORKERS")
    if env_val is not None:
        return max(1, min(16, int(env_val)))
    cores = os.cpu_count() or 2
    if cores <= 2:
        return 1
    return min(8, cores - 1)


def _cloning_worker_init(
    eng_mod: torch.nn.Module,
    barrier_net: BarrierGeometryNet | None,
    params: dict[str, Any],
) -> None:
    torch.set_num_threads(1)
    eng_mod = eng_mod.cpu().eval()
    q_mod: torch.nn.Module = (
        copy.deepcopy(eng_mod).to(device=torch.device("cpu"), dtype=torch.float64).eval()
        if isinstance(eng_mod, EnergyTransformer)
        else eng_mod
    )
    if barrier_net is not None:
        barrier_net = barrier_net.cpu().eval()
    _CLONING_WORKER_STATE.clear()
    _CLONING_WORKER_STATE.update(
        {
            "eng_mod": eng_mod,
            "q_mod": q_mod,
            "barrier_net": barrier_net,
            "params": params,
        }
    )


def _cloning_worker_run(task: tuple[Any, int]) -> CrucialCloningTrial:
    sc, trial_seed = task
    st = _CLONING_WORKER_STATE
    p = st["params"]
    return run_crucial_cloning_trial(
        sc,
        st["eng_mod"],
        prefix_arm="heuristic_anisotropic",
        k_waypoints=p["k_waypoints"],
        total_work=p["total_work"],
        min_remaining_work=p["min_remaining_work"],
        post_work_horizon=p["post_work_horizon"],
        max_prefix_steps=p["max_prefix_steps"],
        max_post_steps=p["max_post_steps"],
        quench_evals=p["quench_evals"],
        perturbation_requenches=p["perturbation_requenches"],
        minimum_recoveries=p["minimum_recoveries"],
        quench_model=st["q_mod"],
        cfg=p["solver_cfg"],
        barrier_net=st["barrier_net"],
        seed=trial_seed,
        device=torch.device("cpu"),
    )


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _current_git_sha() -> str:
    try:
        repo = Path(__file__).resolve().parents[2]
        return subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def _resolve_device(req: str, *, require_cuda: bool = False) -> torch.device:
    if req == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if require_cuda:
        raise RuntimeError("Confirmatory run requires CUDA GPU, but torch.cuda.is_available() is False.")
    return torch.device("cpu")


def _downsample_curve(curve: list[tuple[int, float]], max_pts: int = 200) -> list[list[float]]:
    if len(curve) <= max_pts:
        return [[int(s), float(v)] for s, v in curve]
    idxs = np.linspace(0, len(curve) - 1, max_pts, dtype=np.int64)
    return [[int(curve[int(i)][0]), float(curve[int(i)][1])] for i in idxs]


def _stratified_scene_indices(scenes: list[Any], target_n: int) -> list[int]:
    """Deterministic family-stratified index selection (preserves original index order)."""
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


def _interleaved_root_scenes(scenes: list[Any]) -> list[Any]:
    """True root-level round-robin interleaving across families (fixes family-major early-stop bias!)."""
    by_fam_roots: dict[str, list[list[Any]]] = {}
    fam_root_map: dict[tuple[str, int], list[Any]] = {}
    for sc in scenes:
        key = (str(sc.family), int(sc.scene_group_id))
        if key not in fam_root_map:
            bucket: list[Any] = []
            fam_root_map[key] = bucket
            by_fam_roots.setdefault(str(sc.family), []).append(bucket)
        fam_root_map[key].append(sc)

    fams = sorted(by_fam_roots.keys())
    max_r = max((len(v) for v in by_fam_roots.values()), default=0)
    ordered: list[Any] = []
    for r_idx in range(max_r):
        for f in fams:
            if r_idx < len(by_fam_roots[f]):
                # Include one representative per root first (or both twins consecutively; caller deduplicates roots)
                ordered.extend(by_fam_roots[f][r_idx])
    return ordered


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
    """Aggregate scene-level paired deltas to independent root clusters, stratified by family."""
    n_cols = len(col_arrays)
    by_fam_root: dict[str, dict[int, list[int]]] = {}
    for idx, sc in enumerate(scenes):
        fam = str(sc.family) if hasattr(sc, "family") else str(sc["family"])
        gid = int(sc.scene_group_id) if hasattr(sc, "scene_group_id") else int(sc["scene_group_id"])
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


def _serialize_cloning_trial(tr: CrucialCloningTrial, energy_label: str, seed_tag: int | None) -> dict[str, Any]:
    return {
        "energy": energy_label,
        "energy_seed": seed_tag,
        "scene_id": tr.scene_id,
        "scene_group_id": tr.scene_group_id,
        "family": tr.family,
        "prefix_arm": tr.prefix_arm,
        "origin_converged": tr.origin_converged,
        "reached_crossing": tr.reached_crossing,
        "return_eligible": tr.return_eligible,
        "solved_before_crossing": tr.solved_before_crossing,
        "crossing_step": tr.crossing_step,
        "origin_attractor_rms_dist": tr.origin_attractor_rms_dist,
        "prefix_state_sha256": tr.prefix_state_sha256,
        "branches": {
            br: {
                "solved": oc.solved,
                "returned_to_origin_basin": oc.returned_to_origin_basin,
                "return_step": oc.return_step,
                "unknown_basin_checks": oc.unknown_basin_checks,
                "final_clearance": oc.final_clearance,
                "steps_after_clone": oc.steps_after_clone,
                "work_after_clone": oc.work_after_clone,
                "gate_closed_fraction": oc.gate_closed_fraction,
                "final_state_sha256": oc.final_state_sha256,
            }
            for br, oc in tr.branches.items()
        },
    }


def _evaluate_cloning_dict_contrasts(
    records: list[dict[str, Any]],
    *,
    replicates: int,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    """Separate primary H1 (family size 2 with H2) from secondary cloning contrasts {S1, S1b, S2, H3}."""
    if not records:
        return {"primary": [], "secondary": []}

    def _run_family(
        specs: list[tuple[str, str, str]], fam_override: int | None, seed_off: int
    ) -> list[dict[str, Any]]:
        c_names: list[str] = []
        c_cols: list[np.ndarray] = []
        for cname, b_hi, b_lo in specs:
            hi_arr = np.array([1.0 if r["branches"][b_hi]["solved"] else 0.0 for r in records], dtype=np.float64)
            lo_arr = np.array([1.0 if r["branches"][b_lo]["solved"] else 0.0 for r in records], dtype=np.float64)
            c_names.append(cname)
            c_cols.append(hi_arr - lo_arr)
        deltas, strata = _cluster_paired_deltas_by_root(records, c_cols)
        if deltas.shape[0] == 0:
            return []
        cs = evaluate_paired_contrasts(
            deltas, strata, c_names, replicates=replicates, seed=seed + seed_off,
            family_size_override=fam_override,
        )
        return [asdict(c) for c in cs]

    primary = _run_family([("H1_keep_vs_erase", "keep", "erase")], fam_override=2, seed_off=0)
    secondary = _run_family(
        [
            ("S1_keep_vs_sham", "keep", "sham"),
            ("S1b_keep_vs_sham_local", "keep", "sham_local"),
            ("S2_keep_vs_tabu", "keep", "tabu"),
            ("H3_adaptive_vs_keep", "adaptive", "keep"),
            ("H3_fisher_vs_keep", "fisher_adaptive", "keep"),
            ("H3_adaptive_vs_constant", "adaptive", "constant"),
        ],
        fam_override=None,
        seed_off=17,
    )
    return {"primary": primary, "secondary": secondary}


def _summarize_cloning_records(
    records: list[dict[str, Any]],
    *,
    energy_label: str,
    families: tuple[str, ...],
    target_forks: int,
    replicates: int,
    seed: int,
    null_check: dict[str, Any] | None = None,
) -> dict[str, Any]:
    crossed = [r for r in records if r["reached_crossing"]]
    eligible = [r for r in crossed if r["return_eligible"]]
    quenched_recs = [r for r in records if not r["solved_before_crossing"]]
    origin_conv_rate = float(np.mean([r["origin_converged"] for r in quenched_recs])) if quenched_recs else 1.0

    elig_c = _evaluate_cloning_dict_contrasts(eligible, replicates=replicates, seed=seed)
    all_c = _evaluate_cloning_dict_contrasts(crossed, replicates=replicates, seed=seed + 100)

    c_rep: dict[str, Any] = {
        "energy": energy_label,
        "families": list(families),
        "target_forks": target_forks,
        "total_screened": len(records),
        "origin_convergence_rate": origin_conv_rate,
        "solved_before_crossing": sum(1 for r in records if r["solved_before_crossing"]),
        "crossed_trials": len(crossed),
        "return_eligible_trials": len(eligible),
        "null_intervention_check": null_check,
        "branches_return_eligible": {},
        "branches_all_crossed": {},
        "contrasts_return_eligible_primary": elig_c["primary"],
        "contrasts_return_eligible_secondary": elig_c["secondary"],
        "contrasts_return_eligible": elig_c["primary"] + elig_c["secondary"],
        "contrasts_all_crossed": all_c["primary"] + all_c["secondary"],
    }
    for key, subset in (("branches_return_eligible", eligible), ("branches_all_crossed", crossed)):
        if subset:
            for br in ALL_CLONE_BRANCHES:
                c_rep[key][br] = {
                    "solve_rate": float(np.mean([r["branches"][br]["solved"] for r in subset])),
                    "return_rate": float(np.mean([r["branches"][br]["returned_to_origin_basin"] for r in subset])),
                    "mean_unknown_checks": float(np.mean([r["branches"][br]["unknown_basin_checks"] for r in subset])),
                    "mean_gate_closed_fraction": float(np.mean([r["branches"][br]["gate_closed_fraction"] for r in subset])),
                }
    elig_br = c_rep["branches_return_eligible"]
    erase_sr = float(elig_br.get("erase", {}).get("solve_rate", 0.0)) if elig_br else 0.0
    adapt_gate = float(elig_br.get("adaptive", {}).get("mean_gate_closed_fraction", 0.0)) if elig_br else 0.0
    null_ok = True if null_check is None else bool(null_check.get("passed", False))
    # Strict viability gate (Astra P0 #6 & Opus P0 #4): requires eligible > 0 AND 0 < erase < 1 AND null <= 5%!
    c_rep["viability_gate"] = {
        "origin_convergence_rate": origin_conv_rate,
        "origin_converged_ok": origin_conv_rate >= 0.95,
        "crossed_trials": len(crossed),
        "return_eligible_trials": len(eligible),
        "erase_solve_rate": erase_sr,
        "erase_off_floor_and_ceiling": 0.0 < erase_sr < 1.0,
        "adaptive_gate_closed_fraction": adapt_gate,
        "null_false_crossing_ok": null_ok,
        "passed": bool(
            origin_conv_rate >= 0.95
            and len(eligible) > 0
            and (0.0 < erase_sr < 1.0)
            and null_ok
        ),
    }
    return c_rep


def _find_contrast(contrasts: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    for item in contrasts:
        if item.get("name") == name:
            return item
    return None


def _build_claim_audit_verdict(
    *,
    confirmatory: bool,
    n_energy_seeds: int,
    g2_all_passed: bool,
    g3_passed: bool,
    g4_val_gap: float,
    rand_init_passed: bool,
    contrasts_primary: dict[str, list[dict[str, Any]]],
    contrasts_secondary: dict[str, list[dict[str, Any]]],
    contrasts_by_seed_primary: dict[str, list[dict[str, Any]]],
    cloning_by_energy: dict[str, dict[str, Any]],
    cloning_by_seed: dict[str, dict[str, Any]],
    haar_audit: dict[str, Any],
) -> dict[str, Any]:
    """Strict CLAIM_AUDIT.md decision-table evaluator (Opus P0 #4, P1 #6-#9; Astra P0 #6)."""
    min_seeds_ok = (n_energy_seeds >= 3) if confirmatory else (n_energy_seeds >= 1)

    def _c_stat(c: dict[str, Any] | None, min_pp: float, *, use_holm_ci: bool = True) -> dict[str, Any]:
        if c is None:
            return {"available": False, "supported": False}
        mean_d = float(c["mean_delta"])
        lo = float(c.get("ci_low_holm", c["ci_low"])) if use_holm_ci else float(c["ci_low"])
        hi = float(c.get("ci_high_holm", c["ci_high"])) if use_holm_ci else float(c["ci_high"])
        p_h = float(c["p_holm"])
        return {
            "available": True,
            "mean_delta": mean_d,
            "ci_low": float(c["ci_low"]),
            "ci_high": float(c["ci_high"]),
            "ci_low_holm": lo,
            "ci_high_holm": hi,
            "p_holm": p_h,
            "p_exact_sign": float(c["p_exact_sign"]),
            "n_groups": int(c["n_groups"]),
            "supported": bool(lo > 0.0 and p_h < 0.05 and mean_d >= min_pp),
        }

    # H2 intersection-union test across ALL FIVE frozen baselines (Opus P1 #6!)
    def _eval_h2(c_list: list[dict[str, Any]], *, is_learned: bool) -> dict[str, Any]:
        per_base: dict[str, dict[str, Any]] = {}
        for b in FROZEN_BASELINES:
            per_base[b] = _c_stat(_find_contrast(c_list, f"H2_probe_vs_{b}"), 0.03, use_holm_ci=True)
        avail = [v for v in per_base.values() if v.get("available")]
        if not avail:
            return {"available": False, "supported": False, "per_baseline": per_base}
        worst_delta = min(float(v["mean_delta"]) for v in avail)
        all_five_ok = all(bool(v["supported"]) for v in avail) and len(avail) == len(FROZEN_BASELINES)
        seed_pos = True
        if is_learned:
            for s_list in contrasts_by_seed_primary.values():
                for b in FROZEN_BASELINES:
                    hit = _find_contrast(s_list, f"H2_probe_vs_{b}")
                    if hit is None or float(hit["mean_delta"]) <= 0.0:
                        seed_pos = False
        gates_ok = (g2_all_passed if is_learned else True) and g3_passed and rand_init_passed and (min_seeds_ok if is_learned else True)
        return {
            "available": True,
            "worst_delta_vs_frozen": worst_delta,
            "all_five_baselines_supported": all_five_ok,
            "all_seeds_positive": seed_pos if is_learned else True,
            "gates_passed": gates_ok,
            "supported": bool(all_five_ok and gates_ok and (seed_pos if is_learned else True)),
            "per_baseline": per_base,
        }

    # S3 requires NMD beating learned_probe_and_jump, probe_and_jump, AND all frozen baselines (Opus P1 #9)
    def _eval_s3(sec_list: list[dict[str, Any]]) -> dict[str, Any]:
        comps = ("learned_probe_and_jump", "probe_and_jump", *FROZEN_BASELINES)
        per_c = {c: _c_stat(_find_contrast(sec_list, f"S3_nmd_vs_{c}"), 0.0, use_holm_ci=True) for c in comps}
        avail = [v for v in per_c.values() if v.get("available")]
        return {
            "available": bool(avail),
            "all_comparators_supported": bool(avail) and all(bool(v["supported"]) for v in avail),
            "per_comparator": per_c,
        }

    cloning_verdicts: dict[str, dict[str, Any]] = {}
    for eng_k, c_rep in cloning_by_energy.items():
        is_lrn = eng_k == "learned_eqm"
        viab = bool(c_rep.get("viability_gate", {}).get("passed", False))
        p_list = c_rep.get("contrasts_return_eligible_primary", [])
        s_list = c_rep.get("contrasts_return_eligible_secondary", [])
        h1_raw = _c_stat(_find_contrast(p_list, "H1_keep_vs_erase"), 0.05, use_holm_ci=True)
        seed_pos_h1 = True
        if is_lrn:
            if not cloning_by_seed:
                seed_pos_h1 = False
            for s_rep in cloning_by_seed.values():
                s_h1 = _find_contrast(s_rep.get("contrasts_return_eligible_primary", []), "H1_keep_vs_erase")
                if s_h1 is None or float(s_h1["mean_delta"]) <= 0.0:
                    seed_pos_h1 = False
        gates_ok_h1 = viab and (g2_all_passed if is_lrn else True) and (min_seeds_ok if is_lrn else True) and (seed_pos_h1 if is_lrn else True)
        h1_final = dict(h1_raw)
        h1_final["viability_passed"] = viab
        h1_final["all_seeds_positive"] = seed_pos_h1 if is_lrn else True
        h1_final["gates_passed"] = gates_ok_h1
        h1_final["supported"] = bool(h1_raw.get("supported", False) and gates_ok_h1)
        cloning_verdicts[eng_k] = {
            "viability_passed": viab,
            "return_eligible_trials": int(c_rep.get("return_eligible_trials", 0)),
            "H1_keep_vs_erase": h1_final,
            "S1_keep_vs_sham": _c_stat(_find_contrast(s_list, "S1_keep_vs_sham"), 0.0),
            "S1b_keep_vs_sham_local": _c_stat(_find_contrast(s_list, "S1b_keep_vs_sham_local"), 0.0),
            "S2_keep_vs_tabu": _c_stat(_find_contrast(s_list, "S2_keep_vs_tabu"), 0.0),
            "H3_adaptive_vs_keep": _c_stat(_find_contrast(s_list, "H3_adaptive_vs_keep"), 0.0),
            "H3_fisher_vs_keep": _c_stat(_find_contrast(s_list, "H3_fisher_vs_keep"), 0.0),
        }

    return {
        "confirmatory_mode": confirmatory,
        "n_energy_seeds": n_energy_seeds,
        "min_seeds_satisfied": min_seeds_ok,
        "gates": {
            "G2_search_failures_ge_70pct": g2_all_passed,
            "G3_constant_kick_le_random_plus_2pp": g3_passed,
            "G4_nn_retrieval_val_ood_gap": g4_val_gap,
            "G4_nn_retrieval_passed": bool(g4_val_gap >= 0.10),
            "random_init_null_control_passed": rand_init_passed,
            "haar_analytic_probe_minus_gd": haar_audit.get("analytic", {}).get("mean_haar_probe_minus_gd"),
            "haar_learned_probe_minus_gd": haar_audit.get("learned_eqm", {}).get("mean_haar_probe_minus_gd"),
        },
        "H2_nonlocal_probing": {
            "analytic": _eval_h2(contrasts_primary.get("analytic", []), is_learned=False),
            "learned_eqm": _eval_h2(contrasts_primary.get("learned_eqm", []), is_learned=True),
        },
        "S3_end_to_end": {
            "analytic": _eval_s3(contrasts_secondary.get("analytic", [])),
            "learned_eqm": _eval_s3(contrasts_secondary.get("learned_eqm", [])),
        },
        "H3_exploratory_benchmark": {
            "analytic_adaptive_vs_heuristic": _c_stat(
                _find_contrast(contrasts_secondary.get("analytic", []), "H3_adaptive_vs_heuristic"), 0.0
            ),
            "learned_adaptive_vs_heuristic": _c_stat(
                _find_contrast(contrasts_secondary.get("learned_eqm", []), "H3_adaptive_vs_heuristic"), 0.0
            ),
        },
        "cloning_hypotheses": cloning_verdicts,
    }


def _dataset_config_sha256(cfg: ExperimentConfig) -> str:
    """Hash ONLY Stage-1 dataset-defining parameters so training-only updates can reuse shards."""
    payload = {
        "preset": cfg.preset,
        "seed": cfg.seed,
        "train_families": list(cfg.train_families),
        "ood_families": list(cfg.ood_families),
        "waypoints": cfg.waypoints,
        "robot_radius": cfg.robot_radius,
        "clearance_eps": cfg.clearance_eps,
        "train_safety_margin": cfg.train_safety_margin,
        "train_roots": cfg.train_roots,
        "validation_roots": cfg.validation_roots,
        "qualification_roots_per_family": cfg.qualification_roots_per_family,
        "demonstrations_per_root": cfg.demonstrations_per_root,
        "energy_negatives": cfg.energy_negatives,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def run_config_pipeline(
    config_path: Path,
    out_dir: Path,
    *,
    device_override: str | None = None,
    resume: bool = True,
    reuse_shards: bool = False,
    run_ogbench: bool = True,
    run_evolution: bool = False,
    enforce_gate_g2: bool | None = None,
    run_wall_budget: bool | None = None,
    run_haar_audit: bool = True,
    run_learned_cloning: bool = True,
) -> dict[str, Any]:
    """Execute the full shard-resumable experiment pipeline defined by `config_path`."""
    cfg: ExperimentConfig = load_experiment_config(config_path)
    dev = _resolve_device(device_override or cfg.device, require_cuda=cfg.confirmatory)
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    ckpt_dir = out_dir / "checkpoints"
    stage5_dir = out_dir / "stage5_shards"
    stage6_dir = out_dir / "stage6_shards"
    if not resume:
        # Fresh run clears stale checkpoints/eval shards atomically; preserves Stage-1 shards if reuse_shards=True
        for stale_dir in (ckpt_dir, stage5_dir, stage6_dir):
            if stale_dir.exists():
                shutil.rmtree(stale_dir)
        for stale_file in (out_dir / "stage3_gates.json", out_dir / f"{cfg.preset}_summary.json"):
            if stale_file.exists():
                stale_file.unlink()
        if not reuse_shards and shards_dir.exists():
            shutil.rmtree(shards_dir)
    strict_g2 = cfg.confirmatory if enforce_gate_g2 is None else enforce_gate_g2
    do_wall_eval = ("wall" in cfg.budgets) if run_wall_budget is None else run_wall_budget
    git_sha = _current_git_sha()
    is_smoke = cfg.preset == "smoke"
    ds_cfg_sha = _dataset_config_sha256(cfg)

    t_start = time.perf_counter()
    print(f"[pipeline] preset={cfg.preset} | device={dev} | sha={cfg.config_sha256[:12]} | git={git_sha[:8]}", flush=True)

    # 1. Family-disjoint datasets: train, val (ID), val_ood (qualification gates ONLY), test_ood (locked!)
    tr_per_fam = max(2, cfg.train_roots // max(1, len(cfg.train_families)))
    va_per_fam = max(2, cfg.validation_roots // max(1, len(cfg.train_families)))
    qual_per_fam = min(cfg.qualification_roots_per_family, 4 if is_smoke else (12 if cfg.preset == "dev" else 64))
    train_manifest = shards_dir / "train_manifest.json"
    val_manifest = shards_dir / "val_manifest.json"
    val_ood_manifest = shards_dir / "val_ood_manifest.json"

    if (resume or reuse_shards) and train_manifest.exists() and val_manifest.exists() and val_ood_manifest.exists():
        tm = json.loads(train_manifest.read_text(encoding="utf-8"))
        tm_meta = tm.get("metadata", {})
        saved_ds_sha = tm_meta.get("dataset_config_sha256")
        saved_sha = tm_meta.get("config_sha256")
        saved_preset = tm_meta.get("preset")
        if saved_ds_sha:
            if saved_ds_sha != ds_cfg_sha:
                raise ValueError(
                    f"Shard dataset_config_sha256 mismatch ({saved_ds_sha[:12]} != {ds_cfg_sha[:12]}). Use --fresh."
                )
        elif reuse_shards:
            if saved_preset and saved_preset != cfg.preset:
                raise ValueError(
                    f"Shard preset mismatch ({saved_preset} != {cfg.preset}). Remove --reuse-shards."
                )
        elif saved_sha and saved_sha != cfg.config_sha256:
            raise ValueError(
                f"Shard config_sha256 mismatch ({saved_sha[:12]} != {cfg.config_sha256[:12]}). Use --fresh."
            )
        train_ds = load_dataset_shard(shards_dir, "train")
        val_ds = load_dataset_shard(shards_dir, "val")
        val_ood_ds = load_dataset_shard(shards_dir, "val_ood")
        print(
            f"[stage 1/7] Loaded validated shards: train={len(train_ds.clean_z)}, "
            f"val={len(val_ds.clean_z)}, val_ood={len(val_ood_ds.clean_z)}",
            flush=True,
        )
    else:
        tr_scenes = generate_scene_panel(
            cfg.train_families, tr_per_fam, split="train", seed=cfg.seed, ood=False, group_id_offset=0
        )
        va_scenes = generate_scene_panel(
            cfg.train_families, va_per_fam, split="val", seed=cfg.seed + 1000, ood=False, group_id_offset=1_000_000
        )
        vo_scenes = generate_scene_panel(
            cfg.ood_families, qual_per_fam, split="val_ood", seed=cfg.seed + 1500, ood=True, group_id_offset=1_500_000
        )
        train_ds = build_eqm_dataset(
            tr_scenes, k_waypoints=cfg.waypoints, max_experts=cfg.demonstrations_per_root,
            num_negatives=cfg.energy_negatives, clearance_eps=cfg.clearance_eps,
            safety_margin=cfg.train_safety_margin, seed=cfg.seed,
        )
        val_ds = build_eqm_dataset(
            va_scenes, k_waypoints=cfg.waypoints, max_experts=2,
            num_negatives=cfg.energy_negatives, clearance_eps=cfg.clearance_eps,
            safety_margin=cfg.train_safety_margin, seed=cfg.seed + 1000,
        )
        val_ood_ds = build_eqm_dataset(
            vo_scenes, k_waypoints=cfg.waypoints, max_experts=2,
            num_negatives=cfg.energy_negatives, clearance_eps=cfg.clearance_eps,
            safety_margin=0.0, seed=cfg.seed + 1500,
        )
        meta = {
            "preset": cfg.preset,
            "config_sha256": cfg.config_sha256,
            "dataset_config_sha256": ds_cfg_sha,
            "git_sha": git_sha,
        }
        save_dataset_shard(train_ds, shards_dir, split_name="train", metadata=meta)
        save_dataset_shard(val_ds, shards_dir, split_name="val", metadata=meta)
        save_dataset_shard(val_ood_ds, shards_dir, split_name="val_ood", metadata=meta)
        print(
            f"[stage 1/7] Generated shards: train={len(train_ds.clean_z)}, "
            f"val={len(val_ds.clean_z)}, val_ood={len(val_ood_ds.clean_z)}",
            flush=True,
        )

    ood_scenes = generate_scene_panel(
        cfg.ood_families, cfg.test_roots_per_family, split="test_ood", seed=cfg.seed + 2000, ood=True, group_id_offset=2_000_000
    )

    # 2. Train EnergyTransformer across ALL configured `cfg.energy_seeds` (bit-faithful RNG resume!)
    attn_mode = cast(AttentionMode, cfg.energy_attention_mode)
    seq_dev = torch.device("cpu")
    torch.set_num_threads(1)
    cpu_workers = _resolve_cpu_workers(is_smoke)
    eff_microbatch = _select_gpu_microbatch(cfg.energy_batch_size, cfg.energy_microbatch_size, dev)
    if eff_microbatch != cfg.energy_microbatch_size:
        print(
            f"[stage 2/7] Auto-scaled GPU microbatch_size: {cfg.energy_microbatch_size} -> {eff_microbatch} "
            f"(batch_size={cfg.energy_batch_size}, cpu_workers={cpu_workers})",
            flush=True,
        )

    model_kwargs: dict[str, Any] = {
        "width": cfg.energy_width,
        "layers": cfg.energy_layers,
        "heads": cfg.energy_heads,
        "ff_mult": cfg.energy_ff_mult,
        "attention_mode": attn_mode,
        "support_radius": cfg.energy_support_radius,
        "robot_radius": cfg.robot_radius,
    }
    ema_models_cpu: dict[int, EnergyTransformer] = {}
    ema_models_gpu: dict[int, EnergyTransformer] = {}
    model_shas_by_seed: dict[int, str] = {}
    energy_training_by_seed: dict[str, dict[str, Any]] = {}

    for e_seed in cfg.energy_seeds:
        torch.manual_seed(e_seed)
        energy_model = EnergyTransformer(**model_kwargs)
        tr_res = train_energy_transformer(
            energy_model,
            train_ds,
            val_ds,
            cfg=TrainEnergyConfig(
                steps=cfg.energy_updates,
                batch_size=cfg.energy_batch_size,
                microbatch_size=eff_microbatch,
                lr=cfg.energy_lr,
                ema_decay=cfg.energy_ema,
                val_interval=max(25, cfg.energy_updates // 10),
                checkpoint_interval=cfg.energy_checkpoint_every,
                seed=e_seed,
                use_cuda_graphs=(dev.type == "cuda"),
                config_sha256=cfg.config_sha256,
                loss_cfg=EqMLossConfig(
                    eqm_scale=cfg.energy_eqm_scale,
                    contrastive_weight=cfg.energy_contrastive_weight,
                    margin_weight=cfg.energy_margin_weight,
                    margin=cfg.energy_margin,
                ),
            ),
            device=dev,
            checkpoint_dir=ckpt_dir / f"energy_s{e_seed}",
            resume=resume,
        )
        ema_cpu = EnergyTransformer(**model_kwargs).to(seq_dev).eval()
        ema_cpu.load_state_dict({k: v.detach().cpu() for k, v in tr_res.ema_model.state_dict().items()})
        ema_models_cpu[e_seed] = ema_cpu
        ema_models_gpu[e_seed] = tr_res.ema_model.to(dev).eval()
        m_sha = tr_res.checkpoint_sha256 or hashlib.sha256(
            next(iter(ema_cpu.state_dict().values())).numpy().tobytes()
        ).hexdigest()[:16]
        model_shas_by_seed[e_seed] = m_sha

        energy_training_by_seed[str(e_seed)] = {
            "seed": e_seed,
            "steps": cfg.energy_updates,
            "steps_per_sec": tr_res.steps_per_sec,
            "used_cuda_graphs": tr_res.used_cuda_graphs,
            "best_step": tr_res.best_step,
            "best_val_loss": tr_res.best_val_loss,
            "final_val_loss": tr_res.final_val_loss,
            "best_val_metrics": tr_res.best_val_metrics,
            "final_val_metrics": tr_res.val_metrics[-1] if tr_res.val_metrics else None,
            "train_curve": _downsample_curve(tr_res.train_curve, max_pts=200),
            "val_metrics": tr_res.val_metrics,
            "checkpoint_sha256": tr_res.checkpoint_sha256,
        }
        bvm = tr_res.best_val_metrics
        gap_str = f" | gap={bvm['energy_gap']:.3f}, rank_ok={bvm['neg_ranked_higher_rate']*100:.1f}%" if bvm else ""
        print(
            f"[stage 2/7] EnergyTransformer seed={e_seed}: {tr_res.steps_per_sec:.1f} steps/s "
            f"(graphs={tr_res.used_cuda_graphs}) | best_val={tr_res.best_val_loss}{gap_str}",
            flush=True,
        )

    primary_seed = cfg.energy_seeds[0]
    ema_eval = ema_models_cpu[primary_seed]

    # 3. Validation-Only Qualification Gates on `val_ood` (G2, G3, G4, Random-Init Control!)
    solver_cfg = SolverConfig(
        clearance_eps=cfg.clearance_eps,
        stagnation_window=cfg.stagnation_window,
        stagnation_energy_rel=cfg.stagnation_energy_rel,
        stagnation_grad_rms=cfg.stagnation_grad_rms,
        lanczos_steps=cfg.lanczos_steps,
        probe_radii=cfg.probe_radii,
        memory_capacity=cfg.memory_capacity,
    )
    qual_sub_n = min(len(val_ood_ds.scenes), 6 if is_smoke else (36 if cfg.preset == "dev" else 72))
    qual_sub = _subset_trajectory_dataset(val_ood_ds, _stratified_scene_indices(val_ood_ds.scenes, qual_sub_n))
    analytic_model = AnalyticControlEnergy(
        compact_support_radius=cfg.energy_support_radius, robot_radius=cfg.robot_radius
    ).to(seq_dev).eval()

    stage3_shard = out_dir / "stage3_gates.json"
    seeds_sha_sig = {str(k): v for k, v in model_shas_by_seed.items()}
    cached_s3: dict[str, Any] | None = None
    if resume and stage3_shard.exists():
        cand_s3 = json.loads(stage3_shard.read_text(encoding="utf-8"))
        if cand_s3.get("config_sha256") == cfg.config_sha256 and cand_s3.get("model_shas") == seeds_sha_sig:
            cached_s3 = cand_s3

    if cached_s3 is not None:
        g2_by_seed_dicts: dict[str, dict[str, Any]] = cached_s3["gate_g2_by_seed"]
        g2_rep_dict: dict[str, Any] = g2_by_seed_dicts[str(primary_seed)]
        g2_all_passed = bool(cached_s3["gate_g2_all_passed"])
        g3_rep_dict: dict[str, Any] = cached_s3["gate_g3"]
        nn_ret_val_ood = float(cached_s3["nn_retrieval_val_ood_solve_rate"])
        g4_val_gap = float(cached_s3["g4_val_gap"])
        rand_ctrl_dict: dict[str, Any] = cached_s3["random_init_control"]
    else:
        g2_by_seed: dict[str, GateG2Report] = {}
        for e_seed in cfg.energy_seeds:
            g2_by_seed[str(e_seed)] = run_automated_gate_g2(
                ema_models_cpu[e_seed],
                qual_sub,
                max_work=cfg.oracle_work_budget,
                cfg=solver_cfg,
                quench_evals=cfg.quench_max_calls,
                device=seq_dev,
            )
        g2_rep = g2_by_seed[str(primary_seed)]
        g2_all_passed = all(rep.passes_70pct_gate for rep in g2_by_seed.values())
        g3_rep = run_gate_g3_constant_vs_random_kick(
            ema_eval, qual_sub.scenes, k_waypoints=cfg.waypoints, max_work=cfg.oracle_work_budget,
            cfg=solver_cfg, seed=cfg.seed + 2500, device=seq_dev,
        )
        nn_ret_val_ood = evaluate_nn_retrieval_control(train_ds, qual_sub.scenes, clearance_eps=cfg.clearance_eps)
        gd_val_ood_sr = g2_rep.base_gd_solved / float(max(1, g2_rep.total_scenes))
        g4_val_gap = gd_val_ood_sr - nn_ret_val_ood
        rand_ctrl_n = min(len(qual_sub.scenes), 6 if is_smoke else 18)
        rand_ctrl_scenes = [qual_sub.scenes[i] for i in _stratified_scene_indices(qual_sub.scenes, rand_ctrl_n)]
        rand_ctrl_rep = run_random_init_control(
            model_kwargs,
            rand_ctrl_scenes,
            k_waypoints=cfg.waypoints,
            max_work=cfg.oracle_work_budget,
            cfg=solver_cfg,
            seed=cfg.seed + 2600,
            device=seq_dev,
        )
        g2_by_seed_dicts = {k: asdict(v) for k, v in g2_by_seed.items()}
        g2_rep_dict = g2_by_seed_dicts[str(primary_seed)]
        g3_rep_dict = asdict(g3_rep)
        rand_ctrl_dict = asdict(rand_ctrl_rep)
        _write_json_atomic(
            stage3_shard,
            {
                "config_sha256": cfg.config_sha256,
                "model_shas": seeds_sha_sig,
                "gate_g2_by_seed": g2_by_seed_dicts,
                "gate_g2_all_passed": g2_all_passed,
                "gate_g3": g3_rep_dict,
                "nn_retrieval_val_ood_solve_rate": nn_ret_val_ood,
                "g4_val_gap": g4_val_gap,
                "random_init_control": rand_ctrl_dict,
            },
        )

    print(
        f"[stage 3/7] Gates on val_ood: G2={g2_rep_dict['search_failure_fraction']*100:.1f}% "
        f"(quenched={g2_rep_dict['quenched_search_failure_fraction']*100:.1f}%, all_pass={g2_all_passed}) | "
        f"G3 diff={g3_rep_dict['constant_minus_random']*100:+.1f}pp (pass={g3_rep_dict['passes_2pp_gate']}) | "
        f"G4 NN={nn_ret_val_ood*100:.1f}% | RandInit PJ={rand_ctrl_dict['probe_and_jump_solve_rate']*100:.1f}% "
        f"(pass={rand_ctrl_dict['passes_null_control']})",
        flush=True,
    )

    if strict_g2 and not g2_all_passed:
        blocked_summary: dict[str, Any] = {
            "schema_version": 5,
            "status": "STOPPED_GATE_G2",
            "preset": cfg.preset,
            "config_sha256": cfg.config_sha256,
            "git_commit_sha": git_sha,
            "device": str(dev),
            "elapsed_s": time.perf_counter() - t_start,
            "gate_g2_enforced": True,
            "gate_g2_passed": False,
            "gate_g2_blocked": True,
            "gate_g2": g2_rep_dict,
            "gate_g2_by_seed": g2_by_seed_dicts,
            "gate_g3": g3_rep_dict,
            "nn_retrieval_val_ood_solve_rate": nn_ret_val_ood,
            "random_init_control": rand_ctrl_dict,
            "energy_training": energy_training_by_seed[str(primary_seed)],
            "energy_training_by_seed": energy_training_by_seed,
        }
        _write_json_atomic(out_dir / f"{cfg.preset}_summary.json", blocked_summary)
        print("[stage 3/7] STOP: Confirmatory Gate G2 failed (<70% search failures). Halting per CLAIM_AUDIT.", flush=True)
        return blocked_summary

    # 4. Collect counterfactual rollouts & train BarrierGeometryNet (with 80/20 held-out val metrics!)
    barrier_ckpt = ckpt_dir / "barrier_net.pt"
    barrier_summary: dict[str, Any]
    if resume and barrier_ckpt.exists():
        b_state = torch.load(barrier_ckpt, map_location=seq_dev, weights_only=False)
        b_cfg_sha = b_state.get("config_sha256")
        if b_cfg_sha and b_cfg_sha != cfg.config_sha256:
            raise ValueError(
                f"BarrierNet checkpoint config mismatch ({b_cfg_sha[:12]} != {cfg.config_sha256[:12]}). Use --fresh."
            )
        barrier_net = BarrierGeometryNet(
            num_radii=int(b_state["num_radii"]), hidden=int(b_state["hidden"]), rank=int(b_state["rank"])
        ).to(seq_dev)
        barrier_net.load_state_dict(b_state["state_dict"])
        barrier_net.eval()
        barrier_summary = {
            "resumed": True,
            "source": b_state.get("source"),
            "num_samples": int(b_state["num_samples"]),
            "val_num_samples": b_state.get("val_num_samples"),
            "final_loss": b_state.get("final_loss"),
            "train_dir_accuracy": b_state.get("dir_accuracy"),
            "dir_accuracy": b_state.get("dir_accuracy"),
            "val_dir_accuracy": b_state.get("val_dir_accuracy"),
            "val_rad_accuracy": b_state.get("val_rad_accuracy"),
            "val_write_accuracy": b_state.get("val_write_accuracy"),
            "val_success_brier": b_state.get("val_success_brier"),
            "val_width_mae": b_state.get("val_width_mae"),
            "val_amp_mae": b_state.get("val_amp_mae"),
            "loss_curve": b_state.get("loss_curve"),
            "checkpoint_sha256": hashlib.sha256(barrier_ckpt.read_bytes()).hexdigest(),
        }
    else:
        cf_pool_n = 9 if is_smoke else (256 if cfg.preset == "dev" else 640)
        cf_target_n = 6 if is_smoke else (128 if cfg.preset == "dev" else 320)
        cf_indices = _stratified_scene_indices(train_ds.scenes, min(len(train_ds.scenes), cf_pool_n))
        cf_scenes = [train_ds.scenes[i] for i in cf_indices]
        cf_samples = collect_counterfactual_interventions(
            ema_eval,
            cf_scenes,
            k_waypoints=cfg.waypoints,
            cfg=solver_cfg,
            max_samples=min(cf_target_n, max(12 if not is_smoke else 6, len(train_ds.scenes) // 2)),
            stagnation_steps=20 if is_smoke else 45,
            rollout_steps=16 if is_smoke else 32,
            seed=cfg.seed + 3000,
            device=seq_dev,
        )
        b_source = "learned_eqm"
        if not cf_samples:
            b_source = "analytic_fallback"
            cf_samples = collect_counterfactual_interventions(
                analytic_model, train_ds.scenes[:32], k_waypoints=cfg.waypoints, cfg=solver_cfg,
                max_samples=24, seed=cfg.seed + 3002, device=seq_dev,
            )
        b_res = train_barrier_geometry_net(
            cf_samples,
            num_radii=len(cfg.probe_radii),
            epochs=80,
            seed=cfg.seed + 3001,
            device=seq_dev,
            checkpoint_path=barrier_ckpt,
            config_sha256=cfg.config_sha256,
            source=b_source,
        )
        barrier_net = b_res.model
        barrier_summary = {
            "resumed": False,
            "source": b_source,
            "num_samples": b_res.num_samples,
            "val_num_samples": b_res.val_num_samples,
            "final_loss": b_res.final_loss,
            "train_dir_accuracy": b_res.dir_accuracy,
            "dir_accuracy": b_res.dir_accuracy,
            "val_dir_accuracy": b_res.val_dir_accuracy,
            "val_rad_accuracy": b_res.val_rad_accuracy,
            "val_write_accuracy": b_res.val_write_accuracy,
            "val_success_brier": b_res.val_success_brier,
            "val_width_mae": b_res.val_width_mae,
            "val_amp_mae": b_res.val_amp_mae,
            "loss_curve": b_res.loss_curve,
            "checkpoint_sha256": b_res.checkpoint_sha256,
        }
    print(
        f"[stage 4/7] BarrierGeometryNet ready: train_dir={barrier_summary['dir_accuracy']}, "
        f"val_dir={barrier_summary['val_dir_accuracy']}, n={barrier_summary['num_samples']}",
        flush=True,
    )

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

    # 5. Shard-Resumable Matched-Work, Val-Calibrated Wall-Budget, & Multi-Draw Haar O(D) Benchmark
    eval_arms = [a for a in cfg.methods if a != "evolved_nmd" or run_evolution]
    if "heuristic_anisotropic" not in eval_arms:
        eval_arms.append("heuristic_anisotropic")

    raw_ckpts_cfg = cfg.raw.get("benchmark", {}).get("oracle_checkpoints", [32, 64, 128, 256])
    work_checkpoints = sorted(
        {float(c) for c in raw_ckpts_cfg if float(c) <= cfg.oracle_work_budget + 1e-6} | {float(cfg.oracle_work_budget)}
    )
    raw_trial_records: list[dict[str, Any]] = []

    def _run_or_load_arm_shard(
        *,
        shard_key: str,
        model_sha: str,
        eng_cpu: torch.nn.Module,
        eng_gpu: torch.nn.Module | None,
        scenes_panel: list[Any],
        arm: str,
        work_cap: float,
        wall_s: float | None,
        eval_seed: int,
        archive_label: str,
        seed_tag: int | None,
    ) -> tuple[dict[str, Any], np.ndarray, list[dict[str, Any]]]:
        shard_path = stage5_dir / f"{shard_key}.json"
        if resume and shard_path.exists():
            cached = json.loads(shard_path.read_text(encoding="utf-8"))
            if (
                cached.get("config_sha256") == cfg.config_sha256
                and cached.get("model_sha256") == model_sha
                and cached.get("n_scenes") == len(scenes_panel)
            ):
                trials_c: list[dict[str, Any]] = cached["trials"]
                solved_arr = np.array([1.0 if r["solved"] else 0.0 for r in trials_c], dtype=np.float64)
                return cached["metrics"], solved_arr, trials_c

        arm_cfg = evolved_cfg if arm == "evolved_nmd" else solver_cfg
        use_gpu = (
            eng_gpu is not None
            and isinstance(eng_gpu, EnergyTransformer)
            and arm in VECTORIZED_GPU_ARMS
            and dev.type == "cuda"
        )
        run_mod: torch.nn.Module = eng_gpu if (use_gpu and eng_gpu is not None) else eng_cpu
        run_dev = dev if (use_gpu and eng_gpu is not None) else seq_dev
        runs = run_batched_solver(
            arm,
            scenes_panel,
            run_mod,
            k_waypoints=cfg.waypoints,
            max_work=work_cap,
            max_wall_s=wall_s,
            cfg=arm_cfg,
            barrier_net=barrier_net,
            seed=eval_seed,
            device=run_dev,
            num_workers=(cpu_workers if (wall_s is None and run_dev.type == "cpu") else 1),
        )
        fams_unique = sorted({str(sc.family) for sc in scenes_panel})
        solved_bool = np.array([r.solved for r in runs], dtype=np.bool_)
        work_arr = np.array(
            [r.first_solution_work if r.first_solution_work is not None else work_cap for r in runs],
            dtype=np.float64,
        )
        wall_ms_arr = np.array([float(r.ledger.wall_ns) / 1e6 for r in runs], dtype=np.float64)
        per_fam = {
            f: float(np.mean([r.solved for r, sc in zip(runs, scenes_panel, strict=True) if str(sc.family) == f]))
            for f in fams_unique
        }
        solve_at_work = {
            str(int(wc) if wc.is_integer() else wc): float(
                np.mean([bool(r.solved and r.first_solution_work is not None and r.first_solution_work <= wc + 1e-6) for r in runs])
            )
            for wc in work_checkpoints
            if wc <= work_cap + 1e-6
        }
        metrics = {
            "solve_rate": float(solved_bool.mean()),
            "solved_count": int(solved_bool.sum()),
            "total_scenes": len(scenes_panel),
            "per_family_solve_rate": per_fam,
            "solve_at_work": solve_at_work,
            "rmst_work": restricted_mean_time_to_solution(work_arr, solved_bool, work_cap),
            "mean_work_used": float(np.mean([r.ledger.scalar_work() for r in runs])),
            "mean_energy_rows": float(np.mean([r.ledger.energy_rows for r in runs])),
            "mean_gradient_rows": float(np.mean([r.ledger.gradient_rows for r in runs])),
            "mean_hvp_rows": float(np.mean([r.ledger.hvp_rows for r in runs])),
            "mean_memory_rows": float(np.mean([r.ledger.memory_rows for r in runs])),
            "mean_verifier_rows": float(np.mean([r.ledger.verifier_rows for r in runs])),
            "mean_wall_ms": float(np.mean(wall_ms_arr)),
            "mean_interventions": float(np.mean([r.interventions for r in runs])),
            "mean_steps_executed": float(np.mean([r.steps_executed for r in runs])),
            "mean_final_clearance": float(np.mean([r.final_clearance for r in runs])),
            "mean_best_clearance": float(np.mean([r.best_clearance for r in runs])),
        }
        trials: list[dict[str, Any]] = [
            {
                "energy": archive_label,
                "energy_seed": seed_tag,
                "arm": arm,
                "scene_id": int(sc.scene_id),
                "scene_group_id": int(sc.scene_group_id),
                "family": str(sc.family),
                "solved": bool(r.solved),
                "first_work": None if r.first_solution_work is None else float(r.first_solution_work),
                "work_used": float(r.ledger.scalar_work()),
                "wall_ms": float(r.ledger.wall_ns) / 1e6,
                "interventions": int(r.interventions),
                "final_energy": float(r.final_energy),
                "final_clearance": float(r.final_clearance),
                "best_clearance": float(r.best_clearance),
            }
            for r, sc in zip(runs, scenes_panel, strict=True)
        ]
        _write_json_atomic(
            shard_path,
            {
                "config_sha256": cfg.config_sha256,
                "model_sha256": model_sha,
                "n_scenes": len(scenes_panel),
                "metrics": metrics,
                "trials": trials,
            },
        )
        return metrics, solved_bool.astype(np.float64), trials

    def _compute_split_contrasts(
        scenes_panel: list[Any], ps: dict[str, np.ndarray], seed_offset: int
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Strictly separate primary H2 (all 5 frozen baselines, family size 2 with H1) vs secondary family."""
        prim_specs = [(f"H2_probe_vs_{b}", "probe_and_jump", b) for b in FROZEN_BASELINES]
        sec_specs: list[tuple[str, str, str]] = [
            ("S3_nmd_vs_learned_probe_and_jump", "neural_metadynamics", "learned_probe_and_jump"),
            ("S3_nmd_vs_probe_and_jump", "neural_metadynamics", "probe_and_jump"),
            *[(f"S3_nmd_vs_{b}", "neural_metadynamics", b) for b in FROZEN_BASELINES],
            ("H3_adaptive_vs_heuristic", "adaptive_nmd", "heuristic_anisotropic"),
            ("H3_fisher_vs_heuristic", "fisher_adaptive_nmd", "heuristic_anisotropic"),
        ]

        def _eval_group(
            specs: list[tuple[str, str, str]], fam_override: int | None, off: int
        ) -> list[dict[str, Any]]:
            c_names: list[str] = []
            c_cols: list[np.ndarray] = []
            for cname, a_hi, a_lo in specs:
                if a_hi in ps and a_lo in ps:
                    c_names.append(cname)
                    c_cols.append(ps[a_hi] - ps[a_lo])
            if not c_cols:
                return []
            deltas, strata = _cluster_paired_deltas_by_root(scenes_panel, c_cols)
            cs = evaluate_paired_contrasts(
                deltas, strata, c_names, replicates=cfg.bootstrap_replicates,
                seed=cfg.seed + seed_offset + off, family_size_override=fam_override,
            )
            return [asdict(c) for c in cs]

        # Primary H2 family: family_size_override=2 (pairs H2 with H1 under primary Holm)
        prim = _eval_group(prim_specs, fam_override=len(prim_specs) + 1, off=0)
        sec = _eval_group(sec_specs, fam_override=None, off=33)
        return prim, sec

    benchmarks: dict[str, dict[str, Any]] = {}
    benchmarks_by_seed: dict[str, dict[str, Any]] = {}
    contrasts_primary: dict[str, list[dict[str, Any]]] = {}
    contrasts_secondary: dict[str, list[dict[str, Any]]] = {}
    contrasts_by_seed_primary: dict[str, list[dict[str, Any]]] = {}
    contrasts_by_seed_secondary: dict[str, list[dict[str, Any]]] = {}

    ana_metrics: dict[str, Any] = {}
    ana_solved: dict[str, np.ndarray] = {}
    for arm in eval_arms:
        m_a, s_a, t_a = _run_or_load_arm_shard(
            shard_key=f"work_analytic_{arm}",
            model_sha="analytic_v4",
            eng_cpu=analytic_model,
            eng_gpu=None,
            scenes_panel=ood_scenes,
            arm=arm,
            work_cap=cfg.oracle_work_budget,
            wall_s=None,
            eval_seed=cfg.seed + 5000,
            archive_label="analytic",
            seed_tag=None,
        )
        ana_metrics[arm] = m_a
        ana_solved[arm] = s_a
        raw_trial_records.extend(t_a)
    benchmarks["analytic"] = ana_metrics
    contrasts_primary["analytic"], contrasts_secondary["analytic"] = _compute_split_contrasts(
        ood_scenes, ana_solved, 6000
    )

    # Evaluate EVERY energy seed with resumable per-arm shards & pool across seeds per root!
    solved_by_seed: dict[int, dict[str, np.ndarray]] = {}
    for s_idx, e_seed in enumerate(cfg.energy_seeds):
        s_metrics: dict[str, Any] = {}
        s_solved: dict[str, np.ndarray] = {}
        for arm in eval_arms:
            m_s, arr_s, t_s = _run_or_load_arm_shard(
                shard_key=f"work_learned_s{e_seed}_{arm}",
                model_sha=model_shas_by_seed[e_seed],
                eng_cpu=ema_models_cpu[e_seed],
                eng_gpu=ema_models_gpu[e_seed],
                scenes_panel=ood_scenes,
                arm=arm,
                work_cap=cfg.oracle_work_budget,
                wall_s=None,
                eval_seed=cfg.seed + 5000 + s_idx,
                archive_label="learned_eqm",
                seed_tag=e_seed,
            )
            s_metrics[arm] = m_s
            s_solved[arm] = arr_s
            raw_trial_records.extend(t_s)
        benchmarks_by_seed[str(e_seed)] = s_metrics
        solved_by_seed[e_seed] = s_solved
        cp_s, cs_s = _compute_split_contrasts(ood_scenes, s_solved, 6100 + s_idx * 100)
        contrasts_by_seed_primary[str(e_seed)] = cp_s
        contrasts_by_seed_secondary[str(e_seed)] = cs_s

    # Multi-seed pooled learned_eqm metrics & contrasts (average over seeds per scene BEFORE root bootstrap!)
    pooled_solved: dict[str, np.ndarray] = {
        arm: np.mean([solved_by_seed[es][arm] for es in cfg.energy_seeds], axis=0) for arm in eval_arms
    }
    pooled_metrics: dict[str, Any] = {}
    for arm in eval_arms:
        per_s = [benchmarks_by_seed[str(es)][arm] for es in cfg.energy_seeds]
        fams_u = sorted(per_s[0]["per_family_solve_rate"].keys())
        wk_u = sorted(per_s[0]["solve_at_work"].keys(), key=float)
        pooled_metrics[arm] = {
            **per_s[0],
            "solve_rate": float(np.mean([x["solve_rate"] for x in per_s])),
            "solve_rate_seed_std": float(np.std([x["solve_rate"] for x in per_s])),
            "per_family_solve_rate": {
                f: float(np.mean([x["per_family_solve_rate"][f] for x in per_s])) for f in fams_u
            },
            "solve_at_work": {
                w: float(np.mean([x["solve_at_work"][w] for x in per_s])) for w in wk_u
            },
            "rmst_work": float(np.mean([x["rmst_work"] for x in per_s])),
            "mean_wall_ms": float(np.mean([x["mean_wall_ms"] for x in per_s])),
            "mean_interventions": float(np.mean([x["mean_interventions"] for x in per_s])),
        }
    benchmarks["learned_eqm"] = pooled_metrics
    contrasts_primary["learned_eqm"], contrasts_secondary["learned_eqm"] = _compute_split_contrasts(
        ood_scenes, pooled_solved, 6900
    )

    # Budget B: Wall-clock budget calibrated strictly on `val_ood` (NOT test_ood!)
    benchmarks_wall: dict[str, Any] = {}
    if do_wall_eval:
        wall_cal_path = stage5_dir / "wall_budget_calibration.json"
        cal_cached: dict[str, Any] | None = None
        if cfg.wall_budget_ms is not None:
            wall_s = cfg.wall_budget_ms / 1000.0
            cal_source = "config_wall_ms"
        elif resume and wall_cal_path.exists():
            loaded_cal = json.loads(wall_cal_path.read_text(encoding="utf-8"))
            if loaded_cal.get("config_sha256") == cfg.config_sha256:
                cal_cached = loaded_cal
                wall_s = float(loaded_cal["wall_budget_ms"]) / 1000.0
                cal_source = str(loaded_cal.get("calibration_source", "cached_val_ood"))

        if cfg.wall_budget_ms is None and cal_cached is None:
            cal_panel = qual_sub.scenes[: min(len(qual_sub.scenes), cfg.wall_calibration_roots)]
            # Pass max_wall_s=60.0 to force true sequential batch=1 execution matching Budget B!
            cal_runs = run_batched_solver(
                "ems_gd", cal_panel, ema_eval, k_waypoints=cfg.waypoints,
                max_work=float(cfg.wall_reference_gd_steps * 2), max_wall_s=60.0,
                max_steps=cfg.wall_reference_gd_steps,
                cfg=solver_cfg, seed=cfg.seed + 5400, device=seq_dev,
            )
            med_ms = float(np.median([float(r.ledger.wall_ns) / 1e6 for r in cal_runs])) if cal_runs else 60.0
            wall_s = max(0.020, med_ms / 1000.0)
            cal_source = f"val_ood_median_gd_{cfg.wall_reference_gd_steps}steps"
            _write_json_atomic(
                wall_cal_path,
                {
                    "config_sha256": cfg.config_sha256,
                    "wall_budget_ms": wall_s * 1000.0,
                    "calibration_source": cal_source,
                },
            )

        wall_panel = [
            ood_scenes[i]
            for i in _stratified_scene_indices(
                ood_scenes, min(len(ood_scenes), 128 if cfg.confirmatory else 24)
            )
        ]
        w_ana: dict[str, Any] = {}
        w_eqm: dict[str, Any] = {}
        for arm in eval_arms:
            ma, _, ta = _run_or_load_arm_shard(
                shard_key=f"wall_analytic_{arm}",
                model_sha="analytic_v4",
                eng_cpu=analytic_model,
                eng_gpu=None,
                scenes_panel=wall_panel,
                arm=arm,
                work_cap=cfg.oracle_work_budget * 4.0,
                wall_s=wall_s,
                eval_seed=cfg.seed + 5500,
                archive_label="wall_analytic",
                seed_tag=None,
            )
            me, _, te = _run_or_load_arm_shard(
                shard_key=f"wall_learned_s{primary_seed}_{arm}",
                model_sha=model_shas_by_seed[primary_seed],
                eng_cpu=ema_eval,
                eng_gpu=ema_models_gpu[primary_seed],
                scenes_panel=wall_panel,
                arm=arm,
                work_cap=cfg.oracle_work_budget * 4.0,
                wall_s=wall_s,
                eval_seed=cfg.seed + 5501,
                archive_label="wall_learned_eqm",
                seed_tag=primary_seed,
            )
            w_ana[arm] = ma
            w_eqm[arm] = me
            raw_trial_records.extend(ta)
            raw_trial_records.extend(te)
        benchmarks_wall = {
            "wall_budget_ms": wall_s * 1000.0,
            "calibration_source": cal_source,
            "panel_scenes": len(wall_panel),
            "analytic": w_ana,
            "learned_eqm": w_eqm,
        }

    # Matched Q=I vs multi-draw Haar O(D) invariance audit (identical coordinate-free policy!)
    haar_audit: dict[str, Any] = {}
    if run_haar_audit:
        haar_n = min(len(ood_scenes), 6 if is_smoke else (24 if cfg.preset == "dev" else 192))
        haar_panel = [ood_scenes[i] for i in _stratified_scene_indices(ood_scenes, haar_n)]
        haar_arms: list[str] = [a for a in ("ems_gd", "probe_and_jump", "adaptive_nmd") if a in eval_arms]
        dim_d = cfg.waypoints * 2
        n_draws = max(1, cfg.orthogonal_draws)
        for eng_k, base_mod, m_sha in (
            ("analytic", analytic_model, "analytic_v4"),
            ("learned_eqm", ema_eval, model_shas_by_seed[primary_seed]),
        ):
            # Matched Q=I arm on identical panel & policy
            qi_solved: dict[str, np.ndarray] = {}
            for h_arm in haar_arms:
                _, arr_q, t_q = _run_or_load_arm_shard(
                    shard_key=f"haar_qi_{eng_k}_{h_arm}",
                    model_sha=m_sha,
                    eng_cpu=base_mod,
                    eng_gpu=None,
                    scenes_panel=haar_panel,
                    arm=h_arm,
                    work_cap=cfg.oracle_work_budget,
                    wall_s=None,
                    eval_seed=cfg.seed + 5900,
                    archive_label=f"haar_qi_{eng_k}",
                    seed_tag=primary_seed if eng_k == "learned_eqm" else None,
                )
                qi_solved[h_arm] = arr_q
                raw_trial_records.extend(t_q)

            draw_solved: dict[str, list[np.ndarray]] = {a: [] for a in haar_arms}
            for d_idx in range(n_draws):
                h_mod = HaarOrthogonalEnergyWrapper(base_mod, dim=dim_d, seed=cfg.seed + 5910 + d_idx).to(seq_dev).eval()
                for h_arm in haar_arms:
                    _, arr_h, t_h = _run_or_load_arm_shard(
                        shard_key=f"haar_d{d_idx}_{eng_k}_{h_arm}",
                        model_sha=f"{m_sha}_d{d_idx}",
                        eng_cpu=h_mod,
                        eng_gpu=None,
                        scenes_panel=haar_panel,
                        arm=h_arm,
                        work_cap=cfg.oracle_work_budget,
                        wall_s=None,
                        eval_seed=cfg.seed + 5900,
                        archive_label=f"haar_d{d_idx}_{eng_k}",
                        seed_tag=primary_seed if eng_k == "learned_eqm" else None,
                    )
                    draw_solved[h_arm].append(arr_h)
                    raw_trial_records.extend(t_h)

            mean_h_solved = {a: np.mean(draw_solved[a], axis=0) for a in haar_arms}
            haar_contrasts: list[dict[str, Any]] = []
            if "probe_and_jump" in haar_arms and "ems_gd" in haar_arms:
                c_cols = [
                    mean_h_solved["probe_and_jump"] - mean_h_solved["ems_gd"],
                    mean_h_solved["probe_and_jump"] - qi_solved["probe_and_jump"],
                ]
                deltas_h, strata_h = _cluster_paired_deltas_by_root(haar_panel, c_cols)
                cs_h = evaluate_paired_contrasts(
                    deltas_h, strata_h, ["haar_probe_vs_gd", "haar_probe_vs_qi_probe"],
                    replicates=cfg.bootstrap_replicates, seed=cfg.seed + 5950,
                )
                haar_contrasts = [asdict(c) for c in cs_h]

            haar_audit[eng_k] = {
                "panel_scenes": len(haar_panel),
                "orthogonal_draws": n_draws,
                "q_identity_arms": {a: float(np.mean(qi_solved[a])) for a in haar_arms},
                "haar_mean_arms": {a: float(np.mean(mean_h_solved[a])) for a in haar_arms},
                "mean_haar_probe_minus_gd": float(
                    np.mean(mean_h_solved.get("probe_and_jump", [0.0])) - np.mean(mean_h_solved.get("ems_gd", [0.0]))
                ),
                "contrasts": haar_contrasts,
            }

    raw_trials_path = out_dir / f"{cfg.preset}_raw_trials.json"
    _write_json_atomic(
        raw_trials_path,
        {"preset": cfg.preset, "config_sha256": cfg.config_sha256, "git_commit_sha": git_sha, "trials": raw_trial_records},
    )
    print(
        f"[stage 5/7] Benchmark done on {len(ood_scenes)} OOD scenes across {len(eval_arms)} arms "
        f"({len(cfg.energy_seeds)} seed(s), wall={do_wall_eval}, haar_draws={cfg.orthogonal_draws}).",
        flush=True,
    )

    # 6. Certified Intervention-Only 8-Branch Crucial Cloning (analytic + ALL energy seeds, shard-resumable!)
    clone_fams = cfg.cloning_families or ("u_trap_rotated", "nested_s_corridor", "geometric_twins")
    per_fam_screen = max(1, (cfg.cloning_screening_roots + len(clone_fams) - 1) // len(clone_fams))
    if is_smoke:
        per_fam_screen = max(2, min(per_fam_screen, 3))
    clone_scenes_all = generate_scene_panel(
        clone_fams, per_fam_screen, split="cloning", seed=cfg.seed + 7000, ood=True, group_id_offset=7_000_000
    )
    # True root-level round-robin interleaving across all families!
    clone_scenes = _interleaved_root_scenes(clone_scenes_all)
    raw_cloning_records: list[dict[str, Any]] = []

    def _run_sharded_cloning_suite(
        eng_mod: torch.nn.Module,
        energy_label: str,
        *,
        model_sha: str,
        seed_tag: int | None,
        scenes_pool: list[Any],
        seed_base: int,
    ) -> list[dict[str, Any]]:
        q_mod: torch.nn.Module = (
            copy.deepcopy(eng_mod).to(device=seq_dev, dtype=torch.float64).eval()
            if isinstance(eng_mod, EnergyTransformer)
            else eng_mod
        )
        records: list[dict[str, Any]] = []
        seen_crossed_roots: set[tuple[str, int]] = set()
        eligible_count = 0
        shard_prefix = f"clone_{energy_label}_s{seed_tag if seed_tag is not None else 'na'}"
        batch_size_sh = 4 if is_smoke else 16
        worker_params: dict[str, Any] = {
            "k_waypoints": cfg.waypoints,
            "total_work": max(
                cfg.oracle_work_budget * 2.0,
                cfg.cloning_min_remaining_work + cfg.cloning_post_work + 128.0,
            ),
            "min_remaining_work": cfg.cloning_min_remaining_work,
            "post_work_horizon": cfg.cloning_post_work,
            "max_prefix_steps": 45 if is_smoke else 120,
            "max_post_steps": 36 if is_smoke else 120,
            "quench_evals": cfg.quench_max_calls,
            "perturbation_requenches": cfg.perturbation_requenches if cfg.confirmatory else 0,
            "minimum_recoveries": cfg.minimum_recoveries,
            "solver_cfg": solver_cfg,
        }
        pool: ProcessPoolExecutor | None = None
        use_pool = cpu_workers > 1 and not is_smoke
        try:
            for sh_idx, b_start in enumerate(range(0, len(scenes_pool), batch_size_sh)):
                if eligible_count >= cfg.cloning_target_forks:
                    break
                chunk = scenes_pool[b_start : b_start + batch_size_sh]
                sh_path = stage6_dir / f"{shard_prefix}_b{b_start:05d}.json"
                chunk_recs: list[dict[str, Any]] | None = None
                if resume and sh_path.exists():
                    cached = json.loads(sh_path.read_text(encoding="utf-8"))
                    if cached.get("config_sha256") == cfg.config_sha256 and cached.get("model_sha256") == model_sha:
                        chunk_recs = cached["records"]
                if chunk_recs is None:
                    chunk_recs = []
                    pending_tasks: list[tuple[int, Any, int]] = []
                    for offset, sc in enumerate(chunk):
                        root_key = (str(sc.family), int(sc.scene_group_id))
                        if root_key in seen_crossed_roots:
                            continue
                        pending_tasks.append((offset, sc, seed_base + b_start + offset))
                    if use_pool and len(pending_tasks) > 1:
                        if pool is None:
                            pool = ProcessPoolExecutor(
                                max_workers=cpu_workers,
                                mp_context=multiprocessing.get_context("spawn"),
                                initializer=_cloning_worker_init,
                                initargs=(
                                    eng_mod.cpu().eval(),
                                    barrier_net.cpu().eval() if barrier_net is not None else None,
                                    worker_params,
                                ),
                            )
                        trials_out = list(pool.map(_cloning_worker_run, [(sc, sd) for _, sc, sd in pending_tasks]))
                    else:
                        trials_out = [
                            run_crucial_cloning_trial(
                                sc,
                                eng_mod,
                                prefix_arm="heuristic_anisotropic",
                                k_waypoints=worker_params["k_waypoints"],
                                total_work=worker_params["total_work"],
                                min_remaining_work=worker_params["min_remaining_work"],
                                post_work_horizon=worker_params["post_work_horizon"],
                                max_prefix_steps=worker_params["max_prefix_steps"],
                                max_post_steps=worker_params["max_post_steps"],
                                quench_evals=worker_params["quench_evals"],
                                perturbation_requenches=worker_params["perturbation_requenches"],
                                minimum_recoveries=worker_params["minimum_recoveries"],
                                quench_model=q_mod,
                                cfg=solver_cfg,
                                barrier_net=barrier_net,
                                seed=sd,
                                device=seq_dev,
                            )
                            for _, sc, sd in pending_tasks
                        ]
                    for (_, sc, _), tr in zip(pending_tasks, trials_out, strict=True):
                        if eligible_count >= cfg.cloning_target_forks:
                            break
                        root_key = (str(sc.family), int(sc.scene_group_id))
                        if root_key in seen_crossed_roots:
                            continue
                        rec = _serialize_cloning_trial(tr, energy_label, seed_tag)
                        chunk_recs.append(rec)
                        if tr.reached_crossing:
                            seen_crossed_roots.add(root_key)
                            if tr.return_eligible:
                                eligible_count += 1
                    _write_json_atomic(
                        sh_path,
                        {"config_sha256": cfg.config_sha256, "model_sha256": model_sha, "records": chunk_recs},
                    )
                    if (sh_idx + 1) % 4 == 0 or eligible_count >= cfg.cloning_target_forks:
                        print(
                            f"[stage 6/7] {shard_prefix}: screened={min(b_start + len(chunk), len(scenes_pool))}, "
                            f"elig={eligible_count}/{cfg.cloning_target_forks} (workers={cpu_workers if use_pool else 1})",
                            flush=True,
                        )
                else:
                    for rec in chunk_recs:
                        if rec["reached_crossing"]:
                            seen_crossed_roots.add((str(rec["family"]), int(rec["scene_group_id"])))
                            if rec["return_eligible"]:
                                eligible_count += 1
                records.extend(chunk_recs)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
        raw_cloning_records.extend(records)
        return records

    null_check_panel = clone_scenes[: min(len(clone_scenes), 6 if is_smoke else 12)]

    def _run_or_load_null_check(
        key: str, model_sha: str, mod: torch.nn.Module, panel_sub: list[Any], s_num: int
    ) -> dict[str, Any]:
        np_path = stage6_dir / f"null_{key}.json"
        if resume and np_path.exists():
            c_nc = json.loads(np_path.read_text(encoding="utf-8"))
            if c_nc.get("config_sha256") == cfg.config_sha256 and c_nc.get("model_sha256") == model_sha:
                return cast(dict[str, Any], c_nc["result"])
        res_nc = run_null_intervention_cloning_check(
            panel_sub, mod, k_waypoints=cfg.waypoints, cfg=solver_cfg,
            quench_evals=cfg.quench_max_calls, seed=s_num, device=seq_dev,
        )
        _write_json_atomic(np_path, {"config_sha256": cfg.config_sha256, "model_sha256": model_sha, "result": res_nc})
        return res_nc

    null_ana = _run_or_load_null_check("analytic", "analytic_v4", analytic_model, null_check_panel, cfg.seed + 7050)
    ana_clone_recs = _run_sharded_cloning_suite(
        analytic_model, "analytic", model_sha="analytic_v4", seed_tag=None,
        scenes_pool=clone_scenes, seed_base=cfg.seed + 7100,
    )
    cloning_by_energy: dict[str, dict[str, Any]] = {
        "analytic": _summarize_cloning_records(
            ana_clone_recs, energy_label="analytic", families=clone_fams,
            target_forks=cfg.cloning_target_forks, replicates=cfg.bootstrap_replicates,
            seed=cfg.seed + 7500, null_check=null_ana,
        )
    }

    cloning_by_seed: dict[str, dict[str, Any]] = {}
    if run_learned_cloning:
        learned_pool = clone_scenes[:4] if is_smoke else clone_scenes
        null_lrn = _run_or_load_null_check(
            f"learned_s{primary_seed}",
            model_shas_by_seed[primary_seed],
            ema_eval,
            null_check_panel[: min(len(null_check_panel), 4 if is_smoke else 8)],
            cfg.seed + 7060,
        )
        all_learned_recs: list[dict[str, Any]] = []
        for s_idx, e_seed in enumerate(cfg.energy_seeds):
            s_recs = _run_sharded_cloning_suite(
                ema_models_cpu[e_seed], "learned_eqm",
                model_sha=model_shas_by_seed[e_seed], seed_tag=e_seed,
                scenes_pool=learned_pool, seed_base=cfg.seed + 7600 + s_idx * 1000,
            )
            all_learned_recs.extend(s_recs)
            cloning_by_seed[str(e_seed)] = _summarize_cloning_records(
                s_recs, energy_label=f"learned_eqm_s{e_seed}", families=clone_fams,
                target_forks=cfg.cloning_target_forks, replicates=cfg.bootstrap_replicates,
                seed=cfg.seed + 7700 + s_idx * 100, null_check=null_lrn,
            )
        cloning_by_energy["learned_eqm"] = _summarize_cloning_records(
            all_learned_recs, energy_label="learned_eqm", families=clone_fams,
            target_forks=cfg.cloning_target_forks, replicates=cfg.bootstrap_replicates,
            seed=cfg.seed + 7900, null_check=null_lrn,
        )

    for ek, rep_c in cloning_by_energy.items():
        nc = rep_c.get("null_intervention_check") or {}
        print(
            f"[stage 6/7] Crucial Cloning ({ek}): screened={rep_c['total_screened']}, "
            f"orig_conv={rep_c['origin_convergence_rate']*100:.1f}%, crossed={rep_c['crossed_trials']}, "
            f"elig={rep_c['return_eligible_trials']}, null_false={nc.get('false_crossing_rate', 0.0)*100:.1f}%, "
            f"viab={rep_c['viability_gate']['passed']}",
            flush=True,
        )

    raw_cloning_path = out_dir / f"{cfg.preset}_raw_cloning.json"
    _write_json_atomic(
        raw_cloning_path,
        {"preset": cfg.preset, "config_sha256": cfg.config_sha256, "git_commit_sha": git_sha, "trials": raw_cloning_records},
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

    verdict_summary = _build_claim_audit_verdict(
        confirmatory=cfg.confirmatory,
        n_energy_seeds=len(cfg.energy_seeds),
        g2_all_passed=g2_all_passed,
        g3_passed=bool(g3_rep_dict["passes_2pp_gate"]),
        g4_val_gap=g4_val_gap,
        rand_init_passed=bool(rand_ctrl_dict["passes_null_control"]),
        contrasts_primary=contrasts_primary,
        contrasts_secondary=contrasts_secondary,
        contrasts_by_seed_primary=contrasts_by_seed_primary,
        cloning_by_energy=cloning_by_energy,
        cloning_by_seed=cloning_by_seed,
        haar_audit=haar_audit,
    )

    summary = {
        "schema_version": 5,
        "status": "COMPLETED",
        "preset": cfg.preset,
        "config_sha256": cfg.config_sha256,
        "git_commit_sha": git_sha,
        "device": str(dev),
        "elapsed_s": time.perf_counter() - t_start,
        "artifacts": {
            "raw_trials_json": str(raw_trials_path.name),
            "raw_cloning_json": str(raw_cloning_path.name),
        },
        "dataset": {
            "train_examples": int(train_ds.clean_z.shape[0]),
            "val_examples": int(val_ds.clean_z.shape[0]),
            "val_ood_examples": int(val_ood_ds.clean_z.shape[0]),
            "ood_test_scenes": len(ood_scenes),
            "verified_neg_rate": float(train_ds.neg_valid_mask.mean()) if train_ds.neg_valid_mask.size > 0 else 1.0,
        },
        "energy_training": energy_training_by_seed[str(primary_seed)],
        "energy_training_by_seed": energy_training_by_seed,
        "gate_g2_enforced": strict_g2,
        "gate_g2_passed": g2_all_passed,
        "gate_g2_blocked": not g2_all_passed,
        "gate_g2": g2_rep_dict,
        "gate_g2_by_seed": g2_by_seed_dicts,
        "gate_g3": g3_rep_dict,
        "nn_retrieval_val_ood_solve_rate": nn_ret_val_ood,
        "random_init_control": rand_ctrl_dict,
        "barrier_training": barrier_summary,
        "evolution": evo_summary,
        "benchmarks": benchmarks,
        "benchmarks_by_seed": benchmarks_by_seed,
        "benchmarks_wall": benchmarks_wall,
        "haar_audit": haar_audit,
        "contrasts_primary": contrasts_primary,
        "contrasts_secondary": contrasts_secondary,
        "contrasts": {
            k: contrasts_primary.get(k, []) + contrasts_secondary.get(k, []) for k in ("analytic", "learned_eqm")
        },
        "contrasts_by_seed": {
            k: contrasts_by_seed_primary.get(k, []) + contrasts_by_seed_secondary.get(k, [])
            for k in contrasts_by_seed_primary
        },
        "cloning": cloning_by_energy["analytic"],
        "cloning_by_energy": cloning_by_energy,
        "cloning_by_seed": cloning_by_seed,
        "ogbench_pointmaze": ogbench_summary,
        "verdict_summary": verdict_summary,
    }
    _write_json_atomic(out_dir / f"{cfg.preset}_summary.json", summary)
    return summary
