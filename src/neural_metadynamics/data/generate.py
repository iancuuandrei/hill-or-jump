"""Scene-group-isolated dataset generator using native C++20 RRT-Connect + C++20 verified negatives."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from neural_metadynamics.envs.families import (
    canonical_family_name,
    make_asymmetric_trap,
    make_deceptive_corridor,
    make_geometric_twins_fixture,
    make_narrow_passage,
    make_nested_s_corridor,
    make_u_trap_rotated,
)
from neural_metadynamics.envs.scene import Scene2D, full_path_to_residual, residual_to_full_path
from neural_metadynamics.native import rrt_connect_2d, synthesize_negatives, verify_paths
from neural_metadynamics.native.reference import mix_seed

# Family-disjoint defaults matching configs/dev.yaml and configs/paper.yaml
TRAIN_FAMILIES: tuple[str, ...] = ("narrow_passage", "deceptive_corridor", "asymmetric_trap")
OOD_FAMILIES: tuple[str, ...] = ("u_trap_rotated", "nested_s_corridor", "geometric_twins")
ALL_2D_FAMILIES: tuple[str, ...] = (*TRAIN_FAMILIES, *OOD_FAMILIES)


@dataclass(frozen=True, slots=True)
class TrajectoryDataset:
    """In-memory canonical trajectory dataset for EqM + EMS Contrastive training."""

    scenes: list[Scene2D]
    row_to_root_idx: NDArray[np.int32]  # [N_ex] index into `scenes`
    canonical_obstacles: NDArray[np.float32]  # [N_ex, M_obs, 5]
    obstacle_masks: NDArray[np.bool_]  # [N_ex, M_obs]
    clean_z: NDArray[np.float32]  # [N_ex, K, 2]
    negative_z: NDArray[np.float32]  # [N_ex, J_neg, K, 2]
    neg_valid_mask: NDArray[np.uint8]  # [N_ex, J_neg] (1 = verified collision)
    attempted_scenes: int
    accepted_scenes: int


def generate_scene_panel(
    families: tuple[str, ...] | list[str],
    count_per_family: int,
    *,
    split: str,
    seed: int,
    ood: bool = False,
    group_id_offset: int = 0,
    scene_id_offset: int | None = None,
) -> list[Scene2D]:
    """Generate procedural scenes with strictly unique scene_id and root-keyed deterministic RNG."""
    scenes: list[Scene2D] = []
    gid = group_id_offset
    sid = scene_id_offset if scene_id_offset is not None else group_id_offset * 4

    for raw_fam in families:
        fam = canonical_family_name(raw_fam)
        fam_hash = sum((i + 1) * ord(ch) for i, ch in enumerate(fam))
        for local_idx in range(count_per_family):
            root_seed = mix_seed(seed ^ (fam_hash * 0x9E3779B1), (gid << 16) ^ local_idx)
            rng = np.random.default_rng(root_seed)
            if fam == "u_trap_rotated":
                scenes.append(make_u_trap_rotated(rng, sid, gid, split, ood=ood))
                sid += 1
            elif fam == "nested_s_corridor":
                scenes.append(make_nested_s_corridor(rng, sid, gid, split, ood=ood))
                sid += 1
            elif fam == "narrow_passage":
                scenes.append(make_narrow_passage(rng, sid, gid, split, ood=ood))
                sid += 1
            elif fam == "deceptive_corridor":
                scenes.append(make_deceptive_corridor(rng, sid, gid, split, ood=ood))
                sid += 1
            elif fam == "asymmetric_trap":
                scenes.append(make_asymmetric_trap(rng, sid, gid, split, ood=ood))
                sid += 1
            elif fam == "geometric_twins":
                ang = float(rng.uniform(-np.pi, np.pi)) if ood else 0.0
                # Vary closure_x slightly across distinct twin roots to prevent pseudoreplication
                cx = float(rng.uniform(0.18, 0.36)) if local_idx > 0 else 0.28
                sa, sb = make_geometric_twins_fixture(
                    scene_group_id=gid,
                    split=split,
                    scene_id_a=sid,
                    scene_id_b=sid + 1,
                    angle_rad=ang,
                    closure_x=cx,
                )
                scenes.extend([sa, sb])
                sid += 2
            else:
                raise ValueError(f"Unknown 2D family: {fam}")
            gid += 1
    return scenes


def _pad_obstacles(scenes: list[Scene2D]) -> tuple[NDArray[np.float64], NDArray[np.int32]]:
    max_obs = max((sc.obstacles.shape[0] for sc in scenes), default=1)
    obs = np.zeros((len(scenes), max_obs, 5), dtype=np.float64)
    counts = np.zeros(len(scenes), dtype=np.int32)
    for i, sc in enumerate(scenes):
        n = sc.obstacles.shape[0]
        obs[i, :n] = sc.obstacles
        counts[i] = n
    return obs, counts


def build_eqm_dataset(
    scenes: list[Scene2D],
    *,
    k_waypoints: int = 8,
    max_experts: int = 2,
    num_negatives: int = 4,
    rrt_restarts: int = 16,
    rrt_max_nodes: int = 400,
    residual_bound: float = 1.25,
    clearance_eps: float = 1e-5,
    safety_margin: float = 0.0,
    seed: int = 2026,
    threads: int = 0,
) -> TrajectoryDataset:
    """Solve scenes via C++20 RRT-Connect, verify FP32-roundtripped experts inside the oriented
    workspace, and synthesize verified negatives in C++20 + OpenMP.
    """
    if not scenes:
        raise ValueError("Empty scene list")

    # Solve RRT in workspace-local coordinates so oriented bounds are strictly respected!
    n_sc = len(scenes)
    max_obs = max((sc.obstacles.shape[0] for sc in scenes), default=1)
    loc_starts = np.zeros((n_sc, 2), dtype=np.float64)
    loc_goals = np.zeros((n_sc, 2), dtype=np.float64)
    loc_obs = np.zeros((n_sc, max_obs, 5), dtype=np.float64)
    counts = np.zeros(n_sc, dtype=np.int32)
    bounds = np.zeros((n_sc, 4), dtype=np.float64)
    radii = np.zeros(n_sc, dtype=np.float64)
    seeds = np.zeros(n_sc, dtype=np.uint64)

    for i, sc in enumerate(scenes):
        loc_starts[i] = sc.world_to_local_frame(sc.start)
        loc_goals[i] = sc.world_to_local_frame(sc.goal)
        n = sc.obstacles.shape[0]
        if n > 0:
            loc_obs[i, :n, :2] = sc.world_to_local_frame(sc.obstacles[:, :2])
            loc_obs[i, :n, 2:4] = sc.world_to_local_frame(sc.obstacles[:, 2:4])
            loc_obs[i, :n, 4] = sc.obstacles[:, 4]
        counts[i] = n
        bounds[i] = sc.bounds
        radii[i] = sc.robot_radius + safety_margin
        # Root-keyed seed independent of batch ordering!
        seeds[i] = np.uint64(mix_seed(seed, (sc.scene_group_id << 20) ^ sc.scene_id))

    experts_loc, exp_counts, _, _ = rrt_connect_2d(
        loc_starts, loc_goals, loc_obs, counts, bounds, radii, seeds,
        interior_points=k_waypoints,
        max_experts=max_experts,
        restarts=rrt_restarts,
        max_nodes=rrt_max_nodes,
        threads=threads,
    )

    # Collect FP32-roundtripped canonical experts and reverify EVERY expert in world space!
    cand_scenes: list[Scene2D] = []
    cand_root_idx: list[int] = []
    cand_clean_z: list[NDArray[np.float32]] = []
    cand_w_paths: list[NDArray[np.float64]] = []
    accepted_scene_map: dict[int, int] = {}
    accepted_scenes: list[Scene2D] = []

    c_start = np.array([-1.0, 0.0], dtype=np.float64)
    c_goal = np.array([1.0, 0.0], dtype=np.float64)

    for i, sc in enumerate(scenes):
        cnt = int(exp_counts[i])
        if cnt <= 0:
            continue
        for e_idx in range(cnt):
            w_path_raw = sc.local_frame_to_world(experts_loc[i, e_idx])
            c_path = sc.to_canonical_points(w_path_raw)
            z_clean_f32 = full_path_to_residual(c_path).astype(np.float32)
            # Enforce exact residual domain & FP32 roundtrip verification
            if float(np.max(np.abs(z_clean_f32))) > residual_bound:
                continue
            c_rt = residual_to_full_path(c_start, c_goal, z_clean_f32.astype(np.float64))
            w_rt = sc.from_canonical_points(c_rt)
            cand_scenes.append(sc)
            cand_clean_z.append(z_clean_f32)
            cand_w_paths.append(w_rt)
            cand_root_idx.append(i)

    if not cand_clean_z:
        raise RuntimeError("RRT-Connect found 0 valid FP32 solver-domain experts across all scenes.")

    # Batch-reverify ALL candidate experts in ONE C++20/OpenMP call
    n_cand = len(cand_clean_z)
    w_paths_arr = np.stack(cand_w_paths, axis=0)
    w_obs_cand = np.zeros((n_cand, max_obs, 5), dtype=np.float64)
    w_cnt_cand = np.zeros(n_cand, dtype=np.int32)
    w_bnd_cand = np.zeros((n_cand, 4), dtype=np.float64)
    w_ang_cand = np.zeros(n_cand, dtype=np.float64)
    w_rad_cand = np.zeros(n_cand, dtype=np.float64)
    for k, sc in enumerate(cand_scenes):
        n = sc.obstacles.shape[0]
        w_obs_cand[k, :n] = sc.obstacles
        w_cnt_cand[k] = n
        w_bnd_cand[k] = sc.bounds
        w_ang_cand[k] = sc.canonical_rotation_rad
        w_rad_cand[k] = sc.robot_radius + safety_margin

    st_exp, _, _, _ = verify_paths(
        w_paths_arr,
        w_obs_cand,
        w_cnt_cand,
        w_bnd_cand,
        w_rad_cand,
        frame_angles=w_ang_cand,
        clearance_eps=clearance_eps,
        threads=threads,
    )

    valid_idx = [k for k in range(n_cand) if int(st_exp[k]) == 1]
    if not valid_idx:
        raise RuntimeError("0 experts survived FP32 roundtrip + clearance_eps reverification.")

    n_ex = len(valid_idx)
    canon_obs = np.zeros((n_ex, max_obs, 5), dtype=np.float32)
    obs_masks = np.zeros((n_ex, max_obs), dtype=np.bool_)
    clean_z_arr = np.zeros((n_ex, k_waypoints, 2), dtype=np.float32)
    row_to_root = np.zeros(n_ex, dtype=np.int32)

    neg_starts = np.zeros((n_ex, 2), dtype=np.float64)
    neg_goals = np.zeros((n_ex, 2), dtype=np.float64)
    neg_obs = np.zeros((n_ex, max_obs, 5), dtype=np.float64)
    neg_cnt = np.zeros(n_ex, dtype=np.int32)
    neg_bnd = np.zeros((n_ex, 4), dtype=np.float64)
    neg_ang = np.zeros(n_ex, dtype=np.float64)
    neg_rad = np.zeros(n_ex, dtype=np.float64)
    neg_seeds = np.zeros(n_ex, dtype=np.uint64)

    for row_i, k in enumerate(valid_idx):
        sc = cand_scenes[k]
        orig_i = cand_root_idx[k]
        if orig_i not in accepted_scene_map:
            accepted_scene_map[orig_i] = len(accepted_scenes)
            accepted_scenes.append(sc)
        row_to_root[row_i] = accepted_scene_map[orig_i]

        c_obs_raw = sc.to_canonical_obstacles()
        n = c_obs_raw.shape[0]
        canon_obs[row_i, :n] = c_obs_raw.astype(np.float32)
        obs_masks[row_i, :n] = True
        clean_z_arr[row_i] = cand_clean_z[k]

        neg_starts[row_i] = sc.start
        neg_goals[row_i] = sc.goal
        neg_obs[row_i, :n] = sc.obstacles
        neg_cnt[row_i] = n
        neg_bnd[row_i] = sc.bounds
        neg_ang[row_i] = sc.canonical_rotation_rad
        neg_rad[row_i] = sc.robot_radius + safety_margin
        neg_seeds[row_i] = np.uint64(mix_seed(seed ^ 0xA5A55A5A, (sc.scene_id << 8) ^ row_i))

    if num_negatives > 0:
        neg_z_arr, neg_valid_mask = synthesize_negatives(
            clean_z_arr,
            neg_starts,
            neg_goals,
            neg_obs,
            neg_cnt,
            neg_bnd,
            neg_rad,
            neg_seeds,
            frame_angles=neg_ang,
            num_negatives=num_negatives,
            residual_bound=residual_bound,
            clearance_eps=clearance_eps,
            threads=threads,
        )
    else:
        neg_z_arr = np.zeros((n_ex, 0, k_waypoints, 2), dtype=np.float32)
        neg_valid_mask = np.zeros((n_ex, 0), dtype=np.uint8)

    return TrajectoryDataset(
        scenes=accepted_scenes,
        row_to_root_idx=row_to_root,
        canonical_obstacles=canon_obs,
        obstacle_masks=obs_masks,
        clean_z=clean_z_arr,
        negative_z=neg_z_arr,
        neg_valid_mask=neg_valid_mask,
        attempted_scenes=len(scenes),
        accepted_scenes=len(accepted_scenes),
    )
