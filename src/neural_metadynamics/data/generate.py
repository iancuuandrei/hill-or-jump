"""Scene-group-isolated dataset generator using native C++20 RRT-Connect + verified negatives."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from neural_metadynamics.envs.families import (
    make_deceptive_corridor,
    make_geometric_twins_fixture,
    make_narrow_passage,
    make_nested_s_corridor,
    make_u_trap_rotated,
)
from neural_metadynamics.envs.scene import Scene2D, full_path_to_residual, residual_to_full_path
from neural_metadynamics.native import rrt_connect_2d, verify_paths

TRAIN_FAMILIES = ("u_trap_rotated", "deceptive_corridor", "narrow_passage", "nested_s_corridor")


@dataclass(frozen=True, slots=True)
class TrajectoryDataset:
    """In-memory canonical trajectory dataset for EqM + EMS Contrastive training."""

    scenes: list[Scene2D]
    canonical_obstacles: NDArray[np.float32]  # [N_ex, M_obs, 5]
    obstacle_masks: NDArray[np.bool_]  # [N_ex, M_obs]
    clean_z: NDArray[np.float32]  # [N_ex, K, 2]
    negative_z: NDArray[np.float32]  # [N_ex, J_neg, K, 2]
    attempted_scenes: int
    accepted_scenes: int


def generate_scene_panel(
    families: tuple[str, ...],
    count_per_family: int,
    *,
    split: str,
    seed: int,
    ood: bool = False,
    group_id_offset: int = 0,
) -> list[Scene2D]:
    """Generate procedural scenes with strictly disjoint scene_group_id values."""
    rng = np.random.default_rng(seed)
    scenes: list[Scene2D] = []
    gid = group_id_offset
    sid = group_id_offset * 4

    for fam in families:
        for _ in range(count_per_family):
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
            elif fam == "geometric_twins":
                ang = float(rng.uniform(-np.pi, np.pi)) if ood else 0.0
                sa, sb = make_geometric_twins_fixture(scene_group_id=gid, split=split, angle_rad=ang)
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


def _synthesize_verified_negatives(
    scene: Scene2D,
    clean_z: NDArray[np.float64],
    rng: np.random.Generator,
    num_negatives: int,
) -> NDArray[np.float64]:
    """Generate J verified colliding trajectories (straight-line collapses + adversarial perturbations)."""
    c_start = np.array([-1.0, 0.0], dtype=np.float64)
    c_goal = np.array([1.0, 0.0], dtype=np.float64)
    negs: list[NDArray[np.float64]] = []

    candidates: list[NDArray[np.float64]] = [
        np.zeros_like(clean_z),  # Straight-line shortcut (almost always collides!)
        0.25 * clean_z,
        -0.8 * clean_z,  # Opposite-side mirror
    ]
    for scale in (0.15, 0.30, 0.50, 0.75):
        for _ in range(4):
            candidates.append(clean_z + rng.normal(0.0, scale, size=clean_z.shape))
            candidates.append(rng.uniform(-0.85, 0.85, size=clean_z.shape))

    c_paths = np.stack([residual_to_full_path(c_start, c_goal, cz) for cz in candidates], axis=0)
    w_paths = np.stack([scene.from_canonical_points(cp) for cp in c_paths], axis=0)
    m = len(candidates)
    obs_rep = np.broadcast_to(scene.obstacles[None, :, :], (m, scene.obstacles.shape[0], 5))
    cnt_rep = np.full(m, scene.obstacles.shape[0], dtype=np.int32)
    bnd_rep = np.broadcast_to(scene.bounds[None, :], (m, 4))
    rad_rep = np.full(m, scene.robot_radius, dtype=np.float64)
    st, _, _, _ = verify_paths(w_paths, obs_rep, cnt_rep, bnd_rep, rad_rep)

    for idx in range(m):
        if st[idx] == 0:
            negs.append(np.clip(candidates[idx], -1.2, 1.2))
            if len(negs) >= num_negatives:
                break
    while len(negs) < num_negatives:
        negs.append(np.zeros_like(clean_z))
    return np.stack(negs[:num_negatives], axis=0)


def build_eqm_dataset(
    scenes: list[Scene2D],
    *,
    k_waypoints: int = 8,
    max_experts: int = 2,
    num_negatives: int = 2,
    rrt_restarts: int = 12,
    rrt_max_nodes: int = 350,
    seed: int = 2026,
) -> TrajectoryDataset:
    """Solve scenes via C++20 RRT-Connect and pack canonical EqM training pairs + verified negatives."""
    if not scenes:
        raise ValueError("Empty scene list")
    rng = np.random.default_rng(seed)
    starts = np.stack([sc.start for sc in scenes], axis=0)
    goals = np.stack([sc.goal for sc in scenes], axis=0)
    obs, counts = _pad_obstacles(scenes)
    bounds = np.stack([sc.bounds for sc in scenes], axis=0)
    radii = np.array([sc.robot_radius for sc in scenes], dtype=np.float64)
    seeds = np.array([seed + i * 1009 + 17 for i in range(len(scenes))], dtype=np.uint64)

    experts, exp_counts, _, _ = rrt_connect_2d(
        starts, goals, obs, counts, bounds, radii, seeds,
        interior_points=k_waypoints,
        max_experts=max_experts,
        restarts=rrt_restarts,
        max_nodes=rrt_max_nodes,
    )

    max_obs = obs.shape[1]
    canon_obs_list: list[NDArray[np.float32]] = []
    mask_list: list[NDArray[np.bool_]] = []
    clean_list: list[NDArray[np.float32]] = []
    neg_list: list[NDArray[np.float32]] = []
    accepted_scenes: list[Scene2D] = []

    for i, sc in enumerate(scenes):
        cnt = int(exp_counts[i])
        if cnt <= 0:
            continue
        accepted_scenes.append(sc)
        c_obs_raw = sc.to_canonical_obstacles()
        c_obs_pad = np.zeros((max_obs, 5), dtype=np.float32)
        c_obs_pad[: c_obs_raw.shape[0]] = c_obs_raw.astype(np.float32)
        c_mask = np.zeros(max_obs, dtype=np.bool_)
        c_mask[: c_obs_raw.shape[0]] = True

        for e_idx in range(cnt):
            w_path = experts[i, e_idx]  # [K+2, 2]
            c_path = sc.to_canonical_points(w_path)
            z_clean = full_path_to_residual(c_path)
            z_negs = _synthesize_verified_negatives(sc, z_clean, rng, num_negatives)
            canon_obs_list.append(c_obs_pad)
            mask_list.append(c_mask)
            clean_list.append(z_clean.astype(np.float32))
            neg_list.append(z_negs.astype(np.float32))

    if not clean_list:
        raise RuntimeError("RRT-Connect found 0 valid experts across all scenes.")

    return TrajectoryDataset(
        scenes=accepted_scenes,
        canonical_obstacles=np.stack(canon_obs_list, axis=0),
        obstacle_masks=np.stack(mask_list, axis=0),
        clean_z=np.stack(clean_list, axis=0),
        negative_z=np.stack(neg_list, axis=0),
        attempted_scenes=len(scenes),
        accepted_scenes=len(accepted_scenes),
    )
