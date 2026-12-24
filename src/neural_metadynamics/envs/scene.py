"""Immutable scene contracts, canonical SE(2) frames, and trajectory conversions."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class Scene2D:
    """Immutable 2D continuous planning scene (capsule obstacles: [ax, ay, bx, by, r])."""

    scene_id: int
    scene_group_id: int
    family: str
    split: str
    start: NDArray[np.float64]  # [2]
    goal: NDArray[np.float64]  # [2]
    obstacles: NDArray[np.float64]  # [N, 5]
    bounds: NDArray[np.float64]  # [4] xmin, ymin, xmax, ymax
    robot_radius: float = 0.02
    twin_partner_id: int | None = None
    canonical_rotation_rad: float = 0.0

    def canonical_frame(self) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
        """Return (midpoint [2], rotation R [2,2], scale=2/||g-s||) mapping s->(-1,0), g->(1,0)."""
        diff = self.goal - self.start
        dist = float(np.linalg.norm(diff))
        if dist <= 1e-12:
            raise ValueError("Coincident start and goal are rejected in canonical_frame.")
        e1 = diff / dist
        e2 = np.array([-e1[1], e1[0]], dtype=np.float64)
        rot = np.stack([e1, e2], axis=0)  # rows are e1, e2
        mid = 0.5 * (self.start + self.goal)
        scale = 2.0 / dist
        return mid, rot, scale

    def to_canonical_points(self, pts: NDArray[np.float64]) -> NDArray[np.float64]:
        mid, rot, scale = self.canonical_frame()
        return scale * ((pts - mid) @ rot.T)

    def from_canonical_points(self, c_pts: NDArray[np.float64]) -> NDArray[np.float64]:
        mid, rot, scale = self.canonical_frame()
        return mid + (c_pts / scale) @ rot

    def to_canonical_obstacles(self) -> NDArray[np.float64]:
        if self.obstacles.shape[0] == 0:
            return self.obstacles.copy()
        _, _, scale = self.canonical_frame()
        a_c = self.to_canonical_points(self.obstacles[:, :2])
        b_c = self.to_canonical_points(self.obstacles[:, 2:4])
        r_c = self.obstacles[:, 4:5] * scale
        return np.concatenate([a_c, b_c, r_c], axis=1)


@dataclass(frozen=True, slots=True)
class ArmScene6DOF:
    """Immutable 6-DOF planar articulated arm C-space planning scene."""

    scene_id: int
    scene_group_id: int
    family: str
    split: str
    start_q: NDArray[np.float64]  # [6]
    goal_q: NDArray[np.float64]  # [6]
    link_lengths: NDArray[np.float64]  # [6]
    link_radii: NDArray[np.float64]  # [6]
    base_xy: NDArray[np.float64]  # [2]
    obstacles: NDArray[np.float64]  # [N, 5]
    joint_limits: NDArray[np.float64]  # [6, 2]
    check_self_collision: bool = True


def straight_line_waypoints(
    start: NDArray[np.float64], goal: NDArray[np.float64], k: int
) -> NDArray[np.float64]:
    """Return [K, d] interior points linearly interpolated between start and goal."""
    alphas = np.linspace(1.0 / (k + 1), k / (k + 1), k, dtype=np.float64)[:, None]
    return start[None, :] + alphas * (goal - start)[None, :]


def residual_to_full_path(
    start: NDArray[np.float64], goal: NDArray[np.float64], z: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Convert interior straight-line residual z [K, d] to full path [K+2, d]."""
    k = z.shape[0]
    interior = straight_line_waypoints(start, goal, k) + z
    return np.concatenate([start[None, :], interior, goal[None, :]], axis=0)


def full_path_to_residual(path: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert full path [K+2, d] to interior straight-line residual z [K, d]."""
    k = path.shape[0] - 2
    return path[1:-1] - straight_line_waypoints(path[0], path[-1], k)


def rotate_obstacles_and_endpoints(
    start: NDArray[np.float64],
    goal: NDArray[np.float64],
    obstacles: NDArray[np.float64],
    angle_rad: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Apply an exact planar rotation around the origin to start, goal, and capsule obstacles."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    s_r = start @ rot.T
    g_r = goal @ rot.T
    if obstacles.shape[0] == 0:
        return s_r, g_r, obstacles.copy()
    a_r = obstacles[:, :2] @ rot.T
    b_r = obstacles[:, 2:4] @ rot.T
    obs_r = np.concatenate([a_r, b_r, obstacles[:, 4:5]], axis=1)
    return s_r, g_r, obs_r
