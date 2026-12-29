"""Immutable scene contracts, oriented SE(2) workspace frames, projection, and route signatures."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def _freeze_array(arr: NDArray[np.float64]) -> NDArray[np.float64]:
    out = np.array(arr, dtype=np.float64, copy=True)
    out.setflags(write=False)
    return out


@dataclass(frozen=True, slots=True)
class Scene2D:
    """Immutable 2D continuous planning scene (capsule obstacles: [ax, ay, bx, by, r]).

    `bounds` is stored in workspace-local coordinates rotated by `canonical_rotation_rad`
    in world space, so rigid SE(2) rotations transform obstacles, endpoints, and workspace walls
    identically without opening artificial corner bypasses.
    """

    scene_id: int
    scene_group_id: int
    family: str
    split: str
    start: NDArray[np.float64]  # [2]
    goal: NDArray[np.float64]  # [2]
    obstacles: NDArray[np.float64]  # [N, 5]
    bounds: NDArray[np.float64]  # [4] local xmin, ymin, xmax, ymax
    robot_radius: float = 0.025
    twin_partner_id: int | None = None
    canonical_rotation_rad: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", _freeze_array(self.start))
        object.__setattr__(self, "goal", _freeze_array(self.goal))
        object.__setattr__(self, "obstacles", _freeze_array(self.obstacles))
        object.__setattr__(self, "bounds", _freeze_array(self.bounds))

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
        return np.asarray(scale * ((pts - mid) @ rot.T), dtype=np.float64)

    def from_canonical_points(self, c_pts: NDArray[np.float64]) -> NDArray[np.float64]:
        mid, rot, scale = self.canonical_frame()
        return np.asarray(mid + (c_pts / scale) @ rot, dtype=np.float64)

    def to_canonical_obstacles(self) -> NDArray[np.float64]:
        if self.obstacles.shape[0] == 0:
            return self.obstacles.copy()
        _, _, scale = self.canonical_frame()
        a_c = self.to_canonical_points(self.obstacles[:, :2])
        b_c = self.to_canonical_points(self.obstacles[:, 2:4])
        r_c = self.obstacles[:, 4:5] * scale
        return np.concatenate([a_c, b_c, r_c], axis=1)

    def world_to_local_frame(self, pts: NDArray[np.float64]) -> NDArray[np.float64]:
        """Map world points [..., 2] into the scene's oriented workspace-local box coordinates."""
        ang = self.canonical_rotation_rad
        if abs(ang) <= 1e-15:
            return pts.copy()
        c, s = math.cos(ang), math.sin(ang)
        rot_inv = np.array([[c, s], [-s, c]], dtype=np.float64)
        return np.asarray(pts @ rot_inv.T, dtype=np.float64)

    def local_frame_to_world(self, pts_local: NDArray[np.float64]) -> NDArray[np.float64]:
        """Map workspace-local coordinates [..., 2] back into world coordinates."""
        ang = self.canonical_rotation_rad
        if abs(ang) <= 1e-15:
            return pts_local.copy()
        c, s = math.cos(ang), math.sin(ang)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        return np.asarray(pts_local @ rot.T, dtype=np.float64)

    def project_world_points(self, pts: NDArray[np.float64], margin: float = 1e-4) -> NDArray[np.float64]:
        """Project world points into the robot-inflated oriented workspace box."""
        loc = self.world_to_local_frame(pts)
        pad = self.robot_radius + margin
        loc[..., 0] = np.clip(loc[..., 0], self.bounds[0] + pad, self.bounds[2] - pad)
        loc[..., 1] = np.clip(loc[..., 1], self.bounds[1] + pad, self.bounds[3] - pad)
        return self.local_frame_to_world(loc)

    def world_aabb(self) -> NDArray[np.float64]:
        """Axis-aligned world bounding box enclosing the oriented workspace (for RRT sampling)."""
        x0, y0, x1, y1 = self.bounds
        corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
        w_corners = self.local_frame_to_world(corners)
        return np.array(
            [
                float(np.min(w_corners[:, 0])),
                float(np.min(w_corners[:, 1])),
                float(np.max(w_corners[:, 0])),
                float(np.max(w_corners[:, 1])),
            ],
            dtype=np.float64,
        )

    def route_signature(self, z_canon: NDArray[np.float64]) -> tuple[int, ...]:
        """Discrete homotopy/winding signature of a canonical residual path relative to obstacles."""
        c_start = np.array([-1.0, 0.0], dtype=np.float64)
        c_goal = np.array([1.0, 0.0], dtype=np.float64)
        c_path = residual_to_full_path(c_start, c_goal, z_canon)
        c_obs = self.to_canonical_obstacles()
        if c_obs.shape[0] == 0:
            return ()
        mids = 0.5 * (c_obs[:, :2] + c_obs[:, 2:4])  # [N, 2]
        sig: list[int] = []
        for idx in range(mids.shape[0]):
            mx, my = float(mids[idx, 0]), float(mids[idx, 1])
            # Total signed angle subtended by path around obstacle midpoint (0 if path passes through midpoint)
            ang_sum = 0.0
            near_singularity = False
            for s in range(c_path.shape[0] - 1):
                v1x, v1y = float(c_path[s, 0] - mx), float(c_path[s, 1] - my)
                v2x, v2y = float(c_path[s + 1, 0] - mx), float(c_path[s + 1, 1] - my)
                if math.hypot(v1x, v1y) < 1e-2 or math.hypot(v2x, v2y) < 1e-2:
                    near_singularity = True
                    break
                cross = v1x * v2y - v1y * v2x
                dot = v1x * v2x + v1y * v2y
                ang_sum += math.atan2(cross, dot)
            if near_singularity:
                sig.append(0)
            else:
                sig.append(1 if ang_sum > 0.15 else (-1 if ang_sum < -0.15 else 0))
        return tuple(sig)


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

    def __post_init__(self) -> None:
        object.__setattr__(self, "start_q", _freeze_array(self.start_q))
        object.__setattr__(self, "goal_q", _freeze_array(self.goal_q))
        object.__setattr__(self, "link_lengths", _freeze_array(self.link_lengths))
        object.__setattr__(self, "link_radii", _freeze_array(self.link_radii))
        object.__setattr__(self, "base_xy", _freeze_array(self.base_xy))
        object.__setattr__(self, "obstacles", _freeze_array(self.obstacles))
        object.__setattr__(self, "joint_limits", _freeze_array(self.joint_limits))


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


def rotate_obstacles_only(obstacles: NDArray[np.float64], angle_rad: float) -> NDArray[np.float64]:
    """Rotate obstacle capsules around origin relative to the start-goal axis."""
    if obstacles.shape[0] == 0 or abs(angle_rad) <= 1e-15:
        return obstacles.copy()
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    a_r = obstacles[:, :2] @ rot.T
    b_r = obstacles[:, 2:4] @ rot.T
    return np.concatenate([a_r, b_r, obstacles[:, 4:5]], axis=1)
