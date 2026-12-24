"""Procedural generators for all 6 adversarial planning families + exact Geometric Twins fixture."""

from __future__ import annotations

import math

import numpy as np

from neural_metadynamics.envs.scene import (
    ArmScene6DOF,
    Scene2D,
    rotate_obstacles_and_endpoints,
)

DEFAULT_BOUNDS = np.array([-1.25, -1.25, 1.25, 1.25], dtype=np.float64)
ROTATED_BOUNDS = np.array([-1.55, -1.55, 1.55, 1.55], dtype=np.float64)


def make_geometric_twins_fixture(
    scene_group_id: int = 0,
    split: str = "ood_family",
    *,
    angle_rad: float = 0.0,
    shared_radius: float = 0.330,
    closure_x: float = 0.30,
    closure_radius: float = 0.055,
    robot_radius: float = 0.020,
) -> tuple[Scene2D, Scene2D]:
    """Exact paired Geometric Twins (A: bottom blocked -> go top; B: top blocked -> go bottom).

    Verified clearances at canonical fixture defaults (angle_rad=0):
    - Witness y=+0.65 clears shared capsule by ~0.16334
    - Blocked branch y=-0.65 has clearance -0.075
    - Straight initial trajectory y=0 has identical clearance 0.225 from both distant closures.
    """
    start = np.array([-1.0, 0.0], dtype=np.float64)
    goal = np.array([1.0, 0.0], dtype=np.float64)
    shared = np.array([-0.45, 0.0, 0.45, 0.0, shared_radius], dtype=np.float64)
    closure_a = np.array([closure_x, -0.30, closure_x, -1.25, closure_radius], dtype=np.float64)
    closure_b = np.array([closure_x, 0.30, closure_x, 1.25, closure_radius], dtype=np.float64)

    obs_a = np.stack([shared, closure_a], axis=0)
    obs_b = np.stack([shared, closure_b], axis=0)

    bounds = DEFAULT_BOUNDS.copy()
    if abs(angle_rad) > 1e-12:
        start_a, goal_a, obs_a = rotate_obstacles_and_endpoints(start, goal, obs_a, angle_rad)
        start_b, goal_b, obs_b = rotate_obstacles_and_endpoints(start, goal, obs_b, angle_rad)
        bounds = ROTATED_BOUNDS.copy()
    else:
        start_a, goal_a = start.copy(), goal.copy()
        start_b, goal_b = start.copy(), goal.copy()

    scene_a = Scene2D(
        scene_id=scene_group_id * 2,
        scene_group_id=scene_group_id,
        family="geometric_twins",
        split=split,
        start=start_a,
        goal=goal_a,
        obstacles=obs_a,
        bounds=bounds,
        robot_radius=robot_radius,
        twin_partner_id=scene_group_id * 2 + 1,
        canonical_rotation_rad=angle_rad,
    )
    scene_b = Scene2D(
        scene_id=scene_group_id * 2 + 1,
        scene_group_id=scene_group_id,
        family="geometric_twins",
        split=split,
        start=start_b,
        goal=goal_b,
        obstacles=obs_b,
        bounds=bounds.copy(),
        robot_radius=robot_radius,
        twin_partner_id=scene_group_id * 2,
        canonical_rotation_rad=angle_rad,
    )
    return scene_a, scene_b


def make_u_trap_rotated(
    rng: np.random.Generator,
    scene_id: int,
    scene_group_id: int,
    split: str,
    *,
    ood: bool = False,
) -> Scene2D:
    """Randomly rotated U-shaped trap forcing temporary motion away from goal."""
    start = np.array([-0.85, 0.0], dtype=np.float64)
    goal = np.array([0.85, 0.0], dtype=np.float64)
    depth = float(rng.uniform(0.55, 0.80) if ood else rng.uniform(0.38, 0.60))
    half_h = float(rng.uniform(0.32, 0.44) if ood else rng.uniform(0.28, 0.40))
    wall_r = float(rng.uniform(0.055, 0.075))
    x_back = float(rng.uniform(0.05, 0.25))
    x_mouth = x_back - depth
    y_shift = float(rng.uniform(-0.10, 0.10))

    obs = np.array(
        [
            [x_back, y_shift - half_h, x_back, y_shift + half_h, wall_r],
            [x_mouth, y_shift + half_h, x_back, y_shift + half_h, wall_r],
            [x_mouth, y_shift - half_h, x_back, y_shift - half_h, wall_r],
        ],
        dtype=np.float64,
    )
    if ood:
        # Optional asymmetric side distractor obstacle
        side = 1.0 if rng.random() < 0.5 else -1.0
        extra = np.array(
            [[x_back + 0.28, side * (half_h + 0.18), x_back + 0.28, side * (half_h + 0.18), 0.10]],
            dtype=np.float64,
        )
        obs = np.concatenate([obs, extra], axis=0)

    angle = float(rng.uniform(-math.pi, math.pi))
    s_r, g_r, o_r = rotate_obstacles_and_endpoints(start, goal, obs, angle)
    return Scene2D(
        scene_id=scene_id,
        scene_group_id=scene_group_id,
        family="u_trap_rotated",
        split=split,
        start=s_r,
        goal=g_r,
        obstacles=o_r,
        bounds=ROTATED_BOUNDS.copy(),
        robot_radius=0.020,
        canonical_rotation_rad=angle,
    )


def make_nested_s_corridor(
    rng: np.random.Generator,
    scene_id: int,
    scene_group_id: int,
    split: str,
    *,
    ood: bool = False,
) -> Scene2D:
    """Multi-basin nested S-corridor / returning-pocket traps (Crucial Cloning Test target)."""
    start = np.array([-0.95, 0.0], dtype=np.float64)
    goal = np.array([0.95, 0.0], dtype=np.float64)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    wall_r = float(rng.uniform(0.050, 0.065))
    gap = float(rng.uniform(0.28, 0.36) if ood else rng.uniform(0.34, 0.44))

    # Gate 1 forces detour to +sign, Gate 2 forces reversal to -sign, plus a returning pocket wall
    x1 = float(rng.uniform(-0.42, -0.25))
    x2 = float(rng.uniform(0.18, 0.38))
    y_edge = 1.15
    obs_list = [
        # Gate 1: blocks center and -sign side, open on +sign side near y_edge
        [x1, -sign * y_edge, x1, sign * (y_edge - gap - 2 * wall_r), wall_r],
        # Gate 2: blocks center and +sign side, open on -sign side near y_edge
        [x2, sign * y_edge, x2, -sign * (y_edge - gap - 2 * wall_r), wall_r],
        # Returning pocket lip creating a deep basin between x1 and x2
        [x1 + 0.04, sign * (0.28), x2 - 0.08, sign * (0.28), wall_r * 0.9],
    ]
    if ood:
        # Third nested barrier pocket for multi-basin OOD testing
        x3 = 0.62
        obs_list.append([x3, -sign * y_edge, x3, sign * (y_edge - gap - 2 * wall_r), wall_r])

    obs = np.array(obs_list, dtype=np.float64)
    angle = float(rng.uniform(-math.pi, math.pi))
    s_r, g_r, o_r = rotate_obstacles_and_endpoints(start, goal, obs, angle)
    return Scene2D(
        scene_id=scene_id,
        scene_group_id=scene_group_id,
        family="nested_s_corridor",
        split=split,
        start=s_r,
        goal=g_r,
        obstacles=o_r,
        bounds=ROTATED_BOUNDS.copy(),
        robot_radius=0.020,
        canonical_rotation_rad=angle,
    )


def make_narrow_passage(
    rng: np.random.Generator,
    scene_id: int,
    scene_group_id: int,
    split: str,
    *,
    ood: bool = False,
) -> Scene2D:
    """Two inflated walls with a certified narrow feasible gap (tests hill interference)."""
    start = np.array([-0.92, 0.0], dtype=np.float64)
    goal = np.array([0.92, 0.0], dtype=np.float64)
    wall_r = 0.06
    robot_r = 0.02
    # Certified positive gap width (center-to-center = 2*(wall_r + robot_r) + clear_gap)
    clear_gap = float(rng.uniform(0.08, 0.14) if ood else rng.uniform(0.14, 0.22))
    half_open = wall_r + robot_r + 0.5 * clear_gap
    y_pass = float(rng.uniform(-0.45, 0.45))
    x_lo = float(rng.uniform(-0.30, -0.15))
    x_hi = float(rng.uniform(0.15, 0.30))

    obs = np.array(
        [
            [x_lo, y_pass + half_open, x_hi, y_pass + half_open, wall_r],
            [x_lo, y_pass - half_open, x_hi, y_pass - half_open, wall_r],
            [0.0, y_pass + half_open + 0.02, 0.0, 1.20, wall_r],
            [0.0, y_pass - half_open - 0.02, 0.0, -1.20, wall_r],
        ],
        dtype=np.float64,
    )
    angle = float(rng.uniform(-math.pi, math.pi))
    s_r, g_r, o_r = rotate_obstacles_and_endpoints(start, goal, obs, angle)
    return Scene2D(
        scene_id=scene_id,
        scene_group_id=scene_group_id,
        family="narrow_passage",
        split=split,
        start=s_r,
        goal=g_r,
        obstacles=o_r,
        bounds=ROTATED_BOUNDS.copy(),
        robot_radius=robot_r,
        canonical_rotation_rad=angle,
    )


def make_deceptive_corridor(
    rng: np.random.Generator,
    scene_id: int,
    scene_group_id: int,
    split: str,
    *,
    ood: bool = False,
) -> Scene2D:
    """Short inviting dead-end corridor vs. longer feasible detour around outer barrier."""
    start = np.array([-0.92, 0.0], dtype=np.float64)
    goal = np.array([0.92, 0.0], dtype=np.float64)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    wall_r = 0.055
    corridor_y = sign * float(rng.uniform(0.18, 0.30))
    dead_x = float(rng.uniform(0.35, 0.55) if ood else rng.uniform(0.25, 0.45))

    obs = np.array(
        [
            # Funnel guiding straight toward dead end at dead_x
            [-0.25, corridor_y + 0.18, dead_x, corridor_y + 0.14, wall_r],
            [-0.25, corridor_y - 0.18, dead_x, corridor_y - 0.14, wall_r],
            # Dead-end cap
            [dead_x, corridor_y - 0.16, dead_x, corridor_y + 0.16, wall_r],
            # Center-blocking disc forcing deliberate detour around -sign side
            [0.0, -sign * 0.25, 0.20, -sign * 0.25, 0.14],
        ],
        dtype=np.float64,
    )
    angle = float(rng.uniform(-math.pi, math.pi))
    s_r, g_r, o_r = rotate_obstacles_and_endpoints(start, goal, obs, angle)
    return Scene2D(
        scene_id=scene_id,
        scene_group_id=scene_group_id,
        family="deceptive_corridor",
        split=split,
        start=s_r,
        goal=g_r,
        obstacles=o_r,
        bounds=ROTATED_BOUNDS.copy(),
        robot_radius=0.020,
        canonical_rotation_rad=angle,
    )


def make_planar_arm_6dof(
    rng: np.random.Generator,
    scene_id: int,
    scene_group_id: int,
    split: str,
    *,
    ood: bool = False,
) -> ArmScene6DOF:
    """6-DOF planar articulated arm C-space scene with circular obstacles blocking linear joint motion."""
    link_lengths = np.array([0.38, 0.34, 0.30, 0.26, 0.22, 0.18], dtype=np.float64)
    link_radii = np.full(6, 0.025, dtype=np.float64)
    base_xy = np.array([0.0, 0.0], dtype=np.float64)
    joint_limits = np.tile(np.array([-2.6, 2.6], dtype=np.float64), (6, 1))

    # Place start folded on left/bottom, goal reaching right/top with obstacles in the sweep arc
    s0 = float(rng.uniform(0.35, 0.75))
    g0 = float(rng.uniform(-0.75, -0.35))
    if rng.random() < 0.5:
        s0, g0 = g0, s0
    start_q = np.array([s0, 0.25, -0.20, 0.15, -0.10, 0.05], dtype=np.float64)
    goal_q = np.array([g0, -0.25, 0.20, -0.15, 0.10, -0.05], dtype=np.float64)

    n_obs = 3 if ood else 2
    obs_list = []
    # Main obstacle placed directly along theta=0 sweep zone so linear interpolation collides
    r_main = float(rng.uniform(0.14, 0.19) if ood else rng.uniform(0.11, 0.15))
    x_main = float(rng.uniform(0.55, 0.85))
    y_main = float(rng.uniform(-0.12, 0.12))
    obs_list.append([x_main, y_main, x_main, y_main, r_main])
    for _ in range(n_obs - 1):
        ang = float(rng.uniform(-1.1, 1.1))
        rad_pos = float(rng.uniform(0.75, 1.25))
        obs_list.append([
            rad_pos * math.cos(ang),
            rad_pos * math.sin(ang),
            rad_pos * math.cos(ang),
            rad_pos * math.sin(ang),
            float(rng.uniform(0.08, 0.12)),
        ])

    return ArmScene6DOF(
        scene_id=scene_id,
        scene_group_id=scene_group_id,
        family="planar_arm_6dof",
        split=split,
        start_q=start_q,
        goal_q=goal_q,
        link_lengths=link_lengths,
        link_radii=link_radii,
        base_xy=base_xy,
        obstacles=np.array(obs_list, dtype=np.float64),
        joint_limits=joint_limits,
        check_self_collision=True,
    )
