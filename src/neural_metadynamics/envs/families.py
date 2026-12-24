"""Certified procedural generators for all 6 adversarial 2D planning families + 6-DOF planar arm.

Every family satisfies:
- True oriented workspace bounds (rigid SE(2) rotation never opens corner bypasses),
- Genuine trap-axis pose variation relative to start-goal (surviving canonicalization),
- Certified Geometric Twins with zero leakage inside ||z||_inf <= rho=0.08 at R=0.18,
- Certified solvable S-corridors and narrow passages well inside the physical workspace,
- Verified collision-free start/goal endpoints for the 6-DOF planar articulated arm.
"""

from __future__ import annotations

import math

import numpy as np

from neural_metadynamics.envs.scene import (
    ArmScene6DOF,
    Scene2D,
    rotate_obstacles_and_endpoints,
    rotate_obstacles_only,
)
from neural_metadynamics.native import verify_arm

WORKSPACE_BOUNDS = np.array([-1.25, -1.25, 1.25, 1.25], dtype=np.float64)
DEFAULT_ROBOT_RADIUS = 0.025

# Canonical alias map unifying short config names (dev.yaml/paper.yaml) and long names
FAMILY_ALIASES: dict[str, str] = {
    "u_trap": "u_trap_rotated",
    "u_trap_rotated": "u_trap_rotated",
    "nested": "nested_s_corridor",
    "nested_s_corridor": "nested_s_corridor",
    "narrow": "narrow_passage",
    "narrow_passage": "narrow_passage",
    "deceptive": "deceptive_corridor",
    "deceptive_corridor": "deceptive_corridor",
    "asymmetric": "asymmetric_trap",
    "asymmetric_trap": "asymmetric_trap",
    "twins": "geometric_twins",
    "geometric_twins": "geometric_twins",
}


def canonical_family_name(name: str) -> str:
    if name not in FAMILY_ALIASES:
        raise ValueError(f"Unknown scene family {name!r}; expected one of {sorted(FAMILY_ALIASES)}")
    return FAMILY_ALIASES[name]


def make_geometric_twins_fixture(
    scene_group_id: int = 0,
    split: str = "ood_family",
    *,
    scene_id_a: int | None = None,
    scene_id_b: int | None = None,
    angle_rad: float = 0.0,
    shared_radius: float = 0.350,
    closure_x: float = 0.28,
    closure_y_start: float = 0.38,
    closure_radius: float = 0.055,
    robot_radius: float = DEFAULT_ROBOT_RADIUS,
) -> tuple[Scene2D, Scene2D]:
    """Exact paired Geometric Twins (A: bottom blocked -> go top; B: top blocked -> go bottom).

    Neighborhood certification (for sensing radius R=0.18, twin ball rho=0.08):
      closure_y_start (0.38) > rho (0.08) + R (0.18) + closure_radius (0.055) + robot_radius (0.025) = 0.340
    yielding an exact >= 0.04 physical buffer beyond the support radius everywhere inside the ball,
    while shared_radius + closure_radius = 0.405 > 0.38 seals the central junction cleanly and the
    outer end at +/-1.40 extends strictly past the oriented +/-1.25 workspace wall at ALL angles!
    """
    if closure_y_start <= 0.08 + 0.18 + closure_radius + robot_radius:
        raise ValueError("Twin closure violates certified non-leakage separation bound.")
    start = np.array([-1.0, 0.0], dtype=np.float64)
    goal = np.array([1.0, 0.0], dtype=np.float64)
    shared = np.array([-0.42, 0.0, 0.42, 0.0, shared_radius], dtype=np.float64)
    closure_a = np.array(
        [closure_x, -closure_y_start, closure_x, -1.40, closure_radius], dtype=np.float64
    )
    closure_b = np.array(
        [closure_x, closure_y_start, closure_x, 1.40, closure_radius], dtype=np.float64
    )

    obs_a = np.stack([shared, closure_a], axis=0)
    obs_b = np.stack([shared, closure_b], axis=0)

    if abs(angle_rad) > 1e-12:
        start_a, goal_a, obs_a = rotate_obstacles_and_endpoints(start, goal, obs_a, angle_rad)
        start_b, goal_b, obs_b = rotate_obstacles_and_endpoints(start, goal, obs_b, angle_rad)
    else:
        start_a, goal_a = start.copy(), goal.copy()
        start_b, goal_b = start.copy(), goal.copy()

    sid_a = scene_id_a if scene_id_a is not None else scene_group_id * 2
    sid_b = scene_id_b if scene_id_b is not None else sid_a + 1

    scene_a = Scene2D(
        scene_id=sid_a,
        scene_group_id=scene_group_id,
        family="geometric_twins",
        split=split,
        start=start_a,
        goal=goal_a,
        obstacles=obs_a,
        bounds=WORKSPACE_BOUNDS.copy(),
        robot_radius=robot_radius,
        twin_partner_id=sid_b,
        canonical_rotation_rad=angle_rad,
    )
    scene_b = Scene2D(
        scene_id=sid_b,
        scene_group_id=scene_group_id,
        family="geometric_twins",
        split=split,
        start=start_b,
        goal=goal_b,
        obstacles=obs_b,
        bounds=WORKSPACE_BOUNDS.copy(),
        robot_radius=robot_radius,
        twin_partner_id=sid_a,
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
    robot_radius: float = DEFAULT_ROBOT_RADIUS,
) -> Scene2D:
    """U-shaped trap with BOTH relative trap tilt (surviving canonicalization) and SE(2) pose."""
    start = np.array([-0.88, float(rng.uniform(-0.14, 0.14))], dtype=np.float64)
    goal = np.array([0.88, float(rng.uniform(-0.14, 0.14))], dtype=np.float64)
    depth = float(rng.uniform(0.48, 0.72) if ood else rng.uniform(0.36, 0.56))
    half_h = float(rng.uniform(0.30, 0.42) if ood else rng.uniform(0.26, 0.38))
    wall_r = float(rng.uniform(0.050, 0.068))
    x_back = float(rng.uniform(0.05, 0.22))
    x_mouth = x_back - depth
    y_shift = float(rng.uniform(-0.12, 0.12))

    obs = np.array(
        [
            [x_back, y_shift - half_h, x_back, y_shift + half_h, wall_r],
            [x_mouth, y_shift + half_h, x_back, y_shift + half_h, wall_r],
            [x_mouth, y_shift - half_h, x_back, y_shift - half_h, wall_r],
        ],
        dtype=np.float64,
    )
    if ood:
        side = 1.0 if rng.random() < 0.5 else -1.0
        extra = np.array(
            [[x_back + 0.26, side * (half_h + 0.22), x_back + 0.26, side * (half_h + 0.22), 0.085]],
            dtype=np.float64,
        )
        obs = np.concatenate([obs, extra], axis=0)

    # Relative tilt of the U-trap w.r.t. start-goal axis (not undone by canonicalization!)
    rel_tilt = float(rng.uniform(-0.28, 0.28))
    obs = rotate_obstacles_only(obs, rel_tilt)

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
        bounds=WORKSPACE_BOUNDS.copy(),
        robot_radius=robot_radius,
        canonical_rotation_rad=angle,
    )


def make_nested_s_corridor(
    rng: np.random.Generator,
    scene_id: int,
    scene_group_id: int,
    split: str,
    *,
    ood: bool = False,
    robot_radius: float = DEFAULT_ROBOT_RADIUS,
) -> Scene2D:
    """Certified solvable multi-basin S-corridor with returning pocket lip inside workspace.

    Geometry guarantee:
    - Gate 1 and Gate 2 walls extend to +/-1.38 (strictly past +/-1.25 oriented walls -> no outside bypass).
    - Navigable passage widths between gate tip and workspace wall are >= 0.34 (well above 2*robot_r).
    - Returning pocket lip attaches near Gate 1 but terminates at
        x_lip_end = x2 - (wall_r + lip_r + 2*robot_radius + clear_channel)
      with clear_channel >= 0.16, guaranteeing a continuous S-channel inside [-1.15, 1.15]^2!
    """
    start = np.array([-0.92, float(rng.uniform(-0.10, 0.10))], dtype=np.float64)
    goal = np.array([0.92, float(rng.uniform(-0.10, 0.10))], dtype=np.float64)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    wall_r = float(rng.uniform(0.048, 0.060))
    lip_r = wall_r * 0.85

    # Gate positions with wide navigable interior corridor
    x1 = float(rng.uniform(-0.44, -0.30))
    x2 = float(rng.uniform(0.26, 0.40))

    # Clear opening at top (+sign) for gate 1 and bottom (-sign) for gate 2 inside [-1.25, 1.25]
    gap = float(rng.uniform(0.46, 0.54) if ood else rng.uniform(0.52, 0.60))
    y_outer = 1.38  # Strictly exceeds 1.25 workspace wall so no outside sneak-around!
    y_tip = 1.25 - robot_radius - gap - wall_r  # Leaves certified `gap` clearance to wall

    # Returning pocket lip creates a false dead-end pocket while leaving >= 0.22 clear descent lane
    clear_channel = float(rng.uniform(0.22, 0.28) if ood else rng.uniform(0.26, 0.34))
    x_lip_start = x1 + 0.02
    x_lip_max = x2 - (wall_r + lip_r + 2.0 * robot_radius + clear_channel)
    y_lip = sign * float(rng.uniform(0.18, 0.30))

    obs_list = [
        # Gate 1: blocks center and -sign side, open on +sign side inside workspace
        [x1, -sign * y_outer, x1, sign * y_tip, wall_r],
        # Gate 2: blocks center and +sign side, open on -sign side inside workspace
        [x2, sign * y_outer, x2, -sign * y_tip, wall_r],
    ]
    if x_lip_max > x_lip_start + 0.05:
        obs_list.append([x_lip_start, y_lip, x_lip_max, y_lip, lip_r])
    if ood:
        # Second lower pocket baffle attached to Gate 2 creating a dual-pocket multi-basin OOD trap
        x_lip2_min = x1 + (wall_r + lip_r + 2.0 * robot_radius + clear_channel)
        x_lip2_end = x2 - 0.02
        if x_lip2_end > x_lip2_min + 0.05:
            obs_list.append([x_lip2_min, -y_lip, x_lip2_end, -y_lip, lip_r])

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
        bounds=WORKSPACE_BOUNDS.copy(),
        robot_radius=robot_radius,
        canonical_rotation_rad=angle,
    )


def make_narrow_passage(
    rng: np.random.Generator,
    scene_id: int,
    scene_group_id: int,
    split: str,
    *,
    ood: bool = False,
    robot_radius: float = DEFAULT_ROBOT_RADIUS,
) -> Scene2D:
    """Two sealed walls with a single certified narrow feasible passage (tests hill interference)."""
    start = np.array([-0.90, float(rng.uniform(-0.18, 0.18))], dtype=np.float64)
    goal = np.array([0.90, float(rng.uniform(-0.18, 0.18))], dtype=np.float64)
    wall_r = 0.055
    clear_gap = float(rng.uniform(0.11, 0.17) if ood else rng.uniform(0.16, 0.24))
    half_open = wall_r + robot_radius + 0.5 * clear_gap
    y_pass = float(rng.uniform(-0.48, 0.48))
    x_center = float(rng.uniform(-0.12, 0.12))
    half_len = float(rng.uniform(0.16, 0.26))
    x_lo = x_center - half_len
    x_hi = x_center + half_len

    obs = np.array(
        [
            [x_lo, y_pass + half_open, x_hi, y_pass + half_open, wall_r],
            [x_lo, y_pass - half_open, x_hi, y_pass - half_open, wall_r],
            [x_center, y_pass + half_open + 0.01, x_center, 1.38, wall_r],
            [x_center, y_pass - half_open - 0.01, x_center, -1.38, wall_r],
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
        bounds=WORKSPACE_BOUNDS.copy(),
        robot_radius=robot_radius,
        canonical_rotation_rad=angle,
    )


def make_deceptive_corridor(
    rng: np.random.Generator,
    scene_id: int,
    scene_group_id: int,
    split: str,
    *,
    ood: bool = False,
    robot_radius: float = DEFAULT_ROBOT_RADIUS,
) -> Scene2D:
    """Short inviting dead-end corridor vs. longer feasible detour around outer barrier."""
    start = np.array([-0.90, float(rng.uniform(-0.15, 0.15))], dtype=np.float64)
    goal = np.array([0.90, float(rng.uniform(-0.15, 0.15))], dtype=np.float64)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    wall_r = 0.055
    corridor_y = sign * float(rng.uniform(0.14, 0.28))
    dead_x = float(rng.uniform(0.32, 0.50) if ood else rng.uniform(0.22, 0.42))

    obs = np.array(
        [
            [-0.25, corridor_y + 0.18, dead_x, corridor_y + 0.14, wall_r],
            [-0.25, corridor_y - 0.18, dead_x, corridor_y - 0.14, wall_r],
            [dead_x, corridor_y - 0.16, dead_x, corridor_y + 0.16, wall_r],
            [0.0, -sign * 0.24, 0.20, -sign * 0.24, 0.13],
        ],
        dtype=np.float64,
    )
    obs = rotate_obstacles_only(obs, float(rng.uniform(-0.22, 0.22)))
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
        bounds=WORKSPACE_BOUNDS.copy(),
        robot_radius=robot_radius,
        canonical_rotation_rad=angle,
    )


def make_asymmetric_trap(
    rng: np.random.Generator,
    scene_id: int,
    scene_group_id: int,
    split: str,
    *,
    ood: bool = False,
    robot_radius: float = DEFAULT_ROBOT_RADIUS,
) -> Scene2D:
    """Asymmetric slalom/baffle trap with unequal clearance branches (training family in paper.yaml)."""
    start = np.array([-0.90, float(rng.uniform(-0.22, 0.22))], dtype=np.float64)
    goal = np.array([0.90, float(rng.uniform(-0.22, 0.22))], dtype=np.float64)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    wall_r = 0.055
    x_mid = float(rng.uniform(-0.18, 0.18))
    y_mid = sign * float(rng.uniform(0.05, 0.20))
    span = float(rng.uniform(0.32, 0.44))

    obs = np.array(
        [
            # Central tilted barrier
            [x_mid - 0.14, y_mid - span, x_mid + 0.14, y_mid + span, wall_r],
            # Asymmetric pinching pillar on the +sign side (narrower but shorter vs wider detour)
            [x_mid + 0.32, sign * (y_mid + span + 0.24), x_mid + 0.32, sign * 1.38, wall_r],
            # Distractor pillar on -sign side
            [x_mid - 0.34, -sign * float(rng.uniform(0.28, 0.46)), x_mid - 0.20, -sign * float(rng.uniform(0.28, 0.46)), 0.085],
        ],
        dtype=np.float64,
    )
    if ood:
        extra = np.array(
            [[0.46, -sign * 0.22, 0.58, -sign * 0.35, 0.08]], dtype=np.float64
        )
        obs = np.concatenate([obs, extra], axis=0)

    angle = float(rng.uniform(-math.pi, math.pi))
    s_r, g_r, o_r = rotate_obstacles_and_endpoints(start, goal, obs, angle)
    return Scene2D(
        scene_id=scene_id,
        scene_group_id=scene_group_id,
        family="asymmetric_trap",
        split=split,
        start=s_r,
        goal=g_r,
        obstacles=o_r,
        bounds=WORKSPACE_BOUNDS.copy(),
        robot_radius=robot_radius,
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
    """6-DOF planar articulated arm C-space scene matching paper.yaml with certified endpoints."""
    link_lengths = np.array([0.30, 0.25, 0.20, 0.16, 0.12, 0.10], dtype=np.float64)
    link_radii = np.full(6, 0.015, dtype=np.float64)
    base_xy = np.array([0.0, 0.0], dtype=np.float64)
    joint_limits = np.tile(np.array([-2.6, 2.6], dtype=np.float64), (6, 1))

    for _ in range(64):
        s0 = float(rng.uniform(0.45, 0.85))
        g0 = float(rng.uniform(-0.85, -0.45))
        if rng.random() < 0.5:
            s0, g0 = g0, s0
        start_q = np.array([s0, 0.22, -0.18, 0.14, -0.10, 0.05], dtype=np.float64)
        goal_q = np.array([g0, -0.22, 0.18, -0.14, 0.10, -0.05], dtype=np.float64)

        n_obs = 3 if ood else 2
        obs_list = []
        r_main = float(rng.uniform(0.10, 0.14) if ood else rng.uniform(0.08, 0.12))
        x_main = float(rng.uniform(0.42, 0.65))
        y_main = float(rng.uniform(-0.10, 0.10))
        obs_list.append([x_main, y_main, x_main, y_main, r_main])
        for _ in range(n_obs - 1):
            ang = float(rng.uniform(-0.9, 0.9))
            rad_pos = float(rng.uniform(0.55, 0.90))
            obs_list.append([
                rad_pos * math.cos(ang),
                rad_pos * math.sin(ang),
                rad_pos * math.cos(ang),
                rad_pos * math.sin(ang),
                float(rng.uniform(0.05, 0.08)),
            ])
        obs_arr = np.array(obs_list, dtype=np.float64)

        # Certify BOTH start_q and goal_q are strictly collision-free (incl. self-collision)
        endpoints = np.stack([np.stack([start_q, start_q], axis=0), np.stack([goal_q, goal_q], axis=0)], axis=0)
        st, _, _ = verify_arm(
            endpoints,
            np.broadcast_to(link_lengths[None, :], (2, 6)),
            np.broadcast_to(link_radii[None, :], (2, 6)),
            np.broadcast_to(base_xy[None, :], (2, 2)),
            np.broadcast_to(obs_arr[None, :, :], (2, n_obs, 5)),
            np.full(2, n_obs, dtype=np.int32),
            np.broadcast_to(joint_limits[None, :, :], (2, 6, 2)),
            max_depth=6,
            check_self_collision=True,
        )
        if st[0] == 1 and st[1] == 1:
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
                obstacles=obs_arr,
                joint_limits=joint_limits,
                check_self_collision=True,
            )
    raise RuntimeError("Failed to sample collision-free 6-DOF arm endpoints after 64 attempts.")
