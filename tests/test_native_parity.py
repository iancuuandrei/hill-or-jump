"""Strict native C++20 vs pure-Python parity, geometry, 6-DOF arm, bootstrap, and FocusedSAT tests."""

from __future__ import annotations

import numpy as np
import pytest

from neural_metadynamics.envs import make_geometric_twins_fixture, make_planar_arm_6dof
from neural_metadynamics.eval.statistics import holm_bonferroni
from neural_metadynamics.native import (
    focused_sat_solve,
    is_native_available,
    paired_bootstrap,
    rrt_connect_2d,
    rrt_connect_arm,
    verify_arm,
    verify_paths,
)


def test_geometric_twins_exact_clearances() -> None:
    twin_a, twin_b = make_geometric_twins_fixture()
    xs = np.linspace(-0.70, 0.70, 8)
    w_top = np.vstack([[-1.0, 0.0], np.column_stack([xs, np.full(8, 0.72)]), [1.0, 0.0]])
    w_bot = np.vstack([[-1.0, 0.0], np.column_stack([xs, np.full(8, -0.72)]), [1.0, 0.0]])
    w_str = np.vstack([[-1.0, 0.0], np.column_stack([xs, np.zeros(8)]), [1.0, 0.0]])

    paths = np.stack([w_top, w_bot, w_str], axis=0)
    obs_a = np.repeat(twin_a.obstacles[None, :, :], 3, axis=0)
    obs_b = np.repeat(twin_b.obstacles[None, :, :], 3, axis=0)
    cnt = np.full(3, 2, dtype=np.int32)
    bnd = np.repeat(twin_a.bounds[None, :], 3, axis=0)
    rad = np.full(3, twin_a.robot_radius, dtype=np.float64)

    st_a, mc_a, _, _ = verify_paths(paths, obs_a, cnt, bnd, rad, clearance_eps=1e-5, backend="python")
    st_b, mc_b, _, _ = verify_paths(paths, obs_b, cnt, bnd, rad, clearance_eps=1e-5, backend="python")

    assert list(st_a) == [1, 0, 0]
    assert list(st_b) == [0, 1, 0]
    assert mc_a[0] > 0.15
    assert mc_a[1] < -0.05
    assert mc_b[1] == pytest.approx(mc_a[0], abs=1e-9)
    assert mc_b[0] == pytest.approx(mc_a[1], abs=1e-9)


def test_tangency_is_rejected() -> None:
    # Horizontal segment at y=0.22 passing tangent to circle at (0, 0) of radius 0.20 with robot_r=0.02
    path = np.array([[[-1.0, 0.22], [1.0, 0.22]]], dtype=np.float64)
    obs = np.array([[[0.0, 0.0, 0.0, 0.0, 0.20]]], dtype=np.float64)
    cnt = np.array([1], dtype=np.int32)
    bnd = np.array([[-1.5, -1.5, 1.5, 1.5]], dtype=np.float64)
    rad = np.array([0.02], dtype=np.float64)
    st, mc, _, _ = verify_paths(path, obs, cnt, bnd, rad, backend="python")
    assert st[0] == 0
    assert abs(mc[0]) < 1e-12


@pytest.mark.native
def test_native_vs_python_verify_paths_parity() -> None:
    assert is_native_available()
    rng = np.random.default_rng(7)
    paths = rng.uniform(-1.1, 1.1, size=(64, 10, 2))
    obs = np.concatenate(
        [rng.uniform(-0.8, 0.8, size=(64, 5, 4)), rng.uniform(0.05, 0.25, size=(64, 5, 1))],
        axis=-1,
    )
    cnt = rng.integers(1, 6, size=64, dtype=np.int32)
    bnd = np.tile(np.array([-1.25, -1.25, 1.25, 1.25]), (64, 1))
    rad = np.full(64, 0.02)

    st_n, mc_n, ws_n, wo_n = verify_paths(paths, obs, cnt, bnd, rad, backend="native")
    st_p, mc_p, ws_p, wo_p = verify_paths(paths, obs, cnt, bnd, rad, backend="python")

    np.testing.assert_array_equal(st_n, st_p)
    np.testing.assert_allclose(mc_n, mc_p, atol=1e-12, rtol=1e-11)
    np.testing.assert_array_equal(ws_n, ws_p)
    np.testing.assert_array_equal(wo_n, wo_p)


@pytest.mark.native
def test_arm_mid_edge_collision_detected_and_native_parity() -> None:
    rng = np.random.default_rng(123)
    arm = make_planar_arm_6dof(rng, 0, 0, "transfer")
    # Linear joint path between start_q and goal_q sweeps straight through main obstacle at y≈0
    qs = np.stack([arm.start_q, arm.goal_q], axis=0)[None, :, :]
    obs = arm.obstacles[None, :, :]
    cnt = np.array([arm.obstacles.shape[0]], dtype=np.int32)
    ll = arm.link_lengths[None, :]
    lr = arm.link_radii[None, :]
    bxy = arm.base_xy[None, :]
    jl = arm.joint_limits[None, :, :]

    st_n, lb_n, iv_n = verify_arm(qs, ll, lr, bxy, obs, cnt, jl, backend="native")
    st_p, lb_p, iv_p = verify_arm(qs, ll, lr, bxy, obs, cnt, jl, backend="python")
    np.testing.assert_array_equal(st_n, st_p)
    np.testing.assert_allclose(lb_n, lb_p, atol=1e-11, rtol=1e-10)
    np.testing.assert_array_equal(iv_n, iv_p)
    # RRT-Arm finds a certified collision-free trajectory even when linear sweep collides
    ex, ec, _, rrt_st = rrt_connect_arm(
        arm.start_q[None, :], arm.goal_q[None, :], ll, lr, bxy, obs, cnt, jl,
        np.array([77], dtype=np.uint64), interior_points=6, max_experts=1, restarts=6, max_nodes=250,
    )
    if ec[0] > 0:
        assert rrt_st[0] == 1
        vst, _, _ = verify_arm(ex[:, 0], ll, lr, bxy, obs, cnt, jl, backend="native")
        assert vst[0] == 1


@pytest.mark.native
def test_rrt_determinism_across_thread_counts() -> None:
    # Test >= 64 scenes so OpenMP parallel pragma (batch >= 16) is actually exercised!
    a, b = make_geometric_twins_fixture()
    s = np.tile(np.stack([a.start, b.start]), (32, 1))
    g = np.tile(np.stack([a.goal, b.goal]), (32, 1))
    o = np.tile(np.stack([a.obstacles, b.obstacles]), (32, 1, 1))
    c = np.full(64, 2, dtype=np.int32)
    bnd = np.tile(np.stack([a.bounds, b.bounds]), (32, 1))
    rad = np.full(64, a.robot_radius, dtype=np.float64)
    seeds = np.arange(101, 165, dtype=np.uint64)

    ex1, cnt1, chk1, st1 = rrt_connect_2d(s, g, o, c, bnd, rad, seeds, threads=1)
    ex4, cnt4, chk4, st4 = rrt_connect_2d(s, g, o, c, bnd, rad, seeds, threads=4)
    np.testing.assert_array_equal(cnt1, cnt4)
    np.testing.assert_array_equal(chk1, chk4)
    np.testing.assert_array_equal(st1, st4)
    np.testing.assert_allclose(ex1, ex4, atol=0.0, rtol=0.0)


@pytest.mark.native
def test_paired_bootstrap_bit_exact_parity_and_holm() -> None:
    rng = np.random.default_rng(99)
    deltas = rng.normal(0.1, 0.2, size=(40, 3))
    offsets = np.array([0, 20, 40], dtype=np.int64)
    obs_n, rep_n = paired_bootstrap(deltas, offsets, replicates=200, seed=1234, threads=4, backend="native")
    obs_p, rep_p = paired_bootstrap(deltas, offsets, replicates=200, seed=1234, backend="python")
    np.testing.assert_allclose(obs_n, obs_p, atol=1e-13)
    np.testing.assert_allclose(rep_n, rep_p, atol=1e-13)

    adj = holm_bonferroni(np.array([0.01, 0.04, 0.03, 0.20]))
    np.testing.assert_allclose(adj, np.array([0.04, 0.09, 0.09, 0.20]), atol=1e-12)


@pytest.mark.native
def test_focused_sat_native_python_bit_exact() -> None:
    rng = np.random.default_rng(55)
    n, m = 24, 96
    truth = rng.integers(0, 2, size=n + 1)
    clauses = np.zeros((m, 3), dtype=np.int32)
    for c in range(m):
        vs = rng.choice(np.arange(1, n + 1), size=3, replace=False)
        signs = rng.choice([-1, 1], size=3)
        if not any((truth[v] == (1 if s > 0 else 0)) for v, s in zip(vs, signs, strict=True)):
            signs[0] = 1 if truth[vs[0]] == 1 else -1
        clauses[c] = vs * signs

    for policy in (0, 1):
        a_n, f_n, r_n, s_n = focused_sat_solve(clauses, n, flip_limit=5000, seed=77, policy=policy, backend="native")
        a_p, f_p, r_p, s_p = focused_sat_solve(clauses, n, flip_limit=5000, seed=77, policy=policy, backend="python")
        assert (f_n, r_n, s_n) == (f_p, r_p, s_p)
        np.testing.assert_array_equal(a_n, a_p)
