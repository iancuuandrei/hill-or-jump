"""ctypes bindings to the zero-dependency C++20 + OpenMP native engine with strict fallback."""

from __future__ import annotations

import contextlib
import ctypes
import os
import platform
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from neural_metadynamics.native.reference import (
    BackendMode,
    focused_sat_python,
    paired_bootstrap_python,
    verify_arm_python,
    verify_paths_box_python,
    verify_paths_python,
)

EXPECTED_ABI_VERSION = 0x00020000

_C_LIB: ctypes.CDLL | None = None
_DLL_HANDLES: list[Any] = []


def _default_library_path() -> Path:
    repo_root = Path(__file__).resolve().parents[3]
    ext = ".dll" if platform.system() == "Windows" else ".so"
    prefix = "" if platform.system() == "Windows" else "lib"
    return repo_root / "native" / f"{prefix}nmd_native{ext}"


def _register_windows_dll_dirs(lib_path: Path) -> None:
    if platform.system() != "Windows":
        return
    add_dll = getattr(os, "add_dll_directory", None)
    if add_dll is None:
        return
    seen: set[Path] = set()
    dirs: list[Path] = [lib_path.parent]
    for tool in ("g++", "clang++"):
        located = shutil.which(tool)
        if located:
            dirs.append(Path(located).resolve().parent)
    for p in os.environ.get("PATH", "").split(";"):
        if not p:
            continue
        pp = Path(p)
        low = p.lower()
        if any(k in low for k in ("mingw", "ucrt", "msys", "strawberry")) or (
            pp.is_dir() and (pp / "libgomp-1.dll").exists()
        ):
            dirs.append(pp)
    for d in dirs:
        if d.is_dir() and d not in seen:
            seen.add(d)
            with contextlib.suppress(OSError):
                _DLL_HANDLES.append(add_dll(str(d)))


def load_native_lib(*, required: bool = False) -> ctypes.CDLL | None:
    global _C_LIB
    if _C_LIB is not None:
        return _C_LIB
    lib_path = _default_library_path()
    if not lib_path.exists():
        if required:
            raise RuntimeError(
                f"Native library not found at {lib_path}. Run `python native/build_native.py`."
            )
        return None
    _register_windows_dll_dirs(lib_path)
    try:
        lib = ctypes.CDLL(str(lib_path))
    except OSError as exc:
        if required:
            raise RuntimeError(f"Failed loading native library {lib_path}: {exc}") from exc
        return None

    lib.nmd_abi_version.argtypes = []
    lib.nmd_abi_version.restype = ctypes.c_uint32
    lib.nmd_last_error.argtypes = []
    lib.nmd_last_error.restype = ctypes.c_char_p

    abi = int(lib.nmd_abi_version())
    if abi != EXPECTED_ABI_VERSION:
        msg = f"ABI mismatch: expected {EXPECTED_ABI_VERSION:#x}, got {abi:#x}"
        if required:
            raise RuntimeError(msg)
        return None

    c_d_p = ctypes.POINTER(ctypes.c_double)
    c_f_p = ctypes.POINTER(ctypes.c_float)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)

    lib.nmd_verify_paths_v1.argtypes = [
        c_d_p, c_d_p, c_i32_p, c_d_p, c_d_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_u8_p, c_d_p, c_i32_p, c_i32_p,
    ]
    lib.nmd_verify_paths_v1.restype = ctypes.c_int32

    lib.nmd_verify_paths_v2.argtypes = [
        c_d_p, c_d_p, c_i32_p, c_d_p, c_d_p, c_d_p, ctypes.c_double,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_u8_p, c_d_p, c_i32_p, c_i32_p,
    ]
    lib.nmd_verify_paths_v2.restype = ctypes.c_int32

    lib.nmd_verify_paths_box_v1.argtypes = [
        c_d_p, c_d_p, c_i32_p, c_d_p, c_d_p, ctypes.c_double,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_u8_p, c_d_p, c_i32_p, c_i32_p,
    ]
    lib.nmd_verify_paths_box_v1.restype = ctypes.c_int32

    lib.nmd_synthesize_negatives_v1.argtypes = [
        c_f_p, c_d_p, c_d_p, c_d_p, c_i32_p, c_d_p, c_d_p, c_d_p, c_u64_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_int32,
        c_f_p, c_u8_p,
    ]
    lib.nmd_synthesize_negatives_v1.restype = ctypes.c_int32

    lib.nmd_verify_arm_v1.argtypes = [
        c_d_p, c_d_p, c_d_p, c_d_p, c_d_p, c_i32_p, c_d_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_uint8, ctypes.c_int32,
        c_u8_p, c_d_p, c_i64_p,
    ]
    lib.nmd_verify_arm_v1.restype = ctypes.c_int32

    lib.nmd_rrt_connect_v1.argtypes = [
        c_d_p, c_d_p, c_d_p, c_i32_p, c_d_p, c_d_p, c_u64_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_int32,
        c_d_p, c_i32_p, c_i64_p, c_u8_p,
    ]
    lib.nmd_rrt_connect_v1.restype = ctypes.c_int32

    lib.nmd_rrt_arm_v1.argtypes = [
        c_d_p, c_d_p, c_d_p, c_d_p, c_d_p, c_d_p, c_i32_p, c_d_p, c_u64_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_uint8, ctypes.c_int32,
        c_d_p, c_i32_p, c_i64_p, c_u8_p,
    ]
    lib.nmd_rrt_arm_v1.restype = ctypes.c_int32

    lib.nmd_paired_bootstrap_v1.argtypes = [
        c_d_p, c_i64_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint64, ctypes.c_int32,
        c_d_p, c_d_p,
    ]
    lib.nmd_paired_bootstrap_v1.restype = ctypes.c_int32

    lib.nmd_focused_sat_v1.argtypes = [
        c_i32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int64,
        ctypes.c_uint64, ctypes.c_int32,
        c_u8_p, c_i64_p, c_i32_p, c_u8_p,
    ]
    lib.nmd_focused_sat_v1.restype = ctypes.c_int32

    _C_LIB = lib
    return lib


def is_native_available() -> bool:
    return load_native_lib(required=False) is not None


def _check_rc(lib: ctypes.CDLL, rc: int, fn_name: str) -> None:
    if rc != 0:
        err = lib.nmd_last_error()
        msg = err.decode("utf-8", errors="replace") if err else ""
        raise RuntimeError(f"{fn_name} failed with code {rc}: {msg}")


def verify_paths(
    paths: NDArray[np.float64],
    obstacles: NDArray[np.float64],
    obstacle_counts: NDArray[np.int32],
    bounds: NDArray[np.float64],
    robot_radii: NDArray[np.float64],
    *,
    frame_angles: NDArray[np.float64] | None = None,
    clearance_eps: float = 0.0,
    threads: int = 0,
    backend: BackendMode = "auto",
) -> tuple[NDArray[np.uint8], NDArray[np.float64], NDArray[np.int32], NDArray[np.int32]]:
    paths_c = np.ascontiguousarray(paths, dtype=np.float64)
    obs_c = np.ascontiguousarray(obstacles, dtype=np.float64)
    cnt_c = np.ascontiguousarray(obstacle_counts, dtype=np.int32)
    bnd_c = np.ascontiguousarray(bounds, dtype=np.float64)
    rad_c = np.ascontiguousarray(robot_radii, dtype=np.float64)
    ang_c = np.ascontiguousarray(frame_angles, dtype=np.float64) if frame_angles is not None else None

    if paths_c.ndim != 3 or paths_c.shape[2] != 2:
        raise ValueError(f"paths must have shape [B, P, 2], got {paths_c.shape}")
    batch, points, _ = paths_c.shape
    if cnt_c.shape != (batch,) or bnd_c.shape != (batch, 4) or rad_c.shape != (batch,):
        raise ValueError("Mismatched batch shapes in verify_paths")
    if ang_c is not None and ang_c.shape != (batch,):
        raise ValueError(f"frame_angles must have shape ({batch},), got {ang_c.shape}")

    if backend == "python":
        return verify_paths_python(
            paths_c, obs_c, cnt_c, bnd_c, rad_c, frame_angles=ang_c, clearance_eps=clearance_eps
        )
    lib = load_native_lib(required=(backend == "native"))
    if lib is None:
        return verify_paths_python(
            paths_c, obs_c, cnt_c, bnd_c, rad_c, frame_angles=ang_c, clearance_eps=clearance_eps
        )

    max_obs = int(obs_c.shape[1]) if obs_c.ndim == 3 else 0
    status = np.zeros(batch, dtype=np.uint8)
    min_c = np.zeros(batch, dtype=np.float64)
    w_seg = np.zeros(batch, dtype=np.int32)
    w_obs = np.zeros(batch, dtype=np.int32)

    rc = int(lib.nmd_verify_paths_v2(
        paths_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        obs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if max_obs > 0 else None,
        cnt_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        bnd_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ang_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if ang_c is not None else None,
        rad_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        float(clearance_eps),
        batch, points, max_obs, threads,
        status.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        min_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        w_seg.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        w_obs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    ))
    _check_rc(lib, rc, "nmd_verify_paths_v2")
    return status, min_c, w_seg, w_obs


def verify_paths_box(
    paths: NDArray[np.float64],
    boxes: NDArray[np.float64],
    box_counts: NDArray[np.int32],
    bounds: NDArray[np.float64],
    robot_radii: NDArray[np.float64],
    *,
    clearance_eps: float = 1e-5,
    threads: int = 0,
    backend: BackendMode = "auto",
) -> tuple[NDArray[np.uint8], NDArray[np.float64], NDArray[np.int32], NDArray[np.int32]]:
    """Exact continuous segment-to-AABB box verifier (OGBench PointMaze wall grids)."""
    paths_c = np.ascontiguousarray(paths, dtype=np.float64)
    box_c = np.ascontiguousarray(boxes, dtype=np.float64)
    cnt_c = np.ascontiguousarray(box_counts, dtype=np.int32)
    bnd_c = np.ascontiguousarray(bounds, dtype=np.float64)
    rad_c = np.ascontiguousarray(robot_radii, dtype=np.float64)

    if paths_c.ndim != 3 or paths_c.shape[2] != 2:
        raise ValueError(f"paths must have shape [B, P, 2], got {paths_c.shape}")
    batch, points, _ = paths_c.shape
    if cnt_c.shape != (batch,) or bnd_c.shape != (batch, 4) or rad_c.shape != (batch,):
        raise ValueError("Mismatched batch shapes in verify_paths_box")

    if backend == "python":
        return verify_paths_box_python(paths_c, box_c, cnt_c, bnd_c, rad_c, clearance_eps=clearance_eps)
    lib = load_native_lib(required=(backend == "native"))
    if lib is None:
        return verify_paths_box_python(paths_c, box_c, cnt_c, bnd_c, rad_c, clearance_eps=clearance_eps)

    max_boxes = int(box_c.shape[1]) if box_c.ndim == 3 else 0
    status = np.zeros(batch, dtype=np.uint8)
    min_c = np.zeros(batch, dtype=np.float64)
    w_seg = np.zeros(batch, dtype=np.int32)
    w_box = np.zeros(batch, dtype=np.int32)

    rc = int(lib.nmd_verify_paths_box_v1(
        paths_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        box_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if max_boxes > 0 else None,
        cnt_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        bnd_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        rad_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        float(clearance_eps),
        batch, points, max_boxes, threads,
        status.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        min_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        w_seg.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        w_box.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    ))
    _check_rc(lib, rc, "nmd_verify_paths_box_v1")
    return status, min_c, w_seg, w_box


def synthesize_negatives(
    clean_z: NDArray[np.float32],
    starts: NDArray[np.float64],
    goals: NDArray[np.float64],
    obstacles: NDArray[np.float64],
    obstacle_counts: NDArray[np.int32],
    bounds: NDArray[np.float64],
    robot_radii: NDArray[np.float64],
    seeds: NDArray[np.uint64],
    *,
    frame_angles: NDArray[np.float64] | None = None,
    num_negatives: int = 4,
    residual_bound: float = 1.20,
    clearance_eps: float = 1e-5,
    threads: int = 0,
) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
    """Fast C++20/OpenMP deterministic root-keyed verified colliding negative synthesizer."""
    lib = load_native_lib(required=True)
    assert lib is not None
    cz_c = np.ascontiguousarray(clean_z, dtype=np.float32)
    s_c = np.ascontiguousarray(starts, dtype=np.float64)
    g_c = np.ascontiguousarray(goals, dtype=np.float64)
    o_c = np.ascontiguousarray(obstacles, dtype=np.float64)
    oc_c = np.ascontiguousarray(obstacle_counts, dtype=np.int32)
    b_c = np.ascontiguousarray(bounds, dtype=np.float64)
    r_c = np.ascontiguousarray(robot_radii, dtype=np.float64)
    sd_c = np.ascontiguousarray(seeds, dtype=np.uint64)
    ang_c = np.ascontiguousarray(frame_angles, dtype=np.float64) if frame_angles is not None else None

    batch, k_pts, _ = cz_c.shape
    max_obs = int(o_c.shape[1]) if o_c.ndim == 3 else 0
    neg_z = np.zeros((batch, num_negatives, k_pts, 2), dtype=np.float32)
    neg_mask = np.zeros((batch, num_negatives), dtype=np.uint8)

    if batch == 0 or num_negatives == 0:
        return neg_z, neg_mask

    rc = int(lib.nmd_synthesize_negatives_v1(
        cz_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        s_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        g_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        o_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if max_obs > 0 else None,
        oc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ang_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if ang_c is not None else None,
        r_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        sd_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        batch, max_obs, k_pts, num_negatives,
        float(residual_bound), float(clearance_eps), threads,
        neg_z.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        neg_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    ))
    _check_rc(lib, rc, "nmd_synthesize_negatives_v1")
    return neg_z, neg_mask


def verify_arm(
    joint_paths: NDArray[np.float64],
    link_lengths: NDArray[np.float64],
    link_radii: NDArray[np.float64],
    base_xy: NDArray[np.float64],
    obstacles: NDArray[np.float64],
    obstacle_counts: NDArray[np.int32],
    joint_limits: NDArray[np.float64],
    *,
    max_depth: int = 12,
    numerical_margin: float = 1e-6,
    check_self_collision: bool = True,
    threads: int = 0,
    backend: BackendMode = "auto",
) -> tuple[NDArray[np.uint8], NDArray[np.float64], NDArray[np.int64]]:
    qp = np.ascontiguousarray(joint_paths, dtype=np.float64)
    ll = np.ascontiguousarray(link_lengths, dtype=np.float64)
    lr = np.ascontiguousarray(link_radii, dtype=np.float64)
    bxy = np.ascontiguousarray(base_xy, dtype=np.float64)
    ob = np.ascontiguousarray(obstacles, dtype=np.float64)
    oc = np.ascontiguousarray(obstacle_counts, dtype=np.int32)
    jl = np.ascontiguousarray(joint_limits, dtype=np.float64)

    if backend == "python":
        return verify_arm_python(
            qp, ll, lr, bxy, ob, oc, jl,
            max_depth=max_depth, numerical_margin=numerical_margin,
            check_self_collision=check_self_collision,
        )
    lib = load_native_lib(required=(backend == "native"))
    if lib is None:
        return verify_arm_python(
            qp, ll, lr, bxy, ob, oc, jl,
            max_depth=max_depth, numerical_margin=numerical_margin,
            check_self_collision=check_self_collision,
        )

    batch, points, _ = qp.shape
    max_obs = int(ob.shape[1]) if ob.ndim == 3 else 0
    status = np.zeros(batch, dtype=np.uint8)
    clb = np.zeros(batch, dtype=np.float64)
    iv = np.zeros(batch, dtype=np.int64)

    rc = int(lib.nmd_verify_arm_v1(
        qp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ll.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        lr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bxy.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ob.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if max_obs > 0 else None,
        oc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        jl.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        batch, points, max_obs, max_depth, numerical_margin,
        1 if check_self_collision else 0, threads,
        status.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        clb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        iv.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    ))
    _check_rc(lib, rc, "nmd_verify_arm_v1")
    return status, clb, iv


def rrt_connect_2d(
    starts: NDArray[np.float64],
    goals: NDArray[np.float64],
    obstacles: NDArray[np.float64],
    obstacle_counts: NDArray[np.int32],
    bounds: NDArray[np.float64],
    robot_radii: NDArray[np.float64],
    seeds: NDArray[np.uint64],
    *,
    interior_points: int = 8,
    max_experts: int = 4,
    restarts: int = 16,
    max_nodes: int = 400,
    shortcut_attempts: int = 64,
    step_size: float = 0.22,
    goal_bias: float = 0.05,
    threads: int = 0,
) -> tuple[NDArray[np.float64], NDArray[np.int32], NDArray[np.int64], NDArray[np.uint8]]:
    lib = load_native_lib(required=True)
    assert lib is not None
    s_c = np.ascontiguousarray(starts, dtype=np.float64)
    g_c = np.ascontiguousarray(goals, dtype=np.float64)
    o_c = np.ascontiguousarray(obstacles, dtype=np.float64)
    oc_c = np.ascontiguousarray(obstacle_counts, dtype=np.int32)
    b_c = np.ascontiguousarray(bounds, dtype=np.float64)
    r_c = np.ascontiguousarray(robot_radii, dtype=np.float64)
    sd_c = np.ascontiguousarray(seeds, dtype=np.uint64)

    batch = int(s_c.shape[0])
    max_obs = int(o_c.shape[1]) if o_c.ndim == 3 else 0
    experts = np.zeros((batch, max_experts, interior_points + 2, 2), dtype=np.float64)
    counts = np.zeros(batch, dtype=np.int32)
    checks = np.zeros(batch, dtype=np.int64)
    status = np.zeros(batch, dtype=np.uint8)

    rc = int(lib.nmd_rrt_connect_v1(
        s_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        g_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        o_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if max_obs > 0 else None,
        oc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        r_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        sd_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        batch, max_obs, interior_points, max_experts, restarts, max_nodes, shortcut_attempts,
        step_size, goal_bias, threads,
        experts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        checks.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        status.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    ))
    _check_rc(lib, rc, "nmd_rrt_connect_v1")
    return experts, counts, checks, status


def rrt_connect_arm(
    starts: NDArray[np.float64],
    goals: NDArray[np.float64],
    link_lengths: NDArray[np.float64],
    link_radii: NDArray[np.float64],
    base_xy: NDArray[np.float64],
    obstacles: NDArray[np.float64],
    obstacle_counts: NDArray[np.int32],
    joint_limits: NDArray[np.float64],
    seeds: NDArray[np.uint64],
    *,
    interior_points: int = 8,
    max_experts: int = 4,
    restarts: int = 12,
    max_nodes: int = 400,
    shortcut_attempts: int = 48,
    max_depth: int = 10,
    step_size: float = 0.35,
    goal_bias: float = 0.08,
    numerical_margin: float = 1e-6,
    check_self_collision: bool = True,
    threads: int = 0,
) -> tuple[NDArray[np.float64], NDArray[np.int32], NDArray[np.int64], NDArray[np.uint8]]:
    lib = load_native_lib(required=True)
    assert lib is not None
    s_c = np.ascontiguousarray(starts, dtype=np.float64)
    g_c = np.ascontiguousarray(goals, dtype=np.float64)
    ll_c = np.ascontiguousarray(link_lengths, dtype=np.float64)
    lr_c = np.ascontiguousarray(link_radii, dtype=np.float64)
    bxy_c = np.ascontiguousarray(base_xy, dtype=np.float64)
    o_c = np.ascontiguousarray(obstacles, dtype=np.float64)
    oc_c = np.ascontiguousarray(obstacle_counts, dtype=np.int32)
    jl_c = np.ascontiguousarray(joint_limits, dtype=np.float64)
    sd_c = np.ascontiguousarray(seeds, dtype=np.uint64)

    batch = int(s_c.shape[0])
    max_obs = int(o_c.shape[1]) if o_c.ndim == 3 else 0
    experts = np.zeros((batch, max_experts, interior_points + 2, 6), dtype=np.float64)
    counts = np.zeros(batch, dtype=np.int32)
    checks = np.zeros(batch, dtype=np.int64)
    status = np.zeros(batch, dtype=np.uint8)

    rc = int(lib.nmd_rrt_arm_v1(
        s_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        g_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ll_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        lr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bxy_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        o_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if max_obs > 0 else None,
        oc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        jl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        sd_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        batch, max_obs, interior_points, max_experts, restarts, max_nodes, shortcut_attempts,
        max_depth, step_size, goal_bias, numerical_margin,
        1 if check_self_collision else 0, threads,
        experts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        checks.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        status.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    ))
    _check_rc(lib, rc, "nmd_rrt_arm_v1")
    return experts, counts, checks, status


def paired_bootstrap(
    paired_deltas: NDArray[np.float64],
    stratum_offsets: NDArray[np.int64],
    *,
    replicates: int = 10000,
    seed: int = 20261224,
    threads: int = 0,
    backend: BackendMode = "auto",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    pd_c = np.ascontiguousarray(paired_deltas, dtype=np.float64)
    so_c = np.ascontiguousarray(stratum_offsets, dtype=np.int64)
    if backend == "python":
        return paired_bootstrap_python(pd_c, so_c, replicates, seed)
    lib = load_native_lib(required=(backend == "native"))
    if lib is None:
        return paired_bootstrap_python(pd_c, so_c, replicates, seed)

    groups, contrasts = pd_c.shape
    strata = int(len(so_c) - 1)
    obs = np.zeros(contrasts, dtype=np.float64)
    reps = np.zeros((replicates, contrasts), dtype=np.float64)
    rc = int(lib.nmd_paired_bootstrap_v1(
        pd_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        so_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        groups, contrasts, strata, replicates, seed, threads,
        obs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        reps.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    ))
    _check_rc(lib, rc, "nmd_paired_bootstrap_v1")
    return obs, reps


def focused_sat_solve(
    signed_clauses: NDArray[np.int32],
    variables: int,
    *,
    flip_limit: int = 1000000,
    seed: int = 1,
    policy: int = 0,
    backend: BackendMode = "auto",
) -> tuple[NDArray[np.uint8], int, int, bool]:
    sc_c = np.ascontiguousarray(signed_clauses, dtype=np.int32)
    if backend == "python":
        return focused_sat_python(sc_c, variables, flip_limit, seed, policy)
    lib = load_native_lib(required=(backend == "native"))
    if lib is None:
        return focused_sat_python(sc_c, variables, flip_limit, seed, policy)

    assign = np.zeros(variables, dtype=np.uint8)
    flips = ctypes.c_int64(0)
    residual = ctypes.c_int32(0)
    solved = ctypes.c_uint8(0)
    rc = int(lib.nmd_focused_sat_v1(
        sc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        variables, int(sc_c.shape[0]), flip_limit, seed, policy,
        assign.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.byref(flips), ctypes.byref(residual), ctypes.byref(solved),
    ))
    _check_rc(lib, rc, "nmd_focused_sat_v1")
    return assign, int(flips.value), int(residual.value), bool(solved.value)
