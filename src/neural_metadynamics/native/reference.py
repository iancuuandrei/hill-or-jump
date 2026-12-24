"""Pure-Python / NumPy reference implementations for strict native parity testing and fallback."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray

BackendMode = Literal["auto", "native", "python"]


class SplitMix64:
    """Bit-exact SplitMix64 matching native/nmd_native.cpp and FocusedSAT."""

    __slots__ = ("state",)

    def __init__(self, seed: int) -> None:
        self.state: int = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def draw(self, n: int) -> int:
        return ((self.next_u64() >> 32) * n) >> 32

    def uniform01(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / 9007199254740992.0)


def mix_seed(a: int, b: int) -> int:
    z = (a + 0x9E3779B97F4A7C15 + ((b * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _point_seg_dist_sq(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    ux = bx - ax
    uy = by - ay
    uu = ux * ux + uy * uy
    t = 0.0
    if uu > 0.0:
        t = ((px - ax) * ux + (py - ay) * uy) / uu
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
    dx = (ax + t * ux) - px
    dy = (ay + t * uy) - py
    return dx * dx + dy * dy


def _orient2d(
    ax: float, ay: float, bx: float, by: float, cx: float, cy: float
) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _on_seg(ax: float, ay: float, bx: float, by: float, px: float, py: float) -> bool:
    return min(ax, bx) <= px <= max(ax, bx) and min(ay, by) <= py <= max(ay, by)


def _segments_intersect(
    ax: float, ay: float, bx: float, by: float,
    cx: float, cy: float, dx: float, dy: float,
) -> bool:
    o1 = _orient2d(ax, ay, bx, by, cx, cy)
    o2 = _orient2d(ax, ay, bx, by, dx, dy)
    o3 = _orient2d(cx, cy, dx, dy, ax, ay)
    o4 = _orient2d(cx, cy, dx, dy, bx, by)
    if ((o1 > 0.0 and o2 < 0.0) or (o1 < 0.0 and o2 > 0.0)) and (
        (o3 > 0.0 and o4 < 0.0) or (o3 < 0.0 and o4 > 0.0)
    ):
        return True
    if o1 == 0.0 and _on_seg(ax, ay, bx, by, cx, cy):
        return True
    if o2 == 0.0 and _on_seg(ax, ay, bx, by, dx, dy):
        return True
    if o3 == 0.0 and _on_seg(cx, cy, dx, dy, ax, ay):
        return True
    return o4 == 0.0 and _on_seg(cx, cy, dx, dy, bx, by)


def seg_seg_dist(
    ax: float, ay: float, bx: float, by: float,
    cx: float, cy: float, dx: float, dy: float,
) -> float:
    if _segments_intersect(ax, ay, bx, by, cx, cy, dx, dy):
        return 0.0
    d2 = min(
        _point_seg_dist_sq(ax, ay, cx, cy, dx, dy),
        _point_seg_dist_sq(bx, by, cx, cy, dx, dy),
        _point_seg_dist_sq(cx, cy, ax, ay, bx, by),
        _point_seg_dist_sq(dx, dy, ax, ay, bx, by),
    )
    return math.sqrt(max(0.0, d2))


def seg_aabb_dist(
    ax: float, ay: float, bx: float, by: float,
    xmin: float, ymin: float, xmax: float, ymax: float,
) -> float:
    if (xmin <= ax <= xmax and ymin <= ay <= ymax) or (xmin <= bx <= xmax and ymin <= by <= ymax):
        return 0.0
    t0, t1 = 0.0, 1.0
    dx, dy = bx - ax, by - ay
    for p, q in ((-dx, ax - xmin), (dx, xmax - ax), (-dy, ay - ymin), (dy, ymax - ay)):
        if p == 0.0:
            if q < 0.0:
                break
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    break
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    break
                if r < t1:
                    t1 = r
    else:
        return 0.0
    return min(
        seg_seg_dist(ax, ay, bx, by, xmin, ymin, xmax, ymin),
        seg_seg_dist(ax, ay, bx, by, xmax, ymin, xmax, ymax),
        seg_seg_dist(ax, ay, bx, by, xmax, ymax, xmin, ymax),
        seg_seg_dist(ax, ay, bx, by, xmin, ymax, xmin, ymin),
    )


def verify_paths_python(
    paths: NDArray[np.float64],
    obstacles: NDArray[np.float64],
    obstacle_counts: NDArray[np.int32],
    bounds: NDArray[np.float64],
    robot_radii: NDArray[np.float64],
    *,
    frame_angles: NDArray[np.float64] | None = None,
    clearance_eps: float = 0.0,
) -> tuple[NDArray[np.uint8], NDArray[np.float64], NDArray[np.int32], NDArray[np.int32]]:
    batch, points, _ = paths.shape
    status = np.zeros(batch, dtype=np.uint8)
    min_c = np.zeros(batch, dtype=np.float64)
    worst_seg = np.full(batch, -1, dtype=np.int32)
    worst_obs = np.full(batch, -1, dtype=np.int32)

    for b in range(batch):
        rr = float(robot_radii[b])
        xmin = float(bounds[b, 0]) + rr
        ymin = float(bounds[b, 1]) + rr
        xmax = float(bounds[b, 2]) - rr
        ymax = float(bounds[b, 3]) - rr
        ang = float(frame_angles[b]) if frame_angles is not None else 0.0
        has_rot = abs(ang) > 1e-15
        ca = math.cos(ang) if has_rot else 1.0
        sa = math.sin(ang) if has_rot else 0.0
        n_obs = int(obstacle_counts[b])
        best = math.inf
        ws = -1
        wo = -1
        for s in range(points - 1):
            ax, ay = float(paths[b, s, 0]), float(paths[b, s, 1])
            bx, by = float(paths[b, s + 1, 0]), float(paths[b, s + 1, 1])
            if has_rot:
                lax, lay = ca * ax + sa * ay, -sa * ax + ca * ay
                lbx, lby = ca * bx + sa * by, -sa * bx + ca * by
            else:
                lax, lay, lbx, lby = ax, ay, bx, by
            seg_c = min(
                lax - xmin, xmax - lax, lay - ymin, ymax - lay,
                lbx - xmin, xmax - lbx, lby - ymin, ymax - lby,
            )
            seg_o = -1
            for j in range(n_obs):
                ox1, oy1, ox2, oy2, r = obstacles[b, j]
                d = seg_seg_dist(ax, ay, bx, by, float(ox1), float(oy1), float(ox2), float(oy2))
                c = d - (float(r) + rr)
                if c < seg_c:
                    seg_c = c
                    seg_o = j
            if seg_c < best:
                best = seg_c
                ws = s
                wo = seg_o
        min_c[b] = best
        worst_seg[b] = ws
        worst_obs[b] = wo
        status[b] = 1 if best > clearance_eps else 0
    return status, min_c, worst_seg, worst_obs


def verify_paths_box_python(
    paths: NDArray[np.float64],
    boxes: NDArray[np.float64],
    box_counts: NDArray[np.int32],
    bounds: NDArray[np.float64],
    robot_radii: NDArray[np.float64],
    *,
    clearance_eps: float = 0.0,
) -> tuple[NDArray[np.uint8], NDArray[np.float64], NDArray[np.int32], NDArray[np.int32]]:
    batch, points, _ = paths.shape
    status = np.zeros(batch, dtype=np.uint8)
    min_c = np.zeros(batch, dtype=np.float64)
    worst_seg = np.full(batch, -1, dtype=np.int32)
    worst_box = np.full(batch, -1, dtype=np.int32)
    for b in range(batch):
        rr = float(robot_radii[b])
        xmin = float(bounds[b, 0]) + rr
        ymin = float(bounds[b, 1]) + rr
        xmax = float(bounds[b, 2]) - rr
        ymax = float(bounds[b, 3]) - rr
        nb = int(box_counts[b])
        best = math.inf
        ws = -1
        wb = -1
        for s in range(points - 1):
            ax, ay = float(paths[b, s, 0]), float(paths[b, s, 1])
            bx, by = float(paths[b, s + 1, 0]), float(paths[b, s + 1, 1])
            seg_c = min(
                ax - xmin, xmax - ax, ay - ymin, ymax - ay,
                bx - xmin, xmax - bx, by - ymin, ymax - by,
            )
            seg_b = -1
            for j in range(nb):
                b0, b1, b2, b3 = boxes[b, j]
                d = seg_aabb_dist(ax, ay, bx, by, float(b0), float(b1), float(b2), float(b3))
                c = d - rr
                if c < seg_c:
                    seg_c = c
                    seg_b = j
            if seg_c < best:
                best = seg_c
                ws = s
                wb = seg_b
        min_c[b] = best
        worst_seg[b] = ws
        worst_box[b] = wb
        status[b] = 1 if best > clearance_eps else 0
    return status, min_c, worst_seg, worst_box


def _arm_fk(
    q: NDArray[np.float64], lengths: NDArray[np.float64], base_xy: NDArray[np.float64]
) -> NDArray[np.float64]:
    pts = np.zeros((7, 2), dtype=np.float64)
    pts[0] = base_xy
    theta = 0.0
    for i in range(6):
        theta += float(q[i])
        pts[i + 1, 0] = pts[i, 0] + float(lengths[i]) * math.cos(theta)
        pts[i + 1, 1] = pts[i, 1] + float(lengths[i]) * math.sin(theta)
    return pts


def _arm_config_clearances(
    q: NDArray[np.float64],
    lengths: NDArray[np.float64],
    radii: NDArray[np.float64],
    base_xy: NDArray[np.float64],
    obs: NDArray[np.float64],
    n_obs: int,
    check_self: bool,
) -> tuple[float, list[float], dict[tuple[int, int], float]]:
    pts = _arm_fk(q, lengths, base_xy)
    gmin = math.inf
    link_c: list[float] = []
    for j in range(6):
        cmin = math.inf
        ax, ay = float(pts[j, 0]), float(pts[j, 1])
        bx, by = float(pts[j + 1, 0]), float(pts[j + 1, 1])
        for o in range(n_obs):
            d = seg_seg_dist(
                ax, ay, bx, by,
                float(obs[o, 0]), float(obs[o, 1]), float(obs[o, 2]), float(obs[o, 3]),
            )
            c = d - (float(radii[j]) + float(obs[o, 4]))
            if c < cmin:
                cmin = c
        link_c.append(cmin)
        gmin = min(gmin, cmin)
    self_c: dict[tuple[int, int], float] = {}
    if check_self:
        for j1 in range(6):
            for j2 in range(j1 + 2, 6):
                d = seg_seg_dist(
                    float(pts[j1, 0]), float(pts[j1, 1]),
                    float(pts[j1 + 1, 0]), float(pts[j1 + 1, 1]),
                    float(pts[j2, 0]), float(pts[j2, 1]),
                    float(pts[j2 + 1, 0]), float(pts[j2 + 1, 1]),
                )
                c = d - (float(radii[j1]) + float(radii[j2]))
                self_c[(j1, j2)] = c
                gmin = min(gmin, c)
    return gmin, link_c, self_c


def verify_arm_python(
    joint_paths: NDArray[np.float64],
    link_lengths: NDArray[np.float64],
    link_radii: NDArray[np.float64],
    base_xy: NDArray[np.float64],
    obstacles: NDArray[np.float64],
    obstacle_counts: NDArray[np.int32],
    joint_limits: NDArray[np.float64],
    max_depth: int = 12,
    numerical_margin: float = 1e-6,
    check_self_collision: bool = True,
) -> tuple[NDArray[np.uint8], NDArray[np.float64], NDArray[np.int64]]:
    batch, points, _ = joint_paths.shape
    status = np.zeros(batch, dtype=np.uint8)
    clb = np.zeros(batch, dtype=np.float64)
    checked = np.zeros(batch, dtype=np.int64)

    for b in range(batch):
        ll = link_lengths[b]
        lr = link_radii[b]
        bxy = base_xy[b]
        ob = obstacles[b]
        no = int(obstacle_counts[b])
        jl = joint_limits[b]
        final_st = 1
        min_lb = math.inf
        total_iv = 0

        for s in range(points - 1):
            qa = joint_paths[b, s]
            qb = joint_paths[b, s + 1]
            if np.any(qa < jl[:, 0]) or np.any(qa > jl[:, 1]) or np.any(qb < jl[:, 0]) or np.any(qb > jl[:, 1]):
                final_st = 0
                min_lb = -1.0
                break
            dq = qb - qa
            cum_dq = np.cumsum(dq)
            lipschitz = np.cumsum(ll * np.abs(cum_dq))
            ca, _, _ = _arm_config_clearances(qa, ll, lr, bxy, ob, no, check_self_collision)
            if ca <= 0.0:
                final_st = 0
                min_lb = min(min_lb, ca)
                break
            cb, _, _ = _arm_config_clearances(qb, ll, lr, bxy, ob, no, check_self_collision)
            if cb <= 0.0:
                final_st = 0
                min_lb = min(min_lb, cb)
                break
            min_lb = min(min_lb, ca, cb)
            stack: list[tuple[float, float, int]] = [(0.0, 1.0, 0)]
            seg_st = 1
            while stack:
                t0, t1, depth = stack.pop()
                total_iv += 1
                h = t1 - t0
                tm = 0.5 * (t0 + t1)
                qm = qa + tm * dq
                cm, link_c, self_c = _arm_config_clearances(qm, ll, lr, bxy, ob, no, check_self_collision)
                if cm <= 0.0:
                    seg_st = 0
                    min_lb = min(min_lb, cm)
                    break
                certified = True
                iv_lb = math.inf
                for j in range(6):
                    lb = link_c[j] - 0.5 * float(lipschitz[j]) * h - numerical_margin
                    iv_lb = min(iv_lb, lb)
                    if lb <= 0.0:
                        certified = False
                if check_self_collision:
                    for (j1, j2), cval in self_c.items():
                        lb = cval - 0.5 * float(lipschitz[j1] + lipschitz[j2]) * h - numerical_margin
                        iv_lb = min(iv_lb, lb)
                        if lb <= 0.0:
                            certified = False
                if certified:
                    min_lb = min(min_lb, iv_lb)
                elif depth >= max_depth:
                    seg_st = 2
                    min_lb = min(min_lb, iv_lb)
                else:
                    stack.append((tm, t1, depth + 1))
                    stack.append((t0, tm, depth + 1))
            if seg_st == 0:
                final_st = 0
                break
            if seg_st == 2:
                final_st = 2
        status[b] = final_st
        clb[b] = min_lb
        checked[b] = total_iv
    return status, clb, checked


def paired_bootstrap_python(
    paired_deltas: NDArray[np.float64],
    stratum_offsets: NDArray[np.int64],
    replicates: int,
    seed: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    scene_groups, contrasts = paired_deltas.shape
    strata = len(stratum_offsets) - 1
    obs_means = paired_deltas.mean(axis=0).astype(np.float64)
    rep_means = np.zeros((replicates, contrasts), dtype=np.float64)
    inv_g = 1.0 / float(scene_groups)
    for rep in range(replicates):
        rng = SplitMix64(mix_seed(seed, rep + 1))
        acc = np.zeros(contrasts, dtype=np.float64)
        for s in range(strata):
            lo = int(stratum_offsets[s])
            sz = int(stratum_offsets[s + 1] - lo)
            for _ in range(sz):
                idx = lo + rng.draw(sz)
                acc += paired_deltas[idx]
        rep_means[rep] = acc * inv_g
    return obs_means, rep_means


def focused_sat_python(
    signed_clauses: NDArray[np.int32],
    variables: int,
    flip_limit: int,
    seed: int,
    policy: int = 0,
) -> tuple[NDArray[np.uint8], int, int, bool]:
    m = int(signed_clauses.shape[0])
    unique = [[0] * 8 for _ in range(m)]
    support = [0] * m
    weight = [1] * m
    index = [0] * m
    edges: list[list[int]] = [[] for _ in range(variables + 1)]
    value = [0] * (variables + 1)
    age_stamp = [-100000] * (variables + 1)
    gain = [0] * (variables + 1)
    failed: list[int] = []
    raised: list[int] = []

    rng = SplitMix64(seed)
    for x in range(1, variables + 1):
        value[x] = rng.draw(2)

    def adjust_triple(c: int, amount: int) -> None:
        u = unique[c]
        gain[u[1]] += amount
        gain[u[2]] += amount
        gain[u[4]] += amount

    for c in range(m):
        for j in range(3):
            lit = int(signed_clauses[c, j])
            x = abs(lit)
            bit = 1 << j
            unique[c][bit] = x
            edges[x].append((c << 3) | bit)
            if value[x] == (1 if lit > 0 else 0):
                support[c] |= bit
        if support[c] == 0:
            index[c] = len(failed)
            failed.append(c)
            adjust_triple(c, 1)
        else:
            gain[unique[c][support[c]]] -= 1

    tick = 0
    periods = (
        9, 4, 10, 5, 20, 9, 18, 8, 14, 7, 12, 6, 20, 11, 23, 12,
        21, 11, 24, 11, 41, 22, 39, 18, 23, 14, 23, 13, 31, 20, 40, 25,
    )

    while failed and tick < flip_limit:
        e = len(failed)
        c = failed[rng.draw(e)]
        u = unique[c]
        best = -(1 << 60)
        highest = -(1 << 60)
        choice = 0
        last = -100000
        for bit in (1, 2, 4):
            x = u[bit]
            age = tick - age_stamp[x]
            if age_stamp[x] > last:
                last = age_stamp[x]
            if gain[x] > best:
                best = gain[x]
            rank = 129 * (gain[x] - 2 * (1 if age == 0 else 0)) + min(128, age)
            if rank > highest:
                highest = rank
                choice = x
        if best <= 0:
            period = 12
            if policy == 1:
                ctx = (
                    (1 if e <= 2 else 0)
                    + 2 * (1 if e >= 6 else 0)
                    + 4 * (1 if best < 0 else 0)
                    + 8 * (1 if weight[c] >= 2 else 0)
                    + 16 * (1 if (tick - last <= 2 and tick >= 3) else 0)
                )
                period = periods[ctx]
            if rng.draw(period) == 0:
                new_raised: list[int] = []
                for rc in raised:
                    if support[rc]:
                        gain[unique[rc][support[rc]]] += 1
                    else:
                        adjust_triple(rc, -1)
                    weight[rc] -= 1
                    if weight[rc] > 1:
                        new_raised.append(rc)
                raised = new_raised
            else:
                if weight[c] == 1:
                    raised.append(c)
                weight[c] += 1
                adjust_triple(c, 1)
        # Flip
        value[choice] ^= 1
        tick += 1
        age_stamp[choice] = tick
        for code in edges[choice]:
            cc = code >> 3
            old_s = support[cc]
            now_s = old_s ^ (code & 7)
            support[cc] = now_s
            gain[unique[cc][old_s]] += weight[cc]
            gain[unique[cc][now_s]] -= weight[cc]
            if old_s == 0:
                k = index[cc]
                rep = failed.pop()
                if k < len(failed):
                    failed[k] = rep
                    index[rep] = k
                adjust_triple(cc, -weight[cc])
            elif now_s == 0:
                index[cc] = len(failed)
                failed.append(cc)
                adjust_triple(cc, weight[cc])

    assign = np.array(value[1:], dtype=np.uint8)
    if failed:
        return assign, tick, len(failed), False
    for c in range(m):
        ok = False
        for j in range(3):
            lit = int(signed_clauses[c, j])
            if value[abs(lit)] == (1 if lit > 0 else 0):
                ok = True
                break
        if not ok:
            raise RuntimeError("witness verification failed in focused_sat_python")
    return assign, tick, 0, True
