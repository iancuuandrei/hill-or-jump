#include "nmd_native.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

thread_local std::string g_last_error;

int32_t set_error(int32_t code, const char* msg) {
    g_last_error = msg ? msg : "";
    return code;
}

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    int draw(int n) {
        return static_cast<int>(((next() >> 32) * static_cast<uint64_t>(n)) >> 32);
    }
    double uniform01() {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }
};

uint64_t mix_seed(uint64_t a, uint64_t b) {
    uint64_t z = a + 0x9e3779b97f4a7c15ULL + (b * 0xbf58476d1ce4e5b9ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline double point_seg_dist_sq(
    double px, double py, double ax, double ay, double bx, double by
) {
    const double ux = bx - ax;
    const double uy = by - ay;
    const double uu = ux * ux + uy * uy;
    double t = 0.0;
    if (uu > 0.0) {
        t = ((px - ax) * ux + (py - ay) * uy) / uu;
        if (t < 0.0) t = 0.0;
        else if (t > 1.0) t = 1.0;
    }
    const double dx = (ax + t * ux) - px;
    const double dy = (ay + t * uy) - py;
    return dx * dx + dy * dy;
}

inline double orient2d(
    double ax, double ay, double bx, double by, double cx, double cy
) {
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

inline bool on_segment_collinear(
    double ax, double ay, double bx, double by, double px, double py
) {
    return px >= std::min(ax, bx) && px <= std::max(ax, bx) &&
           py >= std::min(ay, by) && py <= std::max(ay, by);
}

inline bool segments_intersect(
    double ax, double ay, double bx, double by,
    double cx, double cy, double dx, double dy
) {
    const double o1 = orient2d(ax, ay, bx, by, cx, cy);
    const double o2 = orient2d(ax, ay, bx, by, dx, dy);
    const double o3 = orient2d(cx, cy, dx, dy, ax, ay);
    const double o4 = orient2d(cx, cy, dx, dy, bx, by);
    if (((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0)) &&
        ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0))) {
        return true;
    }
    if (o1 == 0.0 && on_segment_collinear(ax, ay, bx, by, cx, cy)) return true;
    if (o2 == 0.0 && on_segment_collinear(ax, ay, bx, by, dx, dy)) return true;
    if (o3 == 0.0 && on_segment_collinear(cx, cy, dx, dy, ax, ay)) return true;
    if (o4 == 0.0 && on_segment_collinear(cx, cy, dx, dy, bx, by)) return true;
    return false;
}

inline double seg_seg_dist(
    double ax, double ay, double bx, double by,
    double cx, double cy, double dx, double dy
) {
    if (segments_intersect(ax, ay, bx, by, cx, cy, dx, dy)) {
        return 0.0;
    }
    double d2 = point_seg_dist_sq(ax, ay, cx, cy, dx, dy);
    d2 = std::min(d2, point_seg_dist_sq(bx, by, cx, cy, dx, dy));
    d2 = std::min(d2, point_seg_dist_sq(cx, cy, ax, ay, bx, by));
    d2 = std::min(d2, point_seg_dist_sq(dx, dy, ax, ay, bx, by));
    return std::sqrt(std::max(0.0, d2));
}

inline double seg_aabb_dist(
    double ax, double ay, double bx, double by,
    double xmin, double ymin, double xmax, double ymax
) {
    // 1. Endpoint inside box -> distance 0
    if ((ax >= xmin && ax <= xmax && ay >= ymin && ay <= ymax) ||
        (bx >= xmin && bx <= xmax && by >= ymin && by <= ymax)) {
        return 0.0;
    }
    // 2. Liang-Barsky slab intersection -> distance 0
    double t0 = 0.0, t1 = 1.0;
    const double dx = bx - ax, dy = by - ay;
    auto clip = [&](double p, double q) -> bool {
        if (p == 0.0) return q >= 0.0;
        const double r = q / p;
        if (p < 0.0) {
            if (r > t1) return false;
            if (r > t0) t0 = r;
        } else {
            if (r < t0) return false;
            if (r < t1) t1 = r;
        }
        return true;
    };
    if (clip(-dx, ax - xmin) && clip(dx, xmax - ax) &&
        clip(-dy, ay - ymin) && clip(dy, ymax - ay)) {
        return 0.0;
    }
    // 3. Disjoint convex segment & AABB: exact min distance is to the 4 edges
    double d = seg_seg_dist(ax, ay, bx, by, xmin, ymin, xmax, ymin);
    d = std::min(d, seg_seg_dist(ax, ay, bx, by, xmax, ymin, xmax, ymax));
    d = std::min(d, seg_seg_dist(ax, ay, bx, by, xmax, ymax, xmin, ymax));
    d = std::min(d, seg_seg_dist(ax, ay, bx, by, xmin, ymax, xmin, ymin));
    return d;
}

bool check_finite_array(const double* ptr, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        if (!std::isfinite(ptr[i])) return false;
    }
    return true;
}

inline double oriented_bounds_clearance(
    double ax, double ay, double bx, double by,
    const double* bounds, double frame_angle, double robot_radius
) {
    double lax = ax, lay = ay, lbx = bx, lby = by;
    if (std::abs(frame_angle) > 1e-15) {
        const double c = std::cos(frame_angle);
        const double s = std::sin(frame_angle);
        // World -> workspace local: R(-angle) * p
        lax = c * ax + s * ay;
        lay = -s * ax + c * ay;
        lbx = c * bx + s * by;
        lby = -s * bx + c * by;
    }
    const double xmin = bounds[0] + robot_radius;
    const double ymin = bounds[1] + robot_radius;
    const double xmax = bounds[2] - robot_radius;
    const double ymax = bounds[3] - robot_radius;
    return std::min({
        lax - xmin, xmax - lax, lay - ymin, ymax - lay,
        lbx - xmin, xmax - lbx, lby - ymin, ymax - lby
    });
}

bool verify_single_2d_edge(
    double ax, double ay, double bx, double by,
    const double* obs, int32_t n_obs,
    const double* bounds, double robot_radius,
    double* out_min_clearance = nullptr,
    int32_t* out_worst_obs = nullptr,
    double frame_angle = 0.0,
    double clearance_eps = 0.0
) {
    double best = oriented_bounds_clearance(ax, ay, bx, by, bounds, frame_angle, robot_radius);
    int32_t worst_o = -1;
    if (!out_min_clearance && best <= clearance_eps) {
        return false;
    }
    const double smin_x = std::min(ax, bx);
    const double smax_x = std::max(ax, bx);
    const double smin_y = std::min(ay, by);
    const double smax_y = std::max(ay, by);
    for (int32_t j = 0; j < n_obs; ++j) {
        const double* o = obs + j * 5;
        const double inf_r = o[4] + robot_radius + clearance_eps;
        // Fast AABB broad-phase rejection when checking boolean feasibility only
        if (!out_min_clearance) {
            const double omin_x = std::min(o[0], o[2]) - inf_r;
            const double omax_x = std::max(o[0], o[2]) + inf_r;
            if (smax_x < omin_x || smin_x > omax_x) continue;
            const double omin_y = std::min(o[1], o[3]) - inf_r;
            const double omax_y = std::max(o[1], o[3]) + inf_r;
            if (smax_y < omin_y || smin_y > omax_y) continue;
        }
        const double d = seg_seg_dist(ax, ay, bx, by, o[0], o[1], o[2], o[3]);
        const double c = d - (o[4] + robot_radius);
        if (c < best) {
            best = c;
            worst_o = j;
            if (!out_min_clearance && best <= clearance_eps) {
                return false;
            }
        }
    }
    if (out_min_clearance) *out_min_clearance = best;
    if (out_worst_obs) *out_worst_obs = worst_o;
    return best > clearance_eps;
}

void verify_single_2d_path(
    const double* path, int32_t points,
    const double* obs, int32_t n_obs,
    const double* bounds, double robot_radius,
    uint8_t& out_status, double& out_min_c,
    int32_t& out_worst_seg, int32_t& out_worst_obs,
    double frame_angle = 0.0,
    double clearance_eps = 0.0
) {
    double best = std::numeric_limits<double>::infinity();
    int32_t w_seg = -1;
    int32_t w_obs = -1;
    for (int32_t s = 0; s < points - 1; ++s) {
        double seg_c = 0.0;
        int32_t seg_o = -1;
        verify_single_2d_edge(
            path[s * 2], path[s * 2 + 1],
            path[(s + 1) * 2], path[(s + 1) * 2 + 1],
            obs, n_obs, bounds, robot_radius, &seg_c, &seg_o, frame_angle, clearance_eps
        );
        if (seg_c < best) {
            best = seg_c;
            w_seg = s;
            w_obs = seg_o;
        }
    }
    out_min_c = best;
    out_worst_seg = w_seg;
    out_worst_obs = w_obs;
    out_status = (best > clearance_eps) ? 1 : 0;
}

void verify_single_2d_path_boxes(
    const double* path, int32_t points,
    const double* boxes, int32_t n_boxes,
    const double* bounds, double robot_radius,
    double clearance_eps,
    uint8_t& out_status, double& out_min_c,
    int32_t& out_worst_seg, int32_t& out_worst_box
) {
    double best = std::numeric_limits<double>::infinity();
    int32_t w_seg = -1;
    int32_t w_box = -1;
    const double xmin = bounds[0] + robot_radius;
    const double ymin = bounds[1] + robot_radius;
    const double xmax = bounds[2] - robot_radius;
    const double ymax = bounds[3] - robot_radius;

    for (int32_t s = 0; s < points - 1; ++s) {
        const double ax = path[s * 2], ay = path[s * 2 + 1];
        const double bx = path[(s + 1) * 2], by = path[(s + 1) * 2 + 1];
        double seg_c = std::min({
            ax - xmin, xmax - ax, ay - ymin, ymax - ay,
            bx - xmin, xmax - bx, by - ymin, ymax - by
        });
        int32_t seg_b = -1;
        for (int32_t j = 0; j < n_boxes; ++j) {
            const double* bx4 = boxes + j * 4;
            const double d = seg_aabb_dist(ax, ay, bx, by, bx4[0], bx4[1], bx4[2], bx4[3]);
            const double c = d - robot_radius;
            if (c < seg_c) {
                seg_c = c;
                seg_b = j;
            }
        }
        if (seg_c < best) {
            best = seg_c;
            w_seg = s;
            w_box = seg_b;
        }
    }
    out_min_c = best;
    out_worst_seg = w_seg;
    out_worst_box = w_box;
    out_status = (best > clearance_eps) ? 1 : 0;
}

// ---------- 6-DOF Planar Arm Kinematics & Lipschitz Bisection ----------

constexpr int ARM_DOF = 6;

void arm_fk(
    const double q[ARM_DOF],
    const double lengths[ARM_DOF],
    const double base_xy[2],
    double joints_xy[(ARM_DOF + 1) * 2]
) {
    joints_xy[0] = base_xy[0];
    joints_xy[1] = base_xy[1];
    double theta = 0.0;
    for (int i = 0; i < ARM_DOF; ++i) {
        theta += q[i];
        joints_xy[(i + 1) * 2] = joints_xy[i * 2] + lengths[i] * std::cos(theta);
        joints_xy[(i + 1) * 2 + 1] = joints_xy[i * 2 + 1] + lengths[i] * std::sin(theta);
    }
}

bool arm_within_limits(const double q[ARM_DOF], const double limits[ARM_DOF * 2]) {
    for (int i = 0; i < ARM_DOF; ++i) {
        if (q[i] < limits[i * 2] || q[i] > limits[i * 2 + 1]) return false;
    }
    return true;
}

// Evaluates per-link obstacle clearances and optional non-adjacent self-clearances.
// Returns overall minimum static clearance.
double arm_config_clearances(
    const double q[ARM_DOF],
    const double lengths[ARM_DOF],
    const double radii[ARM_DOF],
    const double base_xy[2],
    const double* obs, int32_t n_obs,
    bool check_self,
    double link_min_c[ARM_DOF],
    double self_min_c[ARM_DOF][ARM_DOF]
) {
    double pts[(ARM_DOF + 1) * 2];
    arm_fk(q, lengths, base_xy, pts);
    double global_min = std::numeric_limits<double>::infinity();
    for (int j = 0; j < ARM_DOF; ++j) {
        double cmin = std::numeric_limits<double>::infinity();
        const double ax = pts[j * 2], ay = pts[j * 2 + 1];
        const double bx = pts[(j + 1) * 2], by = pts[(j + 1) * 2 + 1];
        for (int32_t o = 0; o < n_obs; ++o) {
            const double* ob = obs + o * 5;
            const double d = seg_seg_dist(ax, ay, bx, by, ob[0], ob[1], ob[2], ob[3]);
            const double c = d - (radii[j] + ob[4]);
            if (c < cmin) cmin = c;
        }
        link_min_c[j] = cmin;
        if (cmin < global_min) global_min = cmin;
    }
    if (check_self) {
        for (int j1 = 0; j1 < ARM_DOF; ++j1) {
            for (int j2 = j1 + 2; j2 < ARM_DOF; ++j2) {
                const double d = seg_seg_dist(
                    pts[j1 * 2], pts[j1 * 2 + 1], pts[(j1 + 1) * 2], pts[(j1 + 1) * 2 + 1],
                    pts[j2 * 2], pts[j2 * 2 + 1], pts[(j2 + 1) * 2], pts[(j2 + 1) * 2 + 1]
                );
                const double c = d - (radii[j1] + radii[j2]);
                self_min_c[j1][j2] = c;
                if (c < global_min) global_min = c;
            }
        }
    }
    return global_min;
}

// Verify continuous linear joint interpolation q_a -> q_b via Lipschitz bisection.
// Returns status: 0 = collision, 1 = certified feasible, 2 = unresolved.
uint8_t verify_arm_edge(
    const double qa[ARM_DOF],
    const double qb[ARM_DOF],
    const double lengths[ARM_DOF],
    const double radii[ARM_DOF],
    const double base_xy[2],
    const double* obs, int32_t n_obs,
    const double limits[ARM_DOF * 2],
    int32_t max_depth,
    double numerical_margin,
    bool check_self,
    double& out_lb,
    int64_t& out_intervals
) {
    if (!arm_within_limits(qa, limits) || !arm_within_limits(qb, limits)) {
        out_lb = -1.0;
        return 0;
    }
    double dq[ARM_DOF];
    double L[ARM_DOF];
    double cum_dq = 0.0;
    double cum_L = 0.0;
    for (int i = 0; i < ARM_DOF; ++i) {
        dq[i] = qb[i] - qa[i];
        cum_dq += dq[i];
        cum_L += lengths[i] * std::abs(cum_dq);
        L[i] = cum_L;
    }

    // Check endpoints first
    double link_c[ARM_DOF];
    double self_c[ARM_DOF][ARM_DOF];
    double ca = arm_config_clearances(qa, lengths, radii, base_xy, obs, n_obs, check_self, link_c, self_c);
    if (ca <= 0.0) { out_lb = ca; return 0; }
    double cb = arm_config_clearances(qb, lengths, radii, base_xy, obs, n_obs, check_self, link_c, self_c);
    if (cb <= 0.0) { out_lb = cb; return 0; }

    struct Interval { double t0, t1; int32_t depth; };
    Interval stack[64];
    int32_t sp = 0;
    stack[sp++] = {0.0, 1.0, 0};

    double min_lb = std::min(ca, cb);
    bool any_unresolved = false;

    while (sp > 0) {
        Interval iv = stack[--sp];
        ++out_intervals;

        const double h = iv.t1 - iv.t0;
        const double tm = 0.5 * (iv.t0 + iv.t1);
        double qm[ARM_DOF];
        for (int i = 0; i < ARM_DOF; ++i) qm[i] = qa[i] + tm * dq[i];

        const double cm = arm_config_clearances(
            qm, lengths, radii, base_xy, obs, n_obs, check_self, link_c, self_c
        );
        if (cm <= 0.0) {
            out_lb = cm;
            return 0;
        }

        bool certified = true;
        double iv_lb = std::numeric_limits<double>::infinity();
        for (int j = 0; j < ARM_DOF; ++j) {
            const double lb = link_c[j] - 0.5 * L[j] * h - numerical_margin;
            if (lb < iv_lb) iv_lb = lb;
            if (lb <= 0.0) certified = false;
        }
        if (check_self) {
            for (int j1 = 0; j1 < ARM_DOF; ++j1) {
                for (int j2 = j1 + 2; j2 < ARM_DOF; ++j2) {
                    const double lb = self_c[j1][j2] - 0.5 * (L[j1] + L[j2]) * h - numerical_margin;
                    if (lb < iv_lb) iv_lb = lb;
                    if (lb <= 0.0) certified = false;
                }
            }
        }

        if (certified) {
            if (iv_lb < min_lb) min_lb = iv_lb;
        } else if (iv.depth >= max_depth || sp + 2 > 64) {
            any_unresolved = true;
            if (iv_lb < min_lb) min_lb = iv_lb;
        } else {
            stack[sp++] = {tm, iv.t1, iv.depth + 1};
            stack[sp++] = {iv.t0, tm, iv.depth + 1};
        }
    }

    out_lb = min_lb;
    return any_unresolved ? 2 : 1;
}

// ---------- Fixed-K Path Resampling & Corner Preservation ----------

bool resample_and_verify_2d(
    const std::vector<std::array<double, 2>>& raw,
    int32_t target_points,
    const double* obs, int32_t n_obs,
    const double* bounds, double robot_radius,
    std::vector<double>& out_flat
) {
    if (raw.size() < 2 || target_points < 2) return false;
    out_flat.resize(static_cast<size_t>(target_points) * 2);

    // Compute cumulative arc length
    std::vector<double> cum(raw.size(), 0.0);
    for (size_t i = 1; i < raw.size(); ++i) {
        const double dx = raw[i][0] - raw[i - 1][0];
        const double dy = raw[i][1] - raw[i - 1][1];
        cum[i] = cum[i - 1] + std::hypot(dx, dy);
    }
    const double total = cum.back();
    if (total <= 1e-15) return false;

    auto eval_arc = [&](double s) -> std::array<double, 2> {
        auto it = std::lower_bound(cum.begin(), cum.end(), s);
        size_t idx = static_cast<size_t>(std::distance(cum.begin(), it));
        if (idx == 0) return raw.front();
        if (idx >= raw.size()) return raw.back();
        const double seg_len = cum[idx] - cum[idx - 1];
        const double alpha = seg_len > 1e-15 ? (s - cum[idx - 1]) / seg_len : 0.0;
        return {
            raw[idx - 1][0] + alpha * (raw[idx][0] - raw[idx - 1][0]),
            raw[idx - 1][1] + alpha * (raw[idx][1] - raw[idx - 1][1])
        };
    };

    // Attempt 1: Exact uniform interpolation for unobstructed direct straight paths (zero residual),
    // or proportional arc-length corner-preserving allocation when raw.size() <= target_points.
    if (static_cast<int32_t>(raw.size()) <= target_points) {
        std::vector<std::array<double, 2>> pts;
        pts.reserve(static_cast<size_t>(target_points));
        if (raw.size() == 2) {
            for (int32_t i = 0; i < target_points; ++i) {
                const double alpha = static_cast<double>(i) / static_cast<double>(target_points - 1);
                pts.push_back({
                    raw[0][0] + alpha * (raw[1][0] - raw[0][0]),
                    raw[0][1] + alpha * (raw[1][1] - raw[0][1])
                });
            }
        } else {
            const size_t n_seg = raw.size() - 1;
            const int32_t extra = target_points - static_cast<int32_t>(raw.size());
            std::vector<int32_t> subs(n_seg, 0);
            std::vector<double> rem(n_seg, 0.0);
            int32_t assigned = 0;
            for (size_t i = 0; i < n_seg; ++i) {
                const double seg_len = cum[i + 1] - cum[i];
                const double exact = (seg_len / total) * static_cast<double>(extra);
                subs[i] = static_cast<int32_t>(std::floor(exact));
                rem[i] = exact - static_cast<double>(subs[i]);
                assigned += subs[i];
            }
            while (assigned < extra) {
                size_t best_i = 0;
                for (size_t i = 1; i < n_seg; ++i) {
                    if (rem[i] > rem[best_i]) best_i = i;
                }
                subs[best_i] += 1;
                rem[best_i] = -1.0;
                ++assigned;
            }
            pts.push_back(raw[0]);
            for (size_t i = 0; i < n_seg; ++i) {
                const int32_t k_sub = subs[i] + 1;
                for (int32_t m = 1; m <= k_sub; ++m) {
                    const double alpha = static_cast<double>(m) / static_cast<double>(k_sub);
                    pts.push_back({
                        raw[i][0] + alpha * (raw[i + 1][0] - raw[i][0]),
                        raw[i][1] + alpha * (raw[i + 1][1] - raw[i][1])
                    });
                }
            }
        }
        for (int32_t i = 0; i < target_points; ++i) {
            out_flat[i * 2] = pts[i][0];
            out_flat[i * 2 + 1] = pts[i][1];
        }
        uint8_t st = 0; double mc = 0.0; int32_t ws = -1, wo = -1;
        verify_single_2d_path(out_flat.data(), target_points, obs, n_obs, bounds, robot_radius, st, mc, ws, wo);
        if (st == 1) return true;
    }

    // Attempt 2: Uniform arc-length resampling
    for (int32_t i = 0; i < target_points; ++i) {
        const double s = total * static_cast<double>(i) / static_cast<double>(target_points - 1);
        auto p = eval_arc(s);
        out_flat[i * 2] = p[0];
        out_flat[i * 2 + 1] = p[1];
    }
    out_flat[0] = raw.front()[0]; out_flat[1] = raw.front()[1];
    out_flat[(target_points - 1) * 2] = raw.back()[0];
    out_flat[(target_points - 1) * 2 + 1] = raw.back()[1];
    uint8_t st = 0; double mc = 0.0; int32_t ws = -1, wo = -1;
    verify_single_2d_path(out_flat.data(), target_points, obs, n_obs, bounds, robot_radius, st, mc, ws, wo);
    if (st == 1) return true;

    // Attempt 3: Greedy vertex reduction of raw down to target_points keeping only verified removals
    if (static_cast<int32_t>(raw.size()) > target_points) {
        std::vector<std::array<double, 2>> pts = raw;
        while (static_cast<int32_t>(pts.size()) > target_points) {
            size_t best_rm = 0;
            double best_cost = std::numeric_limits<double>::infinity();
            for (size_t i = 1; i + 1 < pts.size(); ++i) {
                if (!verify_single_2d_edge(
                    pts[i - 1][0], pts[i - 1][1], pts[i + 1][0], pts[i + 1][1],
                    obs, n_obs, bounds, robot_radius
                )) continue;
                const double d_area = std::abs(orient2d(
                    pts[i - 1][0], pts[i - 1][1], pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]
                ));
                if (d_area < best_cost) { best_cost = d_area; best_rm = i; }
            }
            if (best_rm == 0) break;
            pts.erase(pts.begin() + static_cast<ptrdiff_t>(best_rm));
        }
        if (static_cast<int32_t>(pts.size()) == target_points) {
            for (int32_t i = 0; i < target_points; ++i) {
                out_flat[i * 2] = pts[i][0];
                out_flat[i * 2 + 1] = pts[i][1];
            }
            verify_single_2d_path(out_flat.data(), target_points, obs, n_obs, bounds, robot_radius, st, mc, ws, wo);
            if (st == 1) return true;
        }
    }
    return false;
}

bool resample_and_verify_arm(
    const std::vector<std::array<double, ARM_DOF>>& raw,
    int32_t target_points,
    const double lengths[ARM_DOF],
    const double radii[ARM_DOF],
    const double base_xy[2],
    const double* obs, int32_t n_obs,
    const double limits[ARM_DOF * 2],
    int32_t max_depth, double numerical_margin, bool check_self,
    std::vector<double>& out_flat
) {
    if (raw.size() < 2 || target_points < 2) return false;
    out_flat.resize(static_cast<size_t>(target_points) * ARM_DOF);

    auto verify_all = [&](const std::vector<double>& flat) -> bool {
        for (int32_t s = 0; s < target_points - 1; ++s) {
            double lb = 0.0; int64_t iv = 0;
            uint8_t st = verify_arm_edge(
                flat.data() + s * ARM_DOF,
                flat.data() + (s + 1) * ARM_DOF,
                lengths, radii, base_xy, obs, n_obs, limits,
                max_depth, numerical_margin, check_self, lb, iv
            );
            if (st != 1) return false;
        }
        return true;
    };

    // Attempt 1: Subdivide if raw.size() <= target_points
    if (static_cast<int32_t>(raw.size()) <= target_points) {
        std::vector<std::array<double, ARM_DOF>> pts = raw;
        while (static_cast<int32_t>(pts.size()) < target_points) {
            size_t best_i = 0;
            double best_len = -1.0;
            for (size_t i = 0; i + 1 < pts.size(); ++i) {
                double sq = 0.0;
                for (int d = 0; d < ARM_DOF; ++d) {
                    const double diff = pts[i + 1][d] - pts[i][d];
                    sq += diff * diff;
                }
                if (sq > best_len) { best_len = sq; best_i = i; }
            }
            std::array<double, ARM_DOF> mid{};
            for (int d = 0; d < ARM_DOF; ++d) mid[d] = 0.5 * (pts[best_i][d] + pts[best_i + 1][d]);
            pts.insert(pts.begin() + static_cast<ptrdiff_t>(best_i + 1), mid);
        }
        for (int32_t i = 0; i < target_points; ++i) {
            for (int d = 0; d < ARM_DOF; ++d) out_flat[i * ARM_DOF + d] = pts[i][d];
        }
        if (verify_all(out_flat)) return true;
    }

    // Attempt 2: Uniform arc-length resampling
    std::vector<double> cum(raw.size(), 0.0);
    for (size_t i = 1; i < raw.size(); ++i) {
        double sq = 0.0;
        for (int d = 0; d < ARM_DOF; ++d) {
            const double diff = raw[i][d] - raw[i - 1][d];
            sq += diff * diff;
        }
        cum[i] = cum[i - 1] + std::sqrt(sq);
    }
    const double total = cum.back();
    if (total <= 1e-15) return false;
    for (int32_t i = 0; i < target_points; ++i) {
        const double s = total * static_cast<double>(i) / static_cast<double>(target_points - 1);
        auto it = std::lower_bound(cum.begin(), cum.end(), s);
        size_t idx = static_cast<size_t>(std::distance(cum.begin(), it));
        if (idx == 0) {
            for (int d = 0; d < ARM_DOF; ++d) out_flat[i * ARM_DOF + d] = raw.front()[d];
        } else if (idx >= raw.size()) {
            for (int d = 0; d < ARM_DOF; ++d) out_flat[i * ARM_DOF + d] = raw.back()[d];
        } else {
            const double seg_len = cum[idx] - cum[idx - 1];
            const double a = seg_len > 1e-15 ? (s - cum[idx - 1]) / seg_len : 0.0;
            for (int d = 0; d < ARM_DOF; ++d) {
                out_flat[i * ARM_DOF + d] = raw[idx - 1][d] + a * (raw[idx][d] - raw[idx - 1][d]);
            }
        }
    }
    for (int d = 0; d < ARM_DOF; ++d) {
        out_flat[d] = raw.front()[d];
        out_flat[(target_points - 1) * ARM_DOF + d] = raw.back()[d];
    }
    if (verify_all(out_flat)) return true;

    // Attempt 3: Greedy verified vertex reduction
    if (static_cast<int32_t>(raw.size()) > target_points) {
        std::vector<std::array<double, ARM_DOF>> pts = raw;
        while (static_cast<int32_t>(pts.size()) > target_points) {
            size_t best_rm = 0;
            double best_len = std::numeric_limits<double>::infinity();
            for (size_t i = 1; i + 1 < pts.size(); ++i) {
                double lb = 0.0; int64_t iv = 0;
                uint8_t st = verify_arm_edge(
                    pts[i - 1].data(), pts[i + 1].data(),
                    lengths, radii, base_xy, obs, n_obs, limits,
                    max_depth, numerical_margin, check_self, lb, iv
                );
                if (st != 1) continue;
                double sq = 0.0;
                for (int d = 0; d < ARM_DOF; ++d) {
                    const double diff = pts[i + 1][d] - pts[i - 1][d];
                    sq += diff * diff;
                }
                if (sq < best_len) { best_len = sq; best_rm = i; }
            }
            if (best_rm == 0) break;
            pts.erase(pts.begin() + static_cast<ptrdiff_t>(best_rm));
        }
        if (static_cast<int32_t>(pts.size()) == target_points) {
            for (int32_t i = 0; i < target_points; ++i) {
                for (int d = 0; d < ARM_DOF; ++d) out_flat[i * ARM_DOF + d] = pts[i][d];
            }
            if (verify_all(out_flat)) return true;
        }
    }
    return false;
}

}  // namespace

extern "C" {

NMD_API uint32_t nmd_abi_version(void) {
    return 0x00020000U;
}

NMD_API const char* nmd_last_error(void) {
    return g_last_error.c_str();
}

NMD_API int32_t nmd_verify_paths_v1(
    const double* paths,
    const double* obstacles,
    const int32_t* obstacle_counts,
    const double* bounds,
    const double* robot_radii,
    int64_t batch,
    int32_t points,
    int32_t max_obstacles,
    int32_t threads,
    uint8_t* status,
    double* min_clearance,
    int32_t* worst_segment,
    int32_t* worst_obstacle
) {
    if (!paths || !obstacle_counts || !bounds || !robot_radii ||
        !status || !min_clearance || !worst_segment || !worst_obstacle) {
        return set_error(-1, "null pointer passed to nmd_verify_paths_v1");
    }
    if (max_obstacles > 0 && !obstacles) {
        return set_error(-1, "null obstacles with max_obstacles > 0");
    }
    if (batch < 0 || points < 2 || max_obstacles < 0) {
        return set_error(-2, "invalid dimensions in nmd_verify_paths_v1");
    }
    if (batch == 0) return 0;

    if (!check_finite_array(paths, batch * points * 2) ||
        !check_finite_array(bounds, batch * 4) ||
        !check_finite_array(robot_radii, batch)) {
        return set_error(-3, "nonfinite path/bounds/radius in nmd_verify_paths_v1");
    }
    for (int64_t b = 0; b < batch; ++b) {
        const int32_t n_obs = obstacle_counts[b];
        if (n_obs < 0 || n_obs > max_obstacles) {
            return set_error(-2, "obstacle_count out of range");
        }
        if (n_obs > 0 && !check_finite_array(obstacles + b * max_obstacles * 5, static_cast<int64_t>(n_obs) * 5)) {
            return set_error(-3, "nonfinite obstacle coordinate");
        }
    }

#ifdef _OPENMP
    const int n_threads = threads > 0 ? threads : omp_get_max_threads();
    #pragma omp parallel for if (batch >= 16) schedule(static) num_threads(n_threads)
#endif
    for (int64_t b = 0; b < batch; ++b) {
        verify_single_2d_path(
            paths + b * points * 2,
            points,
            obstacles ? (obstacles + b * max_obstacles * 5) : nullptr,
            obstacle_counts[b],
            bounds + b * 4,
            robot_radii[b],
            status[b],
            min_clearance[b],
            worst_segment[b],
            worst_obstacle[b]
        );
    }
    return 0;
}

NMD_API int32_t nmd_verify_paths_v2(
    const double* paths,
    const double* obstacles,
    const int32_t* obstacle_counts,
    const double* bounds,
    const double* frame_angles,
    const double* robot_radii,
    double clearance_eps,
    int64_t batch,
    int32_t points,
    int32_t max_obstacles,
    int32_t threads,
    uint8_t* status,
    double* min_clearance,
    int32_t* worst_segment,
    int32_t* worst_obstacle
) {
    if (!paths || !obstacle_counts || !bounds || !robot_radii ||
        !status || !min_clearance || !worst_segment || !worst_obstacle) {
        return set_error(-1, "null pointer passed to nmd_verify_paths_v2");
    }
    if (max_obstacles > 0 && !obstacles) {
        return set_error(-1, "null obstacles with max_obstacles > 0");
    }
    if (batch < 0 || points < 2 || max_obstacles < 0 || !std::isfinite(clearance_eps) || clearance_eps < 0.0) {
        return set_error(-2, "invalid dimensions or clearance_eps in nmd_verify_paths_v2");
    }
    if (batch == 0) return 0;

    if (!check_finite_array(paths, batch * points * 2) ||
        !check_finite_array(bounds, batch * 4) ||
        !check_finite_array(robot_radii, batch) ||
        (frame_angles && !check_finite_array(frame_angles, batch))) {
        return set_error(-3, "nonfinite input in nmd_verify_paths_v2");
    }
    for (int64_t b = 0; b < batch; ++b) {
        if (robot_radii[b] < 0.0) return set_error(-2, "negative robot_radius");
        const int32_t n_obs = obstacle_counts[b];
        if (n_obs < 0 || n_obs > max_obstacles) {
            return set_error(-2, "obstacle_count out of range");
        }
        if (n_obs > 0 && !check_finite_array(obstacles + b * max_obstacles * 5, static_cast<int64_t>(n_obs) * 5)) {
            return set_error(-3, "nonfinite obstacle coordinate");
        }
    }

#ifdef _OPENMP
    const int n_threads = threads > 0 ? threads : omp_get_max_threads();
    #pragma omp parallel for if (batch >= 16) schedule(static) num_threads(n_threads)
#endif
    for (int64_t b = 0; b < batch; ++b) {
        const double ang = frame_angles ? frame_angles[b] : 0.0;
        verify_single_2d_path(
            paths + b * points * 2,
            points,
            obstacles ? (obstacles + b * max_obstacles * 5) : nullptr,
            obstacle_counts[b],
            bounds + b * 4,
            robot_radii[b],
            status[b],
            min_clearance[b],
            worst_segment[b],
            worst_obstacle[b],
            ang,
            clearance_eps
        );
    }
    return 0;
}

NMD_API int32_t nmd_verify_paths_box_v1(
    const double* paths,
    const double* boxes,
    const int32_t* box_counts,
    const double* bounds,
    const double* robot_radii,
    double clearance_eps,
    int64_t batch,
    int32_t points,
    int32_t max_boxes,
    int32_t threads,
    uint8_t* status,
    double* min_clearance,
    int32_t* worst_segment,
    int32_t* worst_box
) {
    if (!paths || !box_counts || !bounds || !robot_radii ||
        !status || !min_clearance || !worst_segment || !worst_box) {
        return set_error(-1, "null pointer passed to nmd_verify_paths_box_v1");
    }
    if (max_boxes > 0 && !boxes) {
        return set_error(-1, "null boxes with max_boxes > 0");
    }
    if (batch < 0 || points < 2 || max_boxes < 0 || !std::isfinite(clearance_eps) || clearance_eps < 0.0) {
        return set_error(-2, "invalid dimensions or clearance_eps in nmd_verify_paths_box_v1");
    }
    if (batch == 0) return 0;

    if (!check_finite_array(paths, batch * points * 2) ||
        !check_finite_array(bounds, batch * 4) ||
        !check_finite_array(robot_radii, batch)) {
        return set_error(-3, "nonfinite input in nmd_verify_paths_box_v1");
    }
    for (int64_t b = 0; b < batch; ++b) {
        if (robot_radii[b] < 0.0) return set_error(-2, "negative robot_radius");
        const int32_t nb = box_counts[b];
        if (nb < 0 || nb > max_boxes) return set_error(-2, "box_count out of range");
        if (nb > 0 && !check_finite_array(boxes + b * max_boxes * 4, static_cast<int64_t>(nb) * 4)) {
            return set_error(-3, "nonfinite box coordinate");
        }
    }

#ifdef _OPENMP
    const int n_threads = threads > 0 ? threads : omp_get_max_threads();
    #pragma omp parallel for if (batch >= 16) schedule(static) num_threads(n_threads)
#endif
    for (int64_t b = 0; b < batch; ++b) {
        verify_single_2d_path_boxes(
            paths + b * points * 2,
            points,
            boxes ? (boxes + b * max_boxes * 4) : nullptr,
            box_counts[b],
            bounds + b * 4,
            robot_radii[b],
            clearance_eps,
            status[b],
            min_clearance[b],
            worst_segment[b],
            worst_box[b]
        );
    }
    return 0;
}

NMD_API int32_t nmd_synthesize_negatives_v1(
    const float* clean_z,
    const double* starts,
    const double* goals,
    const double* obstacles,
    const int32_t* obstacle_counts,
    const double* bounds,
    const double* frame_angles,
    const double* robot_radii,
    const uint64_t* seeds,
    int64_t batch,
    int32_t max_obstacles,
    int32_t k_waypoints,
    int32_t num_negatives,
    double residual_bound,
    double clearance_eps,
    int32_t threads,
    float* neg_z,
    uint8_t* neg_valid_mask
) {
    if (!clean_z || !starts || !goals || !obstacle_counts || !bounds || !robot_radii || !seeds ||
        !neg_z || !neg_valid_mask) {
        return set_error(-1, "null pointer in nmd_synthesize_negatives_v1");
    }
    if (max_obstacles > 0 && !obstacles) return set_error(-1, "null obstacles");
    if (batch < 0 || max_obstacles < 0 || k_waypoints < 1 || num_negatives < 0 ||
        !std::isfinite(residual_bound) || residual_bound <= 0.0 ||
        !std::isfinite(clearance_eps) || clearance_eps < 0.0) {
        return set_error(-2, "invalid dimensions in nmd_synthesize_negatives_v1");
    }
    if (batch == 0 || num_negatives == 0) return 0;

    if (!check_finite_array(starts, batch * 2) ||
        !check_finite_array(goals, batch * 2) ||
        !check_finite_array(bounds, batch * 4) ||
        !check_finite_array(robot_radii, batch) ||
        (frame_angles && !check_finite_array(frame_angles, batch))) {
        return set_error(-3, "nonfinite input in nmd_synthesize_negatives_v1");
    }

    const int32_t P = k_waypoints + 2;
    const int32_t D = k_waypoints * 2;

#ifdef _OPENMP
    const int n_threads = threads > 0 ? threads : omp_get_max_threads();
    #pragma omp parallel for if (batch >= 16) schedule(static) num_threads(n_threads)
#endif
    for (int64_t b = 0; b < batch; ++b) {
        SplitMix64 rng(seeds[b]);
        auto draw_normal = [&]() -> double {
            const double u1 = std::max(1e-12, rng.uniform01());
            const double u2 = rng.uniform01();
            return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
        };

        const double sx = starts[b * 2], sy = starts[b * 2 + 1];
        const double gx = goals[b * 2], gy = goals[b * 2 + 1];
        const double mx = 0.5 * (sx + gx), my = 0.5 * (sy + gy);
        const double dx = gx - sx, dy = gy - sy;
        const double dist = std::hypot(dx, dy);
        const double e1x = dist > 1e-12 ? dx / dist : 1.0;
        const double e1y = dist > 1e-12 ? dy / dist : 0.0;
        const double e2x = -e1y, e2y = e1x;
        const double inv_scale = 0.5 * dist;

        const double* obs = obstacles ? (obstacles + b * max_obstacles * 5) : nullptr;
        const int32_t n_obs = obstacle_counts[b];
        const double* bnd = bounds + b * 4;
        const double ang = frame_angles ? frame_angles[b] : 0.0;
        const double rr = robot_radii[b];
        const float* cz = clean_z + b * D;
        float* out_base = neg_z + b * static_cast<int64_t>(num_negatives) * D;
        uint8_t* mask_base = neg_valid_mask + b * num_negatives;

        std::memset(out_base, 0, static_cast<size_t>(num_negatives) * static_cast<size_t>(D) * sizeof(float));
        std::memset(mask_base, 0, static_cast<size_t>(num_negatives));

        std::vector<float> cand(static_cast<size_t>(D));
        std::vector<double> w_path(static_cast<size_t>(P) * 2);
        int32_t found = 0;

        auto try_candidate = [&](const std::vector<float>& c_raw) -> bool {
            // 1. Clip to residual_bound and roundtrip through FP32 BEFORE verification!
            for (int32_t i = 0; i < D; ++i) {
                const double v = std::max(-residual_bound, std::min(residual_bound, static_cast<double>(c_raw[i])));
                cand[i] = static_cast<float>(v);
            }
            // Reject near-duplicates against already accepted negatives for this example
            for (int32_t prev = 0; prev < found; ++prev) {
                const float* p_ptr = out_base + prev * D;
                double sq = 0.0;
                for (int32_t i = 0; i < D; ++i) {
                    const double diff = static_cast<double>(cand[i]) - static_cast<double>(p_ptr[i]);
                    sq += diff * diff;
                }
                if (std::sqrt(sq / static_cast<double>(D)) < 0.06) return false;
            }
            // 2. Reconstruct world path from exact FP32 canonical residual
            w_path[0] = sx; w_path[1] = sy;
            w_path[(P - 1) * 2] = gx; w_path[(P - 1) * 2 + 1] = gy;
            for (int32_t k = 0; k < k_waypoints; ++k) {
                const double alpha = static_cast<double>(k + 1) / static_cast<double>(k_waypoints + 1);
                const double cx = (-1.0 + 2.0 * alpha) + static_cast<double>(cand[k * 2]);
                const double cy = static_cast<double>(cand[k * 2 + 1]);
                w_path[(k + 1) * 2] = mx + inv_scale * (cx * e1x + cy * e2x);
                w_path[(k + 1) * 2 + 1] = my + inv_scale * (cx * e1y + cy * e2y);
            }
            uint8_t st = 0; double mc = 0.0; int32_t ws = -1, wo = -1;
            verify_single_2d_path(w_path.data(), P, obs, n_obs, bnd, rr, st, mc, ws, wo, ang, clearance_eps);
            // Accept only verified colliding trajectories (preferring obstacle collision wo >= 0)
            if (st == 0) {
                std::memcpy(out_base + found * D, cand.data(), static_cast<size_t>(D) * sizeof(float));
                mask_base[found] = 1;
                ++found;
                return true;
            }
            return false;
        };

        // Diverse candidate schedule: hard near-boundary perturbations, opposite-side mirror,
        // straight-line shortcuts with small jitter, and structured multi-scale perturbations.
        std::vector<float> tmp(static_cast<size_t>(D));
        const double scales[6] = {0.14, 0.24, 0.38, 0.55, 0.78, 0.95};
        for (int32_t attempt = 0; attempt < 64 && found < num_negatives; ++attempt) {
            if (attempt == 0) {
                // Opposite-side mirror (hard topological negative)
                for (int32_t k = 0; k < k_waypoints; ++k) {
                    tmp[k * 2] = cz[k * 2] + static_cast<float>(0.04 * draw_normal());
                    tmp[k * 2 + 1] = -0.85f * cz[k * 2 + 1] + static_cast<float>(0.06 * draw_normal());
                }
            } else if (attempt == 1) {
                // Smooth shrinkage toward obstacle corridor with random jitter (distinct from z=0)
                const double shrink = 0.20 + 0.35 * rng.uniform01();
                for (int32_t i = 0; i < D; ++i) {
                    tmp[i] = static_cast<float>(shrink * static_cast<double>(cz[i]) + 0.08 * draw_normal());
                }
            } else if (attempt == 2) {
                // Straight-line perturbation (near z=0, never bit-identical across scenes)
                for (int32_t i = 0; i < D; ++i) {
                    tmp[i] = static_cast<float>(0.05 * draw_normal());
                }
            } else if (attempt % 2 == 1) {
                // Hard local perturbation around clean expert (forces crisp energy wall!)
                const double sc = scales[(attempt / 2) % 6];
                for (int32_t i = 0; i < D; ++i) {
                    tmp[i] = static_cast<float>(static_cast<double>(cz[i]) + sc * draw_normal());
                }
            } else {
                // Global smooth low-frequency Fourier-like random trajectory
                const double a1 = (2.0 * rng.uniform01() - 1.0) * 0.9;
                const double a2 = (2.0 * rng.uniform01() - 1.0) * 0.45;
                const double b1 = (2.0 * rng.uniform01() - 1.0) * 0.45;
                for (int32_t k = 0; k < k_waypoints; ++k) {
                    const double ph = 3.14159265358979323846 * static_cast<double>(k + 1) / static_cast<double>(k_waypoints + 1);
                    tmp[k * 2] = static_cast<float>(b1 * std::sin(2.0 * ph) + 0.08 * draw_normal());
                    tmp[k * 2 + 1] = static_cast<float>(a1 * std::sin(ph) + a2 * std::sin(2.0 * ph) + 0.08 * draw_normal());
                }
            }
            try_candidate(tmp);
        }
    }
    return 0;
}

NMD_API int32_t nmd_verify_arm_v1(
    const double* joint_paths,
    const double* link_lengths,
    const double* link_radii,
    const double* base_xy,
    const double* obstacles,
    const int32_t* obstacle_counts,
    const double* joint_limits,
    int64_t batch,
    int32_t points,
    int32_t max_obstacles,
    int32_t max_depth,
    double numerical_margin,
    uint8_t check_self_collision,
    int32_t threads,
    uint8_t* status,
    double* clearance_lower_bound,
    int64_t* intervals_checked
) {
    if (!joint_paths || !link_lengths || !link_radii || !base_xy || !obstacle_counts ||
        !joint_limits || !status || !clearance_lower_bound || !intervals_checked) {
        return set_error(-1, "null pointer passed to nmd_verify_arm_v1");
    }
    if (max_obstacles > 0 && !obstacles) {
        return set_error(-1, "null obstacles with max_obstacles > 0");
    }
    if (batch < 0 || points < 2 || max_obstacles < 0 || max_depth < 0 || max_depth > 24) {
        return set_error(-2, "invalid dimensions in nmd_verify_arm_v1");
    }
    if (batch == 0) return 0;

    if (!check_finite_array(joint_paths, batch * points * ARM_DOF) ||
        !check_finite_array(link_lengths, batch * ARM_DOF) ||
        !check_finite_array(link_radii, batch * ARM_DOF) ||
        !check_finite_array(base_xy, batch * 2) ||
        !check_finite_array(joint_limits, batch * ARM_DOF * 2) ||
        !std::isfinite(numerical_margin) || numerical_margin < 0.0) {
        return set_error(-3, "nonfinite input in nmd_verify_arm_v1");
    }
    for (int64_t b = 0; b < batch; ++b) {
        const int32_t n_obs = obstacle_counts[b];
        if (n_obs < 0 || n_obs > max_obstacles) {
            return set_error(-2, "obstacle_count out of range");
        }
        if (n_obs > 0 && !check_finite_array(obstacles + b * max_obstacles * 5, static_cast<int64_t>(n_obs) * 5)) {
            return set_error(-3, "nonfinite obstacle in nmd_verify_arm_v1");
        }
    }

#ifdef _OPENMP
    const int n_threads = threads > 0 ? threads : omp_get_max_threads();
    #pragma omp parallel for if (batch >= 16) schedule(static) num_threads(n_threads)
#endif
    for (int64_t b = 0; b < batch; ++b) {
        const double* qp = joint_paths + b * points * ARM_DOF;
        const double* ll = link_lengths + b * ARM_DOF;
        const double* lr = link_radii + b * ARM_DOF;
        const double* bxy = base_xy + b * 2;
        const double* ob = obstacles ? (obstacles + b * max_obstacles * 5) : nullptr;
        const int32_t no = obstacle_counts[b];
        const double* jl = joint_limits + b * ARM_DOF * 2;

        uint8_t final_st = 1;
        double min_lb = std::numeric_limits<double>::infinity();
        int64_t total_iv = 0;

        for (int32_t s = 0; s < points - 1; ++s) {
            double seg_lb = 0.0;
            uint8_t seg_st = verify_arm_edge(
                qp + s * ARM_DOF, qp + (s + 1) * ARM_DOF,
                ll, lr, bxy, ob, no, jl, max_depth, numerical_margin,
                check_self_collision != 0, seg_lb, total_iv
            );
            if (seg_lb < min_lb) min_lb = seg_lb;
            if (seg_st == 0) { final_st = 0; break; }
            if (seg_st == 2) final_st = 2;
        }
        status[b] = final_st;
        clearance_lower_bound[b] = min_lb;
        intervals_checked[b] = total_iv;
    }
    return 0;
}

NMD_API int32_t nmd_rrt_connect_v1(
    const double* starts,
    const double* goals,
    const double* obstacles,
    const int32_t* obstacle_counts,
    const double* bounds,
    const double* robot_radii,
    const uint64_t* seeds,
    int64_t batch,
    int32_t max_obstacles,
    int32_t interior_points,
    int32_t max_experts,
    int32_t restarts,
    int32_t max_nodes,
    int32_t shortcut_attempts,
    double step_size,
    double goal_bias,
    int32_t threads,
    double* expert_paths,
    int32_t* expert_counts,
    int64_t* edge_checks,
    uint8_t* status
) {
    if (!starts || !goals || !obstacle_counts || !bounds || !robot_radii || !seeds ||
        !expert_paths || !expert_counts || !edge_checks || !status) {
        return set_error(-1, "null pointer in nmd_rrt_connect_v1");
    }
    if (max_obstacles > 0 && !obstacles) return set_error(-1, "null obstacles");
    if (batch < 0 || interior_points < 1 || max_experts < 1 || restarts < 1 || max_nodes < 2 ||
        !std::isfinite(step_size) || step_size <= 0.0 ||
        !std::isfinite(goal_bias) || goal_bias < 0.0 || goal_bias > 1.0) {
        return set_error(-2, "invalid parameter in nmd_rrt_connect_v1");
    }
    if (batch == 0) return 0;

    if (!check_finite_array(starts, batch * 2) ||
        !check_finite_array(goals, batch * 2) ||
        !check_finite_array(bounds, batch * 4) ||
        !check_finite_array(robot_radii, batch)) {
        return set_error(-3, "nonfinite input in nmd_rrt_connect_v1");
    }
    for (int64_t b = 0; b < batch; ++b) {
        if (robot_radii[b] < 0.0) return set_error(-2, "negative robot_radius in nmd_rrt_connect_v1");
        const int32_t n_obs = obstacle_counts[b];
        if (n_obs < 0 || n_obs > max_obstacles) return set_error(-2, "obstacle_count out of range");
        if (n_obs > 0 && !check_finite_array(obstacles + b * max_obstacles * 5, static_cast<int64_t>(n_obs) * 5)) {
            return set_error(-3, "nonfinite obstacle in nmd_rrt_connect_v1");
        }
    }

    const int32_t P = interior_points + 2;
    int32_t alloc_err = 0;

#ifdef _OPENMP
    const int n_threads = threads > 0 ? threads : omp_get_max_threads();
    #pragma omp parallel for if (batch >= 16) schedule(static) num_threads(n_threads)
#endif
    for (int64_t b = 0; b < batch; ++b) {
        try {
            const double sx = starts[b * 2], sy = starts[b * 2 + 1];
            const double gx = goals[b * 2], gy = goals[b * 2 + 1];
            const double* obs = obstacles ? (obstacles + b * max_obstacles * 5) : nullptr;
            const int32_t n_obs = obstacle_counts[b];
            const double* bnd = bounds + b * 4;
            const double rr = robot_radii[b];
            const double xmin = bnd[0] + rr, ymin = bnd[1] + rr;
            const double xmax = bnd[2] - rr, ymax = bnd[3] - rr;

            int32_t found = 0;
            int64_t checks = 0;
            std::vector<std::vector<double>> accepted;
            accepted.reserve(static_cast<size_t>(max_experts));

            auto is_diverse = [&](const std::vector<double>& cand) -> bool {
                for (const auto& prev : accepted) {
                    double sq = 0.0;
                    for (int32_t i = 1; i < P - 1; ++i) {
                        const double dx = cand[i * 2] - prev[i * 2];
                        const double dy = cand[i * 2 + 1] - prev[i * 2 + 1];
                        sq += dx * dx + dy * dy;
                    }
                    const double rms = std::sqrt(sq / static_cast<double>(interior_points));
                    if (rms < 0.12) return false;
                }
                return true;
            };

            struct Node { double x, y; int parent; };

            for (int32_t r = 0; r < restarts && found < max_experts; ++r) {
                SplitMix64 rng(mix_seed(seeds[b], static_cast<uint64_t>(r) + 1ULL));

                // Direct connection attempt on first restart
                if (r == 0) {
                    ++checks;
                    if (verify_single_2d_edge(sx, sy, gx, gy, obs, n_obs, bnd, rr)) {
                        std::vector<std::array<double, 2>> raw = {{sx, sy}, {gx, gy}};
                        std::vector<double> flat;
                        if (resample_and_verify_2d(raw, P, obs, n_obs, bnd, rr, flat)) {
                            accepted.push_back(flat);
                            ++found;
                            continue;
                        }
                    }
                }

                std::vector<Node> tree_a;
                std::vector<Node> tree_b;
                tree_a.reserve(static_cast<size_t>(max_nodes));
                tree_b.reserve(static_cast<size_t>(max_nodes));
                tree_a.push_back({sx, sy, -1});
                tree_b.push_back({gx, gy, -1});
                bool a_is_start = true;
                bool connected = false;
                int conn_a = -1, conn_b = -1;

                auto nearest = [](const std::vector<Node>& tr, double qx, double qy) -> int {
                    int best = 0;
                    double best_d2 = std::numeric_limits<double>::infinity();
                    for (int i = 0; i < static_cast<int>(tr.size()); ++i) {
                        const double dx = tr[i].x - qx, dy = tr[i].y - qy;
                        const double d2 = dx * dx + dy * dy;
                        if (d2 < best_d2) { best_d2 = d2; best = i; }
                    }
                    return best;
                };

                for (int32_t it = 0; it < max_nodes && !connected; ++it) {
                    double qx, qy;
                    if (rng.uniform01() < goal_bias) {
                        qx = a_is_start ? gx : sx;
                        qy = a_is_start ? gy : sy;
                    } else {
                        qx = xmin + (xmax - xmin) * rng.uniform01();
                        qy = ymin + (ymax - ymin) * rng.uniform01();
                    }

                    // Extend tree_a toward q
                    int na = nearest(tree_a, qx, qy);
                    double dx = qx - tree_a[na].x, dy = qy - tree_a[na].y;
                    double dist = std::hypot(dx, dy);
                    if (dist < 1e-12) continue;
                    double nx = qx, ny = qy;
                    if (dist > step_size) {
                        nx = tree_a[na].x + dx * (step_size / dist);
                        ny = tree_a[na].y + dy * (step_size / dist);
                    }
                    ++checks;
                    if (!verify_single_2d_edge(tree_a[na].x, tree_a[na].y, nx, ny, obs, n_obs, bnd, rr)) {
                        std::swap(tree_a, tree_b);
                        a_is_start = !a_is_start;
                        continue;
                    }
                    int new_a = static_cast<int>(tree_a.size());
                    tree_a.push_back({nx, ny, na});

                    // Connect tree_b greedily toward (nx, ny)
                    int nb = nearest(tree_b, nx, ny);
                    while (static_cast<int32_t>(tree_b.size()) < max_nodes) {
                        double bdx = nx - tree_b[nb].x, bdy = ny - tree_b[nb].y;
                        double bdist = std::hypot(bdx, bdy);
                        if (bdist <= step_size) {
                            ++checks;
                            if (verify_single_2d_edge(tree_b[nb].x, tree_b[nb].y, nx, ny, obs, n_obs, bnd, rr)) {
                                connected = true;
                                conn_a = new_a;
                                conn_b = nb;
                            }
                            break;
                        }
                        double bnx = tree_b[nb].x + bdx * (step_size / bdist);
                        double bny = tree_b[nb].y + bdy * (step_size / bdist);
                        ++checks;
                        if (!verify_single_2d_edge(tree_b[nb].x, tree_b[nb].y, bnx, bny, obs, n_obs, bnd, rr)) {
                            break;
                        }
                        int new_b = static_cast<int>(tree_b.size());
                        tree_b.push_back({bnx, bny, nb});
                        nb = new_b;
                    }

                    if (!connected) {
                        std::swap(tree_a, tree_b);
                        a_is_start = !a_is_start;
                    }
                }

                if (!connected) continue;

                // Reconstruct start -> goal
                std::vector<std::array<double, 2>> path_a, path_b;
                for (int i = conn_a; i != -1; i = tree_a[i].parent) path_a.push_back({tree_a[i].x, tree_a[i].y});
                for (int i = conn_b; i != -1; i = tree_b[i].parent) path_b.push_back({tree_b[i].x, tree_b[i].y});
                std::vector<std::array<double, 2>> raw;
                if (a_is_start) {
                    std::reverse(path_a.begin(), path_a.end());
                    raw = std::move(path_a);
                    raw.insert(raw.end(), path_b.begin(), path_b.end());
                } else {
                    std::reverse(path_b.begin(), path_b.end());
                    raw = std::move(path_b);
                    raw.insert(raw.end(), path_a.begin(), path_a.end());
                }

                // Randomized verified shortcutting
                for (int32_t sc = 0; sc < shortcut_attempts && raw.size() > 2; ++sc) {
                    int npts = static_cast<int>(raw.size());
                    int i = rng.draw(npts);
                    int j = rng.draw(npts);
                    if (i > j) std::swap(i, j);
                    if (j - i <= 1) continue;
                    ++checks;
                    if (verify_single_2d_edge(raw[i][0], raw[i][1], raw[j][0], raw[j][1], obs, n_obs, bnd, rr)) {
                        raw.erase(raw.begin() + i + 1, raw.begin() + j);
                    }
                }

                std::vector<double> flat;
                if (resample_and_verify_2d(raw, P, obs, n_obs, bnd, rr, flat)) {
                    if (accepted.empty() || is_diverse(flat)) {
                        accepted.push_back(std::move(flat));
                        ++found;
                    }
                }
            }

            double* dst = expert_paths + b * max_experts * P * 2;
            std::memset(dst, 0, static_cast<size_t>(max_experts) * P * 2 * sizeof(double));
            for (int32_t e = 0; e < found; ++e) {
                std::memcpy(dst + e * P * 2, accepted[e].data(), static_cast<size_t>(P) * 2 * sizeof(double));
            }
            expert_counts[b] = found;
            edge_checks[b] = checks;
            status[b] = (found > 0) ? 1 : 3;
        } catch (...) {
            #pragma omp atomic write
            alloc_err = -4;
        }
    }
    if (alloc_err != 0) return set_error(alloc_err, "allocation failure in nmd_rrt_connect_v1");
    return 0;
}

NMD_API int32_t nmd_rrt_arm_v1(
    const double* starts,
    const double* goals,
    const double* link_lengths,
    const double* link_radii,
    const double* base_xy,
    const double* obstacles,
    const int32_t* obstacle_counts,
    const double* joint_limits,
    const uint64_t* seeds,
    int64_t batch,
    int32_t max_obstacles,
    int32_t interior_points,
    int32_t max_experts,
    int32_t restarts,
    int32_t max_nodes,
    int32_t shortcut_attempts,
    int32_t max_depth,
    double step_size,
    double goal_bias,
    double numerical_margin,
    uint8_t check_self_collision,
    int32_t threads,
    double* expert_paths,
    int32_t* expert_counts,
    int64_t* edge_checks,
    uint8_t* status
) {
    if (!starts || !goals || !link_lengths || !link_radii || !base_xy || !obstacle_counts ||
        !joint_limits || !seeds || !expert_paths || !expert_counts || !edge_checks || !status) {
        return set_error(-1, "null pointer in nmd_rrt_arm_v1");
    }
    if (max_obstacles > 0 && !obstacles) return set_error(-1, "null obstacles");
    if (batch < 0 || interior_points < 1 || max_experts < 1 || restarts < 1 || max_nodes < 2 ||
        !std::isfinite(step_size) || step_size <= 0.0 ||
        !std::isfinite(goal_bias) || goal_bias < 0.0 || goal_bias > 1.0 ||
        !std::isfinite(numerical_margin) || numerical_margin < 0.0 ||
        max_depth < 0 || max_depth > 24) {
        return set_error(-2, "invalid parameter in nmd_rrt_arm_v1");
    }
    if (batch == 0) return 0;

    if (!check_finite_array(starts, batch * ARM_DOF) ||
        !check_finite_array(goals, batch * ARM_DOF) ||
        !check_finite_array(link_lengths, batch * ARM_DOF) ||
        !check_finite_array(link_radii, batch * ARM_DOF) ||
        !check_finite_array(base_xy, batch * 2) ||
        !check_finite_array(joint_limits, batch * ARM_DOF * 2)) {
        return set_error(-3, "nonfinite input in nmd_rrt_arm_v1");
    }
    for (int64_t b = 0; b < batch; ++b) {
        const int32_t n_obs = obstacle_counts[b];
        if (n_obs < 0 || n_obs > max_obstacles) return set_error(-2, "obstacle_count out of range");
        if (n_obs > 0 && !check_finite_array(obstacles + b * max_obstacles * 5, static_cast<int64_t>(n_obs) * 5)) {
            return set_error(-3, "nonfinite obstacle in nmd_rrt_arm_v1");
        }
    }

    const int32_t P = interior_points + 2;
    int32_t alloc_err = 0;

#ifdef _OPENMP
    const int n_threads = threads > 0 ? threads : omp_get_max_threads();
    #pragma omp parallel for if (batch >= 16) schedule(static) num_threads(n_threads)
#endif
    for (int64_t b = 0; b < batch; ++b) {
        try {
            const double* s_q = starts + b * ARM_DOF;
            const double* g_q = goals + b * ARM_DOF;
            const double* ll = link_lengths + b * ARM_DOF;
            const double* lr = link_radii + b * ARM_DOF;
            const double* bxy = base_xy + b * 2;
            const double* obs = obstacles ? (obstacles + b * max_obstacles * 5) : nullptr;
            const int32_t n_obs = obstacle_counts[b];
            const double* jl = joint_limits + b * ARM_DOF * 2;
            const bool self_c = check_self_collision != 0;

            int32_t found = 0;
            int64_t checks = 0;
            std::vector<std::vector<double>> accepted;
            accepted.reserve(static_cast<size_t>(max_experts));

            auto dist6 = [](const std::array<double, ARM_DOF>& a, const std::array<double, ARM_DOF>& c) -> double {
                double sq = 0.0;
                for (int d = 0; d < ARM_DOF; ++d) { const double x = a[d] - c[d]; sq += x * x; }
                return std::sqrt(sq);
            };
            auto edge_ok = [&](const double a[ARM_DOF], const double c[ARM_DOF]) -> bool {
                ++checks;
                double lb = 0.0; int64_t iv = 0;
                return verify_arm_edge(a, c, ll, lr, bxy, obs, n_obs, jl, max_depth, numerical_margin, self_c, lb, iv) == 1;
            };
            auto is_diverse = [&](const std::vector<double>& cand) -> bool {
                for (const auto& prev : accepted) {
                    double sq = 0.0;
                    for (int32_t i = 1; i < P - 1; ++i) {
                        for (int d = 0; d < ARM_DOF; ++d) {
                            const double diff = cand[i * ARM_DOF + d] - prev[i * ARM_DOF + d];
                            sq += diff * diff;
                        }
                    }
                    if (std::sqrt(sq / static_cast<double>(interior_points)) < 0.25) return false;
                }
                return true;
            };

            struct Node { std::array<double, ARM_DOF> q; int parent; };
            std::array<double, ARM_DOF> sq_arr{}, gq_arr{};
            for (int d = 0; d < ARM_DOF; ++d) { sq_arr[d] = s_q[d]; gq_arr[d] = g_q[d]; }

            for (int32_t r = 0; r < restarts && found < max_experts; ++r) {
                SplitMix64 rng(mix_seed(seeds[b], static_cast<uint64_t>(r) + 1ULL));
                if (r == 0 && edge_ok(s_q, g_q)) {
                    std::vector<std::array<double, ARM_DOF>> raw = {sq_arr, gq_arr};
                    std::vector<double> flat;
                    if (resample_and_verify_arm(raw, P, ll, lr, bxy, obs, n_obs, jl, max_depth, numerical_margin, self_c, flat)) {
                        accepted.push_back(std::move(flat));
                        ++found;
                        continue;
                    }
                }

                std::vector<Node> tree_a, tree_b;
                tree_a.reserve(static_cast<size_t>(max_nodes));
                tree_b.reserve(static_cast<size_t>(max_nodes));
                tree_a.push_back({sq_arr, -1});
                tree_b.push_back({gq_arr, -1});
                bool a_is_start = true;
                bool connected = false;
                int conn_a = -1, conn_b = -1;

                auto nearest = [&](const std::vector<Node>& tr, const std::array<double, ARM_DOF>& q) -> int {
                    int best = 0; double bd = std::numeric_limits<double>::infinity();
                    for (int i = 0; i < static_cast<int>(tr.size()); ++i) {
                        double d = dist6(tr[i].q, q);
                        if (d < bd) { bd = d; best = i; }
                    }
                    return best;
                };

                for (int32_t it = 0; it < max_nodes && !connected; ++it) {
                    std::array<double, ARM_DOF> q{};
                    if (rng.uniform01() < goal_bias) {
                        q = a_is_start ? gq_arr : sq_arr;
                    } else {
                        for (int d = 0; d < ARM_DOF; ++d) {
                            q[d] = jl[d * 2] + (jl[d * 2 + 1] - jl[d * 2]) * rng.uniform01();
                        }
                    }

                    int na = nearest(tree_a, q);
                    double dist = dist6(tree_a[na].q, q);
                    if (dist < 1e-12) continue;
                    std::array<double, ARM_DOF> nq = q;
                    if (dist > step_size) {
                        const double scale = step_size / dist;
                        for (int d = 0; d < ARM_DOF; ++d) nq[d] = tree_a[na].q[d] + (q[d] - tree_a[na].q[d]) * scale;
                    }
                    if (!edge_ok(tree_a[na].q.data(), nq.data())) {
                        std::swap(tree_a, tree_b);
                        a_is_start = !a_is_start;
                        continue;
                    }
                    int new_a = static_cast<int>(tree_a.size());
                    tree_a.push_back({nq, na});

                    int nb = nearest(tree_b, nq);
                    while (static_cast<int32_t>(tree_b.size()) < max_nodes) {
                        double bdist = dist6(tree_b[nb].q, nq);
                        if (bdist <= step_size) {
                            if (edge_ok(tree_b[nb].q.data(), nq.data())) {
                                connected = true; conn_a = new_a; conn_b = nb;
                            }
                            break;
                        }
                        std::array<double, ARM_DOF> bnq{};
                        const double scale = step_size / bdist;
                        for (int d = 0; d < ARM_DOF; ++d) bnq[d] = tree_b[nb].q[d] + (nq[d] - tree_b[nb].q[d]) * scale;
                        if (!edge_ok(tree_b[nb].q.data(), bnq.data())) break;
                        int new_b = static_cast<int>(tree_b.size());
                        tree_b.push_back({bnq, nb});
                        nb = new_b;
                    }
                    if (!connected) {
                        std::swap(tree_a, tree_b);
                        a_is_start = !a_is_start;
                    }
                }

                if (!connected) continue;

                std::vector<std::array<double, ARM_DOF>> path_a, path_b, raw;
                for (int i = conn_a; i != -1; i = tree_a[i].parent) path_a.push_back(tree_a[i].q);
                for (int i = conn_b; i != -1; i = tree_b[i].parent) path_b.push_back(tree_b[i].q);
                if (a_is_start) {
                    std::reverse(path_a.begin(), path_a.end());
                    raw = std::move(path_a);
                    raw.insert(raw.end(), path_b.begin(), path_b.end());
                } else {
                    std::reverse(path_b.begin(), path_b.end());
                    raw = std::move(path_b);
                    raw.insert(raw.end(), path_a.begin(), path_a.end());
                }

                for (int32_t sc = 0; sc < shortcut_attempts && raw.size() > 2; ++sc) {
                    int npts = static_cast<int>(raw.size());
                    int i = rng.draw(npts), j = rng.draw(npts);
                    if (i > j) std::swap(i, j);
                    if (j - i <= 1) continue;
                    if (edge_ok(raw[i].data(), raw[j].data())) {
                        raw.erase(raw.begin() + i + 1, raw.begin() + j);
                    }
                }

                std::vector<double> flat;
                if (resample_and_verify_arm(raw, P, ll, lr, bxy, obs, n_obs, jl, max_depth, numerical_margin, self_c, flat)) {
                    if (accepted.empty() || is_diverse(flat)) {
                        accepted.push_back(std::move(flat));
                        ++found;
                    }
                }
            }

            double* dst = expert_paths + b * max_experts * P * ARM_DOF;
            std::memset(dst, 0, static_cast<size_t>(max_experts) * P * ARM_DOF * sizeof(double));
            for (int32_t e = 0; e < found; ++e) {
                std::memcpy(dst + e * P * ARM_DOF, accepted[e].data(), static_cast<size_t>(P) * ARM_DOF * sizeof(double));
            }
            expert_counts[b] = found;
            edge_checks[b] = checks;
            status[b] = (found > 0) ? 1 : 3;
        } catch (...) {
            #pragma omp atomic write
            alloc_err = -4;
        }
    }
    if (alloc_err != 0) return set_error(alloc_err, "allocation failure in nmd_rrt_arm_v1");
    return 0;
}

NMD_API int32_t nmd_paired_bootstrap_v1(
    const double* paired_deltas,
    const int64_t* stratum_offsets,
    int64_t scene_groups,
    int32_t contrasts,
    int32_t strata,
    int32_t replicates,
    uint64_t seed,
    int32_t threads,
    double* observed_means,
    double* replicate_means
) {
    if (!paired_deltas || !stratum_offsets || !observed_means || !replicate_means) {
        return set_error(-1, "null pointer in nmd_paired_bootstrap_v1");
    }
    if (scene_groups < 1 || contrasts < 1 || strata < 1 || replicates < 1) {
        return set_error(-2, "invalid dimensions in nmd_paired_bootstrap_v1");
    }
    if (stratum_offsets[0] != 0 || stratum_offsets[strata] != scene_groups) {
        return set_error(-2, "stratum_offsets must span [0, scene_groups]");
    }
    for (int32_t s = 0; s < strata; ++s) {
        if (stratum_offsets[s + 1] <= stratum_offsets[s]) {
            return set_error(-2, "empty or non-increasing stratum");
        }
    }
    if (!check_finite_array(paired_deltas, scene_groups * contrasts)) {
        return set_error(-3, "nonfinite paired_deltas");
    }

    const double inv_g = 1.0 / static_cast<double>(scene_groups);
    for (int32_t c = 0; c < contrasts; ++c) {
        double sum = 0.0;
        for (int64_t g = 0; g < scene_groups; ++g) {
            sum += paired_deltas[g * contrasts + c];
        }
        observed_means[c] = sum * inv_g;
    }

#ifdef _OPENMP
    const int n_threads = threads > 0 ? threads : omp_get_max_threads();
    #pragma omp parallel for if (replicates >= 64) schedule(static) num_threads(n_threads)
#endif
    for (int32_t rep = 0; rep < replicates; ++rep) {
        SplitMix64 rng(mix_seed(seed, static_cast<uint64_t>(rep) + 1ULL));
        double* out_row = replicate_means + static_cast<int64_t>(rep) * contrasts;
        for (int32_t c = 0; c < contrasts; ++c) out_row[c] = 0.0;
        for (int32_t s = 0; s < strata; ++s) {
            const int64_t lo = stratum_offsets[s];
            const int64_t sz = stratum_offsets[s + 1] - lo;
            for (int64_t k = 0; k < sz; ++k) {
                const int64_t idx = lo + static_cast<int64_t>(rng.draw(static_cast<int>(sz)));
                const double* row = paired_deltas + idx * contrasts;
                for (int32_t c = 0; c < contrasts; ++c) out_row[c] += row[c];
            }
        }
        for (int32_t c = 0; c < contrasts; ++c) out_row[c] *= inv_g;
    }
    return 0;
}

NMD_API int32_t nmd_focused_sat_v1(
    const int32_t* signed_clauses,
    int32_t variables,
    int32_t clauses,
    int64_t flip_limit,
    uint64_t seed,
    int32_t policy,
    uint8_t* assignment,
    int64_t* flips,
    int32_t* residual,
    uint8_t* solved
) {
    if (!signed_clauses || !assignment || !flips || !residual || !solved) {
        return set_error(-1, "null pointer in nmd_focused_sat_v1");
    }
    if (variables < 1 || clauses < 0 || flip_limit < 0 || (policy != 0 && policy != 1)) {
        return set_error(-2, "invalid parameter in nmd_focused_sat_v1");
    }
    try {
        struct Row { int unique[8] = {}; int support = 0, weight = 1, index = 0; };
        std::vector<Row> rows(static_cast<size_t>(clauses));
        std::vector<std::vector<unsigned>> edges(static_cast<size_t>(variables + 1));
        std::vector<int> value(static_cast<size_t>(variables + 1), 0);
        std::vector<int> ageStamp(static_cast<size_t>(variables + 1), -100000);
        std::vector<int64_t> gain(static_cast<size_t>(variables + 1), 0);
        std::vector<int> failed, raised;
        failed.reserve(static_cast<size_t>(clauses));
        raised.reserve(static_cast<size_t>(clauses));

        SplitMix64 rng(seed);
        for (int x = 1; x <= variables; ++x) value[x] = rng.draw(2);

        auto adjustTriple = [&](int c, int amount) {
            Row& r = rows[c];
            gain[r.unique[1]] += amount;
            gain[r.unique[2]] += amount;
            gain[r.unique[4]] += amount;
        };

        for (int c = 0; c < clauses; ++c) {
            Row& r = rows[c];
            for (int j = 0; j < 3; ++j) {
                int lit = signed_clauses[c * 3 + j];
                int x = std::abs(lit);
                if (x < 1 || x > variables) return set_error(-2, "literal out of bounds");
                int bit = 1 << j;
                r.unique[bit] = x;
                edges[x].push_back((static_cast<unsigned>(c) << 3) | static_cast<unsigned>(bit));
                if (value[x] == (lit > 0 ? 1 : 0)) r.support |= bit;
            }
            if (!r.support) {
                r.index = static_cast<int>(failed.size());
                failed.push_back(c);
                adjustTriple(c, 1);
            } else {
                --gain[r.unique[r.support]];
            }
        }

        int64_t tick = 0;
        auto flip = [&](int v) {
            value[v] ^= 1;
            ageStamp[v] = static_cast<int>(++tick);
            for (unsigned code : edges[v]) {
                int c = static_cast<int>(code >> 3);
                Row& r = rows[c];
                int old_s = r.support, now_s = old_s ^ static_cast<int>(code & 7U);
                r.support = now_s;
                gain[r.unique[old_s]] += r.weight;
                gain[r.unique[now_s]] -= r.weight;
                if (!old_s) {
                    int k = r.index, rep = failed.back();
                    failed[k] = rep;
                    rows[rep].index = k;
                    failed.pop_back();
                    adjustTriple(c, -r.weight);
                } else if (!now_s) {
                    r.index = static_cast<int>(failed.size());
                    failed.push_back(c);
                    adjustTriple(c, r.weight);
                }
            }
        };
        auto cool = [&]() {
            size_t keep = 0;
            for (int c : raised) {
                Row& r = rows[c];
                if (r.support) ++gain[r.unique[r.support]];
                else adjustTriple(c, -1);
                if (--r.weight > 1) raised[keep++] = c;
            }
            raised.resize(keep);
        };

        static constexpr int periods[32] = {
            9, 4, 10, 5, 20, 9, 18, 8, 14, 7, 12, 6, 20, 11, 23, 12,
            21, 11, 24, 11, 41, 22, 39, 18, 23, 14, 23, 13, 31, 20, 40, 25
        };

        while (!failed.empty() && tick < flip_limit) {
            int e = static_cast<int>(failed.size());
            int c = failed[rng.draw(e)];
            Row& r = rows[c];
            int64_t best = std::numeric_limits<int64_t>::min();
            int64_t highest = std::numeric_limits<int64_t>::min();
            int choice = 0, last = -100000;
            for (int bit : {1, 2, 4}) {
                int x = r.unique[bit];
                int age = static_cast<int>(tick) - ageStamp[x];
                last = std::max(last, ageStamp[x]);
                best = std::max(best, gain[x]);
                int64_t rank = 129 * (gain[x] - 2 * (age == 0 ? 1 : 0)) + std::min(128, age);
                if (rank > highest) { highest = rank; choice = x; }
            }
            if (best <= 0) {
                int period = 12;
                if (policy == 1) {
                    int ctx = (e <= 2) + 2 * (e >= 6) + 4 * (best < 0) +
                              8 * (r.weight >= 2) + 16 * (static_cast<int>(tick) - last <= 2 && tick >= 3);
                    period = periods[ctx];
                }
                if (rng.draw(period) == 0) cool();
                else {
                    if (r.weight++ == 1) raised.push_back(c);
                    adjustTriple(c, 1);
                }
            }
            flip(choice);
        }

        for (int x = 1; x <= variables; ++x) assignment[x - 1] = static_cast<uint8_t>(value[x]);
        *flips = tick;
        *residual = static_cast<int32_t>(failed.size());
        if (!failed.empty()) {
            *solved = 0;
            return 0;
        }
        // Independent witness verification
        for (int c = 0; c < clauses; ++c) {
            bool ok = false;
            for (int j = 0; j < 3; ++j) {
                int lit = signed_clauses[c * 3 + j];
                ok |= (value[std::abs(lit)] == (lit > 0 ? 1 : 0));
            }
            if (!ok) {
                *solved = 0;
                return set_error(-5, "internal witness verification failed in nmd_focused_sat_v1");
            }
        }
        *solved = 1;
        return 0;
    } catch (const std::bad_alloc&) {
        return set_error(-4, "allocation failure in nmd_focused_sat_v1");
    } catch (...) {
        return set_error(-5, "unexpected exception in nmd_focused_sat_v1");
    }
}

}  // extern "C"
