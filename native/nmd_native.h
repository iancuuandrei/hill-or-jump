#pragma once
#include <stdint.h>

#ifdef _WIN32
#define NMD_API __declspec(dllexport)
#else
#define NMD_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// ABI version 0x00010000 (v1.0)
NMD_API uint32_t nmd_abi_version(void);

// Thread-local human-readable diagnostic for last non-zero return code.
NMD_API const char* nmd_last_error(void);

// Return codes:
//   0  success
//  -1  invalid argument (null pointer / invalid enum)
//  -2  invalid dimensions or integer overflow
//  -3  nonfinite input (NaN / Inf)
//  -4  allocation failure
//  -5  internal verification failure
//  -6  unsupported configuration
//
// Per-scene status bytes:
//   0  collision / invalid
//   1  verified feasible
//   2  unresolved (e.g., bisection depth exhausted on arm)
//   3  planning budget exhausted

// Exact continuous segment-capsule verification for 2D polyline paths.
// paths:           [batch, points, 2]
// obstacles:       [batch, max_obstacles, 5]  (ax, ay, bx, by, radius)
// obstacle_counts: [batch]
// bounds:          [batch, 4]  (xmin, ymin, xmax, ymax)
// robot_radii:     [batch]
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
);

// Continuous Lipschitz-bisection collision verification for 6-DOF planar arm.
// joint_paths:  [batch, points, 6]
// link_lengths: [batch, 6]
// link_radii:   [batch, 6]
// base_xy:      [batch, 2]
// obstacles:    [batch, max_obstacles, 5]
// joint_limits: [batch, 6, 2]  (low, high)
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
);

// Multi-modal bidirectional RRT-Connect + shortcutting for 2D navigation scenes.
// expert_paths:  [batch, max_experts, interior_points + 2, 2]
// expert_counts: [batch]
// edge_checks:   [batch]
// status:        [batch]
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
);

// Multi-modal bidirectional RRT-Connect + shortcutting for 6-DOF planar arm.
// expert_paths: [batch, max_experts, interior_points + 2, 6]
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
);

// Stratified paired scene-group bootstrap (deterministic across thread counts).
// paired_deltas:   [scene_groups, contrasts]
// stratum_offsets: [strata + 1]
// observed_means:  [contrasts]
// replicate_means: [replicates, contrasts]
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
);

// Exact FocusedSAT diagnostic engine (bit-exact with focused_sat_diagnostic.cpp).
// policy: 0 = fixed (period=12), 1 = evolved (32-entry compiled table)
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
);

#ifdef __cplusplus
}
#endif
