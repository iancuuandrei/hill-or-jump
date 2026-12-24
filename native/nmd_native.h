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

// ABI version 0x00020000 (v2.0 — backward-compatible with all v1 entrypoints)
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

// Exact continuous segment-capsule verification for 2D polyline paths (v1: axis-aligned, eps=0).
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

// Exact continuous segment-capsule verification (v2): supports oriented workspace bounds & clearance_eps.
// bounds:       [batch, 4] local workspace box (xmin, ymin, xmax, ymax)
// frame_angles: [batch] rotation angle (radians) of workspace box in world frame (nullptr -> 0.0)
// clearance_eps: minimum strictly positive clearance required for status==1 (e.g. 1e-5)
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
);

// Exact continuous segment-to-AABB box verification (for OGBench PointMaze 4x4 wall grids).
// boxes:      [batch, max_boxes, 4]  (xmin, ymin, xmax, ymax)
// box_counts: [batch]
// bounds:     [batch, 4]  world workspace box (xmin, ymin, xmax, ymax)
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
);

// Fast C++20/OpenMP deterministic root-keyed verified negative trajectory synthesizer.
// clean_z:          [batch, k_waypoints, 2] canonical interior residuals (FP32-quantized input)
// starts, goals:    [batch, 2] world start and goal
// obstacles:        [batch, max_obstacles, 5] world capsules
// obstacle_counts:  [batch]
// bounds:           [batch, 4] local workspace bounds
// frame_angles:     [batch] workspace rotation angles (radians)
// robot_radii:      [batch]
// seeds:            [batch] deterministic per-example root-derived RNG seeds
// neg_z:            [batch, num_negatives, k_waypoints, 2] output FP32-roundtripped verified negatives
// neg_valid_mask:   [batch, num_negatives] 1 = verified obstacle/boundary collision, 0 = unavailable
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
);

// Continuous Lipschitz-bisection collision verification for 6-DOF planar arm.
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
