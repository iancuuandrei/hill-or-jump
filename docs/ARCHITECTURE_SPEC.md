# Architecture Specification — `hill-or-jump`

> **Scope:** Engineering specification for the C++20/OpenMP continuous geometry engine, the factored SE(2)-invariant `EnergyTransformer`, the permutation-equivariant `BarrierGeometryNet`, the 8-branch Crucial Cloning Test, and unified oracle/wall-clock budget accounting. For confirmatory results and repository navigation, see [`README.md`](../README.md) and [`paper/main.pdf`](../paper/main.pdf).

The central experimental question governs every design choice below:

> **Can a learned controller discover nonlocal barrier geometry and persistently reshape a frozen neural energy landscape in a way that improves verified planning success beyond an equally informed, memoryless intervention?**

The architecture is designed to cleanly test three distinct capabilities:

1. Nonlocal observations predict escape geometry better than local derivatives alone.
2. Learned geometric interventions outperform equally informed direct jumps.
3. Retaining those interventions causally improves subsequent search.

Each claim needs an independently executable experiment.

---

## 1. Repository structure

```text
D:\dev\neural-metadynamics\
├── .github/
│   └── workflows/
│       └── ci.yml
├── configs/
│   ├── profiles/
│   │   ├── cpu_smoke.yaml
│   │   ├── rtx5050_smoke.yaml
│   │   ├── rtx5050_medium.yaml
│   │   ├── colab_a100.yaml
│   │   └── colab_blackwell.yaml
│   ├── environments/
│   │   ├── planning_16d.yaml
│   │   ├── planning_32d.yaml
│   │   ├── planning_64d.yaml
│   │   ├── geometric_twins.yaml
│   │   └── planar_arm.yaml
│   ├── experiments/
│   │   ├── 01_analytic_barriers.yaml
│   │   ├── 02_energy_quality.yaml
│   │   ├── 03_focused_sat.yaml
│   │   ├── 04_geometric_twins.yaml
│   │   ├── 05_solver_comparison.yaml
│   │   ├── 06_crucial_cloning.yaml
│   │   ├── 07_memory_ablation.yaml
│   │   ├── 08_scaling.yaml
│   │   └── 09_arm_transfer.yaml
│   └── sweeps/
│       ├── controller_cmaes.yaml
│       └── publication.yaml
├── docs/
│   ├── ARCHITECTURE_SPEC.md
│   ├── MATHEMATICAL_FOUNDATIONS.md
│   ├── EXPERIMENT_PROTOCOL.md
│   ├── ORACLE_ACCOUNTING.md
│   ├── NATIVE_ABI.md
│   ├── DATASET_CARD.md
│   ├── REPRODUCIBILITY.md
│   └── CLAIMS_AND_LIMITATIONS.md
├── native/
│   ├── build_native.py
│   ├── nmd_native.h
│   ├── nmd_native.cpp
│   └── include/
│       ├── geometry.hpp
│       ├── rrt_connect.hpp
│       ├── arm.hpp
│       ├── bootstrap.hpp
│       ├── focused_sat.hpp
│       └── random.hpp
├── src/
│   └── neural_metadynamics/
│       ├── __init__.py
│       ├── __main__.py
│       ├── py.typed
│       ├── cli.py
│       ├── config.py
│       ├── contracts.py
│       ├── native/
│       │   ├── __init__.py
│       │   ├── bindings.py
│       │   ├── reference.py
│       │   └── rng.py
│       ├── envs/
│       │   ├── __init__.py
│       │   ├── scene.py
│       │   ├── geometry.py
│       │   ├── verifier.py
│       │   ├── trajectory.py
│       │   ├── experts.py
│       │   ├── signatures.py
│       │   ├── arm.py
│       │   └── families/
│       │       ├── __init__.py
│       │       ├── u_trap_rotated.py
│       │       ├── nested_s_corridor.py
│       │       ├── geometric_twins.py
│       │       ├── narrow_passage.py
│       │       ├── deceptive_corridor.py
│       │       └── planar_arm_6dof.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── generate.py
│       │   ├── dataset.py
│       │   ├── negatives.py
│       │   ├── splits.py
│       │   └── manifest.py
│       ├── model/
│       │   ├── __init__.py
│       │   ├── tokenization.py
│       │   ├── attention.py
│       │   ├── energy_transformer.py
│       │   ├── analytic_energy.py
│       │   ├── barrier_net.py
│       │   └── controller.py
│       ├── losses/
│       │   ├── __init__.py
│       │   ├── eqm_loss.py
│       │   ├── contrastive.py
│       │   └── intervention.py
│       ├── inference/
│       │   ├── __init__.py
│       │   ├── oracle.py
│       │   ├── budget.py
│       │   ├── curvature.py
│       │   ├── probing.py
│       │   ├── memory.py
│       │   ├── stagnation.py
│       │   ├── state.py
│       │   ├── solvers.py
│       │   └── evolution.py
│       ├── training/
│       │   ├── __init__.py
│       │   ├── energy.py
│       │   ├── collect_interventions.py
│       │   ├── barrier.py
│       │   ├── checkpoint.py
│       │   └── ema.py
│       ├── eval/
│       │   ├── __init__.py
│       │   ├── benchmark.py
│       │   ├── crucial_cloning.py
│       │   ├── twins.py
│       │   ├── basins.py
│       │   ├── metrics.py
│       │   ├── statistics.py
│       │   ├── ablations.py
│       │   └── report.py
│       ├── diagnostics/
│       │   ├── __init__.py
│       │   ├── focused_sat.py
│       │   ├── analytic_barriers.py
│       │   └── representation.py
│       └── runtime/
│           ├── __init__.py
│           ├── device.py
│           ├── precision.py
│           ├── reproducibility.py
│           ├── provenance.py
│           └── timing.py
├── notebooks/
│   ├── 00_Quickstart.ipynb
│   ├── 01_Train_Energy_Transformer.ipynb
│   ├── 02_Learn_Barrier_Geometry.ipynb
│   ├── 03_Crucial_Cloning_Test.ipynb
│   ├── 04_Full_Publication_Sweep.ipynb
│   └── 05_Arm_Transfer.ipynb
├── scripts/
│   ├── doctor.py
│   ├── benchmark_native.py
│   ├── benchmark_memory.py
│   ├── run_experiment.py
│   ├── run_publication.py
│   ├── verify_results.py
│   └── generate_figures.py
├── tests/
│   ├── conftest.py
│   ├── fixtures/
│   ├── unit/
│   ├── parity/
│   ├── integration/
│   └── regression/
├── results/
│   └── README.md
├── paper/
│   ├── main.tex
│   ├── references.bib
│   ├── sections/
│   ├── figures/
│   └── tables/
├── .gitignore
├── CITATION.cff
├── LICENSE
├── README.md
├── pyproject.toml
└── uv.lock
```

Use `frozen=True, slots=True` dataclasses for configuration and immutable data contracts. Mutable solver states have explicit `clone()` and serialization methods.

Keep model code independent of environments, evaluation, and native loading. The only route from a solver to the frozen energy model is the instrumented oracle.

### Packaging

```toml
[build-system]
requires = ["setuptools>=75", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "neural-metadynamics"
version = "0.1.0"
description = "Learning nonlocal barrier geometry for adaptive energy-based reasoning"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
    "numpy>=2.1",
    "scipy>=1.14",
    "torch>=2.7",
    "pyyaml>=6.0",
    "tqdm>=4.67",
]

[project.optional-dependencies]
evolution = ["cma>=4.0"]
research = ["pandas>=2.2", "matplotlib>=3.9", "pyarrow>=18"]
colab = ["matplotlib>=3.9", "pandas>=2.2", "cma>=4.0"]
dev = [
    "pytest>=8.3",
    "pytest-cov>=6",
    "hypothesis>=6.120",
    "ruff>=0.9",
    "mypy>=1.14",
    "types-PyYAML>=6.0",
    "types-tqdm>=4.67",
]

[project.scripts]
nmd = "neural_metadynamics.cli:main"
nmd-generate = "neural_metadynamics.cli:main_generate"
nmd-train = "neural_metadynamics.cli:main_train"
nmd-collect = "neural_metadynamics.cli:main_collect"
nmd-barrier = "neural_metadynamics.cli:main_barrier"
nmd-evolve = "neural_metadynamics.cli:main_evolve"
nmd-eval = "neural_metadynamics.cli:main_eval"
nmd-clone = "neural_metadynamics.cli:main_clone"
nmd-sat = "neural_metadynamics.cli:main_sat"
nmd-report = "neural_metadynamics.cli:main_report"

[tool.setuptools.packages.find]
where = ["src"]

[tool.setuptools.package-data]
neural_metadynamics = ["py.typed"]

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "W", "I", "UP", "B", "SIM"]

[tool.mypy]
python_version = "3.11"
strict = true
warn_unused_configs = true
show_error_codes = true

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q --strict-markers"
markers = [
    "native: requires compiled native library",
    "cuda: requires CUDA",
    "slow: extended numerical checks",
    "publication: complete experimental regression",
]
```

Provide separate locked CPU and GPU installation profiles. Never allow an apparently successful GPU environment setup to silently install CPU-only PyTorch.

Both existing reference virtual environments currently contain `torch-2.15.0+cpu`. The local RTX 5050 Laptop GPU reports 8,151 MiB and the active MinGW GCC is 13.2.0.

---

## 2. Mathematical and tensor contracts

Let:

- $B$ denote batch size.
- $K\in\lbrace 8,16,32 \rbrace$ denote free interior waypoints.
- $P=K+2$ include fixed endpoints.
- $d=2$ for navigation and $d=6$ for the arm.
- $D=Kd$ denote optimization dimension.
- $N$ denote padded obstacle count.
- $C$ denote candidate unsigned directions.
- $R$ denote probe radii.
- $M$ denote memory capacity.
- $r$ denote precision rank.

| Tensor | Shape | Precision |
|---|---|---|
| `start`, `goal` | `[B,d]` | FP32 |
| `z` | `[B,K,d]` | FP32 |
| `path` | `[B,P,d]` | FP32 |
| `obstacles` | `[B,N,5]` | FP32 |
| `obstacle_mask` | `[B,N]` | bool |
| `trajectory_tokens` | `[B,2P-1,H]` | FP32 |
| `obstacle_tokens` | `[B,N,H]` | FP32 |
| `energy` | `[B]` | FP32 |
| `gradient` | `[B,K,d]` | FP32 |
| `hvp` | `[B,K,d]` | FP32 |
| `eigenvalues` | `[B,C]` | FP32 |
| `directions` | `[B,C,D]` | FP32 |
| `probe_energy` | `[B,C,2,R]` | FP32 |
| `probe_valid` | `[B,C,2,R]` | bool |
| `memory_centers` | `[B,M,D]` | FP32 |
| `memory_factors` | `[B,M,D,r]` | FP32 |
| `amplitude`, `lifetime` | `[B,M]` | FP32 |
| `memory_active` | `[B,M]` | bool |
| Native geometry and expert paths | corresponding dimensions | FP64 |
| Native bootstrap | `[scenes,contrasts]` | FP64 |

Obstacle representation is `[ax, ay, bx, by, radius]`. A circle is a zero-length capsule.

### Canonical coordinates

For navigation, define

```math
e_1=\frac{g-s}{\|g-s\|},\qquad e_2=(-e_{1y},e_{1x}),
```

```math
T(p)=\frac{2}{\|g-s\|}
 \begin{bmatrix}e_1^\top\\e_2^\top\end{bmatrix}
 \left(p-\frac{s+g}{2}\right).
```

The canonical endpoints become $(-1,0)$, $(1,0)$.

Transform all obstacle endpoints, radii, workspace boundaries and robot radii consistently. Store the inverse transform for physical metrics. Reject coincident start and goal in this benchmark.

Use straight-line residual coordinates internally,

```math
z_i=p_i-\left[s+\frac{i}{K+1}(g-s)\right].
```

This permits arbitrary backtracking and avoids a monotonic $x$ shortcut.

The arm uses bounded joint coordinates divided by $\pi$, with explicit physical joint limits. Do not wrap through a hard joint limit.

### Precision policy

Training and inference use FP32 for the entire derivative-producing path.

```python
with torch.autocast(device_type=device.type, enabled=False):
    z = z.detach().float().requires_grad_(True)
    energy = model(scene, z)
    gradient = torch.autograd.grad(
        energy.sum(), z, create_graph=True
    )[0]
```

Set full IEEE FP32 matmul precision in the reference profile. Implement attention with explicit matrix multiplication and softmax so higher derivatives remain available. Enable alternative attention kernels only after double-backward and HVP parity tests pass.

Use FP64 for gradcheck, exact low-dimensional Hessian diagnostics, native collision predicates and statistical aggregation.

BF16 may accelerate the detached barrier-network training pipeline after validation. The energy model, HVPs and memory remain FP32.

PyTorch documents the higher-derivative behavior of [`autograd.grad`](https://docs.pytorch.org/docs/2.16/generated/torch.autograd.grad.html) and the limitations of [floating-point reproducibility](https://docs.pytorch.org/docs/2.16/notes/numerical_accuracy.html).

Smooth activations make derivatives available. They do not guarantee nonzero Hessians or well-conditioned curvature.

---

## 3. Continuous planning environments

### 3.1 Collision verification

For a point $c$ and segment $[a,b]$, write $u=b-a$.

```math
t^*=
\begin{cases}
0,&\|u\|^2=0\\
\operatorname{clip}\left(
\frac{(c-a)^\top u}{u^\top u},0,1\right),&\text{otherwise}
\end{cases}
```

```math
d^2(c,[a,b])=\|a+t^*u-c\|^2.
```

For two planar segments, return zero distance when they intersect, including collinear overlap. Otherwise take the minimum of the four endpoint-to-segment distances.

For every path segment $S_i$ and obstacle axis $O_j$,

```math
c_{ij}=d(S_i,O_j)-(r_j+r_{\rm robot}).
```

A successful path satisfies

```math
\min_{ij}c_{ij}>0
```

and all workspace and endpoint conditions. Tangency fails.

Implement three distinct paths:

- C++ FP64 continuous verifier with robust orientation and distance comparisons.
- Independent Python FP64 reference with exact rational predicates available for ambiguous cases.
- PyTorch differentiable distance features for training and diagnostics.

The PyTorch distance operator is piecewise differentiable. Its switching surfaces are unsuitable for claims requiring globally smooth Hessians. Use smooth analytic surrogates for curvature experiments.

Production verification should use filtered predicates with an exact fallback for ambiguous planar configurations. Until that is implemented, classify ambiguous cases conservatively and record them. Never silently label an uncertain collision-free path as verified.

### 3.2 Procedural families

| Family | Construction | Difficulty controls |
|---|---|---|
| `u_trap_rotated` | Three connected capsule walls, source inside U, goal behind closed end | Depth, mouth width, rotation, required retreat |
| `nested_s_corridor` | Alternating offset gates and returning pockets | Gate count, basin depth, separation, return width |
| `geometric_twins` | Shared local trap, paired distant closure | Closure distance, aperture, asymmetry |
| `narrow_passage` | Two inflated walls with a certified positive gap | Clearance, length, curvature |
| `deceptive_corridor` | Broad short dead end and longer feasible bypass | False-path depth, detour length, barrier height |
| `planar_arm_6dof` | Six moving links with circular obstacles | Clearance, joint displacement, competing routes |

The generator records every attempted scene, rejection reason and expert-generation outcome. This prevents accidental conditioning on easy scenes.

### 3.3 Concrete Geometric Twins fixture

A deterministic regression fixture in canonical coordinates:

```text
workspace       [-1.25, 1.25]²
start           (-1, 0)
goal            (+1, 0)
robot radius    0.020

shared capsule  (-0.45, 0) → (0.45, 0), radius 0.330

closure A       (0.30, -0.30) → (0.30, -1.25), radius 0.055
closure B       (0.30, +0.30) → (0.30, +1.25), radius 0.055
```

A witness trajectory places eight interior points evenly from $x=-0.75$ to $x=0.75$, at $y=+0.65$ or $y=-0.65$.

I checked this geometry numerically in memory using continuous segment distances.

- The intended route clears the shared capsule by approximately $0.16334$.
- The blocked route has clearance $-0.075$.
- The straight initial trajectory has identical clearance $0.225$ from either distant closure.

The closure intersects the shared obstacle and reaches the workspace boundary. This gives a physically meaningful branch reversal.

For the controlled analytic model, use a smooth compact-support closure contribution that vanishes throughout an open neighborhood of the initial trajectory. Verify equality of energy, gradient and Hessian there.

For the neural model, matching obstacle geometry alone is insufficient. Verify the learned derivatives directly before admitting a pair to the controlled twins evaluation.

### 3.4 Planar arm

For link lengths $\ell_i$,

```math
p_j(q)=p_0+\sum_{i=1}^{j}\ell_i
\begin{bmatrix}
\cos(\sum_{k=1}^i q_k)\\
\sin(\sum_{k=1}^i q_k)
\end{bmatrix}.
```

Check every link segment against each inflated obstacle and nonadjacent links when self-collision is enabled.

A configuration-level check does not establish collision freedom between joint waypoints.

For $q(t)=q_a+t\Delta q$, a valid upper bound on the speed of any point of link $j$ is

```math
L_j=\sum_{i=1}^{j}\ell_i
\left|\sum_{k=1}^{i}\Delta q_k\right|.
```

For an interval of width $h$ with midpoint clearance $c_m$:

- Reject if a sampled configuration collides.
- Certify the interval if $c_m>L_jh/2+\epsilon_{\rm num}$.
- Otherwise bisect.
- Return `UNRESOLVED` at maximum depth.

Use the sum of the two links’ bounds for self-collision. Count unresolved intervals as unsuccessful and report them separately. A mathematically certified implementation additionally needs outward error bounds for forward kinematics.

---

## 4. Expert generation and dataset splits

Use bidirectional [RRT-Connect](https://www.clear.rice.edu/comp450/papers/kuffner_lavalle_00.pdf), parallelized across scenes.

For each scene:

1. Initialize start and goal trees.
2. Alternate their roles after each expansion.
3. Sample uniformly with 5% goal bias.
4. Extend the nearest node by at most the configured step.
5. Apply the continuous verifier to every edge.
6. Connect the opposite tree greedily.
7. Save a joined path.
8. Apply randomly selected, continuously verified shortcuts.
9. Convert to exactly $K+2$ vertices while preserving required collision-free corners.
10. Reverify the final serialized path.
11. Retain up to four geometrically diverse experts.

Uniform arc-length resampling can cut across an obstacle at a corner. An expert is admissible only after final fixed $K$ verification.

Use obstacle-relative winding signatures, gate-crossing sequences and trajectory distances to identify diverse solutions. Treat winding signatures as descriptors unless their topology has been established for the particular scene family.

Use deterministic scene and restart streams, independent of thread scheduling.

### Splits

For the primary comparison:

| Split | Families |
|---|---|
| Train | Rotated U, deceptive corridor, narrow passage, shallow nested S |
| ID validation | Fresh scene groups from training distributions |
| ID test | Independent scene groups |
| OOD geometry | More difficult gates, depths, clearances and rotations |
| OOD family | Geometric Twins and held-out nested topologies |
| Transfer | Planar arm |

Add leave-one-family-out experiments for the four training families.

All variants of a scene, its mirrored versions, twins, expert paths, negatives and intervention rollouts share one `scene_group_id` and one split.

The arm requires its own compatible energy model. The first transfer claim should concern the frozen barrier controller operating on normalized geometric features across domains.

---

## 5. Native C++20 API

Use one translation unit, a versioned C ABI, caller-owned contiguous arrays, explicit strides through shape conventions, and no C++ exceptions across the boundary.

### `native/nmd_native.h`

```cpp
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

NMD_API uint32_t nmd_abi_version(void);

NMD_API const char* nmd_last_error(void);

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
```

### Array conventions

| Argument | Shape |
|---|---|
| `paths` | `[B,P,2]` |
| `joint_paths` | `[B,P,6]` |
| `obstacles` | `[B,N,5]` |
| `bounds` | `[B,4]`, ordered `xmin,ymin,xmax,ymax` |
| `joint_limits` | `[B,6,2]` |
| `link_lengths`, `link_radii` | `[B,6]` |
| `expert_paths` | `[B,max_experts,K+2,d]` |
| `paired_deltas` | `[G,C]` |
| `stratum_offsets` | `[strata+1]` |
| `replicate_means` | `[replicates,C]` |
| `signed_clauses` | `[clauses,3]` |
| `assignment` | `[variables]` |

Return codes:

```text
 0   successful API execution
-1   invalid argument
-2   invalid dimensions or overflow
-3   nonfinite input
-4   allocation failure
-5   internal verification failure
-6   unsupported configuration
```

Separate per-scene outcomes:

```text
0  collision / failed
1  verified feasible
2  unresolved
3  planning budget exhausted
```

### Native engineering requirements

- `nmd_abi_version()` returns `0x00010000`.
- `nmd_last_error()` returns thread-local storage.
- Validate all products before allocation.
- Catch allocation and runtime errors inside each OpenMP worker.
- Use `schedule(static)` and private scratch buffers.
- Use deterministic reductions inside scenes and replicates.
- Use `-O3 -std=c++20 -fopenmp -shared -ffp-contract=off`.
- Add `-fPIC` on Linux.
- Exclude fast-math from the reference build.
- Cache build artifacts using source, header, compiler and flag hashes.
- Register and retain Windows DLL directory handles.
- Expose `backend="auto" | "native" | "python"`.
- Automatic fallback applies to unavailable or incompatible libraries. Internal native computation errors must surface.

Native acceleration has no third-party numerical library dependency.

### FocusedSAT

The supplied source has SHA-256:

```text
6018630E3A366FDE52CECE26ED0A4D8C239145B6C3DFB2FFC2B129450C4C731D
```

Preserve its SplitMix64 sequence, high-word bounded draw, three-literal support bookkeeping, fixed period 12, evolved 32-entry period table, and choice-before-write semantics.

Remove CLI-specific printing from the library interface. Retain an independently executable original-source regression fixture where permitted.

Verify every returned witness independently. Failure returns `UNKNOWN`. The diagnostic makes no unsatisfiability claim.

Keep this module isolated from continuous neural planning.

---

## 6. Energy Transformer

### Architecture

Use a smooth, explicit scalar energy model trained with equilibrium matching.

The requested formulation is supported by [EqM, Section 3.2](https://arxiv.org/html/2510.02300v4) and [EMS, Sections 3.2 and A.1](https://arxiv.org/html/2612.07853v1). I also checked the released [EMS training implementation](https://github.com/energy-based-model/ems/blob/main/reasoning/train_nqueens.py) and [corruption implementation](https://github.com/energy-based-model/ems/blob/main/reasoning/eqm.py).

For the 16D model:

```text
Trajectory feature embedding       12 → 96
Obstacle feature embedding          8 → 96

4 × Transformer block
    Pre-LayerNorm
    Trajectory self-attention       4 heads
    Relative obstacle cross-attention
    Smooth residual MLP             96 → 256 → 96
    SiLU

Final LayerNorm
Per-token energy features           96 → 32
Scalar squared-norm aggregation
```

Waypoint features include canonical position, incoming and outgoing displacement, second differences, position index, endpoint status and token type.

Segment tokens include midpoint, direction, length, neighboring curvature and position index.

Obstacle tokens include both canonical capsule endpoints, radius, length and unoriented axis features.

Use relative geometric features in cross-attention. Avoid introducing discontinuities through sorting capsule endpoints by world coordinates.

Define

```math
E_\theta(x,z)=
\frac12\sum_i \|h_\theta(x,z)_i\|_2^2.
```

Normalize energy scaling consistently across $K$ and record it in the checkpoint.

The model receives no corruption coefficient and no inference-step index. Fixed endpoints remain part of the conditioning variables.

### Local-receptive-field variant

Global attention can distinguish the twins immediately. Hard k-nearest-neighbor selection can introduce discontinuous derivatives.

For the stringent locality experiment, use smooth compact-support attention with a fixed null token.

```math
b(t)=
\begin{cases}
\exp[-t/(1-t)],&0\leq t<1\\
0,&t\geq1.
\end{cases}
```

Let $t_{ij}$ be squared distance between a trajectory anchor and a fixed obstacle anchor divided by squared support radius. Represent extended capsules by sufficiently dense fixed anchors.

```math
\alpha_{ij}=
\frac{b(t_{ij})\exp(s_{ij})}
{1+\sum_k b(t_{ik})\exp(s_{ik})}.
```

Only compactly supported obstacle contributions reach the trajectory network.

No global obstacle transformer, global obstacle summary, scene identity, family label, count-dependent normalization or distant-obstacle-dependent attention denominator is allowed in this variant.

Require twins to satisfy:

```math
|\Delta E|\leq10^{-6},
```

```math
\frac{\|\Delta g\|}{1+\|g_A\|}\leq10^{-5},
```

```math
\frac{\|\Delta H\|_F}{1+\|H_A\|_F}\leq10^{-4}
```

at the declared reference points, followed by perturbation checks inside the controlled neighborhood.

Report global-attention leakage as an experimental result.

---

## 7. Exact training objective

### 7.1 Equilibrium matching

Use the requested convention $\gamma=0$ for clean data. This reverses the interpolation parameter used in the original papers while preserving their objective.

```math
\epsilon\sim\mathcal N(0,I),\qquad
\gamma\sim U(0,1),
```

```math
z_\gamma^+=(1-\gamma)z^*+\gamma\epsilon.
```

The desired descent field is

```math
f^*_\gamma=\lambda\gamma(z^*-\epsilon).
```

Therefore,

```math
\boxed{
\mathcal L_{\mathrm{EqM}}=
\mathbb E\left[
\frac1D
\left\|
\nabla_zE_\theta(x,z_\gamma^+)
-\lambda\gamma(\epsilon-z^*)
\right\|^2
\right].
}
```

Use $\lambda=1$ initially.

The energy gradient points toward noise, so gradient descent points toward the clean expert. The target vanishes at the clean endpoint.

This objective requires mixed derivatives of $E_\theta$ with respect to parameters and trajectory coordinates.

### 7.2 Contrastive supervision

Generate verified invalid negatives from:

- Local waypoint perturbations causing segment collisions.
- Corridor-closing shortcuts.
- Partial collapses toward the straight-line trajectory.
- Wrong-branch trajectories.
- Hard false minima collected from the frozen energy model during a later training stage.

Use shared corruption noise and coefficient:

```math
z_{\gamma,j}^-=(1-\gamma)z_j^-+\gamma\epsilon.
```

The EMS-compatible contrastive objective is

```math
\mathcal L_{\mathrm{CL}}=
\mathbb E\log\left[
1+\sum_j
\exp\left(
\frac{E_\theta(x,z_\gamma^+)
-E_\theta(x,z_{\gamma,j}^-)}
{T}
\right)
\right].
```

The proposed clean-trajectory margin extension is

```math
\mathcal L_{\mathrm{margin}}=
\mathbb E\frac1J\sum_j
[m+E_\theta(x,z^*)-E_\theta(x,z_j^-)]_+^2.
```

Keep the margin on clean valid and invalid trajectories. As $\gamma\to1$, shared corrupted positives and negatives become identical, making a fixed nonzero corrupted margin inappropriate.

The complete objective is

```math
\boxed{
\mathcal L=
\mathcal L_{\mathrm{EqM}}+
\beta\mathcal L_{\mathrm{CL}}+
\eta_m\mathcal L_{\mathrm{margin}}.
}
```

Initial defaults:

```yaml
eqm_scale: 1.0
contrastive_weight: 0.1
contrastive_temperature: 1.0
margin_weight: 0.05
margin: 0.25
negatives_per_positive: 2
```

Run the three nested training ablations EqM, EqM + CL, EqM + CL + margin.

The margin and hard-negative mining are proposed extensions. EMS itself uses EqM alone for its PointMaze experiments.

### 7.3 PyTorch implementation

```python
eps = torch.randn_like(clean)
gamma = torch.rand(
    clean.shape[0], 1, 1, device=clean.device
)

zg = torch.lerp(clean, eps, gamma)
zg = zg.detach().requires_grad_(True)

e_pos = model(scene, zg)
grad_z = torch.autograd.grad(
    e_pos.sum(), zg, create_graph=True
)[0]

target = scale * gamma * (eps - clean)
loss_eqm = (grad_z - target).square().mean()

zg_neg = torch.lerp(
    negatives,
    eps[:, None],
    gamma[:, None],
)

e_neg = model.forward_candidates(scene, zg_neg)
logits = -torch.cat([e_pos[:, None], e_neg], dim=1) / temperature

labels = torch.zeros(
    clean.shape[0], dtype=torch.long, device=clean.device
)
loss_cl = F.cross_entropy(logits, labels)

e_clean = model(scene, clean)
e_invalid = model.forward_candidates(scene, negatives)

loss_margin = F.relu(
    margin + e_clean[:, None] - e_invalid
).square().mean()

loss = loss_eqm + beta * loss_cl + eta_m * loss_margin
loss.backward()
```

Each batch item is independent. Batch normalization and cross-example attention are prohibited because `energy.sum()` must yield each example’s own input derivative.

### 7.4 Analytic control

Provide a separate fixed energy with stretch, bending and smooth obstacle terms.

```math
E_{\rm analytic}(z)=
w_1\sum_i\|\Delta p_i\|^2+
w_2\sum_i\|\Delta^2p_i\|^2+
w_3\sum_{ij}\rho(c_{ij}).
```

For smoothness, implement the obstacle energy with fixed quadrature points and differentiable radial barriers. The exact continuous verifier remains the success criterion.

Run the same solver suite against analytic and learned energies. This separates failure to represent the correct landscape from failure to navigate it.

[Planning as Descent](https://arxiv.org/abs/2512.17846) motivates the trajectory-level energy formulation. Its offline RL training procedure is a separate method.

---

## 8. Training schedule and hardware profiles

These are proposed starting configurations. Throughput and peak VRAM require measurement.

| Profile | Width / layers | Microbatch × accumulation | Scenes | Updates |
|---|---:|---:|---:|---:|
| CPU smoke | 32 / 2 | 4 × 1 | 128 | 50 |
| RTX 5050 smoke | 64 / 3 | 16 × 2 | 2,048 | 500 |
| RTX 5050 medium | 96 / 4 | 32 × 4 | 25,000 | 10,000 |
| A100 | 128 / 6 | 128 × 2 | 100,000 | 40,000 |
| Blackwell | 192 / 8 | 128 × 4 | 250,000 | 60,000 |

Use the same model configuration for cross-device scientific comparisons. The larger profiles are scaling experiments.

```yaml
optimizer: AdamW
learning_rate: 0.0003
betas: [0.9, 0.95]
weight_decay: 0.01
gradient_clip_norm: 1.0
warmup_fraction: 0.05
scheduler: cosine
minimum_learning_rate_ratio: 0.1
ema_decay: 0.999
checkpoint_interval: 500
validation_interval: 500
```

For the 8 GB GPU, target at most 6.5 GiB peak allocation.

The startup calibration executes one complete optimizer step, including the mixed second derivatives, before choosing a microbatch. Halve the microbatch until it fits and increase accumulation to preserve effective batch size.

Record all changes. Use non-reentrant checkpointing only after mixed-derivative parity passes.

### Four training stages

**Stage A — Energy learning**

Train the scalar transformer. Select checkpoints using frozen validation corruption seeds and a predetermined validation criterion.

**Stage B — Intervention collection**

Freeze the energy model. Collect stalled trajectories and paired interventions exclusively from the controller training split.

**Stage C — Barrier-network learning**

Train the geometry encoder and controller against intervention outcomes. Keep energy parameters frozen.

**Stage D — Evolution**

Optimize a small continuous controller parameter vector using CMA-ES on separate development scenes. Lock the resulting controller before final evaluation.

Every checkpoint contains model, optimizer, scheduler, EMA, RNG, data cursor, configuration hash, dataset manifest, architecture version and source revision.

---

## 9. Curvature computation

At each selected state, evaluate

```math
g=\nabla_zE_\theta(x,z),\qquad H=\nabla_z^2E_\theta(x,z).
```

Compute HVPs by reverse-over-reverse differentiation.

```python
z = z.detach().requires_grad_(True)
energy = model(scene, z)

g = torch.autograd.grad(
    energy.sum(), z, create_graph=True
)[0]

def hvp(v: Tensor, *, retain: bool) -> Tensor:
    return torch.autograd.grad(
        g,
        z,
        grad_outputs=v.detach(),
        retain_graph=retain,
    )[0].detach()
```

Never detach `g` before computing HVPs.

### Randomized Lanczos

Defaults:

```yaml
lanczos_steps: 8
largest_modes: 2
smallest_modes: 2
random_directions: 2
reorthogonalization: full
ritz_residual_tolerance: 0.05
```

1. Draw a normalized Gaussian starting vector.
2. Apply one HVP per iteration.
3. Subtract the previous Lanczos component.
4. Compute the current diagonal coefficient.
5. Apply two-pass modified Gram-Schmidt.
6. Stop or restart deterministically on breakdown.
7. Diagonalize the $m\times m$ tridiagonal matrix.
8. Recover extreme algebraic Ritz vectors.
9. Report residual bounds from the final Lanczos coefficient.

A single Krylov sequence estimates both spectrum ends.

Simple power iteration finds the largest-magnitude eigenvalue. It does not generally recover both algebraic extremes. Keep it as an ablation.

In the 16D reference experiment, compute the full Hessian using standard basis HVPs and compare eigenvalues and invariant subspaces.

For smoothness-metric experiments, let $G=I+\rho D_2^\top D_2$ and solve in whitened coordinates using the transformed operator $G^{-1/2}HG^{-1/2}$.

---

## 10. Nonlocal multi-radius probing

Use six unsigned directions by default:

- Two largest algebraic curvature modes.
- Two smallest algebraic curvature modes.
- Two random orthogonalized directions.

Evaluate both signs at four radii.

```math
r=(0.025,0.075,0.15,0.30)\sqrt K.
```

For direction $v_c$ and sign $s$,

```math
z_{csr}=\Pi(z+s r v_c).
```

Record the actual displacement after projection. Mask degenerate candidates and charge every evaluated candidate.

Features include

```math
\Delta E_{csr}=E(z_{csr})-E(z),
```

the directional slope, maximum sampled barrier, terminal energy improvement, directional curvature, gradient alignment and projection distortion.

Default probe cost:

```math
6\times2\times4=48
```

energy evaluations per intervention.

The direct-jump baseline receives exactly the same observations and has the right to select a post-barrier sampled candidate, including candidates that improve future success despite increasing immediate energy.

---

## 11. Learned barrier geometry

### Architecture

A permutation-equivariant network consumes probe profiles and local derivative statistics.

```text
Per-signed-direction radial profile
    Shared MLP              → 64
    Radial attention        → 64

Candidate features
    Profile embedding
    Directional curvature
    Gradient alignment
    Stagnation statistics
    Remaining budget
    Recent intervention outcomes

Shared candidate encoder    → 96
Set-attention blocks × 2    → 96
Invariant pooled context    → 96

Outputs
    Direction logits
    Radius logits
    Write probability
    Precision rank gates
    Log widths
    Amplitude
    Lifetime
    Jump fraction
```

No candidate-index positional encoding.

Produce scalar coefficients in the candidate basis $V$. For each precision column,

```math
u_\ell=\sum_c w_{c\ell}v_c.
```

Orthogonalize the columns and predict positive widths:

```math
L=Q\operatorname{diag}
\left(\frac{\sqrt{g_1}}{\sigma_1},\dots,
\frac{\sqrt{g_r}}{\sigma_r}\right).
```

This formulation allows the same network to operate in 16D, 32D, 64D and arm configuration space.

### How to train the controller

This is essential. A network producing valid-looking Gaussian parameters has no scientific value without a grounded learning signal.

At each stalled training state, snapshot the complete search state and generate candidate actions:

```text
No intervention
Direct jump to selected probe
One-step impulse followed by frozen descent
Isotropic Gaussian
Rank-1 Gaussian
Rank-2 Gaussian
Gaussian plus direct jump
```

Sample a bounded design over widths, amplitudes and lifetimes.

Run paired continuations with identical remaining budgets and coupled random innovations.

For action $a$, estimate

```math
Q(s,a)=
\Pr(\text{verified success within remaining budget}\mid s,a).
```

Collect separate labels for barrier crossing, return to the original basin and eventual verified success.

Use

```math
\mathcal L_{\rm controller}=
\mathcal L_{\rm success}
+0.5\mathcal L_{\rm crossing}
+0.5\mathcal L_{\rm return}
+0.25\mathcal L_{\rm ranking}
+\mathcal L_{\rm imitation}.
```

The ranking target compares paired actions on the same initial state. The write gate learns the marginal benefit over the matched no-write or direct-jump intervention.

Use held-out rollouts to estimate intervention benefits when evaluating the trained gate.

The memoryless learned jump controller receives the same training states and a comparable training budget. It is trained to optimize eventual success directly.

---

## 12. Anisotropic plastic memory

For memory record $j$,

```math
\delta_j=z-\mu_j,
\qquad
u_j=L_j^\top\delta_j.
```

```math
V_t(z)=
\sum_{j=1}^M a_j(t)
\exp\left(-\frac12\|u_j\|^2\right).
```

Decay is

```math
a_j(t)=a_j^{(0)}
\exp\left(-\frac{t-t_j}{\tau_j}\right).
```

The exact gradient is

```math
\nabla V_t(z)=
-\sum_jV_j(z)L_ju_j.
```

At the center of a newly deposited record,

```math
\nabla V_j(\mu_j)=0,
\qquad
\nabla^2V_j(\mu_j)=-a_jL_jL_j^\top.
```

A scalar Gaussian hill therefore changes curvature directly. Its support, amplitude and directional precision determine whether that change assists escape.

For an arbitrary direction $v$, local negative curvature requires

```math
a_j\|L_j^\top v\|^2>v^\top Hv.
```

This condition alone does not establish barrier crossing.

### Important low-rank limitation

If $r<D$, the Gaussian is constant along the nullspace of $L^\top$. It forms a ridge extending across those dimensions.

Implement both:

1. `low_rank_ridge`, the exact requested equation.
2. `localized_low_rank`, with precision $LL^\top+\sigma_\perp^{-2}I$.

The second variant prevents an old deformation from extending indefinitely across unrelated trajectories. Evaluate both experimentally.

### Deposition policy

```yaml
capacity: 8
rank: 2
minimum_width: 0.02
maximum_width: 0.60
minimum_lifetime: 4
maximum_lifetime: 128
minimum_write_probability: 0.50
cooldown: 8
```

Use well-tempered scaling inspired by [Barducci, Bussi and Parrinello](https://arxiv.org/abs/0803.3861):

```math
a_{\rm new}=
\min\left[
a_{\max},
a_{\rm pred}\exp(-V_t(\mu)/T_{\rm bias})
\right].
```

Bound the maximum force using

```math
\sup_z\|\nabla V_j(z)\|
\leq\frac{a_j\|L_j\|_2}{\sqrt e}.
```

Apply amplitude, force and displacement limits as separately configurable controls.

Evict the least influential decayed record, with deterministic tie-breaking.

At an exact stationary center, a Gaussian alone produces no motion. Use a matched, counted symmetry-breaking impulse or shared stochastic innovation for all relevant comparisons.

---

## 13. Nine inference arms

All solvers accept the same `SolverState`, `Oracle`, `SearchBudget`, initialization and scene conditioning.

| Arm | Update |
|---|---|
| `ems_gd` | Projected gradient descent |
| `ems_ula` | Projected annealed Langevin |
| `ems_restarts` | Validation-tuned multistart GD/ULA |
| `shape_hamiltonian` | Event-triggered momentum and bounded escape input |
| `probe_and_jump` | Learned nonlocal direction and distance, zero retained deformation |
| `isotropic_metadynamics` | Scalar-width Gaussian deposition |
| `explicit_tabu` | Explicit visited-basin repulsion |
| `neural_metadynamics` | Learned anisotropic persistent deformation |
| `evolved_nmd` | CMA-ES-controlled intervention parameters |

### Common descent

```math
z_{t+1}=
\Pi\left(z_t-\eta_t[g_t+\nabla V_t(z_t)]
+\sqrt{2\eta_tT_t}\xi_t\right).
```

Set $V=0$ for frozen inference and $T=0$ for deterministic GD.

For ULA, use an exponentially annealed temperature over the allocated search budget.

### Hamiltonian baseline

```math
p_{t+1}=(1-\eta d_t)p_t-\eta g_t+u_t,
```

```math
z_{t+1}=\Pi(z_t+\eta p_{t+1}).
```

At a stagnation event, the controller changes damping and applies a bounded momentum intervention. Log injected work and kinetic energy.

This is an inspired baseline. A faithful implementation of the learned [SHAPE](https://arxiv.org/abs/2605.06868) controller or the energy-conserving dynamics in [ECD](https://arxiv.org/abs/2604.13022) requires their own algorithms and validation.

### Explicit tabu

Maintain the same maximum record count and lifetime policy, using stored centroids and a fixed radial repulsion

```math
V_{\rm tabu}(z)=
\sum_j b_j
\left[1-\frac{\|z-\mu_j\|^2}{R_j^2}\right]_+^3.
```

Tune its strength and radius independently on validation data. No oracle basin labels are exposed to the solver.

### Evolution

Use CMA-ES over a small vector of bounded parameters:

```text
Stagnation threshold
Intervention cooldown
Amplitude scale
Width scale
Lifetime scale
Maximum record count
Jump fraction
Noise multiplier
Write threshold
Force cap
```

Start with a population of 12 and 30 generations locally. Use common validation scene panels between candidates and fresh confirmation panels for finalists.

Optimize verified success under a frozen budget with a prespecified tie-breaker based on search cost. Never evolve against final test outcomes.

---

## 14. OracleBudgetCounter

This should be implemented before solver development.

```python
@dataclass(slots=True)
class OracleLedger:
    energy_rows: int = 0
    gradient_rows: int = 0
    hvp_rows: int = 0
    memory_rows: int = 0
    controller_rows: int = 0
    verifier_rows: int = 0
    projection_rows: int = 0
    diagnostic_energy_rows: int = 0
    diagnostic_gradient_rows: int = 0
    wall_ns: int = 0
```

### Exact charging rules

| Operation | Ledger increment |
|---|---|
| Energy for $B$ candidates | $B$ energy |
| Energy and gradient together | $B$ energy + $B$ gradient |
| Cached-gradient HVP | $B$ HVP |
| Uncached HVP | $B$ energy + $B$ gradient + $B$ HVP |
| Six directions, two signs, four radii | 48 energy per state |
| Eight Lanczos steps from cached graph | 8 HVP per state |
| Full 16D Hessian from cached graph | 16 HVP per state |
| Extra line-search candidate | 1 energy |
| Restart initialization evaluated for selection | 1 energy per candidate |
| Memory evaluation | Record trajectory count, active records and rank |
| Verifier | Record evaluated paths and primitive checks |

A batch of 128 probe candidates represents 128 candidate evaluations.

Every probe, failed line search, rejected proposal, restart and final scoring operation is charged.

Prefer three simultaneously reported comparison axes:

1. Raw vector of energy, gradient and HVP counts.
2. Prespecified scalar work budget.
3. End-to-end wall-clock time.

Initial scalar budget:

```math
W=N_E+N_G+2N_H.
```

This is an explicit accounting convention. It requires a device-specific calibration sensitivity analysis because actual HVP costs vary.

A complete default intervention from an uncached state costs

```math
1+1+2(8)+48=66
```

work units before controller and memory overhead.

Implement per-example admission control. An operation reserves its entire cost before execution. If insufficient budget remains, execute a documented affordable fallback or terminate.

Do not sample only the favorable sign of a probe pair when budget is insufficient.

### Timing

- Warm up the exact model and device.
- Synchronize CUDA at runtime measurement boundaries.
- Include controller execution, memory reads and writes, projections, CPU/GPU transfers, restarts and any verifier used for decisions.
- Report single-scene latency and batched throughput separately.
- Randomize arm order within scene panels.
- Use separate inference runs for time-matched comparisons.
- Report training, expert generation, intervention collection and evolution costs independently.

Offline diagnostic computation has a separate ledger. Any computation influencing a deployed search decision belongs to the online ledger.

---

## 15. The Crucial Cloning Test

This should be the principal causal experiment.

### Basin identification

For a recorded trajectory $z$, define

```math
R(z)=\operatorname{PGD}_{E_\theta}^{L}(z)
```

with a fixed relaxation schedule and no memory.

Construct a basin descriptor from:

- Relaxed-state distance to a recorded attractor.
- Gate-crossing sequence.
- Obstacle-relative trajectory signature.
- Completion and convergence status.

Require agreement between geometric and relaxation criteria when defining a confident transition.

Never expose these diagnostic labels to the inference controller.

### Snapshot

At the first verified crossing from the original basin into another basin, before subsequent intervention decisions, capture:

```python
@dataclass(slots=True)
class SearchSnapshot:
    trajectory: Tensor
    momentum: Tensor
    optimizer_state: OptimizerState
    memory: MemoryBank
    controller_state: ControllerState
    stagnation_state: StagnationState
    incumbent: Candidate
    budget: BudgetState
    rng: RNGSnapshot
    step: int
    scene_id: int
    model_revision: str
```

Snapshot all tensor storage deeply. Store Python, NumPy, Torch CPU, device RNGs and solver-specific generator states.

Prefer indexed streams keyed by scene, replicate, search step and purpose. This preserves coupling when different branches consume different numbers of draws.

### Forks

| Branch | Post-crossing intervention |
|---|---|
| Keep | Preserve existing anisotropic records |
| Erase | Remove all existing deformation |
| Sham | Rotate stored geometry while preserving scale, age and amplitudes |
| Tabu | Replace records with explicit centroid repulsion |

For the primary causal test, disable future deposition in all four branches until the continuation ends. This isolates the persistence of the already acquired deformation.

A secondary experiment reenables the common acquisition controller to measure long-run policy behavior.

For sham memory, draw an orthogonal matrix $Q$ independently of experimental outcomes and transform around the crossing state $z_c$:

```math
\mu'_j=z_c+Q(\mu_j-z_c),
\qquad L'_j=QL_j.
```

This preserves the initial memory energy, singular values, gradient norm and record distances while rotating their orientation relative to the actual landscape.

The primary outcomes are

```math
\Delta_{\rm keep-erase}
=
\Pr(S_{\rm keep})-\Pr(S_{\rm erase}),
```

```math
\Delta_{\rm keep-sham}
=
\Pr(S_{\rm keep})-\Pr(S_{\rm sham}),
```

```math
\Delta_{\rm keep-tabu}
=
\Pr(S_{\rm keep})-\Pr(S_{\rm tabu}).
```

Report separately:

- Probability of ever reaching the cloning condition.
- Conditional success after crossing.
- Return probability to the original basin.
- Remaining work until success.
- Unconditional success from the original initialization.

Use offline replay to identify the first crossing without giving the production solver additional information. Reproduce the original search prefix exactly before forking. Account for all diagnostic relaxations separately.

A conditional improvement establishes a persistence effect among eligible crossing states. Unconditional end-to-end comparisons establish whether the complete method is useful.

---

## 16. Statistics and publication protocol

The independent sampling unit is the scene group.

Aggregate search replicates within each scene before computing paired differences. Keep twins and related geometric variants together.

For method pair $A,B$,

```math
d_i=\frac1S\sum_{s=1}^{S}
\left(y_{i,s}^{A}-y_{i,s}^{B}\right).
```

Use 10,000 paired, stratified group bootstrap replicates.

The native kernel uses one common resampled group index stream across all contrasts within a replicate. This preserves their dependence.

Report:

- Absolute success difference in percentage points.
- 95% paired bootstrap interval.
- Paired randomization test under the declared exchangeability assumptions.
- Holm-adjusted $p$-values across prespecified primary contrasts.
- Individual model-training seed results.

For Holm adjustment, sort raw $p$-values and compute

```math
p^{\rm adj}_{(i)}
=\min\left(1,\max_{j\leq i}(m-j+1)p_{(j)}\right).
```

For publication, use at least five independent model-training seeds and multiple search seeds per scene, subject to a predeclared power calculation.

A scene bootstrap conditioned on fixed checkpoints quantifies scene uncertainty. Add a crossed scene-and-training-seed bootstrap for claims about the training procedure.

Primary metrics:

```text
verified_success
success_at_work_budget
success_at_wall_time
work_to_first_verified_solution
time_to_first_verified_solution
original_basin_return_rate
first_barrier_crossing_rate
path_length
minimum_clearance
bending_energy
intervention_count
peak_memory_records
unresolved_verification_rate
```

Report time-to-solution with failures treated as censored observations or use restricted mean time to solution. Avoid reporting mean speed among successful runs alone.

---

## 17. Test matrix

| Test file | Required assertions |
|---|---|
| `test_segment_circle.py` | Interior interception, endpoint contact, tangency, degenerate segment |
| `test_segment_capsule.py` | Crossing, parallel, collinear, overlapping and degenerate axes |
| `test_geometry_property.py` | Randomized symmetry and independent FP64 reference |
| `test_native_geometry.py` | Native/NumPy statuses identical on admitted fixtures |
| `test_arm_verifier.py` | Mid-edge collisions despite individually valid endpoint configurations |
| `test_rrt_connect.py` | Every returned path verifies after fixed $K$ serialization |
| `test_rrt_determinism.py` | Same scene seeds reproduce outputs across OpenMP thread counts |
| `test_scene_splits.py` | No scene-group, twin, rollout or augmentation leakage |
| `test_twins.py` | Local derivative equivalence and opposite feasible branches |
| `test_tokenization.py` | SE(2) invariance and obstacle permutation invariance |
| `test_eqm.py` | Sign, clean-endpoint decay and equivalence to original parameter convention |
| `test_eqm_mixed_grad.py` | FP64 finite differences of parameter gradients through input derivatives |
| `test_contrastive.py` | Shared corruption, correct ranking, clean-margin behavior |
| `test_energy_gradcheck.py` | `gradcheck` and `gradgradcheck` |
| `test_hvp.py` | HVP equals dense Hessian product |
| `test_lanczos.py` | Algebraic extremes, indefinite spectra, repeated eigenvalues, breakdown |
| `test_probe.py` | Both signs, all radii, actual displacement and exact counts |
| `test_barrier_equivariance.py` | Direction permutation and basis sign consistency |
| `test_memory.py` | Analytic gradient and center Hessian identity |
| `test_memory_decay.py` | Exact exponential decay, eviction and amplitude cap |
| `test_memory_locality.py` | Nullspace ridge behavior and localized extension |
| `test_budget.py` | Conservation, cache accounting, admission control and no overshoot |
| `test_solver_fairness.py` | Shared inputs, matched probes, same initial state |
| `test_cloning.py` | Bit-identical prefix, deep copies, coupled innovations |
| `test_sham.py` | Energy and force-norm preservation at crossing |
| `test_bootstrap.py` | Native/reference resampling and quantile agreement |
| `test_holm.py` | Known adjusted values and monotonicity |
| `test_focused_sat.py` | Original fixed/evolved traces, witnesses and unknown outcomes |
| `test_checkpoint_resume.py` | Interrupted versus continuous deterministic training |
| `test_cuda_precision.py` | GPU double backward, HVP and finite-value checks |
| `test_no_native.py` | Complete CPU smoke pipeline with forced Python fallback |
| `test_end_to_end.py` | Generate, train, freeze, collect, train controller, evaluate, clone, report |

### Numerical requirements

```text
Integer RNG and SAT policies        Bit-exact
Bootstrap group indices             Bit-exact
Verified planar collision status    Exact agreement
Native FP64 geometry                atol=1e-12, rtol=1e-11
CPU FP64 gradcheck                  eps=1e-6, atol=1e-5, rtol=1e-4
CPU FP64 HVP vs dense               relative error ≤ 1e-8
FP32 HVP vs FP64 reference          relative error ≤ 1e-3
CUDA vs CPU FP32 energy             atol=1e-5, rtol=1e-4
```

Use absolute error thresholds for nearly zero quantities. Compare eigenspace projectors when eigenvalues are repeated.

Do not advertise cross-platform floating-point bit identity. Guarantee exact replay only for explicitly controlled execution environments and discrete operations.

---

## 18. CI and Colab

### CI

Run four jobs:

1. Ubuntu Python 3.11 and 3.13, forced NumPy fallback.
2. Ubuntu Python 3.13, GCC C++20 + OpenMP.
3. Windows Python 3.13, MinGW UCRT64 native build.
4. Numerical and integration smoke tests.

Required commands:

```powershell
uv sync --extra dev --extra evolution
uv run python native/build_native.py --force
uv run ruff check src tests scripts native
uv run ruff format --check src tests scripts native
uv run mypy src
uv run pytest -m "not cuda and not publication"
uv run nmd doctor
uv run nmd pipeline --profile cpu_smoke
```

A native CI job fails if the native library is unavailable. A fallback job fails if it accidentally invokes native code.

### Colab

All notebooks share the same package and CLI. Keep training algorithms out of notebook cells.

The publication notebook should execute:

```text
Resolve pinned repository revision
Check CUDA availability and capability
Validate FP32 double backward
Build native C++20 engine
Run native parity smoke checks
Restore or generate dataset manifest
Train missing energy seeds
Collect training interventions
Train missing barrier models
Run controller evolution
Evaluate all nine arms
Run four-way cloning
Bootstrap paired comparisons
Export tables and figures
Verify result manifests
```

Persist completed shards and checkpoints to configurable durable storage. On restart, validate the configuration, dataset and checkpoint hashes before resuming.

---

## 19. Scientific acceptance criteria

The repository should explicitly support a negative experimental result.

| Observation | Supported conclusion |
|---|---|
| Probes improve over local curvature | Nonlocal information helps |
| Learned jumps match persistent memory | Learned escape geometry explains the benefit |
| Keep beats erase and sham | Retaining relevant deformation helps after crossing |
| Keep beats erase but matches tabu | Persistent avoidance helps, with no established neural advantage |
| Keep beats tabu and matched jump | Evidence for learned anisotropic persistence |
| Improvements disappear at matched time | Algorithmic improvement with unresolved computational overhead |
| Analytic energy succeeds while learned energy fails | Representation quality limits the method |
| Narrow passages favor jumps | Persistent deformation can interfere with precise refinement |

The experiment should also include a random orthogonal reparameterization of trajectory coefficients, with projections and gradients transformed consistently. This directly tests whether the controller relies on coordinate-axis shortcuts.

## Recommended implementation order

1. **Correctness foundation** — geometry, independent verifier, scene generation, native parity and budget ledger.
2. **Frozen energy baselines** — EqM, EMS-compatible contrastive training and analytic controls.
3. **Nonlocal geometry** — HVPs, Lanczos, twins and matched probe-and-jump.
4. **Causal persistence** — Gaussian memory and cloning with hand-specified interventions.
5. **Learned interventions** — paired rollout collection, barrier network and gate.
6. **Evolution and transfer** — CMA-ES, increasing dimensionality and articulated-arm planning.
7. **Publication** — independent seeds, matched-time comparisons, bootstrap and claims audit.

**The most important engineering decision is to implement the cloning experiment before training the sophisticated controller.** It establishes whether the environments actually contain situations where persistent deformation has measurable value. Otherwise, a large controller-training campaign could optimize a mechanism the benchmark never needs.

All architecture parameters, training schedules and throughput objectives above are proposals. No repository files were created or modified, and no native throughput, training speed or GPU memory result has been measured.

