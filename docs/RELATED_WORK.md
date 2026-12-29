# Related Work & Positioning (2025–2026 Frontier)

This document maps `hill-or-jump` strictly against the 2025–2026 literature on energy-based planning, inference-time landscape reshaping, and metadynamics-inspired optimization.

## 1. Frozen-Landscape Energy-Based Planning & Reasoning

- **Equilibrium Matching (`EqM`, `arXiv:2510.02300`):** Replaces time-conditioned flow/diffusion velocity fields with a time-independent equilibrium energy $E_\theta(x, z)$ whose gradient vanishes on clean data manifolds, enabling flexible inference-time optimization (`GD`, `NAG`, `ULA`).
- **Conformal Equilibrium Matching (`CEqM`, Querol, Hayashi & Nagahara, `arXiv:2611.36846`):** Analyzes the integrability gap between unconstrained EqM vector fields and conservative gradient fields (Sec. IV), proving an irreducible Helmholtz residual when multiple modes overlap and proposing a conformal formulation bridging implicit and explicit energy landscapes.
- **Energy Minimization Search (`EMS`, Rodriguez et al., `arXiv:2612.07853`):** Unifies combinatorial reasoning and continuous planning (`PointMaze` trajectory stitching on `OGBench` Medium/Large/Giant, plus Ghugare mazes) via EqM + contrastive supervision on a **frozen** landscape. Importantly, optimizer rankings are task-dependent: `NAG` and `GD` dominate `ULA` on shortest-path tasks, whereas `ULA` outperforms `GD`/`NAG` on EMS's `PointMaze-Medium` ablation (`36.67` vs `6.67`); on `PointMaze-Giant` stitching, EMS reaches `8%` vs `68%` for `CompDiffuser`, motivating joint multi-segment optimization and improved escape strategies.
- **Planning as Descent (`PaD`, `arXiv:2512.17846`):** Applies gradient descent over learned trajectory energies on `OGBench` manipulation tasks.
- **Discrete Reasoning Saturation (`EBR`, `arXiv:2611.08977`; `CRAM`, `arXiv:2611.17309`):** `CRAM` solves `99.996%` of Sudoku-Extreme in 42 ms and `100%` of Maze-Unique in 132 ms via continuous Hopfield–Tank relaxation. Consequently, Sudoku and simple discrete mazes are saturated and unsuitable as primary benchmarks for landscape-reshaping claims.

## 2. Inference-Time Landscape Reshaping & Metadynamics

- **SHAPE (`arXiv:2605.06868`):** Port-Hamiltonian event-triggered optimization incorporating memory potential shaping, anchor states, and probe teachers. Our `event_triggered_heavy_ball` baseline implements only damped heavy-ball dynamics with orthogonal kicks and is explicitly distinguished from full `SHAPE`.
- **Memory-Augmented Potential Fields (`MAPF`, `arXiv:2509.19672`):** Augments sampling-based planning (`MPPI`) with repulsive memory potential fields and analyzes escape via local Morse-index changes.
- **Inference-Time Metadynamics on Generative Models (`METALICA`, `arXiv:2609.17823`; `MetaDiff`, `arXiv:2602.16634`; `MetaDNS`, `arXiv:2605.21722`):** Applies classical/well-tempered metadynamics biases on top of pretrained diffusion or discrete generative samplers to improve mode diversity and escape.

## 3. Scoped Contribution of `hill-or-jump`

`hill-or-jump` does **not** claim to be the first work to reshape an energy landscape at inference time. Instead, it addresses a specific open causal question left conflated by prior work:

> *When an energy-based continuous planner escapes a false local minimum, how much of the gain comes from **nonlocal barrier crossing** (`Probe-and-Jump`), versus **retaining persistent anisotropic landscape memory** after escape?*

1. **Exact Nonlocal Escape Bounds:** Proves the closed-form critical width ratio $\rho_c(\alpha)$ (`Theorem 1.1`), the Golden-Ratio minimum-height hill (`Corollary 1.2`), Morse-index control for pure rank $r$ vs localized hills (`Theorem 1.4`), and triple-well persistence trade-offs (`Theorem 2`).
2. **Certified Information-Barrier Controls (`Geometric Twins`):** Constructs paired rotated workspaces with FP64-verified zero local energy/gradient/Hessian leakage inside $\lVert \delta \rVert_\infty \le 0.08$ at sensing radius $R = 0.18$ and zero bypass at any SE(2) angle.
3. **Counterfactual 8-Branch Crucial Cloning Test:** Isolates post-crossing memory persistence from escape jumps by forking an exact solver snapshot at the first L-BFGS-B-certified basin crossing into `Erase`, `Keep`, `Constant`, `Sham (rotated around z_c)`, `Sham-Local (same centers, rotated ridge)`, `Explicit Tabu`, `Adaptive (Theorem 2.5 sign gate)`, and `Fisher-Adaptive` under identical coupled noise and post-crossing work budget.
4. **External Validation (`OGBench PointMaze`):** Evaluates the exact same continuous planner and C++20 4×4 AABB wall verifier (plus MuJoCo P-controller rollouts) on `pointmaze-{medium,large,giant}-stitch-v0`.
