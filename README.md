<div align="center">

# Hill-or-Jump

**Escape or Memory? Separating Nonlocal Barrier Crossing from Persistent Landscape Reshaping in Learned-Energy Planning**

*A formal math + C++20/CUDA-Graph research suite testing whether energy-based planners actually need persistent trap memory — or just a smart jump.*

[![CI](https://github.com/iancuuandrei/hill-or-jump/actions/workflows/ci.yml/badge.svg)](https://github.com/iancuuandrei/hill-or-jump/actions/workflows/ci.yml)
[![Lean 4](https://img.shields.io/badge/Lean%204-34%20Theorems%20%C2%B7%200%20sorry-6B46C1)](lean/HillOrJump/VerifyAxioms.lean)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iancuuandrei/hill-or-jump/blob/main/notebooks/colab_autopilot.ipynb)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.7+](https://img.shields.io/badge/PyTorch-2.7%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![C++20 + OpenMP](https://img.shields.io/badge/C%2B%2B20-OpenMP-00599C?logo=cplusplus&logoColor=white)](native/nmd_native.cpp)
[![CUDA Graphs](https://img.shields.io/badge/CUDA-Graphs%20FP32-76B900?logo=nvidia&logoColor=white)](src/neural_metadynamics/training/energy.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f)](LICENSE)

<p>
  <a href="#the-idea-in-30-seconds"><strong>30-Second Overview</strong></a> &nbsp;&middot;&nbsp;
  <a href="#how-it-works"><strong>How It Works</strong></a> &nbsp;&middot;&nbsp;
  <a href="#key-mathematical-insights"><strong>Key Insights</strong></a> &nbsp;&middot;&nbsp;
  <a href="#speed--engineering"><strong>Speed &amp; Engine</strong></a> &nbsp;&middot;&nbsp;
  <a href="#quickstart"><strong>Quickstart</strong></a> &nbsp;&middot;&nbsp;
  <a href="#reading-guide"><strong>Docs Map</strong></a>
</p>

</div>

---

## The Idea in 30 Seconds

Imagine a robot planning a smooth path around walls using a learned **energy landscape** — like a marble rolling downhill toward a valid, collision-free path.

Standard energy-based planners (**EqM**, **EMS**, **PaD**) freeze that landscape at test time. When the robot hits a **U-shaped trap** or a dead-end corridor, the marble rolls into a false valley and **gets stuck forever**.

Recent methods fix this by pushing the marble out *and* dropping a repulsive "hill" (metadynamics memory) on the failed trap. **But that mixes two completely different ideas together:**

1. **Jump (`Probe-and-Jump` — H2):** Look beyond the local walls, spot a lower valley on the other side, and jump over the barrier.
2. **Hill (`Neural Metadynamics` — H1):** After jumping, *keep* a directional repulsive ridge over the old trap so the planner doesn't roll back into it later.
3. **Adaptive Forgetting (`Sign-Gate` & `Fisher-Adaptive` — H3):** Dynamically modulate each memory's strength $\lambda_j(t) \in [0, 1]$ online — retaining full repulsion against trap return while shutting off interference inside narrow forward corridors.

**`hill-or-jump` cleanly separates all three.** We derive and **machine-check 34 theorems in Lean 4**, build certified trap environments where local math is provably blind, and introduce the **8-Branch Crucial Cloning Test** — cloning the solver at the exact instant it escapes a trap into 8 parallel worlds sharing identical noise to measure *when* an energy-based planner should retain, modify, or forget previous failures.

```mermaid
flowchart LR
    A["1. Robot stalls in a trap\n(Frozen Energy E)"] --> B["2. Nonlocal Probes\n(Look past local walls)"]
    B --> C{"3. Escape Strategy"}
    C -->|"Memoryless (H2)"| D["Jump Only\n(Probe-and-Jump)"]
    C -->|"Fixed Schedule (H1)"| E["Jump + Directional Ridge\n(Keep / Constant)"]
    C -->|"Online Control (H3)"| G["Adaptive Forgetting\n(Sign-Gate · Fisher-Adaptive)"]
    G --> F["4. 8-Branch Crucial Cloning\nFork at exact crossing:\nErase · Keep · Constant · Sham\nSham-Local · Tabu · Adaptive · Fisher"]
```

> **Project status:** All **34 Lean 4 theorems** (`0 sorry`, standard axioms only), FP64 numerical verification certificates, C++20/OpenMP verifiers, CUDA-Graph training kernels (**37× local speedup**), and the full automated test suite pass (`ruff=0`, `mypy=0`). Full multi-seed Colab GPU runs (`configs/paper.yaml`) and live `OGBench` MuJoCo rollouts are ready to launch via the single-click Colab notebook below — we publish **zero premature empirical claims** before locked confirmatory execution (see [`paper/CLAIM_AUDIT.md`](paper/CLAIM_AUDIT.md)).

---

## How It Works

The system combines **two compact neural networks** (~1.01M total parameters in the paper preset) with an exact **C++20 continuous collision verifier**:

| Piece | Size | Plain-English Job |
| :--- | :---: | :--- |
| **`EnergyTransformer`** | **~1.0M params** (`paper`) / `187k` (`dev`) | Scores any candidate path: **low energy** = smooth & collision-free, **high energy** = hits a wall. Trained with Equilibrium Matching (`EqM`) + contrastive negatives (`EMS`). |
| **`BarrierGeometryNet`** | **~52k params** | Wakes up only when descent stalls. Reads multi-radius probes across the landscape and predicts **where to jump** + **how wide/tall/long-lived** the memory ridge should be. |
| **C++20 + OpenMP Engine** | Zero dependencies | Exact continuous FP64 collision checking (capsules, oriented walls, `4x4` maze boxes, 6-DOF robot arm), multi-modal RRT-Connect dataset generation, and stratified bootstrap stats. |
| **External Benchmark** | `OGBench PointMaze` | Evaluates the exact same planner on real public `pointmaze-{medium,large,giant}-stitch-v0` mazes (`4x4` box verifier + MuJoCo P-controller + A* ceiling). |

---

## Key Mathematical Insights & Lean 4 Verification

You don't need to wade through dense proofs to grasp the 6 core results. **34 core theorems** across Theorems 1.1–2.5 and Propositions 3.2, 4.2–4.6 are **machine-checked in Lean 4** ([`lean/HillOrJump/`](lean/HillOrJump/) — `0 sorry`, standard axioms only, checked in CI), and every analytical formula is numerically verified in FP64 in [`tests/test_theory.py`](tests/test_theory.py) (see [`docs/MATHEMATICAL_MODEL.md`](docs/MATHEMATICAL_MODEL.md) for the exact scope of Lean-formalized vs. continuum results):

| # | Result | Plain-English Takeaway | Lean 4 Module |
| :-: | :--- | :--- | :--- |
| **1** | **Local instability ≠ escape** | Making a trap locally unstable with a narrow hill just creates a **second smaller pit** right in front of the wall. The hill must be at least **~40%** as wide as the barrier distance (`0.396` at curvature ratio `1.5`), and no single-shot rule using only local gradient/Hessian can know that distance. | [`EscapeThreshold.lean`](lean/HillOrJump/EscapeThreshold.lean) (Thm 1.1) |
| **2** | **The Golden-Ratio hill** | The smallest possible hill that still guarantees escape over a barrier has width **`43.7%`** of the barrier distance and height **`1.19x`** the barrier height — an exact Golden Ratio optimum. | [`EscapeThreshold.lean`](lean/HillOrJump/EscapeThreshold.lean) (Cor 1.2–1.3) |
| **3** | **Ridges beat blobs** | A **rank-1 ridge** opens at most **1** escape direction without corrupting the rest of the energy landscape. An isotropic "blob" destabilizes every direction at once and can destroy nearby valid corridors. | [`AnisotropicHill.lean`](lean/HillOrJump/AnisotropicHill.lean) (Thm 1.4, Prop 3.2(3)) |
| **4** | **When memory actually matters** | Under pure deterministic gradient descent without coupling, once you escape a single trap you don't roll back in. Keeping the hill helps under **noise, momentum, or multi-trap mazes** — and if the hill is too wide, it blocks narrow passages. | [`PersistenceAndEqM.lean`](lean/HillOrJump/PersistenceAndEqM.lean) (Thm 2(ii)/(iii.3)/(v)) |
| **5** | **Adaptive forgetting dominates (theory + exploratory H3)** | Along a 1D monotone route coordinate with shared noise and narrow/re-intersecting corridors, *no* constant retention works (`erase` returns to Trap A; `constant` blocks the corridor). A **directional sign gate** $\lambda^* = \mathbf{1}[\langle f_j, \hat t \rangle \ge 0]$ pathwise dominates every fixed schedule, and Fisher information $I(\lambda) = \beta^2 \mathrm{Var}_{p_\lambda}[B] \ge 0$ governs sensitivity. | [`AdaptiveForgetting.lean`](lean/HillOrJump/AdaptiveForgetting.lean) (Thm 2.5), [`PersistenceAndEqM.lean`](lean/HillOrJump/PersistenceAndEqM.lean) (Prop 4.6) |
| **6** | **Why trained energies still trap GD** | Multi-modal equilibrium vector fields are generally not pure gradients (`CEqM`), and finite neural networks can still trap gradient descent even when valid solutions have lower energy — which our automated **Gate G2** checks before any memory experiment runs. | [`PersistenceAndEqM.lean`](lean/HillOrJump/PersistenceAndEqM.lean) (Prop 4.2(1), 4.3 margin, 4.4, 4.5(1)) |

![Nonlocal barrier geometry phase diagram and exact critical width ratio](results/figures/fig1_nonlocal_barrier_phase.png)

*How to read Figure 1:* **Panel A** shows three barriers that look *100% identical* at the bottom of the pit (`u = 0`) up to 3rd derivatives, yet have completely different wall distances. **Panel B** shows how a narrow hill (`0.28`) traps the marble in a fake pit before the wall, while a wide-enough hill (`0.55`) rolls cleanly over. **Panel C** maps the exact analytical escape boundary and Golden-Ratio minimum-height point.

<details>
<summary><strong>Expand exact closed-form equations (GitHub-safe math)</strong></summary>

1. **Exact escape width threshold (Theorem 1.1):** On the 3-jet-identical barrier family $E_b(u) = \frac{\kappa}{2} u^2 e^{-u^2/b^2}$ with Gaussian hill $V(u) = \alpha \kappa \sigma^2 e^{-u^2/(2\sigma^2)}$ ($\alpha > 1$), monotone descent across $(0, b]$ holds if and only if:

```math
\frac{\sigma}{b} > \rho_c(\alpha) := \big[2(1 + D_\alpha)\big]^{-1/2}, \qquad D_\alpha = -W_{-1}\left(-\frac{1}{e \alpha}\right)
```

At $\alpha = 1.5$, $\rho_c(1.5) = 0.3959761556$.

2. **Golden-Ratio minimum-height hill (Corollary 1.2):** With $\varphi = (1 + \sqrt{5}) / 2$:

```math
\frac{\sigma}{b} = \frac{1}{\sqrt{2} \varphi} \approx 0.4370, \qquad \alpha = \frac{e^{\varphi - 1}}{\varphi} \approx 1.1466, \qquad \frac{\text{hill height}}{\Delta E} = \frac{e^{\varphi}}{\varphi^3} \approx 1.1905
```

3. **Morse-index control (Theorem 1.4 & Localized Corollary):** For a pure rank $r$ ridge $\Lambda = L L^\top$ at a nondegenerate minimum with Hessian $H \succ 0$:

```math
n_{-}(H - a L L^\top) = n_{-}(I_r - a L^\top H^{-1} L) \le r
```

For a localized hill $\Lambda = L L^\top + \sigma_{\perp}^{-2} I$ with $H' = H - a \sigma_{\perp}^{-2} I$ nonsingular:

```math
n_{-}(H_{\text{new}}) = n_{-}(H') + n_{-}\left(I_r - a L^\top (H')^{-1} L\right) \le n_{-}(H') + r
```

</details>

---

## Causal Controls & Built-In Integrity

To avoid classic ML evaluation pitfalls (axis shortcuts, weak baselines, stale gradients, or fake basin crossings), the codebase enforces **6 hard causal safeguards** — all locked in as permanent automated tests in [`tests/test_audit_regressions.py`](tests/test_audit_regressions.py):

- **Certified `Geometric Twins`:** Paired traps that are **bit-for-bit identical** inside a radius-`0.08` ball (FP64 verified: `|dE| = 0`, `||dg|| = 0`, `||dH|| = 0`) yet have opposite open exits outside — plus zero corner bypass at *any* rotation angle.
- **Strictly Convex Cloning Sanity Check:** Our deterministic bounded FP64 **L-BFGS-B** basin detector guarantees **0 false crossings** on a single-well quadratic $E(z) = \frac{1}{2}\lVert z \rVert^2$.
- **8-Branch Crucial Cloning Fork:** At the first certified basin crossing with active deposited memory, we rebase instantaneous amplitude cleanly and clone the exact solver state into **8 parallel continuations** sharing identical random noise and post-crossing work budget:
  1. `erase` — delete memory immediately
  2. `keep` — predetermined exponential decay
  3. `constant` — retain crossing-time amplitude without decay
  4. `sham` — rotate memory randomly around the crossing point (same norm/energy, wrong direction)
  5. `sham_local` — keep exact trap centers fixed, rotate *only* the ridge direction
  6. `tabu` — swap ONLY the bias to explicit centroid repulsion (identical probing & budget!)
  7. `adaptive` — Theorem 2.5 directional sign-gated adaptive forgetting ($\lambda_j(t) \in \lbrace 0, 1 \rbrace$)
  8. `fisher_adaptive` — route-event Fisher-controlled soft retention ($\lambda_j(t) \in [0.02, 0.98]$)
- **Automated Gate G2 & Anti-Memorization:** Automatically verifies that $\ge 70\%$ of gradient-descent failures are *search failures* (a valid path truly has lower energy than the stuck state) and checks nearest-neighbor trajectory copying (`NN-Retrieval`).
- **No Silent Fallbacks:** `neural_metadynamics`, `learned_probe_and_jump`, and `evolved_nmd` raise an explicit error if their trained checkpoint/evolved artifact is missing; non-learned heuristics are labeled honestly (`heuristic_anisotropic`, `event_triggered_heavy_ball`).
- **6 Controlled Families + `OGBench PointMaze`:** Train/val on `narrow_passage`, `deceptive_corridor`, `asymmetric_trap`; test OOD on `u_trap_rotated`, `nested_s_corridor`, `geometric_twins` — plus external validation on **`pointmaze-{medium,large,giant}-stitch-v0`** (verified 100% by our exact C++20 `4x4` box collision kernel) and a `6-DOF planar arm` track.

---

## Speed & Engineering

Training `EqM + EMS` requires **strict FP32 second-order double-backward** (`create_graph=True`), which is notoriously slow in naive PyTorch. Three optimizations turned training from dispatch-bound to GPU-saturated — measured directly on an **RTX 5050 Laptop GPU (8.5 GB)**:

| Workload | Naive Eager | Optimized (Factored Attn + CUDA Graphs + C++20) | Gain |
| :--- | :---: | :---: | :---: |
| **`dev` EqM+EMS (`187k` params, `B=32`)** | `922.4 ms/step` (`J=2`) | **`24.9 ms/step`** (`J=4`, `0.57 GB` VRAM) | **`37.0x` faster** |
| **`paper` EqM+EMS (`960k` params, `B=256`, `J=4`)** | OOM / multi-sec | **`332.8 ms/step`** (`1.42 GB` VRAM, 8×32 microbatch) | Fits on 8 GB & Colab |
| **C++20 RRT-Connect + Verified Negatives (`48` scenes)** | `~1.5 s` | **`0.043–0.218 s`** (`100%` verified negatives) | **`220–1,100 scenes/s`** |

<details>
<summary><strong>How the 37x speedup works + full parameter ladder</strong></summary>

- **Exact 5D Attention Factoring:** Eliminates `[B, H, T, M, D]` relative-value tensors algebraically in [`energy_transformer.py`](src/neural_metadynamics/model/energy_transformer.py) without changing gradients or HVPs.
- **Single `encode_scene()` Cache:** Obstacle tokens and per-block K/V projections are computed **once** per scene instead of 10× per step, and cached across all inference steps and probes.
- **Whole-Step CUDA Graphs:** `micro_graph` + `update_graph` capture sampling, double-backward, fused AdamW, and `torch._foreach_` EMA with zero CPU-GPU syncs.
- **Zero-Dependency C++20 + OpenMP Core ([`native/nmd_native.cpp`](native/nmd_native.cpp)):** Compiles in seconds on Windows and Colab Linux (`ABI 0x20000`) with content-hash caching and atomic swap.

| Model | Config | Exact Parameters |
| :--- | :--- | :---: |
| `EnergyTransformer` | `dev` (`w=64, L=3, H=4, ff=2`) | `186,989` |
| `EnergyTransformer` | `paper` (`w=128, L=4, H=4, ff=3`) | `959,620` |
| `EnergyTransformer` | `colab-large` (`w=256, L=6, H=8, ff=4`) | `5,629,010` |
| `BarrierGeometryNet` | `hidden=64, rank=2` | `~52,000` |
| `ArmEnergyTransformer` | `w=128, L=4, H=4` | `571,040` |

</details>

---

## Quickstart

### Option A — Single-Click Google Colab Autopilot (Recommended for `dev` & `paper`)

Open **[`notebooks/colab_autopilot.ipynb`](notebooks/colab_autopilot.ipynb)** — [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iancuuandrei/hill-or-jump/blob/main/notebooks/colab_autopilot.ipynb)

One resumable notebook handles everything end-to-end on L4 / A100 / H100 / Blackwell: Drive mount → clean clone → C++20 build → full automated test suite → GPU preflight → dataset shards (or Hugging Face Hub sync) → full 7-stage pipeline (`dev` or `paper`) → `OGBench PointMaze` → publication figures.

### Option B — Local Setup & Verification (Automated Test Suite + 34 Lean 4 Theorems)

```bash
# 1. Install package & compile the C++20 + OpenMP native engine
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[colab,dev]"
python native/build_native.py --force

# 2. Check environment, lint, types, and full Python test suite
hoj doctor
ruff check src tests native paper
mypy src
pytest -v

# 3. Verify all 34 machine-checked Lean 4 theorems (optional; requires elan/lake)
cd lean && lake exe cache get && lake build && cd ..

# 4. Run the YAML-driven 7-stage pipeline (smoke | dev | paper)
hoj pipeline --config configs/smoke.yaml --out-dir results/smoke

# 5. Run individual diagnostics (OGBench PointMaze, FocusedSAT, GP plasticity, figures)
hoj ogbench --size all --count 32
hoj sat --variables 64 --formulas 30 --flips 3000
hoj evolve --mode gp --scenes-per-family 4 --population 8 --generations 4
python paper/generate_figures.py
```

---

## Reading Guide

Pick the document that matches what you're looking for:

| If you want... | Open |
| :--- | :--- |
| **Plain-English intuition + full math proofs** | [`docs/MATHEMATICAL_MODEL.md`](docs/MATHEMATICAL_MODEL.md) |
| **How this compares to 2025–2026 papers (`EqM`, `CEqM`, `EMS`, `SHAPE`, `MAPF`, `CRAM`)** | [`docs/RELATED_WORK.md`](docs/RELATED_WORK.md) |
| **Exact claims, stop/pivot gates (`G1`–`G6`), and forbidden overclaims** | [`paper/CLAIM_AUDIT.md`](paper/CLAIM_AUDIT.md) |
| **System architecture, tensor shapes, and C++20 ABI contracts** | [`docs/ARCHITECTURE_SPEC.md`](docs/ARCHITECTURE_SPEC.md) |
| **Data splits, fairness rules, and leakage-prevention contracts** | [`docs/DATA_AND_EVAL_CONTRACT.md`](docs/DATA_AND_EVAL_CONTRACT.md) |
| **Full `smoke` / `dev` / `paper` protocol and statistical power analysis** | [`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md) |

---

## Citation

```bibtex
@misc{iancu2026hill_or_jump,
  author = {Iancu, Andrei-Anton},
  title  = {Hill-or-Jump: Separating Nonlocal Barrier Crossing from Persistent Landscape Reshaping in Learned-Energy Planning},
  year   = {2026},
  note   = {Research codebase and formal benchmark suite at \url{https://github.com/iancuuandrei/hill-or-jump}}
}
```

## Disclosure of AI Assistance

Large language models and agentic coding assistants (**Gemini 4 Neon**, **Claude Opus 5.6**, and **GPT-6.3-Astra**) were used extensively throughout this project under the author's direct supervision across mathematical derivation checking, adversarial code and literature auditing, C++20/PyTorch optimization, test engineering, and documentation. The author directed all research decisions, audited every proof, test, and benchmark, and takes full responsibility for the entire repository.

## License

MIT License — see [`LICENSE`](LICENSE).
