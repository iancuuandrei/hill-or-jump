<div align="center">

# Hill-or-Jump

**Escape or Memory? Separating Nonlocal Barrier Crossing from Persistent Landscape Reshaping in Learned-Energy Planning**

*Zero-dependency C++20 + OpenMP geometry/RRT engine (ABI `0x20000`) · CUDA-Graph factored EqM+EMS `EnergyTransformer` (37× measured local speedup) · Certified L-BFGS 5-branch Crucial Cloning Test · External `OGBench PointMaze` exact-box adapter · 38 automated tests (incl. 8 FP64 theorem certificates)*

[![CI](https://github.com/iancuuandrei/hill-or-jump/actions/workflows/ci.yml/badge.svg)](https://github.com/iancuuandrei/hill-or-jump/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iancuuandrei/hill-or-jump/blob/main/notebooks/colab_autopilot.ipynb)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.7+](https://img.shields.io/badge/PyTorch-2.7%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![C++20 + OpenMP](https://img.shields.io/badge/C%2B%2B20-OpenMP-00599C?logo=cplusplus&logoColor=white)](native/nmd_native.cpp)
[![CUDA Graphs](https://img.shields.io/badge/CUDA-Graphs%20FP32-76B900?logo=nvidia&logoColor=white)](src/neural_metadynamics/training/energy.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f)](LICENSE)

<p>
  <a href="#the-core-question"><strong>Core Question</strong></a> &nbsp;&middot;&nbsp;
  <a href="#mathematical-foundations"><strong>Theory</strong></a> &nbsp;&middot;&nbsp;
  <a href="#architecture--measured-performance"><strong>Architecture &amp; Speed</strong></a> &nbsp;&middot;&nbsp;
  <a href="#causal-controls--audit-hardening"><strong>Causal Controls</strong></a> &nbsp;&middot;&nbsp;
  <a href="#external-benchmark-ogbench-pointmaze"><strong>OGBench</strong></a> &nbsp;&middot;&nbsp;
  <a href="#quickstart"><strong>Quickstart</strong></a>
</p>

</div>

---

## The Core Question

Recent energy-based planners and reasoners — **Equilibrium Matching** (`EqM`, `arXiv:2510.02300`), **Conservative Equilibrium Matching** (`CEqM`, `arXiv:2611.36846`), **Energy Minimization Search** (`EMS`, `arXiv:2612.07853`), and **Planning as Descent** (`PaD`, `arXiv:2512.17846`) — optimize candidate trajectories on a **frozen** learned energy $E_\theta(x, z)$. Separately, inference-time landscape-reshaping methods (`SHAPE`, `arXiv:2605.06868`; `MAPF`, `arXiv:2509.19672`; `METALICA`, `arXiv:2609.17823`; `MetaDiff`, `arXiv:2602.16634`) inject repulsive biases or metadynamics hills to escape local minima.

Prior work conflates **two distinct mechanisms**. When an energy-based planner escapes a false trap, how much of the gain comes from:

1. **Nonlocal Barrier Crossing (*Jump*, Hypothesis H2):** Probing beyond local curvature to jump out of a basin (`Probe-and-Jump`, `Learned Probe-and-Jump`), versus
2. **Persistent Landscape Reshaping (*Hill*, Hypothesis H1):** Retaining an anisotropic low-rank bias $E_{\text{eff}}(x, z; t) = E_\theta(x, z) + B_t(z)$ *after* crossing so the planner does not recoil into previously failed traps (`Neural Metadynamics`)?

`hill-or-jump` provides exact analytical escape bounds, certified information-barrier environments (`Geometric Twins`), a counterfactual 5-branch **Crucial Cloning Test**, and a matched-budget evaluation suite spanning 6 controlled continuous families, a 6-DOF planar arm, and external **`OGBench PointMaze`** (`Medium` / `Large` / `Giant`).

> **Epistemic status:** All mathematical derivations, numerical certificates, C++20/Python parity tests, GPU CUDA-Graph benchmarks, and audit regressions pass (`38/38` tests, `ruff=0`, `mypy=0`). Confirmatory multi-seed Colab GPU sweeps (`configs/paper.yaml`) and live `OGBench` MuJoCo rollouts are **not yet archived** — this repository makes zero premature empirical claims prior to locked confirmatory execution (see [`paper/CLAIM_AUDIT.md`](paper/CLAIM_AUDIT.md)).

---

## Mathematical Foundations

Full proofs live in [`docs/MATHEMATICAL_MODEL.md`](docs/MATHEMATICAL_MODEL.md), accompanied by FP64 numerical verification certificates in [`tests/test_theory.py`](tests/test_theory.py):

1. **Exact Nonlocal Escape Threshold (Theorem 1.1):** On the 3-jet-identical family $E_b(u) = \frac{\kappa}{2} u^2 e^{-u^2/b^2}$ with Gaussian hill $V(u) = \alpha\kappa\sigma^2 e^{-u^2/(2\sigma^2)}$ ($\alpha > 1$), turning $u=0$ locally unstable ($F''(0) = (1-\alpha)\kappa < 0$) is **insufficient** for escape. Monotone descent across $(0, b]$ holds if and only if
   $$\frac{\sigma}{b} > \rho_c(\alpha) := \big[2(1 + D_\alpha)\big]^{-1/2}, \qquad D_\alpha = -W_{-1}\!\Big(-\frac{1}{e\alpha}\Big),$$
   yielding $\rho_c(1.5) = 0.3959761556$. Below $\rho_c(\alpha)$, $F = E_b + V$ creates a nondegenerate **spurious interior minimum** $u_1 \in (0, b)$ trapping exact gradient flow before the ridge. No uniform one-shot second-order rule succeeds across all $b > 0$.
2. **Golden-Ratio Minimum-Height Hill (Corollary 1.2):** Minimizing hill height over all barrier-eliminating $(\alpha, \sigma)$ gives the exact golden-ratio optimum $\sigma/b = (\sqrt{2}\,\varphi)^{-1} \approx 0.4370$, $\alpha = e^{\varphi-1}/\varphi \approx 1.1466$, and height ratio $e^\varphi/\varphi^3 \approx 1.1905$.
3. **Anisotropic Morse-Index Control (Theorem 1.4 & Localized Corollary):** A pure rank-$r$ ridge $\Lambda = L L^\top$ deposited at a nondegenerate minimum satisfies $n_-(H - a L L^\top) \le r$ strictly (implemented as the default `low_rank_ridge` geometry in [`memory.py`](src/neural_metadynamics/inference/memory.py)). For localized hills $\Lambda = L L^\top + \sigma_\perp^{-2} I$ with $H' = H - a\sigma_\perp^{-2}I$ nonsingular, $n_-(H_{\text{new}}) = n_-(H') + n_-(I_r - a L^\top (H')^{-1} L) \le n_-(H') + r$.
4. **Triple-Well Persistence vs. Corridor Interference (Theorem 2):** Under deterministic zero-memory GD, the complement of a basin is forward-invariant (0 returns); memory persistence acts only under transverse coupling, noise/momentum, or multi-basin second escapes, trading off return suppression ($P(G\text{ before }A)$) against narrow-passage clearance ($\rho_c(\alpha) b < \sigma \le \sigma_{\max}$).
5. **Conservativeness, EqM Integrability & Doob Bridge (Propositions 4.1–4.5):** Recaps the EqM posterior-mean field and CEqM (`2611.36846`) non-integrability residual in trajectory notation, proves SE(2) invariance of canonical trajectory/obstacle tokens, and links finite exponential tilting to the Doob $h$-transform $-2T\log q$.

![Nonlocal barrier geometry phase diagram and exact critical width ratio](results/figures/fig1_nonlocal_barrier_phase.png)

---

## Architecture & Measured Performance

### Parameter Ladder (Verified in PyTorch)

| Component | Preset / Spec | Exact Parameters | Precision | Role |
| :--- | :--- | :---: | :---: | :--- |
| **`EnergyTransformer`** ([`energy_transformer.py`](src/neural_metadynamics/model/energy_transformer.py)) | `smoke` (`w=48, L=2, H=4`) | `~75k` | FP32 / FP64 audit | Pipeline & CI wiring |
| **`EnergyTransformer`** | `dev` (`w=64, L=3, H=4, ff=2`) | **`186,989`** | FP32 / FP64 audit | Gate G2 & pilot sweeps |
| **`EnergyTransformer`** | **`paper` (`w=128, L=4, H=4, ff=3`)** | **`959,620`** | FP32 / FP64 audit | Primary publication model |
| **`EnergyTransformer`** | `colab-large` (`w=256, L=6, H=8, ff=4`) | **`5,629,010`** | FP32 | Optional `PointMaze Giant` scale |
| **`BarrierGeometryNet`** ([`barrier_net.py`](src/neural_metadynamics/model/barrier_net.py)) | Permutation-equivariant Set-Attn (`H=64, r=2`) | **`~52k`** | FP32 | Nonlocal probe selector & memory writer |
| **`ArmEnergyTransformer`** | Masked obstacle attention (`w=128, L=4`) | **`571,040`** | FP32 / FP64 | Secondary 6-DOF articulated arm track |
| **Evolved Plasticity** ([`evolution.py`](src/neural_metadynamics/inference/evolution.py), [`gp_plasticity.py`](src/neural_metadynamics/inference/gp_plasticity.py)) | `linear_10_6` (CMA-ES) / Symbolic GP tree | **`66`** / tree | FP64 | State-dependent adaptive plasticity |

### Key Engineering Optimizations & Measured Throughput (RTX 5050 Laptop GPU, 8.5 GB)

EqM+EMS training requires **strict FP32 second-order double-backward** (`autograd.grad(..., create_graph=True)`) across positive and contrastive negatives. Three structural optimizations turned training from memory-bandwidth/dispatch-bound to GPU-saturated:

1. **Algebraically Exact Elimination of 5D Cross-Attention (`[B, H, T, M, D]`):** Factored $O_{bht} = (AV)_{bht} + W_{2h}(\sum_m A_{bhtm} U_{btm}) + b_{2h}\sum_m A_{bhtm}$ with zero 5D materialization and exact $C^\infty$ compact-support cutoff $\chi(g/R) = \psi(1 - g/R)/(\psi(1-g/R) + \psi(g/R))$.
2. **Single `encode_scene()` per Batch & Cached Frozen Inference Context:** Encodes obstacle tokens and per-block K/V projections once per scene across positives, negatives, margin pairs, and all solver/probe steps.
3. **Whole-Step CUDA Graph Capture (`micro_graph` + `update_graph`):** Fused capturable AdamW, `torch._foreach_` EMA, branchless masked contrastive loss, and zero host-device syncs per step.
4. **Zero-Dependency C++20 + OpenMP Native Core ([`native/nmd_native.cpp`](native/nmd_native.cpp)):** Continuous FP64 segment-capsule verification with oriented workspace frames (`nmd_verify_paths_v2`), continuous segment-to-AABB box verification (`nmd_verify_paths_box_v1`), multi-modal bidirectional RRT-Connect (`nmd_rrt_connect_v1`), native verified negative synthesis (`nmd_synthesize_negatives_v1`), 6-DOF arm Lipschitz-bisection verifier (`nmd_verify_arm_v1`), deterministic stratified bootstrap (`nmd_paired_bootstrap_v1`), and bit-exact `FocusedSAT`.

| Benchmark (RTX 5050 Laptop 8.5 GB / CPU) | Before | After | Speedup / Metric |
| :--- | :---: | :---: | :---: |
| EqM+EMS `dev` (`w=64, L=3, B=32`) | `922.4 ms/step` (`J=2`) | **`24.9 ms/step`** (`J=4`, CUDA Graphs, `0.57 GB`) | **`37.0×`** faster |
| EqM+EMS `paper` (`w=128, L=4, B=256, J=4`, 8×32 microbatch) | OOM / multi-sec | **`332.8 ms/step`** (`3.0 steps/s`, `1.42 GB`) | Fits easily on 8 GB & Colab |
| C++20 RRT-Connect + Native Verified Negatives (`48` scenes, `J=4`) | `~1.5 s` (Python negs) | **`0.043–0.218 s`** (`100.0%` verified negatives) | **`220–1,100 scenes/s`** |

---

## Causal Controls & Audit Hardening

Every critical finding from dual adversarial audits (**Claude Opus 5.6 `xhigh`** & **GPT-6.3-Astra `xhigh`**) is locked in as permanent CI regression tests in [`tests/test_audit_regressions.py`](tests/test_audit_regressions.py):

- **Certified Rotated `Geometric Twins`:** Closure placement ($y_{\text{closure}} = 0.38 > \rho + R + r_c + r_b = 0.34$) + local-only primitive tokens + oriented workspace walls yield **`0.00e+00`** FP64 energy/gradient/Hessian difference everywhere inside $\|\delta\|_\infty \le 0.08$, **positive outside detection** ($|\Delta E| > 5\times 10^{-3}$), and **zero corner bypass** at any rotation angle.
- **100% Solvable Solver-Domain Families:** All 6 families (`narrow_passage`, `deceptive_corridor`, `asymmetric_trap` for train/val; `u_trap_rotated`, `nested_s_corridor`, `geometric_twins` for family-disjoint OOD test) are verified `100%` feasible inside the oriented solver workspace with FP32-roundtripped experts.
- **State-Faithful 5-Branch Crucial Cloning Test ([`crucial_cloning.py`](src/neural_metadynamics/eval/crucial_cloning.py)):** Deterministic strong-Wolfe L-BFGS quench guarantees **0 false crossings** on strictly convex $E(z) = \frac{1}{2}\|z\|^2$. Forks an exact `SolverState` snapshot at the first certified basin crossing into `keep`, `erase`, `sham` (Haar-rotated around $z_c$), `sham_local` (fixed centers, rotated ridge axes), and `tabu` under identical coupled noise, reporting `return_eligible` as primary estimand.
- **No Silent Heuristic Fallbacks:** `neural_metadynamics` and `learned_probe_and_jump` require trained `BarrierGeometryNet` checkpoints (trained via [`training/barrier.py`](src/neural_metadynamics/training/barrier.py)); `evolved_nmd` requires a frozen evolved `linear_10_6` or GP artifact; `event_triggered_heavy_ball` is explicitly distinguished from full `SHAPE`; `heuristic_anisotropic` is separated cleanly.
- **Strict Budget, Gate G2, Haar $O(D)$ & Exact Statistics:** Zero stale gradients after interventions, zero post-deadline wall-clock successes, automated **Gate G2** ($\ge 70\%$ search-failure qualification), `CoordinateAdapter` transforming hidden Haar $O(D)$ coordinates before verification, and exact two-sided paired sign tests guarding small/binary bootstrap contrasts.
- **Diagnostic Prior Study (`FocusedSAT`):** Retained strictly as a discrete diagnostic chapter in C++20 (`hoj sat`): prior 166,920-run SAT experiments established that limiting memory write volume produced the bulk of the equal-CPU gain, while clause-selectivity vs random false clauses was small and unresolved at equal CPU (`+1.08 pp [-0.08, +2.28]`).

---

## External Benchmark (`OGBench PointMaze`)

To prevent synthetic-only evaluation bias and align directly with **EMS (`arXiv:2612.07853`)**, [`src/neural_metadynamics/envs/ogbench_pointmaze.py`](src/neural_metadynamics/envs/ogbench_pointmaze.py) implements:

- Exact `4×4` wall AABB layouts for **`pointmaze-medium-stitch-v0`**, **`pointmaze-large-stitch-v0`**, and **`pointmaze-giant-stitch-v0`** verified continuously in C++20 (`nmd_verify_paths_box_v1`, avoiding capsule-corner distortion).
- Official `ogbench` MuJoCo P-controller rollouts (`gain = 5.0`, `1,000` steps, `info["success"]` primary metric when installed on Colab) alongside an exact A\* geometric ceiling reference.

---

## Quickstart

### Single-Click Google Colab Autopilot (Recommended for `dev` / `paper` GPU Runs)

- **All-in-One Resumable Colab Autopilot (L4 / A100 / H100 / Blackwell):** [`notebooks/colab_autopilot.ipynb`](notebooks/colab_autopilot.ipynb) — [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iancuuandrei/hill-or-jump/blob/main/notebooks/colab_autopilot.ipynb)

### Local Setup & Verification (38 Passing Tests)

```bash
# 1. Create environment and install editable package
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[colab,dev]"

# 2. Build the zero-dependency C++20 + OpenMP native core (ABI 0x20000)
python native/build_native.py --force

# 3. Verify hardware, native ABI, static checks, and all 38 tests
hoj doctor
ruff check src tests native paper
mypy src
pytest -v

# 4. Run end-to-end YAML-driven pipelines (smoke | dev | paper)
hoj pipeline --config configs/smoke.yaml --out-dir results/smoke
hoj pipeline --config configs/dev.yaml --out-dir results/dev

# 5. External OGBench PointMaze exact-box & A* diagnostics + FocusedSAT + GP plasticity
hoj ogbench --size all --count 32
hoj sat --variables 64 --formulas 30 --flips 3000
hoj evolve --mode gp --scenes-per-family 4 --population 8 --generations 4

# 6. Regenerate publication figures strictly from archived JSONs
python paper/generate_figures.py
```

---

## Documentation & Claim Discipline

- **[`docs/MATHEMATICAL_MODEL.md`](docs/MATHEMATICAL_MODEL.md)** — Complete proofs for Theorems 1.1–1.5, Corollaries 1.2–1.3, Theorem 2, and Propositions 3.1–4.5 (with localized-hill Morse index corollary and CEqM/EqM attributions).
- **[`docs/RELATED_WORK.md`](docs/RELATED_WORK.md)** — Neutral 2025–2026 literature mapping (`EqM`, `CEqM`, `EMS`, `PaD`, `SHAPE`, `MAPF`, `METALICA`, `MetaDiff`, `MetaDNS`, `CRAM`, `OGBench`).
- **[`docs/ARCHITECTURE_SPEC.md`](docs/ARCHITECTURE_SPEC.md)** — Tensor contracts, C++20 ABI, and inference-arm specifications.
- **[`docs/DATA_AND_EVAL_CONTRACT.md`](docs/DATA_AND_EVAL_CONTRACT.md)** — Family-disjoint splits, budget fairness, and leakage-prevention contracts.
- **[`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md)** — Full `smoke`, `dev`, and `paper` execution protocols, statistical power, and figure specs.
- **[`paper/CLAIM_AUDIT.md`](paper/CLAIM_AUDIT.md)** — Pre-registered epistemic classification, stop/pivot gates (`G1`–`G6`), and forbidden-wording guardrails.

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
