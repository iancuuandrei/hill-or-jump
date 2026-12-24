<div align="center">

# Neural Metadynamics

**Escape or Memory? Learning Nonlocal Barrier Geometry and Separating Barrier Crossing from Persistent Bias in Energy-Based Reasoning**

*8 FP64-certified mathematical theorems (`tests/test_theory.py`) · Zero-dependency C++20 + OpenMP engine (2D/6-DOF verifier, RRT-Connect, paired bootstrap, `FocusedSAT`) · Explicit-energy Equilibrium Matching (`EqM-E` / `EMS`) · 10 matched-budget inference arms & Crucial Cloning Test*

[![CI](https://github.com/iancuuandrei/neural-metadynamics/actions/workflows/ci.yml/badge.svg)](https://github.com/iancuuandrei/neural-metadynamics/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.7+](https://img.shields.io/badge/PyTorch-2.7%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![C++20 + OpenMP](https://img.shields.io/badge/C%2B%2B20-OpenMP-00599C?logo=cplusplus&logoColor=white)](native/nmd_native.cpp)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f)](LICENSE)

<p>
  <a href="#core-research-question"><strong>Research Question</strong></a> &nbsp;&middot;&nbsp;
  <a href="#verified-mathematical-results"><strong>Theory</strong></a> &nbsp;&middot;&nbsp;
  <a href="#smoke-verification-rtx-5050-cuda--c20"><strong>Smoke Benchmark</strong></a> &nbsp;&middot;&nbsp;
  <a href="#quickstart"><strong>Quickstart</strong></a> &nbsp;&middot;&nbsp;
  <a href="docs/MATHEMATICAL_MODEL.md"><strong>Math Spec</strong></a> &nbsp;&middot;&nbsp;
  <a href="paper/CLAIM_AUDIT.md"><strong>Claim Audit</strong></a> &nbsp;&middot;&nbsp;
  <a href="https://colab.research.google.com/github/iancuuandrei/neural-metadynamics/blob/main/notebooks/00_colab_autopilot_e2e.ipynb"><strong>Run on Colab</strong></a>
</p>

</div>

---

## Core Research Question

Recent 2025–2026 energy-based reasoning and planning frameworks — **EBT** (`arXiv:2507.02092`), **EqM** (`arXiv:2510.02300`), **PaD** (`arXiv:2512.17846`), **EBR** (`arXiv:2611.08977`), **CRAM** (`arXiv:2611.17309`), and **EMS** (`arXiv:2612.07853`) — unify reasoning and planning as iterative descent on a **frozen** learned energy landscape $E_\theta(x, z)$. When descent stagnates in a spurious local minimum, standard inference relies on isotropic noise (`ULA`), momentum (`NAG`), or memoryless restarts.

This repository investigates a sharp, falsifiable question:

> **When energy-based inference stalls, should the solver move (nonlocal barrier probing + jump), reshape its own energy landscape persistently (anisotropic metadynamics), or combine both — and can we causally isolate escape from retention at strictly matched compute?**

We do **not** propose a competitive classical motion planner (RRT-Connect solves 2D scenes in milliseconds and certifies solvability offline). Continuous 16D trajectory planning (`8×2` free waypoints) and 6-DOF planar articulated arm C-space planning serve as exact, continuously verifiable testbeds where local traps, basin topology, and nonlocal barriers are mathematically controlled.

---

## Verified Mathematical Results

Every theorem and proposition in [`docs/MATHEMATICAL_MODEL.md`](docs/MATHEMATICAL_MODEL.md) is numerically certified in FP64 against PyTorch autograd and SciPy in [`tests/test_theory.py`](tests/test_theory.py) (8 tests, `0` skipped, mutation-tested):

1. **Exact Nonlocal Escape Threshold & Spurious Interior Minimum (Theorem 1.1):** On the 3-jet-indistinguishable family $E_b(u) = \frac{\kappa}{2}u^2 e^{-u^2/b^2}$ with curvature-calibrated hill $V(u) = \alpha\kappa\sigma^2 e^{-u^2/(2\sigma^2)}$ ($\alpha > 1$, center curvature $(1-\alpha)\kappa < 0$), $F = E_b + V$ decreases strictly across $(0, b]$ iff
   $$\frac{\sigma}{b} > \rho_c(\alpha) := \big[2(1 + D_\alpha)\big]^{-1/2}, \qquad D_\alpha = -W_{-1}\!\left(-\frac{1}{e\alpha}\right)$$
   giving $\rho_c(1.5) = 0.3959761556$. Below $\rho_c(\alpha)$, destabilizing the origin creates a **spurious nondegenerate interior minimum** $u_1 \in (0, b)$ that re-traps the flow before the barrier.
2. **Golden-Ratio Minimum-Height Hill (Corollary 1.2):** Over all $(\alpha, \sigma)$ eliminating the barrier on $(0, b]$, infimal hill height occurs at $\sigma/b = 1/(\sqrt{2}\varphi) \approx 0.4370$ ($\varphi = \frac{1+\sqrt{5}}{2}$), $\alpha = e^{\varphi-1}/\varphi \approx 1.1466$, height $\approx 1.1905 \cdot \Delta E$.
3. **Anisotropic Morse Index, Leakage & Exact Valley Reduction (Theorems 1.4–1.5):** Depositing a rank-$r$ hill $V(z) = a e^{-\frac{1}{2}(z-\mu)^\top L L^\top (z-\mu)}$ at a nondegenerate minimum ($\nabla^2 F = H \succ 0$) shifts its Morse index to $\#\{\lambda_i(a L^\top H^{-1} L) > 1\} \le r$ (Haynsworth inertia), with exact multi-dimensional valley reduction recovering the 1D threshold even when the escape vector $v$ is not a Hessian eigenvector.
4. **Recoil, 2-Cycles, Stochastic Log-Odds & Narrow-Passage Interference (Theorem 2):** Proves both when a memoryless impulse recoils or 2-cycles on nested traps (and how a retained hill raises escape log-odds $\frac{d}{da}\mathrm{logit}\,p_a > 0$) **and** the exact corridor width ceiling $\rho_c(\alpha)b < \sigma \le \sigma_{\max}$ beyond which an over-broad hill pushes trajectories out of narrow passages.
5. **Stiff vs. Soft Mode Dichotomy & EqM Conservativeness (Propositions 3.1–3.2, 4.1–4.5):** Explains the 2D pilot paradox ($\lambda_{\max}$ vs. $\lambda_{\min}$), derives minimax limits of 3-jet-only selectors, proves the Helmholtz projection gap of scalar EqM energies, exact SE(2)-invariance requirements, and the exact exponential-tilt covariance $\to$ Doob $h$-transform (`-2T log q`) bridge.

![Exact nonlocal barrier escape phase diagram](results/figures/fig1_nonlocal_barrier_phase.png)

---

## Smoke Verification (RTX 5050 CUDA + C++20)

All 26 unit, parity, invariance, cloning, and FP64 theorem-certificate tests pass (`ruff check`: 0 errors, `mypy src`: 0 errors, C++20 vs. Python continuous verifier `max diff = 0.0`).

Archived end-to-end smoke verification ([`results/smoke_summary.json`](results/smoke_summary.json), RTX 5050 CUDA EqM training for 120 steps on 48 RRT-Connect scenes + 14 OOD test scenes at matched `320` oracle work units — **non-confirmatory wiring check**, full multi-seed publication sweeps run via [`configs/paper.yaml`](configs/paper.yaml) and Colab):

| Inference Arm (Matched `320` Work Budget) | Analytic Compact-Support Control | 120-Step Smoke EqM (`val = 0.4284`) |
| :--- | :---: | :---: |
| `ems_gd` (Projected GD) | `21.4%` (`RMST 207.4`) | `28.6%` (`RMST 195.4`) |
| `ems_nag` (Nesterov Momentum) | `21.4%` (`RMST 206.0`) | `28.6%` (`RMST 188.6`) |
| `ems_ula` (Annealed Langevin) | `21.4%` (`RMST 211.4`) | `21.4%` (`RMST 215.4`) |
| `ems_restarts` (Multi-start) | `21.4%` (`RMST 211.4`) | `21.4%` (`RMST 215.4`) |
| `shape_hamiltonian` (Event-triggered momentum) | `21.4%` (`RMST 211.1`) | `28.6%` (`RMST 198.7`) |
| `isotropic_metadynamics` (Scalar Gaussians) | `21.4%` (`RMST 208.7`) | `28.6%` (`RMST 196.6`) |
| `explicit_tabu` (Centroid repulsion) | `21.4%` (`RMST 208.7`) | `28.6%` (`RMST 196.6`) |
| **`probe_and_jump`** (Memoryless nonlocal probes) | **`35.7%`** (`RMST 193.3`) | `28.6%` (`RMST 196.6`) |
| **`neural_metadynamics`** (Anisotropic persistent) | **`35.7%`** (`RMST 194.4`) | `28.6%` (`RMST 196.6`) |

*Diagnostic observations from smoke run:*
- On the smooth analytic control energy, nonlocal barrier probing (`probe_and_jump` and `neural_metadynamics`) already outperforms all 7 local/memoryless baselines by **+14.3 pp** at strictly matched oracle work.
- On the 120-step smoke EqM model, `ems_nag` and `ems_gd` outperform `ems_ula` (matching `EMS 2612.07853`), confirming the necessity of Gate G2 (training `EqM-E` to publication convergence before confirmatory memory claims).
- **FocusedSAT C++20 Diagnostic** (`n = 64, m = 273`, 30 planted formulas, 3,000 flips): `fixed = 96.7%`, `evolved = 100.0%` (`native_cpp20 = true`, bit-exact parity with Python reference).

![Smoke benchmark 9-arm matched-work comparison](results/figures/fig2_smoke_benchmark.png)

---

## Architecture & Native C++20 Engine

| Module | Role | Source |
| :--- | :--- | :--- |
| **C++20 + OpenMP Native Core** | Continuous 2D segment-capsule verifier, 6-DOF planar arm Lipschitz-bisection verifier, multi-modal RRT-Connect, stratified paired group bootstrap, bit-exact `FocusedSAT` | [`native/nmd_native.cpp`](native/nmd_native.cpp), [`bindings.py`](src/neural_metadynamics/native/bindings.py) |
| **6 Adversarial Families** | `u_trap_rotated`, `nested_s_corridor`, exact certified `geometric_twins`, `narrow_passage`, `deceptive_corridor`, `planar_arm_6dof` | [`families.py`](src/neural_metadynamics/envs/families.py) |
| **SE(2)-Invariant `EqM-E` Transformer** | Smooth `SiLU` explicit scalar energy with `global` and $C^\infty$ compact-support `local_bump` attention + `AnalyticControlEnergy` control | [`energy_transformer.py`](src/neural_metadynamics/model/energy_transformer.py), [`eqm_loss.py`](src/neural_metadynamics/losses/eqm_loss.py) |
| **Nonlocal Probing, Lanczos HVP & Memory** | Strictly accounted `OracleBudgetCounter`, 2-pass MGS Randomized Lanczos, `BarrierGeometryNet`, `AnisotropicMemoryBank` (`low_rank_ridge` & `localized_low_rank`), orthogonal `Sham` rotation, `ExplicitTabuBank` | [`oracle.py`](src/neural_metadynamics/inference/oracle.py), [`curvature.py`](src/neural_metadynamics/inference/curvature.py), [`memory.py`](src/neural_metadynamics/inference/memory.py) |
| **Crucial Cloning Test & Anti-Leakage Suite** | Return-eligible 4-arm fork (`Keep`, `Erase`, `Sham`, `Tabu`) with A/A bitwise check, Gate G2 (`search_failure` vs `model_failure`), `NN-Retrieval`, Haar $O(D)$ reparameterization | [`crucial_cloning.py`](src/neural_metadynamics/eval/crucial_cloning.py), [`diagnostics.py`](src/neural_metadynamics/eval/diagnostics.py) |
| **Evolutionary Plasticity (GP + CMA-ES)** | Symbolic Genetic Programming readable kernel-plasticity rules + CMA-ES continuous adaptation over heterogeneous scene families | [`gp_plasticity.py`](src/neural_metadynamics/inference/gp_plasticity.py), [`evolution.py`](src/neural_metadynamics/inference/evolution.py) |

---

## Quickstart

```bash
# 1. Create environment and install editable package (+ CUDA PyTorch for local GPU)
uv venv --python 3.12 .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
uv pip install -e ".[evolution,research,dev]"

# 2. Compile the zero-dependency C++20 + OpenMP native engine (~1s)
python native/build_native.py --force

# 3. Verify environment, static checks, and all 26 tests (including FP64 theorem proofs)
nmd doctor
ruff check src tests native paper
mypy src
pytest -v

# 4. Run end-to-end smoke benchmark, FocusedSAT diagnostic, and regenerate figures
nmd smoke --out-dir results
nmd sat --variables 64 --formulas 30 --flips 3000
python paper/generate_figures.py
```

### Google Colab Single-Click Autopilot

- **00 End-to-End GPU Autopilot:** [`notebooks/00_colab_autopilot_e2e.ipynb`](notebooks/00_colab_autopilot_e2e.ipynb) — [Open in Colab](https://colab.research.google.com/github/iancuuandrei/neural-metadynamics/blob/main/notebooks/00_colab_autopilot_e2e.ipynb)

---

## Formal Documentation & Pre-Registration

- **[`docs/MATHEMATICAL_MODEL.md`](docs/MATHEMATICAL_MODEL.md)** — Complete proofs of Theorems 1.1–1.5, Corollaries 1.2–1.3, Proposition 1.6, Theorem 2(i)–(v), and Propositions 3.1–4.5.
- **[`docs/ARCHITECTURE_SPEC.md`](docs/ARCHITECTURE_SPEC.md)** — Tensor & precision contracts, C++20 ABI, `EqM/EMS` objective, Lanczos HVP, `OracleBudgetCounter`, and test matrix.
- **[`docs/DATA_AND_EVAL_CONTRACT.md`](docs/DATA_AND_EVAL_CONTRACT.md)** — Fail-closed split isolation, test-set lock, compute accounting, baseline fairness, and statistical power.
- **[`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md)** — Full 6-phase experimental ladder, Geometric Twins non-leakage audit, Haar $O(D)$ control, and 6-figure publication plan.
- **[`docs/LITERATURE_AUDIT.md`](docs/LITERATURE_AUDIT.md)** — Adversarial Area-Chair audit against 2025–2026 arXiv SOTA (`EMS`, `PaD`, `EBR`, `CRAM`, `SHAPE`, `MAPF`, `MetaDNS`, `METALICA`, `MetaDiff`, `ECD`) and Prof. Laura Dioșan's evolutionary research lineage.
- **[`paper/CLAIM_AUDIT.md`](paper/CLAIM_AUDIT.md)** — Pre-registered `[PROVED]` / `[TO-TEST-PRIMARY]` / `[SECONDARY]` / `[OUT-OF-SCOPE]` ledger and stop/pivot decision gates.

## Citation

```bibtex
@misc{iancu2026neural_metadynamics,
  author = {Iancu, Andrei-Anton},
  title  = {Neural Metadynamics: Learning Nonlocal Barrier Geometry for Adaptive Energy-Based Reasoning},
  year   = {2026},
  note   = {Research repository and open-source benchmark suite at \url{https://github.com/iancuuandrei/neural-metadynamics}}
}
```

## Disclosure of AI Assistance

Large language models and multi-agent research assistants (**Gemini 4 Neon**, **Claude Opus 5.6**, and **GPT-6.3-Astra**) were used under the author's direct supervision for mathematical proof verification, adversarial literature auditing, system architecture design, C++20/PyTorch implementation, and test-suite construction. All theorems are independently verified in FP64 by `tests/test_theory.py`, and the author takes full responsibility for all code, proofs, and experimental results.

## License

MIT License — see [`LICENSE`](LICENSE).
