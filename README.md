<div align="center">

# Hill-or-Jump

**Separating Nonlocal Barrier Crossing from Persistent Landscape Reshaping in Learned-Energy Planning**

*34 machine-checked Lean 4 theorems (`0 sorry`) · 3-seed `960k`-param gauge-anchored `EqM+EMS` (`100.0%` negative ranking, Gate G2 `3/3`) · `2,048` OOD scenes (`1,536` roots, `R = 100k` bootstrap audit) · Enforced `~2,537 ms` wall-clock Budget B · Haar `O(16)` audit · `2,048` return-eligible 8-branch Crucial Cloning forks*

[![Paper PDF](https://img.shields.io/badge/Paper-Preprint%20PDF-B31B1B?logo=adobeacrobatreader&logoColor=white)](paper/main.pdf)
[![CI](https://github.com/iancuuandrei/hill-or-jump/actions/workflows/ci.yml/badge.svg)](https://github.com/iancuuandrei/hill-or-jump/actions/workflows/ci.yml)
[![Lean 4](https://img.shields.io/badge/Lean%204-34%20Theorems%20%C2%B7%200%20sorry-6B46C1)](lean/HillOrJump/VerifyAxioms.lean)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iancuuandrei/hill-or-jump/blob/main/notebooks/colab_autopilot.ipynb)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.7+](https://img.shields.io/badge/PyTorch-2.7%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![C++20 + OpenMP](https://img.shields.io/badge/C%2B%2B20-OpenMP-00599C?logo=cplusplus&logoColor=white)](native/nmd_native.cpp)
[![CUDA Graphs](https://img.shields.io/badge/CUDA-Graphs%20FP32-76B900?logo=nvidia&logoColor=white)](src/neural_metadynamics/training/energy.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f)](LICENSE)

<p>
  <a href="#confirmatory-findings"><strong>Findings</strong></a> &nbsp;&middot;&nbsp;
  <a href="#formal-theory--lean-4-verification"><strong>Theory &amp; Lean 4</strong></a> &nbsp;&middot;&nbsp;
  <a href="paper/main.pdf"><strong>Paper (PDF)</strong></a> &nbsp;&middot;&nbsp;
  <a href="#end-to-end-ood-benchmark-budget-a--budget-b"><strong>OOD Benchmark</strong></a> &nbsp;&middot;&nbsp;
  <a href="#counterfactual-8-branch-crucial-cloning"><strong>Crucial Cloning</strong></a> &nbsp;&middot;&nbsp;
  <a href="#quickstart"><strong>Quickstart</strong></a> &nbsp;&middot;&nbsp;
  <a href="#documentation-map"><strong>Docs</strong></a>
</p>

</div>

---

## Confirmatory Findings

Energy-based continuous planners trained via Equilibrium Matching (`EqM`, Wang & Du, `arXiv:2510.02300`) and Energy Minimization Search (`EMS`, Rodriguez et al., `arXiv:2612.07853`) descend a frozen scalar energy $E_\theta(x, z)$ at inference time, stalling in false local minima inside non-convex obstacle traps even when valid collision-free trajectories possess strictly lower learned energy. Inference-time landscape reshaping methods (`MAPF`, `SHAPE`, metadynamics-guided samplers) combine two causally distinct operations: **nonlocal barrier crossing** (`Probe-and-Jump`, $H_2$) and **persistent anisotropic repulsive memory** (`Neural Metadynamics`, $H_1$ / $S_3$).

**`hill-or-jump`** decouples both mechanisms formally and empirically across a locked 7-stage confirmatory protocol ([`configs/paper.yaml`](configs/paper.yaml), canonical config SHA-256 `cd81fdc5...`, archived summary [`results/paper_summary.json`](results/paper_summary.json), SHA-256 `7fb943ac...`, and $R = 100{,}000$ CPU statistical audit [`results/revision_cpu_audit.json`](results/revision_cpu_audit.json), SHA-256 `05e2a842...`):

1. **Nonlocal barrier probing drives the primary escape jump ($H_2$):** Across `2,048` OOD test scenes (`1,536` independent roots × `3` energy seeds = `6,144` trials/arm, matched `256`-call oracle budget; root-clustered CIs conditional on the 3 trained models), memoryless `PJ` beats **all 5 frozen-landscape baselines** individually (`+8.76` to `+41.42 pp`, Holm $p_H = 6\times 10^{-5}$ at $R=100\text{k}$, positive on `3/3` seeds) and retains `+35.39 pp` ($p_H = 2\times 10^{-5}$) under Haar-random $O(16)$ latent rotations across the three directly audited solvers (`GD`, `PJ`, `Adaptive NMD`), with no statistically significant degradation vs. $Q = I$ (`+1.02 pp`, $p_H = 0.692$; 90% CI `[-3.05, +5.08]` exceeds `±3 pp` equivalence). *(Qualified transparently by automated Stage 3 validation flags `G3`/`RandInit`; see [`paper/CLAIM_AUDIT.md`](paper/CLAIM_AUDIT.md).)*
2. **Persistent anisotropic memory adds a pooled end-to-end gain ($S_3$ & Wall-Clock Budget B):** `NMD` (`53.84 ± 10.73%`, #1 on **all 3 seeds**: `59.96% / 41.46% / 60.11%`) beats **all 7 comparators** in the pooled root-clustered analysis at $p_H = 9\times 10^{-5}$, including **`+2.90 pp`** (`Bonf. [+1.55, +4.25]`, $p_{\mathrm{sign}} = 4.0\times 10^{-12}$) over `PJ` and **`+2.55 pp`** (`Bonf. [+1.61, +3.50]`, $p_{\mathrm{sign}} = 8.0\times 10^{-17}$) over `LPJ` (identical `BarrierGeometryNet` probe selector; positive on `3/3` seeds, with individual-seed multiplicity-adjusted significance on Seeds 11 and 47 while Seed 23 alone gives $p_H = 0.075$ vs. `LPJ`). Under calibrated real wall-clock Budget B (`128` OOD scenes, enforced Colab deadline `~2,537 ms`, all failed trials within `<= 1.5%`), `NMD` reaches **`59.38%`** (`1,698 ms` mean / `1,692 ms` median) vs. `18.75%` (`2,435 ms` mean / `2,552 ms` median) for the best frozen baseline (`Restarts`).
3. **Counterfactual 8-branch Crucial Cloning isolates the exact mechanism ($H_1$, $S_1$, Return Suppression):** Forking exact solver snapshots at the first FP64 L-BFGS-B-certified basin crossing (`100.0%` origin convergence, `0.0%` null false crossings, `1,536` return-eligible `learned_eqm` forks across `1,004` roots + `512` `analytic` roots):
   - Persistent aligned ridges cut **origin-basin return** by **`-10.84 pp`** (`5.73%` `keep` vs. `16.73%` `erase`, `Bonf. [-13.73, -7.98]`, $p_{\mathrm{sign}} = 2.8\times 10^{-26}$, `66%` relative drop), reducing returns relative to both spatially rotated `sham` (`-7.75 pp`, $p_{\mathrm{sign}} = 7.7\times 10^{-16}$) and same-center, orientation-rotated `sham_local` (`-5.38 pp`, $p_{\mathrm{sign}} = 8.0\times 10^{-10}$). Directional alignment's independent contribution to single-fork post-crossing task completion remains unresolved (`Keep − Sham-Local = -0.80 pp`, $p_H = 1.000$).
   - Location specificity holds on post-crossing solve rate (**$S_1$ `keep − sham`**: **`+2.24 pp`**, `Bonf. [+0.10, +4.38]`, $p_H = 0.040$; `+2.98 pp`, $p_H = 0.0012$ across all `1,145` crossed roots).
   - Pooled single-fork **$H_1$ `keep − erase`** post-crossing solve rate is **`+0.81 pp`** (`90% CI [-0.46, +2.09]` $\subset [-3, +3]\text{ pp}$ equivalence) because `67.0%` (`1,029/1,536`) of forks (`56.9%` of `1,004` roots) occur on `nested_s_corridor`, which exhibits a severe floor effect (`0.0%–0.1%` in Stage 5; `0.0%` across all 8 Stage 6 branches even as origin returns drop from `17.9%` to `6.1%`). On smooth `analytic` controls (`512` roots), `keep` impairs post-crossing solving by **`-3.12 pp`** ($p_H = 0.026$, confirming Theorem 4(v)), with `fisher_adaptive` showing an exploratory `+2.54 pp` recovery ($p_{\mathrm{sign}} = 0.047$) that does not survive multiplicity correction ($p_H = 0.224$).

![Matched oracle-work OOD benchmark across 13 solver arms](results/figures/fig2_smoke_benchmark.png)

---

## Formal Theory & Lean 4 Verification

**34 primary theorems** (`62` total declarations with helper lemmas) across nonlocal escape geometry, low-rank Morse-index control, coupled-valley persistence, $\mathrm{SE}(2)$ equivariance, and adaptive forgetting are **machine-checked in Lean 4** ([`lean/HillOrJump/`](lean/HillOrJump/) — `0 sorry`, standard axioms only, audited via [`VerifyAxioms.lean`](lean/HillOrJump/VerifyAxioms.lean)). Continuum ODE/SDE, implicit-function-theorem, and general $C^1$ local-germ bump statements (Theorem 1(iv) general $C^1$ form, Theorem 3, Proposition 1(a), Theorem 4(i)/(iv), Proposition 2(1)/(3) continuum parts) are proved analytically in [`docs/MATHEMATICAL_MODEL.md`](docs/MATHEMATICAL_MODEL.md) and verified numerically in FP64 in [`tests/test_theory.py`](tests/test_theory.py); they are not claimed as Lean-formalized.

| Lean 4 Module | Primary Thms (`0 sorry`) | Core Results Machine-Checked (`VerifyAxioms.lean`) | Manuscript Reference |
| :--- | :---: | :--- | :--- |
| [`EscapeThreshold.lean`](lean/HillOrJump/EscapeThreshold.lean) | `11` | $3$-jet indistinguishability on $E_b(u) = \frac{\kappa}{2}u^2 e^{-u^2/b^2}$; exact Lambert $W_{-1}$ critical width ratio $\rho_c(\alpha) = [2(1+D_\alpha)]^{-1/2}$ ($\rho_c(1.5) = 0.3960$); spurious interior minimum $u_1 < b$; no uniform Gaussian hill $(\alpha,\sigma)$ across all $b>0$; Golden-Ratio minimum-height hill ($\sigma/b = (\sqrt{2}\varphi)^{-1} \approx 0.4370$, height ratio $e^\varphi/\varphi^3 \approx 1.1905$); decay lifetime bound | Theorem 1(i)–(iv)*, Corollaries 1–2 |
| [`AnisotropicHill.lean`](lean/HillOrJump/AnisotropicHill.lean) | `7` | Haynsworth inertia additivity $n_-(H - aLL^\top) = n_-(I_r - aL^\top H^{-1}L) \le r$; localized low-rank threshold $a < \sigma_\perp^2 \lambda_{\min}(H)$; zero transverse force & exact angular deflection bound $`\tan\angle(w, v) = \lVert(H_{\perp\perp}-\mu_1 I)^{-1}h_\perp\rVert`$; separable nonlocal probe decidability | Theorem 2, Proposition 1(b) |
| [`PersistenceAndEqM.lean`](lean/HillOrJump/PersistenceAndEqM.lean) | `9` | Memoryless $2$-cycle impossibility; critical retention amplitude bounds $a_c$; narrow-passage equilibrium window $\rho_c(\alpha) b < \sigma \le \sigma_{\max}$; EqM target & contrastive margin bound; exact $\mathrm{SE}(2)$ invariance of canonical waypoint–obstacle features; Boltzmann Fisher information identity $`I(\lambda) = \beta^2 \mathrm{Var}_{p_\lambda}[B] \ge 0`$ | Theorem 4(ii)/(iii)/(v), Proposition 2(1)–(3) |
| [`AdaptiveForgetting.lean`](lean/HillOrJump/AdaptiveForgetting.lean) | `7` | Pathwise dominance of directional sign gate $\lambda_j^*(z) = \mathbf{1}[\langle f_j(z), \hat{t}\rangle \ge 0]$ along 1D monotone route coordinates with shared noise; failure of every constant and rapid-arrival exponential schedule when $\lambda_{\mathrm{corr}} \le \lambda_{\mathrm{guard}} < 1$ | Theorem 5 ($H_3$) |

![Exact 3-jet barrier family, spurious interior minimum, and Golden-Ratio escape phase diagram](results/figures/fig1_nonlocal_barrier_phase.png)

---

## End-to-End OOD Benchmark (Budget A & Budget B)

All `3` `EnergyTransformer` seeds (`959,620` parameters, $20{,}000$ updates, $B=256$, gauge-anchored `EqM+EMS` loss) reached **`100.0%` verified-negative ranking accuracy**, pinned positive energy ($E^+ =$ `0.0110–0.0119`, energy gap `2.77–3.11`), and **passed Gate G2 (`3/3` seeds: `76.8%`, `74.6%`, `80.3%` search failures, raw & L-BFGS-B quenched identical)**. `BarrierGeometryNet` (`~52k` parameters) achieved `56.1%` held-out validation direction accuracy and `75.4%` radius accuracy.

Evaluated strictly out-of-distribution on `2,048` scenes (`1,536` independent roots: `512` `u_trap_rotated`, `512` `nested_s_corridor`, `512` `geometric_twins` pairs = `1,024` scenes) at matched oracle work ($W = N_E + N_G + 2 N_{\mathrm{HVP}} \le 256$) and calibrated real wall-clock Budget B (`128` scenes, enforced Colab deadline `~2,537 ms`; see `paper/main.tex` Section 6.3 for the resume-calibration metadata disclosure):

| Solver Arm (`code_id`) | Learned EqM (3s Mean ± SD) | Seeds `[11 / 23 / 47]` | Work Used | Twins / U-Trap / Nested | Analytic (256) | Budget B Lrn. (Mean / Med ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NMD`** (`neural_metadynamics`) | **`53.84 ± 10.73%`** | **`[60.0 / 41.5 / 60.1]`** | `199.7` | **`71.3` / `72.8` / `0.0%`** | `24.37%` | **`59.38%`** (`1,698 / 1,692`) |
| `Adaptive NMD` (`adaptive_nmd`) | `51.48 ± 10.46%` | `[54.7 / 39.8 / 60.0]` | `184.7` | `64.1` / **`77.8`** / `0.0%` | `36.91%` | `53.12%` (`1,619 / 2,123`) |
| `LPJ` (`learned_probe_and_jump`) | `51.19 ± 9.24%` | `[56.2 / 40.5 / 56.9]` | `203.8` | `68.3` / `68.1` / `0.0%` | `24.37%` | `54.69%` (`1,765 / 1,909`) |
| `Heuristic Aniso.` (`heuristic_anisotropic`) | `51.12 ± 10.39%` | `[54.5 / 39.5 / 59.4]` | `185.5` | `63.9` / `76.6` / `0.0%` | `37.45%` | `55.47%` (`1,589 / 1,802`) |
| `Fisher-Adaptive NMD` (`fisher_adaptive_nmd`) | `50.93 ± 10.80%` | `[54.6 / 38.8 / 59.4]` | `185.2` | `63.6` / `76.4` / `0.0%` | `37.26%` | `53.12%` (`1,626 / 1,957`) |
| `PJ` (`probe_and_jump`) | `50.88 ± 8.54%` | `[54.1 / 41.2 / 57.4]` | **`180.4`** | `68.1` / `67.3` / `0.0%` | **`37.60%`** | `46.88%` (`1,632 / 2,538`) |
| `Isotropic` (`isotropic_metadynamics`) | `37.71 ± 1.56%` | `[39.5 / 37.0 / 36.7]` | `211.0` | `49.8` / `51.2` / `0.0%` | `22.71%` | `30.47%` (`2,210 / 2,543`) |
| `Heavy-Ball` (`event_triggered_heavy_ball`) | `36.59 ± 2.20%` | `[36.4 / 34.5 / 38.9]` | `227.7` | `37.2` / `71.8` / `0.1%` | `23.54%` | `17.97%` (`2,455 / 2,554`) |
| `Tabu` (`explicit_tabu`) | `31.14 ± 0.99%` | `[31.4 / 31.9 / 30.0]` | `227.8` | `34.0` / `56.5` / `0.0%` | `23.00%` | `24.22%` (`2,315 / 2,546`) |
| `ULA` (`ems_ula`) | `25.31 ± 3.84%` | `[25.5 / 29.1 / 21.4]` | `234.2` | `35.7` / `29.8` / `0.0%` | `23.93%` | `17.19%` (`2,432 / 2,553`) |
| `NAG` (`ems_nag`) | `12.68 ± 14.24%` | `[5.8 / 29.1 / 3.2]` | `246.8` | `16.7` / `17.4` / `0.0%` | `24.17%` | `6.25%` (`2,475 / 2,555`) |
| `Restarts` (`ems_restarts`) | `11.64 ± 2.68%` | `[10.9 / 14.6 / 9.4]` | `241.9` | `10.6` / `25.4` / `0.0%` | `37.01%` | `18.75%` (`2,435 / 2,552`) |
| `GD` (`ems_gd`) | `2.78 ± 0.98%` | `[3.7 / 2.9 / 1.8]` | `252.5` | `0.0` / `11.1` / `0.0%` | `21.68%` | `2.34%` (`2,528 / 2,555`) |

**Root-Clustered Paired Contrasts (`n = 1,536` independent roots, $R = 100{,}000$ stratified bootstrap replicates, Bonferroni family CIs `1 - α/m`):**
- **$H_2$ (`PJ` vs. all 5 frozen baselines, `learned_eqm`, $m=6$):** `+41.42 pp` vs. `GD`, `+33.78 pp` vs. `NAG`, `+33.14 pp` vs. `Restarts`, `+23.29 pp` vs. `ULA`, **`+8.76 pp`** vs. `Heavy-Ball` (all `p_H = 6e-5`, positive `3/3` seeds).
- **$S_3$ (`NMD` vs. all 7 comparators, `learned_eqm`, $m=9$):** **`+2.55 pp`** (`Bonf. [+1.61, +3.50]`, `p_sign = 8.0e-17`) vs. identical-selector `LPJ`, **`+2.90 pp`** (`Bonf. [+1.55, +4.25]`, `p_sign = 4.0e-12`) vs. `PJ`, **`+11.65 pp`** vs. `Heavy-Ball`, **`+44.31 pp`** vs. `GD` (`7/7` supported in pooled analysis, `p_H = 9e-5`).
- **Haar $O(16)$ Representation Audit (`192` scenes × `4` random orthogonal draws = `768` trials, `160` roots; `GD`, `PJ`, `Adaptive NMD` directly audited):** `learned_eqm` `PJ − GD = +35.39 pp` (`Bonf. [+30.55, +40.16]`, `p_H = 2e-5`), `PJ Haar vs. Q=I = +1.02 pp` (`95% [-3.83, +5.86]`, `90% [-3.05, +5.08]`, `p_H = 0.692` — no statistically significant degradation detected; formal `±3 pp` equivalence not established; `NMD` was not directly audited under Haar).

![Root-clustered OOD contrast forest plots for H2 and S3](results/figures/fig6_h2_contrasts.png)

---

## Counterfactual 8-Branch Crucial Cloning

Cloning Viability Gate passed on both energies (`analytic`: `99.5%` origin quench convergence, `512` return-eligible forks, `0.0%` null false crossings; `learned_eqm`: **`100.0%`** origin convergence, **`1,536` return-eligible forks across `1,004` independent roots**, `0.0%` null false crossings):

| Counterfactual Branch (`return_eligible` ONLY) | Learned EqM Solve (`1,536`) | Learned EqM Origin Return | Analytic Solve (`512`) | Analytic Origin Return |
| :--- | :---: | :---: | :---: | :---: |
| `erase` (delete memory at crossing) | `8.07%` | `16.73%` | **`13.87%`** | `16.99%` |
| `keep` (exponential decay) | `8.59%` | **`5.73%`** | `10.74%` | `18.75%` |
| `constant` (no decay) | `8.66%` | `6.18%` | `11.13%` | `19.73%` |
| `sham` (rotated around crossing $z_c$) | `6.71%` | `13.67%` | `11.91%` | `18.55%` |
| `sham_local` (fixed center, rotated ridge) | **`8.98%`** | `11.52%` | `12.70%` | `18.55%` |
| `tabu` (explicit centroid repulsion) | `7.81%` | **`5.60%`** | `12.30%` | `17.58%` |
| `adaptive` (Theorem 5 directional sign gate) | `8.66%` | `6.12%` | `10.55%` | `16.60%` |
| `fisher_adaptive` (Proposition 2 soft gate) | **`8.98%`** | `5.86%` | `13.28%` | **`16.21%`** |

- **Origin-basin return suppression (`learned_eqm`, `1,004` roots, $R=100\text{k}$):** `keep − erase = -10.84 pp` (`Bonf. [-13.73, -7.98]`, `p_H = 6e-5`, `p_sign = 2.8e-26`); `keep − sham = -7.75 pp` (`p_sign = 7.7e-16`); `keep − sham_local = -5.38 pp` (`p_sign = 8.0e-10`).
- **Post-crossing solve rate (`learned_eqm`, `1,004` roots):** **`S1_keep_vs_sham = +2.24 pp`** (`Bonf. [+0.10, +4.38]`, **`p_H = 0.040`**, `p_sign = 0.0026`, **supported**); `H1_keep_vs_erase = +0.81 pp` (`90% CI [-0.46, +2.09]` within `±3 pp` equivalence; on solvable `u_trap_rotated` forks `n=243`, `erase = 51.0%` vs. `keep = 53.5%`, `adaptive = 54.7%`, `fisher_adaptive = 56.8%`, `sham = 42.4%`).
- **Analytic narrow-corridor interference (`512` roots):** `H1_keep_vs_erase = -3.12 pp` (`Bonf. [-5.86, -0.39]`, `p_H = 0.026`); `H3_fisher_vs_keep = +2.54 pp` (`95% CI [+0.20, +4.88]`, `p_sign = 0.047`, exploratory — does not survive multiplicity correction at `p_H = 0.224`).

![8-branch Crucial Cloning post-crossing solve rate, origin-basin return suppression, and contrast forest plots](results/figures/fig5_crucial_cloning.png)

---

## Systems Engineering & External Verification

- **FP32 Double-Backward Optimization (`37.0×` speedup):** Exact 5D relative-value attention factoring in [`energy_transformer.py`](src/neural_metadynamics/model/energy_transformer.py), single `encode_scene()` obstacle K/V caching, and whole-step `micro_graph` + `update_graph` CUDA Graphs accelerate `dev` EqM+EMS training from `922.4 ms/step` to `24.9 ms/step` on an RTX 5050 Laptop GPU (`0.57 GB` VRAM) and sustain `7.50 steps/s` at `B = 256` on Colab A100 80GB (`paper`).
- **Zero-Dependency C++20 + OpenMP Engine ([`native/nmd_native.cpp`](native/nmd_native.cpp)):** Exact FP64 continuous capsule/wall/4×4-AABB collision checking, multi-modal RRT-Connect synthesis (`100%` verified negatives), and stratified root-clustered bootstrapping (`ABI 0x20000`).
- **External Geometry Verification (`OGBench PointMaze`):** Exact C++20 4×4 wall-box verification passed `100.0%` (`32/32` A* problems each) on `pointmaze-medium-stitch-v0` (`38` boxes), `pointmaze-large-stitch-v0` (`61` boxes), and `pointmaze-giant-stitch-v0` (`109` boxes). Live MuJoCo rollouts (`ogbench_installed: false`), `S4` shuffled geometry, `S5` CMA-ES plasticity, and `S7` 6-DOF planar arm scaling are explicitly deferred (zero claims made; see [`paper/CLAIM_AUDIT.md`](paper/CLAIM_AUDIT.md)).

---

## Quickstart

### Option A — Reproducible Google Colab Pipeline (`dev` & `paper`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iancuuandrei/hill-or-jump/blob/main/notebooks/colab_autopilot.ipynb) — [`notebooks/colab_autopilot.ipynb`](notebooks/colab_autopilot.ipynb) executes the full resumable 7-stage pipeline on L4 / A100 / H100 with Drive checkpointing and atomic Stage 6 shards.

### Option B — Local Verification, Lean 4 Build & Figure Regeneration

```bash
# 1. Install package & compile the C++20 + OpenMP native engine
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python native/build_native.py --force

# 2. Static checks & full automated test suite (CPU-safe)
hoj doctor
ruff check src tests native paper
mypy src
CUDA_VISIBLE_DEVICES="" pytest -v

# 3. Verify all 34 machine-checked Lean 4 theorems (requires elan/lake)
cd lean && lake exe cache get && lake build && cd ..

# 4. Regenerate all 6 publication PDF/PNG figures from archived results/paper_summary.json
python paper/generate_figures.py --summary results/paper_summary.json --out-dir results/figures

# 5. Run the YAML-driven 7-stage pipeline (smoke | dev | paper)
hoj pipeline --config configs/smoke.yaml --out-dir results/smoke
```

---

## Documentation Map

| Artifact / Document | Scope |
| :--- | :--- |
| [`paper/main.pdf`](paper/main.pdf) · [`paper/main.tex`](paper/main.tex) | Complete arXiv `cs.LG` preprint, BibTeX ([`references.bib`](paper/references.bib)), and arXiv source bundle ([`arxiv_source.tar.gz`](paper/arxiv_source.tar.gz)) |
| [`paper/CLAIM_AUDIT.md`](paper/CLAIM_AUDIT.md) | Locked post-execution epistemic audit (Categories A–E), automated gate disclosures, and full $R=100\text{k}$ Result Ledger |
| [`paper/REVISION_REPORT.md`](paper/REVISION_REPORT.md) | Pre-arXiv statistical, scientific, and editorial audit resolution log (Items 1.1–1.7, 2.1–2.4, 3–6) |
| [`docs/MATHEMATICAL_MODEL.md`](docs/MATHEMATICAL_MODEL.md) | Complete analytical proofs of Theorems 1–5 and Propositions 1–2 with Lean 4 certificate mapping |
| [`docs/RELATED_WORK.md`](docs/RELATED_WORK.md) | Positioning against 2025–2026 literature (`EqM`, `CEqM`, `EMS`, `PaD`, `SHAPE`, `MAPF`, `MetaDiff`, `MetaDNS`, `METALICA`, `CRAM`) |
| [`docs/ARCHITECTURE_SPEC.md`](docs/ARCHITECTURE_SPEC.md) | Network tensor contracts, factored 5D attention, CUDA Graph layout, and C++20 ABI specification |
| [`docs/DATA_AND_EVAL_CONTRACT.md`](docs/DATA_AND_EVAL_CONTRACT.md) | Split separation, `Geometric Twins` invariants, oracle-work ledger, and cloning certification rules |
| [`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md) | Full `smoke` / `dev` / `paper` protocol and statistical power design |
| [`results/README.md`](results/README.md) | SHA-256 integrity manifest for archived [`paper_summary.json`](results/paper_summary.json), [`revision_cpu_audit.json`](results/revision_cpu_audit.json), and all 6 publication figures |

---

## Citation

```bibtex
@misc{iancu2026hill_or_jump,
  author = {Iancu, Andrei-Anton},
  title  = {Hill-or-Jump: Separating Nonlocal Barrier Crossing from Persistent Landscape Reshaping in Learned-Energy Planning},
  year   = {2026},
  note   = {Preprint, Lean 4 proofs, and reproducible benchmark suite at \url{https://github.com/iancuuandrei/hill-or-jump}}
}
```

## Disclosure of AI Assistance

Large language models and agentic coding assistants (**Gemini 4 Neon**, **Claude Opus 5.6**, and **GPT-6.3-Astra**) were used extensively throughout this project under the author's direct supervision across mathematical proof checking and Lean 4 formalization, adversarial code and literature auditing, C++20/CUDA-Graph optimization, test engineering, and manuscript drafting. The author directed all research decisions, audited every proof, test, and archived result, and takes full responsibility for the accuracy and integrity of the repository and paper.

## License

MIT License — see [`LICENSE`](LICENSE).
