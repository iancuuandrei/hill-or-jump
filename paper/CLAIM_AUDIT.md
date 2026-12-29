# Claim Audit and Post-Execution Result Ledger

**Manuscript:** *Hill-or-Jump: Separating Nonlocal Barrier Crossing from Persistent Landscape Reshaping in Learned-Energy Planning*  
**Status:** **LOCKED POST-EXECUTION AUDIT** (29 December 2026)  
**Confirmatory Run Provenance:**
- **Config (`configs/paper.yaml`) SHA-256:** `cd81fdc5574cc4abfd916927010c356c38140236e0fe7d24029b680d5eaf2751`
- **Pipeline Git Commit SHA:** `bb93da23510df7fe2d4ba510dc34348e1007c7b5`
- **Summary Artifact (`results/paper_summary.json`) SHA-256:** `7fb943acc8006a43dae4bb8a98dbe5eb65c8202289397be5a5bf02c0065db929`
- **Status:** `COMPLETED` (`3` energy seeds `{11, 23, 47}`, `20,000` updates/seed, `218,228` train / `11,560` val / `510` val-OOD / `2,048` test-OOD scenes = `1,536` independent roots; `100%` verified negatives).

---

## Epistemic Classification Taxonomy

Every mathematical, causal, empirical, and benchmark claim in the manuscript and repository is classified into five strict epistemic categories:
- **(A) Mathematically established (`[PROVED]`):** Rigorously derived from explicit assumptions and verified either by Lean 4 machine-checked proofs (`lean/HillOrJump/`, `34` theorems, `0 sorry`, standard axioms only) and/or FP64 numerical certificates (`tests/test_theory.py`).
- **(B) Directly supported by confirmatory experiments (`[SUPPORTED]`):** Observed in the locked `configs/paper.yaml` confirmatory protocol with Holm-adjusted CIs excluding zero across independent scene roots.
- **(C) Supported with explicit qualification (`[QUALIFIED]`):** Empirically supported, subject to explicitly disclosed scope boundaries, automated gate flags, or exploratory subgroup interpretations.
- **(D) Mechanistic hypothesis / exploratory (`[MECHANISTIC]`):** Supported by theory and auxiliary telemetry (e.g., return-to-origin suppression, family decomposition), without standalone confirmation of the original primary solve-rate threshold.
- **(E) Out-of-scope / forbidden overclaim (`[OUT-OF-SCOPE]`):** Claims explicitly prohibited across manuscript, figures, and repository documentation.

---

## A. Pre-Registration Evidence (Known Before Lock)

| Prior result | Consequence for design |
|---|---|
| Pilot: selector + deposit trailed selector + jump by `12.30 pp [10.35, 14.26]`; `27.54 pp` on narrowed passages | Prior favoured jumps over persistent bias; motivated separating H1 and H2 |
| Pilot: fixed diagonal kick reached `99.32%` | Revealed an axis shortcut; legacy benchmark retired and replaced by `Geometric Twins` + Haar $O(D)$ audit |
| FocusedSAT: current vs. random false clause, `+1.08 pp [-0.08, 2.28]` at equal CPU; `+2.58 pp [1.03, 4.11]` at equal moves | Selectivity unresolved at equal CPU; kept strictly as secondary diagnostic |
| FocusedSAT: evolved controller `0.97 pp` below fixed rule `[-1.86, -0.08]` (uncorrected) | Prior against evolved plasticity; CMA-ES / GP kept secondary (`S5`, not run in locked `paper` pipeline) |

---

## B. Mathematical Claims — Category (A) `[PROVED]`

| ID | Claim | Formalization & Verification | Exact Scope |
|---|---|---|---|
| **M1** | Exact escape width ratio $\sigma / b > \rho_c(\alpha) = [2(1 + D_\alpha)]^{-1/2}$ ($D_\alpha = -W_{-1}(-1/(e\alpha))$, $\rho_c(1.5) = 0.3959761556$) and Golden-Ratio minimum-height hill ($\sigma/b = (\sqrt{2}\varphi)^{-1} \approx 0.4370$, height ratio $e^\varphi/\varphi^3 \approx 1.1905$) | Lean 4 [`EscapeThreshold.lean`](../lean/HillOrJump/EscapeThreshold.lean) (`11` theorems, `0 sorry`) + FP64 | 1D barrier family $E_b(u) = \frac{\kappa}{2}u^2 e^{-u^2/b^2}$, single Gaussian hill, exact gradient flow. `0.396` is specific to $\alpha = 1.5$. |
| **M2** | No finite one-shot local rule choosing a $C^1$ bias from the 3-jet at $u=0$ uniformly escapes all $E_b$; minimax local impulse rate $\min(1, n/d)$ | Lean 4 [`EscapeThreshold.lean`](../lean/HillOrJump/EscapeThreshold.lean) & [`AnisotropicHill.lean`](../lean/HillOrJump/AnisotropicHill.lean) + FP64 | Energy-descending dynamics from a single local intervention; excludes repeated deposits, noise, momentum, or nonlocal probes. |
| **M3** | Pure rank-$r$ anisotropic hill obeys $n_-(H - aLL^\top) = n_-(I_r - aL^\top H^{-1}L) \le r$ with zero transverse force; localized ridge requires $a < \sigma_\perp^2 \lambda_{\min}(H)$; valley reduction (Thm 1.5) & narrow-passage window $\rho_c(\alpha) b < \sigma \le \sigma_{\max}$ (Thm 2) | Lean 4 [`AnisotropicHill.lean`](../lean/HillOrJump/AnisotropicHill.lean) (`7` theorems) & [`PersistenceAndEqM.lean`](../lean/HillOrJump/PersistenceAndEqM.lean) (`9` theorems) + analytic/FP64 | Continuum ODE/SDE & IFT parts (Thm 1.5, Prop 1.6, Thm 2(i)/(iv)) verified analytically + FP64, not claimed as Lean-formalized. |
| **M4** | Adaptive Forgetting Dominance (Thm 2.5): directional sign gate $\lambda^* = \mathbf{1}[\langle f_j, \hat{t}\rangle \ge 0]$ pathwise dominates every retention schedule along a 1D monotone route coordinate and succeeds where every constant/exponential schedule fails; Fisher information identity $I(\lambda) = \beta^2 \mathrm{Var}_{p_\lambda}[B] \ge 0$ (Prop 4.6) | Lean 4 [`AdaptiveForgetting.lean`](../lean/HillOrJump/AdaptiveForgetting.lean) (`7` theorems) & [`PersistenceAndEqM.lean`](../lean/HillOrJump/PersistenceAndEqM.lean) + FP64 | 1D monotone route coordinate with shared noise and known forward tangent $\hat{t}$; finite probe Boltzmann support for Prop 4.6. |
| **M5** | SE(2) equivariance of canonical trajectory-obstacle features & EqM noise-centering condition $\bar{m}(gx) = g\bar{m}(x)$; non-integrability of multi-modal unconstrained EqM (recapping EqM & CEqM `arXiv:2611.36846`); contrastive margin bound | Lean 4 [`PersistenceAndEqM.lean`](../lean/HillOrJump/PersistenceAndEqM.lean) + analytic/FP64 | Does not exclude scene-derived start–goal shortcuts (audited separately via Haar $O(D)$ rotations). |

---

## C. Qualification Gates & Integrity Controls (Stage 3 & Stage 6)

| Gate / Control | Criterion | Confirmatory Result | Verdict & Qualification |
|---|---|---|---|
| **G1 (A/A Determinism)** | Identical A/A clone hashes & `0%` false crossings on strictly convex quadratic | `0.0%` false crossings (`analytic` `0/10`, `learned_eqm` `0/8` null-intervention check); exact C++20/PyTorch determinism verified in CI | **PASS** `(B)` |
| **G2 (Search Failures $\ge 70\%$)** | $\ge 70\%$ of GD failures on `val_ood` (`72` scenes) have a strictly lower-energy valid reference (both raw & quenched) | **All 3 seeds PASS:** s11 `76.8%` (`53/69`), s23 `74.6%` (`53/71`), s47 `80.3%` (`57/71`); quenched identical (`76.8% / 74.6% / 80.3%`) | **PASS (3/3 seeds)** `(B)` |
| **G3 (Constant vs. Random Kick)** | Constant-kick solve rate $\le$ random-kick $+ 2\text{ pp}$ on `val_ood` (`72` scenes) | Constant `19.44%` (`14/72`) vs. random `12.50%` (`9/72`), diff `+6.94 pp` (`5` scenes) | **FLAGGED (`False`)** — Disclosed transparently; ruled out as axis-artifact explanation by Haar $O(16)$ audit (`+35.39 pp`, $p_H = 0.0002$, zero loss vs. $Q=I$) `(C)` |
| **G4 (NN-Retrieval vs. GD)** | `NN-Retrieval` $\le$ `GD val_ood` $- 10\text{ pp}$ | `NN-Retrieval = 1.39%` (`1/72`), `GD val_ood = 4.17%` (`3/72`), gap `+2.78 pp` | **FLAGGED (`False`)** — Pure floor effect: `NN-Retrieval` memorization is near zero (`1.39%`, `52.5 pp` below `NMD`), but `GD` itself barely solves `val_ood` (`4.17%`), making a `10 pp` gap below `GD` arithmetically impossible `(C)` |
| **Random-Init Null Control** | Unlearned random-weight `EnergyTransformer` `probe_and_jump − GD` $\le 10\text{ pp}$ (`18` scenes) | `PJ = 11.11%` (`2/18`) vs. `GD = 0.00%` (`0/18`), diff `+11.11 pp` (`1` scene over `10%` cutoff) | **FLAGGED (`False`)** — Disclosed transparently; random-init probing solves only `11.1%` vs. `50.9%–53.8%` on trained EqM (`+40–43 pp` higher) `(C)` |
| **Cloning Viability Gate** | `origin_conv >= 95%`, `return_eligible > 0`, `0 < erase_solve < 1`, `null_false == 0` | `analytic`: `99.5%`, `512` forks, `erase = 13.87%`, `0.0%` false. `learned_eqm`: `100.0%`, `1,536` forks (`1,004` roots), `erase = 8.07%`, `0.0%` false | **PASS (both energies)** `(B)` |

---

## D. Automated Decision Table Application (Post-Execution)

Evaluating the preregistered Section E decision matrix honestly against the locked `paper_summary.json`:

1. **Primary `H2` (Nonlocal Barrier Probing):** Across `2,048` OOD test scenes (`1,536` independent roots, `3` seeds = `6,144` trials/arm), `probe_and_jump` beats **all 5 frozen baselines** individually (`5/5`, $p_H = 0.0006$, positive on `3/3` seeds, worst margin `+8.76 pp` vs. `event_triggered_heavy_ball`, up to `+41.42 pp` vs. `ems_gd`) and retains `+35.39 pp` ($p_H = 0.0002$) under Haar $O(16)$ orthogonal rotations. Because the automated `gates_passed` bit aggregates `G3` and `RandInit`, the strict machine boolean `verdict_summary.H2_nonlocal_probing.learned_eqm.supported` evaluates to `false` despite `all_five_baselines_supported = true` and `all_seeds_positive = true`; we therefore report `H2` in Category **(C) Supported with explicit gate qualification** (never concealing the `G3`/`RandInit` flags).
2. **Primary `H1` (Single-Fork Post-Crossing Solve Rate, `Keep − Erase`):** On `learned_eqm` (`1,536` return-eligible forks, `1,004` independent roots), `H1_keep_vs_erase = +0.81 pp` (`95% CI [-0.75, +2.34]`, `90% CI [-0.46, +2.08]` $\subset [-3, +3]\text{ pp}$). Under the preregistered criterion (`≥ 5 pp`, Holm CI $> 0$, positive in `3/3` seeds), **H1 is NOT confirmed** (and satisfies the preregistered `±3 pp` equivalence criterion on pooled post-crossing solve rate). On smooth `analytic` landscapes (`512` roots), `keep` *decreases* post-crossing solve rate by `-3.12 pp` (`Holm [-5.86, -0.39]`, $p_H = 0.0290$), empirically confirming Theorem 2(v)'s narrow-corridor interference trade-off.
3. **Why End-to-End `S3` Succeeds and What Persistent Memory Actually Does (`S1`, `S3`, `S6`, and Return-to-Origin Suppression):**
   - **End-to-end (`S3`, Stage 5, `1,536` roots, `3` seeds):** `neural_metadynamics` (`53.84%`, #1 on `3/3` seeds) beats **all 7 comparators** (`all_comparators_supported = true`, $p_H = 0.0009$), including `+2.90 pp` (`Holm [+1.51, +4.28]`, $p_{\mathrm{sign}} = 4.03 \times 10^{-12}$) over `probe_and_jump` and `+2.55 pp` (`Holm [+1.62, +3.55]`, $p_{\mathrm{sign}} = 7.97 \times 10^{-17}$) over `learned_probe_and_jump` (identical `BarrierGeometryNet` probe selector, differing solely in retaining persistent anisotropic ridges across repeated interventions).
   - **Matched real wall-clock (`S6`, Budget B, `2,063.6 ms`, `128` OOD scenes):** `neural_metadynamics` reaches **`59.38%`** (`1,698 ms` mean wall time) vs. `54.69%` (`learned_probe_and_jump`), `46.88%` (`probe_and_jump`), and `18.75%` (`ems_restarts`, best frozen baseline — `+40.6 pp` in `30%` less wall time).
   - **Location specificity (`S1`, Stage 6, `1,004` roots):** `keep` beats spatially rotated `sham` on post-crossing solve rate (**`+2.24 pp`**, `Holm [+0.10, +4.38]`, $p_H = 0.0396$, $p_{\mathrm{sign}} = 0.0026$; `+2.98 pp`, $p_H = 0.0012$ across all `1,145` crossed roots).
   - **Direct mechanism — Origin-basin return suppression (`1,004` roots):** Persistent localized memory cuts origin-basin revisits on `learned_eqm` by **`-10.84 pp`** (`keep` `5.73%` vs. `erase` `16.73%`, `Holm [-13.68, -8.05]`, $p_H = 0.0006$, $p_{\mathrm{sign}} = 2.78 \times 10^{-26}$), beating both spatially rotated `sham` (`-7.75 pp`, $p_{\mathrm{sign}} = 7.68 \times 10^{-16}$) and same-center direction-rotated `sham_local` (`-5.38 pp`, $p_{\mathrm{sign}} = 8.02 \times 10^{-10}$).
   - **Why pooled `H1` solve rate is attenuated:** `67.0%` (`1,029/1,536`) of `learned_eqm` return-eligible forks occur on `nested_s_corridor`, where `0.00%` of post-crossing branches reach the final goal within `192` calls (even as `keep` cuts origin returns from `17.88%` to `6.12%`). On the solvable post-crossing family `u_trap_rotated` (`n = 243`, exploratory), `erase = 51.03%`, `keep = 53.50%`, `adaptive = 54.73%`, `fisher_adaptive = 56.79%`, vs. `sham = 42.39%`.
   - **Exploratory `H3` (Adaptive Forgetting):** Not established on pooled `learned_eqm` (`adaptive − heuristic = +0.43 pp`, $p_H = 0.502$; cloning `fisher − keep = +0.51 pp`, $p_H = 1.0$, with `gate_closed_fraction = 0.37%`), while on smooth `analytic` cloning `fisher_adaptive` repairs `keep`'s `-3.12 pp` interference by `+2.54 pp` (`95% CI [+0.39, +4.88]`, $p_{\mathrm{sign}} = 0.0470$, $p_H = 0.2214$, exploratory).
4. **Deferred Secondary Tracks (`S4`, `S5`, `S7`):** Shuffled-geometry ablation (`S4`), CMA-ES evolved plasticity (`S5`, `evolution: null` in locked `paper` run), and `32×2` / 6-DOF planar arm scaling (`S7`) plus live MuJoCo `OGBench` rollouts (`ogbench_installed: false`, offline exact-box verification only) were not executed in the confirmatory run and are explicitly marked **Not Executed / Future Work** (zero claims made).

---

## E. Forbidden Wording — Category (E) `[OUT-OF-SCOPE]`

| Do not write | Write instead | Tag |
|---|---|---|
| "Local information is strictly insufficient" | "No one-shot second-order rule is uniformly sufficient on $E_b$" | `[OUT-OF-SCOPE]` |
| "First to reshape energy at inference" | Scoped causal-decomposition contribution (separating nonlocal crossing from post-crossing retention) | `[OUT-OF-SCOPE]` |
| "SHAPE uses only local information and no memory" | "SHAPE uses local-oracle probes, memory shaping, and event triggers; our `event_triggered_heavy_ball` baseline implements damped heavy-ball dynamics with orthogonal kicks only" | `[OUT-OF-SCOPE]` |
| "Outperforms motion planners", "real-time", "robot-ready" | Omit completely | `[OUT-OF-SCOPE]` |
| "Reconstructs free energy" | "Metadynamics-inspired repulsive bias" | `[OUT-OF-SCOPE]` |
| "H1 confirmed" / "Persistent memory beats erase on single-fork solve rate" | "H1 is not established on pooled post-crossing solve rate (`+0.81 pp`, 90% CI `[-0.46, +2.08]` within `±3 pp` equivalence), while persistent memory suppresses origin-basin return by `-10.84 pp` ($p_{\mathrm{sign}} = 2.8\times 10^{-26}$), beats sham (`+2.24 pp`, $p_H = 0.0396$), and improves multi-intervention end-to-end OOD solve rate (`S3`: `+2.55 pp` over `learned_probe_and_jump`, $p_H = 0.0009$)" | `[OUT-OF-SCOPE]` |
| "Checksums guarantee no leakage" | "SHA-256 hashes verify artifact integrity; chronological/root splits document separation" | `[OUT-OF-SCOPE]` |
| "All gates passed" | "Gate G2 passed on all 3 seeds (`74.6%–80.3%`) and Cloning Viability passed on both energies; automated `G3`, `G4`, and `RandInit` flags are reported transparently alongside the Haar $O(16)$ invariance audit" | `[OUT-OF-SCOPE]` |

---

## H. Locked Post-Execution Result Ledger (`results/paper_summary.json`)

*Artifact SHA-256 for all entries below: `7fb943acc8006a43dae4bb8a98dbe5eb65c8202289397be5a5bf02c0065db929` (except return-to-origin contrasts & 90% equivalence CI computed directly over `stage6_shards/clone_learned_eqm_s*.json` using the exact same `evaluate_paired_contrasts` engine & `scene_group_id` stratification).*

| ID | Contrast / Estimand | Estimate | 95% CI (Holm CI) | $p_H$ ($p_{\mathrm{sign}}$) | Unit ($n$ / seeds) | Verdict & Category |
|---|---|---:|---|---|---:|---|
| **H2-GD** | `probe_and_jump − ems_gd` (`learned_eqm`) | `+41.42 pp` | `[+40.48, +42.37]` (`[+40.16, +42.70]`) | `0.0006` (`1.25e-293`) | `1,536` roots / `3`s | Supported `(C)` (G3/RandInit flagged) |
| **H2-NAG** | `probe_and_jump − ems_nag` (`learned_eqm`) | `+33.78 pp` | `[+32.78, +34.78]` (`[+32.41, +35.15]`) | `0.0006` (`4.20e-272`) | `1,536` roots / `3`s | Supported `(C)` |
| **H2-Rst** | `probe_and_jump − ems_restarts` (`learned_eqm`) | `+33.14 pp` | `[+32.02, +34.26]` (`[+31.62, +34.65]`) | `0.0006` (`4.27e-236`) | `1,536` roots / `3`s | Supported `(C)` |
| **H2-ULA** | `probe_and_jump − ems_ula` (`learned_eqm`) | `+23.29 pp` | `[+22.15, +24.44]` (`[+21.73, +24.85]`) | `0.0006` (`2.14e-185`) | `1,536` roots / `3`s | Supported `(C)` |
| **H2-HB** | `probe_and_jump − heavy_ball` (`learned_eqm`) | `+8.76 pp` | `[+7.63, +9.91]` (`[+7.20, +10.36]`) | `0.0006` (`4.09e-44`) | `1,536` roots / `3`s | Supported `(C)` (worst of 5 frozen) |
| **H2-Ana** | `probe_and_jump − worst frozen` (`analytic`, `ems_restarts`) | `+4.13 pp` | `[+1.92, +6.35]` (`[+1.12, +7.14]`) | `0.0006` (`0.495`) | `1,536` roots / `1` | Supported `(C)` (`+16.4–18.8 pp` vs. other 4) |
| **S3-LPJ** | `neural_metadynamics − learned_probe_and_jump` (`learned_eqm`) | **`+2.55 pp`** | `[+1.90, +3.23]` (`[+1.62, +3.55]`) | **`0.0009`** (`7.97e-17`) | `1,536` roots / `3`s | **Supported `(B)`** (3/3 seeds positive) |
| **S3-PJ** | `neural_metadynamics − probe_and_jump` (`learned_eqm`) | **`+2.90 pp`** | `[+1.93, +3.83]` (`[+1.51, +4.28]`) | **`0.0009`** (`4.03e-12`) | `1,536` roots / `3`s | **Supported `(B)`** (3/3 seeds positive) |
| **S3-HB** | `neural_metadynamics − heavy_ball` (`learned_eqm`) | **`+11.65 pp`** | `[+10.59, +12.72]` (`[+10.12, +13.16]`) | **`0.0009`** (`1.44e-67`) | `1,536` roots / `3`s | **Supported `(B)`** (`7/7` comparators) |
| **S3-GD** | `neural_metadynamics − ems_gd` (`learned_eqm`) | **`+44.31 pp`** | `[+43.37, +45.27]` (`[+43.00, +45.62]`) | **`0.0009`** (`7.65e-298`) | `1,536` roots / `3`s | **Supported `(B)`** |
| **S6-Wall** | Budget B (`2,063.6 ms`, `learned_eqm`): `NMD` vs. `LPJ` / `PJ` / `ems_restarts` / `ems_gd` | `59.4%` vs. `54.7%` / `46.9%` / `18.8%` / `2.3%` | Mean wall: `1,698 ms` vs. `2,435–2,528 ms` | Descriptive (`128` OOD scenes) | `128` scenes / `1`s | **Supported `(B)`** (real wall-clock speedup) |
| **Haar-Lrn** | Haar $O(16)$ `probe_and_jump − ems_gd` (`learned_eqm`) | **`+35.39 pp`** | `[+31.09, +39.53]` (`[+30.55, +40.16]`) | **`0.0002`** (`1.03e-21`) | `160` roots (`192×4`) | **Supported `(B)`** (`vs Q=I: +1.02 pp`, $p_H=0.69$) |
| **Haar-Ana** | Haar $O(16)$ `probe_and_jump − ems_gd` (`analytic`) | **`+18.91 pp`** | `[+16.02, +21.80]` (`[+15.62, +22.27]`) | **`0.0002`** (`1.69e-21`) | `160` roots (`192×4`) | **Supported `(B)`** (`vs Q=I: +0.00 pp`, $p_H=1.00$) |
| **H1-Lrn** | Cloning `keep − erase` solve rate (`learned_eqm`, `return_eligible`) | `+0.81 pp` | `[-0.75, +2.34]` (`[-0.98, +2.57]`; **90% `[-0.46, +2.08]`**) | `0.6127` (`0.410`) | `1,004` roots (`1,536` forks) | **Not confirmed; ±3 pp equivalent `(C)`** |
| **H1-Ana** | Cloning `keep − erase` solve rate (`analytic`, `return_eligible`) | **`-3.12 pp`** | `[-5.47, -0.78]` (`[-5.86, -0.39]`) | **`0.0290`** (`0.0195`) | `512` roots | **Negative (Thm 2(v) interference) `(B)`** |
| **S1-Lrn** | Cloning `keep − sham` solve rate (`learned_eqm`, `return_eligible`) | **`+2.24 pp`** | `[+0.65, +3.88]` (`[+0.10, +4.38]`) | **`0.0396`** (`0.0026`) | `1,004` roots (`1,536` forks) | **Supported `(B)`** (`+2.98 pp`, $p_H=0.0012$ all crossed) |
| **S1b-Lrn** | Cloning `keep − sham_local` solve rate (`learned_eqm`, `return_eligible`) | `-0.80 pp` | `[-2.44, +0.90]` (`[-3.04, +1.49]`) | `1.0000` (`0.451`) | `1,004` roots (`1,536` forks) | Not established on solve rate `(C)` |
| **S2-Lrn** | Cloning `keep − tabu` solve rate (`learned_eqm`, `return_eligible`) | `+1.16 pp` | `[-0.25, +2.61]` (`[-0.71, +3.05]`) | `0.5639` (`0.207`) | `1,004` roots (`1,536` forks) | Not established on single-fork solve `(C)` |
| **Ret-Keep** | Cloning `keep − erase` **return-to-origin** (`learned_eqm`) | **`-10.84 pp`** | `[-12.98, -8.75]` (`[-13.68, -8.05]`) | **`0.0006`** (`2.78e-26`) | `1,004` roots (`1,536` forks) | **Directly supported mechanism `(B)`** (`66%` rel. drop) |
| **Ret-Sham** | Cloning `keep − sham` **return-to-origin** (`learned_eqm`) | **`-7.75 pp`** | `[-9.81, -5.74]` (`[-10.57, -4.91]`) | **`0.0006`** (`7.68e-16`) | `1,004` roots (`1,536` forks) | **Directly supported `(B)`** (location matters) |
| **Ret-Loc** | Cloning `keep − sham_local` **return-to-origin** (`learned_eqm`) | **`-5.38 pp`** | `[-7.24, -3.55]` (`[-7.90, -2.97]`) | **`0.0006`** (`8.02e-10`) | `1,004` roots (`1,536` forks) | **Directly supported `(B)`** (ridge direction matters) |
| **H3-Bench** | `adaptive_nmd − heuristic_anisotropic` (`learned_eqm` / `analytic`) | `+0.43 pp` / `-0.75 pp` | `[-0.31, +1.18]` / `[-1.89, +0.36]` | `0.502` / `0.981` | `1,536` roots | Not established `(C)` |
| **H3-Ana** | Cloning `fisher_adaptive − keep` solve rate (`analytic`, `return_eligible`) | `+2.54 pp` | `[+0.39, +4.88]` (`[-0.59, +5.66]`) | `0.2214` (`0.0470`) | `512` roots | Exploratory repair of Thm 2(v) cost `(D)` |
| **H3-Lrn** | Cloning `fisher_adaptive − keep` solve rate (`learned_eqm`, `return_eligible`) | `+0.51 pp` | `[-0.95, +1.98]` (`[-1.42, +2.46]`) | `1.0000` (`0.457`) | `1,004` roots (`1,536` forks) | Not established (`gate_off = 0.37%`) `(C)` |
| **OGBench** | `pointmaze-{medium,large,giant}-stitch-v0` A* exact-box verification | `100.0%` (`32/32` each) | `38 / 61 / 109` wall boxes, `1.3` mean clearance | — | `96` problems | Offline spec verified; live MuJoCo deferred `(C)` |
| **S4, S5, S7** | Shuffled geometry, CMA-ES plasticity, `32×2` & 6-DOF arm | Not executed | — | — | — | Deferred; zero claims made `(E)` |
