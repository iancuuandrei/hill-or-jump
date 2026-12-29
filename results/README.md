# Archived Confirmatory Results & Publication Figures

All six publication figures in `results/figures/` (and vectorized copies in `paper/figures/`) are regenerated deterministically from the archived confirmatory summary JSON via:

```bash
python paper/generate_figures.py --summary results/paper_summary.json --out-dir results/figures
```

## Archived Artifacts

| File | Description | Integrity (SHA-256) |
| :--- | :--- | :--- |
| [`paper_summary.json`](paper_summary.json) | Complete 7-stage locked `configs/paper.yaml` confirmatory run (`status: COMPLETED`, `3` energy seeds `{11, 23, 47}`, `20,000` updates/seed, `2,048` OOD test scenes / `1,536` independent roots, `128`-scene calibrated wall-clock Budget B, `192 × 4` Haar $O(16)$ audit, `512` analytic + `1,536` learned-EqM return-eligible 8-branch Crucial Cloning forks across `1,004` roots, and `OGBench PointMaze` exact-box verification). Canonical config SHA-256: `cd81fdc5574cc4abfd916927010c356c38140236e0fe7d24029b680d5eaf2751`, Git commit: `bb93da23510df7fe2d4ba510dc34348e1007c7b5`. | `7fb943acc8006a43dae4bb8a98dbe5eb65c8202289397be5a5bf02c0065db929` |
| [`revision_cpu_audit.json`](revision_cpu_audit.json) | CPU-only pre-arXiv statistical verification over raw saved Stage 5 and Stage 6 shards (`5.2 s` runtime): $R = 100{,}000$ stratified root-clustered bootstrap CIs and step-down Holm p-values for all Stage 5 (pooled + per-seed + analytic), Haar $O(16)$ (`95%` + `90%` CIs), and Stage 6 (solve + return + `90%` equivalence CIs); exact `analytic` `PJ vs. Restarts` root-delta decomposition + Wilcoxon signed-rank test; and full Budget B per-arm latency quantiles (`mean`, `median`, `P95`, `max`, `fail_median`, `% > 2,537 ms`). | `05e2a842d38f8c60fc0a96b0727d38f9b27e21fcce165b0aa06c0cc62fdd947a` |
| [`smoke_summary.json`](smoke_summary.json) | End-to-end local CUDA smoke verification baseline (`configs/smoke.yaml`). | — |

## Publication Figures (`results/figures/` & `paper/figures/`)

- `fig1_nonlocal_barrier_phase.{pdf,png}` — Exact 3-jet-identical barrier family $E_b(u)$, spurious interior minimum vs. monotone escape ($\alpha = 1.5$), and exact Theorem 1 / Corollary 1 Golden-Ratio phase boundary $\rho_c(\alpha)$.
- `fig2_smoke_benchmark.{pdf,png}` — 13-arm matched oracle-work (`256` calls) verified OOD solve rates comparing 3-seed learned `EqM` (`mean ± SD`) against the compact-support `analytic` control across `2,048` OOD test scenes.
- `fig3_training_curves.{pdf,png}` — Multi-seed (`{11, 23, 47}`) `EnergyTransformer` loss decomposition (EqM, InfoNCE contrastive, margin) and validation energy separation (`100.0%` verified-negative ranking accuracy).
- `fig4_anytime_and_families.{pdf,png}` — Outcome-independent $2 \times 2$ anytime solve-rate curves (`32–256` oracle calls) and per-family OOD solve-rate heatmaps (`geometric_twins`, `nested_s_corridor`, `u_trap_rotated`) for both `analytic` and `learned_eqm`.
- `fig5_crucial_cloning.{pdf,png}` — Counterfactual 8-branch Crucial Cloning (`return_eligible` forks ONLY: `n = 512` analytic, `n = 1,536` / `1,004` roots `learned_eqm`) showing post-crossing solve rate, origin-basin return rate, and root-clustered 95% & Bonferroni-adjusted simultaneous CI (`Bonf. CI`) forest plots.
- `fig6_h2_contrasts.{pdf,png}` — Root-clustered, family-stratified paired contrast forest plots (`n = 1,536` independent roots) for `H2` (all 5 frozen baselines), `S3` (`neural_metadynamics` vs. all 7 comparators), and exploratory `H3` (`95%` & `Bonf. CI`).

> Large raw per-trial shards, Stage 6 shard JSONs, and FP32/EMA model checkpoints (`results/run_paper/`) are excluded from git (`.gitignore`) and archived externally.
