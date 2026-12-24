# Archived Results & Figures

All publication figures in `results/figures/` are regenerated strictly from archived JSON logs via:

```bash
python paper/generate_figures.py
```

- `smoke_summary.json`: End-to-end RTX 5050 CUDA smoke verification (EqM EnergyTransformer training, 9-arm matched oracle-work benchmark on learned and analytic energies, and Crucial Cloning Test on `nested_s_corridor`).
- `figures/fig1_nonlocal_barrier_phase.{pdf,png}`: Exact Theorem 1.1 & Corollary 1.2 nonlocal escape phase diagram.
- `figures/fig2_smoke_benchmark.{pdf,png}`: 9-arm matched-work solve rate comparison from `smoke_summary.json`.
