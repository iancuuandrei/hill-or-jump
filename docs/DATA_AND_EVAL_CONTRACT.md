# Data, Compute & Evaluation Contract — `hill-or-jump`

> **Scope:** Fail-closed data split, collision-verification, budget-fairness, and integrity rules governing `hill-or-jump` (design contract frozen prior to confirmatory execution; for the exact implemented `configs/paper.yaml` splits, 8-branch cloning, and post-execution gate outcomes, see [`paper/CLAIM_AUDIT.md`](../paper/CLAIM_AUDIT.md) and [`paper/main.pdf`](../paper/main.pdf)). SHA-256 checksums verify artifact integrity; chronological/root splits document separation.

## 1. Problem and validity
- State: `z ∈ R^(W×2)`, free waypoints, fixed endpoints, linear interpolation. Primary `W = 8`; scaling `W = 32`.
- Valid means exact continuous segment-obstacle clearance > 0 on every segment, endpoints included. Tangency is invalid. Vertex sampling is not a check.
- Every scene is certified solvable offline. Uncertified scenes are discarded before any split, and the discard rate is reported.

## 2. Splits
The scene is the atomic unit. All demonstrations, rotations, reflections, twins and clones of a scene share its split.

| Split | Families | Permitted use |
|---|---|---|
| `train` | T1 convex clutter, T2 gated walls, T3 rotated U-traps, T4 double corridors, T5 two-stage traps | Fit `E_θ`, the geometry network and evolved parameters |
| `val_id` | New scenes, T1–T5 | Early stopping, hyperparameters |
| `val_ood` | V1 S-corridors with at least two traps | Hyperparameters, budget choice, power estimate |
| `test_id` | New scenes, T1–T5 | One final evaluation |
| `test_ood` | O1 nested traps, O2 spirals and bug-traps, O3 asymmetric gates with one exit | One final evaluation, **primary** |
| `test_twin` | O4 geometric twins | One final evaluation, mechanism only |

- No O-family scene, parameter range or thumbnail may be inspected before unlock.
- Twins are generated in pairs with the open side balanced 50/50.

## 3. Leakage controls
1. **Near-duplicates.** Canonicalise translation, rotation, reflection and scale. Reject a scene whose occupancy IoU with any earlier-split scene exceeds 0.90.
2. **Retrieval control.** `NN-Retrieval` returns the trajectory of the nearest training scene.
3. **Normalisation.** All statistics come from `train`.
4. **Demonstrations.** Planner seeds are disjoint across splits. References for validation and test scenes are used only for certification and failure labels.
5. **Scene-blind controller.** The geometry network's interface accepts local quantities and probe returns. Passing scene tokens raises an exception.

## 4. Test lock
1. At preregistration, commit `SHA256(test_seed || salt)`, the generator commit and all configs.
2. Test scenes are not generated until the freeze tag exists.
3. At unlock, reveal seed and salt, generate, and write `manifest.json` last with per-file SHA-256.
4. `--split test` requires a clean git tree, the freeze tag and matching config hashes. Each access is appended to `results/test_access.log`.
5. A post-unlock bug fix requires a public amendment and a rerun of **all** arms. Both results are kept.

## 5. Invariance and shortcut tests

| Test | Pass condition |
|---|---|
| SE(2) invariance of `E_θ` | Relative error ≤ 1e-5 if invariant by construction; otherwise report the distribution |
| Coordinate rotation `z' = Qz` | Success change within ±2 pp (90% CI) for methods claimed coordinate-free |
| Best constant kick vs random kick | Advantage ≤ 2 pp |
| Exact twins, compact-cutoff energy | `E`, `∇E`, `Hv` identical in fp64 on the stated neighbourhood |
| Global-attention twins | Report leakage AUC; no indistinguishability claim |
| A/A clones | Bitwise identical trajectories |
| Keep with `V = 0` vs Erase | Bitwise identical trajectories |

## 6. Energy qualification
- `search_failure`: some reference relaxed under `E_θ` is valid and `E_θ(ref) < E_θ(stuck)`.
- `model_failure`: every other failure.
- Gate: at least 70% of `val_ood` GD failures are search failures.
- Primary results use all scenes. Search-failure subsets are mechanism analyses.

## 7. Compute accounting
`OracleMeter` is the only route to `E_θ`. It records, per episode:
`N_E, N_grad, N_HVP, N_verify, N_controller, sequential_depth, peak_batch`.

- Count samples, not batched calls. Ten probes cost ten evaluations.
- Rejected steps, failed probes, warm starts, Lanczos iterations and all restarts are charged.
- `C = N_E + w_g N_grad + w_h N_HVP + C_controller + C_verify`. Weights are profiled FLOP ratios on the frozen model, fixed before unlock. Raw counts are always published.
- Also report the EMS convention (`K + 1` evaluations for `K` updates).

### Budget A: matched oracle cost (primary)
Evaluate at `{0.25, 0.5, 1, 2} × C*`. Choose `C*` on `val_ood` so the best baseline scores 40–70%, then freeze it.

### Budget B: matched wall-clock
Same machine, precision and compiler settings; synchronised device timing; warm-up excluded; randomised method order. Report batch size 1 and the largest common batch.

### Budget C: cloned continuation
At the first detected crossing, clone waypoints, velocity, optimizer moments, step size, trigger counters, probe cache, best-so-far, counter-based RNG keys and remaining budget.

| Arm | Bias after crossing |
|---|---|
| Keep | Unchanged |
| Erase | `V = 0`; later deposits allowed |
| Sham | Same amplitude and shape, centred at a mismatched location, force RMS matched |
| Tabu | `V = 0`; same basin records used as an explicit exclusion list |

- Crossing generators: NMD deposit and Probe-and-Jump. For the latter, Keep deposits on the abandoned basin.
- A basin is the endpoint of frozen base-energy descent plus a path-topology signature. Detection runs on a fixed schedule, is diagnostic only, and never informs the policy.
- `return_eligible = crossed AND new basin invalid`.
- Primary: verified success within remaining budget on return-eligible episodes.
- Always also report unconditional success from the start, the crossing rate, the eligible fraction, the return rate and time to solution.

## 8. Baselines

| ID | Method | Fairness rule |
|---|---|---|
| B1 | EMS-GD / NAG | Best of both, chosen on validation |
| B2 | EMS-ULA | Temperature, schedule and final GD polish tuned |
| B3 | EMS-PEM | Particle count, noise and resampling tuned |
| B4 | EMS-Restarts | Tuned split between depth and number of starts; parallelism allowed |
| B5 | Probe-and-Jump | Identical logged probes, direction, sign and radius; may choose any probed landing point |
| B6 | Probe-and-Jump + Tabu | B5 plus the same basin records available to NMD |
| B7 | WT-MetaD | Repeated deposits; isotropic and adaptive widths; same trigger |
| B8 | SHAPE-Hamiltonian | Trained on the same scenes with memory **enabled**; called "SHAPE-style" unless official code is used |
| B9 | MAPF-bias | Published compact bump, decay and merge rules on the same `E_θ` |

Reference rows, not competitors: RRT-Connect, analytic-energy descent, NN-Retrieval, oracle barrier geometry.
Geometry ablations: oracle, best-constant, random, shuffled, aligned.

### Tuning parity
- All methods, including ours, get the same number of tuning rollouts, scenes and budget level.
- If ours is evolved with `Λ` rollouts, every baseline gets CMA-ES over its own hyperparameters with `Λ` rollouts.
- Offline training cost is reported separately.
- A baseline whose selected value lies on a search boundary has its range extended and is retuned.
- Every baseline must reproduce one sanity result before entering the table.

## 9. Evolved plasticity
- At most 12 parameters, `train` families only, fresh scenes per generation, common random numbers within a generation.
- Fitness: `0.5 × mean family success + 0.5 × worst family success`.
- Deploy the distribution mean. At least 5 independent evolutions plus leave-one-family-out runs.
- Controls: best fixed rule, random search at equal rollouts.

## 10. Statistics
- Five independent `E_θ` training seeds, crossed with scenes.
- Paired differences; 10,000 hierarchical bootstrap replicates clustered by scene; per-seed effects always shown.
- Holm correction across the two primary hypotheses. All other intervals are labelled exploratory.
- Smallest effect of interest: 5 pp. Approximate paired sample size at 80% power and α = 0.025: 372, 752 or 1,132 eligible scenes for discordance 0.1, 0.2 or 0.3. Freeze `n` from validation discordance.
- Timeouts and numerical failures count as unsolved.
