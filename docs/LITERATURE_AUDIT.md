# Adversarial audit: `neural-metadynamics`

**Verdict: reject as currently framed, but fixable before any code is written.** The flagship cloning test cannot detect memory as specified, the theorem is worded too strongly, and your own pilot already points against persistent memory. The strongest defensible paper is a causal separation of *escape* from *retention*, where either answer is publishable.

I created no files. I checked every arXiv ID you cited, and all exist. I read the main text and key appendices of EMS, MAPF and SHAPE, targeted passages of PaD, EqM, EBR, ERM and MetaDNS, and abstracts only for the rest. Numbers marked † are from my own inline toy checks, not thesis results.

---

## 0. Seven premises in the brief that do not hold

| # | Premise | What the evidence says |
|---|---|---|
| 1 | Persistent memory is the promising mechanism | The pilot found the opposite. The same selector with a direct jump beat Gaussian deposition by 12.30 pp [10.35, 14.26], and by 27.54 pp on narrowed passages. A fixed diagonal kick scored 99.32%. This must be disclosed. |
| 2 | The cloning test isolates memory | Under deterministic descent, erasing the bias after a crossing can never cause a return. In my toy check†, returns were 0 of 118. |
| 3 | `σ > 0.396 b` is a law | It holds only for `α = 1.5`, one hill, one dimension and ideal flow. At `α = 3` the threshold is 0.341; at `α = 10` it is 0.291†. |
| 4 | FocusedSAT "proved" selectivity (88.53 vs 68.40) | Most of that gap is write *volume*. Against a uniformly random false clause, selectivity gives +1.08 pp [−0.08, 2.28] at equal CPU. |
| 5 | SHAPE is purely local; nobody reshapes the landscape at inference | SHAPE has a memory-induced potential, a stall trigger and a multi-radius probe teacher. METALICA and MetaDiff accumulate metadynamics bias on pretrained diffusion models while sampling. |
| 6 | PaD admits failure on mazes and obstacles; ULA is the EMS baseline | PaD's text contains neither word. On EMS shortest paths, ULA scores 67.1% against 92.6% for GD and 93.5% for NAG, so a ULA-only comparison is a strawman. EMS also uses PEM, which the plan omits. |
| 7 | Prof. Dioșan's core research includes Guided Local Search and CMA-ES | Her [publication page](https://www.cs.ubbcluj.ro/~lauras/research-2/publications/) lists neither. It does list evolved update rules, evolved kernels and Ising/Potts-inspired computation, which fit better (Section 5). |

---

## 1. Kill-shot audit

### K1. The Crucial Cloning Test is degenerate
**Attack.** Let `T(z) = z − η∇E(z)`, and let `B` be the set of points whose iterates converge to minimum `m`. If `T(z) ∈ B` then `z ∈ B`, so the complement of `B` is forward-invariant. After a true crossing, memoryless descent cannot return. "Keep" and "Erase" can differ only through distortion, which hurts "Keep".

**Toy evidence†** (118 crossings, random 2D multi-well energies):

| Continuation after crossing | Returns to first basin |
|---|---:|
| Erase, plain GD | 0 |
| Erase, ULA at T = 0.02 to 0.2 | 11 to 24 |
| Second escape, memory erased | 25 |
| Second escape, memory kept | 4 |

Memory matters only with noise, momentum, or a *second* escape.

**Safeguard**
- Define **return-eligible** episodes: the post-crossing basin is also invalid, so another escape is needed. The primary estimand lives there.
- Require at least two successive invalid basins in the primary scenes.
- Cross two factors: crossing generator {NMD deposit, Probe-and-Jump} × continuation {Keep, Erase, Sham, Tabu}. When a jump made the crossing, "Keep" deposits a hill on the abandoned basin afterwards. This removes escape quality from the contrast.
- Every arm may intervene again under the same policy. Erase removes `V_t`, not the probe cache or trigger state.
- Add an A/A test: two Keep clones must match bit for bit.

### K2. The energy is wrong, not the search
**Attack.** If `E_θ` ranks a colliding trajectory below every valid one, no escape method helps. EMS warns that lower-energy candidates do not necessarily improve out-of-distribution performance, and does not isolate the cause of its large-maze failures. A second reviewer adds that EqM's theory makes training samples critical points, so success may be retrieval.

There is also a structural risk. The EqM target is a conditional mean, so scenes with left and right solutions can average into spurious equilibria.

**Safeguard**
- Use explicit-energy EqM (`EqM-E`). Barrier height is undefined for a non-conservative field. Budget for a quality cost: [2611.36846](https://arxiv.org/abs/2611.36846) reports EqM-E underperforming implicit EqM.
- Label every base failure. **Search failure:** a relaxed reference trajectory is valid and has lower energy than the stuck point. **Model failure:** otherwise.
- **Gate:** at least 70% of validation GD failures must be search failures before any memory experiment runs.
- Hold out whole obstacle families, and deduplicate scenes after canonicalising rotation, reflection and scale.
- Add a nearest-neighbour retrieval control that copies the closest training scene's trajectory. If it comes within 10 pp of GD, the benchmark is memorised.
- Run every arm on an analytic energy too.

### K3. Unequal probes and weak baselines
**Attack.** Your method sees along rays, while the baselines see one gradient. Batched probes get counted as one call. Restarts, which parallelise perfectly, are under-tuned.

**Safeguard**
- One `OracleMeter` wraps `E_θ`, and nothing can call the model outside it. It counts samples, not batches.
- Probe-and-Jump replays the **identical logged probe tensor** and the same direction, sign and radius. It may land at any probed point.
- Include GD/NAG, ULA, PEM and restarts, each tuned with the same search budget as your method.
- The collision verifier is an oracle too: same schedule for every arm, and counted.

### K4. Twins leak, and axes give the answer away
**Attack.** With global attention, a far obstacle changes `E`, `∇E` and the Hessian at the stuck point. The controller can also read the scene directly. Finally, if the start–goal axis is always horizontal, "kick perpendicular" is a shortcut. The pilot's 99.32% diagonal kick is exactly this failure.

**Safeguard**
- **Exact-twin model:** `E_θ` sums per-segment terms with a smooth compact cutoff `r_c`. Twins differ only beyond `r_c` of the stuck trajectory and a surrounding ball. Assert identical `E`, `∇E` and `Hv` in fp64.
- **Global-attention model:** report a leakage AUC, meaning how well a classifier on local quantities predicts the twin label. Do not claim indistinguishability for it.
- The Barrier Geometry Network is **scene-blind**: it receives local quantities and probe returns only. A scene-conditioned version is a separate arm.
- The twin metric is **first-attempt** success. Each action must solve at most one twin, so a local-only policy averages at most 50%.
- Randomise pose, and rotate traps *relative to* the start–goal axis.
- **Gate:** the best constant kick found on training data must not beat a random kick by more than 2 pp.
- Re-run in rotated coordinates `z' = Qz`, `Q ∈ O(d)`.

### K5. The theorem is overclaimed
**Attack.** "Local curvature is strictly insufficient" is false as worded, for four reasons:
- The threshold moves with amplitude.
- At `α = 1.5` the threshold hill is 1.28 times the barrier height†, so the result partly restates "the hill must exceed the barrier".
- The fourth derivative of `E_b` at zero is `−12κ/b²`, so local information does identify `b`.
- Ordinary metadynamics deposits repeatedly and never needs `b`. At `σ/b` = 0.35, 0.2, 0.1 and 0.05, my 1D check† crossed after 2, 4, 13 and 51 hills.

It also does not apply to SHAPE, which intervenes repeatedly.

**Safeguard: state these three results instead**
1. **Exact threshold.** For `E_b(u) = κu²exp(−u²/b²)/2` and one hill of height `ακσ²`, the biased energy strictly decreases on `(0, b]` if and only if `α > g(D)`, where `D = b²/(2σ²) − 1`. Here `g = 1` for `D ≤ 1` and `g = exp(D−1)/D` otherwise. Plot the whole curve, not one constant.
2. **No uniform one-shot second-order rule.** The value, gradient and Hessian of `E_b` at zero do not depend on `b`. Any rule using only them outputs one fixed height `A`. Descent from `u₀` cannot reach `b` once `κb²/(2e) ≥ A + κu₀²/2`, so some `b` defeats it. ∎
3. **Escape is not retention.** This is the forward-invariance argument in K1.

The useful prediction follows: knowing `b` buys *fewer deposits*. Probing pays only if it costs less than the deposits and relaxations it saves.

### K6. Novelty is overclaimed
**Attack.** Each ingredient has a precedent:
- **MAPF** stores position, radius, strength, type and direction, with decay and merging, and describes turning minima into saddles.
- **SHAPE** has event triggers, a memory potential and probes at fixed radii.
- **Transition-Tempered Metadynamics** (2014) estimates transition barriers on the fly.
- **Filled functions** (1990), **tunneling** (1985) and **energy landscape paving** (2002) modify the objective to leave minima. Burdick, Cetin and Barhen applied subenergy tunneling to redundant robot configurations in 1991.

**Safeguard.** Use only this novelty sentence:

> "To our knowledge, this is the first budget-matched counterfactual study that separates barrier crossing from persistent bias during inference on a learned trajectory energy."

There is a real opening. SHAPE's reported 1D memory ablation compares 1,251 calls with memory to 707 without. MAPF's "no memory" ablation removes the whole module. Neither separates escape from retention at matched remaining budget.

### K7. CMA-ES overfits, and evolution already lost once
**Attack.** Your FocusedSAT evolved controller scored 0.97 pp *below* the fixed rule [−1.86, −0.08]. Why expect otherwise now?

**Safeguard**
- Evolve at most 12 parameters, on training families only.
- Draw fresh scenes each generation, shared across candidates within it.
- Optimise mean success plus worst-family success, with leave-one-family-out runs.
- Deploy the final distribution **mean**, not the best individual ever seen.
- Run at least 5 independent evolutions and report the train, validation and test gaps.
- Compare with the best fixed rule and with random search at equal evaluations.
- Give every baseline the same CMA-ES budget over its own hyperparameters.

### K8. "Just run RRT-Connect"
**Attack.** Classical planners solve 2D scenes easily, and your training data came from one.

**Safeguard**
- Say it first: *"We do not propose a competitive motion planner. Planning is a testbed where validity is exactly checkable, basins can be labelled by path topology, and trap structure is controllable. The object of study is inference dynamics on a fixed learned energy."*
- Report RRT-Connect's success and time in the main table as a reference row.
- Use it to certify that every scene is solvable.
- Never claim planning speed, state of the art or robotics readiness.

---

## 2. Literature matrix

| Work | What it establishes | What it takes from you | Use |
|---|---|---|---|
| [EMS 2612.07853](https://arxiv.org/abs/2612.07853) | EqM plus contrastive energy, fixed at inference; GD, ULA, PEM. 8.86% on Large Ghugare mazes; 8% on Giant stitching | The base-energy idea | Backbone and B1–B4 |
| [EqM 2510.02300](https://arxiv.org/abs/2510.02300) | Time-invariant equilibrium field; explicit-energy variant | Training loss | Cite; use EqM-E |
| [PaD 2512.17846](https://arxiv.org/abs/2512.17846) | Descent on learned trajectory energy; navigation untested | "Planning by descent" | Cite |
| [EBT 2507.02092](https://arxiv.org/abs/2507.02092), [EBR 2611.08977](https://arxiv.org/abs/2611.08977) | Inference as energy descent; EBR adds gradient-based stopping | General framing | Cite |
| [EBRM 2603.28248](https://arxiv.org/abs/2603.28248) | Latent planning can *hurt*: about 95% to 56% on logic | Warning for K2 | Cite as risk |
| [RW-EBR 2606.26476](https://arxiv.org/abs/2606.26476) | Oracle, best-constant, random, shuffled and aligned arms | Ablation logic | **Adopt the five arms** |
| [ERM 2607.10128](https://arxiv.org/abs/2607.10128) | Parallel tempering over candidate energies | "Only noise and restarts exist" | Cite |
| [CRAM 2611.17309](https://arxiv.org/abs/2611.17309) | Classical energies are extremely fast on Sudoku and Maze | Trivial-benchmark warning | Cite in K8 |
| [MAPF 2509.19672](https://arxiv.org/abs/2509.19672) | Persistent, decaying, directional memory potentials in MPPI | Memory-shaped potentials | **B9** |
| [SHAPE 2605.06868](https://arxiv.org/abs/2605.06868) | Stall-triggered learned optimizer with memory shaping and a probe teacher | Triggering, learned escape | **B8** |
| [MetaDNS 2605.21722](https://arxiv.org/abs/2605.21722) | Well-tempered bias during sampler training | Neural metadynamics | Cite |
| [METALICA 2609.17823](https://arxiv.org/abs/2609.17823), [MetaDiff 2602.16634](https://arxiv.org/abs/2602.16634) | Metadynamics on *pretrained* diffusion models | "First at inference" | **Missing; must cite** |
| [DRPA-MPPI 2503.20134](https://arxiv.org/abs/2503.20134) | Detects entrapment, adds repulsion | Reactive escape | Missing; cite |
| [ECD 2604.13022](https://arxiv.org/abs/2604.13022) | Energy-*conserving* descent; one-dimensional theory | Hamiltonian escape | Cite |
| [ECD 2606.21646](https://arxiv.org/abs/2606.21646) | Energy-based *compositional* diffuser | Nothing direct | Cite; never write bare "ECD" |
| [RSTP 2507.04384](https://arxiv.org/abs/2507.04384), [MD-COAS 2607.14455](https://arxiv.org/abs/2607.14455), [cSGPMP 2504.04936](https://arxiv.org/abs/2504.04936) | Strong constrained planners | Any planning-performance claim | Cite as out of scope |
| [Filled functions](https://doi.org/10.1007/bf01585737), [tunneling](https://doi.org/10.1137/0906002), [landscape paving](https://doi.org/10.1103/physrevlett.88.068105), [robot tunneling 1991](https://doi.org/10.1109/robot.1991.131709) | Classical objective modification | "New idea" framing | **Missing; must cite** |
| [WT-MetaD](https://doi.org/10.1103/physrevlett.100.020603), [its convergence](https://doi.org/10.1103/physrevlett.112.240602), [adaptive Gaussians](https://arxiv.org/abs/1205.4300), [Transition-Tempered](https://doi.org/10.1021/ct500441q) | Repeated, tempered, shape-adaptive bias | "Geometry-aware hills" | **B7**; cite |
| [Evolutionary Metadynamics 1204.3650](https://arxiv.org/abs/1204.3650) | Evolution plus metadynamics for crystals | The name | Avoid that name |
| [Guided Local Search](https://doi.org/10.1016/s0377-2217(98)00099-x) | Penalty memory on solution features | Discrete ancestor | Section 5 |

I read Transition-Tempered Metadynamics, the 1991 robot paper and the classical optimisation papers only as bibliographic records. Read them before describing their methods. I did not verify PAWS.

---

## 3. `docs/DATA_AND_EVAL_CONTRACT.md`

~~~~markdown
# Data, Compute & Evaluation Contract

> Fail-closed specification for `neural-metadynamics`.
> SHA-256 proves artifact integrity. It does not prove nobody looked at the test set.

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
~~~~

---

## 4. `paper/CLAIM_AUDIT.md`

~~~~markdown
# Claim Audit and Preregistration

**Working title:** *Escape or Memory? Separating Barrier Crossing from Persistent Bias in Learned-Energy Planning*
**Status:** PREREGISTERED at commit `<hash>`, `<date>`. Test split locked.

Tags: `[PROVED]` derived and numerically checked; `[TO-TEST-PRIMARY]` confirmatory; `[SECONDARY]` exploratory or supporting; `[OUT-OF-SCOPE]` must not be claimed.

## A. Evidence known before registration
| Prior result | Consequence |
|---|---|
| Pilot: selector + deposit trailed the same selector + jump by 12.30 pp [10.35, 14.26]; 27.54 pp on narrowed passages | The prior favours jumps over persistent bias |
| Pilot: fixed diagonal kick reached 99.32% | That benchmark had an axis shortcut and is retired |
| FocusedSAT: current vs random false clause, +1.08 pp [−0.08, 2.28] at equal CPU; +2.58 pp [1.03, 4.11] at equal moves | Selectivity is not established at equal time |
| FocusedSAT: evolved controller 0.97 pp below the fixed rule [−1.86, −0.08], uncorrected | The prior is against evolved plasticity |

## B. Mathematical claims
| ID | Claim | Tag | Scope |
|---|---|---|---|
| M1 | Exact amplitude-width threshold for monotone descent on `E_b` | `[PROVED]` | 1D, one Gaussian, ideal flow. `0.396` is the value at `α = 1.5` only |
| M2 | No finite one-shot rule using only value, gradient and Hessian succeeds for all `b` | `[PROVED]` | Energy-descending dynamics. Excludes repeated deposits, noise, momentum, higher derivatives |
| M3 | After a true crossing, memoryless deterministic descent cannot return before another intervention | `[PROVED]` | Fixed map; excludes momentum and noise |
| M4 | M1 predicts escape in the learned 16D energy | `[SECONDARY]` | Report calibration of predicted vs measured crossing |

## C. Primary hypotheses
| ID | Hypothesis | Contrast | Confirmed when |
|---|---|---|---|
| H1 | Persistent bias helps after escape | Keep − Erase, return-eligible, `test_ood`, pooled over both crossing generators | Holm-adjusted CI > 0, estimate ≥ 5 pp, positive in at least 4 of 5 seeds |
| H2 | Nonlocal probing helps escape | Probe-and-Jump − best of B1–B4, all `test_ood` scenes, Budget A at `C*` | Same rule |

H1 and H2 are independent. Neither implies the other.

## D. Secondary hypotheses
| ID | Hypothesis | Tag |
|---|---|---|
| S1 | Keep beats Sham: location matters | `[SECONDARY]` |
| S2 | Keep beats Tabu: deforming the energy adds value beyond remembering basins | `[SECONDARY]` |
| S3 | Full NMD beats Probe-and-Jump and the best of B1–B9 end to end | `[SECONDARY]` |
| S4 | Aligned geometry beats shuffled and best-constant geometry | `[SECONDARY]` |
| S5 | Evolved plasticity beats the best fixed rule and random search | `[SECONDARY]` |
| S6 | Gains survive matched wall-clock | `[SECONDARY]` |
| S7 | Effects persist at `32×2` and in the 6-DOF planar arm | `[SECONDARY]` |

## E. Decision table
| Outcome | Permitted conclusion |
|---|---|
| H1, S1, S2 and S3 hold | **Persistent Neural Metadynamics** is supported in the tested families |
| H1 and S1 hold, S2 fails | Basin memory helps; energy deformation is not shown to be necessary |
| H1 holds, S1 fails | The gain is not location-specific. Withdraw the memory claim |
| H1 holds, S3 fails | Memory helps after crossing but does not repay its cost |
| H2 holds, H1 fails | **Nonlocal Barrier Probing** is supported. Retitle; memory becomes a negative result |
| H2 fails, S4 holds | Geometry is informative but does not repay its probe cost |
| H1 and H2 both fail | **Honest negative result:** tuned EMS search suffices here. Publish with intervals |
| Gains under Budget A only | Mechanistic benefit, no practical speed claim |

An interval containing zero is "not established", never "no effect". Equivalence requires the 90% CI to lie within ±3 pp.

## F. Stop and pivot rules
| Gate (validation only) | If it fails |
|---|---|
| G1 A/A clones identical | Stop. Fix determinism |
| G2 Search failures ≥ 70% | Improve `E_θ`; no memory experiments |
| G3 Constant kick ≤ random + 2 pp | Redesign scenes |
| G4 NN-Retrieval at least 10 pp below GD | Redesign splits |
| G5 Return-eligible episodes sufficient for the frozen `n` | Add multi-trap scenes, or demote H1 before unlock |
| G6 H1 or H2 has a positive validation estimate | Skip the arm study; write the negative result |

## G. Forbidden wording
| Do not write | Write instead | Tag |
|---|---|---|
| "Local information is strictly insufficient" | "No one-shot second-order rule is uniformly sufficient on `E_b`" | `[OUT-OF-SCOPE]` |
| "First to reshape energy at inference" | The scoped novelty sentence in the introduction | `[OUT-OF-SCOPE]` |
| "SHAPE uses only local information and no memory" | "SHAPE uses local-oracle probes, memory shaping and event triggers" | `[OUT-OF-SCOPE]` |
| "Outperforms motion planners", "real-time", "robot-ready" | Nothing | `[OUT-OF-SCOPE]` |
| "Reconstructs free energy" | "Metadynamics-inspired bias" | `[OUT-OF-SCOPE]` |
| "FocusedSAT proves selective memory is better" | "Limiting write volume helped; selectivity was small and unresolved at equal CPU" | `[OUT-OF-SCOPE]` |
| "Checksums guarantee no leakage" | "Checksums verify integrity; the access log documents use" | `[OUT-OF-SCOPE]` |

## H. Result ledger (complete after unlock)
| ID | Estimate | CI | n scenes / seeds | Artifact SHA-256 | Verdict | Deviations |
|---|---|---|---|---|---|---|
~~~~

---

## 5. Integration with Prof. Dioșan's research

### Use the lineage she actually published

| Her work | Honest link to this thesis |
|---|---|
| [Evolving the update strategy of PSO algorithms](https://doi.org/10.1142/s0218213007003217), IJAIT 2007 | **Strongest link.** She evolved how particles update. You evolve how a search updates its own energy. |
| Evolutionary design of Evolutionary Algorithms, GPEM 2009 | Precedent for evolving the algorithm rather than the solution |
| Evolving kernel functions for SVMs, ICMLA 2007; [evolved kernel shape and hyperparameters](https://doi.org/10.1007/s10489-010-0260-1), Applied Intelligence | A deposited hill is a kernel: `V_t(z) = Σ aᵢ k(z, zᵢ; φᵢ)`. Learning hill shape is kernel design. |
| [Ising Model with Rays](https://doi.org/10.1109/synasc.2005.10), 2005; [Hybrid GA Based on the Potts System](https://doi.org/10.1109/synasc.2007.82), 2007 | Earlier computation inspired by statistical physics |

Present Guided Local Search as Voudouris and Tsang's work and CMA-ES as Hansen's. Ask her before attributing either interest to her in writing.

### One question for the whole thesis
> **When a search process gets stuck, should it move, or should it change its objective, and for how long?**

| | FocusedSAT | Learned-energy planning |
|---|---|---|
| Objective | Violated clauses | `E_θ(x, z)` |
| Memory unit | Clause weight | Localised hill |
| Where to write | Known symbolically | Must be inferred by probing |
| Saturation control | GLS utility `cᵢ/(1+pᵢ)` as the classical reference; random weight decay in FocusedSAT | Well-tempered attenuation |
| Forgetting | Weight decay | Bias decay |

This is an analogy between mechanisms, not an equivalence. Say so in the text.

### Chapter logic
1. **Search that edits its own objective.** GLS, filled functions, tunneling, metadynamics and SHAPE under one notation.
2. **FocusedSAT, the diagnostic.** Symbolic features make "where to write" free, and rationing write volume matters most. The neural and evolved variants tested did not beat the fixed rule.
3. **What changes without symbols.** Results M1–M3.
4. **Learned trajectory energies.** EqM-E, plus the search-versus-model diagnosis.
5. **Escape versus memory.** The cloning study, which is the central contribution.
6. **Evolving the plasticity rule.** The fixed rule is the null hypothesis, because it won in Chapter 2.
7. **Limits and transfer.**

Chapter 2 motivates Chapter 6 *because* evolution lost there. The question becomes whether evolved plasticity earns its cost when the write location is uncertain.

### Make the evolution chapter hers
CMA-ES only tunes constants. A small genetic-programming study is closer to her work: evolve a readable rule mapping {estimated ridge distance, barrier height, directional curvature, visit count, remaining budget} to {amplitude, width, decay}. Then tune its constants with CMA-ES. Keep it secondary, with one printed formula as the deliverable.

---

## 6. Day-1 build order
1. `OracleMeter`, exact verifier, counter-based RNG and the A/A clone test.
2. Scene generator with families, pose randomisation, deduplication and seed commitment.
3. EqM-E base energy and the search-versus-model gate (G2).
4. B1–B6 with tuning parity.
5. Two-trap cloning pilot on validation. **Stop here and decide.**
6. Only then: the geometry network, B7–B9, evolution, `32×2` and the arm.

**Decisions for you**
- **Baselines:** the brief names only four of the "9 baselines". The other five are my choice, so reconcile B1–B9 with the architecture agent's list.
- **Title:** I recommend the neutral working title until H1 and H2 resolve, because the current one assumes both succeed.
