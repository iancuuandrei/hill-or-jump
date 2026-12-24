# Claim Audit and Preregistration

**Working title:** *Hill-or-Jump: Separating Nonlocal Barrier Crossing from Persistent Landscape Reshaping in Learned-Energy Planning*
**Status:** PRE-LOCK DRAFT (lock commit SHA & date prior to running confirmatory `configs/paper.yaml` test splits on Colab).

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
| M5 | Adaptive Forgetting Dominance (Theorem 2.5) & Fisher Information Identity (Proposition 4.6) | `[PROVED]` | Lean 4 + FP64 verified. Thm 2.5(i) assumes 1D monotone route coordinate with shared noise; Thm 2.5(iii) requires `λ_guard < 1`; Prop 4.6 is finite probe Boltzmann support |

## C. Primary hypotheses
| ID | Hypothesis | Contrast | Confirmed when |
|---|---|---|---|
| H1 | Persistent bias helps after escape | Keep − Erase, return-eligible, `test_ood`, pooled over both crossing generators | Holm-adjusted CI > 0, estimate ≥ 5 pp, positive in all 3 energy seeds (or ≥ 4/5 if extended to 5 seeds prior to lock) |
| H2 | Nonlocal probing helps escape | Probe-and-Jump − best of frozen baselines, all `test_ood` scenes, matched oracle work | Holm-adjusted CI > 0, estimate ≥ 3 pp, positive across seeds |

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
| H3 (S8) | Online adaptive forgetting (`Adaptive − Keep`, `Fisher − Keep` in 8-branch Crucial Cloning; `adaptive_nmd − heuristic_anisotropic` on OOD scenes) improves upon predetermined retention schedules | `[SECONDARY]` |

> **Epistemic note on H3:** Theorem 2.5 proves the exact 1D folded-route regime where online adaptive forgetting dominates every constant/exponential schedule. On 2D planning benchmarks, H3 is preregistered strictly as a **secondary / exploratory** hypothesis with matched oracle budgets and explicit manipulation-check telemetry (`gate_closed_fraction` + Cloning Viability Gate: `origin_convergence_rate >= 0.95`, `return_eligible_trials > 0`, `0 < erase_solve_rate < 1`).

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
