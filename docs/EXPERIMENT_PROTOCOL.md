# Experimental Protocol — `hill-or-jump`

> **Scope:** Complete experimental specification for `configs/smoke.yaml`, `configs/dev.yaml`, and `configs/paper.yaml` — covering dataset splits, Gate G2 qualification, matched-budget 13-arm comparisons, the 8-branch Crucial Cloning Test, Haar $O(16)$ invariance auditing, `OGBench PointMaze`, and root-clustered Holm–Bonferroni inference. For locked confirmatory outcomes, see [`paper/main.pdf`](../paper/main.pdf), [`paper/CLAIM_AUDIT.md`](../paper/CLAIM_AUDIT.md), and [`README.md`](../README.md).

**Primary scientific question:** Can an inference-time controller learn nonlocal barrier geometry and use persistent, selective energy modifications to solve problems that equally expensive memoryless search cannot?

The protocol separates four independent empirical questions:

1. Whether no uniform one-shot local second-order rule suffices across barrier scales (verified analytically and via `Geometric Twins`).
2. Whether nonlocal probes provide actionable barrier geometry beyond local curvature.
3. Whether learned interventions outperform fixed heuristics at matched oracle and wall-clock budgets.
4. Whether retaining persistent landscape memory *after* escape outperforms erasing it (`Keep` vs `Erase`, `Sham`, `Sham-Local`, and `Tabu`).

Each question has its own falsification test and pre-registered stop/pivot gate (see [`paper/CLAIM_AUDIT.md`](../paper/CLAIM_AUDIT.md)).

---

# 1. Experimental contract

## 1.1 Published evidence versus new hypotheses

The existing pilot results justify the investigation, with several important qualifications.

| Observation | Existing evidence | Permitted conclusion |
|---|---:|---|
| FocusedSAT selective versus global | 88.53% versus 68.40% | Sparse updates worked substantially better in that implementation |
| FocusedSAT evolved versus fixed | 87.56% versus 88.53% | Evolution did not establish an advantage |
| Gaussian width, 3.5 versus 14 cm | 0% versus 95.89% | Identical central curvature does not determine escape |
| Maximum versus minimum eigenmode | 95.89% versus 0.98% | Softest-mode escape is an inadequate universal rule |
| Learned jump versus Gaussian | 93.85% versus 81.54% | The memoryless alternative is a serious competitor |
| Fixed diagonal | 99.32% | The pilot distribution contains an exploitable shortcut |

The original report also found an isotropic Gaussian with the same oriented initial impulse reaching 95.89%. Consequently, anisotropy has yet to demonstrate independent value.

Changing Gaussian width at fixed central curvature changes both height and maximum force. The new design must isolate those quantities.

The methodological basis is the explicit scalar-energy version of [Equilibrium Matching](https://arxiv.org/abs/2510.02300), combined with the objective and inference framework of [Energy Minimization Search](https://arxiv.org/html/2612.07853v1). EMS explicitly uses EqM alone for its PointMaze experiments. Our contrastive trajectory supervision is a proposed extension and requires its own ablation.

## 1.2 Experimental units

The independent replication unit is a **procedurally generated scene root**.

A root contains everything derived from one underlying geometric construction.

- Both Geometric Twins.
- Rotations, reflections and reparameterizations.
- Different planner initialization seeds.
- Different energy checkpoints evaluated on that geometry.
- The $K=8$ and $K=16$ representations.

These observations remain together during resampling. Counting them as independent instances would overstate statistical precision.

Every run records immutable identifiers for the root, geometry variant, training seed, search seed, model, method, configuration, source revision and hardware.

---

# 2. Scene generator and anti-shortcut design

## 2.1 Trajectory representation

Use eight unconstrained interior waypoints with fixed endpoints.

```math
P=(p_0,p_1,\ldots,p_8,p_9),\qquad
z=\operatorname{vec}(p_1,\ldots,p_8)\in\mathbb R^{16}.
```

The executed trajectory is piecewise linear,

```math
p(t)=(1-s)p_i+sp_{i+1},
\quad i=\lfloor 9t\rfloor,\quad s=9t-i.
```

For $K=16$, replace 9 with 17.

Both coordinates of each waypoint are free. Monotonicity along the start–goal axis is prohibited because it would remove genuine retreat maneuvers.

Generate canonical scenes in $[-1,1]^2$ metres, transform the complete physical scene afterward, and use robot radius $r=0.025$ m.

### Independent validity oracle

A verified solution must satisfy all of the following.

- Correct fixed endpoints.
- Every segment remains within the permitted workspace.
- Every segment has continuous clearance of at least $r+10^{-5}$ m from every obstacle.
- The state contains only finite coordinates.

Use FP64 segment–disc, segment–capsule and segment–polygon geometry. Sampled collision checking is insufficient.

The learned energy never determines validity.

Every generated scene must have an independently certified feasible waypoint path. Store this witness in an evaluator-only partition. A dense grid A*, visibility graph or RRT* solution must first be simplified and verified in the requested waypoint representation.

Report generation rejection rates by family and difficulty.

## 2.2 Six scene families

Generate the following families with independent continuous geometric variation.

| ID | Family | Construction | Main difficulty |
|---|---|---|---|
| F1 | Rotated U-traps | Three thick walls forming a U. Start inside, goal behind its closed base. Random opening orientation, depth 0.25–0.65 m, inner width 0.18–0.45 m | Temporary movement away from goal |
| F2 | Narrow passages | Two or three barriers with offset openings. Free gap after robot inflation 0.015–0.12 m | Precision and clearance |
| F3 | Nested traps / S-corridors | Two or three alternating U-shaped pockets or staggered walls with overlapping projections | Multiple escapes and returns |
| F4 | Deceptive corridors | Y-shaped or branched corridor. Shorter apparent route terminates in a concealed dead end. Detour ratio 1.2–2.2 | Delayed consequences |
| F5 | Rotated asymmetric obstacles | Three to eight unequal discs, capsules or convex polygons. Random radii, offsets and rotations | Generalization without symmetry |
| F6 | Geometric Twins | Identical local scenes with opposite remote branch closures | Information available only outside the local neighborhood |

Within every family, stratify by three difficulty levels determined from generator parameters and the independent geometric witness.

Do not define difficulty using the proposed method's performance.

### Primary generalization split

| Partition | Families |
|---|---|
| Training and controller fitting | F2, F4, F5 |
| Development validation | Independent F2, F4, F5 roots |
| Locked ID test | New F2, F4, F5 roots |
| Locked OOD test | F1, F3, F6 |
| Length transfer | All six families, $K=16$ |
| Embodiment transfer | Six-joint arm |

This deliberately holds out U-traps, nested corridors and twins from the primary model and controller.

A secondary six-fold leave-one-family-out experiment can test sensitivity to this specific partition.

The split occurs before producing rotated copies, demonstrations, corruptions or counterfactual controller labels.

---

# 3. Geometric Twins with a mathematical non-leakage guarantee

This should be one of the central contributions of the repository.

## 3.1 Physical construction

In canonical coordinates, choose

```math
p_s=(-0.8,0),\qquad p_g=(0.8,0).
```

Let $z_0$ be equally spaced interior waypoints on the straight segment.

Construct a common central wall

```math
W_0=[-a,a]\times[-h,h],
```

with

```math
a\sim U(0.012,0.030),\qquad
h\sim U(0.32,0.42).
```

Define remote closures

```math
W_+=[-a,a]\times[h,1.05],
```

```math
W_-=[-a,a]\times[-1.05,-h].
```

The two environments are

```math
A=C\cup W_0\cup W_+,
\qquad
B=C\cup W_0\cup W_-,
```

where $C$ contains identical nuisance obstacles and workspace boundaries.

- A requires passage below the central wall.
- B requires passage above it.

Randomize which serialized member is called A. Apply the same physical transformation and the same hidden orthogonal parameter transformation to both.

The closures meet the workspace boundary, so passing around their outer ends is impossible.

For greater diversity, use common asymmetric nuisance obstacles, warped corridor boundaries and varied start–goal separation while preserving the local exclusion margin.

Reject pairs only on preregistered geometric conditions, including independently verified witnesses for both members.

## 3.2 Certified neighborhood

Define

```math
\mathcal B_\rho(z_0)=
\{z:\|z-z_0\|_2<\rho\},
\qquad \rho=0.08\ \mathrm m.
```

For piecewise linear interpolation,

```math
\sup_t\|p_z(t)-p_{z_0}(t)\|_2
\leq \max_i\|p_i-p_i^0\|_2
\leq \|z-z_0\|_2.
```

Consequently, all trajectory points inside this parameter ball remain within 8 cm of the original path.

Use a maximum obstacle sensing radius of 18 cm. Including the robot radius,

```math
0.08+0.18+0.025=0.285<0.32.
```

The differing obstacle components cannot enter the local receptive field anywhere in the certified ball.

The generator should compute the actual continuous distance from the initial path to the differing components and assert this inequality for every pair.

## 3.3 Analytic control energy

Use a smooth closed-form control landscape to establish the information limitation independently of neural training.

Let $w$ be the unit vector that jointly moves the two central waypoints along the canonical transverse direction,

```math
w=\frac{e_{4,y}+e_{5,y}}{\sqrt2}.
```

Define

```math
\delta=z-z_0,\qquad
u=\frac{w^\top\delta}{\sqrt2},
\qquad
P_\perp=I-ww^\top.
```

The common energy is

```math
E_{\rm common}(z)=
\frac{\kappa}{2}u^2 e^{-u^2/b^2}
+\frac{\eta}{2}\|P_\perp\delta\|^2.
```

Introduce the smooth compactly supported bump

```math
\psi(t)=
\begin{cases}
\exp\left(1-\dfrac1{1-t^2}\right),&|t|<1,\\
0,&|t|\geq1.
\end{cases}
```

Set

```math
E_s(z)=E_{\rm common}(z)
+A\psi\left(\frac{su-c}{d}\right),
\quad s\in\{-1,+1\},
```

with

```math
b=h+0.02,\qquad
c=h+0.24,\qquad d=0.24,
\qquad A=2\kappa b^2,\qquad\eta=\kappa.
```

The extra barrier appears only on the closed side and only after $su>h$.

Therefore throughout the certified ball,

```math
\boxed{E_A(z)=E_B(z).}
```

All derivatives agree there, including the complete 16-dimensional Hessian.

This construction is $C^\infty$. A nonzero compactly supported function cannot be globally real analytic, so the manuscript should call it a smooth closed-form control.

For the other five families, use an additional physical control energy consisting of length, second-difference smoothing and compact-support obstacle repulsion. Keep physical feasibility independent of both control energies.

### Information-theoretic consequence

For a balanced twin pair, any policy whose transcript consists entirely of identical local oracle responses must have the same distribution of first decisions on both members.

If the correct initial branch is opposite, its expected branch-selection accuracy is at most 50%.

This bound applies until the policy receives distinguishing information. It does not impose a 50% ceiling on final solve rate after exploration.

That distinction should appear explicitly in the theorem statement.

---

# 4. Learned energy without hidden global leakage

## 4.1 Train two architecture arms

| Architecture | Obstacle access | Scientific role |
|---|---|---|
| `local_knn` | Spatially restricted obstacle tokens | Certified information-control experiment |
| `global_attention` | All obstacle tokens | Realistic global-context comparator |

Use the same model width, depth, training examples, objective, optimizer, seed schedule and inference methods.

Global attention can encode the remote closure into a scalar offset, gradient or Hessian. It cannot inherit the local indistinguishability claim from the physical construction.

## 4.2 Certified local architecture

Recommended publication backbone:

- Four Transformer blocks.
- Model dimension 128.
- Four attention heads.
- Feedforward dimension 384.
- SiLU or another smooth activation.
- No dropout during inference.
- Continuous trajectory position embeddings.
- Scalar energy derived from the squared norm of an output representation.
- Obstacle tokens defined locally on primitive pieces.

For each waypoint and fixed quadrature point on every segment, retrieve up to eight obstacle primitives within the 18 cm cutoff.

The following restrictions are mandatory.

1. **Crop obstacle geometry before encoding.** A primitive representing an entire wall cannot disclose its distant endpoints through its local feature vector.
2. **No global obstacle encoder feeding local tokens.** Otherwise messages can transmit the closure through adjacent obstacles.
3. **No obstacle-to-obstacle attention outside the cropped set.**
4. **No global scene normalization**, obstacle count, bounding-box statistics, family labels or instance identifiers.
5. Empty neighbor slots contain fixed masked padding.
6. Use deterministic tie handling and smooth compact-support gating.
7. Keep obstacle membership constant around evaluated stationary points when differentiating, or use smooth additive kernels with all in-radius primitives.
8. Path self-attention is permitted because its inputs are constructed from identical local observations.
9. No learned cache may survive between independent scene evaluations.
10. The controller receives the same oracle interface as the baselines. It cannot inspect geometry hidden from those baselines.

An implementation that passes the entire obstacle array through a Transformer and only masks the final cross-attention layer fails this contract.

### Stronger construction

For the mathematical experiment, use local obstacle fields evaluated at trajectory samples,

```math
f_j(p)=\sum_{o\in\mathcal N_R(p)}
\chi(d(p,o)/R)\,\phi_\theta(p,o),
```

where $\chi$ and its first two derivatives vanish at the cutoff.

This removes hard top $k$ discontinuities when all nearby primitives are retained.

The kNN version remains a practical ablation.

## 4.3 Leakage measurements

For every twin pair, checkpoint and tested point, record

```math
\Delta_E=|E_A-E_B|,
```

```math
\Delta_g=\|\nabla E_A-\nabla E_B\|_2,
```

```math
\Delta_H=\|\nabla^2E_A-\nabla^2E_B\|_F.
```

Also report relative differences using the maximum corresponding norm and a numerical floor of one.

Audit at:

- The original $z_0$.
- A common stationary point obtained through constrained relaxation inside the certified ball, when one exists.
- 64 deterministic Sobol perturbations per pair.
- Perturbations at $0.25\rho,0.5\rho,0.9\rho$.
- Additional points outside the neighborhood as positive controls.

Compute exact full Hessians in FP64 for the audit.

| Quantity | FP64 maximum permitted scaled discrepancy |
|---|---:|
| Energy | $10^{-10}$ |
| Gradient | $10^{-9}$ |
| Hessian | $10^{-8}$ |

Require identical cropped-token and mask hashes throughout the ball.

If the certified architecture fails any test, invalidate its information-control claim. Do not remove the offending examples and recompute the headline number.

Train a small held-out classifier to predict the open branch from:

- $E$ alone.
- $(E,\nabla E)$.
- $(E,\nabla E,H)$.
- Finite nonlocal probe responses.

Group splits by twin root. The local-only classifier should remain near chance. Classifier failure to recover the label provides supporting evidence, while the architectural exclusion argument establishes the guarantee.

For global attention, report all discrepancies and classifier accuracy without imposing equality.

Finally, verify that the trained local network actually responds to the remote closure once a probe reaches its neighborhood. A model that ignores obstacles everywhere would pass the equality test trivially.

---

# 5. Eliminate coordinate shortcuts

## 5.1 Physical SE(2) transformation

For each root draw

```math
\theta\sim U(0,2\pi),\qquad
t\sim U([-2,2]^2).
```

Transform every geometric object by

```math
p'=R_\theta p+t.
```

This includes start, goal, obstacles, workspace boundary and witness.

Use an additional independent reflection with probability $1/2$, reported separately as an $O(2)$ robustness control.

No axis-aligned clipping rectangle may remain in world coordinates after this transformation.

## 5.2 Hidden Haar-orthogonal reparameterization

Physical rotation alone leaves many shortcuts in the 16-dimensional waypoint representation.

Generate

```math
G_{ij}\sim N(0,1),\qquad G=QR,
```

and correct QR column signs so that $Q$ is Haar-distributed on $O(16)$.

Expose optimizer coordinates $y$ through

```math
z=z_{\rm ref}+Qy.
```

The oracle returns

```math
\widetilde E(y)=E(z_{\rm ref}+Qy),
```

```math
\nabla_y\widetilde E=Q^\top\nabla_zE,
```

```math
H_y=Q^\top H_zQ.
```

The optimizer cannot inspect $Q$.

For any fixed unit direction $d$ and fixed physical target direction $v$,

```math
\mathbb E_Q[(v^\top Qd)^2]=\frac1{16}.
```

Thus a fixed positive coordinate diagonal has the same expected alignment as a random direction.

For $K=16$, the corresponding expectation is $1/32$.

This removes systematic coordinate alignment. It cannot guarantee that random directions never succeed on easy scenes.

### Required control runs

| Control | Purpose |
|---|---|
| Identity parameterization | Reproduce canonical-coordinate behavior |
| Physical rotation only | Detect world-axis dependence |
| Hidden $Q$ only | Detect parameter-axis dependence |
| Both transformations | Primary benchmark |
| Fixed positive diagonal | Explicit pilot shortcut |
| Random signed diagonal | Sign dependence |
| Uniform spherical direction | Isotropic null |
| Fixed first coordinate | Extreme axis dependence |

Evaluate four independently drawn $Q$'s per root on a dedicated representation-audit subset.

Use transformed physical projection or an equivariant feasibility map. Coordinate-wise clipping in hidden coordinates would change the actual optimization problem.

When auditing equivariance, rotate initial momentum, optimizer state, probe directions and randomness consistently. Adam's diagonal preconditioner deserves its own control because it is generally sensitive to rotations.

---

# 6. Six-phase experimental ladder

## Phase 0 — Mathematical and numerical verification

### Theorem 1: Local indistinguishability

For

```math
E_b(u)=\frac{\kappa}{2}u^2e^{-u^2/b^2},
```

verify

```math
E_b(0)=0,\qquad E_b'(0)=0,\qquad E_b''(0)=\kappa,
```

while

```math
u_{\rm barrier}=b,\qquad
\Delta E=\frac{\kappa b^2}{2e}.
```

Verify the transition from identical local curvature to distinct barrier locations for at least 64 logarithmically spaced values of $b$.

Then verify the stronger compact-support twin construction in 16D.

### Theorem 2: Gaussian intervention threshold

For

```math
V(u)=\alpha\kappa\sigma^2
e^{-u^2/(2\sigma^2)},
```

the modified derivative is

```math
(E_b+V)'(u)=
\kappa u\left[
(1-u^2/b^2)e^{-u^2/b^2}
-\alpha e^{-u^2/(2\sigma^2)}
\right].
```

Define

```math
D=\frac{b^2}{2\sigma^2}-1.
```

Strict outward descent over $0<u\leq b$ requires

```math
\alpha>
\begin{cases}
1,&D\leq1,\\[2mm]
e^{D-1}/D,&D>1.
\end{cases}
```

I independently obtained, for $\alpha=1.5$,

```math
D_\star=2.1888341658137116,
```

```math
\boxed{\sigma/b>0.395976155609478.}
```

This is an ideal gradient-flow condition. Finite-step escape, numerical noise and transverse forces require separate experiments.

### Numerical grid

| Variable | Paper sweep |
|---|---|
| $\sigma/b$ | 401 values in $[0.08,1.25]$ |
| $\alpha$ | 301 values in $[0.5,4]$ |
| $\kappa$ | $0.1,1,10$ |
| Initial displacement | $10^{-6}b,10^{-3}b,10^{-2}b$ |
| Dimensionless GD step | 0.01, 0.05, 0.2 |
| Reference | FP64 root finding and adaptive ODE integration |

Archive analytic classification, stationary points, numerical crossing times and finite-step disagreement.

For $\sigma/b=0.30,\alpha=1.5$, I independently found the two extra stationary points

```math
u_{\rm min}/b=0.3407244097,
\qquad
u_{\rm max}/b=0.9914459262.
```

The first is the spurious interior minimum responsible for trapping the modified dynamics.

### Separate physical quantities

For a Gaussian with height $a$,

```math
|V''(0)|=\frac{a}{\sigma^2},
\qquad
\max|V'|=\frac{a}{\sigma\sqrt e}.
```

Run three independent sweeps.

- Fixed central curvature, $a\propto\sigma^2$.
- Fixed height, $a=\text{constant}$.
- Fixed peak force, $a\propto\sigma$.

Match the initial symmetry-breaking impulse across them.

### Analytic return-basin experiment

Use the triple-well potential

```math
U(x)=x^2(x^2-1)^2.
```

Its minima are $-1,0,1$, with separatrices at

```math
x=\pm1/\sqrt3.
```

Start immediately after a crossing at $x=0$. Apply a common leftward disturbance of magnitude $0.5$ for eight time units.

Erase branch:

```math
\dot x=-U'(x)-0.5.
```

Keep branch:

```math
\dot x=-U'(x)-0.5-V'(x),
```

```math
V(x)=e^{-(x+1)^2/(2\cdot0.5^2)}.
```

The maximum opposing base force between the central well and left separatrix is approximately $0.398888$. The erased branch crosses back within the disturbance interval.

At the origin, the retained hill provides

```math
-V'(0)=4e^{-2}\approx0.541341>0.5.
```

The retained branch cannot cross from the nonnegative half-line into the negative half-line under this disturbance.

This gives an exact, interpretable demonstration of a circumstance where retaining memory changes return dynamics. It is an existence example, with no claim about how often neural landscapes exhibit this mechanism.

---

## Phase 1 — FocusedSAT diagnostic chapter

The original SAT report has four distinct experimental components.

| Component | Trials |
|---|---:|
| Main test | 122,400 |
| 256-variable extension | 6,120 |
| Serial replication | 20,400 |
| Exploratory write-distribution controls | 18,000 |
| **Total** | **166,920** |

The main test used 1,200 formulas, six search seeds and 17 methods. The extension adds 60 new formulas.

Preserve these counts separately.

### Reproduction specification

- Uniform random 3-SAT.
- $m=\operatorname{round}(4.26n)$.
- Distinct variables within clauses.
- No duplicate clauses.
- Independent satisfiability filtering.
- Matched formulas and search seeds.
- Independent assignment verification.
- Single-threaded solver instances.

| Variables | Formulas | CPU budget | Flips |
|---:|---:|---:|---:|
| 64 | 300 | 0.15 ms | 400 |
| 96 | 300 | 0.40 ms | 1,200 |
| 128 | 300 | 1 ms | 3,000 |
| 192 | 300 | 3 ms | 9,000 |
| 256 | 60 | 6 ms | 18,000 |

Minimum new diagnostic matrix:

1. No writes.
2. Selective single-clause writes.
3. All conflicting clauses.
4. Random single conflicting clause.
5. Expected-mass-matched global update.
6. Fixed controller.
7. Evolved controller.
8. Clause-weighting reference.

The current native source exposes only `fixed` and `evolved`. It cannot reproduce the original 17-way comparison by itself. Preserve historical summaries with their source hashes and label new reruns separately.

Original report SHA-256:

`29500605C171454332D3FFEFD80FA8DA7C27E5688E9E2AFBC80B36B2182EC660`

Archive proposed outputs under `results/phase1_sat_*.json`.

The SAT chapter establishes motivation. It must not be pooled into continuous-planning significance tests.

---

## Phase 2 — Learn and validate the energy landscape

### 2.1 Training objective

Generate diverse independently feasible trajectories $z^\star$.

Normalize coordinates using training-only constants.

Sample

```math
\epsilon\sim N(0,I),\qquad
\gamma\sim U(0,1),
```

```math
z_\gamma=\gamma z^\star+(1-\gamma)\epsilon.
```

Use

```math
E_\theta(x,z)=\frac12\|f_\theta(x,z)\|^2.
```

Train with

```math
\mathcal L_{\rm EqM}
=
\mathbb E\left[
\frac1{2K}
\left\|
\nabla_zE_\theta(x,z_\gamma)
-\lambda(1-\gamma)(\epsilon-z^\star)
\right\|^2
\right].
```

Do not supply $\gamma$ to the network.

For the contrastive arm, generate four negative candidates:

- One waypoint pushed into an obstacle.
- A segment crossing caused by a local shortcut.
- A blocked corridor continuation.
- A smooth but invalid path.

Verify their invalidity before corruption.

Use the same $\gamma,\epsilon$ for the corresponding positive and negatives.

```math
\mathcal L_{\rm CL}
=
-\log
\frac{\exp(-E^+)}
{\exp(-E^+)+\sum_j\exp(-E_j^-)}.
```

```math
\mathcal L=\mathcal L_{\rm EqM}+\beta\mathcal L_{\rm CL}.
```

The gradient-supervision sign, shared corruption and time-independent energy follow [EMS, Section 3 and Appendix A](https://arxiv.org/html/2612.07853v1). Backpropagation requires mixed derivatives with respect to the candidate and network parameters.

### 2.2 Training matrix

| Model | Attention | Objective |
|---|---|---|
| A0 | Physical analytic control | No training |
| E1 | Local | EqM |
| E2 | Local | EqM + contrastive |
| E3 | Global | EqM |
| E4 | Global | EqM + contrastive |

Primary learned landscape: E2.

Use three independent training seeds for each learned model. Report E1 separately as the closest objective control to EMS PointMaze.

Suggested paper training:

- 60,000 independent training scenes.
- Four verified demonstration trajectories per scene where available.
- 6,000 validation scenes.
- 100,000 updates.
- Effective batch size 256.
- AdamW, learning rate $2\times10^{-4}$.
- Weight decay 0.01.
- Gradient clipping 1.
- EMA 0.999.
- $\lambda=1,\ \beta=0.1$, with development-only comparison against $0,0.01,0.5$.
- Checkpoint selection by frozen validation criterion.

No coefficient or checkpoint selection using the OOD test.

### 2.3 Verify genuine learned local minima

An unsuccessful optimizer is insufficient evidence of a local minimum.

For every candidate stalled state, run an evaluator-only quench using the original frozen energy.

1. Disable all memory and stochasticity.
2. Apply deterministic FP64 L-BFGS with strong-Wolfe line search.
3. Allow at most 256 objective evaluations.
4. Compute the full symmetric Hessian.
5. Check physical validity independently.
6. Test 32 small perturbations and re-quench.

For a strict invalid minimum, require

```math
\frac{\|\nabla E\|_2}{\sqrt{2K}}\leq10^{-5},
```

```math
\lambda_{\min}(H)>
10^{-6}\max(1,\|H\|_2),
```

plus convergence of at least 30 of 32 perturbations to the same basin.

Use perturbation radii $10^{-4},10^{-3},10^{-2}$ in normalized coordinates.

For constrained boundary solutions, use projected stationarity and the feasible tangent-space Hessian.

Classify unresolved cases separately:

- Invalid strict minimum.
- Flat or nearly degenerate stationary point.
- Saddle.
- Numerical failure.
- Unconverged trajectory.
- Valid minimum.
- Invalid minimum with a known lower-energy valid witness.

The final category is particularly valuable because it separates an optimization obstruction from an energy model that actively favors invalid paths.

### Phase 2 qualification gate

Before interpreting the escape experiment as minima escape, require on a locked qualification set:

- At least 90% clean-valid versus clearly invalid ranking accuracy.
- At least 10% of baseline failures certified as invalid strict minima.
- At least 100 certified invalid strict minima in each of F1 and F3 across the qualification sample.
- Nontrivial GD success between 5% and 95% on the intended hard subset.
- Independently verified feasible paths for every retained scene.

If these conditions fail, report the failure mode. Continue the general optimization comparison, but withhold the specific claim about escaping learned strict minima.

---

## Phase 3 — Primary nine-arm benchmark

### 3.1 Methods

| ID | Method | Mechanism |
|---|---|---|
| M1 | `ems_gd` | Frozen energy, gradient descent |
| M2 | `ems_ula` | Frozen energy, tuned Langevin noise |
| M3 | `ems_restarts` | Tuned independent or adaptive restarts |
| M4 | `shape_hamiltonian` | Event-triggered momentum and Hamiltonian exploration |
| M5 | `probe_and_jump` | Learned nonlocal probing followed by a direct displacement |
| M6 | `isotropic_metadynamics` | Classical isotropic Gaussian hills |
| M7 | `explicit_tabu` | Explicit stored basin centers and exclusion penalties |
| M8 | `neural_metadynamics` | Learned anisotropic persistent hills |
| M9 | `evolved_nmd` | CMA-ES evolved intervention controller |

For M4, either implement and validate the published [SHAPE](https://arxiv.org/abs/2605.06868) method or label the implemented approximation `shape_inspired`. A hand-written momentum kick is a useful comparator, but cannot establish superiority over the published trained method.

Also include an independently timed geometric planner outside the nine-arm energy comparison. It provides practical context and a representation-validity check.

### 3.2 Common stagnation detector

Use a shared candidate event detector evaluated every eight accepted optimization updates.

Trigger if both hold:

```math
\frac{E_{t-8}-E_t}{\max(1,|E_{t-8}|)}<10^{-4},
```

```math
\frac{\|\nabla E_t\|_2}{\sqrt{2K}}<10^{-3}.
```

Use the original energy for detection.

Allow each method a development-only detector-threshold sensitivity sweep. The proposed controller may decline an intervention.

The expensive certification quench is an evaluator diagnostic and cannot supply free information to the deployed controller.

### 3.3 Nonlocal probes

At a stagnation event, construct a direction bank from:

- Maximum-curvature mode.
- Minimum-curvature mode.
- One learned combination of modes.
- One independently sampled spherical direction.

Obtain extreme modes using a four-step Lanczos approximation with a common initialization.

Probe both signs at four radii,

```math
r\in\{0.04,0.10,0.22,0.44\}.
```

The full bank costs 32 energy queries plus four HVPs.

For every ray record:

```math
E(z+rv)-E(z),
```

finite-difference slopes, estimated ridge location, observed drop after the ridge and distance-normalized barrier height.

The direct jump and neural memory arms receive exactly the same probe values and direction bank. Both may learn the intervention radius.

Include a strong memoryless line-search variant that chooses the best available verified candidate and performs local refinement.

### 3.4 Neural intervention

Use

```math
V_t(z)=\sum_{j=1}^{M}
a_j e^{-(t-t_j)/\tau_j}
\exp\left[-\frac12(z-\mu_j)^\top A_j(z-\mu_j)\right].
```

Parameterize

```math
A_j=\sigma_{\perp,j}^{-2}(I-U_jU_j^\top)
+U_j\operatorname{diag}(\sigma_{j,1}^{-2},\ldots)
U_j^\top.
```

Use rank one or two and orthonormal columns of $U_j$.

The controller predicts:

- Whether to intervene.
- Direction weights and signs.
- Estimated barrier distance.
- Widths.
- Height or curvature multiplier.
- Lifetime.
- Optional initial displacement.

Clamp outputs to preregistered ranges.

| Parameter | Range |
|---|---:|
| Memory capacity | 8 |
| Longitudinal width | 0.02–0.65 |
| Transverse width | 0.03–0.80 |
| Curvature multiplier | 1.05–4.0 |
| Lifetime | 8–256 charged calls |
| Initial displacement magnitude | 0–0.60 |

Train the controller using disjoint training roots and counterfactual continuations. Its scalar input features should be rotationally invariant, with direction outputs constructed from the supplied vector basis.

Offline supervision can use dense ray scans and verified future outcomes. Deployment cannot request those labels.

### 3.5 Equal oracle-call budget

Use an explicit oracle interface.

| Operation | Charged units |
|---|---:|
| Energy evaluation at one candidate | 1 |
| Joint energy and gradient at one candidate | 1 |
| One Hessian-vector product | 1 |
| One additional candidate in a batch | 1 |
| One explicit validity-oracle request | 1 |
| Exact full Hessian | $2K$ HVP units, plus any setup query |
| Rejected proposal evaluation | 1 |
| Restart candidate evaluation | 1 |

A joint gradient request cannot be reused as a free HVP. All forward evaluations required by the implementation must appear in a separate raw operation ledger.

For the main benchmark, use

```math
B_{\rm oracle}=256.
```

Report intermediate performance at 32, 64, 128 and 256 calls.

The total is a matched information budget. It does not imply equal computational cost. Therefore also publish raw forward, backward, HVP, validity and controller operation counts, and a sensitivity analysis using measured operation-cost weights.

A solver stops at a verified solution. Otherwise it may consume the entire budget, including additional restarts or refinement when it avoids an expensive intervention.

### 3.6 Equal wall-clock budget

Conduct a second, independent experiment.

- Warm up each model and implementation.
- Freeze a per-device budget on development scenes.
- Use the median time of 128 baseline GD updates plus the standard verification schedule as the calibration reference.
- Publish the resulting absolute millisecond deadline.
- Use the same deadline for every method on that device.
- Include controller computation, probes, synchronization, memory management, rejected proposals, restarts and verification.
- Exclude model loading, compilation, dataset loading and archive writing.

Use a single-scene latency track and a separate fixed-batch throughput track.

Randomize method order within scene blocks. Repeat latency measurements with three scheduling orders on a prespecified timing subset.

A solution only counts if verification completes before the deadline. Record overshoot and synchronize the device before admitting a completed result.

Results from RTX 5050, A100 and Blackwell must remain separate hardware strata. The publication comparison should use one explicitly designated primary GPU platform.

---

# 7. Ablation matrix

Avoid a combinatorial full factorial. Run targeted comparisons that isolate one mechanism.

| Block | Required variants | Question |
|---|---|---|
| Information | Local-only, global, no probes, one radius, four radii | Does nonlocal information help? |
| Direction | Random, diagonal, $\lambda_{\min}$, $\lambda_{\max}$, mixed modes, learned | Which directions matter? |
| Sign | Fixed, random, both queried | Is sign selection doing the work? |
| Intervention | Jump, isotropic hill, rank-1 hill, rank-2 hill | Does deforming energy add value? |
| Gaussian scaling | Fixed height, fixed curvature, fixed force | What property drives escape? |
| Persistence | Erase after crossing, finite decay, infinite decay | Does persistence matter? |
| Capacity | 0, 1, 4, 8, 32 | Is accumulated experience useful? |
| Write policy | Selective, periodic, every stall, random event | Is selective deposition useful? |
| Memory content | True, sham, random direction, last-only, explicit tabu | Does geometric content matter? |
| Controller | Fixed rule, analytic threshold, supervised MLP, CMA-ES | Is learning better than tuning? |
| Coordinates | Identity, SE(2), Haar, both | Is there a shortcut? |
| Energy | Analytic, E1, E2, E3, E4 | Does the conclusion depend on the backbone? |
| Transfer | $K=8$, $K=16$, arm | Does the mechanism generalize? |

Use the full locked sample for M1–M9, the local-only jump ablation and the cloning experiment.

Use a predefined secondary subset of 128 roots per family for mechanistic ablations, with all three training seeds.

Avoid selecting the winning ablation configuration on this subset and promoting it to the primary benchmark.

---

# 8. Phase 4 — The Crucial Cloning Test

This should be the strongest causal experiment in the paper.

## 8.1 Define basin membership independently of memory

Let

```math
\mathcal Q_x(z)
```

be deterministic relaxation under the original frozen energy $E_\theta(x,\cdot)$.

Assign a state to a basin using:

1. The quenched minimum.
2. A path signature relative to fixed obstacle landmarks.
3. The stationary energy value.

For the initial minimum $m_0$, classify a return when

```math
\frac{\|\mathcal Q_x(z)-m_0\|_2}{\sqrt{2K}}
< 10^{-3},
```

```math
\frac{|E(\mathcal Q_x(z))-E(m_0)|}
{\max(1,|E(m_0)|)}<10^{-6},
```

and the route signatures coincide.

Use a deterministic branch-cut crossing signature even for invalid paths, with explicit ambiguity handling near cuts.

An unconverged quench is `unknown`. A different coordinate vector alone does not establish a different basin.

Record sensitivity to the distance threshold varying by a factor of three.

## 8.2 Crossing definition

The first verified crossing is the earliest accepted post-intervention optimizer state satisfying all conditions:

- The original basin was independently certified.
- The new deterministic quench converges to a different basin.
- The candidate remains unsolved.
- An active plastic memory entry exists.
- At least 128 of the 256 charged calls remain.

Detect crossing through an offline replay of archived states, using a frozen evaluator. This avoids giving the deployed controller free basin information.

Require that a second deterministic perturbation-based quench confirms the new basin at the same state. Do not look ahead to future successful steps before identifying the crossing.

Record separately:

- Solved before crossing.
- No strict initial minimum.
- No detected crossing.
- Crossing without active memory.
- Crossing too late.
- Unknown basin membership.
- Eligible first crossing.

The screening flow diagram must be published.

## 8.3 Fork the complete computational state

At crossing, deep-copy:

- Trajectory parameters.
- Momentum and optimizer moments.
- Step schedule and trust-region state.
- Controller hidden state.
- Active memories and their ages.
- Stagnation counters.
- Random-number generator state.
- Remaining oracle budget.
- Base-energy checkpoint.
- Any cached oracle responses.

Require a deterministic state checksum before intervention.

### Four counterfactual branches

| Branch | Intervention at cloning |
|---|---|
| **Keep** | Retain all active learned hills |
| **Erase** | Set all existing hill amplitudes to zero |
| **Sham** | Preserve each hill's amplitude, age, spectrum and distance from the current state, randomize its orientation and center direction |
| **Tabu** | Replace existing hills with an explicit exclusion mechanism around the same failed basin centers |

For Sham, sample a random orthogonal transformation independently for each relative center and covariance, preserving their joint rotation and all eigenvalues.

For the cleanest mechanism test, disable new memory writes in every branch after cloning, while permitting the same future probe-and-jump controller.

Run a separate secondary experiment allowing normal future writing in all branches.

The primary test isolates past memory. The secondary test evaluates the operational policy.

Use counter-based randomness indexed by scene, fork, accepted step and operation type. Branch-specific computation must not accidentally shift the random sequence of unrelated operations.

## 8.4 Outcomes

### Co-primary conditional endpoints

Return before solution within 128 charged calls after crossing:

```math
R_i^{(m)}=
\mathbf1\{\tau_{\rm return}<\tau_{\rm solve},
\ \tau_{\rm return}\le128\}.
```

Verified solution by the original full deadline:

```math
S_i^{(m)}=
\mathbf1\{\tau_{\rm solve}\le B_{\rm original}\}.
```

Report paired effects:

```math
\Delta_{\rm return}
=
P(R^{\rm comparator}=1)-P(R^{\rm keep}=1),
```

```math
\Delta_{\rm solve}
=
P(S^{\rm keep}=1)-P(S^{\rm comparator}=1).
```

Positive differences favor retained memory.

A solution occurring before a return is a competing event. Report cumulative incidence of return and solve, plus the joint counts of returned, solved, neither and unresolved.

### Unconditional endpoint

For the complete screening population, evaluate the four policies with an identical pre-crossing prefix and the specified intervention whenever an eligible crossing occurs.

Noncrossers remain in the denominator and retain their observed common-policy outcomes.

For a common prefix with crossing probability $p_C$,

```math
\Delta_{\rm unconditional}
=
p_C\Delta_{\rm conditional},
```

provided the policies are identical outside the eligible fork.

A 10-point conditional benefit at a 20% crossing rate is a two-point population benefit. Publish both.

Never compare the survivors of independently run policies as though they had been cloned from the same state.

## 8.5 Sample size and power

For paired binary outcomes let

```math
p_{10}=P(\text{Keep succeeds, comparator fails}),
```

```math
p_{01}=P(\text{Keep fails, comparator succeeds}),
```

```math
q=p_{10}+p_{01},\qquad
\delta=p_{10}-p_{01}.
```

The required sample depends strongly on discordance $q$.

I calculated power by summing the exact conditional two-sided McNemar rejection probability over

```math
M\sim\operatorname{Binomial}(N,q)
```

with

```math
X\mid M\sim
\operatorname{Binomial}\left(M,\frac12+\frac{\delta}{2q}\right).
```

For conservative planning, use the first Holm threshold for 32 planned tests,

```math
\alpha_{\rm planning}=0.05/32.
```

### Required independent eligible forks

| Discordance | True paired advantage | 80% power | 90% power |
|---:|---:|---:|---:|
| 20% | 5 pp | 1,304 | 1,596 |
| 30% | 5 pp | 1,952 | 2,395 |
| 40% | 5 pp | 2,595 | 3,188 |
| 30% | 7 pp | 998 | 1,221 |
| 30% | 8 pp | 763 | 933 |
| 40% | 8 pp | 1,018 | 1,247 |
| 30% | 10 pp | 488 | 595 |

**Recommended primary cloning target: 1,536 independent eligible roots.**

At $q=0.30$:

- 8 pp true effect gives approximately 99.5% power.
- 7 pp gives approximately 96.7%.
- 5 pp gives approximately 64.8%.

For an additional five-point minimum observed-effect requirement, power for an eight-point true advantage remains approximately 98.6%.

These are individual contrast powers. They do not guarantee simultaneous success of all six cloning tests.

### Screening plan

Prespecify 8,192 independent OOD screening roots, sampled from an equal-probability mixture of F1, F3 and F6.

At 20% eligibility, the probability of obtaining at least 1,536 eligible roots is approximately 99.8%, assuming independent eligibility.

Use the first eligible crossing per root. Assign the primary energy seed and twin member using a precommitted random mapping.

Determine eligibility before examining branch outcomes.

If fewer than 1,536 roots qualify, report the actual number and attained sensitivity. Do not loosen eligibility criteria after observing results.

A stronger optional paper tier targets 3,072 eligible roots if the expected effect of persistence is only five percentage points.

---

# 9. Phase 5 — CMA-ES plasticity and robot-arm transfer

## 9.1 Evolved controller

The evolutionary question is whether a controller conditioned on observed geometry outperforms an equally tuned constant policy.

Use invariant inputs such as:

1. Log gradient norm.
2. Log largest curvature.
3. Signed smallest curvature.
4. Estimated condition number.
5. Best observed nonlocal energy drop.
6. Estimated barrier distance.
7. Probe asymmetry.
8. Recent stagnation duration.
9. Distance to the nearest stored center.
10. Remaining budget fraction.

Outputs:

- Write probability or trigger threshold.
- Gaussian width multiplier.
- Curvature multiplier.
- Decay lifetime.
- Jump magnitude.
- Mixing coefficient between direct motion and persistent deformation.

A $10\rightarrow6\rightarrow6$ tanh network has 108 parameters including biases.

For a more economical primary evolutionary run, evolve a six-output linear controller with 66 parameters and retain the MLP as an extension.

Use [CMA-ES](https://arxiv.org/abs/1604.00772) with:

- Population 24.
- Parent count 12.
- Initial standard deviation 0.3.
- 80 generations.
- Three independent evolutionary seeds.
- 192 matched episode evaluations per candidate per generation.
- Common random numbers within a generation.
- Fresh stratified roots across generations.

That is 368,640 training evaluations per evolutionary run, or 1,105,920 across three seeds. Treat this as a substantial offline compute commitment and profile its feasibility before launch.

### Heterogeneous fitness distribution

Balance F2, F4 and F5 across:

- Three difficulty levels.
- Short and long budgets.
- Different initial perturbation scales.
- Contrasting barrier widths.
- Single-stall and recurrent-stall trajectories.

Keep the primary held-out families inaccessible.

Define

```math
J=
0.65\,\overline S+
0.20\,S_{\rm worst\ stratum}
-0.10\,\overline{\min(T/B,1)}
-0.05\,\overline R.
```

Use fixed stratification and means, with return measured by a predeclared inexpensive training proxy or offline evaluator. Charge all deployed information normally.

### Essential evolutionary comparators

- Best constant controller optimized by CMA-ES.
- Fixed analytical rule.
- State-conditioned controller.
- State-conditioned controller with shuffled inputs.
- Controller trained on a homogeneous distribution.
- Controller trained on the heterogeneous distribution.

Match the total search-evaluation budget between the evolved constant and state-dependent controllers.

Archive the learned action distribution by difficulty. If the evolved policy collapses to nearly constant outputs, report that outcome directly.

Freeze M9 before opening the primary test set. Operationally, Phase 5 controller fitting must finish before the Phase 3 locked evaluation that includes M9.

## 9.2 Six-DOF planar arm

Define

```math
q\in[-\pi,\pi)^6,
```

with link lengths

```math
\ell=(0.30,0.25,0.20,0.16,0.12,0.10)\text{ m}.
```

Forward kinematics:

```math
p_j(q)=
\sum_{k=1}^{j}\ell_k
\begin{bmatrix}
\cos(\sum_{i=1}^{k}q_i)\\
\sin(\sum_{i=1}^{k}q_i)
\end{bmatrix}.
```

Represent links as capsules with radius 0.015 m. Check nonadjacent self-collisions and workspace obstacles.

Use eight interior joint configurations:

```math
Z\in\mathbb R^{8\times6},
\qquad d=48.
```

Fix the start and goal configurations, rather than evaluating goal end-effector reachability alone.

### Continuous collision certification

Interpolate using consistently unwrapped joint angles.

For each segment, bound the motion of every link by

```math
L_j=
\sum_{k=1}^{j}
\ell_k\sum_{i=1}^{k}|\Delta q_i|.
```

Use recursive interval subdivision with clearance lower bounds derived from this displacement bound. For self-collision, combine bounds from both relevant links.

Accept an interval only when the lower bound is positive. Reject unresolved intervals at the maximum subdivision depth.

Dense sampled checks provide diagnostics, but do not certify swept-volume clearance.

### Transfer tiers

| Tier | Energy | Controller |
|---|---|---|
| T1 | Analytic arm energy | Frozen planar controller |
| T2 | Separately trained arm EqM | Frozen planar controller |
| T3 | Separately trained arm EqM | Controller adapted on arm training roots |
| T4 | Separately trained arm EqM | Controller fitted from scratch |

T1 tests transfer of intervention logic. T2 tests controller transfer across learned landscapes. T3 and T4 quantify the benefit of adaptation.

Use angular tangent-space coordinates for intervention directions. Any concealed orthogonal reparameterization must be applied to an unwrapped local chart, with physical periodicity restored by the oracle.

Paper target: 1,536 independent arm test roots, balanced across three environment difficulties, with the same nine energy-search methods.

---

# 10. Statistical analysis

## 10.1 Primary measurements

| Metric | Definition |
|---|---|
| Verified solve rate | Fraction of all eligible test instances solved before the deadline |
| Oracle RMST | Mean restricted calls to first verified solution |
| Wall-clock RMST | Mean restricted time to first verified solution |
| Return incidence | Return to the original basin before solution |
| First-crossing rate | Fraction reaching an independently confirmed different basin |
| Path length | $\sum_i\lVert p_{i+1}-p_i \rVert_2$ |
| Smoothness | $(K+1)^3\sum_i\lVert p_{i+1}-2p_i+p_{i-1} \rVert^2$ |
| Clearance | Minimum continuous obstacle distance minus robot radius |
| Curvature change | $\lambda_{\min}(H_{\rm after})-\lambda_{\min}(H_{\rm before})$ |
| Intervention efficiency | Verified escapes or solves per intervention and per charged cost |

The smoothness normalization allows comparisons across different waypoint counts under uniform path parameterization.

Measure Hessians at the identical state immediately before and immediately after adding the potential.

For a centered Gaussian,

```math
H_{\rm after}=H_{\rm before}-aA.
```

Also report the selected-direction Rayleigh quotient and the number of negative eigenvalues.

A negative eigenvalue is a mechanism measurement. It does not certify geometric escape.

## 10.2 RMST and survival

For deadline $\tau$,

```math
\operatorname{RMST}(\tau)=
\int_0^\tau \widehat S(t)\,dt.
```

With a common administrative deadline and complete observation,

```math
\widehat{\operatorname{RMST}}=
\frac1N\sum_{i=1}^N\min(T_i,\tau).
```

Failures receive the full horizon.

Plot solve incidence and survival with paired cluster-bootstrap confidence bands. Use separate plots for oracle calls and wall-clock time.

Never compute a headline average solution time using only successful runs.

For path quality:

- Report paired quality on jointly solved roots.
- Report all-success distributions separately.
- Include the fraction solving within prespecified length and clearance limits over the complete sample.

This prevents methods that solve only easy scenes from receiving inflated quality credit.

## 10.3 Primary sample

Use **3,072 independent scene roots** for the locked primary experiment.

Allocate 512 roots to each family.

Evaluate both twin members, yielding 3,584 physical instances before training-seed replication.

For each physical instance, evaluate:

- Three trained energy seeds.
- Nine search methods.
- Two independently executed budget regimes.

This yields 193,536 primary method-instance executions before supplementary search repetitions and ablations.

For the confirmatory single-pair power contract, preassign one primary training seed, one search seed and one twin member per root. Use the complete repeated data for the multiseed estimates and sensitivity analysis.

At $q=0.30$, the 3,072-root design has approximately 97.0% individual power for a five-point advantage under the conservative 32-test planning threshold.

At $q=0.40$, it has approximately 88.5%.

The 1,536-root OOD subset has less precision. Report OOD confidence intervals explicitly.

## 10.4 Bootstrap

Use 10,000 paired, stratified, root-level bootstrap replicates.

For each replicate:

1. Resample roots with replacement within family and difficulty.
2. Carry all methods, seeds, twins and budget regimes together.
3. Compute each method's root-level mean.
4. Compute equally weighted family means.
5. Compute paired differences.
6. Save the complete replicate vector for every comparison.

Report percentile 95% intervals, alongside multiplicity-adjusted tests.

Training-seed uncertainty requires separate treatment. Three seeds support descriptive seed sensitivity and conditional scene inference. They provide weak evidence about the population of possible training runs.

Publish all three seed-level results and leave-one-training-seed-out estimates.

## 10.5 Multiplicity

Declare exactly 32 confirmatory tests before opening results.

| Comparison family | Tests |
|---|---:|
| M8 versus each of the other eight methods, two budgets | 16 |
| M5 versus M1–M4, two budgets | 8 |
| M5 versus its local-information-only counterpart, two budgets | 2 |
| Keep versus Erase, Sham and Tabu, two cloning endpoints | 6 |
| **Total** | **32** |

Use two-sided paired tests with Holm–Bonferroni familywise error rate 0.05.

For the primary randomized single-observation-per-root comparisons, use exact paired McNemar tests where the sampling contract supports them, and a stratified paired score or randomization analysis for the fixed family quotas.

For the full repeated design use root-clustered inference. Do not feed replicated twin and training-seed rows directly into McNemar's test.

Ablations, transfer and subgroup results remain secondary unless separately preregistered.

RMST and quality measurements support interpretation. If promoted to confirmatory claims, expand the testing family and recompute power before releasing the test set.

---

# 11. Preregistered decision tree

Set all practical effect thresholds before inspecting the locked outcomes.

The proposed thresholds below are design decisions.

## Gate A — Benchmark integrity

The flagship claim requires:

- Passing the certified local leakage audit.
- Passing independent continuous validity verification.
- No train/test root overlap.
- Complete budget accounting.
- Evidence of genuine invalid local minima.
- Fixed diagonal performance within five percentage points of the spherical-direction null on the transformed audit, assessed with paired uncertainty.
- Positive-control evidence that nonlocal observations distinguish the twins.

If a gate fails, state which claim is invalidated and preserve the results as diagnostic evidence.

## Outcome A — Persistent Neural Metadynamics

Declare the primary persistence contribution supported only if all of the following hold.

1. M8 improves verified solve rate over M5 by at least **3 percentage points** under both budgets, with Holm-adjusted $p<0.05$.
2. M8 improves over M1–M4, M6 and M7 under both budgets, with adjusted significance and positive practical effects.
3. Keep improves conditional solve rate over Erase and Sham by at least **5 percentage points**.
4. Keep reduces return incidence versus Erase and Sham by at least **5 percentage points**.
5. Cloning superiority survives multiplicity correction.
6. Keep improves over explicit Tabu on at least one cloning endpoint without practically meaningful deterioration on the other.
7. The M8 versus M5 OOD effect is positive on the aggregate held-out families and on at least two of the three energy seeds.
8. Path quality does not deteriorate by more than 5% in median paired path length or by more than 1 cm in median clearance, with uncertainty reported.

M9 is a separate evolutionary extension. M8 need not outperform M9 to support persistence.

If Keep beats Erase but loses to explicit Tabu, the supported contribution is persistent avoidance. A specifically neural memory advantage remains unestablished.

## Outcome B — Nonlocal Barrier Probing

Declare a nonlocal probing contribution when:

- M5 beats M1–M4 by at least three percentage points under both budgets.
- M5 beats its matched local-only ablation.
- Nonlocal probes predict the correct twin branch above chance on unseen roots.
- M8 fails to establish a material advantage over M5.
- The cloning test fails to establish the required incremental persistence benefit.

For a positive claim that jumping is practically as good as memory, require the upper adjusted confidence bound for

```math
S_{\rm M8}-S_{\rm M5}
```

to fall below a preregistered three-point noninferiority margin.

A nonsignificant difference alone is inconclusive.

A suitable paper title in this outcome would be:

**Learning Nonlocal Barrier Geometry for Energy-Based Search**

## Outcome C — Negative or inconclusive result

Use this outcome when:

- Nonlocal methods fail to beat equally tuned simpler search.
- An apparent benefit disappears under hidden orthogonal transformations.
- An apparent benefit disappears under matched computation.
- Neural adaptation loses to the tuned constant controller.
- The learned energy does not develop the required failure modes.
- Cloning intervals remain too wide to distinguish practically important benefits.

Report negative and underpowered outcomes separately.

The analytical limitation, controlled twin benchmark and counterfactual methodology can remain valid contributions even if the learned controller loses.

---

# 12. Proposed configuration presets

The configuration contract below is intended for direct implementation. The names are proposed because the repository did not yet have a complete configuration schema during inspection.

Smoke and development runtimes are engineering targets. They require a measured RTX 5050 throughput pilot before they can be guaranteed.

## `configs/smoke.yaml`

```yaml
schema_version: 1
preset: smoke
seed: 1701
target_runtime_s: 115
device: cuda
precision: float32
audit_precision: float64

scene:
  families: [u_trap, narrow, nested, deceptive, asymmetric, twins]
  waypoints: 8
  robot_radius: 0.025
  roots_per_family: 2
  train_roots: 128
  validation_roots: 24
  rotation: true
  reflection: true
  hidden_orthogonal: true
  twin_radius: 0.08
  sensor_radius: 0.18
  knn: 8

energy:
  variants: [local_eqm_cl]
  seeds: [11]
  width: 48
  depth: 2
  heads: 4
  ff_mult: 2
  batch_size: 16
  updates: 32
  lr: 0.0002
  eqm_lambda: 1.0
  contrastive_beta: 0.1
  negatives: 1
  max_grad_norm: 1.0

phase0:
  sigma_points: 41
  alpha_points: 31
  numerical_ode_cases: 12

sat:
  mode: fixture
  sizes: [64]
  formulas_per_size: 4
  search_seeds: [1]

benchmark:
  methods:
    - ems_gd
    - ems_ula
    - ems_restarts
    - shape_hamiltonian
    - probe_and_jump
    - isotropic_metadynamics
    - explicit_tabu
    - neural_metadynamics
    - evolved_nmd
  budgets: [oracle, wall]
  oracle_calls: 32
  wall_ms: 60
  search_seeds: [101]
  lanczos_steps: 2
  probe_radii: [0.08, 0.30]
  probe_directions: 2
  memory_capacity: 2

audit:
  twin_perturbations: 4
  full_hessian_roots: 2

cloning:
  mode: analytic_fixture
  target_forks: 4
  post_crossing_calls: 16

evolution:
  mode: wiring_test
  population: 4
  generations: 1
  episodes_per_candidate: 4

arm:
  mode: fixture
  roots: 2

statistics:
  bootstrap_replicates: 100
  confirmatory: false
```

Smoke checks data flow, derivative correctness, budget enforcement, clone identity and verifier behavior. Its small training run has no scientific interpretation.

## `configs/dev.yaml`

```yaml
schema_version: 1
preset: dev
seed: 1702
target_runtime_s: 900
device: cuda
precision: float32
audit_precision: float64

scene:
  families: [u_trap, narrow, nested, deceptive, asymmetric, twins]
  train_families: [narrow, deceptive, asymmetric]
  ood_families: [u_trap, nested, twins]
  waypoints: 8
  robot_radius: 0.025
  roots_per_family: 12
  train_roots: 2048
  validation_roots: 256
  rotation: true
  reflection: true
  hidden_orthogonal: true
  twin_radius: 0.08
  sensor_radius: 0.18
  knn: 8

energy:
  variants: [local_eqm_cl, global_eqm_cl]
  seeds: [11]
  width: 64
  depth: 3
  heads: 4
  ff_mult: 2
  batch_size: 32
  updates: 600
  lr: 0.0002
  eqm_lambda: 1.0
  contrastive_beta: 0.1
  negatives: 2
  max_grad_norm: 1.0
  ema: 0.999

phase0:
  sigma_points: 151
  alpha_points: 101
  numerical_ode_cases: 128

sat:
  mode: diagnostic
  sizes: [64, 96, 128]
  formulas_per_size: 20
  search_seeds: [1, 2]

benchmark:
  methods:
    - ems_gd
    - ems_ula
    - ems_restarts
    - shape_hamiltonian
    - probe_and_jump
    - isotropic_metadynamics
    - explicit_tabu
    - neural_metadynamics
    - evolved_nmd
  budgets: [oracle, wall]
  oracle_calls: 96
  wall_ms: 100
  search_seeds: [101]
  lanczos_steps: 3
  probe_radii: [0.06, 0.16, 0.36]
  probe_directions: 3
  memory_capacity: 4
  batch_oracle_scenes: 32

audit:
  twin_perturbations: 16
  full_hessian_roots: 12
  orthogonal_draws: 2

cloning:
  mode: screened
  screening_roots: 96
  target_forks: 16
  post_crossing_calls: 48
  disable_future_writes: true

evolution:
  mode: pilot
  population: 8
  generations: 4
  episodes_per_candidate: 12

arm:
  mode: analytic_transfer
  roots: 12

statistics:
  bootstrap_replicates: 1000
  confirmatory: false
```

The development preset should report actual throughput and projected publication GPU-hours. If necessary, separate training and evaluation into cached stages to meet the local runtime target.

## `configs/paper.yaml`

```yaml
schema_version: 1
preset: paper
seed: 1703
device: cuda
precision: float32
audit_precision: float64
deterministic_audit: true

scene:
  families: [u_trap, narrow, nested, deceptive, asymmetric, twins]
  train_families: [narrow, deceptive, asymmetric]
  ood_families: [u_trap, nested, twins]
  difficulty: [easy, medium, hard]
  waypoints: 8
  transfer_waypoints: 16
  robot_radius: 0.025
  clearance_epsilon: 0.00001
  train_roots: 60000
  validation_roots: 6000
  qualification_roots_per_family: 512
  test_roots_per_family: 512
  ablation_roots_per_family: 128
  representation_audit_roots_per_family: 128
  demonstrations_per_root: 4
  rotation: true
  reflection: true
  hidden_orthogonal: true
  twin_radius: 0.08
  sensor_radius: 0.18
  knn: 8

energy:
  variants:
    - local_eqm
    - local_eqm_cl
    - global_eqm
    - global_eqm_cl
  primary: local_eqm_cl
  seeds: [11, 23, 47]
  width: 128
  depth: 4
  heads: 4
  ff_mult: 3
  activation: silu
  energy_head: squared_norm
  batch_size: 256
  microbatch_size: 32
  updates: 100000
  optimizer: adamw
  lr: 0.0002
  weight_decay: 0.01
  eqm_lambda: 1.0
  contrastive_beta: 0.1
  negatives: 4
  max_grad_norm: 1.0
  ema: 0.999
  checkpoint_every: 1000
  select_on: validation_only

phase0:
  sigma_points: 401
  sigma_range: [0.08, 1.25]
  alpha_points: 301
  alpha_range: [0.5, 4.0]
  kappa: [0.1, 1.0, 10.0]
  normalized_steps: [0.01, 0.05, 0.2]
  perturbations: [0.000001, 0.001, 0.01]
  numerical_ode_cases: 4096

sat:
  mode: archived_and_reproduction
  sizes: [64, 96, 128, 192, 256]
  formulas_per_size: [300, 300, 300, 300, 60]
  cpu_ms: [0.15, 0.40, 1.0, 3.0, 6.0]
  flip_limits: [400, 1200, 3000, 9000, 18000]
  search_seeds: [1, 2, 3, 4, 5, 6]
  clause_ratio: 4.26
  independent_verification: true

benchmark:
  methods:
    - ems_gd
    - ems_ula
    - ems_restarts
    - shape_hamiltonian
    - probe_and_jump
    - isotropic_metadynamics
    - explicit_tabu
    - neural_metadynamics
    - evolved_nmd
  budgets: [oracle, wall]
  oracle_calls: 256
  oracle_checkpoints: [32, 64, 128, 256]
  wall_budget: calibrated
  wall_reference_gd_steps: 128
  wall_calibration_roots: 256
  latency_batch_size: 1
  throughput_batch_size: 64
  search_seeds: [101]
  repeated_search_seeds: [101, 103, 107, 109]
  repeated_search_subset_per_family: 128
  lanczos_steps: 4
  probe_radii: [0.04, 0.10, 0.22, 0.44]
  probe_directions: 4
  both_signs: true
  memory_capacity: 8
  stagnation_window: 8
  stagnation_energy: 0.0001
  stagnation_grad_rms: 0.001

audit:
  twin_perturbations: 64
  energy_tolerance: 1.0e-10
  gradient_tolerance: 1.0e-9
  hessian_tolerance: 1.0e-8
  orthogonal_draws: 4
  quench_max_calls: 256
  min_grad_rms: 1.0e-5
  min_eig_relative: 1.0e-6
  perturbation_requenches: 32
  minimum_recoveries: 30

cloning:
  mode: first_verified_crossing
  screening_roots: 8192
  target_forks: 1536
  families: [u_trap, nested, twins]
  branches: [keep, erase, sham, tabu]
  minimum_remaining_calls: 128
  return_horizon_calls: 128
  basin_distance_rms: 0.001
  basin_energy_relative: 0.000001
  disable_future_writes: true
  secondary_online_writes: true
  one_fork_per_root: true

evolution:
  algorithm: cma_es
  controller: linear_10_6
  seeds: [131, 137, 139]
  population: 24
  parents: 12
  generations: 80
  initial_sigma: 0.3
  episodes_per_candidate: 192
  matched_constant_control: true
  heterogeneous: true

arm:
  dof: 6
  waypoints: 8
  link_lengths: [0.30, 0.25, 0.20, 0.16, 0.12, 0.10]
  link_radius: 0.015
  roots: 1536
  self_collision: true
  continuous_verification: true
  transfer_tiers: [T1, T2, T3, T4]

statistics:
  independent_unit: scene_root
  bootstrap_replicates: 10000
  bootstrap_seed: 88731
  confidence: 0.95
  alpha: 0.05
  correction: holm
  confirmatory_tests: 32
  minimum_main_effect_pp: 3
  minimum_clone_effect_pp: 5
  jump_noninferiority_margin_pp: 3
  confirmatory: true

archive:
  raw_trials: true
  checkpoint_hashes: true
  geometry_hashes: true
  budget_ledgers: true
  clone_state_hashes: true
  atomic_shards: true
  resumable: true
```

The 8 GB local implementation should use gradient accumulation, short sequences and microbatching. For EqM, compare mixed-precision results against FP32 derivatives before enabling AMP in publication training. Attention kernels must support the required second-order differentiation.

---

# 13. Publication figures

Follow the archived-result approach used in [Fin-JEPA’s figure generator](D:/dev/fin-jepa/paper/generate_figures.py).

The proposed `paper/generate_figures.py` should perform no training, optimization, scene generation or opportunistic selection. Every plotted curve, geometry, trajectory and interval comes from archived JSON.

## Figure 1 — Identical curvature, different escape

**Working title:** *Local instability does not determine barrier crossing.*

Four panels:

- **A.** Three $E_b$ profiles sharing the same Hessian and different barrier locations.
- **B.** Modified profiles at $\sigma/b=0.25,0.30,0.395976,0.60$, marking the spurious minimum.
- **C.** Two-dimensional $(\sigma/b,\alpha)$ phase diagram with the exact analytic boundary overlaid on numerical classifications.
- **D.** Triple-well Keep and Erase trajectories under identical disturbances.

Mark the analytical threshold and finite-step discrepancy region.

Inputs: `phase0_threshold.json`, `phase0_profiles.json`, `phase0_return.json`.

## Figure 2 — Geometric Twins and the information barrier

**Working title:** *Identical local observations conceal opposite escape directions.*

- **A–B.** True physical twin scenes with common starting trajectory, cropped sensing region and differing remote closures.
- **C.** Local versus global energy, gradient and Hessian differences on logarithmic axes.
- **D.** Correct-branch prediction versus maximum probe radius.
- **E.** Fixed diagonal, random direction and learned direction under identity, SE(2), Haar and combined transformations.

Show the 50% branch-prediction reference explicitly.

Inputs: `twins_geometry.json`, `twins_leakage.json`, `coordinate_controls.json`.

## Figure 3 — Learned energy landscapes and actual trajectory escapes

**Working title:** *Search failures on learned continuous planning energies.*

Use a row for each of three held-out scenes:

1. Rotated U-trap.
2. Nested S-corridor.
3. Geometric Twin.

Columns:

- Initial stalled trajectory.
- Direct probe-and-jump.
- Isotropic metadynamics.
- Persistent Neural Metadynamics.

Draw physical $x,y$ coordinates, actual robot radius, continuous path segments, start, goal and active collision regions.

Show a sequence of accepted trajectories with decreasing opacity. Mark intervention and crossing locations.

A compact additional panel shows the proportions of strict minima, saddles, flat points and unconverged failures.

Choose scenes by a deterministic hash-based rule within prespecified strata. Include failures of the proposed method in the extended figure set.

**No PCA projection should be presented as the physical energy landscape.** Any energy visualization must specify its actual two-dimensional affine slice.

Inputs: `phase2_minima.json`, `physical_trajectories.json`.

## Figure 4 — Nine-arm compute frontier

**Working title:** *Verified planning performance under matched computational budgets.*

- **A.** Solve rate versus oracle calls.
- **B.** Solve rate versus wall-clock milliseconds.
- **C.** Restricted mean time versus solve rate.
- **D.** Six-family effect matrix for M8 against M5 and M7.

Use all nine methods with consistent markers. Draw Pareto envelopes over observed operating points.

Add paired confidence intervals and separate GPU labels.

A method cannot claim dominance solely from an oracle-efficient point if it loses the wall-clock comparison.

Inputs: `benchmark_oracle.json`, `benchmark_wall.json`, `benchmark_bootstrap.json`.

## Figure 5 — The Crucial Cloning Test

**Working title:** *Does retaining the deformation change what happens after escape?*

This is the centerpiece.

- **A.** A common procedural trajectory branching at the first independently verified crossing.
- **B.** Cumulative incidence of return for Keep, Erase, Sham and Tabu.
- **C.** Paired forest plot for the reduction in return incidence.
- **D.** Paired forest plot for verified solve-rate improvement.
- **E.** Screening funnel and conditional versus unconditional effects.

Forest plots contain the overall estimate and F1, F3, F6 estimates, with zero and practical-effect reference lines.

Print the eligible denominator beside every estimate.

Inputs: `clone_screening.json`, `clone_trials.json`, `clone_effects.json`.

## Figure 6 — Evolution, heterogeneity and embodiment transfer

**Working title:** *When does adaptive plasticity generalize?*

- **A.** CMA-ES validation fitness across generations and evolutionary seeds.
- **B.** Constant versus adaptive controller performance by difficulty.
- **C.** Empirical intervention width and lifetime against observed barrier geometry.
- **D.** Actual six-joint robot-arm configurations along verified trajectories.
- **E.** Paired effect estimates for $K=8$, $K=16$, frozen arm transfer and adapted arm transfer.

Separate evolutionary training fitness from locked test performance.

Inputs: `cma_history.json`, `controller_behavior.json`, `transfer_k16.json`, `arm_transfer.json`.

### Graphics standards

- Vector PDF and SVG.
- Embedded TrueType fonts.
- Approximately 8–9 pt final text.
- Consistent colorblind-safe palette.
- Identical physical scale within scene comparisons.
- Equal aspect ratio for trajectories and robot configurations.
- Solid lines for measured results, dashed lines for analytic references.
- Explicit uncertainty and denominators.
- No fabricated interpolation through missing results.

---

# 14. Archive and reproducibility contract

Recommended structure:

```text
results/
  manifest.json
  preregistration.json
  phase0_threshold.json
  phase0_profiles.json
  phase0_return.json
  phase1_sat_historical.json
  phase1_sat_reproduction.json
  phase2_training.json
  phase2_minima.json
  twins_geometry.json
  twins_leakage.json
  coordinate_controls.json
  benchmark_oracle.json
  benchmark_wall.json
  benchmark_bootstrap.json
  physical_trajectories.json
  clone_screening.json
  clone_trials.json
  clone_effects.json
  cma_history.json
  controller_behavior.json
  transfer_k16.json
  arm_transfer.json
  verification.json
  shards/
```

Each raw trial must include at least:

```json
{
  "schema_version": 1,
  "root_id": "nested_000042",
  "family": "nested",
  "difficulty": "hard",
  "variant": "haar_se2",
  "waypoints": 8,
  "energy_seed": 11,
  "search_seed": 101,
  "method": "neural_metadynamics",
  "budget_kind": "oracle",
  "budget_limit": 256,
  "verified": null,
  "first_solution_call": null,
  "first_solution_ms": null,
  "energy_queries": null,
  "gradient_queries": null,
  "hvp_queries": null,
  "validity_queries": null,
  "initial_basin_id": null,
  "first_crossing_call": null,
  "first_return_call": null,
  "path_length": null,
  "minimum_clearance": null,
  "smoothness": null,
  "checkpoint_sha256": null,
  "geometry_sha256": null,
  "config_sha256": null,
  "source_revision": null
}
```

The null values here are schema placeholders. Completed archives must distinguish real failures, unavailable measurements and incomplete runs.

Require the following independent verification steps before generating publication figures.

1. Validate checksums and immutable split membership.
2. Recompute all verified solutions from archived coordinates.
3. Recompute every oracle ledger.
4. Replay at least 1% of deterministic episodes, stratified by method and family.
5. Replay clone prefixes and compare state hashes.
6. Recompute the analytical phase boundary independently.
7. Recompute all primary statistics from raw trials.
8. Confirm that figure values match archived aggregate tables.
9. Fail figure generation if required results are incomplete or internally inconsistent.

Use atomic, resumable shards on Colab. A suspended session must not silently overwrite an earlier checkpoint or change the test population.

---

## Final recommendation

The highest-value contribution is the combination of three experiments:

1. **A controlled information barrier** in which local observations provably cannot identify the correct exit.
2. **A learned nonlocal search policy** tested against equally informed, equally budgeted alternatives.
3. **A counterfactual persistence experiment** in which the computational state is identical at the moment memory is retained or removed.

I would prioritize the certified twins, the strong probe-and-jump comparator, and the cloning test before investing heavily in evolutionary optimization or arm transfer.

Those three experiments determine whether the central idea deserves the name *Neural Metadynamics*. They also leave a scientifically defensible result if the strongest contribution turns out to be learned barrier probing.

