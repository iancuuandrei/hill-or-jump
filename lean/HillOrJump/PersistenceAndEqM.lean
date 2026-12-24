import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Module

/-!
# Theorem 2 & Propositions 4.2–4.6 — Persistence, Corridor Interference, EqM, SE(2), Tilt & Fisher Info

Machine-checked Lean 4 formalization of Sections 2 and 4 of `docs/MATHEMATICAL_MODEL.md`
plus the information-geometric Fisher identity for online Adaptive Forgetting:
- **Theorem 2(ii):** A deterministic memoryless transition map trapped in a 2-cycle (`T A = B`,
  `T B = A`) never reaches the goal `G` at any finite step budget `n`.
- **Theorem 2(iii.3):** Exact uniqueness and tight two-sided bounds on the retention threshold
  `U(r₂) - U(A) ≤ a_c ≤ (U(r₂) - U(A)) / (1 - h(B))`.
- **Theorem 2(v):** Exact narrow-passage interference threshold `σ_max` — a transverse
  corridor equilibrium remains inside `(0, w]` whenever `σ ≤ σ_max`, and the wall force
  exceeds `k w` iff `σ > σ_max`.
- **Proposition 4.2(1):** Exact EqM target identity `y_γ - y = (1 - γ)(m + ε - y)` and
  equivalence with the reversed-`γ` implementation in `losses/eqm_loss.py`.
- **Proposition 4.3 (Contrastive Margin):** Exact separation bound
  `E⁻ - E⁺ ≥ -log(exp(ϱ) - 1) > 0` whenever the contrastive loss `ϱ < log 2`.
- **Proposition 4.4 (SE(2) Invariance):** Exact invariance of all four canonical trajectory &
  obstacle geometric invariants (`‖c - z‖²`, `‖e‖²`, `(c - z)·e`, `(c - z) × e`) under every
  2D rigid motion `(R_θ, τ) ∈ SE(2)`.
- **Proposition 4.5(1) (Exponential Tilt Covariance Identity):** Exact finite-space derivative
  `d/dλ E_{p_λ}[Q] = -Cov_{p_λ}(Q, R)` at every `λ ∈ ℝ`.
- **Proposition 4.6 (Fisher Information of Adaptive Memory Retention):** For
  `p_λ(i) ∝ p_i exp(-β λ B_i)`, `d²/dλ² log Z(λ) = β² Var_{p_λ}[B] = I(λ) ≥ 0`.
-/

namespace HillOrJump.PersistenceAndEqM

open Real Set Finset

/-! ### Theorem 2(ii) — Memoryless Deterministic Cycle Impossibility -/

/-- **Theorem 2(ii):** Under any deterministic memoryless rule `T` with `T A = B` and `T B = A`,
if `A ≠ G` and `B ≠ G`, then `T^[n] A ≠ G` for every step budget `n : ℕ`. -/
theorem theorem_2_memoryless_two_cycle_never_reaches_goal
    {State : Type*} (T : State → State) {A B G : State}
    (hAB : T A = B) (hBA : T B = A) (hAG : A ≠ G) (hBG : B ≠ G) :
    ∀ n : ℕ, T^[n] A ≠ G := by
  have horbit : ∀ n : ℕ, T^[n] A = A ∨ T^[n] A = B := by
    intro n
    induction n with
    | zero => left; rfl
    | succ k ih =>
      rw [Function.iterate_succ_apply']
      rcases ih with hA | hB
      · right; rw [hA, hAB]
      · left; rw [hB, hBA]
  intro n
  rcases horbit n with hA | hB
  · rw [hA]; exact hAG
  · rw [hB]; exact hBG

/-! ### Theorem 2(iii.3) — Retention Threshold Uniqueness & Two-Sided Bounds -/

/-- **Theorem 2(iii.3):** Given `U_A < U_r2`, `h_B < 1`, and a ridge-height envelope
`M(a)` satisfying `U_r2 ≤ M(a) ≤ U_r2 + a h_B` and `M(a₂) - M(a₁) ≤ (a₂ - a₁) h_B` for `a₁ ≤ a₂`:
1. The excess `Δ(a) = U_A + a - M(a)` is strictly increasing with slope `≥ 1 - h_B > 0`,
   so any solution `a_c` of `Δ(a_c) = 0` is **unique**.
2. Every solution `a_c` obeys `U_r2 - U_A ≤ a_c ≤ (U_r2 - U_A) / (1 - h_B)`. -/
theorem theorem_2_retention_threshold_bounds
    {U_A U_r2 h_B : ℝ} (hB_lt1 : h_B < 1)
    (M : ℝ → ℝ)
    (hM_lb : ∀ a, 0 ≤ a → U_r2 ≤ M a)
    (hM_ub : ∀ a, 0 ≤ a → M a ≤ U_r2 + a * h_B)
    (hM_lip : ∀ a₁ a₂, a₁ ≤ a₂ → M a₂ - M a₁ ≤ (a₂ - a₁) * h_B) :
    (∀ a₁ a₂, a₁ < a₂ → U_A + a₁ - M a₁ < U_A + a₂ - M a₂) ∧
    (∀ a_c, 0 ≤ a_c → U_A + a_c = M a_c →
      U_r2 - U_A ≤ a_c ∧ a_c ≤ (U_r2 - U_A) / (1 - h_B)) := by
  constructor
  · intro a₁ a₂ hlt
    have hstep := hM_lip a₁ a₂ (le_of_lt hlt)
    nlinarith
  · intro a_c ha_nonneg hroot
    have hlb := hM_lb a_c ha_nonneg
    have hub := hM_ub a_c ha_nonneg
    have h1mh : 0 < 1 - h_B := by linarith
    constructor
    · linarith
    · rw [le_div_iff₀ h1mh]
      nlinarith

/-! ### Theorem 2(v) — Narrow-Passage Interference Window `σ_max` -/

/-- Transverse repulsive force of an isotropic hill at longitudinal distance `x` and
lateral offset `-ζ`: `f(n) = β (n + ζ) exp(-(x² + (n + ζ)²) / (2 σ²))`. -/
noncomputable def corridor_hill_force (β x ζ σ n : ℝ) : ℝ :=
  β * (n + ζ) * Real.exp (-((x ^ 2 + (n + ζ) ^ 2) / (2 * σ ^ 2)))

/-- Exact critical corridor width `σ_max = R / √(2 log(β (w + ζ) / (k w)))`. -/
noncomputable def sigma_max (β k x w ζ : ℝ) : ℝ :=
  Real.sqrt ((x ^ 2 + (w + ζ) ^ 2) / (2 * Real.log (β * (w + ζ) / (k * w))))

/-- **Theorem 2(v), Part 1 (Exact Wall-Force Threshold):**
Assuming `β (w + ζ) > k w > 0` and `σ > 0`, the hill force at the corridor wall `n = w`
is bounded by the restoring force `k w` if and only if `σ ≤ σ_max`. -/
theorem theorem_2_corridor_force_le_iff {β k x w ζ σ : ℝ}
    (hk : 0 < k) (hw : 0 < w) (hζ : 0 < ζ) (hσ : 0 < σ)
    (hdom : k * w < β * (w + ζ)) :
    corridor_hill_force β x ζ σ w ≤ k * w ↔ σ ≤ sigma_max β k x w ζ := by
  unfold corridor_hill_force sigma_max
  have hkw_pos : 0 < k * w := mul_pos hk hw
  have hβw_pos : 0 < β * (w + ζ) := lt_trans hkw_pos hdom
  have hratio_gt1 : 1 < β * (w + ζ) / (k * w) := (one_lt_div hkw_pos).mpr hdom
  have hlog_pos : 0 < Real.log (β * (w + ζ) / (k * w)) := Real.log_pos hratio_gt1
  have hR2_pos : 0 < x ^ 2 + (w + ζ) ^ 2 := by positivity
  have h1 : β * (w + ζ) * Real.exp (-((x ^ 2 + (w + ζ) ^ 2) / (2 * σ ^ 2))) ≤ k * w ↔
      Real.exp (-((x ^ 2 + (w + ζ) ^ 2) / (2 * σ ^ 2))) ≤ k * w / (β * (w + ζ)) := by
    rw [le_div_iff₀ hβw_pos, mul_comm]
  rw [h1, ← Real.log_le_log_iff (Real.exp_pos _) (div_pos hkw_pos hβw_pos),
      Real.log_exp]
  have hlog_inv : Real.log (k * w / (β * (w + ζ))) = -Real.log (β * (w + ζ) / (k * w)) := by
    rw [← Real.log_inv, inv_div]
  rw [hlog_inv, neg_le_neg_iff]
  have hσ2_pos : 0 < 2 * σ ^ 2 := by positivity
  rw [le_div_iff₀ hσ2_pos]
  have h2log_pos : 0 < 2 * Real.log (β * (w + ζ) / (k * w)) := by linarith
  have hdiv : Real.log (β * (w + ζ) / (k * w)) * (2 * σ ^ 2) ≤ x ^ 2 + (w + ζ) ^ 2 ↔
      σ ^ 2 ≤ (x ^ 2 + (w + ζ) ^ 2) / (2 * Real.log (β * (w + ζ) / (k * w))) := by
    rw [le_div_iff₀ h2log_pos]
    constructor <;> intro h <;> linarith
  rw [hdiv]
  set rhs := (x ^ 2 + (w + ζ) ^ 2) / (2 * Real.log (β * (w + ζ) / (k * w)))
  have hrhs_nn : 0 ≤ rhs := le_of_lt (div_pos hR2_pos h2log_pos)
  constructor
  · intro h
    rw [← Real.sqrt_sq (le_of_lt hσ)]
    exact Real.sqrt_le_sqrt h
  · intro h
    have hsq : σ ^ 2 ≤ (Real.sqrt rhs) ^ 2 := by
      nlinarith [Real.sqrt_nonneg rhs]
    rwa [Real.sq_sqrt hrhs_nn] at hsq

/-- **Theorem 2(v), Part 2 (Existence of a Feasible Corridor Equilibrium):**
Whenever `σ ≤ σ_max`, there exists a transverse equilibrium `n_* ∈ (0, w]` where the
corridor restoring force balances the repulsive hill (`k n_* = f(n_*)`). -/
theorem theorem_2_corridor_equilibrium_exists {β k x w ζ σ : ℝ}
    (hk : 0 < k) (hw : 0 < w) (hζ : 0 < ζ) (hσ : 0 < σ)
    (hdom : k * w < β * (w + ζ)) (hσ_le : σ ≤ sigma_max β k x w ζ) :
    ∃ n ∈ Set.Ioc (0 : ℝ) w, k * n - corridor_hill_force β x ζ σ n = 0 := by
  let φ : ℝ → ℝ := fun n => k * n - corridor_hill_force β x ζ σ n
  have hcont : Continuous φ := by
    unfold φ corridor_hill_force
    fun_prop
  have hβ_pos : 0 < β := by
    have h1 : 0 < k * w := mul_pos hk hw
    have h2 : 0 < w + ζ := by linarith
    have h3 : 0 < β * (w + ζ) := lt_trans h1 hdom
    exact pos_of_mul_pos_left h3 (le_of_lt h2)
  have hφ0 : φ 0 < 0 := by
    unfold φ corridor_hill_force
    have : 0 < β * (0 + ζ) * Real.exp (-((x ^ 2 + (0 + ζ) ^ 2) / (2 * σ ^ 2))) :=
      mul_pos (mul_pos hβ_pos (by linarith)) (Real.exp_pos _)
    linarith
  have hφw : 0 ≤ φ w := by
    unfold φ
    have hle := (theorem_2_corridor_force_le_iff hk hw hζ hσ hdom).mpr hσ_le
    linarith
  have h0_mem : (0 : ℝ) ∈ Set.Icc (φ 0) (φ w) := ⟨le_of_lt hφ0, hφw⟩
  obtain ⟨n, hn_mem, hn_eq⟩ := intermediate_value_Icc (le_of_lt hw) hcont.continuousOn h0_mem
  have hn_pos : 0 < n := by
    rcases eq_or_lt_of_le hn_mem.1 with rfl | hlt
    · linarith
    · exact hlt
  exact ⟨n, ⟨hn_pos, hn_mem.2⟩, hn_eq⟩

/-! ### Proposition 4.2(1) — EqM Target Identity & Orientation Equivalence -/

/-- **Proposition 4.2(1):** For any vector space `V` over `ℝ`, centered noise interpolation
`y_γ = γ y + (1 - γ)(m + ε)` satisfies `y_γ - y = (1 - γ)(m + ε - y)` identically, and is
algebraically equivalent to the reversed-`γ` orientation (`γ' = 1 - γ`) used in `eqm_loss.py`. -/
theorem proposition_4_2_eqm_target_identity
    {V : Type*} [AddCommGroup V] [Module ℝ V]
    (y m ε : V) (γ : ℝ) :
    (γ • y + (1 - γ) • (m + ε)) - y = (1 - γ) • (m + ε - y) ∧
    ((1 - (1 - γ)) • y + (1 - γ) • (m + ε)) = γ • y + (1 - γ) • (m + ε) := by
  constructor
  · module
  · module

/-! ### Proposition 4.3 — Contrastive Energy Margin Guarantee -/

/-- **Proposition 4.3 (Contrastive margin):** If the binary contrastive InfoNCE loss satisfies
`-log(exp(-E⁺) / (exp(-E⁺) + exp(-E⁻))) ≤ ϱ` with `0 < ϱ < log 2`, then the negative-to-positive
energy gap satisfies `E⁻ - E⁺ ≥ -log(exp(ϱ) - 1) > 0`. -/
theorem proposition_4_3_contrastive_margin {E_pos E_neg ϱ : ℝ}
    (hϱ_pos : 0 < ϱ) (hϱ_lt : ϱ < Real.log 2)
    (hloss : -Real.log (Real.exp (-E_pos) / (Real.exp (-E_pos) + Real.exp (-E_neg))) ≤ ϱ) :
    0 < -Real.log (Real.exp ϱ - 1) ∧ -Real.log (Real.exp ϱ - 1) ≤ E_neg - E_pos := by
  have heϱ_gt1 : 1 < Real.exp ϱ := Real.one_lt_exp_iff.mpr hϱ_pos
  have heϱ_lt2 : Real.exp ϱ < 2 := by
    calc
      Real.exp ϱ < Real.exp (Real.log 2) := Real.exp_lt_exp.mpr hϱ_lt
      _ = 2 := Real.exp_log (by norm_num)
  have hsub_pos : 0 < Real.exp ϱ - 1 := by linarith
  have hsub_lt1 : Real.exp ϱ - 1 < 1 := by linarith
  have hmargin_pos : 0 < -Real.log (Real.exp ϱ - 1) := by
    have hneg : Real.log (Real.exp ϱ - 1) < 0 := Real.log_neg hsub_pos hsub_lt1
    linarith
  refine ⟨hmargin_pos, ?_⟩
  have hep_pos : 0 < Real.exp (-E_pos) := Real.exp_pos _
  have hen_pos : 0 < Real.exp (-E_neg) := Real.exp_pos _
  have hden_pos : 0 < Real.exp (-E_pos) + Real.exp (-E_neg) := by linarith
  have h1 : Real.log ((Real.exp (-E_pos) + Real.exp (-E_neg)) / Real.exp (-E_pos)) ≤ ϱ := by
    have hinv : -Real.log (Real.exp (-E_pos) / (Real.exp (-E_pos) + Real.exp (-E_neg))) =
        Real.log ((Real.exp (-E_pos) + Real.exp (-E_neg)) / Real.exp (-E_pos)) := by
      rw [← Real.log_inv, inv_div]
    rwa [← hinv]
  have h2 : (Real.exp (-E_pos) + Real.exp (-E_neg)) / Real.exp (-E_pos) ≤ Real.exp ϱ :=
    (Real.log_le_iff_le_exp (div_pos hden_pos hep_pos)).mp h1
  have h3 : 1 + Real.exp (E_pos - E_neg) ≤ Real.exp ϱ := by
    have hsplit : (Real.exp (-E_pos) + Real.exp (-E_neg)) / Real.exp (-E_pos) =
        1 + Real.exp (E_pos - E_neg) := by
      rw [add_div, div_self (ne_of_gt hep_pos), ← Real.exp_sub]
      congr 2; ring
    rwa [← hsplit]
  have h4 : Real.exp (E_pos - E_neg) ≤ Real.exp ϱ - 1 := by linarith
  have h5 : E_pos - E_neg ≤ Real.log (Real.exp ϱ - 1) :=
    (Real.le_log_iff_exp_le hsub_pos).mpr h4
  linarith

/-! ### Proposition 4.4 — Exact SE(2) Invariance of Canonical Geometric Features -/

/-- Action of `(R_θ, τ) ∈ SE(2)` on a point `p ∈ ℝ²`. -/
noncomputable def se2_act (θ : ℝ) (τ p : ℝ × ℝ) : ℝ × ℝ :=
  (Real.cos θ * p.1 - Real.sin θ * p.2 + τ.1,
   Real.sin θ * p.1 + Real.cos θ * p.2 + τ.2)

/-- Planar vector difference `a - b`. -/
def sub2 (a b : ℝ × ℝ) : ℝ × ℝ := (a.1 - b.1, a.2 - b.2)

/-- Planar dot product `a · b`. -/
def dot2 (a b : ℝ × ℝ) : ℝ := a.1 * b.1 + a.2 * b.2

/-- Planar signed 2D cross product `a × b = a₁ b₂ - a₂ b₁`. -/
def cross2 (a b : ℝ × ℝ) : ℝ := a.1 * b.2 - a.2 * b.1

/-- **Proposition 4.4 (SE(2) Invariance):** All four canonical geometric features used by
`EnergyTransformer` — squared point-to-obstacle distance `‖c - z‖²`, squared segment length
`‖e‖²`, longitudinal projection `(c - z) · e`, and signed lateral cross product `(c - z) × e`
— are strictly invariant under every rigid transformation `g = (R_θ, τ) ∈ SE(2)`. -/
theorem proposition_4_4_se2_invariance (θ : ℝ) (τ c z₁ z₂ : ℝ × ℝ) :
    let gc := se2_act θ τ c
    let gz₁ := se2_act θ τ z₁
    let gz₂ := se2_act θ τ z₂
    dot2 (sub2 gc gz₁) (sub2 gc gz₁) = dot2 (sub2 c z₁) (sub2 c z₁) ∧
    dot2 (sub2 gz₂ gz₁) (sub2 gz₂ gz₁) = dot2 (sub2 z₂ z₁) (sub2 z₂ z₁) ∧
    dot2 (sub2 gc gz₁) (sub2 gz₂ gz₁) = dot2 (sub2 c z₁) (sub2 z₂ z₁) ∧
    cross2 (sub2 gc gz₁) (sub2 gz₂ gz₁) = cross2 (sub2 c z₁) (sub2 z₂ z₁) := by
  dsimp only [se2_act, sub2, dot2, cross2]
  have hsc : Real.sin θ ^ 2 + Real.cos θ ^ 2 = 1 := Real.sin_sq_add_cos_sq θ
  refine ⟨?_, ?_, ?_, ?_⟩
  · calc
      (Real.cos θ * c.1 - Real.sin θ * c.2 + τ.1 - (Real.cos θ * z₁.1 - Real.sin θ * z₁.2 + τ.1)) *
            (Real.cos θ * c.1 - Real.sin θ * c.2 + τ.1 - (Real.cos θ * z₁.1 - Real.sin θ * z₁.2 + τ.1)) +
          (Real.sin θ * c.1 + Real.cos θ * c.2 + τ.2 - (Real.sin θ * z₁.1 + Real.cos θ * z₁.2 + τ.2)) *
            (Real.sin θ * c.1 + Real.cos θ * c.2 + τ.2 - (Real.sin θ * z₁.1 + Real.cos θ * z₁.2 + τ.2))
          = (Real.sin θ ^ 2 + Real.cos θ ^ 2) *
              ((c.1 - z₁.1) * (c.1 - z₁.1) + (c.2 - z₁.2) * (c.2 - z₁.2)) := by ring
      _ = (c.1 - z₁.1) * (c.1 - z₁.1) + (c.2 - z₁.2) * (c.2 - z₁.2) := by rw [hsc, one_mul]
  · calc
      (Real.cos θ * z₂.1 - Real.sin θ * z₂.2 + τ.1 - (Real.cos θ * z₁.1 - Real.sin θ * z₁.2 + τ.1)) *
            (Real.cos θ * z₂.1 - Real.sin θ * z₂.2 + τ.1 - (Real.cos θ * z₁.1 - Real.sin θ * z₁.2 + τ.1)) +
          (Real.sin θ * z₂.1 + Real.cos θ * z₂.2 + τ.2 - (Real.sin θ * z₁.1 + Real.cos θ * z₁.2 + τ.2)) *
            (Real.sin θ * z₂.1 + Real.cos θ * z₂.2 + τ.2 - (Real.sin θ * z₁.1 + Real.cos θ * z₁.2 + τ.2))
          = (Real.sin θ ^ 2 + Real.cos θ ^ 2) *
              ((z₂.1 - z₁.1) * (z₂.1 - z₁.1) + (z₂.2 - z₁.2) * (z₂.2 - z₁.2)) := by ring
      _ = (z₂.1 - z₁.1) * (z₂.1 - z₁.1) + (z₂.2 - z₁.2) * (z₂.2 - z₁.2) := by rw [hsc, one_mul]
  · calc
      (Real.cos θ * c.1 - Real.sin θ * c.2 + τ.1 - (Real.cos θ * z₁.1 - Real.sin θ * z₁.2 + τ.1)) *
            (Real.cos θ * z₂.1 - Real.sin θ * z₂.2 + τ.1 - (Real.cos θ * z₁.1 - Real.sin θ * z₁.2 + τ.1)) +
          (Real.sin θ * c.1 + Real.cos θ * c.2 + τ.2 - (Real.sin θ * z₁.1 + Real.cos θ * z₁.2 + τ.2)) *
            (Real.sin θ * z₂.1 + Real.cos θ * z₂.2 + τ.2 - (Real.sin θ * z₁.1 + Real.cos θ * z₁.2 + τ.2))
          = (Real.sin θ ^ 2 + Real.cos θ ^ 2) *
              ((c.1 - z₁.1) * (z₂.1 - z₁.1) + (c.2 - z₁.2) * (z₂.2 - z₁.2)) := by ring
      _ = (c.1 - z₁.1) * (z₂.1 - z₁.1) + (c.2 - z₁.2) * (z₂.2 - z₁.2) := by rw [hsc, one_mul]
  · calc
      (Real.cos θ * c.1 - Real.sin θ * c.2 + τ.1 - (Real.cos θ * z₁.1 - Real.sin θ * z₁.2 + τ.1)) *
            (Real.sin θ * z₂.1 + Real.cos θ * z₂.2 + τ.2 - (Real.sin θ * z₁.1 + Real.cos θ * z₁.2 + τ.2)) -
          (Real.sin θ * c.1 + Real.cos θ * c.2 + τ.2 - (Real.sin θ * z₁.1 + Real.cos θ * z₁.2 + τ.2)) *
            (Real.cos θ * z₂.1 - Real.sin θ * z₂.2 + τ.1 - (Real.cos θ * z₁.1 - Real.sin θ * z₁.2 + τ.1))
          = (Real.sin θ ^ 2 + Real.cos θ ^ 2) *
              ((c.1 - z₁.1) * (z₂.2 - z₁.2) - (c.2 - z₁.2) * (z₂.1 - z₁.1)) := by ring
      _ = (c.1 - z₁.1) * (z₂.2 - z₁.2) - (c.2 - z₁.2) * (z₂.1 - z₁.1) := by rw [hsc, one_mul]

/-! ### Proposition 4.5(1) & 4.6 — Exponential Tilt Covariance & Fisher Information Identity -/

/-- Partition function `Z(λ) = ∑_i p_i exp(-λ R_i)` on a finite state space `ι`. -/
noncomputable def tilt_Z {ι : Type*} [Fintype ι] (p R : ι → ℝ) (lam : ℝ) : ℝ :=
  ∑ i : ι, p i * Real.exp (-lam * R i)

/-- Tilted expectation `E_{p_λ}[f] = (∑_i f_i p_i exp(-λ R_i)) / Z(λ)`. -/
noncomputable def tilt_expect {ι : Type*} [Fintype ι] (p R f : ι → ℝ) (lam : ℝ) : ℝ :=
  (∑ i : ι, f i * p i * Real.exp (-lam * R i)) / tilt_Z p R lam

/-- Tilted variance `Var_{p_λ}[f] = E_{p_λ}[f²] - (E_{p_λ}[f])²`. -/
noncomputable def tilt_var {ι : Type*} [Fintype ι] (p R f : ι → ℝ) (lam : ℝ) : ℝ :=
  tilt_expect p R (fun i => f i ^ 2) lam - (tilt_expect p R f lam) ^ 2

lemma tilt_Z_pos {ι : Type*} [Fintype ι] [Nonempty ι]
    (p R : ι → ℝ) (hp : ∀ i, 0 < p i) (lam : ℝ) :
    0 < tilt_Z p R lam := by
  unfold tilt_Z
  exact Finset.sum_pos (fun i _ => mul_pos (hp i) (Real.exp_pos _)) Finset.univ_nonempty

lemma hasDerivAt_tilt_Z {ι : Type*} [Fintype ι] (p R : ι → ℝ) (lam : ℝ) :
    HasDerivAt (tilt_Z p R) (∑ i : ι, -(R i * p i * Real.exp (-lam * R i))) lam := by
  unfold tilt_Z
  have hterm : ∀ i ∈ (Finset.univ : Finset ι),
      HasDerivAt (fun t : ℝ => p i * Real.exp (-t * R i))
        (-(R i * p i * Real.exp (-lam * R i))) lam := by
    intro i _
    have hlin : HasDerivAt (fun t : ℝ => -t * R i) (-R i) lam := by
      have := ((hasDerivAt_id lam).neg).mul_const (R i)
      simpa using this
    convert hlin.exp.const_mul (p i) using 1
    ring
  exact HasDerivAt.fun_sum hterm

/-- **Proposition 4.5(1) (Exact Tilt–Covariance Identity):**
For any nonempty finite state space `ι` with strictly positive base weights `p_i > 0`,
observable `Q`, and penalty `R`, the derivative of the exponentially tilted expectation
`E_{p_λ}[Q]` equals `-Cov_{p_λ}(Q, R)` at every `λ ∈ ℝ`. -/
theorem proposition_4_5_exp_tilt_deriv_eq_neg_cov
    {ι : Type*} [Fintype ι] [Nonempty ι]
    (p Q R : ι → ℝ) (hp : ∀ i, 0 < p i) (lam : ℝ) :
    HasDerivAt (tilt_expect p R Q)
      (-(tilt_expect p R (fun i => Q i * R i) lam -
         tilt_expect p R Q lam * tilt_expect p R R lam)) lam := by
  have hZ_ne : tilt_Z p R lam ≠ 0 := ne_of_gt (tilt_Z_pos p R hp lam)
  have hnum : HasDerivAt (fun t : ℝ => ∑ i : ι, Q i * p i * Real.exp (-t * R i))
      (∑ i : ι, -(Q i * R i * p i * Real.exp (-lam * R i))) lam := by
    have hterm : ∀ i ∈ (Finset.univ : Finset ι),
        HasDerivAt (fun t : ℝ => Q i * p i * Real.exp (-t * R i))
          (-(Q i * R i * p i * Real.exp (-lam * R i))) lam := by
      intro i _
      have hlin : HasDerivAt (fun t : ℝ => -t * R i) (-R i) lam := by
        have := ((hasDerivAt_id lam).neg).mul_const (R i)
        simpa using this
      convert hlin.exp.const_mul (Q i * p i) using 1
      ring
    exact HasDerivAt.fun_sum hterm
  have hden := hasDerivAt_tilt_Z p R lam
  unfold tilt_expect
  have hquot := hnum.fun_div hden hZ_ne
  have hrew :
      ((∑ i : ι, -(Q i * R i * p i * Real.exp (-lam * R i))) * tilt_Z p R lam -
        (∑ i : ι, Q i * p i * Real.exp (-lam * R i)) *
          (∑ i : ι, -(R i * p i * Real.exp (-lam * R i)))) /
        (tilt_Z p R lam) ^ 2 =
      -((∑ i : ι, Q i * R i * p i * Real.exp (-lam * R i)) / tilt_Z p R lam -
        (∑ i : ι, Q i * p i * Real.exp (-lam * R i)) / tilt_Z p R lam *
          ((∑ i : ι, R i * p i * Real.exp (-lam * R i)) / tilt_Z p R lam)) := by
    simp only [Finset.sum_neg_distrib]
    set a := ∑ i : ι, Q i * p i * Real.exp (-lam * R i)
    set b := ∑ i : ι, R i * p i * Real.exp (-lam * R i)
    set c := ∑ i : ι, Q i * R i * p i * Real.exp (-lam * R i)
    set z := tilt_Z p R lam
    field_simp [hZ_ne]
    ring
  rwa [hrew] at hquot

/-- Nonnegativity of tilted variance `Var_{p_λ}[f] = E_{p_λ}[(f - E[f])²] ≥ 0`. -/
lemma tilt_var_nonneg {ι : Type*} [Fintype ι] [Nonempty ι]
    (p R f : ι → ℝ) (hp : ∀ i, 0 < p i) (lam : ℝ) :
    0 ≤ tilt_var p R f lam := by
  have hZ_pos : 0 < tilt_Z p R lam := tilt_Z_pos p R hp lam
  set μ := tilt_expect p R f lam
  have hsum_nn : 0 ≤ ∑ i : ι, (f i - μ) ^ 2 * (p i * Real.exp (-lam * R i)) := by
    apply Finset.sum_nonneg
    intro i _
    exact mul_nonneg (sq_nonneg _) (le_of_lt (mul_pos (hp i) (Real.exp_pos _)))
  have hdiv_nn : 0 ≤ (∑ i : ι, (f i - μ) ^ 2 * (p i * Real.exp (-lam * R i))) / tilt_Z p R lam :=
    div_nonneg hsum_nn (le_of_lt hZ_pos)
  have hexpand :
      (∑ i : ι, (f i - μ) ^ 2 * (p i * Real.exp (-lam * R i))) / tilt_Z p R lam =
        tilt_var p R f lam := by
    have hZ_ne : tilt_Z p R lam ≠ 0 := ne_of_gt hZ_pos
    have hsplit : ∑ i : ι, (f i - μ) ^ 2 * (p i * Real.exp (-lam * R i)) =
        (∑ i : ι, f i ^ 2 * p i * Real.exp (-lam * R i)) -
        2 * μ * (∑ i : ι, f i * p i * Real.exp (-lam * R i)) +
        μ ^ 2 * tilt_Z p R lam := by
      unfold tilt_Z
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro i _
      ring
    rw [hsplit]
    dsimp only [μ]
    unfold tilt_var tilt_expect
    field_simp [hZ_ne]
    ring
  linarith

/-- **Proposition 4.6 (Exact Fisher Information of Adaptive Memory Retention):**
For the dynamic memory-tilted Boltzmann family `p_λ(i) ∝ p_i exp(-β λ B_i)` with log-partition
function `ψ(λ) = log Z(β λ)`:
1. `ψ'(λ) = -β E_{p_λ}[B]`,
2. `ψ''(λ) = β² Var_{p_λ}[B] = I(λ)` (exact Fisher Information of the retention parameter `λ`),
3. `I(λ) ≥ 0` everywhere (global convexity of the log-partition function in `λ`). -/
theorem proposition_4_6_fisher_information_identity
    {ι : Type*} [Fintype ι] [Nonempty ι]
    (p B : ι → ℝ) (hp : ∀ i, 0 < p i) (β lam : ℝ) :
    HasDerivAt (fun t : ℝ => Real.log (tilt_Z p B (β * t)))
      (-(β * tilt_expect p B B (β * lam))) lam ∧
    HasDerivAt (fun t : ℝ => -(β * tilt_expect p B B (β * t)))
      (β ^ 2 * tilt_var p B B (β * lam)) lam ∧
    0 ≤ β ^ 2 * tilt_var p B B (β * lam) := by
  have hlin : HasDerivAt (fun t : ℝ => β * t) β lam := by
    simpa using (hasDerivAt_id lam).const_mul β
  have hZ_pos : 0 < tilt_Z p B (β * lam) := tilt_Z_pos p B hp (β * lam)
  have hZ_ne : tilt_Z p B (β * lam) ≠ 0 := ne_of_gt hZ_pos
  have hd1 : HasDerivAt (fun t : ℝ => Real.log (tilt_Z p B (β * t)))
      (-(β * tilt_expect p B B (β * lam))) lam := by
    have hcomp : HasDerivAt (fun t : ℝ => tilt_Z p B (β * t))
        ((∑ i : ι, -(B i * p i * Real.exp (-(β * lam) * B i))) * β) lam := by
      simpa [Function.comp_def] using (hasDerivAt_tilt_Z p B (β * lam)).comp lam hlin
    have hlog := hcomp.log hZ_ne
    have hrew :
        (∑ i : ι, -(B i * p i * Real.exp (-(β * lam) * B i))) * β / tilt_Z p B (β * lam) =
          -(β * tilt_expect p B B (β * lam)) := by
      unfold tilt_expect
      simp only [Finset.sum_neg_distrib]
      set s := ∑ i : ι, B i * p i * Real.exp (-(β * lam) * B i)
      set z := tilt_Z p B (β * lam)
      field_simp [hZ_ne]
    rwa [hrew] at hlog
  have hd2 : HasDerivAt (fun t : ℝ => -(β * tilt_expect p B B (β * t)))
      (β ^ 2 * tilt_var p B B (β * lam)) lam := by
    have hcov : HasDerivAt (fun t : ℝ => tilt_expect p B B (β * t))
        ((-(tilt_expect p B (fun i => B i * B i) (β * lam) -
           tilt_expect p B B (β * lam) * tilt_expect p B B (β * lam))) * β) lam := by
      simpa [Function.comp_def] using
        (proposition_4_5_exp_tilt_deriv_eq_neg_cov p B B hp (β * lam)).comp lam hlin
    have hscaled := (hcov.const_mul β).neg
    have hrew :
        -(β * (-(tilt_expect p B (fun i => B i * B i) (β * lam) -
          tilt_expect p B B (β * lam) * tilt_expect p B B (β * lam)) * β)) =
          β ^ 2 * tilt_var p B B (β * lam) := by
      unfold tilt_var
      have hsq : (fun i => B i * B i) = (fun i => B i ^ 2) := by
        funext i; ring
      rw [hsq]
      ring
    rwa [hrew] at hscaled
  exact ⟨hd1, hd2, mul_nonneg (sq_nonneg β) (tilt_var_nonneg p B B hp (β * lam))⟩

end HillOrJump.PersistenceAndEqM
