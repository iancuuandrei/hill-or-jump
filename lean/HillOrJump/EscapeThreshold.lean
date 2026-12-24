import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.LocalExtr.Basic
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Topology.Compactness.Compact

/-!
# Theorem 1.1, Corollary 1.2, and Corollary 1.3 — Nonlocal Escape Threshold

Machine-checked Lean 4 formalization of Section 1 of `docs/MATHEMATICAL_MODEL.md`:
- **Theorem 1.1(i):** 3-jet indistinguishability of the barrier family
  `E_b(u) = (κ / 2) u² exp(-u² / b²)` (`E_b(0) = E_b'(0) = E_b'''(0) = 0`, `E_b''(0) = κ`,
  `E_b''''(0) = -12 κ / b²`) and universal local instability `F''(0) = (1 - α) κ < 0`.
- **Theorem 1.1(ii):** Exact derivative factorization
  `F'(u) = κ u exp(-u² / (2 σ²)) [g_D(u² / b²) - α]`, exact peak of `g_D(x) = (1 - x) exp(D x)`,
  and the exact iff condition for monotone escape across `(0, b]`, together with the
  Lambert-`W_{-1}` equivalence `-D exp(-D) = -1 / (e α)`.
- **Theorem 1.1(iii)–(iv):** Existence of a spurious interior local minimum `u₁ ∈ (0, b)`
  below the critical width ratio, and impossibility of any uniform one-shot local rule.
- **Corollary 1.2:** Exact Golden-Ratio minimum-height hill optimality (`D = φ`,
  `σ / b = 1 / (√2 φ)`, minimal height ratio `e^φ / φ³`).
- **Corollary 1.3:** Exact lifetime window `t ≤ τ log(β₀ / β_min)` for decaying hills.
-/

namespace HillOrJump.EscapeThreshold

open Real Set Filter

/-- 1D nonlocal barrier family `E_b(u) = (κ / 2) u² exp(-u² / b²)`. -/
noncomputable def E_b (κ b u : ℝ) : ℝ :=
  (κ / 2) * u ^ 2 * Real.exp (-(u ^ 2 / b ^ 2))

/-- Repulsive Gaussian hill `V(u) = α κ σ² exp(-u² / (2 σ²))`. -/
noncomputable def V_hill (α κ σ u : ℝ) : ℝ :=
  α * κ * σ ^ 2 * Real.exp (-(u ^ 2 / (2 * σ ^ 2)))

/-- Combined effective landscape `F(u) = E_b(u) + V(u)`. -/
noncomputable def F_total (α κ b σ u : ℝ) : ℝ :=
  E_b κ b u + V_hill α κ σ u

/-- Dimensionless width-mismatch parameter `D = b² / (2 σ²) - 1`. -/
noncomputable def D_param (b σ : ℝ) : ℝ :=
  b ^ 2 / (2 * σ ^ 2) - 1

/-- Dimensionless barrier-force profile `g_D(x) = (1 - x) exp(D x)`. -/
noncomputable def g_profile (D x : ℝ) : ℝ :=
  (1 - x) * Real.exp (D * x)

/-- Golden ratio `φ = (1 + √5) / 2`. -/
noncomputable def phi_golden : ℝ :=
  (1 + Real.sqrt 5) / 2

/-- Ratio of infimal escaping hill height to barrier height `E_b(b) = κ b² / (2 e)`. -/
noncomputable def height_ratio (D : ℝ) : ℝ :=
  Real.exp D / (D * (D + 1))

/-! ### Exact derivatives and 3-jet indistinguishability (Theorem 1.1(i)) -/

lemma hasDerivAt_E_b (κ b u : ℝ) (hb : b ≠ 0) :
    HasDerivAt (E_b κ b) (κ * u * (1 - u ^ 2 / b ^ 2) * Real.exp (-(u ^ 2 / b ^ 2))) u := by
  unfold E_b
  have h1 : HasDerivAt (fun t : ℝ => (κ / 2) * t ^ 2) ((κ / 2) * (2 * u)) u := by
    simpa [pow_one] using (hasDerivAt_pow 2 u).const_mul (κ / 2)
  have h2 : HasDerivAt (fun t : ℝ => -(t ^ 2 / b ^ 2)) (-(2 * u / b ^ 2)) u := by
    have hp : HasDerivAt (fun t : ℝ => t ^ 2) (2 * u) u := by
      simpa [pow_one] using hasDerivAt_pow 2 u
    exact (hp.div_const (b ^ 2)).neg
  have h3 : HasDerivAt (fun t : ℝ => Real.exp (-(t ^ 2 / b ^ 2)))
      (Real.exp (-(u ^ 2 / b ^ 2)) * (-(2 * u / b ^ 2))) u :=
    h2.exp
  convert h1.mul h3 using 1
  field_simp [hb]
  ring

lemma hasDerivAt_E_b_deriv (κ b u : ℝ) (hb : b ≠ 0) :
    HasDerivAt (fun t => κ * t * (1 - t ^ 2 / b ^ 2) * Real.exp (-(t ^ 2 / b ^ 2)))
      (κ * (1 - 5 * u ^ 2 / b ^ 2 + 2 * u ^ 4 / b ^ 4) * Real.exp (-(u ^ 2 / b ^ 2))) u := by
  have hpoly : HasDerivAt (fun t : ℝ => κ * t * (1 - t ^ 2 / b ^ 2))
      (κ * (1 - 3 * u ^ 2 / b ^ 2)) u := by
    have h1 : HasDerivAt (fun t : ℝ => κ * t) κ u := by
      simpa using (hasDerivAt_id u).const_mul κ
    have h2 : HasDerivAt (fun t : ℝ => 1 - t ^ 2 / b ^ 2) (-(2 * u / b ^ 2)) u := by
      have hp : HasDerivAt (fun t : ℝ => t ^ 2) (2 * u) u := by
        simpa [pow_one] using hasDerivAt_pow 2 u
      convert (hasDerivAt_const u (1 : ℝ)).fun_sub (hp.div_const (b ^ 2)) using 1
      ring
    convert h1.mul h2 using 1
    field_simp [hb]
    ring
  have hexp : HasDerivAt (fun t : ℝ => Real.exp (-(t ^ 2 / b ^ 2)))
      (Real.exp (-(u ^ 2 / b ^ 2)) * (-(2 * u / b ^ 2))) u := by
    have hp : HasDerivAt (fun t : ℝ => t ^ 2) (2 * u) u := by
      simpa [pow_one] using hasDerivAt_pow 2 u
    exact ((hp.div_const (b ^ 2)).neg).exp
  convert hpoly.mul hexp using 1
  field_simp [hb]
  ring

lemma hasDerivAt_E_b_deriv2 (κ b u : ℝ) (hb : b ≠ 0) :
    HasDerivAt (fun t => κ * (1 - 5 * t ^ 2 / b ^ 2 + 2 * t ^ 4 / b ^ 4) *
        Real.exp (-(t ^ 2 / b ^ 2)))
      (κ * (-12 * u / b ^ 2 + 18 * u ^ 3 / b ^ 4 - 4 * u ^ 5 / b ^ 6) *
        Real.exp (-(u ^ 2 / b ^ 2))) u := by
  have hpoly : HasDerivAt (fun t : ℝ => κ * (1 - 5 * t ^ 2 / b ^ 2 + 2 * t ^ 4 / b ^ 4))
      (κ * (-10 * u / b ^ 2 + 8 * u ^ 3 / b ^ 4)) u := by
    have h2 : HasDerivAt (fun t : ℝ => 5 * t ^ 2 / b ^ 2) (10 * u / b ^ 2) u := by
      have hp : HasDerivAt (fun t : ℝ => t ^ 2) (2 * u) u := by
        simpa [pow_one] using hasDerivAt_pow 2 u
      convert (hp.const_mul 5).div_const (b ^ 2) using 1
      ring
    have h4 : HasDerivAt (fun t : ℝ => 2 * t ^ 4 / b ^ 4) (8 * u ^ 3 / b ^ 4) u := by
      have hp : HasDerivAt (fun t : ℝ => t ^ 4) (4 * u ^ 3) u := by
        simpa using hasDerivAt_pow 4 u
      convert (hp.const_mul 2).div_const (b ^ 4) using 1
      ring
    have hsub : HasDerivAt (fun t : ℝ => 1 - 5 * t ^ 2 / b ^ 2 + 2 * t ^ 4 / b ^ 4)
        (0 - 10 * u / b ^ 2 + 8 * u ^ 3 / b ^ 4) u :=
      ((hasDerivAt_const u (1 : ℝ)).fun_sub h2).fun_add h4
    convert hsub.const_mul κ using 1
    ring
  have hexp : HasDerivAt (fun t : ℝ => Real.exp (-(t ^ 2 / b ^ 2)))
      (Real.exp (-(u ^ 2 / b ^ 2)) * (-(2 * u / b ^ 2))) u := by
    have hp : HasDerivAt (fun t : ℝ => t ^ 2) (2 * u) u := by
      simpa [pow_one] using hasDerivAt_pow 2 u
    exact ((hp.div_const (b ^ 2)).neg).exp
  convert hpoly.mul hexp using 1
  field_simp [hb]
  ring

lemma hasDerivAt_E_b_deriv3 (κ b u : ℝ) (hb : b ≠ 0) :
    HasDerivAt (fun t => κ * (-12 * t / b ^ 2 + 18 * t ^ 3 / b ^ 4 - 4 * t ^ 5 / b ^ 6) *
        Real.exp (-(t ^ 2 / b ^ 2)))
      (κ * (-12 / b ^ 2 + 78 * u ^ 2 / b ^ 4 - 56 * u ^ 4 / b ^ 6 + 8 * u ^ 6 / b ^ 8) *
        Real.exp (-(u ^ 2 / b ^ 2))) u := by
  have hpoly : HasDerivAt (fun t : ℝ => κ * (-12 * t / b ^ 2 + 18 * t ^ 3 / b ^ 4 - 4 * t ^ 5 / b ^ 6))
      (κ * (-12 / b ^ 2 + 54 * u ^ 2 / b ^ 4 - 20 * u ^ 4 / b ^ 6)) u := by
    have h1 : HasDerivAt (fun t : ℝ => -12 * t / b ^ 2) (-12 / b ^ 2) u := by
      have hid : HasDerivAt (fun t : ℝ => t) 1 u := hasDerivAt_id u
      convert (hid.const_mul (-12 : ℝ)).div_const (b ^ 2) using 1
      ring
    have h3 : HasDerivAt (fun t : ℝ => 18 * t ^ 3 / b ^ 4) (54 * u ^ 2 / b ^ 4) u := by
      have hp : HasDerivAt (fun t : ℝ => t ^ 3) (3 * u ^ 2) u := by
        simpa using hasDerivAt_pow 3 u
      convert (hp.const_mul 18).div_const (b ^ 4) using 1
      ring
    have h5 : HasDerivAt (fun t : ℝ => 4 * t ^ 5 / b ^ 6) (20 * u ^ 4 / b ^ 6) u := by
      have hp : HasDerivAt (fun t : ℝ => t ^ 5) (5 * u ^ 4) u := by
        simpa using hasDerivAt_pow 5 u
      convert (hp.const_mul 4).div_const (b ^ 6) using 1
      ring
    have hcomb : HasDerivAt (fun t : ℝ => -12 * t / b ^ 2 + 18 * t ^ 3 / b ^ 4 - 4 * t ^ 5 / b ^ 6)
        (-12 / b ^ 2 + 54 * u ^ 2 / b ^ 4 - 20 * u ^ 4 / b ^ 6) u :=
      (h1.fun_add h3).fun_sub h5
    exact hcomb.const_mul κ
  have hexp : HasDerivAt (fun t : ℝ => Real.exp (-(t ^ 2 / b ^ 2)))
      (Real.exp (-(u ^ 2 / b ^ 2)) * (-(2 * u / b ^ 2))) u := by
    have hp : HasDerivAt (fun t : ℝ => t ^ 2) (2 * u) u := by
      simpa [pow_one] using hasDerivAt_pow 2 u
    exact ((hp.div_const (b ^ 2)).neg).exp
  convert hpoly.mul hexp using 1
  field_simp [hb]
  ring

/-- **Theorem 1.1(i):** All members of `E_b` share the exact 3-jet `(0, 0, κ, 0)` at `u = 0`,
while the fourth derivative `-12 κ / b²` is the first local invariant that sees `b`. -/
theorem theorem_1_1_three_jet (κ b : ℝ) (hb : b ≠ 0) :
    E_b κ b 0 = 0 ∧
    deriv (E_b κ b) 0 = 0 ∧
    deriv (deriv (E_b κ b)) 0 = κ ∧
    deriv (deriv (deriv (E_b κ b))) 0 = 0 ∧
    deriv (deriv (deriv (deriv (E_b κ b)))) 0 = -12 * κ / b ^ 2 := by
  have hd1 : deriv (E_b κ b) = fun t => κ * t * (1 - t ^ 2 / b ^ 2) * Real.exp (-(t ^ 2 / b ^ 2)) := by
    funext t
    exact (hasDerivAt_E_b κ b t hb).deriv
  have hd2 : deriv (deriv (E_b κ b)) =
      fun t => κ * (1 - 5 * t ^ 2 / b ^ 2 + 2 * t ^ 4 / b ^ 4) * Real.exp (-(t ^ 2 / b ^ 2)) := by
    rw [hd1]
    funext t
    exact (hasDerivAt_E_b_deriv κ b t hb).deriv
  have hd3 : deriv (deriv (deriv (E_b κ b))) =
      fun t => κ * (-12 * t / b ^ 2 + 18 * t ^ 3 / b ^ 4 - 4 * t ^ 5 / b ^ 6) *
        Real.exp (-(t ^ 2 / b ^ 2)) := by
    rw [hd2]
    funext t
    exact (hasDerivAt_E_b_deriv2 κ b t hb).deriv
  have hd4 : deriv (deriv (deriv (deriv (E_b κ b)))) 0 = -12 * κ / b ^ 2 := by
    rw [hd3, (hasDerivAt_E_b_deriv3 κ b 0 hb).deriv]
    simp
    ring
  refine ⟨by simp [E_b], ?_, ?_, ?_, hd4⟩
  · rw [hd1]; simp
  · rw [hd2]; simp
  · rw [hd3]; simp

lemma hasDerivAt_V_hill (α κ σ u : ℝ) (hσ : σ ≠ 0) :
    HasDerivAt (V_hill α κ σ) (-(α * κ * u * Real.exp (-(u ^ 2 / (2 * σ ^ 2))))) u := by
  unfold V_hill
  have hp : HasDerivAt (fun t : ℝ => t ^ 2) (2 * u) u := by
    simpa [pow_one] using hasDerivAt_pow 2 u
  have hexp : HasDerivAt (fun t : ℝ => Real.exp (-(t ^ 2 / (2 * σ ^ 2))))
      (Real.exp (-(u ^ 2 / (2 * σ ^ 2))) * (-(2 * u / (2 * σ ^ 2)))) u :=
    ((hp.div_const (2 * σ ^ 2)).neg).exp
  convert hexp.const_mul (α * κ * σ ^ 2) using 1
  field_simp [hσ]

lemma hasDerivAt_V_hill_deriv (α κ σ u : ℝ) (hσ : σ ≠ 0) :
    HasDerivAt (fun t => -(α * κ * t * Real.exp (-(t ^ 2 / (2 * σ ^ 2)))))
      (-(α * κ * (1 - u ^ 2 / σ ^ 2) * Real.exp (-(u ^ 2 / (2 * σ ^ 2))))) u := by
  have h1 : HasDerivAt (fun t : ℝ => α * κ * t) (α * κ) u := by
    simpa using (hasDerivAt_id u).const_mul (α * κ)
  have hp : HasDerivAt (fun t : ℝ => t ^ 2) (2 * u) u := by
    simpa [pow_one] using hasDerivAt_pow 2 u
  have hexp : HasDerivAt (fun t : ℝ => Real.exp (-(t ^ 2 / (2 * σ ^ 2))))
      (Real.exp (-(u ^ 2 / (2 * σ ^ 2))) * (-(2 * u / (2 * σ ^ 2)))) u :=
    ((hp.div_const (2 * σ ^ 2)).neg).exp
  convert (h1.mul hexp).neg using 1
  field_simp [hσ]
  ring

/-- **Theorem 1.1(i), second part:** For any `α > 1` and `κ > 0`, the hill makes `u = 0`
strictly locally unstable (`F''(0) = (1 - α) κ < 0`) regardless of `σ` and `b`. -/
theorem theorem_1_1_local_instability (α κ b σ : ℝ) (hb : b ≠ 0) (hσ : σ ≠ 0) :
    deriv (F_total α κ b σ) 0 = 0 ∧
    deriv (deriv (F_total α κ b σ)) 0 = (1 - α) * κ := by
  have hd1 : deriv (F_total α κ b σ) = fun t =>
      κ * t * (1 - t ^ 2 / b ^ 2) * Real.exp (-(t ^ 2 / b ^ 2)) +
      -(α * κ * t * Real.exp (-(t ^ 2 / (2 * σ ^ 2)))) := by
    funext t
    exact ((hasDerivAt_E_b κ b t hb).fun_add (hasDerivAt_V_hill α κ σ t hσ)).deriv
  have hd2 : deriv (deriv (F_total α κ b σ)) 0 = (1 - α) * κ := by
    rw [hd1, ((hasDerivAt_E_b_deriv κ b 0 hb).fun_add (hasDerivAt_V_hill_deriv α κ σ 0 hσ)).deriv]
    simp
    ring
  exact ⟨by rw [hd1]; simp, hd2⟩

/-! ### Exact derivative factorization and peak of `g_D` (Theorem 1.1(ii)) -/

/-- Exact factorization `F'(u) = κ u exp(-u² / (2 σ²)) [g_D(u² / b²) - α]`. -/
theorem hasDerivAt_F_total_factorized (α κ b σ u : ℝ) (hb : b ≠ 0) (hσ : σ ≠ 0) :
    HasDerivAt (F_total α κ b σ)
      (κ * u * Real.exp (-(u ^ 2 / (2 * σ ^ 2))) *
        (g_profile (D_param b σ) (u ^ 2 / b ^ 2) - α)) u := by
  have hsum : HasDerivAt (F_total α κ b σ)
      (κ * u * (1 - u ^ 2 / b ^ 2) * Real.exp (-(u ^ 2 / b ^ 2)) +
        -(α * κ * u * Real.exp (-(u ^ 2 / (2 * σ ^ 2))))) u :=
    (hasDerivAt_E_b κ b u hb).fun_add (hasDerivAt_V_hill α κ σ u hσ)
  have hval :
      κ * u * (1 - u ^ 2 / b ^ 2) * Real.exp (-(u ^ 2 / b ^ 2)) +
        -(α * κ * u * Real.exp (-(u ^ 2 / (2 * σ ^ 2)))) =
      κ * u * Real.exp (-(u ^ 2 / (2 * σ ^ 2))) *
        (g_profile (D_param b σ) (u ^ 2 / b ^ 2) - α) := by
    unfold g_profile D_param
    have hexp_split :
        -(u ^ 2 / b ^ 2) =
          -(u ^ 2 / (2 * σ ^ 2)) + (b ^ 2 / (2 * σ ^ 2) - 1) * (u ^ 2 / b ^ 2) := by
      field_simp [hb, hσ]
      ring
    rw [hexp_split, Real.exp_add]
    ring
  rwa [hval] at hsum

lemma deriv_F_total_eq (α κ b σ u : ℝ) (hb : b ≠ 0) (hσ : σ ≠ 0) :
    deriv (F_total α κ b σ) u =
      κ * u * Real.exp (-(u ^ 2 / (2 * σ ^ 2))) *
        (g_profile (D_param b σ) (u ^ 2 / b ^ 2) - α) :=
  (hasDerivAt_F_total_factorized α κ b σ u hb hσ).deriv

/-- When `D ≤ 1`, `g_D(x) ≤ 1` for all `x ∈ [0, 1]`. -/
lemma g_profile_le_one_of_D_le_one {D x : ℝ} (hD : D ≤ 1) (hx0 : 0 ≤ x) :
    g_profile D x ≤ 1 := by
  unfold g_profile
  have h1 : 1 - x ≤ Real.exp (-x) := by
    have := Real.add_one_le_exp (-x)
    linarith
  have h2 : Real.exp (D * x) > 0 := Real.exp_pos _
  calc
    (1 - x) * Real.exp (D * x) ≤ Real.exp (-x) * Real.exp (D * x) :=
      mul_le_mul_of_nonneg_right h1 (le_of_lt h2)
    _ = Real.exp ((D - 1) * x) := by
      rw [← Real.exp_add]; congr 1; ring
    _ ≤ Real.exp 0 := by
      apply Real.exp_le_exp.mpr
      nlinarith
    _ = 1 := Real.exp_zero

/-- When `D > 1`, `g_D(x) ≤ exp(D - 1) / D` for all `x ∈ ℝ`. -/
lemma g_profile_le_peak_of_D_gt_one {D x : ℝ} (hD : 1 < D) :
    g_profile D x ≤ Real.exp (D - 1) / D := by
  unfold g_profile
  have hD0 : 0 < D := by linarith
  have hineq : D * (1 - x) ≤ Real.exp (D * (1 - x) - 1) := by
    have := Real.add_one_le_exp (D * (1 - x) - 1)
    linarith
  have hmul : D * (1 - x) * Real.exp (D * x) ≤ Real.exp (D - 1) := by
    calc
      D * (1 - x) * Real.exp (D * x)
          ≤ Real.exp (D * (1 - x) - 1) * Real.exp (D * x) :=
            mul_le_mul_of_nonneg_right hineq (le_of_lt (Real.exp_pos _))
      _ = Real.exp (D - 1) := by
            rw [← Real.exp_add]; congr 1; ring
  rw [le_div_iff₀ hD0]
  linarith

/-- Exact attainment of the maximum of `g_D` at `x_* = 1 - 1 / D`. -/
lemma g_profile_at_peak {D : ℝ} (hD : D ≠ 0) :
    g_profile D (1 - 1 / D) = Real.exp (D - 1) / D := by
  unfold g_profile
  have h1 : 1 - (1 - 1 / D) = 1 / D := by ring
  have h2 : D * (1 - 1 / D) = D - 1 := by field_simp [hD]
  rw [h1, h2]
  ring

/-- `D ↦ exp(D - 1) / D` is strictly increasing on `[1, ∞)`. -/
lemma exp_div_strictMono_Ici_one {D₁ D₂ : ℝ} (h1 : 1 ≤ D₁) (h12 : D₁ < D₂) :
    Real.exp (D₁ - 1) / D₁ < Real.exp (D₂ - 1) / D₂ := by
  have hD1 : 0 < D₁ := by linarith
  have hD2 : 0 < D₂ := by linarith
  have hdiff : 0 < D₂ - D₁ := by linarith
  have hexp_lt : 1 + (D₂ - D₁) < Real.exp (D₂ - D₁) := by
    have := Real.add_one_lt_exp (ne_of_gt hdiff)
    linarith
  have hstep : D₂ / D₁ < Real.exp (D₂ - D₁) := by
    have hle : D₂ / D₁ ≤ 1 + (D₂ - D₁) := by
      rw [div_le_iff₀ hD1]
      nlinarith
    linarith
  rw [div_lt_div_iff₀ hD1 hD2]
  have hlt : D₂ < D₁ * Real.exp (D₂ - D₁) := by
    have h := (div_lt_iff₀ hD1).mp hstep
    linarith [mul_comm (Real.exp (D₂ - D₁)) D₁]
  have hmul : Real.exp (D₁ - 1) * D₂ < Real.exp (D₁ - 1) * (D₁ * Real.exp (D₂ - D₁)) :=
    mul_lt_mul_of_pos_left hlt (Real.exp_pos _)
  have hcomb : Real.exp (D₁ - 1) * Real.exp (D₂ - D₁) = Real.exp (D₂ - 1) := by
    rw [← Real.exp_add]; congr 1; ring
  calc
    Real.exp (D₁ - 1) * D₂ < Real.exp (D₁ - 1) * (D₁ * Real.exp (D₂ - D₁)) := hmul
    _ = (Real.exp (D₁ - 1) * Real.exp (D₂ - D₁)) * D₁ := by ring
    _ = Real.exp (D₂ - 1) * D₁ := by rw [hcomb]

/-- Exact Lambert `W_{-1}` algebraic equivalence: `exp(D - 1) / D = α ↔ (-D) exp(-D) = -1 / (e α)`. -/
theorem lambert_threshold_equiv {D α : ℝ} (hD : 0 < D) (hα : 0 < α) :
    Real.exp (D - 1) / D = α ↔ (-D) * Real.exp (-D) = -(1 / (Real.exp 1 * α)) := by
  have he1 : Real.exp 1 ≠ 0 := ne_of_gt (Real.exp_pos 1)
  have heD : Real.exp D ≠ 0 := ne_of_gt (Real.exp_pos D)
  have hD0 : D ≠ 0 := ne_of_gt hD
  have hα0 : α ≠ 0 := ne_of_gt hα
  rw [Real.exp_sub, Real.exp_neg]
  constructor
  · intro h
    have hmul : Real.exp D = α * D * Real.exp 1 := by
      have h' : Real.exp D / Real.exp 1 / D = α := h
      field_simp [he1, hD0] at h'
      linarith
    field_simp [he1, heD, hα0]
    linarith
  · intro h
    field_simp [he1, heD, hα0] at h
    field_simp [he1, hD0]
    linarith

/-- **Theorem 1.1(ii) — Exact Nonlocal Escape Criterion:**
Monotone descent (`F'(u) < 0` for all `u ∈ (0, b]`) holds if and only if either `D ≤ 1`
or `exp(D - 1) / D < α`, where `D = b² / (2 σ²) - 1`. -/
theorem theorem_1_1_escape_iff {α κ b σ : ℝ}
    (hα : 1 < α) (hκ : 0 < κ) (hb : 0 < b) (hσ : 0 < σ) :
    (∀ u ∈ Set.Ioc (0 : ℝ) b, deriv (F_total α κ b σ) u < 0) ↔
      (D_param b σ ≤ 1 ∨ Real.exp (D_param b σ - 1) / D_param b σ < α) := by
  have hb0 : b ≠ 0 := ne_of_gt hb
  have hσ0 : σ ≠ 0 := ne_of_gt hσ
  constructor
  · intro hdesc
    by_contra hnot
    push Not at hnot
    rcases hnot with ⟨hD_gt, hpeak_ge⟩
    have hD_pos : 0 < D_param b σ := by linarith
    have hx_pos : 0 < 1 - 1 / D_param b σ := by
      have : 1 / D_param b σ < 1 := (div_lt_one hD_pos).mpr hD_gt
      linarith
    have hx_le : 1 - 1 / D_param b σ ≤ 1 := by
      have : 0 < 1 / D_param b σ := one_div_pos.mpr hD_pos
      linarith
    let u_star : ℝ := b * Real.sqrt (1 - 1 / D_param b σ)
    have hu_pos : 0 < u_star := mul_pos hb (Real.sqrt_pos.mpr hx_pos)
    have hu_le : u_star ≤ b := by
      have hsq : Real.sqrt (1 - 1 / D_param b σ) ≤ 1 := by
        simpa using Real.sqrt_le_sqrt hx_le
      nlinarith
    have hneg := hdesc u_star ⟨hu_pos, hu_le⟩
    rw [deriv_F_total_eq α κ b σ u_star hb0 hσ0] at hneg
    have hsq_eq : u_star ^ 2 / b ^ 2 = 1 - 1 / D_param b σ := by
      dsimp [u_star]
      rw [mul_pow, Real.sq_sqrt (le_of_lt hx_pos)]
      field_simp [hb0]
    rw [hsq_eq, g_profile_at_peak (ne_of_gt hD_pos)] at hneg
    have hpref : 0 < κ * u_star * Real.exp (-(u_star ^ 2 / (2 * σ ^ 2))) :=
      mul_pos (mul_pos hκ hu_pos) (Real.exp_pos _)
    have hge : 0 ≤ κ * u_star * Real.exp (-(u_star ^ 2 / (2 * σ ^ 2))) *
        (Real.exp (D_param b σ - 1) / D_param b σ - α) :=
      mul_nonneg (le_of_lt hpref) (by linarith)
    linarith
  · intro hcond u hu
    rw [deriv_F_total_eq α κ b σ u hb0 hσ0]
    have hu_pos : 0 < u := hu.1
    have hx0 : 0 ≤ u ^ 2 / b ^ 2 := by positivity
    have hpref : 0 < κ * u * Real.exp (-(u ^ 2 / (2 * σ ^ 2))) :=
      mul_pos (mul_pos hκ hu_pos) (Real.exp_pos _)
    have hg_lt : g_profile (D_param b σ) (u ^ 2 / b ^ 2) < α := by
      rcases hcond with hD_le | hpeak_lt
      · exact lt_of_le_of_lt (g_profile_le_one_of_D_le_one hD_le hx0) hα
      · by_cases hD_le : D_param b σ ≤ 1
        · exact lt_of_le_of_lt (g_profile_le_one_of_D_le_one hD_le hx0) hα
        · push Not at hD_le
          exact lt_of_le_of_lt (g_profile_le_peak_of_D_gt_one hD_le) hpeak_lt
    exact mul_neg_of_pos_of_neg hpref (by linarith)

/-- Beyond the barrier (`u > b`), `F'(u) < 0` unconditionally for every `α > 0, κ > 0`. -/
theorem deriv_F_total_neg_beyond_barrier {α κ b σ u : ℝ}
    (hα : 0 < α) (hκ : 0 < κ) (hb : 0 < b) (hσ : 0 < σ) (hu : b < u) :
    deriv (F_total α κ b σ) u < 0 := by
  rw [deriv_F_total_eq α κ b σ u (ne_of_gt hb) (ne_of_gt hσ)]
  have hu_pos : 0 < u := lt_trans hb hu
  have hx_gt : 1 < u ^ 2 / b ^ 2 := by
    rw [one_lt_div (sq_pos_of_pos hb)]
    nlinarith
  have hg_neg : g_profile (D_param b σ) (u ^ 2 / b ^ 2) < 0 := by
    unfold g_profile
    exact mul_neg_of_neg_of_pos (by linarith) (Real.exp_pos _)
  have hpref : 0 < κ * u * Real.exp (-(u ^ 2 / (2 * σ ^ 2))) :=
    mul_pos (mul_pos hκ hu_pos) (Real.exp_pos _)
  exact mul_neg_of_pos_of_neg hpref (by linarith)

/-! ### Spurious interior local minimum and impossibility of local rules (Theorem 1.1(iii)–(iv)) -/

/-- **Theorem 1.1(iii):** Below the critical width threshold (`D > 1` and `exp(D - 1) / D > α`),
the combined landscape `F = E_b + V` creates an interior local minimum `u₁ ∈ (0, b)` strictly
before the barrier ridge `b`, trapping gradient descent despite `u = 0` being unstable. -/
theorem theorem_1_1_spurious_interior_minimum {α κ b σ : ℝ}
    (hα : 1 < α) (hκ : 0 < κ) (hb : 0 < b) (hσ : 0 < σ)
    (hD : 1 < D_param b σ) (hbelow : α < Real.exp (D_param b σ - 1) / D_param b σ) :
    ∃ u₁ ∈ Set.Ioo (0 : ℝ) b,
      deriv (F_total α κ b σ) u₁ = 0 ∧
      IsLocalMin (F_total α κ b σ) u₁ ∧
      F_total α κ b σ u₁ < F_total α κ b σ 0 := by
  have hb0 : b ≠ 0 := ne_of_gt hb
  have hσ0 : σ ≠ 0 := ne_of_gt hσ
  have hD_pos : 0 < D_param b σ := by linarith
  have hx_pos : 0 < 1 - 1 / D_param b σ := by
    have : 1 / D_param b σ < 1 := (div_lt_one hD_pos).mpr hD
    linarith
  have hx_lt1 : 1 - 1 / D_param b σ < 1 := by
    have : 0 < 1 / D_param b σ := one_div_pos.mpr hD_pos
    linarith
  let u_star : ℝ := b * Real.sqrt (1 - 1 / D_param b σ)
  have hu_pos : 0 < u_star := mul_pos hb (Real.sqrt_pos.mpr hx_pos)
  have hu_lt_b : u_star < b := by
    have hsq : Real.sqrt (1 - 1 / D_param b σ) < 1 := by
      simpa using Real.sqrt_lt_sqrt (le_of_lt hx_pos) hx_lt1
    nlinarith
  have hF_hasDeriv : ∀ t, HasDerivAt (F_total α κ b σ)
      (κ * t * Real.exp (-(t ^ 2 / (2 * σ ^ 2))) *
        (g_profile (D_param b σ) (t ^ 2 / b ^ 2) - α)) t :=
    fun t => hasDerivAt_F_total_factorized α κ b σ t hb0 hσ0
  have hF_cont : Continuous (F_total α κ b σ) :=
    continuous_iff_continuousAt.mpr fun t => (hF_hasDeriv t).continuousAt
  -- Compact minimum on `[0, u_star]`
  have hne : (Set.Icc (0 : ℝ) u_star).Nonempty := ⟨0, le_refl 0, le_of_lt hu_pos⟩
  obtain ⟨u₁, hu₁_mem, hu₁_min⟩ := isCompact_Icc.exists_isMinOn hne hF_cont.continuousOn
  -- Show `u₁ ≠ 0` because `F'(c) < 0` on `(0, δ)` implies `F(δ) < F(0)` by Lagrange MVT
  have h_exists_below_0 : ∃ δ ∈ Set.Ioo (0 : ℝ) u_star, F_total α κ b σ δ < F_total α κ b σ 0 := by
    have hg_cont : Continuous (fun u : ℝ => g_profile (D_param b σ) (u ^ 2 / b ^ 2)) := by
      unfold g_profile
      fun_prop
    have hg0 : g_profile (D_param b σ) (0 ^ 2 / b ^ 2) < α := by
      simp [g_profile, hα]
    have hnhds : ∀ᶠ u in nhds (0 : ℝ), g_profile (D_param b σ) (u ^ 2 / b ^ 2) < α :=
      hg_cont.continuousAt.eventually (gt_mem_nhds hg0)
    rw [Metric.eventually_nhds_iff] at hnhds
    obtain ⟨ε, hε_pos, hε⟩ := hnhds
    let δ : ℝ := min (ε / 2) (u_star / 2)
    have hδ_pos : 0 < δ := lt_min (half_pos hε_pos) (half_pos hu_pos)
    have hδ_lt : δ < u_star := lt_of_le_of_lt (min_le_right _ _) (half_lt_self hu_pos)
    have hδ_eps : δ < ε := lt_of_le_of_lt (min_le_left _ _) (half_lt_self hε_pos)
    refine ⟨δ, ⟨hδ_pos, hδ_lt⟩, ?_⟩
    obtain ⟨c, hc_mem, hc_eq⟩ := exists_hasDerivAt_eq_slope (F_total α κ b σ)
      (fun t => κ * t * Real.exp (-(t ^ 2 / (2 * σ ^ 2))) *
        (g_profile (D_param b σ) (t ^ 2 / b ^ 2) - α))
      hδ_pos hF_cont.continuousOn (fun t _ => hF_hasDeriv t)
    have hc_dist : dist c 0 < ε := by
      rw [Real.dist_eq, sub_zero, abs_of_pos hc_mem.1]
      exact lt_trans hc_mem.2 hδ_eps
    have hgc : g_profile (D_param b σ) (c ^ 2 / b ^ 2) < α := hε hc_dist
    have hderiv_neg : κ * c * Real.exp (-(c ^ 2 / (2 * σ ^ 2))) *
        (g_profile (D_param b σ) (c ^ 2 / b ^ 2) - α) < 0 := by
      have hpref : 0 < κ * c * Real.exp (-(c ^ 2 / (2 * σ ^ 2))) :=
        mul_pos (mul_pos hκ hc_mem.1) (Real.exp_pos _)
      exact mul_neg_of_pos_of_neg hpref (by linarith)
    rw [hc_eq] at hderiv_neg
    have hslope : (F_total α κ b σ δ - F_total α κ b σ 0) / δ < 0 := by
      simpa using hderiv_neg
    have := (div_neg_iff.mp hslope).resolve_left (fun h => by linarith)
    linarith
  obtain ⟨δ, hδ_mem, hFδ_lt⟩ := h_exists_below_0
  have hu₁_lt_F0 : F_total α κ b σ u₁ < F_total α κ b σ 0 :=
    lt_of_le_of_lt (hu₁_min ⟨le_of_lt hδ_mem.1, le_of_lt hδ_mem.2⟩) hFδ_lt
  have hu₁_pos : 0 < u₁ := by
    rcases eq_or_lt_of_le hu₁_mem.1 with rfl | hlt
    · exact absurd hu₁_lt_F0 (lt_irrefl _)
    · exact hlt
  -- Show `u₁ ≠ u_star` because `F'(u_star) > 0`, so `F(u_star - δ₂) < F(u_star)`
  have hderiv_star_pos :
      0 < κ * u_star * Real.exp (-(u_star ^ 2 / (2 * σ ^ 2))) *
        (g_profile (D_param b σ) (u_star ^ 2 / b ^ 2) - α) := by
    have hsq_eq : u_star ^ 2 / b ^ 2 = 1 - 1 / D_param b σ := by
      dsimp [u_star]
      rw [mul_pow, Real.sq_sqrt (le_of_lt hx_pos)]
      field_simp [hb0]
    rw [hsq_eq, g_profile_at_peak (ne_of_gt hD_pos)]
    have hpref : 0 < κ * u_star * Real.exp (-(u_star ^ 2 / (2 * σ ^ 2))) :=
      mul_pos (mul_pos hκ hu_pos) (Real.exp_pos _)
    exact mul_pos hpref (by linarith)
  have hu₁_lt_star : u₁ < u_star := by
    rcases eq_or_lt_of_le hu₁_mem.2 with rfl | hlt
    · exfalso
      let df : ℝ → ℝ := fun t =>
        κ * t * Real.exp (-(t ^ 2 / (2 * σ ^ 2))) *
          (g_profile (D_param b σ) (t ^ 2 / b ^ 2) - α)
      have hderiv_cont : Continuous df := by
        unfold df g_profile
        fun_prop
      have hnhds : ∀ᶠ t in nhds u_star, 0 < df t :=
        hderiv_cont.continuousAt.eventually (lt_mem_nhds hderiv_star_pos)
      rw [Metric.eventually_nhds_iff] at hnhds
      obtain ⟨ε, hε_pos, hε⟩ := hnhds
      let δ2 : ℝ := min (ε / 2) (u_star / 2)
      have hδ2_pos : 0 < δ2 := lt_min (half_pos hε_pos) (half_pos hu_pos)
      have hδ2_lt : u_star - δ2 ∈ Set.Icc (0 : ℝ) u_star := by
        constructor
        · have : δ2 ≤ u_star / 2 := min_le_right _ _
          linarith
        · linarith
      obtain ⟨c, hc_mem, hc_eq⟩ := exists_hasDerivAt_eq_slope (F_total α κ b σ) df
        (sub_lt_self u_star hδ2_pos) hF_cont.continuousOn (fun t _ => hF_hasDeriv t)
      have hc_dist : dist c u_star < ε := by
        rw [Real.dist_eq, abs_of_neg (sub_neg.mpr hc_mem.2)]
        have : δ2 < ε := lt_of_le_of_lt (min_le_left _ _) (half_lt_self hε_pos)
        linarith [hc_mem.1]
      have hpos : 0 < df c := hε hc_dist
      rw [hc_eq] at hpos
      have hden : 0 < u_star - (u_star - δ2) := by linarith
      have hnum_pos : 0 < F_total α κ b σ u_star - F_total α κ b σ (u_star - δ2) :=
        (div_pos_iff_of_pos_right hden).mp hpos
      have hmin_le : F_total α κ b σ u_star ≤ F_total α κ b σ (u_star - δ2) := hu₁_min hδ2_lt
      linarith
    · exact hlt
  have hlocmin : IsLocalMin (F_total α κ b σ) u₁ :=
    hu₁_min.isLocalMin (Icc_mem_nhds hu₁_pos hu₁_lt_star)
  exact ⟨u₁, ⟨hu₁_pos, lt_trans hu₁_lt_star hu_lt_b⟩,
    IsLocalMin.deriv_eq_zero hlocmin, hlocmin, hu₁_lt_F0⟩

/-- **Theorem 1.1(iv) (Gaussian consequence):** No fixed local hill choice `(α, σ)` with
`α > 1, σ > 0` (which only sees the `b`-independent 3-jet `(0, 0, κ, 0)`) avoids creating
a spurious interior minimum across all `b > 0`. -/
theorem theorem_1_1_no_uniform_gaussian_rule {α κ σ : ℝ} (hα : 1 < α) (hκ : 0 < κ) (hσ : 0 < σ) :
    ∃ b > 0, ∃ u₁ ∈ Set.Ioo (0 : ℝ) b,
      deriv (F_total α κ b σ) u₁ = 0 ∧
      IsLocalMin (F_total α κ b σ) u₁ ∧
      F_total α κ b σ u₁ < F_total α κ b σ 0 := by
  let D₀ : ℝ := max 3 (2 * α + 3)
  have hD₀_ge3 : 3 ≤ D₀ := le_max_left _ _
  have hD₀_gt1 : 1 < D₀ := by linarith
  have hD₀_pos : 0 < D₀ := by linarith
  let b : ℝ := σ * Real.sqrt (2 * (D₀ + 1))
  have hb_pos : 0 < b := mul_pos hσ (Real.sqrt_pos.mpr (by linarith))
  have hD_eq : D_param b σ = D₀ := by
    unfold D_param
    dsimp [b]
    rw [mul_pow, Real.sq_sqrt (by linarith)]
    have hσ0 : σ ≠ 0 := ne_of_gt hσ
    field_simp [hσ0]
    ring
  have hpeak_gt : α < Real.exp (D₀ - 1) / D₀ := by
    have ht : 0 ≤ D₀ - 1 := by linarith
    have hexp_lb : 1 + (D₀ - 1) + (D₀ - 1) ^ 2 / 2 ≤ Real.exp (D₀ - 1) := by
      have := Real.sum_le_exp_of_nonneg ht 3
      simp [Finset.sum_range_succ, Nat.factorial] at this
      linarith
    rw [lt_div_iff₀ hD₀_pos]
    have hD₀_alpha : 2 * α + 3 ≤ D₀ := le_max_right _ _
    nlinarith
  refine ⟨b, hb_pos, theorem_1_1_spurious_interior_minimum hα hκ hb_pos hσ ?_ ?_⟩
  · rwa [hD_eq]
  · rwa [hD_eq]

/-! ### Corollary 1.2 — Golden-Ratio Minimum-Height Hill -/

lemma phi_golden_gt_one : 1 < phi_golden := by
  unfold phi_golden
  have : (1 : ℝ) < Real.sqrt 5 := by
    rw [← Real.sqrt_one]
    exact Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
  linarith

lemma phi_golden_pos : 0 < phi_golden := lt_trans zero_lt_one phi_golden_gt_one

lemma phi_golden_sq : phi_golden ^ 2 = phi_golden + 1 := by
  unfold phi_golden
  have h5 : Real.sqrt 5 ^ 2 = 5 := Real.sq_sqrt (by norm_num)
  nlinarith

lemma phi_golden_char_eq : phi_golden ^ 2 - phi_golden - 1 = 0 := by
  linarith [phi_golden_sq]

/-- At `D = φ`, the width ratio `σ / b = [2(1 + D)]^{-1/2}` equals `1 / (√2 φ)`. -/
theorem corollary_1_2_width_at_phi {b σ : ℝ} (hb : 0 < b) (hσ : 0 < σ)
    (hD : D_param b σ = phi_golden) :
    σ / b = 1 / (Real.sqrt 2 * phi_golden) := by
  have hD' : b ^ 2 / (2 * σ ^ 2) = phi_golden + 1 := by
    unfold D_param at hD
    linarith
  have hφ_pos : 0 < phi_golden := phi_golden_pos
  have hsq_eq : (σ / b) ^ 2 = (1 / (Real.sqrt 2 * phi_golden)) ^ 2 := by
    have hb0 : b ≠ 0 := ne_of_gt hb
    have hσ0 : σ ≠ 0 := ne_of_gt hσ
    have hφ0 : phi_golden ≠ 0 := ne_of_gt hφ_pos
    have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
    have hφ2 : phi_golden ^ 2 = phi_golden + 1 := phi_golden_sq
    have hmul : b ^ 2 = 2 * σ ^ 2 * (phi_golden + 1) := by
      have h2σ2 : 2 * σ ^ 2 ≠ 0 := by positivity
      calc
        b ^ 2 = (b ^ 2 / (2 * σ ^ 2)) * (2 * σ ^ 2) := (div_mul_cancel₀ _ h2σ2).symm
        _ = (phi_golden + 1) * (2 * σ ^ 2) := by rw [hD']
        _ = 2 * σ ^ 2 * (phi_golden + 1) := by ring
    rw [div_pow, div_pow, one_pow, mul_pow, h2, hφ2, hmul]
    have hφ1 : phi_golden + 1 ≠ 0 := by linarith
    field_simp [hσ0, hφ1]
  have hpos1 : 0 ≤ σ / b := div_nonneg (le_of_lt hσ) (le_of_lt hb)
  have hpos2 : 0 ≤ 1 / (Real.sqrt 2 * phi_golden) := by
    have : 0 < Real.sqrt 2 * phi_golden := mul_pos (Real.sqrt_pos.mpr (by norm_num)) hφ_pos
    exact div_nonneg zero_le_one (le_of_lt this)
  exact (sq_eq_sq₀ hpos1 hpos2).mp hsq_eq

/-- At `D = φ`, the height ratio `exp(D) / (D (D + 1))` equals `exp(φ) / φ³`. -/
theorem corollary_1_2_height_at_phi :
    height_ratio phi_golden = Real.exp phi_golden / phi_golden ^ 3 := by
  unfold height_ratio
  have h : phi_golden * (phi_golden + 1) = phi_golden ^ 3 := by
    rw [← phi_golden_sq]
    ring
  rw [h]

lemma hasDerivAt_log_height_ratio {D : ℝ} (hD : 0 < D) :
    HasDerivAt (fun t : ℝ => t - Real.log t - Real.log (t + 1))
      ((D ^ 2 - D - 1) / (D * (D + 1))) D := by
  have hD0 : D ≠ 0 := ne_of_gt hD
  have hD1 : D + 1 ≠ 0 := by linarith
  have h1 : HasDerivAt (fun t : ℝ => t) 1 D := hasDerivAt_id D
  have h2 : HasDerivAt Real.log D⁻¹ D := Real.hasDerivAt_log hD0
  have h3 : HasDerivAt (fun t : ℝ => Real.log (t + 1)) (1 / (D + 1)) D := by
    have hadd : HasDerivAt (fun t : ℝ => t + 1) 1 D := by
      simpa using (hasDerivAt_id D).add_const (1 : ℝ)
    exact hadd.log hD1
  convert (h1.fun_sub h2).fun_sub h3 using 1
  field_simp [hD0, hD1]
  ring

/-- **Corollary 1.2 (Global Golden-Ratio Optimality):**
Over all `D > 0`, the escaping hill height ratio `exp(D) / (D (D + 1))` is globally minimized
at the golden ratio `D = φ = (1 + √5) / 2`, where it equals `exp(φ) / φ³`. -/
theorem corollary_1_2_golden_ratio_global_min {D : ℝ} (hD : 0 < D) :
    Real.exp phi_golden / phi_golden ^ 3 ≤ height_ratio D := by
  rw [← corollary_1_2_height_at_phi]
  let L : ℝ → ℝ := fun t => t - Real.log t - Real.log (t + 1)
  have hL_eq : ∀ t > 0, height_ratio t = Real.exp (L t) := by
    intro t ht
    unfold height_ratio L
    rw [Real.exp_sub, Real.exp_sub, Real.exp_log ht, Real.exp_log (by linarith), div_div]
  rw [hL_eq phi_golden phi_golden_pos, hL_eq D hD]
  apply Real.exp_le_exp.mpr
  let dL : ℝ → ℝ := fun t => (t ^ 2 - t - 1) / (t * (t + 1))
  have hL_diff : ∀ t > 0, HasDerivAt L (dL t) t :=
    fun t ht => hasDerivAt_log_height_ratio ht
  have hfact : ∀ t : ℝ, t ^ 2 - t - 1 = (t - phi_golden) * (t + (phi_golden - 1)) := by
    intro t
    have hsq := phi_golden_sq
    nlinarith
  rcases lt_trichotomy D phi_golden with hlt | rfl | hgt
  · have hcont : ContinuousOn L (Set.Icc D phi_golden) := fun t ht =>
      (hL_diff t (lt_of_lt_of_le hD ht.1)).continuousAt.continuousWithinAt
    obtain ⟨c, hc_mem, hc_eq⟩ := exists_hasDerivAt_eq_slope L dL hlt hcont
      (fun t ht => hL_diff t (lt_trans hD ht.1))
    have hc_pos : 0 < c := lt_trans hD hc_mem.1
    have hnum_neg : c ^ 2 - c - 1 < 0 := by
      rw [hfact c]
      have h1 : c - phi_golden < 0 := by linarith [hc_mem.2]
      have h2 : 0 < c + (phi_golden - 1) := by linarith [phi_golden_gt_one]
      exact mul_neg_of_neg_of_pos h1 h2
    have hden_pos : 0 < c * (c + 1) := mul_pos hc_pos (by linarith)
    have hslope_neg : (L phi_golden - L D) / (phi_golden - D) < 0 := by
      rw [← hc_eq]
      exact div_neg_of_neg_of_pos hnum_neg hden_pos
    have hdiff_pos : 0 < phi_golden - D := by linarith
    have := (div_neg_iff.mp hslope_neg).resolve_left (fun h => by linarith)
    linarith
  · exact le_refl _
  · have hcont : ContinuousOn L (Set.Icc phi_golden D) := fun t ht =>
      (hL_diff t (lt_of_lt_of_le phi_golden_pos ht.1)).continuousAt.continuousWithinAt
    obtain ⟨c, hc_mem, hc_eq⟩ := exists_hasDerivAt_eq_slope L dL hgt hcont
      (fun t ht => hL_diff t (lt_trans phi_golden_pos ht.1))
    have hc_pos : 0 < c := lt_trans phi_golden_pos hc_mem.1
    have hnum_pos : 0 < c ^ 2 - c - 1 := by
      rw [hfact c]
      have h1 : 0 < c - phi_golden := by linarith [hc_mem.1]
      have h2 : 0 < c + (phi_golden - 1) := by linarith [phi_golden_gt_one]
      exact mul_pos h1 h2
    have hden_pos : 0 < c * (c + 1) := mul_pos hc_pos (by linarith)
    have hslope_pos : 0 < (L D - L phi_golden) / (D - phi_golden) := by
      rw [← hc_eq]
      exact div_pos hnum_pos hden_pos
    have hdiff_pos : 0 < D - phi_golden := by linarith
    have := (div_pos_iff_of_pos_right hdiff_pos).mp hslope_pos
    linarith

/-! ### Corollary 1.3 — Exact Bounded-Lifetime Window for Decaying Hills -/

/-- **Corollary 1.3 (Decay window):** A decaying hill amplitude `β(t) = β₀ exp(-t / τ)` remains
above the required curvature floor `β_min` if and only if `t ≤ τ log(β₀ / β_min)`. -/
theorem corollary_1_3_decay_window {β₀ β_min τ t : ℝ}
    (hβ₀ : 0 < β₀) (hβm : 0 < β_min) (hτ : 0 < τ) :
    β_min ≤ β₀ * Real.exp (-(t / τ)) ↔ t ≤ τ * Real.log (β₀ / β_min) := by
  have h1 : β_min ≤ β₀ * Real.exp (-(t / τ)) ↔ β_min / β₀ ≤ Real.exp (-(t / τ)) := by
    rw [div_le_iff₀ hβ₀, mul_comm]
  rw [h1, ← Real.log_le_iff_le_exp (div_pos hβm hβ₀), Real.log_div (ne_of_gt hβm) (ne_of_gt hβ₀),
      Real.log_div (ne_of_gt hβ₀) (ne_of_gt hβm)]
  constructor
  · intro h
    have h' : t / τ ≤ Real.log β₀ - Real.log β_min := by linarith
    exact (div_le_iff₀ hτ).mp h' |>.trans_eq (mul_comm _ _)
  · intro h
    have h' : t / τ ≤ Real.log β₀ - Real.log β_min := by
      rw [div_le_iff₀ hτ]
      linarith
    linarith

end HillOrJump.EscapeThreshold
