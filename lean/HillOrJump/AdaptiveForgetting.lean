import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Order.Monotone.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic

/-!
# Theorem 2.5 — Adaptive Forgetting Dominance (H3)

Machine-checked Lean 4 formalization establishing when online adaptive forgetting
strictly dominates both memoryless erasure (`λ = 0`) and fixed/predetermined schedules
(`λ = const` or fixed exponential lifetime `τ`):

- **(i) Pathwise Dominance (`sign_gate_pathwise_dominance`, `sign_gate_success_inclusion`):**
  Along a 1D route coordinate with shared innovations `ξ`, the sign-gated retention rule
  `λ* = 1[r ≥ 0]` (effective memory force `max(r, 0)`) dominates EVERY retention sequence
  `λ_n ∈ [0, 1]` pathwise (`x_n ≤ y_n` for all `n`). Hence whenever any policy reaches the
  goal `g` without returning to `a`, the sign gate also succeeds, no later.
- **(ii) Constant-Retention Failure (`every_constant_retention_fails`):**
  When a retained hill re-intersects the forward route and lifts the forward ridge by at
  least `λ a ρ` with `a(1 - ρ) ≤ U(r₂) - U(A)`, NO constant retention `λ ∈ [0, 1]` makes
  the forward exit lower than the return exit.
- **(iii) Macrostate Criterion & Separation (`reaches_goal_iff`, `adaptive_forgetting_dominance`,
  `separation_nonempty`):**
  In the triple-well + narrow-corridor chain `A → B → C → G`, the goal is reached iff
  `λ_B > λ_guard` and `λ_C ≤ λ_corr`. Whenever `λ_corr ≤ λ_guard` (nonempty for every hill
  as corridor width `w → 0`), NO constant `λ` succeeds, while adaptive forgetting succeeds in 3 steps.
- **(iv) Predetermined Exponential Lifetimes (`exponential_lifetime_iff`):**
  Some fixed exponential lifetime `τ > 0` satisfies both the return guard at `t_B` and the
  corridor ceiling at `t_C` iff `t_B log(1 / λ_corr) < t_C log(1 / λ_guard)`.
-/

namespace HillOrJump.AdaptiveForgetting

/-- Four macrostates of the triple well with a narrow corridor on the forward exit. -/
inductive Site | A | B | C | G deriving DecidableEq

open Site

/-- Lowest-exit dynamics under site-dependent retention policy `pol : Site → ℝ`.
`gapB = U(r₂) - U(A)` is the barrier deficit at `B`; `lift` is the net lift of the return
ridge over the forward ridge; `push` is the transverse force at the corridor wall `wall = k w`. -/
noncomputable def step (gapB wall : ℝ) (lift push : ℝ → ℝ) (pol : Site → ℝ) : Site → Site
  | A => B
  | B => if gapB < lift (pol B) then C else A
  | C => if push (pol C) ≤ wall then G else B
  | G => G

variable {gapB wall liftSlope pushSlope : ℝ}

/-- Return-guard retention threshold `λ_guard = gapB / liftSlope`. -/
noncomputable def lamGuard (gapB liftSlope : ℝ) : ℝ := gapB / liftSlope

/-- Corridor interference ceiling `λ_corr = wall / pushSlope`. -/
noncomputable def lamCorr (wall pushSlope : ℝ) : ℝ := wall / pushSlope

private lemma never_of_invariant {T : Site → Site} (S : Set Site) (hA : A ∈ S) (hG : G ∉ S)
    (hS : ∀ s ∈ S, T s ∈ S) : ∀ n : ℕ, T^[n] A ≠ G := by
  have h : ∀ n : ℕ, T^[n] A ∈ S := by
    intro n
    induction n with
    | zero => simpa using hA
    | succ k ih => rw [Function.iterate_succ_apply']; exact hS _ ih
  intro n hn; exact hG (hn ▸ h n)

/-- **Theorem 2.5(i) (Pathwise Dominance of the Sign Gate):**
On a route coordinate with frozen drift `b`, memory force `r`, shared noise `ξ`, and ANY
retention schedule `lam n ∈ [0, 1]`, the sign gate `lam* = 1[r ≥ 0]` satisfies `x n ≤ y n`
for every step `n` under monotonicity of the gated step map. -/
theorem sign_gate_pathwise_dominance {b r : ℝ → ℝ} {η : ℝ} (hη : 0 ≤ η)
    (hmono : Monotone fun x => x + η * (b x + max (r x) 0))
    (ξ lam x y : ℕ → ℝ) (h01 : ∀ n, 0 ≤ lam n ∧ lam n ≤ 1)
    (hx : ∀ n, x (n + 1) = x n + η * (b (x n) + lam n * r (x n)) + ξ n)
    (hy : ∀ n, y (n + 1) = y n + η * (b (y n) + max (r (y n)) 0) + ξ n)
    (h0 : x 0 ≤ y 0) : ∀ n, x n ≤ y n := by
  intro n
  induction n with
  | zero => exact h0
  | succ k ih =>
    have hgate : lam k * r (x k) ≤ max (r (x k)) 0 := by
      rcases le_total 0 (r (x k)) with hr | hr
      · exact (mul_le_of_le_one_left hr (h01 k).2).trans (le_max_left _ _)
      · exact (mul_nonpos_of_nonneg_of_nonpos (h01 k).1 hr).trans (le_max_right _ _)
    have h1 : η * (b (x k) + lam k * r (x k)) ≤ η * (b (x k) + max (r (x k)) 0) :=
      mul_le_mul_of_nonneg_left (by linarith) hη
    have h2 := hmono ih
    simp only at h2
    rw [hx k, hy k]; linarith

/-- **Theorem 2.5(i), Corollary (Success-Before-Return Inclusion):**
If any retention policy reaches goal `g` by step `n` without returning to `a`, the sign gate
also succeeds without returning, no later. -/
theorem sign_gate_success_inclusion {x y : ℕ → ℝ} {a g : ℝ} (hxy : ∀ n, x n ≤ y n) {n : ℕ}
    (hgoal : g ≤ x n) (hsafe : ∀ k ≤ n, a < x k) : g ≤ y n ∧ ∀ k ≤ n, a < y k :=
  ⟨hgoal.trans (hxy n), fun k hk => (hsafe k hk).trans_le (hxy k)⟩

/-- **Theorem 2.5(ii) (Every Constant Retention Fails under Forward-Route Re-Intersection):**
If the hill lifts the return ridge by `lam * a` and lifts the forward ridge by at least
`lam * a * ρ` with `a * (1 - ρ) ≤ Ur - UA`, then `UA + lam * a ≤ fwd` for all `lam ∈ [0, 1]`. -/
theorem every_constant_retention_fails {UA Ur a ρ fwd : ℝ} (ha : 0 ≤ a)
    (hgap : a * (1 - ρ) ≤ Ur - UA) (hpos : 0 ≤ Ur - UA)
    {lam : ℝ} (h0 : 0 ≤ lam) (h1 : lam ≤ 1) (hfwd : Ur + lam * a * ρ ≤ fwd) : UA + lam * a ≤ fwd := by
  have : lam * (a * (1 - ρ)) ≤ Ur - UA := by
    rcases le_total 0 (a * (1 - ρ)) with h | h
    · exact (mul_le_of_le_one_left h h1).trans hgap
    · exact (mul_nonpos_of_nonneg_of_nonpos h0 h).trans hpos
  nlinarith

/-- **Theorem 2.5(iii), Part 1 (Exact Macrostate Success Criterion):**
The goal `G` is reached if and only if `pol B > λ_guard` and `pol C ≤ λ_corr`. -/
theorem reaches_goal_iff (hl : 0 < liftSlope) (hp : 0 < pushSlope) (pol : Site → ℝ) :
    (∃ n : ℕ, (step gapB wall (liftSlope * ·) (pushSlope * ·) pol)^[n] A = G) ↔
      lamGuard gapB liftSlope < pol B ∧ pol C ≤ lamCorr wall pushSlope := by
  have e1 : lamGuard gapB liftSlope < pol B ↔ gapB < liftSlope * pol B := by
    unfold lamGuard; rw [div_lt_iff₀ hl, mul_comm]
  have e2 : pol C ≤ lamCorr wall pushSlope ↔ pushSlope * pol C ≤ wall := by
    unfold lamCorr; rw [le_div_iff₀ hp, mul_comm]
  rw [e1, e2]
  constructor
  · rintro ⟨n, hn⟩
    by_contra hcon
    rcases not_and_or.mp hcon with hB | hC
    · refine never_of_invariant ({A, B} : Set Site) (by simp) (by simp) ?_ n hn
      rintro s (rfl | rfl)
      · simp [step]
      · simp [step, hB]
    · refine never_of_invariant ({A, B, C} : Set Site) (by simp) (by simp) ?_ n hn
      rintro s (rfl | rfl | rfl)
      · simp [step]
      · by_cases h : gapB < liftSlope * pol B <;> simp [step, h]
      · simp [step, hC]
  · rintro ⟨hB, hC⟩
    exact ⟨3, by simp [Function.iterate_succ, step, hB, hC]⟩

/-- **Theorem 2.5(iii), Part 2 (Adaptive Forgetting Dominance over All Constant Schedules):**
When `λ_corr ≤ λ_guard`, NO constant retention `lam` (including `erase` `lam = 0` and
`constant` `lam = 1`) reaches `G`, while every adaptive policy with `pol B > λ_guard` and
`pol C ≤ λ_corr` reaches `G` in 3 steps. -/
theorem adaptive_forgetting_dominance (hl : 0 < liftSlope) (hp : 0 < pushSlope)
    (hsep : lamCorr wall pushSlope ≤ lamGuard gapB liftSlope) :
    (∀ lam : ℝ, ¬ ∃ n : ℕ, (step gapB wall (liftSlope * ·) (pushSlope * ·) (fun _ => lam))^[n] A = G) ∧
    (∀ pol : Site → ℝ, lamGuard gapB liftSlope < pol B → pol C ≤ lamCorr wall pushSlope →
      (step gapB wall (liftSlope * ·) (pushSlope * ·) pol)^[3] A = G) := by
  constructor
  · intro lam h
    have := (reaches_goal_iff hl hp (fun _ => lam)).mp h
    linarith [this.1, this.2]
  · intro pol hB hC
    have e1 : gapB < liftSlope * pol B := by
      unfold lamGuard at hB; rwa [div_lt_iff₀ hl, mul_comm] at hB
    have e2 : pushSlope * pol C ≤ wall := by
      unfold lamCorr at hC; rwa [le_div_iff₀ hp, mul_comm] at hC
    simp [Function.iterate_succ, step, e1, e2]

/-- **Theorem 2.5(iii), Part 3 (Non-Emptiness of the Separation Regime):**
For any positive guard threshold `g > 0` and hill force `f(w) ≥ f₀ > 0`, all sufficiently
narrow corridors `w ≤ g f₀ / k` satisfy `k w / f(w) ≤ g`. -/
theorem separation_nonempty {k f0 g : ℝ} (hk : 0 < k) (hf0 : 0 < f0) (hg : 0 < g)
    (f : ℝ → ℝ) (hf : ∀ w, 0 < w → f0 ≤ f w) :
    ∃ w0 > 0, ∀ w, 0 < w → w ≤ w0 → k * w / f w ≤ g := by
  refine ⟨g * f0 / k, by positivity, fun w hw hw0 => ?_⟩
  have hfw : 0 < f w := lt_of_lt_of_le hf0 (hf w hw)
  rw [div_le_iff₀ hfw]
  have h1 : k * w ≤ g * f0 := by
    rw [le_div_iff₀ hk] at hw0; linarith
  exact h1.trans (mul_le_mul_of_nonneg_left (hf w hw) hg.le)

/-- **Theorem 2.5(iv) (Predetermined Exponential Lifetimes):**
An exponential decay schedule `exp(-s t)` (`s = 1 / τ > 0`) clears the return guard `g` at
time `tB` and falls below corridor ceiling `c` at time `tC` iff `tB (-log c) < tC (-log g)`. -/
theorem exponential_lifetime_iff {g c tB tC : ℝ} (hg0 : 0 < g) (hg1 : g < 1)
    (hc0 : 0 < c) (_hc1 : c < 1) (htB : 0 < tB) (htC : 0 < tC) :
    (∃ s : ℝ, 0 < s ∧ g < Real.exp (-(s * tB)) ∧ Real.exp (-(s * tC)) ≤ c) ↔
      tB * -Real.log c < tC * -Real.log g := by
  have hlg : Real.log g < 0 := Real.log_neg hg0 hg1
  constructor
  · rintro ⟨s, hs, h1, h2⟩
    have h1' : Real.log g < -(s * tB) := (Real.log_lt_iff_lt_exp hg0).mpr h1
    have h2' : -(s * tC) ≤ Real.log c := (Real.le_log_iff_exp_le hc0).mpr h2
    have a1 : tB * -Real.log c ≤ tB * (s * tC) := by
      apply mul_le_mul_of_nonneg_left _ htB.le; linarith
    have a2 : tC * (s * tB) < tC * -Real.log g := by
      apply mul_lt_mul_of_pos_left _ htC; linarith
    calc tB * -Real.log c ≤ tB * (s * tC) := a1
      _ = tC * (s * tB) := by ring
      _ < _ := a2
  · intro h
    have hlo : -Real.log c / tC < -Real.log g / tB := by
      rw [div_lt_div_iff₀ htC htB]; linarith
    have hpos : 0 < -Real.log g / tB := div_pos (by linarith) htB
    obtain ⟨s, hs1, hs2⟩ := exists_between (max_lt hlo hpos)
    have hs0 : 0 < s := lt_of_le_of_lt (le_max_right _ _) hs1
    have hsc : -Real.log c / tC < s := lt_of_le_of_lt (le_max_left _ _) hs1
    refine ⟨s, hs0, ?_, ?_⟩
    · rw [← Real.log_lt_iff_lt_exp hg0]
      rw [lt_div_iff₀ htB] at hs2; linarith
    · rw [← Real.le_log_iff_exp_le hc0]
      rw [div_lt_iff₀ htC] at hsc; linarith

end HillOrJump.AdaptiveForgetting
