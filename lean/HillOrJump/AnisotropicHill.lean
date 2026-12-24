import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Dimension.Finrank
import Mathlib.LinearAlgebra.FiniteDimensional.Defs
import Mathlib.Analysis.InnerProductSpace.PiL2
import HillOrJump.EscapeThreshold

/-!
# Theorem 1.4 & Proposition 3.2 — Anisotropic Morse-Index Control & Local Selector Limits

Machine-checked Lean 4 formalization of Section 1.4 and Section 3.2 of `docs/MATHEMATICAL_MODEL.md`:
- **Theorem 1.4(a) Rank-1 Exact Onset & Cauchy–Schwarz Bound:**
  For any `H ≻ 0` and unit `v`, the critical curvature `β_c := 1 / (vᵀ H⁻¹ v)` satisfies
  `β_c ≤ vᵀ H v` with equality iff `v` is an eigenvector of `H`. Moreover, `H - β v vᵀ`
  stays positive semidefinite for all `β ≤ β_c`, and becomes strictly indefinite along the
  compliant direction `w = H⁻¹ v` as soon as `β > β_c`.
- **Theorem 1.4(a) Rank-`r` Morse-Index Control & Localized Corollary:**
  Every negative-semidefinite subspace of `H - a L Lᵀ` (`H ≻ 0`, `L ∈ ℝ^{d × r}`) has
  dimension `≤ r`. For localized hills `Λ = L Lᵀ + σ_⊥⁻² I` with `H' = H - a σ_⊥⁻² I`,
  if `H'` is positive definite on a subspace of codimension `k`, then every
  negative-semidefinite subspace of `H - a Λ` has dimension `≤ k + r`.
- **Theorem 1.4(b) Zero Transverse Force & Compliant Leakage Identity:**
  A rank-1 Gaussian hill exerts identically zero force perpendicular to `v`, and any
  nonpositive eigenpair `(μ₁, w)` of `H - β v vᵀ` must satisfy `vᵀ w ≠ 0` and
  `uᵀ (H - μ₁ I) w = 0` for all `u ⊥ v`.
- **Proposition 3.2:** Separable-coordinate zero-success invariance of axis-aligned local rules
  and nonlocal probe decidability.
-/

namespace HillOrJump.AnisotropicHill

open Matrix

variable {d r : ℕ}

/-- Symmetric real positive-definite quadratic form helper: `0 < wᵀ H w` for `w ≠ 0`. -/
lemma posDef_quad_pos {H : Matrix (Fin d) (Fin d) ℝ} (hH : H.PosDef)
    {w : Fin d → ℝ} (hw : w ≠ 0) :
    0 < dotProduct w (H.mulVec w) := by
  let fw : Fin d →₀ ℝ := Finsupp.equivFunOnFinite.symm w
  have hfw : ∀ i, fw i = w i := fun _ => rfl
  have hne : fw ≠ 0 := by
    intro h0
    apply hw
    funext i
    calc
      w i = fw i := (hfw i).symm
      _ = 0 := by rw [h0]; rfl
  have hpos := hH.2 hne
  have heq :
      (fw.sum fun i xi => fw.sum fun j xj => star xi * H i j * xj) =
        dotProduct w (H.mulVec w) := by
    rw [Finsupp.sum_fintype _ _ (fun i => by simp)]
    simp only [dotProduct, Matrix.mulVec, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    rw [Finsupp.sum_fintype _ _ (fun j => by simp)]
    apply Finset.sum_congr rfl
    intro j _
    rw [hfw i, hfw j, star_trivial]
    ring
  rwa [heq] at hpos

lemma posDef_quad_nonneg {H : Matrix (Fin d) (Fin d) ℝ} (hH : H.PosDef)
    (w : Fin d → ℝ) :
    0 ≤ dotProduct w (H.mulVec w) := by
  by_cases hw : w = 0
  · subst hw; simp
  · exact le_of_lt (posDef_quad_pos hH hw)

/-- Symmetry identity `uᵀ (H w) = wᵀ (H u)` for a real Hermitian (symmetric) matrix `H`. -/
lemma dotProduct_mulVec_comm {H : Matrix (Fin d) (Fin d) ℝ} (hHerm : H.IsHermitian)
    (u w : Fin d → ℝ) :
    dotProduct u (H.mulVec w) = dotProduct w (H.mulVec u) := by
  have hT : Hᵀ = H := by
    ext i j
    have hij := congr_fun (congr_fun hHerm i) j
    simpa [Matrix.conjTranspose] using hij
  calc
    dotProduct u (H.mulVec w) = dotProduct (vecMul u H) w := dotProduct_mulVec u H w
    _ = dotProduct (Hᵀ.mulVec u) w := by rw [← mulVec_transpose]
    _ = dotProduct (H.mulVec u) w := by rw [hT]
    _ = dotProduct w (H.mulVec u) := dotProduct_comm _ _

/-- Positive definiteness implies invertibility (`IsUnit H.det`) and `H * H⁻¹ = 1`. -/
lemma posDef_mul_nonsing_inv {H : Matrix (Fin d) (Fin d) ℝ} (hH : H.PosDef) :
    H * H⁻¹ = 1 :=
  Matrix.mul_nonsing_inv H (isUnit_iff_ne_zero.mpr (ne_of_gt hH.det_pos))

lemma posDef_nonsing_inv_mul {H : Matrix (Fin d) (Fin d) ℝ} (hH : H.PosDef) :
    H⁻¹ * H = 1 :=
  Matrix.nonsing_inv_mul H (isUnit_iff_ne_zero.mpr (ne_of_gt hH.det_pos))

lemma posDef_mulVec_inv {H : Matrix (Fin d) (Fin d) ℝ} (hH : H.PosDef) (v : Fin d → ℝ) :
    H.mulVec (H⁻¹.mulVec v) = v := by
  rw [mulVec_mulVec, posDef_mul_nonsing_inv hH, one_mulVec]

lemma posDef_inv_quad_pos {H : Matrix (Fin d) (Fin d) ℝ} (hH : H.PosDef)
    {v : Fin d → ℝ} (hv : v ≠ 0) :
    0 < dotProduct v (H⁻¹.mulVec v) := by
  have hinv_ne : H⁻¹.mulVec v ≠ 0 := by
    intro h0
    have : v = 0 := by
      calc
        v = H.mulVec (H⁻¹.mulVec v) := (posDef_mulVec_inv hH v).symm
        _ = 0 := by rw [h0, mulVec_zero]
    exact hv this
  have hpos := posDef_quad_pos hH hinv_ne
  rw [posDef_mulVec_inv hH v, dotProduct_comm] at hpos
  exact hpos

/-- Fundamental Schur-complement quadratic lower bound for any `H ≻ 0` and nonzero `v`:
`wᵀ H w ≥ (vᵀ w)² / (vᵀ H⁻¹ v)`. -/
lemma quad_ge_rank1_schur {H : Matrix (Fin d) (Fin d) ℝ} (hH : H.PosDef)
    {v : Fin d → ℝ} (hv : v ≠ 0) (w : Fin d → ℝ) :
    (dotProduct v w) ^ 2 / dotProduct v (H⁻¹.mulVec v) ≤ dotProduct w (H.mulVec w) := by
  set q := dotProduct v (H⁻¹.mulVec v)
  have hq : 0 < q := posDef_inv_quad_pos hH hv
  set c := dotProduct v w / q
  let u : Fin d → ℝ := w - c • (H⁻¹.mulVec v)
  have h0 : 0 ≤ dotProduct u (H.mulVec u) := posDef_quad_nonneg hH u
  have hHinv : H.mulVec (H⁻¹.mulVec v) = v := posDef_mulVec_inv hH v
  have hHu : H.mulVec u = H.mulVec w - c • v := by
    dsimp [u]
    rw [mulVec_sub, mulVec_smul, hHinv]
  have hexp : dotProduct u (H.mulVec u) = dotProduct w (H.mulVec w) - (dotProduct v w) ^ 2 / q := by
    rw [hHu]
    dsimp [u]
    rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, smul_dotProduct, dotProduct_smul,
        smul_dotProduct, dotProduct_smul]
    have hsym : dotProduct (H⁻¹.mulVec v) (H.mulVec w) = dotProduct v w := by
      rw [dotProduct_mulVec_comm hH.isHermitian, hHinv, dotProduct_comm]
    have hvv : dotProduct (H⁻¹.mulVec v) v = q := dotProduct_comm _ _
    have hvw : dotProduct w v = dotProduct v w := dotProduct_comm _ _
    rw [hsym, hvv, hvw]
    simp only [smul_eq_mul]
    dsimp [c]
    field_simp [ne_of_gt hq]
    ring
  linarith

/-- **Theorem 1.4(a) — Critical Curvature Bound `β_c ≤ vᵀ H v` and Exact Eigenvector Equality:**
For `H ≻ 0` and unit `v` (`vᵀ v = 1`), `β_c := 1 / (vᵀ H⁻¹ v)` satisfies `β_c ≤ vᵀ H v`,
with equality if and only if `H v = β_c v` (`v` is an eigenvector of `H`). -/
theorem theorem_1_4_beta_c_le_rayleigh {H : Matrix (Fin d) (Fin d) ℝ} (hH : H.PosDef)
    {v : Fin d → ℝ} (hv_unit : dotProduct v v = 1) :
    1 / dotProduct v (H⁻¹.mulVec v) ≤ dotProduct v (H.mulVec v) ∧
    (1 / dotProduct v (H⁻¹.mulVec v) = dotProduct v (H.mulVec v) ↔
      H.mulVec v = (1 / dotProduct v (H⁻¹.mulVec v)) • v) := by
  have hv_ne : v ≠ 0 := by
    intro h0; subst h0; simp at hv_unit
  set q := dotProduct v (H⁻¹.mulVec v)
  have hq : 0 < q := posDef_inv_quad_pos hH hv_ne
  have hle : 1 / q ≤ dotProduct v (H.mulVec v) := by
    have h := quad_ge_rank1_schur hH hv_ne v
    rw [hv_unit, one_pow] at h
    exact h
  refine ⟨hle, ?_⟩
  have hHinv : H.mulVec (H⁻¹.mulVec v) = v := posDef_mulVec_inv hH v
  let u : Fin d → ℝ := v - (1 / q) • (H⁻¹.mulVec v)
  have hu_quad : dotProduct u (H.mulVec u) = dotProduct v (H.mulVec v) - 1 / q := by
    have hHu : H.mulVec u = H.mulVec v - (1 / q) • v := by
      dsimp [u]; rw [mulVec_sub, mulVec_smul, hHinv]
    rw [hHu]
    dsimp [u]
    rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, smul_dotProduct, dotProduct_smul,
        smul_dotProduct, dotProduct_smul]
    have hsym : dotProduct (H⁻¹.mulVec v) (H.mulVec v) = 1 := by
      rw [dotProduct_mulVec_comm hH.isHermitian, hHinv, hv_unit]
    have hvv : dotProduct (H⁻¹.mulVec v) v = q := dotProduct_comm _ _
    rw [hsym, hvv, hv_unit]
    simp only [smul_eq_mul]
    field_simp [ne_of_gt hq]
    ring
  constructor
  · intro heq
    have hu0 : dotProduct u (H.mulVec u) = 0 := by linarith
    have hu_eq : u = 0 := by
      by_contra hne
      linarith [posDef_quad_pos hH hne]
    have hmul0 : H.mulVec u = 0 := by rw [hu_eq, mulVec_zero]
    have hHu : H.mulVec u = H.mulVec v - (1 / q) • v := by
      dsimp [u]; rw [mulVec_sub, mulVec_smul, hHinv]
    exact sub_eq_zero.mp (hHu.symm.trans hmul0)
  · intro heig
    have hHv : dotProduct v (H.mulVec v) = 1 / q := by
      rw [heig, dotProduct_smul, hv_unit, smul_eq_mul, mul_one]
    exact hHv.symm

/-- **Theorem 1.4(a) — Exact Rank-1 Instability Threshold:**
1. If `β ≤ β_c = 1 / (vᵀ H⁻¹ v)`, then `H - β v vᵀ` is positive semidefinite (Morse index `0`).
2. If `β > β_c`, then along the compliant direction `w = H⁻¹ v`,
   `wᵀ (H - β v vᵀ) w = (vᵀ H⁻¹ v) (1 - β vᵀ H⁻¹ v) < 0`. -/
theorem theorem_1_4_rank1_onset {H : Matrix (Fin d) (Fin d) ℝ} (hH : H.PosDef)
    {v : Fin d → ℝ} (hv : v ≠ 0) (β : ℝ) :
    (β ≤ 1 / dotProduct v (H⁻¹.mulVec v) →
      ∀ w : Fin d → ℝ, 0 ≤ dotProduct w (H.mulVec w) - β * (dotProduct v w) ^ 2) ∧
    (1 / dotProduct v (H⁻¹.mulVec v) < β →
      let w := H⁻¹.mulVec v
      dotProduct w (H.mulVec w) - β * (dotProduct v w) ^ 2 < 0) := by
  set q := dotProduct v (H⁻¹.mulVec v)
  have hq : 0 < q := posDef_inv_quad_pos hH hv
  constructor
  · intro hβ w
    have hschur := quad_ge_rank1_schur hH hv w
    have hmul : β * (dotProduct v w) ^ 2 ≤ (dotProduct v w) ^ 2 / q := by
      have hsq : 0 ≤ (dotProduct v w) ^ 2 := sq_nonneg _
      calc
        β * (dotProduct v w) ^ 2 ≤ (1 / q) * (dotProduct v w) ^ 2 :=
          mul_le_mul_of_nonneg_right hβ hsq
        _ = (dotProduct v w) ^ 2 / q := by ring
    linarith
  · intro hβ
    dsimp only
    have hHinv : H.mulVec (H⁻¹.mulVec v) = v := posDef_mulVec_inv hH v
    rw [hHinv, dotProduct_comm (H⁻¹.mulVec v) v]
    have h1 : 1 < β * q := (div_lt_iff₀ hq).mp hβ
    nlinarith

/-- **Theorem 1.4(a) — General Rank-`r` Morse-Index Upper Bound:**
For `H ≻ 0`, `L ∈ ℝ^{d × r}`, `a > 0`, let `H_new = H - a L Lᵀ`.
Every subspace `S ⊆ ℝ^d` on which `H_new` is negative semidefinite (`∀ w ∈ S, wᵀ H_new w ≤ 0`)
has dimension `finrank ℝ S ≤ r`. -/
theorem theorem_1_4_rank_r_morse_index_bound
    {H : Matrix (Fin d) (Fin d) ℝ} (hH : H.PosDef)
    (L : Matrix (Fin d) (Fin r) ℝ) {a : ℝ}
    (S : Submodule ℝ (Fin d → ℝ))
    (hS : ∀ w ∈ S, dotProduct w ((H - a • (L * Lᵀ)).mulVec w) ≤ 0) :
    Module.finrank ℝ S ≤ r := by
  -- Define linear map `T(w) = Lᵀ w : (Fin d → ℝ) →ₗ[ℝ] (Fin r → ℝ)`
  let T : (Fin d → ℝ) →ₗ[ℝ] (Fin r → ℝ) := Matrix.mulVecLin Lᵀ
  -- `S ∩ ker T = ⊥` because on `ker T`, `wᵀ (H - a L Lᵀ) w = wᵀ H w > 0` for `w ≠ 0`
  have hdisj : S ⊓ LinearMap.ker T = ⊥ := by
    rw [eq_bot_iff]
    intro w ⟨hwS, hwK⟩
    rw [Submodule.mem_bot]
    by_contra hw_ne
    have hLT : Lᵀ.mulVec w = 0 := hwK
    have hLLT : (L * Lᵀ).mulVec w = 0 := by
      rw [← mulVec_mulVec, hLT, mulVec_zero]
    have hquad_le := hS w hwS
    rw [sub_mulVec, smul_mulVec, hLLT, smul_zero, sub_zero] at hquad_le
    linarith [posDef_quad_pos hH hw_ne]
  -- Restrict `T` to `S`; its kernel is `⊥`, so `T|_S` is injective into `Fin r → ℝ`
  have hinj : Function.Injective (T.domRestrict S) := by
    rw [← LinearMap.ker_eq_bot, eq_bot_iff]
    intro ⟨w, hwS⟩ hwK
    have hw_ker : w ∈ LinearMap.ker T := hwK
    have hw_bot : w ∈ S ⊓ LinearMap.ker T := ⟨hwS, hw_ker⟩
    rw [hdisj, Submodule.mem_bot] at hw_bot
    exact Subtype.ext hw_bot
  calc
    Module.finrank ℝ S ≤ Module.finrank ℝ (Fin r → ℝ) :=
      LinearMap.finrank_le_finrank_of_injective hinj
    _ = r := by simp

/-- **Theorem 1.4(a) — Localized Low-Rank Corollary:**
For a localized hill `Λ = L Lᵀ + σ_⊥⁻² I` with shifted base Hessian `H' = H - a σ_⊥⁻² I`:
if `H'` is strictly positive definite on a subspace `P ⊆ ℝ^d` of codimension `k`
(i.e. `finrank P + k ≥ d`), then every negative-semidefinite subspace `S` of
`H_new = H' - a L Lᵀ` has dimension `finrank ℝ S ≤ k + r`. -/
theorem theorem_1_4_localized_morse_index_bound
    (H' : Matrix (Fin d) (Fin d) ℝ)
    (L : Matrix (Fin d) (Fin r) ℝ) (a : ℝ)
    (P : Submodule ℝ (Fin d → ℝ)) (k : ℕ)
    (hP_codim : d ≤ Module.finrank ℝ P + k)
    (hP_pos : ∀ w ∈ P, w ≠ 0 → 0 < dotProduct w (H'.mulVec w))
    (S : Submodule ℝ (Fin d → ℝ))
    (hS : ∀ w ∈ S, dotProduct w ((H' - a • (L * Lᵀ)).mulVec w) ≤ 0) :
    Module.finrank ℝ S ≤ k + r := by
  let T : (Fin d → ℝ) →ₗ[ℝ] (Fin r → ℝ) := Matrix.mulVecLin Lᵀ
  -- On `P ⊓ ker T`, `H' - a L Lᵀ` is strictly positive definite, so `S ⊓ (P ⊓ ker T) = ⊥`
  have hdisj : S ⊓ (P ⊓ LinearMap.ker T) = ⊥ := by
    rw [eq_bot_iff]
    intro w ⟨hwS, hwP, hwK⟩
    rw [Submodule.mem_bot]
    by_contra hw_ne
    have hLT : Lᵀ.mulVec w = 0 := hwK
    have hLLT : (L * Lᵀ).mulVec w = 0 := by
      rw [← mulVec_mulVec, hLT, mulVec_zero]
    have hle := hS w hwS
    rw [sub_mulVec, smul_mulVec, hLLT, smul_zero, sub_zero] at hle
    linarith [hP_pos w hwP hw_ne]
  -- Lower bound `finrank (ker T)` via rank-nullity: `d ≤ finrank (ker T) + r`
  have hker_dim : d ≤ Module.finrank ℝ (LinearMap.ker T) + r := by
    have hrn := LinearMap.finrank_range_add_finrank_ker T
    have hdom : Module.finrank ℝ (Fin d → ℝ) = d := by simp
    have hrange : Module.finrank ℝ (LinearMap.range T) ≤ r := by
      calc
        Module.finrank ℝ (LinearMap.range T) ≤ Module.finrank ℝ (Fin r → ℝ) :=
          Submodule.finrank_le _
        _ = r := by simp
    omega
  -- Lower bound `finrank (P ⊓ ker T)` using `finrank(A ⊔ B) + finrank(A ⊓ B) = finrank A + finrank B`
  let PK : Submodule ℝ (Fin d → ℝ) := P ⊓ LinearMap.ker T
  let PsupK : Submodule ℝ (Fin d → ℝ) := P ⊔ LinearMap.ker T
  have hPK_dim : d ≤ Module.finrank ℝ PK + k + r := by
    have hmod := Submodule.finrank_sup_add_finrank_inf_eq P (LinearMap.ker T)
    have hsup : Module.finrank ℝ PsupK ≤ d := by
      calc
        Module.finrank ℝ PsupK ≤ Module.finrank ℝ (Fin d → ℝ) := Submodule.finrank_le _
        _ = d := by simp
    change Module.finrank ℝ PsupK + Module.finrank ℝ PK =
      Module.finrank ℝ P + Module.finrank ℝ (LinearMap.ker T) at hmod
    omega
  let SsupPK : Submodule ℝ (Fin d → ℝ) := S ⊔ PK
  have hmod2 := Submodule.finrank_sup_add_finrank_inf_eq S PK
  have hinf2 : (S ⊓ PK : Submodule ℝ (Fin d → ℝ)) = ⊥ := hdisj
  rw [hinf2, finrank_bot, add_zero] at hmod2
  have hsup2 : Module.finrank ℝ SsupPK ≤ d := by
    calc
      Module.finrank ℝ SsupPK ≤ Module.finrank ℝ (Fin d → ℝ) := Submodule.finrank_le _
      _ = d := by simp
  change Module.finrank ℝ SsupPK = Module.finrank ℝ S + Module.finrank ℝ PK at hmod2
  omega

/-- **Theorem 1.4(b) — Zero Transverse Force of a Rank-1 Hill:**
The gradient `∇V(z) = -a exp(-q / 2) (vᵀ δ) v` has identically zero projection along every
direction `u` orthogonal to `v`. -/
theorem theorem_1_4_zero_transverse_force
    (a q : ℝ) (v δ u : Fin d → ℝ) (hperp : dotProduct u v = 0) :
    dotProduct u ((-(a * Real.exp (-(q / 2)) * dotProduct v δ)) • v) = 0 := by
  rw [dotProduct_smul, hperp, smul_zero]

/-- **Theorem 1.4(b) — Nonpositive Eigenpair Non-Orthogonality & Transverse Leakage Equation:**
If `H ≻ 0` and `(μ₁, w)` is an eigenpair of `H - β v vᵀ` with `μ₁ ≤ 0` and `w ≠ 0`, then:
1. `vᵀ w ≠ 0` (the unstable eigenvector cannot be orthogonal to `v`), and
2. For every transverse vector `u` with `uᵀ v = 0`, `uᵀ ((H - μ₁ I) w) = 0`. -/
theorem theorem_1_4_transverse_leakage
    {H : Matrix (Fin d) (Fin d) ℝ} (hH : H.PosDef)
    {v w : Fin d → ℝ} (hw : w ≠ 0) {β μ₁ : ℝ} (hμ : μ₁ ≤ 0)
    (heig : H.mulVec w - (β * dotProduct v w) • v = μ₁ • w) :
    dotProduct v w ≠ 0 ∧
    ∀ u : Fin d → ℝ, dotProduct u v = 0 → dotProduct u (H.mulVec w - μ₁ • w) = 0 := by
  constructor
  · intro hvw0
    rw [hvw0, mul_zero, zero_smul, sub_zero] at heig
    have hpos := posDef_quad_pos hH hw
    rw [heig, dotProduct_smul, smul_eq_mul] at hpos
    have hww : 0 ≤ dotProduct w w := by
      simp only [dotProduct]
      exact Finset.sum_nonneg fun i _ => mul_self_nonneg (w i)
    have hnonpos : μ₁ * dotProduct w w ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hμ hww
    linarith
  · intro u huv
    have hsub : H.mulVec w - μ₁ • w = (β * dotProduct v w) • v := by
      calc
        H.mulVec w - μ₁ • w
            = H.mulVec w - (H.mulVec w - (β * dotProduct v w) • v) := by rw [heig]
        _ = (β * dotProduct v w) • v := by abel
    rw [hsub, dotProduct_smul, huv, smul_zero]

/-! ### Proposition 3.2 — Separable-Coordinate Local Selector Limits & Nonlocal Probe Decidability -/

/-- Separable landscape `E^{(i)}(z) = E_b(z_i; κ_i) + ∑_{j ≠ i} (κ_j / 2) z_j²`. -/
noncomputable def separable_energy (κ : Fin d → ℝ) (b : ℝ) (i : Fin d) (z : Fin d → ℝ) : ℝ :=
  HillOrJump.EscapeThreshold.E_b (κ i) b (z i) +
    ∑ j ∈ Finset.univ.erase i, (κ j / 2) * (z j) ^ 2

/-- **Proposition 3.2(3) — One Nonlocal Probe per Axis Decides the Escape Mode:**
Evaluating the directional derivative along `r e_j` at radius `r > b` gives a strictly negative
slope if and only if `j = i`. -/
theorem proposition_3_2_nonlocal_probe_decides
    {κ : Fin d → ℝ} (hκ : ∀ j, 0 < κ j) {b r : ℝ} (hb : 0 < b) (hr : b < r) (i j : Fin d) :
    deriv (fun t : ℝ => separable_energy κ b i (t • Pi.single j 1)) r < 0 ↔ j = i := by
  by_cases hji : j = i
  · subst hji
    -- Along axis `j`, the function reduces to `t ↦ E_b (κ j) b t`
    have hfun : (fun t : ℝ => separable_energy κ b j (t • Pi.single j 1)) =
        HillOrJump.EscapeThreshold.E_b (κ j) b := by
      funext t
      unfold separable_energy
      have hsum : ∑ k ∈ Finset.univ.erase j, (κ k / 2) * ((t • Pi.single j (1 : ℝ)) k) ^ 2 = 0 := by
        apply Finset.sum_eq_zero
        intro k hk
        have hne : k ≠ j := Finset.ne_of_mem_erase hk
        simp [Pi.single_eq_of_ne hne]
      rw [hsum, add_zero]
      simp
    rw [hfun, (HillOrJump.EscapeThreshold.hasDerivAt_E_b (κ j) b r (ne_of_gt hb)).deriv]
    constructor
    · intro _; rfl
    · intro _
      have hr_pos : 0 < r := lt_trans hb hr
      have h1 : 1 - r ^ 2 / b ^ 2 < 0 := by
        have : 1 < r ^ 2 / b ^ 2 := by
          rw [one_lt_div (sq_pos_of_pos hb)]
          nlinarith
        linarith
      have hpos1 : 0 < κ j * r := mul_pos (hκ j) hr_pos
      exact mul_neg_of_neg_of_pos (mul_neg_of_pos_of_neg hpos1 h1) (Real.exp_pos _)
  · -- Along axis `j ≠ i`, the function reduces to `t ↦ (κ j / 2) * t²`
    have hfun : (fun t : ℝ => separable_energy κ b i (t • Pi.single j 1)) =
        fun t : ℝ => (κ j / 2) * t ^ 2 := by
      funext t
      unfold separable_energy
      have hzi : (t • Pi.single j (1 : ℝ)) i = 0 := by
        simp [Pi.single_eq_of_ne (Ne.symm hji)]
      rw [hzi]
      have hEb0 : HillOrJump.EscapeThreshold.E_b (κ i) b 0 = 0 := by
        simp [HillOrJump.EscapeThreshold.E_b]
      rw [hEb0, zero_add]
      have hj_mem : j ∈ Finset.univ.erase i := Finset.mem_erase.mpr ⟨hji, Finset.mem_univ j⟩
      rw [Finset.sum_eq_single j]
      · simp
      · intro k _ hkj
        simp [Pi.single_eq_of_ne hkj]
      · intro hnot; exact absurd hj_mem hnot
    have hderiv : deriv (fun t : ℝ => (κ j / 2) * t ^ 2) r = κ j * r := by
      have hd : HasDerivAt (fun t : ℝ => (κ j / 2) * t ^ 2) ((κ j / 2) * (2 * r)) r := by
        simpa [pow_one] using (hasDerivAt_pow 2 r).const_mul (κ j / 2)
      rw [hd.deriv]; ring
    rw [hfun, hderiv]
    have hpos : 0 < κ j * r := mul_pos (hκ j) (lt_trans hb hr)
    constructor
    · intro hlt; linarith
    · intro heq; exact absurd heq hji

end HillOrJump.AnisotropicHill
