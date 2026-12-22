import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.SpecialFunctions.Integrability.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-!
# Exact Congruence Curve for Anagenetic Semi-Markov Viral Birth–Death–Sampling (Proposition S5)

This file formalizes the deterministic core of **Proposition S5** (`prop:semi_markov_congruence`)
from `main.tex`:

1. **Parameter-curve algebra (`eq:semi_markov_congruence`)**:
   - `SemiMarkovParams`, `chi`, `cMax`, `thetaPrime`, and per-state rates `lambdaRate`, `psiRate`,
     `muRate`, `gammaRate`.
   - `c_mul_rho_le_chi_iff`: For `c > 0`, `c * ρ ≤ χ(c) ↔ c ≤ cMax R0 ρ`.
   - Domain validity (`chi_ge_c_mul_rho`, `muRate_thetaPrime_nonneg`), strict monotonicity and
     surjectivity of `c ↦ ρ'(c)` from `(0, cMax]` onto `(0, 1]` (`rhoPrime_strictMonoOn`,
     `rhoPrime_surjOn`).
   - Exact rate invariants: `λ'_s = λ_s / c`, `ψ'_s = c * ψ_s`, `λ'_s - γ'_s = λ_s - γ_s`.

2. **Weibull survival and barrier telescoping identity (`main.tex:1336`)**:
   - `weibullSurv`, `weibullHaz`, semigroup identity `S_a(r) * S_{a+r}(w) = S_a(r + w)`,
     `S_a(0) = 1`, `0 < S_a(u) ≤ 1`, uniform continuity of `x ↦ (q0 * x)^kw` on `[0, 2 * t_m]`,
     and uniform smallness of `1 - S_a(δ)` over `a ∈ [0, t_m]`.
   - `weibull_telescoping_integral` and `weibull_barrier_telescoping`: Exact telescoping identity
     `∫ u in 0..L, S_a(u) * (h_w(a + u) + 2 * λ_max) * exp (2 * λ_max * (L - u))`
     `= exp (2 * λ_max * L) - S_a(L)`
     for ALL `kw > 0` (including the singular-hazard regime `0 < kw < 1` at `a = 0`).

3. **Reduced Volterra integral equations (`eq:semi_markov_V_int` and `eq:semi_markov_D_int`)**:
   - Finite-step backward contraction uniqueness (`vSol_unique`, `dSol_unique`) for bounded
     solutions on `Ω` and `Ω_e`.
   - Exact scaling `V' = c • V`, `λ'_s * V'_s = λ_s * V_s` (`vSol_scaling`, `vSol_scaling_unique`,
     `lambda_mul_V_invariant`), and exact `c`-linearity of `D` (`dSol_scaling`,
     `dSol_scaling_unique`).

4. **Post-order binary tree induction and conditioned density invariance**:
   - `RankedTree`, `evalTree`, `ValidPropagator`: post-order induction showing
     `D'_{e,s} = c * D_{e,s}` on every edge `e` (`evalTree_scaling`), hence
     `pUnc (thetaPrime θ c) T = c * pUnc θ T` at the root stem `(0, 0)` (`pUnc_scaling`).
   - `conditioned_density_invariant`: Whenever the normalizing probability scales as `Z' = c * Z`
     (`Z > 0`, `c > 0`), the conditioned density is identically invariant: `pUnc' / Z' = pUnc / Z`.
-/

namespace TimetreeLM

open MeasureTheory Set

/-! ### Part 1: Parameter-Curve Algebra (`eq:semi_markov_congruence`) -/

section ParameterCurve

/-- Valid evolutionary parameter tuple `θ = (R0, τ, ρ, q0)` for Proposition S5. -/
structure SemiMarkovParams where
  R0 : ℝ
  τ : ℝ
  ρ : ℝ
  q0 : ℝ
  hR0 : 0 < R0
  hτ : 0 < τ
  hρ_pos : 0 < ρ
  hρ_le : ρ ≤ 1
  hq0 : 0 < q0

/-- Scaling factor `χ(R0, c) = 1 + (c⁻¹ - 1) * R0`. -/
noncomputable def chi (R0 c : ℝ) : ℝ :=
  1 + (c⁻¹ - 1) * R0

/-- Upper bound `c_max(R0, ρ) = 2 R0 / ((R0 - 1) + √((R0 - 1)^2 + 4 R0 ρ))`. -/
noncomputable def cMax (R0 ρ : ℝ) : ℝ :=
  2 * R0 / ((R0 - 1) + Real.sqrt ((R0 - 1) ^ 2 + 4 * R0 * ρ))

/-- Base removal rate `γ_0 = 1 / τ`. -/
noncomputable def gamma0 (θ : SemiMarkovParams) : ℝ :=
  1 / θ.τ

/-- Transmission rate `λ_s = R0 * γ_0 * r_s`. -/
noncomputable def lambdaRate (θ : SemiMarkovParams) (r_s : ℝ) : ℝ :=
  θ.R0 * gamma0 θ * r_s

/-- Serial sampling rate `ψ_s = ρ * γ_0 * r_s`. -/
noncomputable def psiRate (θ : SemiMarkovParams) (r_s : ℝ) : ℝ :=
  θ.ρ * gamma0 θ * r_s

/-- Unsampled removal rate `μ_s = (1 - ρ) * γ_0 * r_s`. -/
noncomputable def muRate (θ : SemiMarkovParams) (r_s : ℝ) : ℝ :=
  (1 - θ.ρ) * gamma0 θ * r_s

/-- Total removal rate `γ_s = ψ_s + μ_s = γ_0 * r_s`. -/
noncomputable def gammaRate (θ : SemiMarkovParams) (r_s : ℝ) : ℝ :=
  gamma0 θ * r_s

lemma psi_add_mu_eq_gamma (θ : SemiMarkovParams) (r_s : ℝ) :
    psiRate θ r_s + muRate θ r_s = gammaRate θ r_s := by
  unfold psiRate muRate gammaRate
  ring

lemma gamma0_pos (θ : SemiMarkovParams) : 0 < gamma0 θ :=
  div_pos one_pos θ.hτ

lemma lambdaRate_pos (θ : SemiMarkovParams) {r_s : ℝ} (hr : 0 < r_s) :
    0 < lambdaRate θ r_s := by
  unfold lambdaRate
  exact mul_pos (mul_pos θ.hR0 (gamma0_pos θ)) hr

lemma psiRate_pos (θ : SemiMarkovParams) {r_s : ℝ} (hr : 0 < r_s) :
    0 < psiRate θ r_s := by
  unfold psiRate
  exact mul_pos (mul_pos θ.hρ_pos (gamma0_pos θ)) hr

lemma muRate_nonneg (θ : SemiMarkovParams) {r_s : ℝ} (hr : 0 ≤ r_s) :
    0 ≤ muRate θ r_s := by
  unfold muRate
  have h1 : 0 ≤ 1 - θ.ρ := sub_nonneg.mpr θ.hρ_le
  exact mul_nonneg (mul_nonneg h1 (gamma0_pos θ).le) hr

/-- Auxiliary lemma: for `R0 > 0` and `ρ > 0`, the denominator of `cMax` is strictly positive. -/
lemma cMax_denom_pos {R0 ρ : ℝ} (hR0 : 0 < R0) (hρ : 0 < ρ) :
    0 < (R0 - 1) + Real.sqrt ((R0 - 1) ^ 2 + 4 * R0 * ρ) := by
  have hlt : (R0 - 1) ^ 2 < (R0 - 1) ^ 2 + 4 * R0 * ρ := by linarith [mul_pos hR0 hρ]
  have hsq : |R0 - 1| < Real.sqrt ((R0 - 1) ^ 2 + 4 * R0 * ρ) := by
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_lt_sqrt (sq_nonneg _) hlt
  linarith [neg_abs_le (R0 - 1)]

/-- `cMax R0 ρ > 0` whenever `R0 > 0` and `ρ > 0`. -/
theorem cMax_pos {R0 ρ : ℝ} (hR0 : 0 < R0) (hρ : 0 < ρ) :
    0 < cMax R0 ρ :=
  div_pos (by linarith) (cMax_denom_pos hR0 hρ)

/-- Rationalized form of `cMax`: `cMax R0 ρ = (√((R0 - 1)^2 + 4 R0 ρ) - (R0 - 1)) / (2 ρ)`. -/
lemma cMax_eq_sub_div {R0 ρ : ℝ} (hR0 : 0 < R0) (hρ : 0 < ρ) :
    cMax R0 ρ = (Real.sqrt ((R0 - 1) ^ 2 + 4 * R0 * ρ) - (R0 - 1)) / (2 * ρ) := by
  unfold cMax
  have hden : (R0 - 1) + Real.sqrt ((R0 - 1) ^ 2 + 4 * R0 * ρ) ≠ 0 :=
    (cMax_denom_pos hR0 hρ).ne'
  have h2ρ : 2 * ρ ≠ 0 := by linarith
  have hsq : Real.sqrt ((R0 - 1) ^ 2 + 4 * R0 * ρ) ^ 2 = (R0 - 1) ^ 2 + 4 * R0 * ρ :=
    Real.sq_sqrt (by positivity)
  rw [div_eq_div_iff hden h2ρ]
  nlinarith [hsq]

/-- At `c = cMax R0 ρ`, `c * ρ = χ(R0, c)`. -/
lemma cMax_mul_rho_eq_chi {R0 ρ : ℝ} (hR0 : 0 < R0) (hρ : 0 < ρ) :
    cMax R0 ρ * ρ = chi R0 (cMax R0 ρ) := by
  have hc_pos : 0 < cMax R0 ρ := cMax_pos hR0 hρ
  have hform := cMax_eq_sub_div hR0 hρ
  set Δ := Real.sqrt ((R0 - 1) ^ 2 + 4 * R0 * ρ)
  have hsq : Δ ^ 2 = (R0 - 1) ^ 2 + 4 * R0 * ρ := Real.sq_sqrt (by positivity)
  have hquad : ρ * (cMax R0 ρ) ^ 2 + (R0 - 1) * cMax R0 ρ - R0 = 0 := by
    rw [hform]
    field_simp [hρ.ne']
    nlinarith [hsq]
  unfold chi
  have hmul : (cMax R0 ρ * ρ - (1 + ((cMax R0 ρ)⁻¹ - 1) * R0)) * cMax R0 ρ =
      ρ * (cMax R0 ρ) ^ 2 + (R0 - 1) * cMax R0 ρ - R0 := by
    field_simp [hc_pos.ne']
    ring
  have hzero : (cMax R0 ρ * ρ - (1 + ((cMax R0 ρ)⁻¹ - 1) * R0)) * cMax R0 ρ = 0 := by
    rw [hmul, hquad]
  have := (mul_eq_zero.mp hzero).resolve_right hc_pos.ne'
  linarith

/-- **Proposition S5 domain equivalence**: For `R0 > 0`, `ρ > 0`, and `c > 0`,
`c * ρ ≤ χ(R0, c) ↔ c ≤ cMax R0 ρ`. -/
theorem c_mul_rho_le_chi_iff {R0 ρ c : ℝ} (hR0 : 0 < R0) (hρ : 0 < ρ) (hc : 0 < c) :
    c * ρ ≤ chi R0 c ↔ c ≤ cMax R0 ρ := by
  set Δ := Real.sqrt ((R0 - 1) ^ 2 + 4 * R0 * ρ)
  have hsq : Δ ^ 2 = (R0 - 1) ^ 2 + 4 * R0 * ρ := Real.sq_sqrt (by positivity)
  have hden_pos : 0 < (R0 - 1) + Δ := cMax_denom_pos hR0 hρ
  have hcmax_eq : cMax R0 ρ = (Δ - (R0 - 1)) / (2 * ρ) := cMax_eq_sub_div hR0 hρ
  have hfactor :
      ρ * c ^ 2 + (R0 - 1) * c - R0 =
        ρ * (c - cMax R0 ρ) * (c + ((R0 - 1) + Δ) / (2 * ρ)) := by
    rw [hcmax_eq]
    field_simp [hρ.ne']
    nlinarith [hsq]
  have hpos_other : 0 < ρ * (c + ((R0 - 1) + Δ) / (2 * ρ)) := by
    have h1 : 0 < ((R0 - 1) + Δ) / (2 * ρ) := div_pos hden_pos (by linarith)
    exact mul_pos hρ (by linarith)
  have hstep1 : c * ρ ≤ chi R0 c ↔ ρ * c ^ 2 + (R0 - 1) * c - R0 ≤ 0 := by
    unfold chi
    have hmul : (c * ρ - (1 + (c⁻¹ - 1) * R0)) * c = ρ * c ^ 2 + (R0 - 1) * c - R0 := by
      field_simp [hc.ne']
      ring
    constructor
    · intro h
      have h1 : c * ρ - (1 + (c⁻¹ - 1) * R0) ≤ 0 := sub_nonpos.mpr h
      rw [← hmul]
      exact mul_nonpos_of_nonpos_of_nonneg h1 hc.le
    · intro h
      rw [← hmul] at h
      have h1 : c * ρ - (1 + (c⁻¹ - 1) * R0) ≤ 0 := nonpos_of_mul_nonpos_left h hc
      linarith
  rw [hstep1, hfactor,
    show ρ * (c - cMax R0 ρ) * (c + ((R0 - 1) + Δ) / (2 * ρ)) =
      (c - cMax R0 ρ) * (ρ * (c + ((R0 - 1) + Δ) / (2 * ρ))) by ring]
  constructor
  · intro h
    have : c - cMax R0 ρ ≤ 0 := nonpos_of_mul_nonpos_left h hpos_other
    linarith
  · intro h
    exact mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr h) hpos_other.le

/-- Under `0 < c ≤ cMax R0 ρ`, we have `0 < c * ρ ≤ χ(R0, c)`. -/
theorem chi_ge_c_mul_rho {R0 ρ c : ℝ} (hR0 : 0 < R0) (hρ : 0 < ρ)
    (hc_pos : 0 < c) (hc_le : c ≤ cMax R0 ρ) :
    0 < c * ρ ∧ c * ρ ≤ chi R0 c :=
  ⟨mul_pos hc_pos hρ, (c_mul_rho_le_chi_iff hR0 hρ hc_pos).mpr hc_le⟩

/-- The congruence curve `θ'(c)` of Eq. `eq:semi_markov_congruence`. -/
noncomputable def thetaPrime (θ : SemiMarkovParams) (c : ℝ)
    (hc_pos : 0 < c) (hc_le : c ≤ cMax θ.R0 θ.ρ) : SemiMarkovParams :=
  let hchi := chi_ge_c_mul_rho θ.hR0 θ.hρ_pos hc_pos hc_le
  have hchi_pos : 0 < chi θ.R0 c := lt_of_lt_of_le hchi.1 hchi.2
  { R0 := (θ.R0 / c) / chi θ.R0 c
    τ := θ.τ / chi θ.R0 c
    ρ := (c * θ.ρ) / chi θ.R0 c
    q0 := θ.q0
    hR0 := div_pos (div_pos θ.hR0 hc_pos) hchi_pos
    hτ := div_pos θ.hτ hchi_pos
    hρ_pos := div_pos hchi.1 hchi_pos
    hρ_le := (div_le_one hchi_pos).mpr hchi.2
    hq0 := θ.hq0 }

/-- Along `θ'(c)`, the unsampled removal rate `μ'_s(c) ≥ 0` for all `r_s ≥ 0`. -/
theorem muRate_thetaPrime_nonneg (θ : SemiMarkovParams) {c r_s : ℝ}
    (hc_pos : 0 < c) (hc_le : c ≤ cMax θ.R0 θ.ρ) (hr : 0 ≤ r_s) :
    0 ≤ muRate (thetaPrime θ c hc_pos hc_le) r_s :=
  muRate_nonneg (thetaPrime θ c hc_pos hc_le) hr

/-- The raw sampling-probability curve `c ↦ c * ρ / χ(R0, c)`. -/
noncomputable def rhoPrimeVal (R0 ρ c : ℝ) : ℝ :=
  (c * ρ) / chi R0 c

lemma thetaPrime_rho_eq (θ : SemiMarkovParams) {c : ℝ}
    (hc_pos : 0 < c) (hc_le : c ≤ cMax θ.R0 θ.ρ) :
    (thetaPrime θ c hc_pos hc_le).ρ = rhoPrimeVal θ.R0 θ.ρ c := rfl

/-- `c ↦ ρ'(c)` is strictly increasing on `(0, cMax R0 ρ]`. -/
theorem rhoPrime_strictMonoOn {R0 ρ : ℝ} (hR0 : 0 < R0) (hρ : 0 < ρ) :
    StrictMonoOn (rhoPrimeVal R0 ρ) (Ioc 0 (cMax R0 ρ)) := by
  intro c₁ hc₁ c₂ hc₂ hlt
  have hchi₁ : 0 < chi R0 c₁ :=
    lt_of_lt_of_le (chi_ge_c_mul_rho hR0 hρ hc₁.1 hc₁.2).1 (chi_ge_c_mul_rho hR0 hρ hc₁.1 hc₁.2).2
  have hchi₂ : 0 < chi R0 c₂ :=
    lt_of_lt_of_le (chi_ge_c_mul_rho hR0 hρ hc₂.1 hc₂.2).1 (chi_ge_c_mul_rho hR0 hρ hc₂.1 hc₂.2).2
  unfold rhoPrimeVal
  rw [div_lt_div_iff₀ hchi₁ hchi₂]
  have hid : c₂ * chi R0 c₁ - c₁ * chi R0 c₂ = (c₂ - c₁) * (chi R0 c₂ + R0 / c₁) := by
    unfold chi
    field_simp [hc₁.1.ne', hc₂.1.ne']
    ring
  have hpos_diff : 0 < c₂ * chi R0 c₁ - c₁ * chi R0 c₂ := by
    rw [hid]
    exact mul_pos (sub_pos.mpr hlt) (add_pos hchi₂ (div_pos hR0 hc₁.1))
  nlinarith

/-- `c ↦ ρ'(c)` maps `(0, cMax R0 ρ]` onto `(0, 1]`. -/
theorem rhoPrime_surjOn {R0 ρ : ℝ} (hR0 : 0 < R0) (hρ : 0 < ρ) :
    MapsTo (rhoPrimeVal R0 ρ) (Ioc 0 (cMax R0 ρ)) (Ioc 0 1) ∧
    SurjOn (rhoPrimeVal R0 ρ) (Ioc 0 (cMax R0 ρ)) (Ioc 0 1) := by
  constructor
  · intro c hc
    have hchi := chi_ge_c_mul_rho hR0 hρ hc.1 hc.2
    have hchi_pos : 0 < chi R0 c := lt_of_lt_of_le hchi.1 hchi.2
    exact ⟨div_pos hchi.1 hchi_pos, (div_le_one hchi_pos).mpr hchi.2⟩
  · intro y hy
    have hρy_pos : 0 < ρ / y := div_pos hρ hy.1
    set c : ℝ := cMax R0 (ρ / y)
    have hc_pos : 0 < c := cMax_pos hR0 hρy_pos
    have hce : c * (ρ / y) = chi R0 c := cMax_mul_rho_eq_chi hR0 hρy_pos
    have hc_le : c ≤ cMax R0 ρ := by
      rw [← c_mul_rho_le_chi_iff hR0 hρ hc_pos, ← hce]
      have hle : ρ ≤ ρ / y := by
        rw [le_div_iff₀ hy.1]
        nlinarith [hy.2]
      exact mul_le_mul_of_nonneg_left hle hc_pos.le
    refine ⟨c, ⟨hc_pos, hc_le⟩, ?_⟩
    unfold rhoPrimeVal
    have hchi_pos : 0 < chi R0 c := by
      rw [← hce]; exact mul_pos hc_pos hρy_pos
    rw [div_eq_iff hchi_pos.ne', ← hce]
    field_simp [hy.1.ne']

/-- Exact rate invariant: `λ'_s = λ_s / c`. -/
theorem lambdaRate_thetaPrime (θ : SemiMarkovParams) {c : ℝ}
    (hc_pos : 0 < c) (hc_le : c ≤ cMax θ.R0 θ.ρ) (r_s : ℝ) :
    lambdaRate (thetaPrime θ c hc_pos hc_le) r_s = lambdaRate θ r_s / c := by
  have hchi := chi_ge_c_mul_rho θ.hR0 θ.hρ_pos hc_pos hc_le
  have hchi_pos : 0 < chi θ.R0 c := lt_of_lt_of_le hchi.1 hchi.2
  unfold lambdaRate gamma0 thetaPrime
  dsimp only
  field_simp [hchi_pos.ne', θ.hτ.ne', hc_pos.ne']

/-- Exact rate invariant: `ψ'_s = c * ψ_s`. -/
theorem psiRate_thetaPrime (θ : SemiMarkovParams) {c : ℝ}
    (hc_pos : 0 < c) (hc_le : c ≤ cMax θ.R0 θ.ρ) (r_s : ℝ) :
    psiRate (thetaPrime θ c hc_pos hc_le) r_s = c * psiRate θ r_s := by
  have hchi := chi_ge_c_mul_rho θ.hR0 θ.hρ_pos hc_pos hc_le
  have hchi_pos : 0 < chi θ.R0 c := lt_of_lt_of_le hchi.1 hchi.2
  unfold psiRate gamma0 thetaPrime
  dsimp only
  field_simp [hchi_pos.ne', θ.hτ.ne']

/-- Exact rate invariant: `λ'_s - γ'_s = λ_s - γ_s`. -/
theorem lambda_sub_gamma_thetaPrime (θ : SemiMarkovParams) {c : ℝ}
    (hc_pos : 0 < c) (hc_le : c ≤ cMax θ.R0 θ.ρ) (r_s : ℝ) :
    lambdaRate (thetaPrime θ c hc_pos hc_le) r_s - gammaRate (thetaPrime θ c hc_pos hc_le) r_s =
      lambdaRate θ r_s - gammaRate θ r_s := by
  have hchi := chi_ge_c_mul_rho θ.hR0 θ.hρ_pos hc_pos hc_le
  have hchi_pos : 0 < chi θ.R0 c := lt_of_lt_of_le hchi.1 hchi.2
  have hstep : lambdaRate (thetaPrime θ c hc_pos hc_le) r_s -
      gammaRate (thetaPrime θ c hc_pos hc_le) r_s =
      (θ.R0 / c - chi θ.R0 c) * (1 / θ.τ) * r_s := by
    unfold lambdaRate gammaRate gamma0 thetaPrime
    dsimp only
    field_simp [hchi_pos.ne', θ.hτ.ne', hc_pos.ne']
  rw [hstep]
  unfold lambdaRate gammaRate gamma0 chi
  field_simp [θ.hτ.ne', hc_pos.ne']
  ring

end ParameterCurve

/-! ### Part 2: Weibull Survival and Barrier Telescoping Identity -/

section Weibull

/-- Conditional Weibull survival function `S_a(u) = exp (-(q0 * (a + u))^kw + (q0 * a)^kw)`. -/
noncomputable def weibullSurv (q0 kw a u : ℝ) : ℝ :=
  Real.exp (-(q0 * (a + u)) ^ kw + (q0 * a) ^ kw)

/-- Weibull hazard function `h_w(x) = kw * q0 * (q0 * x)^(kw - 1)`. -/
noncomputable def weibullHaz (q0 kw x : ℝ) : ℝ :=
  kw * q0 * (q0 * x) ^ (kw - 1)

theorem weibullSurv_zero (q0 kw a : ℝ) :
    weibullSurv q0 kw a 0 = 1 := by
  unfold weibullSurv
  simp

theorem weibullSurv_semigroup (q0 kw a r w : ℝ) :
    weibullSurv q0 kw a r * weibullSurv q0 kw (a + r) w = weibullSurv q0 kw a (r + w) := by
  unfold weibullSurv
  rw [← Real.exp_add]
  congr 1
  ring_nf

theorem weibullSurv_pos (q0 kw a u : ℝ) :
    0 < weibullSurv q0 kw a u :=
  Real.exp_pos _

theorem weibullSurv_le_one {q0 kw a u : ℝ} (hq0 : 0 < q0) (hkw : 0 < kw)
    (ha : 0 ≤ a) (hu : 0 ≤ u) :
    weibullSurv q0 kw a u ≤ 1 := by
  unfold weibullSurv
  rw [Real.exp_le_one_iff]
  have hle : (q0 * a) ^ kw ≤ (q0 * (a + u)) ^ kw :=
    Real.rpow_le_rpow (mul_nonneg hq0.le ha) (by nlinarith) hkw.le
  linarith

theorem weibullSurv_antitone {q0 kw a u₁ u₂ : ℝ} (hq0 : 0 < q0) (hkw : 0 < kw)
    (ha : 0 ≤ a) (hu₁ : 0 ≤ u₁) (hle : u₁ ≤ u₂) :
    weibullSurv q0 kw a u₂ ≤ weibullSurv q0 kw a u₁ := by
  unfold weibullSurv
  apply Real.exp_le_exp.mpr
  have hpow : (q0 * (a + u₁)) ^ kw ≤ (q0 * (a + u₂)) ^ kw :=
    Real.rpow_le_rpow (mul_nonneg hq0.le (by linarith)) (by nlinarith) hkw.le
  linarith

theorem weibullHaz_nonneg {q0 kw x : ℝ} (hq0 : 0 < q0) (hkw : 0 < kw) (hx : 0 ≤ x) :
    0 ≤ weibullHaz q0 kw x := by
  unfold weibullHaz
  exact mul_nonneg (mul_nonneg hkw.le hq0.le) (Real.rpow_nonneg (mul_nonneg hq0.le hx) _)

/-- Uniform continuity of the cumulative Weibull hazard `x ↦ (q0 * x)^kw` on `[0, 2 * t_m]`
for every `kw > 0`. -/
theorem weibullCumHaz_uniformContinuousOn {q0 kw : ℝ} (hkw : 0 < kw) (t_m : ℝ) :
    UniformContinuousOn (fun x : ℝ => (q0 * x) ^ kw) (Icc 0 (2 * t_m)) := by
  have hcont : Continuous (fun x : ℝ => (q0 * x) ^ kw) :=
    (continuous_const.mul continuous_id).rpow_const fun _ => Or.inr hkw.le
  exact isCompact_Icc.uniformContinuousOn_of_continuous hcont.continuousOn

/-- Uniform smallness of `1 - S_a(δ)` over `a ∈ [0, t_m]`: for every `ε > 0` and `kw > 0`,
there exists `δ > 0` such that `1 - S_a(δ) < ε` for all `a ∈ [0, t_m]`. -/
theorem weibullSurv_uniform_close_to_one {q0 kw t_m ε : ℝ}
    (hq0 : 0 < q0) (hkw : 0 < kw) (hε : 0 < ε) :
    ∃ δ > 0, ∀ a ∈ Icc (0 : ℝ) t_m, 1 - weibullSurv q0 kw a δ < ε := by
  have huc : UniformContinuousOn (fun x : ℝ => (q0 * x) ^ kw) (Icc 0 (t_m + 1)) := by
    have hcont : Continuous (fun x : ℝ => (q0 * x) ^ kw) :=
      (continuous_const.mul continuous_id).rpow_const fun _ => Or.inr hkw.le
    exact isCompact_Icc.uniformContinuousOn_of_continuous hcont.continuousOn
  rw [Metric.uniformContinuousOn_iff] at huc
  rcases huc ε hε with ⟨δ₀, hδ₀_pos, hδ₀⟩
  refine ⟨min (δ₀ / 2) 1, lt_min (half_pos hδ₀_pos) one_pos, ?_⟩
  intro a ha
  set δ := min (δ₀ / 2) 1
  have hδ_pos : 0 < δ := lt_min (half_pos hδ₀_pos) one_pos
  have hδ_le1 : δ ≤ 1 := min_le_right _ _
  have hδ_lt : δ < δ₀ := lt_of_le_of_lt (min_le_left _ _) (half_lt_self hδ₀_pos)
  have ha_mem : a ∈ Icc (0 : ℝ) (t_m + 1) := ⟨ha.1, by linarith [ha.2]⟩
  have hau_mem : a + δ ∈ Icc (0 : ℝ) (t_m + 1) := ⟨by linarith [ha.1], by linarith [ha.2]⟩
  have hdist : dist (a + δ) a < δ₀ := by
    rw [Real.dist_eq, add_sub_cancel_left, abs_of_pos hδ_pos]
    exact hδ_lt
  have hdiff_lt : |(q0 * (a + δ)) ^ kw - (q0 * a) ^ kw| < ε := by
    simpa [Real.dist_eq] using hδ₀ (a + δ) hau_mem a ha_mem hdist
  have hdiff_nn : 0 ≤ (q0 * (a + δ)) ^ kw - (q0 * a) ^ kw := by
    have hle : (q0 * a) ^ kw ≤ (q0 * (a + δ)) ^ kw :=
      Real.rpow_le_rpow (mul_nonneg hq0.le ha.1) (by nlinarith) hkw.le
    linarith
  have hexp_bound : 1 - weibullSurv q0 kw a δ ≤ (q0 * (a + δ)) ^ kw - (q0 * a) ^ kw := by
    unfold weibullSurv
    have h1 := Real.add_one_le_exp (-(q0 * (a + δ)) ^ kw + (q0 * a) ^ kw)
    linarith
  have habs_eq : (q0 * (a + δ)) ^ kw - (q0 * a) ^ kw = |(q0 * (a + δ)) ^ kw - (q0 * a) ^ kw| :=
    (abs_of_nonneg hdiff_nn).symm
  linarith

/-- Integrability of `u ↦ S_a(u) * h_w(a + u)` on `[0, L]` for ALL `kw > 0` (including
`0 < kw < 1` at `a = 0`). -/
theorem weibullSurv_mul_weibullHaz_intervalIntegrable {q0 kw a L : ℝ}
    (hq0 : 0 < q0) (hkw : 0 < kw) (ha : 0 ≤ a) (hL : 0 ≤ L) :
    IntervalIntegrable (fun u => weibullSurv q0 kw a u * weibullHaz q0 kw (a + u)) volume 0 L := by
  have hrpow : IntervalIntegrable (fun x : ℝ => x ^ (kw - 1)) volume (0 + a) (L + a) :=
    intervalIntegral.intervalIntegrable_rpow' (r := kw - 1) (by linarith)
  have hshift : IntervalIntegrable (fun u : ℝ => (u + a) ^ (kw - 1)) volume 0 L := by
    simpa using hrpow.comp_add_right a
  have hcont_factor : ContinuousOn
      (fun u : ℝ => weibullSurv q0 kw a u * (kw * q0 * q0 ^ (kw - 1))) (uIcc 0 L) := by
    have hsurv : Continuous (fun u : ℝ => weibullSurv q0 kw a u) := by
      unfold weibullSurv
      exact Real.continuous_exp.comp
        ((((continuous_const.mul (continuous_const.add continuous_id)).rpow_const
          fun _ => Or.inr hkw.le).neg).add continuous_const)
    exact (hsurv.mul continuous_const).continuousOn
  have hprod : IntervalIntegrable
      (fun u : ℝ => (weibullSurv q0 kw a u * (kw * q0 * q0 ^ (kw - 1))) * (u + a) ^ (kw - 1))
      volume 0 L :=
    hshift.continuousOn_mul hcont_factor
  refine (intervalIntegrable_congr ?_).mp hprod
  intro u hu
  rw [uIoc_of_le hL] at hu
  have hau_nn : 0 ≤ a + u := by linarith [hu.1]
  unfold weibullHaz
  dsimp only
  rw [Real.mul_rpow hq0.le hau_nn, add_comm a u]
  ring

/-- General exact telescoping integral identity for the Weibull survival function, valid for all
`kw > 0` (including `0 < kw < 1` and `a = 0`) and every constant `C : ℝ`:
`∫ u in 0..L, S_a(u) * (h_w(a + u) + C) * exp (C * (L - u)) = exp (C * L) - S_a(L)`. -/
theorem weibull_telescoping_integral {q0 kw a L : ℝ}
    (hq0 : 0 < q0) (hkw : 0 < kw) (ha : 0 ≤ a) (hL : 0 ≤ L) (C : ℝ) :
    ∫ u in (0 : ℝ)..L,
      weibullSurv q0 kw a u * (weibullHaz q0 kw (a + u) + C) * Real.exp (C * (L - u)) =
      Real.exp (C * L) - weibullSurv q0 kw a L := by
  let F : ℝ → ℝ := fun u => -weibullSurv q0 kw a u * Real.exp (C * (L - u))
  have hcont_surv : Continuous (fun u : ℝ => weibullSurv q0 kw a u) := by
    unfold weibullSurv
    exact Real.continuous_exp.comp
      ((((continuous_const.mul (continuous_const.add continuous_id)).rpow_const
        fun _ => Or.inr hkw.le).neg).add continuous_const)
  have hcont_exp : Continuous (fun u : ℝ => Real.exp (C * (L - u))) :=
    Real.continuous_exp.comp (continuous_const.mul (continuous_const.sub continuous_id))
  have hcont_F : ContinuousOn F (Icc 0 L) :=
    (hcont_surv.neg.mul hcont_exp).continuousOn
  have hderiv : ∀ u ∈ Ioo (0 : ℝ) L,
      HasDerivAt F
        (weibullSurv q0 kw a u * (weibullHaz q0 kw (a + u) + C) * Real.exp (C * (L - u))) u := by
    intro u hu
    have hau_pos : 0 < q0 * (a + u) := mul_pos hq0 (by linarith [hu.1])
    have h1 : HasDerivAt (fun x : ℝ => q0 * (a + x)) q0 u := by
      have := ((hasDerivAt_id u).const_add a).const_mul q0
      simpa using this
    have h2 : HasDerivAt (fun x : ℝ => (q0 * (a + x)) ^ kw) (weibullHaz q0 kw (a + u)) u := by
      have := h1.rpow_const (p := kw) (Or.inl hau_pos.ne')
      convert this using 1
      unfold weibullHaz
      ring
    have h3 : HasDerivAt (fun x : ℝ => -(q0 * (a + x)) ^ kw + (q0 * a) ^ kw)
        (-weibullHaz q0 kw (a + u)) u := by
      simpa using h2.neg.add_const ((q0 * a) ^ kw)
    have hsurv : HasDerivAt (fun x : ℝ => weibullSurv q0 kw a x)
        (weibullSurv q0 kw a u * (-weibullHaz q0 kw (a + u))) u := by
      simpa [weibullSurv] using h3.exp
    have hexp : HasDerivAt (fun x : ℝ => Real.exp (C * (L - x)))
        (Real.exp (C * (L - u)) * (-C)) u := by
      have hlin : HasDerivAt (fun x : ℝ => C * (L - x)) (-C) u := by
        have := ((hasDerivAt_id u).const_sub L).const_mul C
        simpa using this
      simpa using hlin.exp
    have hmul := hsurv.neg.mul hexp
    convert hmul using 1
    simp only [Pi.neg_apply]
    ring
  have hint : IntervalIntegrable
      (fun u => weibullSurv q0 kw a u * (weibullHaz q0 kw (a + u) + C) * Real.exp (C * (L - u)))
      volume 0 L := by
    have h1 : IntervalIntegrable
        (fun u => Real.exp (C * (L - u)) * (weibullSurv q0 kw a u * weibullHaz q0 kw (a + u)))
        volume 0 L :=
      (weibullSurv_mul_weibullHaz_intervalIntegrable hq0 hkw ha hL).continuousOn_mul
        hcont_exp.continuousOn
    have h2 : IntervalIntegrable
        (fun u => weibullSurv q0 kw a u * C * Real.exp (C * (L - u))) volume 0 L :=
      ((hcont_surv.mul continuous_const).mul hcont_exp).intervalIntegrable 0 L
    refine (intervalIntegrable_congr ?_).mp (h1.add h2)
    intro u _
    ring
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt_of_le hL hcont_F hderiv hint
  rw [hftc]
  simp [F, weibullSurv_zero]
  ring

/-- Corollary (`C = 0`): Exact integral of the conditional Weibull density `S_a(u) h_w(a + u)`. -/
theorem weibull_hazard_integral {q0 kw a L : ℝ}
    (hq0 : 0 < q0) (hkw : 0 < kw) (ha : 0 ≤ a) (hL : 0 ≤ L) :
    ∫ u in (0 : ℝ)..L, weibullSurv q0 kw a u * weibullHaz q0 kw (a + u) =
      1 - weibullSurv q0 kw a L := by
  simpa using weibull_telescoping_integral hq0 hkw ha hL 0

/-- **Barrier telescoping identity (`main.tex:1336`)**: For all `kw > 0` (including `kw < 1`) and
all `a, L ≥ 0`,
`∫ u in 0..L, S_a(u) * (h_w(a + u) + 2 * lamMax) * exp (2 * lamMax * (L - u))`
`= exp (2 * lamMax * L) - S_a(L)`. -/
theorem weibull_barrier_telescoping {q0 kw a L lamMax : ℝ}
    (hq0 : 0 < q0) (hkw : 0 < kw) (ha : 0 ≤ a) (hL : 0 ≤ L) :
    ∫ u in (0 : ℝ)..L,
      weibullSurv q0 kw a u * (weibullHaz q0 kw (a + u) + 2 * lamMax) *
        Real.exp (2 * lamMax * (L - u)) =
      Real.exp (2 * lamMax * L) - weibullSurv q0 kw a L :=
  weibull_telescoping_integral hq0 hkw ha hL (2 * lamMax)

end Weibull

/-! ### Part 3: Reduced Volterra Equations (`eq:semi_markov_V_int` and `eq:semi_markov_D_int`) -/

section Volterra

/-- Characteristic domain `Ω = {(t, a) | 0 ≤ a ≤ t ≤ t_m}`. -/
def inOmega (t_m t a : ℝ) : Prop :=
  0 ≤ a ∧ a ≤ t ∧ t ≤ t_m

/-- Edge characteristic domain `Ω_e = {(t, a) | 0 ≤ a ≤ t ∧ t_p ≤ t ≤ t_v}`. -/
def inOmegaEdge (t_p t_v t a : ℝ) : Prop :=
  0 ≤ a ∧ a ≤ t ∧ t_p ≤ t ∧ t ≤ t_v

lemma inOmega_iff_inOmegaEdge (t_m t a : ℝ) :
    inOmega t_m t a ↔ inOmegaEdge 0 t_m t a := by
  unfold inOmega inOmegaEdge
  constructor
  · rintro ⟨ha, hat, htm⟩; exact ⟨ha, hat, le_trans ha hat, htm⟩
  · rintro ⟨ha, hat, _, htm⟩; exact ⟨ha, hat, htm⟩

/-- Abstract finite-step backward contraction uniqueness on `Ω_e(t_p, t_v)`: if two bounded
functions `F₁, F₂` agree at `t_v` and on every strip `[max t_p (t₁ - δ), t₁]` satisfy the
Weibull-hazard integral contraction bound whenever they agree on `[t₁, t_v]`, then `F₁ = F₂`
identically on `Ω_e(t_p, t_v)`. -/
lemma volterra_unique_on_edge
    {q0 kw t_p t_v K L_const M : ℝ}
    (hq0 : 0 < q0) (hkw : 0 < kw) (htp : 0 ≤ t_p) (htpv : t_p ≤ t_v)
    (hK : 0 ≤ K) (hL_const : 0 ≤ L_const)
    {F₁ F₂ : Fin 2 → ℝ → ℝ → ℝ}
    (hB₁ : ∀ s t a, inOmegaEdge t_p t_v t a → |F₁ s t a| ≤ M)
    (hB₂ : ∀ s t a, inOmegaEdge t_p t_v t a → |F₂ s t a| ≤ M)
    (hTerm : ∀ s a, 0 ≤ a → a ≤ t_v → F₁ s t_v a = F₂ s t_v a)
    (hStep : ∀ (t₁ δ D_sup : ℝ),
      t_p ≤ t₁ → t₁ ≤ t_v → 0 < δ → 0 ≤ D_sup →
      (∀ s t a, inOmegaEdge t_p t_v t a → t₁ ≤ t → F₁ s t a = F₂ s t a) →
      (∀ s t a, inOmegaEdge t_p t_v t a → max t_p (t₁ - δ) ≤ t → t ≤ t₁ →
        |F₁ s t a - F₂ s t a| ≤ D_sup) →
      ∀ s t a, inOmegaEdge t_p t_v t a → max t_p (t₁ - δ) ≤ t → t ≤ t₁ →
        |F₁ s t a - F₂ s t a| ≤
          Real.exp (K * δ) * D_sup * ((1 - weibullSurv q0 kw a (t₁ - t)) + L_const * (t₁ - t))) :
    ∀ s t a, inOmegaEdge t_p t_v t a → F₁ s t a = F₂ s t a := by
  have htv_nn : 0 ≤ t_v := le_trans htp htpv
  -- Choose uniform step size δ > 0 so contraction factor ≤ 1 / 2
  rcases weibullSurv_uniform_close_to_one (t_m := t_v) hq0 hkw (ε := 1 / 12) (by norm_num) with
    ⟨δ₁, hδ₁_pos, hδ₁⟩
  set δ : ℝ := min δ₁ (min (Real.log 2 / (K + 1)) (1 / (12 * (L_const + 1))))
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hδ_pos : 0 < δ := by
    refine lt_min hδ₁_pos (lt_min ?_ ?_)
    · exact div_pos hlog2_pos (by linarith)
    · exact div_pos one_pos (by linarith)
  have hδ_le1 : δ ≤ δ₁ := min_le_left _ _
  have hδ_le2 : δ ≤ Real.log 2 / (K + 1) := le_trans (min_le_right _ _) (min_le_left _ _)
  have hδ_le3 : δ ≤ 1 / (12 * (L_const + 1)) := le_trans (min_le_right _ _) (min_le_right _ _)
  have hexp_le : Real.exp (K * δ) ≤ 2 := by
    have hKδ : K * δ ≤ Real.log 2 := by
      have h1 : δ * (K + 1) ≤ Real.log 2 := (le_div_iff₀ (by linarith : 0 < K + 1)).mp hδ_le2
      nlinarith
    calc
      Real.exp (K * δ) ≤ Real.exp (Real.log 2) := Real.exp_le_exp.mpr hKδ
      _ = 2 := Real.exp_log (by norm_num)
  have hLδ_le : L_const * δ ≤ 1 / 12 := by
    have h1 : δ * (12 * (L_const + 1)) ≤ 1 :=
      (le_div_iff₀ (by linarith : 0 < 12 * (L_const + 1))).mp hδ_le3
    nlinarith
  have hSδ_le : ∀ a ∈ Icc (0 : ℝ) t_v, 1 - weibullSurv q0 kw a δ ≤ 1 / 12 := by
    intro a ha
    have hanti := weibullSurv_antitone hq0 hkw ha.1 hδ_pos.le hδ_le1
    linarith [hδ₁ a ha]
  -- Single backward step: agreement on [t₁, t_v] extends to [max t_p (t₁ - δ), t_v]
  have hBack : ∀ t₁ : ℝ, t_p ≤ t₁ → t₁ ≤ t_v →
      (∀ s t a, inOmegaEdge t_p t_v t a → t₁ ≤ t → F₁ s t a = F₂ s t a) →
      ∀ s t a, inOmegaEdge t_p t_v t a → max t_p (t₁ - δ) ≤ t → F₁ s t a = F₂ s t a := by
    intro t₁ ht₁_lo ht₁_hi hagree
    let S : Set ℝ :=
      { d | ∃ (s : Fin 2) (t a : ℝ),
        inOmegaEdge t_p t_v t a ∧ max t_p (t₁ - δ) ≤ t ∧ t ≤ t₁ ∧ d = |F₁ s t a - F₂ s t a| }
    have hS_ne : S.Nonempty := by
      refine ⟨|F₁ 0 t₁ 0 - F₂ 0 t₁ 0|, 0, t₁, 0,
        ⟨le_rfl, le_trans htp ht₁_lo, ht₁_lo, ht₁_hi⟩, ?_, le_rfl, rfl⟩
      exact max_le ht₁_lo (by linarith)
    have hS_bdd : BddAbove S := by
      refine ⟨2 * M, ?_⟩
      rintro d ⟨s, t, a, hΩ, _, _, rfl⟩
      calc
        |F₁ s t a - F₂ s t a| ≤ |F₁ s t a| + |F₂ s t a| := abs_sub _ _
        _ ≤ M + M := add_le_add (hB₁ s t a hΩ) (hB₂ s t a hΩ)
        _ = 2 * M := by ring
    set D_sup : ℝ := sSup S
    have hD_le : ∀ s t a, inOmegaEdge t_p t_v t a → max t_p (t₁ - δ) ≤ t → t ≤ t₁ →
        |F₁ s t a - F₂ s t a| ≤ D_sup := fun s t a hΩ hlo hhi =>
      le_csSup hS_bdd ⟨s, t, a, hΩ, hlo, hhi, rfl⟩
    have hD_nn : 0 ≤ D_sup := by
      rcases hS_ne with ⟨d, hd⟩
      have hd_nn : 0 ≤ d := by
        rcases hd with ⟨_, _, _, _, _, _, rfl⟩
        exact abs_nonneg _
      exact le_trans hd_nn (le_csSup hS_bdd hd)
    have hD_half : D_sup ≤ (1 / 2) * D_sup := by
      refine csSup_le hS_ne ?_
      rintro d ⟨s, t, a, hΩ, hlo, hhi, rfl⟩
      have hdiff_le_δ : t₁ - t ≤ δ := by
        have : t₁ - δ ≤ t := le_trans (le_max_right _ _) hlo
        linarith
      have hdiff_nn : 0 ≤ t₁ - t := sub_nonneg.mpr hhi
      have hS_step : 1 - weibullSurv q0 kw a (t₁ - t) ≤ 1 / 12 := by
        have hanti := weibullSurv_antitone hq0 hkw hΩ.1 hdiff_nn hdiff_le_δ
        have ha_mem : a ∈ Icc (0 : ℝ) t_v := ⟨hΩ.1, le_trans hΩ.2.1 hΩ.2.2.2⟩
        linarith [hSδ_le a ha_mem]
      have hL_step : L_const * (t₁ - t) ≤ 1 / 12 :=
        le_trans (mul_le_mul_of_nonneg_left hdiff_le_δ hL_const) hLδ_le
      have hbound := hStep t₁ δ D_sup ht₁_lo ht₁_hi hδ_pos hD_nn hagree hD_le s t a hΩ hlo hhi
      have hfac : Real.exp (K * δ) * ((1 - weibullSurv q0 kw a (t₁ - t)) + L_const * (t₁ - t)) ≤
          1 / 2 := by
        have hsum_le : (1 - weibullSurv q0 kw a (t₁ - t)) + L_const * (t₁ - t) ≤ 1 / 6 := by
          linarith
        have hsum_nn : 0 ≤ (1 - weibullSurv q0 kw a (t₁ - t)) + L_const * (t₁ - t) := by
          have h1 : weibullSurv q0 kw a (t₁ - t) ≤ 1 :=
            weibullSurv_le_one hq0 hkw hΩ.1 hdiff_nn
          nlinarith
        nlinarith [Real.exp_pos (K * δ)]
      have hrew :
          Real.exp (K * δ) * D_sup *
            ((1 - weibullSurv q0 kw a (t₁ - t)) + L_const * (t₁ - t)) =
          (Real.exp (K * δ) *
            ((1 - weibullSurv q0 kw a (t₁ - t)) + L_const * (t₁ - t))) * D_sup := by
        ring
      rw [hrew] at hbound
      exact le_trans hbound (mul_le_mul_of_nonneg_right hfac hD_nn)
    have hD_zero : D_sup = 0 := by linarith
    intro s t a hΩ hlo
    rcases le_or_gt t t₁ with hle | hgt
    · have habs : |F₁ s t a - F₂ s t a| ≤ 0 := by
        simpa [hD_zero] using hD_le s t a hΩ hlo hle
      exact sub_eq_zero.mp (abs_nonpos_iff.mp habs)
    · exact hagree s t a hΩ hgt.le
  -- Induct k steps backward from t_v
  have hInd : ∀ k : ℕ, ∀ s t a, inOmegaEdge t_p t_v t a →
      max t_p (t_v - (k : ℝ) * δ) ≤ t → F₁ s t a = F₂ s t a := by
    intro k
    induction k with
    | zero =>
      intro s t a hΩ hlo
      have htv_le : t_v ≤ t := by
        have : t_v - (0 : ℕ) * δ ≤ t := le_trans (le_max_right _ _) hlo
        simpa using this
      have ht_eq : t = t_v := le_antisymm hΩ.2.2.2 htv_le
      subst ht_eq
      exact hTerm s a hΩ.1 hΩ.2.1
    | succ k ih =>
      set t₁ : ℝ := max t_p (t_v - (k : ℝ) * δ)
      have ht₁_lo : t_p ≤ t₁ := le_max_left _ _
      have ht₁_hi : t₁ ≤ t_v := max_le htpv (by nlinarith [Nat.cast_nonneg (α := ℝ) k])
      have hnext := hBack t₁ ht₁_lo ht₁_hi ih
      intro s t a hΩ hlo
      apply hnext s t a hΩ
      have hstep_le : max t_p (t₁ - δ) ≤ max t_p (t_v - ((k + 1 : ℕ) : ℝ) * δ) := by
        refine max_le (le_max_left _ _) ?_
        have h1 : t₁ - δ = max (t_p - δ) (t_v - (k : ℝ) * δ - δ) := by
          dsimp only [t₁]; exact (max_sub_sub_right t_p (t_v - (k : ℝ) * δ) δ).symm
        rw [h1]
        refine max_le (le_trans (by linarith) (le_max_left _ _)) ?_
        refine le_trans ?_ (le_max_right _ _)
        push_cast
        linarith
      exact le_trans hstep_le hlo
  -- Choose k large enough so t_v - k * δ ≤ t_p
  rcases exists_nat_gt ((t_v - t_p) / δ) with ⟨k, hk⟩
  have hkd : t_v - (k : ℝ) * δ ≤ t_p := by
    have : t_v - t_p < (k : ℝ) * δ := (div_lt_iff₀ hδ_pos).mp hk
    linarith
  intro s t a hΩ
  apply hInd k s t a hΩ
  rw [max_eq_left hkd]
  exact hΩ.2.2.1

/-- Integrand of the reduced Volterra equation for `V` (Eq. `eq:semi_markov_V_int`). -/
noncomputable def vIntegrand (θ : SemiMarkovParams) (r : Fin 2 → ℝ) (kw : ℝ)
    (V : Fin 2 → ℝ → ℝ → ℝ) (s : Fin 2) (t a u : ℝ) : ℝ :=
  Real.exp ((lambdaRate θ (r s) - gammaRate θ (r s)) * u) *
  weibullSurv θ.q0 kw a u *
  (weibullHaz θ.q0 kw (a + u) * V (1 - s) (t + u) 0 +
    psiRate θ (r s) -
    lambdaRate θ (r s) * (V s (t + u) (a + u)) ^ 2)

/-- Bounded solution predicate for the reduced Volterra equation `eq:semi_markov_V_int`. -/
structure IsVSol (θ : SemiMarkovParams) (r : Fin 2 → ℝ) (kw t_m : ℝ)
    (V : Fin 2 → ℝ → ℝ → ℝ) : Prop where
  bounded : ∃ M : ℝ, ∀ s t a, inOmega t_m t a → |V s t a| ≤ M
  integrable : ∀ s t a, inOmega t_m t a →
    IntervalIntegrable (vIntegrand θ r kw V s t a) volume 0 (t_m - t)
  eq_integral : ∀ s t a, inOmega t_m t a →
    V s t a = ∫ u in (0 : ℝ)..(t_m - t), vIntegrand θ r kw V s t a u

lemma isVSol_terminal {θ : SemiMarkovParams} {r : Fin 2 → ℝ} {kw t_m : ℝ}
    {V : Fin 2 → ℝ → ℝ → ℝ} (hV : IsVSol θ r kw t_m V)
    {s : Fin 2} {a : ℝ} (ha : 0 ≤ a) (hat : a ≤ t_m) :
    V s t_m a = 0 := by
  have := hV.eq_integral s t_m a ⟨ha, hat, le_rfl⟩
  simpa using this

/-- **Proposition S5 `V`-uniqueness**: Any two bounded solutions of `eq:semi_markov_V_int` on `Ω`
agree identically on `Ω`. -/
theorem vSol_unique {θ : SemiMarkovParams} {r : Fin 2 → ℝ} {kw t_m : ℝ}
    (hkw : 0 < kw) (hr : ∀ s, 0 < r s) (htm : 0 ≤ t_m)
    {V W : Fin 2 → ℝ → ℝ → ℝ}
    (hV : IsVSol θ r kw t_m V) (hW : IsVSol θ r kw t_m W) :
    ∀ s t a, inOmega t_m t a → V s t a = W s t a := by
  rcases hV.bounded with ⟨M₁, hM₁⟩
  rcases hW.bounded with ⟨M₂, hM₂⟩
  set M : ℝ := max (max M₁ M₂) 0
  have hM_nn : 0 ≤ M := le_max_right _ _
  have hBM₁ : ∀ s t a, inOmegaEdge 0 t_m t a → |V s t a| ≤ M := fun s t a hΩ =>
    le_trans (hM₁ s t a ((inOmega_iff_inOmegaEdge t_m t a).mpr hΩ))
      (le_trans (le_max_left _ _) (le_max_left _ _))
  have hBM₂ : ∀ s t a, inOmegaEdge 0 t_m t a → |W s t a| ≤ M := fun s t a hΩ =>
    le_trans (hM₂ s t a ((inOmega_iff_inOmegaEdge t_m t a).mpr hΩ))
      (le_trans (le_max_right _ _) (le_max_left _ _))
  set K : ℝ := max |lambdaRate θ (r 0) - gammaRate θ (r 0)| |lambdaRate θ (r 1) - gammaRate θ (r 1)|
  set lamMax : ℝ := max (lambdaRate θ (r 0)) (lambdaRate θ (r 1))
  have hK_nn : 0 ≤ K := le_trans (abs_nonneg _) (le_max_left _ _)
  have hK_ge : ∀ s : Fin 2, |lambdaRate θ (r s) - gammaRate θ (r s)| ≤ K := by
    intro s; fin_cases s
    · exact le_max_left _ _
    · exact le_max_right _ _
  have hlam_nn : 0 ≤ lamMax := le_trans (lambdaRate_pos θ (hr 0)).le (le_max_left _ _)
  have hlam_ge : ∀ s : Fin 2, lambdaRate θ (r s) ≤ lamMax := by
    intro s; fin_cases s
    · exact le_max_left _ _
    · exact le_max_right _ _
  have huniq := volterra_unique_on_edge θ.hq0 hkw le_rfl htm hK_nn
    (by positivity : 0 ≤ 2 * M * lamMax) hBM₁ hBM₂
    (fun s a ha hat => by
      rw [isVSol_terminal hV ha hat, isVSol_terminal hW ha hat])
    (by
      intro t₁ δ D_sup ht₁_lo ht₁_hi hδ_pos hD_nn hagree hD_le s t a hΩ hlo hhi
      have hΩ' : inOmega t_m t a := (inOmega_iff_inOmegaEdge t_m t a).mpr hΩ
      have hdiff_int : V s t a - W s t a =
          ∫ u in (0 : ℝ)..(t_m - t),
            (vIntegrand θ r kw V s t a u - vIntegrand θ r kw W s t a u) := by
        rw [hV.eq_integral s t a hΩ', hW.eq_integral s t a hΩ',
          ← intervalIntegral.integral_sub (hV.integrable s t a hΩ') (hW.integrable s t a hΩ')]
      have hint_sub : IntervalIntegrable
          (fun u => vIntegrand θ r kw V s t a u - vIntegrand θ r kw W s t a u)
          volume 0 (t_m - t) :=
        (hV.integrable s t a hΩ').sub (hW.integrable s t a hΩ')
      have hsub1 : IntervalIntegrable
          (fun u => vIntegrand θ r kw V s t a u - vIntegrand θ r kw W s t a u)
          volume 0 (t₁ - t) :=
        hint_sub.mono_set (uIcc_subset_uIcc_left (by
          rw [uIcc_of_le (sub_nonneg.mpr hΩ'.2.2)]
          exact ⟨sub_nonneg.mpr hhi, sub_le_sub_right ht₁_hi t⟩))
      have hsub2 : IntervalIntegrable
          (fun u => vIntegrand θ r kw V s t a u - vIntegrand θ r kw W s t a u)
          volume (t₁ - t) (t_m - t) :=
        hint_sub.mono_set (uIcc_subset_uIcc_right (by
          rw [uIcc_of_le (sub_nonneg.mpr hΩ'.2.2)]
          exact ⟨sub_nonneg.mpr hhi, sub_le_sub_right ht₁_hi t⟩))
      have htail_zero :
          ∫ u in (t₁ - t)..(t_m - t),
            (vIntegrand θ r kw V s t a u - vIntegrand θ r kw W s t a u) = 0 := by
        calc
          ∫ u in (t₁ - t)..(t_m - t),
              (vIntegrand θ r kw V s t a u - vIntegrand θ r kw W s t a u)
              = ∫ _u in (t₁ - t)..(t_m - t), (0 : ℝ) := by
            refine intervalIntegral.integral_congr_ae ?_
            filter_upwards with u hu
            rw [uIoc_of_le (sub_le_sub_right ht₁_hi t)] at hu
            have htu_lo : t₁ ≤ t + u := by linarith [hu.1]
            have htu_hi : t + u ≤ t_m := by linarith [hu.2]
            have hΩ1 : inOmegaEdge 0 t_m (t + u) 0 :=
              ⟨le_rfl, le_trans ht₁_lo htu_lo, le_trans ht₁_lo htu_lo, htu_hi⟩
            have hΩ2 : inOmegaEdge 0 t_m (t + u) (a + u) :=
              ⟨by linarith [hΩ.1, hhi, hu.1], by linarith [hΩ.2.1],
                le_trans ht₁_lo htu_lo, htu_hi⟩
            have heq1 : V (1 - s) (t + u) 0 = W (1 - s) (t + u) 0 :=
              hagree (1 - s) (t + u) 0 hΩ1 htu_lo
            have heq2 : V s (t + u) (a + u) = W s (t + u) (a + u) :=
              hagree s (t + u) (a + u) hΩ2 htu_lo
            simp [vIntegrand, heq1, heq2]
          _ = 0 := intervalIntegral.integral_zero
      have htrunc : V s t a - W s t a =
          ∫ u in (0 : ℝ)..(t₁ - t),
            (vIntegrand θ r kw V s t a u - vIntegrand θ r kw W s t a u) := by
        rw [hdiff_int, ← intervalIntegral.integral_add_adjacent_intervals hsub1 hsub2,
          htail_zero, add_zero]
      -- Bound integrand on Ioc 0 (t₁ - t)
      let g : ℝ → ℝ := fun u =>
        Real.exp (K * δ) * D_sup *
          (weibullSurv θ.q0 kw a u * weibullHaz θ.q0 kw (a + u) + 2 * M * lamMax)
      have hg_int : IntervalIntegrable g volume 0 (t₁ - t) := by
        have h1 := weibullSurv_mul_weibullHaz_intervalIntegrable θ.hq0 hkw hΩ.1 (sub_nonneg.mpr hhi)
        have h2 : IntervalIntegrable (fun _ : ℝ => 2 * M * lamMax) volume 0 (t₁ - t) :=
          intervalIntegrable_const
        exact (h1.add h2).const_mul (Real.exp (K * δ) * D_sup)
      have hpt : ∀ᵐ u ∂volume, u ∈ Ioc (0 : ℝ) (t₁ - t) →
          ‖vIntegrand θ r kw V s t a u - vIntegrand θ r kw W s t a u‖ ≤ g u := by
        filter_upwards with u hu
        rw [Real.norm_eq_abs]
        have hu_nn : 0 ≤ u := hu.1.le
        have hu_le_δ : u ≤ δ := by
          have : t₁ - δ ≤ t := le_trans (le_max_right _ _) hlo
          linarith [hu.2]
        have htu_lo : max 0 (t₁ - δ) ≤ t + u := by linarith
        have htu_hi : t + u ≤ t₁ := by linarith [hu.2]
        have hΩ1 : inOmegaEdge 0 t_m (t + u) 0 :=
          ⟨le_rfl, by linarith [hΩ.2.2.1], by linarith [hΩ.2.2.1], le_trans htu_hi ht₁_hi⟩
        have hΩ2 : inOmegaEdge 0 t_m (t + u) (a + u) :=
          ⟨by linarith [hΩ.1], by linarith [hΩ.2.1], by linarith [hΩ.2.2.1],
            le_trans htu_hi ht₁_hi⟩
        have hd1 : |V (1 - s) (t + u) 0 - W (1 - s) (t + u) 0| ≤ D_sup :=
          hD_le (1 - s) (t + u) 0 hΩ1 htu_lo htu_hi
        have hd2 : |V s (t + u) (a + u) - W s (t + u) (a + u)| ≤ D_sup :=
          hD_le s (t + u) (a + u) hΩ2 htu_lo htu_hi
        have hsq_diff :
            |(V s (t + u) (a + u)) ^ 2 - (W s (t + u) (a + u)) ^ 2| ≤ 2 * M * D_sup := by
          have hfac : (V s (t + u) (a + u)) ^ 2 - (W s (t + u) (a + u)) ^ 2 =
              (V s (t + u) (a + u) + W s (t + u) (a + u)) *
              (V s (t + u) (a + u) - W s (t + u) (a + u)) := by ring
          rw [hfac, abs_mul]
          have hsum_le : |V s (t + u) (a + u) + W s (t + u) (a + u)| ≤ 2 * M := by
            calc
              |V s (t + u) (a + u) + W s (t + u) (a + u)|
                  ≤ |V s (t + u) (a + u)| + |W s (t + u) (a + u)| := abs_add_le _ _
              _ ≤ M + M := add_le_add (hBM₁ s (t + u) (a + u) hΩ2) (hBM₂ s (t + u) (a + u) hΩ2)
              _ = 2 * M := by ring
          exact mul_le_mul hsum_le hd2 (abs_nonneg _) (by linarith)
        have hexp_u :
            Real.exp ((lambdaRate θ (r s) - gammaRate θ (r s)) * u) ≤ Real.exp (K * δ) := by
          apply Real.exp_le_exp.mpr
          calc
            (lambdaRate θ (r s) - gammaRate θ (r s)) * u
                ≤ |lambdaRate θ (r s) - gammaRate θ (r s)| * u :=
              mul_le_mul_of_nonneg_right (le_abs_self _) hu_nn
            _ ≤ K * u := mul_le_mul_of_nonneg_right (hK_ge s) hu_nn
            _ ≤ K * δ := mul_le_mul_of_nonneg_left hu_le_δ hK_nn
        have hS_pos : 0 < weibullSurv θ.q0 kw a u := weibullSurv_pos _ _ _ _
        have hS_le1 : weibullSurv θ.q0 kw a u ≤ 1 := weibullSurv_le_one θ.hq0 hkw hΩ.1 hu_nn
        have hh_nn : 0 ≤ weibullHaz θ.q0 kw (a + u) :=
          weibullHaz_nonneg θ.hq0 hkw (by linarith [hΩ.1])
        have hlam_pos : 0 < lambdaRate θ (r s) := lambdaRate_pos θ (hr s)
        have hrew : vIntegrand θ r kw V s t a u - vIntegrand θ r kw W s t a u =
            Real.exp ((lambdaRate θ (r s) - gammaRate θ (r s)) * u) * weibullSurv θ.q0 kw a u *
            (weibullHaz θ.q0 kw (a + u) * (V (1 - s) (t + u) 0 - W (1 - s) (t + u) 0) -
              lambdaRate θ (r s) * ((V s (t + u) (a + u)) ^ 2 - (W s (t + u) (a + u)) ^ 2)) := by
          unfold vIntegrand; ring
        rw [hrew, abs_mul, abs_mul,
          abs_of_pos (Real.exp_pos _), abs_of_pos hS_pos]
        have hinner :
            |weibullHaz θ.q0 kw (a + u) * (V (1 - s) (t + u) 0 - W (1 - s) (t + u) 0) -
              lambdaRate θ (r s) * ((V s (t + u) (a + u)) ^ 2 - (W s (t + u) (a + u)) ^ 2)| ≤
              weibullHaz θ.q0 kw (a + u) * D_sup + lambdaRate θ (r s) * (2 * M * D_sup) := by
          calc
            |weibullHaz θ.q0 kw (a + u) * (V (1 - s) (t + u) 0 - W (1 - s) (t + u) 0) -
              lambdaRate θ (r s) * ((V s (t + u) (a + u)) ^ 2 - (W s (t + u) (a + u)) ^ 2)|
                ≤ |weibullHaz θ.q0 kw (a + u) * (V (1 - s) (t + u) 0 - W (1 - s) (t + u) 0)| +
                  |lambdaRate θ (r s) * ((V s (t + u) (a + u)) ^ 2 - (W s (t + u) (a + u)) ^ 2)| :=
              abs_sub _ _
            _ = weibullHaz θ.q0 kw (a + u) * |V (1 - s) (t + u) 0 - W (1 - s) (t + u) 0| +
                lambdaRate θ (r s) * |(V s (t + u) (a + u)) ^ 2 - (W s (t + u) (a + u)) ^ 2| := by
              rw [abs_mul, abs_mul, abs_of_nonneg hh_nn, abs_of_pos hlam_pos]
            _ ≤ weibullHaz θ.q0 kw (a + u) * D_sup + lambdaRate θ (r s) * (2 * M * D_sup) :=
              add_le_add (mul_le_mul_of_nonneg_left hd1 hh_nn)
                (mul_le_mul_of_nonneg_left hsq_diff hlam_pos.le)
        have hstep_S :
            weibullSurv θ.q0 kw a u *
              (weibullHaz θ.q0 kw (a + u) * D_sup + lambdaRate θ (r s) * (2 * M * D_sup)) ≤
              D_sup * (weibullSurv θ.q0 kw a u * weibullHaz θ.q0 kw (a + u) + 2 * M * lamMax) := by
          have h1 : weibullSurv θ.q0 kw a u * (lambdaRate θ (r s) * (2 * M * D_sup)) ≤
              1 * (lamMax * (2 * M * D_sup)) :=
            mul_le_mul hS_le1 (mul_le_mul_of_nonneg_right (hlam_ge s) (by positivity))
              (by positivity) zero_le_one
          nlinarith
        have hstep_all :
            Real.exp ((lambdaRate θ (r s) - gammaRate θ (r s)) * u) * weibullSurv θ.q0 kw a u *
              |weibullHaz θ.q0 kw (a + u) * (V (1 - s) (t + u) 0 - W (1 - s) (t + u) 0) -
                lambdaRate θ (r s) * ((V s (t + u) (a + u)) ^ 2 - (W s (t + u) (a + u)) ^ 2)| ≤
              g u := by
          dsimp only [g]
          have hA : weibullSurv θ.q0 kw a u *
              |weibullHaz θ.q0 kw (a + u) * (V (1 - s) (t + u) 0 - W (1 - s) (t + u) 0) -
                lambdaRate θ (r s) * ((V s (t + u) (a + u)) ^ 2 - (W s (t + u) (a + u)) ^ 2)| ≤
              D_sup * (weibullSurv θ.q0 kw a u * weibullHaz θ.q0 kw (a + u) + 2 * M * lamMax) :=
            le_trans (mul_le_mul_of_nonneg_left hinner hS_pos.le) hstep_S
          calc
            Real.exp ((lambdaRate θ (r s) - gammaRate θ (r s)) * u) * weibullSurv θ.q0 kw a u *
                |weibullHaz θ.q0 kw (a + u) * (V (1 - s) (t + u) 0 - W (1 - s) (t + u) 0) -
                  lambdaRate θ (r s) * ((V s (t + u) (a + u)) ^ 2 - (W s (t + u) (a + u)) ^ 2)|
                = Real.exp ((lambdaRate θ (r s) - gammaRate θ (r s)) * u) *
                  (weibullSurv θ.q0 kw a u *
                    |weibullHaz θ.q0 kw (a + u) * (V (1 - s) (t + u) 0 - W (1 - s) (t + u) 0) -
                      lambdaRate θ (r s) *
                        ((V s (t + u) (a + u)) ^ 2 - (W s (t + u) (a + u)) ^ 2)|) := by ring
            _ ≤ Real.exp (K * δ) *
                  (D_sup *
                    (weibullSurv θ.q0 kw a u * weibullHaz θ.q0 kw (a + u) + 2 * M * lamMax)) :=
              mul_le_mul hexp_u hA (mul_nonneg hS_pos.le (abs_nonneg _)) (Real.exp_pos _).le
            _ = Real.exp (K * δ) * D_sup *
                  (weibullSurv θ.q0 kw a u * weibullHaz θ.q0 kw (a + u) + 2 * M * lamMax) := by
              ring
        exact hstep_all
      have hnorm := intervalIntegral.norm_integral_le_of_norm_le (sub_nonneg.mpr hhi) hpt hg_int
      rw [← htrunc, Real.norm_eq_abs] at hnorm
      have hg_eval : ∫ u in (0 : ℝ)..(t₁ - t), g u =
          Real.exp (K * δ) * D_sup *
            ((1 - weibullSurv θ.q0 kw a (t₁ - t)) + 2 * M * lamMax * (t₁ - t)) := by
        dsimp only [g]
        rw [intervalIntegral.integral_const_mul,
          intervalIntegral.integral_add
            (weibullSurv_mul_weibullHaz_intervalIntegrable θ.hq0 hkw hΩ.1 (sub_nonneg.mpr hhi))
            intervalIntegrable_const,
          weibull_hazard_integral θ.hq0 hkw hΩ.1 (sub_nonneg.mpr hhi),
          intervalIntegral.integral_const, sub_zero, smul_eq_mul]
        ring
      rwa [hg_eval] at hnorm)
  intro s t a hΩ
  exact huniq s t a ((inOmega_iff_inOmegaEdge t_m t a).mp hΩ)

/-- Pointwise scaling of `vIntegrand` under `θ ↦ θ'(c)` and `V ↦ c • V`. -/
lemma vIntegrand_thetaPrime (θ : SemiMarkovParams) {c : ℝ}
    (hc_pos : 0 < c) (hc_le : c ≤ cMax θ.R0 θ.ρ)
    (r : Fin 2 → ℝ) (kw : ℝ) (V : Fin 2 → ℝ → ℝ → ℝ) (s : Fin 2) (t a u : ℝ) :
    vIntegrand (thetaPrime θ c hc_pos hc_le) r kw (fun s' t' a' => c * V s' t' a') s t a u =
      c * vIntegrand θ r kw V s t a u := by
  unfold vIntegrand
  rw [lambda_sub_gamma_thetaPrime θ hc_pos hc_le (r s),
    psiRate_thetaPrime θ hc_pos hc_le (r s),
    lambdaRate_thetaPrime θ hc_pos hc_le (r s)]
  change Real.exp ((lambdaRate θ (r s) - gammaRate θ (r s)) * u) *
      weibullSurv θ.q0 kw a u *
      (weibullHaz θ.q0 kw (a + u) * (c * V (1 - s) (t + u) 0) +
        c * psiRate θ (r s) -
        lambdaRate θ (r s) / c * (c * V s (t + u) (a + u)) ^ 2) = _
  field_simp [hc_pos.ne']

/-- **Proposition S5 exact `V`-scaling**: If `V` solves `eq:semi_markov_V_int` under `θ`, then
`c • V` solves `eq:semi_markov_V_int` under `θ'(c)`. -/
theorem vSol_scaling {θ : SemiMarkovParams} {c : ℝ}
    (hc_pos : 0 < c) (hc_le : c ≤ cMax θ.R0 θ.ρ)
    {r : Fin 2 → ℝ} {kw t_m : ℝ} {V : Fin 2 → ℝ → ℝ → ℝ}
    (hV : IsVSol θ r kw t_m V) :
    IsVSol (thetaPrime θ c hc_pos hc_le) r kw t_m (fun s t a => c * V s t a) := by
  refine ⟨?_, ?_, ?_⟩
  · rcases hV.bounded with ⟨M, hM⟩
    refine ⟨c * M, fun s t a hΩ => ?_⟩
    rw [abs_mul, abs_of_pos hc_pos]
    exact mul_le_mul_of_nonneg_left (hM s t a hΩ) hc_pos.le
  · intro s t a hΩ
    have heq :
        vIntegrand (thetaPrime θ c hc_pos hc_le) r kw (fun s' t' a' => c * V s' t' a') s t a =
        fun u => c * vIntegrand θ r kw V s t a u :=
      funext (vIntegrand_thetaPrime θ hc_pos hc_le r kw V s t a)
    rw [heq]
    exact (hV.integrable s t a hΩ).const_mul c
  · intro s t a hΩ
    have heq :
        vIntegrand (thetaPrime θ c hc_pos hc_le) r kw (fun s' t' a' => c * V s' t' a') s t a =
        fun u => c * vIntegrand θ r kw V s t a u :=
      funext (vIntegrand_thetaPrime θ hc_pos hc_le r kw V s t a)
    rw [heq, intervalIntegral.integral_const_mul, ← hV.eq_integral s t a hΩ]

/-- **Proposition S5 `V`-scaling + uniqueness**: Any bounded solution `V'` under `θ'(c)` satisfies
`V' s t a = c * V s t a` on `Ω`. -/
theorem vSol_scaling_unique {θ : SemiMarkovParams} {c : ℝ}
    (hc_pos : 0 < c) (hc_le : c ≤ cMax θ.R0 θ.ρ)
    {r : Fin 2 → ℝ} {kw t_m : ℝ}
    (hkw : 0 < kw) (hr : ∀ s, 0 < r s) (htm : 0 ≤ t_m)
    {V V' : Fin 2 → ℝ → ℝ → ℝ}
    (hV : IsVSol θ r kw t_m V)
    (hV' : IsVSol (thetaPrime θ c hc_pos hc_le) r kw t_m V') :
    ∀ s t a, inOmega t_m t a → V' s t a = c * V s t a :=
  vSol_unique hkw hr htm hV' (vSol_scaling hc_pos hc_le hV)

/-- **Proposition S5 `λ_s V_s` invariance**: `λ'_s * V'_s = λ_s * V_s` on `Ω`. -/
theorem lambda_mul_V_invariant {θ : SemiMarkovParams} {c : ℝ}
    (hc_pos : 0 < c) (hc_le : c ≤ cMax θ.R0 θ.ρ)
    {r : Fin 2 → ℝ} {kw t_m : ℝ}
    (hkw : 0 < kw) (hr : ∀ s, 0 < r s) (htm : 0 ≤ t_m)
    {V V' : Fin 2 → ℝ → ℝ → ℝ}
    (hV : IsVSol θ r kw t_m V)
    (hV' : IsVSol (thetaPrime θ c hc_pos hc_le) r kw t_m V')
    {s : Fin 2} {t a : ℝ} (hΩ : inOmega t_m t a) :
    lambdaRate (thetaPrime θ c hc_pos hc_le) (r s) * V' s t a =
      lambdaRate θ (r s) * V s t a := by
  rw [lambdaRate_thetaPrime θ hc_pos hc_le (r s),
    vSol_scaling_unique hc_pos hc_le hkw hr htm hV hV' s t a hΩ]
  field_simp [hc_pos.ne']

/-- Integrand of the reduced linear Volterra equation for `D` (Eq. `eq:semi_markov_D_int`). -/
noncomputable def dIntegrand (θ : SemiMarkovParams) (r : Fin 2 → ℝ) (kw : ℝ)
    (V : Fin 2 → ℝ → ℝ → ℝ) (D : Fin 2 → ℝ → ℝ → ℝ) (s : Fin 2) (t a u : ℝ) : ℝ :=
  Real.exp ((lambdaRate θ (r s) - gammaRate θ (r s)) * u) *
  weibullSurv θ.q0 kw a u *
  (weibullHaz θ.q0 kw (a + u) * D (1 - s) (t + u) 0 -
    2 * lambdaRate θ (r s) * V s (t + u) (a + u) * D s (t + u) (a + u))

/-- Bounded solution predicate for the reduced linear Volterra equation `eq:semi_markov_D_int`. -/
structure IsDSol (θ : SemiMarkovParams) (r : Fin 2 → ℝ) (kw : ℝ)
    (V : Fin 2 → ℝ → ℝ → ℝ) (t_p t_v : ℝ) (boundary : Fin 2 → ℝ → ℝ)
    (D : Fin 2 → ℝ → ℝ → ℝ) : Prop where
  bounded : ∃ M : ℝ, ∀ s t a, inOmegaEdge t_p t_v t a → |D s t a| ≤ M
  integrable : ∀ s t a, inOmegaEdge t_p t_v t a →
    IntervalIntegrable (dIntegrand θ r kw V D s t a) volume 0 (t_v - t)
  eq_integral : ∀ s t a, inOmegaEdge t_p t_v t a →
    D s t a =
      Real.exp ((lambdaRate θ (r s) - gammaRate θ (r s)) * (t_v - t)) *
      weibullSurv θ.q0 kw a (t_v - t) * boundary s (a + (t_v - t)) +
      ∫ u in (0 : ℝ)..(t_v - t), dIntegrand θ r kw V D s t a u

lemma isDSol_terminal {θ : SemiMarkovParams} {r : Fin 2 → ℝ} {kw t_p t_v : ℝ}
    {V : Fin 2 → ℝ → ℝ → ℝ} {boundary : Fin 2 → ℝ → ℝ} {D : Fin 2 → ℝ → ℝ → ℝ}
    (htpv : t_p ≤ t_v) (hD : IsDSol θ r kw V t_p t_v boundary D)
    {s : Fin 2} {a : ℝ} (ha : 0 ≤ a) (hat : a ≤ t_v) :
    D s t_v a = boundary s a := by
  have := hD.eq_integral s t_v a ⟨ha, hat, htpv, le_rfl⟩
  simpa [weibullSurv_zero] using this

/-- **Proposition S5 `D`-uniqueness**: Any two bounded solutions of `eq:semi_markov_D_int` on `Ω_e`
for a bounded `V` agree identically on `Ω_e`. -/
theorem dSol_unique {θ : SemiMarkovParams} {r : Fin 2 → ℝ} {kw t_p t_v : ℝ}
    (hkw : 0 < kw) (hr : ∀ s, 0 < r s) (htp : 0 ≤ t_p) (htpv : t_p ≤ t_v)
    {V : Fin 2 → ℝ → ℝ → ℝ} (hV_bdd : ∃ M_V : ℝ, ∀ s t a, inOmegaEdge t_p t_v t a → |V s t a| ≤ M_V)
    {boundary : Fin 2 → ℝ → ℝ} {D₁ D₂ : Fin 2 → ℝ → ℝ → ℝ}
    (hD₁ : IsDSol θ r kw V t_p t_v boundary D₁)
    (hD₂ : IsDSol θ r kw V t_p t_v boundary D₂) :
    ∀ s t a, inOmegaEdge t_p t_v t a → D₁ s t a = D₂ s t a := by
  rcases hV_bdd with ⟨M_V0, hMV0⟩
  set M_V : ℝ := max M_V0 0
  have hMV_nn : 0 ≤ M_V := le_max_right _ _
  have hMV : ∀ s t a, inOmegaEdge t_p t_v t a → |V s t a| ≤ M_V := fun s t a hΩ =>
    le_trans (hMV0 s t a hΩ) (le_max_left _ _)
  rcases hD₁.bounded with ⟨M₁, hM₁⟩
  rcases hD₂.bounded with ⟨M₂, hM₂⟩
  set M : ℝ := max (max M₁ M₂) 0
  have hM_nn : 0 ≤ M := le_max_right _ _
  have hBM₁ : ∀ s t a, inOmegaEdge t_p t_v t a → |D₁ s t a| ≤ M := fun s t a hΩ =>
    le_trans (hM₁ s t a hΩ) (le_trans (le_max_left _ _) (le_max_left _ _))
  have hBM₂ : ∀ s t a, inOmegaEdge t_p t_v t a → |D₂ s t a| ≤ M := fun s t a hΩ =>
    le_trans (hM₂ s t a hΩ) (le_trans (le_max_right _ _) (le_max_left _ _))
  set K : ℝ := max |lambdaRate θ (r 0) - gammaRate θ (r 0)| |lambdaRate θ (r 1) - gammaRate θ (r 1)|
  set lamMax : ℝ := max (lambdaRate θ (r 0)) (lambdaRate θ (r 1))
  have hK_nn : 0 ≤ K := le_trans (abs_nonneg _) (le_max_left _ _)
  have hK_ge : ∀ s : Fin 2, |lambdaRate θ (r s) - gammaRate θ (r s)| ≤ K := by
    intro s; fin_cases s
    · exact le_max_left _ _
    · exact le_max_right _ _
  have hlam_nn : 0 ≤ lamMax := le_trans (lambdaRate_pos θ (hr 0)).le (le_max_left _ _)
  have hlam_ge : ∀ s : Fin 2, lambdaRate θ (r s) ≤ lamMax := by
    intro s; fin_cases s
    · exact le_max_left _ _
    · exact le_max_right _ _
  refine volterra_unique_on_edge θ.hq0 hkw htp htpv hK_nn
    (by positivity : 0 ≤ 2 * M_V * lamMax) hBM₁ hBM₂
    (fun s a ha hat => by
      rw [isDSol_terminal htpv hD₁ ha hat, isDSol_terminal htpv hD₂ ha hat])
    ?_
  intro t₁ δ D_sup ht₁_lo ht₁_hi hδ_pos hD_nn hagree hD_le s t a hΩ hlo hhi
  have hdiff_int : D₁ s t a - D₂ s t a =
      ∫ u in (0 : ℝ)..(t_v - t),
        (dIntegrand θ r kw V D₁ s t a u - dIntegrand θ r kw V D₂ s t a u) := by
    rw [hD₁.eq_integral s t a hΩ, hD₂.eq_integral s t a hΩ, add_sub_add_left_eq_sub,
      ← intervalIntegral.integral_sub (hD₁.integrable s t a hΩ) (hD₂.integrable s t a hΩ)]
  have hint_sub : IntervalIntegrable
      (fun u => dIntegrand θ r kw V D₁ s t a u - dIntegrand θ r kw V D₂ s t a u)
      volume 0 (t_v - t) :=
    (hD₁.integrable s t a hΩ).sub (hD₂.integrable s t a hΩ)
  have hsub1 : IntervalIntegrable
      (fun u => dIntegrand θ r kw V D₁ s t a u - dIntegrand θ r kw V D₂ s t a u)
      volume 0 (t₁ - t) :=
    hint_sub.mono_set (uIcc_subset_uIcc_left (by
      rw [uIcc_of_le (sub_nonneg.mpr hΩ.2.2.2)]
      exact ⟨sub_nonneg.mpr hhi, sub_le_sub_right ht₁_hi t⟩))
  have hsub2 : IntervalIntegrable
      (fun u => dIntegrand θ r kw V D₁ s t a u - dIntegrand θ r kw V D₂ s t a u)
      volume (t₁ - t) (t_v - t) :=
    hint_sub.mono_set (uIcc_subset_uIcc_right (by
      rw [uIcc_of_le (sub_nonneg.mpr hΩ.2.2.2)]
      exact ⟨sub_nonneg.mpr hhi, sub_le_sub_right ht₁_hi t⟩))
  have htail_zero :
      ∫ u in (t₁ - t)..(t_v - t),
        (dIntegrand θ r kw V D₁ s t a u - dIntegrand θ r kw V D₂ s t a u) = 0 := by
    calc
      ∫ u in (t₁ - t)..(t_v - t),
          (dIntegrand θ r kw V D₁ s t a u - dIntegrand θ r kw V D₂ s t a u)
          = ∫ _u in (t₁ - t)..(t_v - t), (0 : ℝ) := by
        refine intervalIntegral.integral_congr_ae ?_
        filter_upwards with u hu
        rw [uIoc_of_le (sub_le_sub_right ht₁_hi t)] at hu
        have htu_lo : t₁ ≤ t + u := by linarith [hu.1]
        have htu_hi : t + u ≤ t_v := by linarith [hu.2]
        have hΩ1 : inOmegaEdge t_p t_v (t + u) 0 :=
          ⟨le_rfl, le_trans htp (le_trans ht₁_lo htu_lo), le_trans ht₁_lo htu_lo, htu_hi⟩
        have hΩ2 : inOmegaEdge t_p t_v (t + u) (a + u) :=
          ⟨by linarith [hΩ.1, hhi, hu.1], by linarith [hΩ.2.1],
            le_trans ht₁_lo htu_lo, htu_hi⟩
        have heq1 : D₁ (1 - s) (t + u) 0 = D₂ (1 - s) (t + u) 0 :=
          hagree (1 - s) (t + u) 0 hΩ1 htu_lo
        have heq2 : D₁ s (t + u) (a + u) = D₂ s (t + u) (a + u) :=
          hagree s (t + u) (a + u) hΩ2 htu_lo
        simp [dIntegrand, heq1, heq2]
      _ = 0 := intervalIntegral.integral_zero
  have htrunc : D₁ s t a - D₂ s t a =
      ∫ u in (0 : ℝ)..(t₁ - t),
        (dIntegrand θ r kw V D₁ s t a u - dIntegrand θ r kw V D₂ s t a u) := by
    rw [hdiff_int, ← intervalIntegral.integral_add_adjacent_intervals hsub1 hsub2,
      htail_zero, add_zero]
  let g : ℝ → ℝ := fun u =>
    Real.exp (K * δ) * D_sup *
      (weibullSurv θ.q0 kw a u * weibullHaz θ.q0 kw (a + u) + 2 * M_V * lamMax)
  have hg_int : IntervalIntegrable g volume 0 (t₁ - t) := by
    have h1 := weibullSurv_mul_weibullHaz_intervalIntegrable θ.hq0 hkw hΩ.1 (sub_nonneg.mpr hhi)
    have h2 : IntervalIntegrable (fun _ : ℝ => 2 * M_V * lamMax) volume 0 (t₁ - t) :=
      intervalIntegrable_const
    exact (h1.add h2).const_mul (Real.exp (K * δ) * D_sup)
  have hpt : ∀ᵐ u ∂volume, u ∈ Ioc (0 : ℝ) (t₁ - t) →
      ‖dIntegrand θ r kw V D₁ s t a u - dIntegrand θ r kw V D₂ s t a u‖ ≤ g u := by
    filter_upwards with u hu
    rw [Real.norm_eq_abs]
    have hu_nn : 0 ≤ u := hu.1.le
    have hu_le_δ : u ≤ δ := by
      have : t₁ - δ ≤ t := le_trans (le_max_right _ _) hlo
      linarith [hu.2]
    have htu_lo : max t_p (t₁ - δ) ≤ t + u := by linarith
    have htu_hi : t + u ≤ t₁ := by linarith [hu.2]
    have hΩ1 : inOmegaEdge t_p t_v (t + u) 0 :=
      ⟨le_rfl, by linarith [hΩ.2.2.1], by linarith [hΩ.2.2.1], le_trans htu_hi ht₁_hi⟩
    have hΩ2 : inOmegaEdge t_p t_v (t + u) (a + u) :=
      ⟨by linarith [hΩ.1], by linarith [hΩ.2.1], by linarith [hΩ.2.2.1],
        le_trans htu_hi ht₁_hi⟩
    have hd1 : |D₁ (1 - s) (t + u) 0 - D₂ (1 - s) (t + u) 0| ≤ D_sup :=
      hD_le (1 - s) (t + u) 0 hΩ1 htu_lo htu_hi
    have hd2 : |D₁ s (t + u) (a + u) - D₂ s (t + u) (a + u)| ≤ D_sup :=
      hD_le s (t + u) (a + u) hΩ2 htu_lo htu_hi
    have hV_le : |V s (t + u) (a + u)| ≤ M_V := hMV s (t + u) (a + u) hΩ2
    have hexp_u : Real.exp ((lambdaRate θ (r s) - gammaRate θ (r s)) * u) ≤ Real.exp (K * δ) := by
      apply Real.exp_le_exp.mpr
      calc
        (lambdaRate θ (r s) - gammaRate θ (r s)) * u
            ≤ |lambdaRate θ (r s) - gammaRate θ (r s)| * u :=
          mul_le_mul_of_nonneg_right (le_abs_self _) hu_nn
        _ ≤ K * u := mul_le_mul_of_nonneg_right (hK_ge s) hu_nn
        _ ≤ K * δ := mul_le_mul_of_nonneg_left hu_le_δ hK_nn
    have hS_pos : 0 < weibullSurv θ.q0 kw a u := weibullSurv_pos _ _ _ _
    have hS_le1 : weibullSurv θ.q0 kw a u ≤ 1 := weibullSurv_le_one θ.hq0 hkw hΩ.1 hu_nn
    have hh_nn : 0 ≤ weibullHaz θ.q0 kw (a + u) :=
      weibullHaz_nonneg θ.hq0 hkw (by linarith [hΩ.1])
    have hlam_pos : 0 < lambdaRate θ (r s) := lambdaRate_pos θ (hr s)
    have hrew : dIntegrand θ r kw V D₁ s t a u - dIntegrand θ r kw V D₂ s t a u =
        Real.exp ((lambdaRate θ (r s) - gammaRate θ (r s)) * u) * weibullSurv θ.q0 kw a u *
        (weibullHaz θ.q0 kw (a + u) * (D₁ (1 - s) (t + u) 0 - D₂ (1 - s) (t + u) 0) -
          2 * lambdaRate θ (r s) * V s (t + u) (a + u) *
            (D₁ s (t + u) (a + u) - D₂ s (t + u) (a + u))) := by
      unfold dIntegrand; ring
    rw [hrew, abs_mul, abs_mul, abs_of_pos (Real.exp_pos _), abs_of_pos hS_pos]
    have hinner :
        |weibullHaz θ.q0 kw (a + u) * (D₁ (1 - s) (t + u) 0 - D₂ (1 - s) (t + u) 0) -
          2 * lambdaRate θ (r s) * V s (t + u) (a + u) *
            (D₁ s (t + u) (a + u) - D₂ s (t + u) (a + u))| ≤
          weibullHaz θ.q0 kw (a + u) * D_sup + 2 * lambdaRate θ (r s) * M_V * D_sup := by
      calc
        |weibullHaz θ.q0 kw (a + u) * (D₁ (1 - s) (t + u) 0 - D₂ (1 - s) (t + u) 0) -
          2 * lambdaRate θ (r s) * V s (t + u) (a + u) *
            (D₁ s (t + u) (a + u) - D₂ s (t + u) (a + u))|
            ≤ |weibullHaz θ.q0 kw (a + u) * (D₁ (1 - s) (t + u) 0 - D₂ (1 - s) (t + u) 0)| +
              |2 * lambdaRate θ (r s) * V s (t + u) (a + u) *
                (D₁ s (t + u) (a + u) - D₂ s (t + u) (a + u))| := abs_sub _ _
        _ = weibullHaz θ.q0 kw (a + u) * |D₁ (1 - s) (t + u) 0 - D₂ (1 - s) (t + u) 0| +
            (2 * lambdaRate θ (r s) * |V s (t + u) (a + u)|) *
              |D₁ s (t + u) (a + u) - D₂ s (t + u) (a + u)| := by
          rw [abs_mul, abs_mul, abs_mul, abs_of_nonneg hh_nn,
            abs_of_pos (mul_pos two_pos hlam_pos)]
        _ ≤ weibullHaz θ.q0 kw (a + u) * D_sup + (2 * lambdaRate θ (r s) * M_V) * D_sup := by
          refine add_le_add (mul_le_mul_of_nonneg_left hd1 hh_nn) ?_
          exact mul_le_mul (mul_le_mul_of_nonneg_left hV_le (by positivity)) hd2
            (abs_nonneg _) (by positivity)
    have hstep_S :
        weibullSurv θ.q0 kw a u *
          (weibullHaz θ.q0 kw (a + u) * D_sup + 2 * lambdaRate θ (r s) * M_V * D_sup) ≤
          D_sup * (weibullSurv θ.q0 kw a u * weibullHaz θ.q0 kw (a + u) + 2 * M_V * lamMax) := by
      have h1 : weibullSurv θ.q0 kw a u * (2 * lambdaRate θ (r s) * M_V * D_sup) ≤
          1 * (2 * lamMax * M_V * D_sup) := by
        refine mul_le_mul hS_le1 ?_ (by positivity) zero_le_one
        have h2 : 2 * lambdaRate θ (r s) ≤ 2 * lamMax := by linarith [hlam_ge s]
        nlinarith [mul_nonneg hMV_nn hD_nn]
      nlinarith
    have hA : weibullSurv θ.q0 kw a u *
        |weibullHaz θ.q0 kw (a + u) * (D₁ (1 - s) (t + u) 0 - D₂ (1 - s) (t + u) 0) -
          2 * lambdaRate θ (r s) * V s (t + u) (a + u) *
            (D₁ s (t + u) (a + u) - D₂ s (t + u) (a + u))| ≤
        D_sup * (weibullSurv θ.q0 kw a u * weibullHaz θ.q0 kw (a + u) + 2 * M_V * lamMax) :=
      le_trans (mul_le_mul_of_nonneg_left hinner hS_pos.le) hstep_S
    dsimp only [g]
    calc
      Real.exp ((lambdaRate θ (r s) - gammaRate θ (r s)) * u) * weibullSurv θ.q0 kw a u *
          |weibullHaz θ.q0 kw (a + u) * (D₁ (1 - s) (t + u) 0 - D₂ (1 - s) (t + u) 0) -
            2 * lambdaRate θ (r s) * V s (t + u) (a + u) *
              (D₁ s (t + u) (a + u) - D₂ s (t + u) (a + u))|
          = Real.exp ((lambdaRate θ (r s) - gammaRate θ (r s)) * u) *
            (weibullSurv θ.q0 kw a u *
              |weibullHaz θ.q0 kw (a + u) * (D₁ (1 - s) (t + u) 0 - D₂ (1 - s) (t + u) 0) -
                2 * lambdaRate θ (r s) * V s (t + u) (a + u) *
                  (D₁ s (t + u) (a + u) - D₂ s (t + u) (a + u))|) := by ring
      _ ≤ Real.exp (K * δ) *
            (D_sup * (weibullSurv θ.q0 kw a u * weibullHaz θ.q0 kw (a + u) + 2 * M_V * lamMax)) :=
        mul_le_mul hexp_u hA (mul_nonneg hS_pos.le (abs_nonneg _)) (Real.exp_pos _).le
      _ = Real.exp (K * δ) * D_sup *
            (weibullSurv θ.q0 kw a u * weibullHaz θ.q0 kw (a + u) + 2 * M_V * lamMax) := by ring
  have hnorm := intervalIntegral.norm_integral_le_of_norm_le (sub_nonneg.mpr hhi) hpt hg_int
  rw [← htrunc, Real.norm_eq_abs] at hnorm
  have hg_eval : ∫ u in (0 : ℝ)..(t₁ - t), g u =
      Real.exp (K * δ) * D_sup *
        ((1 - weibullSurv θ.q0 kw a (t₁ - t)) + 2 * M_V * lamMax * (t₁ - t)) := by
    dsimp only [g]
    rw [intervalIntegral.integral_const_mul,
      intervalIntegral.integral_add
        (weibullSurv_mul_weibullHaz_intervalIntegrable θ.hq0 hkw hΩ.1 (sub_nonneg.mpr hhi))
        intervalIntegrable_const,
      weibull_hazard_integral θ.hq0 hkw hΩ.1 (sub_nonneg.mpr hhi),
      intervalIntegral.integral_const, sub_zero, smul_eq_mul]
    ring
  rwa [hg_eval] at hnorm

/-- Pointwise scaling of `dIntegrand` under `θ ↦ θ'(c)`, `V ↦ V'` (with `V' = c • V` on `Ω_e`),
and `D ↦ c • D`. -/
lemma dIntegrand_thetaPrime {θ : SemiMarkovParams} {c : ℝ}
    (hc_pos : 0 < c) (hc_le : c ≤ cMax θ.R0 θ.ρ)
    {r : Fin 2 → ℝ} {kw t_p t_v : ℝ}
    {V V' D : Fin 2 → ℝ → ℝ → ℝ}
    (hV_eq : ∀ s t a, inOmegaEdge t_p t_v t a → V' s t a = c * V s t a)
    {s : Fin 2} {t a u : ℝ} (hΩ : inOmegaEdge t_p t_v t a)
    (hu_nn : 0 ≤ u) (hu_le : u ≤ t_v - t) :
    dIntegrand (thetaPrime θ c hc_pos hc_le) r kw V' (fun s' t' a' => c * D s' t' a') s t a u =
      c * dIntegrand θ r kw V D s t a u := by
  have hΩ_u : inOmegaEdge t_p t_v (t + u) (a + u) :=
    ⟨by linarith [hΩ.1], by linarith [hΩ.2.1], by linarith [hΩ.2.2.1], by linarith⟩
  unfold dIntegrand
  rw [lambda_sub_gamma_thetaPrime θ hc_pos hc_le (r s),
    lambdaRate_thetaPrime θ hc_pos hc_le (r s),
    hV_eq s (t + u) (a + u) hΩ_u]
  change Real.exp ((lambdaRate θ (r s) - gammaRate θ (r s)) * u) *
      weibullSurv θ.q0 kw a u *
      (weibullHaz θ.q0 kw (a + u) * (c * D (1 - s) (t + u) 0) -
        2 * (lambdaRate θ (r s) / c) * (c * V s (t + u) (a + u)) *
          (c * D s (t + u) (a + u))) = _
  field_simp [hc_pos.ne']

/-- **Proposition S5 exact `D`-scaling**: If `D` solves `eq:semi_markov_D_int` under `(θ, V)` with
boundary `B`, then `c • D` solves `eq:semi_markov_D_int` under `(θ'(c), V')` with boundary `B'`
whenever `V' = c • V` on `Ω_e` and `B' = c • B` on `[0, t_v]`. -/
theorem dSol_scaling {θ : SemiMarkovParams} {c : ℝ}
    (hc_pos : 0 < c) (hc_le : c ≤ cMax θ.R0 θ.ρ)
    {r : Fin 2 → ℝ} {kw t_p t_v : ℝ}
    {V V' D : Fin 2 → ℝ → ℝ → ℝ} {B B' : Fin 2 → ℝ → ℝ}
    (hV_eq : ∀ s t a, inOmegaEdge t_p t_v t a → V' s t a = c * V s t a)
    (hB_eq : ∀ s a, 0 ≤ a → a ≤ t_v → B' s a = c * B s a)
    (hD : IsDSol θ r kw V t_p t_v B D) :
    IsDSol (thetaPrime θ c hc_pos hc_le) r kw V' t_p t_v B' (fun s t a => c * D s t a) := by
  refine ⟨?_, ?_, ?_⟩
  · rcases hD.bounded with ⟨M, hM⟩
    refine ⟨c * M, fun s t a hΩ => ?_⟩
    rw [abs_mul, abs_of_pos hc_pos]
    exact mul_le_mul_of_nonneg_left (hM s t a hΩ) hc_pos.le
  · intro s t a hΩ
    refine (intervalIntegrable_congr ?_).mp ((hD.integrable s t a hΩ).const_mul c)
    intro u hu
    rw [uIoc_of_le (sub_nonneg.mpr hΩ.2.2.2)] at hu
    exact (dIntegrand_thetaPrime hc_pos hc_le hV_eq hΩ hu.1.le hu.2).symm
  · intro s t a hΩ
    have hint_eq :
        ∫ u in (0 : ℝ)..(t_v - t),
          dIntegrand (thetaPrime θ c hc_pos hc_le) r kw V'
            (fun s' t' a' => c * D s' t' a') s t a u =
        ∫ u in (0 : ℝ)..(t_v - t), c * dIntegrand θ r kw V D s t a u := by
      refine intervalIntegral.integral_congr_ae ?_
      filter_upwards with u hu
      rw [uIoc_of_le (sub_nonneg.mpr hΩ.2.2.2)] at hu
      exact dIntegrand_thetaPrime hc_pos hc_le hV_eq hΩ hu.1.le hu.2
    rw [hint_eq, intervalIntegral.integral_const_mul,
      lambda_sub_gamma_thetaPrime θ hc_pos hc_le (r s),
      hB_eq s (a + (t_v - t)) (by linarith [hΩ.1, hΩ.2.2.2]) (by linarith [hΩ.2.1])]
    change c * D s t a =
      Real.exp ((lambdaRate θ (r s) - gammaRate θ (r s)) * (t_v - t)) *
      weibullSurv θ.q0 kw a (t_v - t) * (c * B s (a + (t_v - t))) +
      c * ∫ u in (0 : ℝ)..(t_v - t), dIntegrand θ r kw V D s t a u
    rw [hD.eq_integral s t a hΩ]
    ring

/-- **Proposition S5 `D`-scaling + uniqueness**: Any bounded solution `D'` under `(θ'(c), V')`
with boundary `B' = c • B` equals `c • D` identically on `Ω_e`. -/
theorem dSol_scaling_unique {θ : SemiMarkovParams} {c : ℝ}
    (hc_pos : 0 < c) (hc_le : c ≤ cMax θ.R0 θ.ρ)
    {r : Fin 2 → ℝ} {kw t_p t_v : ℝ}
    (hkw : 0 < kw) (hr : ∀ s, 0 < r s) (htp : 0 ≤ t_p) (htpv : t_p ≤ t_v)
    {V V' D D' : Fin 2 → ℝ → ℝ → ℝ} {B B' : Fin 2 → ℝ → ℝ}
    (hV_bdd : ∃ M_V : ℝ, ∀ s t a, inOmegaEdge t_p t_v t a → |V s t a| ≤ M_V)
    (hV_eq : ∀ s t a, inOmegaEdge t_p t_v t a → V' s t a = c * V s t a)
    (hB_eq : ∀ s a, 0 ≤ a → a ≤ t_v → B' s a = c * B s a)
    (hD : IsDSol θ r kw V t_p t_v B D)
    (hD' : IsDSol (thetaPrime θ c hc_pos hc_le) r kw V' t_p t_v B' D') :
    ∀ s t a, inOmegaEdge t_p t_v t a → D' s t a = c * D s t a := by
  have hV'_bdd : ∃ M_V' : ℝ, ∀ s t a, inOmegaEdge t_p t_v t a → |V' s t a| ≤ M_V' := by
    rcases hV_bdd with ⟨M_V, hMV⟩
    refine ⟨c * M_V, fun s t a hΩ => ?_⟩
    rw [hV_eq s t a hΩ, abs_mul, abs_of_pos hc_pos]
    exact mul_le_mul_of_nonneg_left (hMV s t a hΩ) hc_pos.le
  exact dSol_unique hkw hr htp htpv hV'_bdd hD' (dSol_scaling hc_pos hc_le hV_eq hB_eq hD)

end Volterra

/-! ### Part 4: Post-Order Binary Tree Induction & Conditioned Density Invariance -/

section TreeInduction

/-- Ranked binary timetree with node times `t_v` (leaf sampling event or internal bifurcation). -/
inductive RankedTree where
  | leaf (t_v : ℝ) : RankedTree
  | node (t_v : ℝ) (left right : RankedTree) : RankedTree

/-- Lower endpoint time `t_v` of the root stem of `T`. -/
def RankedTree.rootTime : RankedTree → ℝ
  | .leaf t_v => t_v
  | .node t_v _ _ => t_v

/-- Maximum node time appearing in `T`. -/
noncomputable def RankedTree.maxTime : RankedTree → ℝ
  | .leaf t_v => t_v
  | .node t_v left right => max t_v (max left.maxTime right.maxTime)

/-- Chronological validity of `T` hanging below parent time `t_p` with all node times in
`[t_p, t_m]`. -/
def RankedTree.Valid (t_p t_m : ℝ) : RankedTree → Prop
  | .leaf t_v => 0 ≤ t_p ∧ t_p ≤ t_v ∧ t_v ≤ t_m
  | .node t_v left right =>
      0 ≤ t_p ∧ t_p ≤ t_v ∧ t_v ≤ t_m ∧ left.Valid t_v t_m ∧ right.Valid t_v t_m

lemma RankedTree.Valid.rootTime_bounds {t_p t_m : ℝ} {T : RankedTree} (h : T.Valid t_p t_m) :
    0 ≤ t_p ∧ t_p ≤ T.rootTime ∧ T.rootTime ≤ t_m := by
  cases T with
  | leaf t_v => exact h
  | node t_v left right => exact ⟨h.1, h.2.1, h.2.2.1⟩

/-- Post-order tree evaluation of edge densities `D_{e,s}(t, a)` given an edge propagation map
`edgePropagate t_p t_v boundary`, leaf boundary rule `ψ_s`, and internal bifurcation rule
`2 * λ_s * D_1(t_v, a) * D_2(t_v, a)` (`main.tex:1325-1326`). -/
noncomputable def evalTree
    (edgePropagate : ℝ → ℝ → (Fin 2 → ℝ → ℝ) → (Fin 2 → ℝ → ℝ → ℝ))
    (θ : SemiMarkovParams) (r : Fin 2 → ℝ) (t_p : ℝ) :
    RankedTree → (Fin 2 → ℝ → ℝ → ℝ)
  | .leaf t_v =>
      edgePropagate t_p t_v (fun s _ => psiRate θ (r s))
  | .node t_v left right =>
      let D₁ := evalTree edgePropagate θ r t_v left
      let D₂ := evalTree edgePropagate θ r t_v right
      edgePropagate t_p t_v (fun s a => 2 * lambdaRate θ (r s) * D₁ s t_v a * D₂ s t_v a)

/-- An edge propagator realizes the reduced Volterra equation `eq:semi_markov_D_int` on every valid
edge `[t_p, t_v] ⊆ [0, t_m]` with bounded terminal boundary condition. -/
def ValidPropagator (θ : SemiMarkovParams) (r : Fin 2 → ℝ) (kw t_m : ℝ)
    (V : Fin 2 → ℝ → ℝ → ℝ)
    (edgePropagate : ℝ → ℝ → (Fin 2 → ℝ → ℝ) → (Fin 2 → ℝ → ℝ → ℝ)) : Prop :=
  ∀ t_p t_v B, 0 ≤ t_p → t_p ≤ t_v → t_v ≤ t_m →
    (∃ M_B : ℝ, ∀ s a, 0 ≤ a → a ≤ t_v → |B s a| ≤ M_B) →
    IsDSol θ r kw V t_p t_v B (edgePropagate t_p t_v B)

/-- Auxiliary lemma: `evalTree` produces a bounded edge density on every subtree when driven by a
`ValidPropagator`. -/
lemma evalTree_bounded {θ : SemiMarkovParams} {r : Fin 2 → ℝ} {kw t_m : ℝ}
    {V : Fin 2 → ℝ → ℝ → ℝ}
    {P : ℝ → ℝ → (Fin 2 → ℝ → ℝ) → (Fin 2 → ℝ → ℝ → ℝ)}
    (hP : ValidPropagator θ r kw t_m V P) :
    ∀ (T : RankedTree) (t_p : ℝ), T.Valid t_p t_m →
      ∃ M : ℝ, ∀ s t a, inOmegaEdge t_p T.rootTime t a → |evalTree P θ r t_p T s t a| ≤ M := by
  intro T
  induction T with
  | leaf t_v =>
    intro t_p hval
    have hB_bdd : ∃ M_B : ℝ, ∀ s a, 0 ≤ a → a ≤ t_v → |psiRate θ (r s)| ≤ M_B := by
      refine ⟨max |psiRate θ (r 0)| |psiRate θ (r 1)|, fun s _ _ _ => ?_⟩
      fin_cases s
      · exact le_max_left _ _
      · exact le_max_right _ _
    exact (hP t_p t_v _ hval.1 hval.2.1 hval.2.2 hB_bdd).bounded
  | node t_v left right ihL ihR =>
    intro t_p hval
    rcases hval with ⟨htp, htpv, htvm, hvalL, hvalR⟩
    rcases ihL t_v hvalL with ⟨M₁, hM₁⟩
    rcases ihR t_v hvalR with ⟨M₂, hM₂⟩
    have hM₁_nn : 0 ≤ max M₁ 0 := le_max_right _ _
    have hM₂_nn : 0 ≤ max M₂ 0 := le_max_right _ _
    set L_max : ℝ := max |lambdaRate θ (r 0)| |lambdaRate θ (r 1)|
    have hB_bdd : ∃ M_B : ℝ, ∀ s a, 0 ≤ a → a ≤ t_v →
        |2 * lambdaRate θ (r s) * evalTree P θ r t_v left s t_v a *
          evalTree P θ r t_v right s t_v a| ≤ M_B := by
      refine ⟨2 * L_max * max M₁ 0 * max M₂ 0, fun s a ha hat => ?_⟩
      have hΩL : inOmegaEdge t_v left.rootTime t_v a :=
        ⟨ha, hat, le_rfl, hvalL.rootTime_bounds.2.1⟩
      have hΩR : inOmegaEdge t_v right.rootTime t_v a :=
        ⟨ha, hat, le_rfl, hvalR.rootTime_bounds.2.1⟩
      have h1 : |evalTree P θ r t_v left s t_v a| ≤ max M₁ 0 :=
        le_trans (hM₁ s t_v a hΩL) (le_max_left _ _)
      have h2 : |evalTree P θ r t_v right s t_v a| ≤ max M₂ 0 :=
        le_trans (hM₂ s t_v a hΩR) (le_max_left _ _)
      have hlam : |lambdaRate θ (r s)| ≤ L_max := by
        fin_cases s
        · exact le_max_left _ _
        · exact le_max_right _ _
      rw [abs_mul, abs_mul, abs_mul, abs_of_pos two_pos]
      have hstep1 : 2 * |lambdaRate θ (r s)| * |evalTree P θ r t_v left s t_v a| ≤
          2 * L_max * max M₁ 0 :=
        mul_le_mul (by linarith) h1 (abs_nonneg _) (by positivity)
      exact mul_le_mul hstep1 h2 (abs_nonneg _) (by positivity)
    exact (hP t_p t_v _ htp htpv htvm hB_bdd).bounded

/-- **Proposition S5 post-order tree induction**: Driven by Volterra propagators `P` (under `θ, V`)
and `P'` (under `θ'(c), V'`), every edge density scales exactly as `D'_{e,s} = c * D_{e,s}` on
`Ω_e`. -/
theorem evalTree_scaling {θ : SemiMarkovParams} {c : ℝ}
    (hc_pos : 0 < c) (hc_le : c ≤ cMax θ.R0 θ.ρ)
    {r : Fin 2 → ℝ} {kw t_m : ℝ}
    (hkw : 0 < kw) (hr : ∀ s, 0 < r s) (htm : 0 ≤ t_m)
    {V V' : Fin 2 → ℝ → ℝ → ℝ}
    (hV : IsVSol θ r kw t_m V)
    (hV' : IsVSol (thetaPrime θ c hc_pos hc_le) r kw t_m V')
    {P P' : ℝ → ℝ → (Fin 2 → ℝ → ℝ) → (Fin 2 → ℝ → ℝ → ℝ)}
    (hP : ValidPropagator θ r kw t_m V P)
    (hP' : ValidPropagator (thetaPrime θ c hc_pos hc_le) r kw t_m V' P') :
    ∀ (T : RankedTree) (t_p : ℝ), T.Valid t_p t_m →
      ∀ s t a, inOmegaEdge t_p T.rootTime t a →
        evalTree P' (thetaPrime θ c hc_pos hc_le) r t_p T s t a =
          c * evalTree P θ r t_p T s t a := by
  have hV_scale : ∀ s t a, inOmega t_m t a → V' s t a = c * V s t a :=
    vSol_scaling_unique hc_pos hc_le hkw hr htm hV hV'
  have hV_bdd_edge : ∀ t_p t_v, t_v ≤ t_m →
      ∃ M_V : ℝ, ∀ s t a, inOmegaEdge t_p t_v t a → |V s t a| ≤ M_V := by
    intro t_p t_v htvm
    rcases hV.bounded with ⟨M_V, hMV⟩
    exact ⟨M_V, fun s t a hΩ => hMV s t a ⟨hΩ.1, hΩ.2.1, le_trans hΩ.2.2.2 htvm⟩⟩
  have hV_eq_edge : ∀ t_p t_v, t_v ≤ t_m →
      ∀ s t a, inOmegaEdge t_p t_v t a → V' s t a = c * V s t a :=
    fun _ _ htvm s t a hΩ => hV_scale s t a ⟨hΩ.1, hΩ.2.1, le_trans hΩ.2.2.2 htvm⟩
  intro T
  induction T with
  | leaf t_v =>
    intro t_p hval
    have hB_bdd : ∃ M_B : ℝ, ∀ s a, 0 ≤ a → a ≤ t_v → |psiRate θ (r s)| ≤ M_B := by
      refine ⟨max |psiRate θ (r 0)| |psiRate θ (r 1)|, fun s _ _ _ => ?_⟩
      fin_cases s <;> [exact le_max_left _ _; exact le_max_right _ _]
    have hB'_bdd : ∃ M_B : ℝ, ∀ s a, 0 ≤ a → a ≤ t_v →
        |psiRate (thetaPrime θ c hc_pos hc_le) (r s)| ≤ M_B := by
      refine ⟨max |psiRate (thetaPrime θ c hc_pos hc_le) (r 0)|
        |psiRate (thetaPrime θ c hc_pos hc_le) (r 1)|, fun s _ _ _ => ?_⟩
      fin_cases s <;> [exact le_max_left _ _; exact le_max_right _ _]
    have hD := hP t_p t_v _ hval.1 hval.2.1 hval.2.2 hB_bdd
    have hD' := hP' t_p t_v _ hval.1 hval.2.1 hval.2.2 hB'_bdd
    have hB_eq : ∀ s a, 0 ≤ a → a ≤ t_v →
        psiRate (thetaPrime θ c hc_pos hc_le) (r s) = c * psiRate θ (r s) :=
      fun s _ _ _ => psiRate_thetaPrime θ hc_pos hc_le (r s)
    exact dSol_scaling_unique hc_pos hc_le hkw hr hval.1 hval.2.1
      (hV_bdd_edge t_p t_v hval.2.2) (hV_eq_edge t_p t_v hval.2.2) hB_eq hD hD'
  | node t_v left right ihL ihR =>
    intro t_p hval
    rcases hval with ⟨htp, htpv, htvm, hvalL, hvalR⟩
    have hscaleL := ihL t_v hvalL
    have hscaleR := ihR t_v hvalR
    -- Boundedness of original and transformed node boundaries
    rcases evalTree_bounded hP left t_v hvalL with ⟨M₁, hM₁⟩
    rcases evalTree_bounded hP right t_v hvalR with ⟨M₂, hM₂⟩
    rcases evalTree_bounded hP' left t_v hvalL with ⟨M₁', hM₁'⟩
    rcases evalTree_bounded hP' right t_v hvalR with ⟨M₂', hM₂'⟩
    have hmkBdd : ∀ (θ₀ : SemiMarkovParams)
        (D₁ D₂ : Fin 2 → ℝ → ℝ → ℝ) (A₁ A₂ : ℝ),
        (∀ s t a, inOmegaEdge t_v left.rootTime t a → |D₁ s t a| ≤ A₁) →
        (∀ s t a, inOmegaEdge t_v right.rootTime t a → |D₂ s t a| ≤ A₂) →
        ∃ M_B : ℝ, ∀ s a, 0 ≤ a → a ≤ t_v →
          |2 * lambdaRate θ₀ (r s) * D₁ s t_v a * D₂ s t_v a| ≤ M_B := by
      intro θ₀ D₁ D₂ A₁ A₂ hA₁ hA₂
      set L_max : ℝ := max |lambdaRate θ₀ (r 0)| |lambdaRate θ₀ (r 1)|
      refine ⟨2 * L_max * max A₁ 0 * max A₂ 0, fun s a ha hat => ?_⟩
      have h1 : |D₁ s t_v a| ≤ max A₁ 0 :=
        le_trans (hA₁ s t_v a ⟨ha, hat, le_rfl, hvalL.rootTime_bounds.2.1⟩) (le_max_left _ _)
      have h2 : |D₂ s t_v a| ≤ max A₂ 0 :=
        le_trans (hA₂ s t_v a ⟨ha, hat, le_rfl, hvalR.rootTime_bounds.2.1⟩) (le_max_left _ _)
      have hlam : |lambdaRate θ₀ (r s)| ≤ L_max := by
        fin_cases s <;> [exact le_max_left _ _; exact le_max_right _ _]
      rw [abs_mul, abs_mul, abs_mul, abs_of_pos two_pos]
      have hstep1 : 2 * |lambdaRate θ₀ (r s)| * |D₁ s t_v a| ≤ 2 * L_max * max A₁ 0 :=
        mul_le_mul (by linarith) h1 (abs_nonneg _) (by positivity)
      exact mul_le_mul hstep1 h2 (abs_nonneg _) (by positivity)
    have hB_bdd := hmkBdd θ _ _ M₁ M₂ hM₁ hM₂
    have hB'_bdd := hmkBdd (thetaPrime θ c hc_pos hc_le) _ _ M₁' M₂' hM₁' hM₂'
    have hD := hP t_p t_v _ htp htpv htvm hB_bdd
    have hD' := hP' t_p t_v _ htp htpv htvm hB'_bdd
    have hB_eq : ∀ s a, 0 ≤ a → a ≤ t_v →
        2 * lambdaRate (thetaPrime θ c hc_pos hc_le) (r s) *
            evalTree P' (thetaPrime θ c hc_pos hc_le) r t_v left s t_v a *
            evalTree P' (thetaPrime θ c hc_pos hc_le) r t_v right s t_v a =
          c * (2 * lambdaRate θ (r s) *
            evalTree P θ r t_v left s t_v a *
            evalTree P θ r t_v right s t_v a) := by
      intro s a ha hat
      have hΩL : inOmegaEdge t_v left.rootTime t_v a :=
        ⟨ha, hat, le_rfl, hvalL.rootTime_bounds.2.1⟩
      have hΩR : inOmegaEdge t_v right.rootTime t_v a :=
        ⟨ha, hat, le_rfl, hvalR.rootTime_bounds.2.1⟩
      rw [lambdaRate_thetaPrime θ hc_pos hc_le (r s),
        hscaleL s t_v a hΩL, hscaleR s t_v a hΩR]
      field_simp [hc_pos.ne']
    exact dSol_scaling_unique hc_pos hc_le hkw hr htp htpv
      (hV_bdd_edge t_p t_v htvm) (hV_eq_edge t_p t_v htvm) hB_eq hD hD'

/-- Unconditioned unlabeled timetree density evaluated on the root stem at `(t, a) = (0, 0)`
(`main.tex:1354`): `p_θ^{unc}(T) = ∑_{s₀ ∈ {0, 1}} π_0(s₀) D_{e_root, s₀}(0, 0)`. -/
noncomputable def pUnc
    (edgePropagate : ℝ → ℝ → (Fin 2 → ℝ → ℝ) → (Fin 2 → ℝ → ℝ → ℝ))
    (θ : SemiMarkovParams) (r : Fin 2 → ℝ) (π₀ : Fin 2 → ℝ) (T : RankedTree) : ℝ :=
  ∑ s : Fin 2, π₀ s * evalTree edgePropagate θ r 0 T s 0 0

/-- **Proposition S5 unconditioned density scaling**: For every valid tree `T`,
`pUnc (thetaPrime θ c) T = c * pUnc θ T`. -/
theorem pUnc_scaling {θ : SemiMarkovParams} {c : ℝ}
    (hc_pos : 0 < c) (hc_le : c ≤ cMax θ.R0 θ.ρ)
    {r π₀ : Fin 2 → ℝ} {kw t_m : ℝ}
    (hkw : 0 < kw) (hr : ∀ s, 0 < r s) (htm : 0 ≤ t_m)
    {V V' : Fin 2 → ℝ → ℝ → ℝ}
    (hV : IsVSol θ r kw t_m V)
    (hV' : IsVSol (thetaPrime θ c hc_pos hc_le) r kw t_m V')
    {P P' : ℝ → ℝ → (Fin 2 → ℝ → ℝ) → (Fin 2 → ℝ → ℝ → ℝ)}
    (hP : ValidPropagator θ r kw t_m V P)
    (hP' : ValidPropagator (thetaPrime θ c hc_pos hc_le) r kw t_m V' P')
    {T : RankedTree} (hT : T.Valid 0 t_m) :
    pUnc P' (thetaPrime θ c hc_pos hc_le) r π₀ T = c * pUnc P θ r π₀ T := by
  have hroot : inOmegaEdge 0 T.rootTime 0 0 :=
    ⟨le_rfl, le_rfl, le_rfl, hT.rootTime_bounds.2.1⟩
  have hscale := evalTree_scaling hc_pos hc_le hkw hr htm hV hV' hP hP' T 0 hT
  unfold pUnc
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [hscale s 0 0 hroot]
  ring

/-- **Proposition S5 conditioned density invariance**: Whenever the normalizing probability
`Z = P(reach n | θ) > 0` scales as `Z' = c * Z`, the conditioned timetree density is identically
invariant along the congruence curve `θ'(c)`: `pUnc' T / Z' = pUnc T / Z`. -/
theorem conditioned_density_invariant {θ : SemiMarkovParams} {c Z Z' : ℝ}
    (hc_pos : 0 < c) (hc_le : c ≤ cMax θ.R0 θ.ρ)
    (hZ_pos : 0 < Z) (hZ' : Z' = c * Z)
    {r π₀ : Fin 2 → ℝ} {kw t_m : ℝ}
    (hkw : 0 < kw) (hr : ∀ s, 0 < r s) (htm : 0 ≤ t_m)
    {V V' : Fin 2 → ℝ → ℝ → ℝ}
    (hV : IsVSol θ r kw t_m V)
    (hV' : IsVSol (thetaPrime θ c hc_pos hc_le) r kw t_m V')
    {P P' : ℝ → ℝ → (Fin 2 → ℝ → ℝ) → (Fin 2 → ℝ → ℝ → ℝ)}
    (hP : ValidPropagator θ r kw t_m V P)
    (hP' : ValidPropagator (thetaPrime θ c hc_pos hc_le) r kw t_m V' P')
    {T : RankedTree} (hT : T.Valid 0 t_m) :
    pUnc P' (thetaPrime θ c hc_pos hc_le) r π₀ T / Z' =
      pUnc P θ r π₀ T / Z := by
  rw [pUnc_scaling hc_pos hc_le hkw hr htm hV hV' hP hP' hT, hZ']
  field_simp [hc_pos.ne', hZ_pos.ne']

end TreeInduction

end TimetreeLM
