import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Real.Sqrt

/-!
# Congruence-Class Fisher Geometry (Prop S4) and Universal Approximation Core (Prop S1)

This file formalizes:
1. **Proposition S4 (`prop:congruence_fisher`) linear-algebraic core**:
   - `ker_add_posSemidef`: Kernel intersection for sums of real symmetric positive-semidefinite
     matrices: `(A + B) *ᵥ v = 0 ↔ A *ᵥ v = 0 ∧ B *ᵥ v = 0`.
   - `det_eq_zero_of_nontrivial_ker`: Any matrix with a nontrivial kernel has zero determinant.
   - `paragOmega_eq_zero_of_singular`: For PSD `I` with nontrivial kernel and PD prior precision
     `P`, `I + P` is PD with positive determinant, and Parag et al.'s Information Ratio
     `Ω(I, P) = √(det I / det(I + P))` vanishes identically.
   - `transverse_posDef_and_omega_pos`: For PSD `I` and transverse Jacobian `J` satisfying
     `∀ w ≠ 0, I *ᵥ (J *ᵥ w) ≠ 0` (which follows from `J` injective and `range J ∩ ker I = {0}`),
     the pullback Fisher block `Jᵀ * I * J` is strictly positive definite and
     `Ω(Jᵀ * I * J, P_z) > 0`.

2. **Proposition S1 (`prop:uat_shape`) algebraic and information-theoretic core**:
   - `kl_floor_mixture_le`: Floor-mixture KL bound `KL(P ‖ P_mix) ≤ log (1 / (1 - α_mix))`.
   - `kl_le_of_log_approx`: Log-density approximation transfers to KL error `< ε̃`.
   - `log_softmax_lipschitz`: `|log (softmax ℓ a) - log (softmax ℓ* a)| ≤ 2 * sup_j |ℓ j - ℓ* j|`.
   - `log_sigmoid_lipschitz`: `|log (sigmoid ρ) - log (sigmoid ρ*)| ≤ |ρ - ρ*|`.
   - `layerNorm_anchor_injective`: Injectivity of `LayerNorm` with `ε > 0` on zero-mean vectors
     sharing a fixed positive anchor coordinate.
   - `silu_strictMonoOn_nonneg`: Strict monotonicity of `SiLU(x) = x / (1 + exp (-x))` on `[0, ∞)`.
   - `balancing_coords_exist`: Explicit construction of `(b₁, b₂)` realizing zero mean and target
     Euclidean norm `R` whenever `2 * (R^2 - Q) ≥ S^2`.
   - `prefix_encoding_separation`: Minimum `L∞` and `L2` separation `≥ 1 / (m * (m - 1))` between
     distinct encoded prefixes `z_{i-1}` of Prop S1.
-/

namespace TimetreeLM

open Matrix

/-! ### Part 1: Proposition S4 — Fisher Information Nullspace & Information Ratio -/

section PropS4

/-- For a real symmetric positive-semidefinite matrix `A`, `v ⬝ᵥ A *ᵥ v = 0 ↔ A *ᵥ v = 0`. -/
lemma posSemidef_dotProduct_mulVec_eq_zero_iff {d : ℕ} {A : Matrix (Fin d) (Fin d) ℝ}
    (hA : A.PosSemidef) (v : Fin d → ℝ) :
    v ⬝ᵥ A *ᵥ v = 0 ↔ A *ᵥ v = 0 := by
  constructor
  · intro hv0
    set w : Fin d → ℝ := A *ᵥ v
    have hsym : Aᵀ = A := hA.isHermitian
    have hquad : ∀ t : ℝ, 0 ≤ 2 * t * (w ⬝ᵥ w) + t ^ 2 * (w ⬝ᵥ A *ᵥ w) := by
      intro t
      have h0 : 0 ≤ (v + t • w) ⬝ᵥ A *ᵥ (v + t • w) := by
        simpa using hA.dotProduct_mulVec_nonneg (v + t • w)
      have hwv : w ⬝ᵥ A *ᵥ v = w ⬝ᵥ w := rfl
      have hvw : v ⬝ᵥ A *ᵥ w = w ⬝ᵥ w := by
        calc
          v ⬝ᵥ A *ᵥ w = (v ᵥ* A) ⬝ᵥ w := dotProduct_mulVec v A w
          _ = (v ᵥ* Aᵀ) ⬝ᵥ w := by rw [hsym]
          _ = (A *ᵥ v) ⬝ᵥ w := by rw [vecMul_transpose]
          _ = w ⬝ᵥ w := rfl
      have hexp : (v + t • w) ⬝ᵥ A *ᵥ (v + t • w) =
          v ⬝ᵥ A *ᵥ v + 2 * t * (w ⬝ᵥ w) + t ^ 2 * (w ⬝ᵥ A *ᵥ w) := by
        rw [mulVec_add, mulVec_smul, add_dotProduct, dotProduct_add, dotProduct_add,
          smul_dotProduct, smul_dotProduct, dotProduct_smul, dotProduct_smul, smul_eq_mul,
          smul_eq_mul, smul_eq_mul, smul_eq_mul, hvw, hwv]
        ring
      rw [hexp, hv0, zero_add] at h0
      exact h0
    have hww : w ⬝ᵥ w = 0 := by
      by_contra hne
      have hpos : 0 < w ⬝ᵥ w := by
        have hnn : 0 ≤ w ⬝ᵥ w := by
          simp only [dotProduct]
          exact Finset.sum_nonneg fun i _ => mul_self_nonneg (w i)
        exact lt_of_le_of_ne hnn (Ne.symm hne)
      set c : ℝ := w ⬝ᵥ A *ᵥ w
      have hc_nn : 0 ≤ c := by simpa using hA.dotProduct_mulVec_nonneg w
      set t : ℝ := -(w ⬝ᵥ w) / (c + 1)
      have hden : 0 < c + 1 := by linarith
      have h1 := hquad t
      have hcalc : 2 * t * (w ⬝ᵥ w) + t ^ 2 * c =
          -((w ⬝ᵥ w) ^ 2 * (c + 2)) / (c + 1) ^ 2 := by
        dsimp only [t]
        field_simp [hden.ne']
        ring
      rw [hcalc] at h1
      have hnum : 0 < (w ⬝ᵥ w) ^ 2 * (c + 2) := by positivity
      have hneg : -((w ⬝ᵥ w) ^ 2 * (c + 2)) / (c + 1) ^ 2 < 0 :=
        div_neg_of_neg_of_pos (neg_lt_zero.mpr hnum) (sq_pos_of_pos hden)
      linarith
    ext i
    have hsum : ∑ j : Fin d, w j * w j = 0 := hww
    have hle : w i * w i ≤ 0 := by
      have hterm : w i * w i ≤ ∑ j : Fin d, w j * w j :=
        Finset.single_le_sum (f := fun j => w j * w j)
          (fun j _ => mul_self_nonneg (w j)) (Finset.mem_univ i)
      linarith
    exact mul_self_eq_zero.mp (le_antisymm hle (mul_self_nonneg (w i)))
  · intro h
    rw [h, dotProduct_zero]

/-- **Proposition S4(1) kernel intersection**: For real symmetric positive-semidefinite matrices
`A` and `B`, `v ∈ ker(A + B) ↔ v ∈ ker A ∧ v ∈ ker B`. -/
theorem ker_add_posSemidef {d : ℕ} {A B : Matrix (Fin d) (Fin d) ℝ}
    (hA : A.PosSemidef) (hB : B.PosSemidef) (v : Fin d → ℝ) :
    (A + B) *ᵥ v = 0 ↔ A *ᵥ v = 0 ∧ B *ᵥ v = 0 := by
  constructor
  · intro hAB
    have hdot : v ⬝ᵥ A *ᵥ v + v ⬝ᵥ B *ᵥ v = 0 := by
      have h0 : v ⬝ᵥ (A + B) *ᵥ v = 0 := by rw [hAB, dotProduct_zero]
      rwa [add_mulVec, dotProduct_add] at h0
    have h1 : 0 ≤ v ⬝ᵥ A *ᵥ v := by simpa using hA.dotProduct_mulVec_nonneg v
    have h2 : 0 ≤ v ⬝ᵥ B *ᵥ v := by simpa using hB.dotProduct_mulVec_nonneg v
    have hA0 : v ⬝ᵥ A *ᵥ v = 0 := by linarith
    have hB0 : v ⬝ᵥ B *ᵥ v = 0 := by linarith
    exact ⟨(posSemidef_dotProduct_mulVec_eq_zero_iff hA v).mp hA0,
      (posSemidef_dotProduct_mulVec_eq_zero_iff hB v).mp hB0⟩
  · rintro ⟨hAv, hBv⟩
    rw [add_mulVec, hAv, hBv, add_zero]

/-- Any real square matrix with a nontrivial kernel has zero determinant. -/
theorem det_eq_zero_of_nontrivial_ker {d : ℕ} {I : Matrix (Fin d) (Fin d) ℝ}
    (hker : ∃ v : Fin d → ℝ, v ≠ 0 ∧ I *ᵥ v = 0) :
    I.det = 0 := by
  rcases hker with ⟨v, hv_ne, hv_zero⟩
  by_contra hdet
  have hunit : IsUnit I.det := isUnit_iff_ne_zero.mpr hdet
  have hv' : v = 0 := by
    calc
      v = (I⁻¹ * I) *ᵥ v := by rw [nonsing_inv_mul _ hunit, one_mulVec]
      _ = I⁻¹ *ᵥ (I *ᵥ v) := by rw [mulVec_mulVec]
      _ = I⁻¹ *ᵥ 0 := by rw [hv_zero]
      _ = 0 := mulVec_zero _
  exact hv_ne hv'

/-- Parag et al.'s Information Ratio `Ω(I, P) = √(det I / det(I + P))` (Eq. `eq:parag_omega`). -/
noncomputable def paragOmega {d : ℕ} (I P : Matrix (Fin d) (Fin d) ℝ) : ℝ :=
  Real.sqrt (I.det / (I + P).det)

/-- The sum of a positive-semidefinite matrix and a positive-definite matrix is
positive definite. -/
lemma posDef_add_of_posSemidef_posDef {d : ℕ} {I P : Matrix (Fin d) (Fin d) ℝ}
    (hI : I.PosSemidef) (hP : P.PosDef) :
    (I + P).PosDef := by
  refine Matrix.PosDef.of_dotProduct_mulVec_pos (hI.isHermitian.add hP.isHermitian) ?_
  intro x hx
  have h1 : 0 ≤ star x ⬝ᵥ I *ᵥ x := hI.dotProduct_mulVec_nonneg x
  have h2 : 0 < star x ⬝ᵥ P *ᵥ x := hP.dotProduct_mulVec_pos hx
  rw [add_mulVec, dotProduct_add]
  linarith

/-- **Proposition S4(3a) vanishing Information Ratio**: If `I` is PSD with a nontrivial kernel
and `P` is strictly PD, then `I + P` is PD with `det(I + P) > 0` and `Ω(I, P) = 0`. -/
theorem paragOmega_eq_zero_of_singular {d : ℕ} {I P : Matrix (Fin d) (Fin d) ℝ}
    (hI : I.PosSemidef) (hP : P.PosDef)
    (hker : ∃ v : Fin d → ℝ, v ≠ 0 ∧ I *ᵥ v = 0) :
    (I + P).PosDef ∧ 0 < (I + P).det ∧ paragOmega I P = 0 := by
  have hIP : (I + P).PosDef := posDef_add_of_posSemidef_posDef hI hP
  have hdet_pos : 0 < (I + P).det := hIP.det_pos
  have hI_det : I.det = 0 := det_eq_zero_of_nontrivial_ker hker
  refine ⟨hIP, hdet_pos, ?_⟩
  simp [paragOmega, hI_det]

/-- Helper connecting geometric transversality (`J` injective and `range J ∩ ker I = {0}`) to the
non-vanishing hypothesis of `transverse_posDef_and_omega_pos`. -/
lemma mulVec_comp_ne_zero_of_transverse {d k : ℕ}
    {I : Matrix (Fin d) (Fin d) ℝ} {J : Matrix (Fin d) (Fin k) ℝ}
    {T : Set (Fin d → ℝ)}
    (hker : ∀ v, I *ᵥ v = 0 ↔ v ∈ T)
    (hJ_inj : ∀ w, J *ᵥ w = 0 → w = 0)
    (htrans : ∀ w, J *ᵥ w ∈ T → J *ᵥ w = 0) :
    ∀ w : Fin k → ℝ, w ≠ 0 → I *ᵥ (J *ᵥ w) ≠ 0 := by
  intro w hw hzero
  have hmem : J *ᵥ w ∈ T := (hker (J *ᵥ w)).mp hzero
  exact hw (hJ_inj w (htrans w hmem))

/-- **Proposition S4(3b) identifiable transverse coordinates**: If `I` is PSD and `J` is transverse
to `ker I` (`∀ w ≠ 0, I *ᵥ (J *ᵥ w) ≠ 0`), then the transverse Fisher block `Jᵀ * I * J` is
strictly positive definite, and for any PD prior precision `P_z`, `Ω(Jᵀ * I * J, P_z) > 0`. -/
theorem transverse_posDef_and_omega_pos {d k : ℕ}
    {I : Matrix (Fin d) (Fin d) ℝ} {J : Matrix (Fin d) (Fin k) ℝ}
    (hI : I.PosSemidef)
    (htrans : ∀ w : Fin k → ℝ, w ≠ 0 → I *ᵥ (J *ᵥ w) ≠ 0) :
    (Jᵀ * I * J).PosDef ∧
      ∀ (P_z : Matrix (Fin k) (Fin k) ℝ), P_z.PosDef →
        0 < paragOmega (Jᵀ * I * J) P_z := by
  have hIz : (Jᵀ * I * J).PosDef := by
    have hHerm : (Jᵀ * I * J).IsHermitian := by
      have hI_sym : Iᵀ = I := hI.isHermitian
      change (Jᵀ * I * J)ᵀ = Jᵀ * I * J
      rw [transpose_mul, transpose_mul, transpose_transpose, hI_sym, Matrix.mul_assoc]
    refine Matrix.PosDef.of_dotProduct_mulVec_pos hHerm ?_
    intro w hw
    have hquad : star w ⬝ᵥ (Jᵀ * I * J) *ᵥ w = (J *ᵥ w) ⬝ᵥ I *ᵥ (J *ᵥ w) := by
      simp only [star_trivial]
      calc
        w ⬝ᵥ (Jᵀ * I * J) *ᵥ w
            = w ⬝ᵥ Jᵀ *ᵥ (I *ᵥ (J *ᵥ w)) := by
              rw [Matrix.mul_assoc, ← mulVec_mulVec, ← mulVec_mulVec]
        _ = (w ᵥ* Jᵀ) ⬝ᵥ (I *ᵥ (J *ᵥ w)) := by rw [dotProduct_mulVec]
        _ = (J *ᵥ w) ⬝ᵥ (I *ᵥ (J *ᵥ w)) := by rw [vecMul_transpose]
    rw [hquad]
    have hnn : 0 ≤ (J *ᵥ w) ⬝ᵥ I *ᵥ (J *ᵥ w) := by
      simpa using hI.dotProduct_mulVec_nonneg (J *ᵥ w)
    refine lt_of_le_of_ne hnn ?_
    intro heq
    have h0 : I *ᵥ (J *ᵥ w) = 0 :=
      (posSemidef_dotProduct_mulVec_eq_zero_iff hI (J *ᵥ w)).mp heq.symm
    exact htrans w hw h0
  refine ⟨hIz, ?_⟩
  intro P_z hPz
  have hdet1 : 0 < (Jᵀ * I * J).det := hIz.det_pos
  have hdet2 : 0 < (Jᵀ * I * J + P_z).det :=
    (posDef_add_of_posSemidef_posDef hIz.posSemidef hPz).det_pos
  exact Real.sqrt_pos.mpr (div_pos hdet1 hdet2)

end PropS4

/-! ### Part 2: Proposition S1 — Algebraic & Information-Theoretic Core -/

section PropS1

/-- Discrete Kullback–Leibler divergence `KL(P ‖ Q) = ∑ x, P x * log (P x / Q x)` on a finite type
(with the `0 * log 0 = 0` convention, automatic in Lean since `0 * _ = 0`). -/
noncomputable def klDiv {α : Type*} [Fintype α] (P Q : α → ℝ) : ℝ :=
  ∑ x : α, P x * Real.log (P x / Q x)

/-- Floor-mixture distribution `P_mix(x) = (1 - α_mix) P(x) + α_mix / |α|`. -/
noncomputable def floorMixture {α : Type*} [Fintype α] (P : α → ℝ) (α_mix : ℝ) (x : α) : ℝ :=
  (1 - α_mix) * P x + α_mix / (Fintype.card α : ℝ)

/-- **Proposition S1 floor-mixture KL bound**: For any PMF `P` on a nonempty finite type `α` and
`α_mix ∈ (0, 1)`, `KL(P ‖ P_mix) ≤ log (1 / (1 - α_mix))`. -/
theorem kl_floor_mixture_le {α : Type*} [Fintype α] (hcard : 1 ≤ Fintype.card α)
    {P : α → ℝ} (hP_nn : ∀ x, 0 ≤ P x) (hP_sum : ∑ x : α, P x = 1)
    {α_mix : ℝ} (hα_pos : 0 < α_mix) (hα_lt : α_mix < 1) :
    klDiv P (floorMixture P α_mix) ≤ Real.log (1 / (1 - α_mix)) := by
  have h1mα : 0 < 1 - α_mix := by linarith
  have hcard_pos : (0 : ℝ) < (Fintype.card α : ℝ) := by
    exact_mod_cast (Nat.pos_of_ne_zero (by omega))
  have hterm : ∀ x : α,
      P x * Real.log (P x / floorMixture P α_mix x) ≤ P x * Real.log (1 / (1 - α_mix)) := by
    intro x
    rcases (hP_nn x).eq_or_lt with hzero | hpos
    · rw [← hzero, zero_mul, zero_mul]
    · have hfloor_ge : (1 - α_mix) * P x ≤ floorMixture P α_mix x := by
        unfold floorMixture
        have : 0 ≤ α_mix / (Fintype.card α : ℝ) := div_nonneg hα_pos.le hcard_pos.le
        linarith
      have hfloor_pos : 0 < floorMixture P α_mix x :=
        lt_of_lt_of_le (mul_pos h1mα hpos) hfloor_ge
      have hratio_le : P x / floorMixture P α_mix x ≤ 1 / (1 - α_mix) := by
        rw [div_le_div_iff₀ hfloor_pos h1mα]
        linarith
      have hlog_le : Real.log (P x / floorMixture P α_mix x) ≤ Real.log (1 / (1 - α_mix)) :=
        Real.log_le_log (div_pos hpos hfloor_pos) hratio_le
      exact mul_le_mul_of_nonneg_left hlog_le hpos.le
  calc
    klDiv P (floorMixture P α_mix)
        = ∑ x : α, P x * Real.log (P x / floorMixture P α_mix x) := rfl
    _ ≤ ∑ x : α, P x * Real.log (1 / (1 - α_mix)) := Finset.sum_le_sum fun x _ => hterm x
    _ = (∑ x : α, P x) * Real.log (1 / (1 - α_mix)) := by rw [← Finset.sum_mul]
    _ = Real.log (1 / (1 - α_mix)) := by rw [hP_sum, one_mul]

/-- **Proposition S1 log-approximation transfer**: If `KL(P ‖ P_mix) ≤ eps / 2` and
`∀ x, |log (P_mix x) - log (Q x)| < eps / 2`, then `KL(P ‖ Q) < eps`. -/
theorem kl_le_of_log_approx {α : Type*} [Fintype α]
    {P P_mix Q : α → ℝ} (hP_nn : ∀ x, 0 ≤ P x) (hP_sum : ∑ x : α, P x = 1)
    (hPmix_pos : ∀ x, 0 < P_mix x) (hQ_pos : ∀ x, 0 < Q x)
    {eps : ℝ} (hkl : klDiv P P_mix ≤ eps / 2)
    (hlog : ∀ x, |Real.log (P_mix x) - Real.log (Q x)| < eps / 2) :
    klDiv P Q < eps := by
  have hdecomp : klDiv P Q =
      klDiv P P_mix + ∑ x : α, P x * (Real.log (P_mix x) - Real.log (Q x)) := by
    unfold klDiv
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun x _ => ?_
    rcases (hP_nn x).eq_or_lt with hzero | hpos
    · simp [← hzero]
    · rw [Real.log_div hpos.ne' (hQ_pos x).ne', Real.log_div hpos.ne' (hPmix_pos x).ne']
      ring
  have hex : ∃ x₀ : α, 0 < P x₀ := by
    by_contra hall
    push Not at hall
    have hzero : ∀ x : α, P x = 0 := fun x => le_antisymm (hall x) (hP_nn x)
    have hsum0 : ∑ x : α, P x = 0 := Finset.sum_eq_zero fun x _ => hzero x
    linarith
  rcases hex with ⟨x₀, hx₀⟩
  have hsum_lt : ∑ x : α, P x * (Real.log (P_mix x) - Real.log (Q x)) < eps / 2 := by
    have hlt : ∑ x : α, P x * (Real.log (P_mix x) - Real.log (Q x)) <
        ∑ x : α, P x * (eps / 2) := by
      refine Finset.sum_lt_sum ?_ ⟨x₀, Finset.mem_univ x₀, ?_⟩
      · intro x _
        exact mul_le_mul_of_nonneg_left (le_of_lt (lt_of_le_of_lt (le_abs_self _) (hlog x)))
          (hP_nn x)
      · exact mul_lt_mul_of_pos_left (lt_of_le_of_lt (le_abs_self _) (hlog x₀)) hx₀
    rwa [← Finset.sum_mul, hP_sum, one_mul] at hlt
  linarith

/-- Softmax probability `softmax ℓ a = exp (ℓ a) / ∑ j, exp (ℓ j)`. -/
noncomputable def softmax {α : Type*} [Fintype α] (ℓ : α → ℝ) (a : α) : ℝ :=
  Real.exp (ℓ a) / ∑ j : α, Real.exp (ℓ j)

/-- Helper: log-sum-exp is 1-Lipschitz in `L∞`. -/
lemma log_sum_exp_lipschitz {α : Type*} [Fintype α] [Nonempty α]
    (ℓ ℓ' : α → ℝ) {L : ℝ} (hL : ∀ j : α, |ℓ j - ℓ' j| ≤ L) :
    |Real.log (∑ j : α, Real.exp (ℓ j)) - Real.log (∑ j : α, Real.exp (ℓ' j))| ≤ L := by
  have hsum_pos : ∀ f : α → ℝ, 0 < ∑ j : α, Real.exp (f j) := fun f =>
    Finset.sum_pos (fun j _ => Real.exp_pos (f j)) Finset.univ_nonempty
  have hone_dir : ∀ (f g : α → ℝ), (∀ j, f j - g j ≤ L) →
      Real.log (∑ j : α, Real.exp (f j)) - Real.log (∑ j : α, Real.exp (g j)) ≤ L := by
    intro f g hfg
    have hle : ∑ j : α, Real.exp (f j) ≤ Real.exp L * ∑ j : α, Real.exp (g j) := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun j _ => ?_
      rw [← Real.exp_add]
      exact Real.exp_le_exp.mpr (by linarith [hfg j])
    have hlog := Real.log_le_log (hsum_pos f) hle
    rw [Real.log_mul (Real.exp_pos L).ne' (hsum_pos g).ne', Real.log_exp] at hlog
    linarith
  rw [abs_sub_le_iff]
  refine ⟨hone_dir ℓ ℓ' fun j => le_trans (le_abs_self _) (hL j),
    hone_dir ℓ' ℓ fun j => ?_⟩
  have := hL j
  rw [abs_sub_comm] at this
  exact le_trans (le_abs_self _) this

/-- **Proposition S1 log-softmax Lipschitz bound**:
`|log (softmax ℓ a) - log (softmax ℓ* a)| ≤ 2 * sup_j |ℓ j - ℓ* j|`. -/
theorem log_softmax_lipschitz {α : Type*} [Fintype α] [Nonempty α]
    (ℓ ℓ' : α → ℝ) (a : α) :
    |Real.log (softmax ℓ a) - Real.log (softmax ℓ' a)| ≤
      2 * Finset.univ.sup' Finset.univ_nonempty (fun j => |ℓ j - ℓ' j|) := by
  set L : ℝ := Finset.univ.sup' Finset.univ_nonempty (fun j => |ℓ j - ℓ' j|)
  have hL : ∀ j : α, |ℓ j - ℓ' j| ≤ L := fun j =>
    Finset.le_sup' (fun j => |ℓ j - ℓ' j|) (Finset.mem_univ j)
  have hsum_pos : ∀ f : α → ℝ, 0 < ∑ j : α, Real.exp (f j) := fun f =>
    Finset.sum_pos (fun j _ => Real.exp_pos (f j)) Finset.univ_nonempty
  have hlog_eq : ∀ f : α → ℝ,
      Real.log (softmax f a) = f a - Real.log (∑ j : α, Real.exp (f j)) := by
    intro f
    unfold softmax
    rw [Real.log_div (Real.exp_pos _).ne' (hsum_pos f).ne', Real.log_exp]
  rw [hlog_eq ℓ, hlog_eq ℓ']
  have h1 : |ℓ a - ℓ' a| ≤ L := hL a
  have h2 : |Real.log (∑ j : α, Real.exp (ℓ j)) - Real.log (∑ j : α, Real.exp (ℓ' j))| ≤ L :=
    log_sum_exp_lipschitz ℓ ℓ' hL
  have hrewrite :
      (ℓ a - Real.log (∑ j : α, Real.exp (ℓ j))) - (ℓ' a - Real.log (∑ j : α, Real.exp (ℓ' j))) =
      (ℓ a - ℓ' a) -
        (Real.log (∑ j : α, Real.exp (ℓ j)) - Real.log (∑ j : α, Real.exp (ℓ' j))) := by
    ring
  rw [hrewrite]
  calc
    |(ℓ a - ℓ' a) - (Real.log (∑ j : α, Real.exp (ℓ j)) - Real.log (∑ j : α, Real.exp (ℓ' j)))|
        ≤ |ℓ a - ℓ' a| +
          |Real.log (∑ j : α, Real.exp (ℓ j)) - Real.log (∑ j : α, Real.exp (ℓ' j))| :=
      abs_sub _ _
    _ ≤ L + L := add_le_add h1 h2
    _ = 2 * L := by ring

/-- Logistic sigmoid function `sigmoid ρ = 1 / (1 + exp (-ρ))`. -/
noncomputable def sigmoid (ρ : ℝ) : ℝ :=
  1 / (1 + Real.exp (-ρ))

/-- **Proposition S1 log-sigmoid Lipschitz bound**:
`|log (sigmoid ρ) - log (sigmoid ρ*)| ≤ |ρ - ρ*|`. -/
theorem log_sigmoid_lipschitz (ρ ρ' : ℝ) :
    |Real.log (sigmoid ρ) - Real.log (sigmoid ρ')| ≤ |ρ - ρ'| := by
  have hpos : ∀ x : ℝ, 0 < 1 + Real.exp x := fun x => by linarith [Real.exp_pos x]
  have hlog_sig : ∀ x : ℝ, Real.log (sigmoid x) = -Real.log (1 + Real.exp (-x)) := by
    intro x
    unfold sigmoid
    rw [one_div, Real.log_inv]
  have hsoftplus : ∀ x y : ℝ, x ≤ y →
      Real.log (1 + Real.exp y) - Real.log (1 + Real.exp x) ≤ y - x := by
    intro x y hxy
    have h1 : 1 ≤ Real.exp (y - x) := Real.one_le_exp (sub_nonneg.mpr hxy)
    have hle : 1 + Real.exp y ≤ Real.exp (y - x) * (1 + Real.exp x) := by
      have he : Real.exp (y - x) * Real.exp x = Real.exp y := by
        rw [← Real.exp_add, sub_add_cancel]
      nlinarith
    have hlog := Real.log_le_log (hpos y) hle
    rw [Real.log_mul (Real.exp_pos _).ne' (hpos x).ne', Real.log_exp] at hlog
    linarith
  have hmon : ∀ x y : ℝ, x ≤ y →
      Real.log (1 + Real.exp x) ≤ Real.log (1 + Real.exp y) := by
    intro x y hxy
    exact Real.log_le_log (hpos x) (by linarith [Real.exp_le_exp.mpr hxy])
  rw [hlog_sig ρ, hlog_sig ρ', show -Real.log (1 + Real.exp (-ρ)) - -Real.log (1 + Real.exp (-ρ')) =
    Real.log (1 + Real.exp (-ρ')) - Real.log (1 + Real.exp (-ρ)) by ring]
  rcases le_total (-ρ) (-ρ') with hle | hle
  · have hnn : 0 ≤ Real.log (1 + Real.exp (-ρ')) - Real.log (1 + Real.exp (-ρ)) :=
      sub_nonneg.mpr (hmon _ _ hle)
    rw [abs_of_nonneg hnn, abs_of_nonneg (by linarith)]
    linarith [hsoftplus (-ρ) (-ρ') hle]
  · have hnp : Real.log (1 + Real.exp (-ρ')) - Real.log (1 + Real.exp (-ρ)) ≤ 0 :=
      sub_nonpos.mpr (hmon _ _ hle)
    rw [abs_of_nonpos hnp, abs_of_nonpos (by linarith)]
    linarith [hsoftplus (-ρ') (-ρ) hle]

/-- Layer normalization standardization `(v_i - mean v) / √(var v + ε)`. -/
noncomputable def layerNorm {d : ℕ} (ε : ℝ) (v : Fin d → ℝ) (i : Fin d) : ℝ :=
  let μ : ℝ := (∑ j : Fin d, v j) / (d : ℝ)
  let σ2 : ℝ := (∑ j : Fin d, (v j - μ) ^ 2) / (d : ℝ)
  (v i - μ) / Real.sqrt (σ2 + ε)

/-- **Proposition S1 LayerNorm anchor injectivity**: On zero-mean vectors sharing a fixed positive
anchor coordinate `v k₀ = w k₀ = c₀ > 0`, `layerNorm ε` (for `ε > 0`) is strictly injective. -/
theorem layerNorm_anchor_injective {d : ℕ} {ε c₀ : ℝ} (hε : 0 < ε) (hc₀ : 0 < c₀)
    (k₀ : Fin d) {v w : Fin d → ℝ}
    (hv_mean : ∑ j : Fin d, v j = 0) (hw_mean : ∑ j : Fin d, w j = 0)
    (hv_anc : v k₀ = c₀) (hw_anc : w k₀ = c₀)
    (heq : layerNorm ε v = layerNorm ε w) :
    v = w := by
  set sv : ℝ := Real.sqrt ((∑ j : Fin d, v j ^ 2) / (d : ℝ) + ε)
  set sw : ℝ := Real.sqrt ((∑ j : Fin d, w j ^ 2) / (d : ℝ) + ε)
  have hvar_nn : ∀ u : Fin d → ℝ, 0 ≤ (∑ j : Fin d, u j ^ 2) / (d : ℝ) := fun u =>
    div_nonneg (Finset.sum_nonneg fun j _ => sq_nonneg (u j)) (Nat.cast_nonneg d)
  have hsv_pos : 0 < sv := Real.sqrt_pos.mpr (by linarith [hvar_nn v])
  have hsw_pos : 0 < sw := Real.sqrt_pos.mpr (by linarith [hvar_nn w])
  have hln_v : ∀ i, layerNorm ε v i = v i / sv := by
    intro i
    simp [layerNorm, hv_mean, sv]
  have hln_w : ∀ i, layerNorm ε w i = w i / sw := by
    intro i
    simp [layerNorm, hw_mean, sw]
  have hanc : c₀ / sv = c₀ / sw := by
    have hk := congr_fun heq k₀
    rwa [hln_v k₀, hln_w k₀, hv_anc, hw_anc] at hk
  have hs_eq : sv = sw := by
    have h1 : c₀ * sw = c₀ * sv := by
      have := (div_eq_div_iff hsv_pos.ne' hsw_pos.ne').mp hanc
      linarith
    exact (mul_left_cancel₀ hc₀.ne' h1).symm
  ext i
  have hi := congr_fun heq i
  rw [hln_v i, hln_w i, hs_eq] at hi
  exact (div_left_inj₀ hsw_pos.ne').mp hi

/-- The SiLU (Swish) activation function `SiLU(x) = x / (1 + exp (-x))`. -/
noncomputable def silu (x : ℝ) : ℝ :=
  x / (1 + Real.exp (-x))

/-- **Proposition S1 SiLU monotonicity**: `x ↦ x / (1 + exp (-x))` is strictly increasing on
`[0, ∞)`. -/
theorem silu_strictMonoOn_nonneg : StrictMonoOn silu (Set.Ici (0 : ℝ)) := by
  intro x hx y hy hxy
  unfold silu
  have hdx : 0 < 1 + Real.exp (-x) := by linarith [Real.exp_pos (-x)]
  have hdy : 0 < 1 + Real.exp (-y) := by linarith [Real.exp_pos (-y)]
  have hdlt : 1 + Real.exp (-y) < 1 + Real.exp (-x) := by
    linarith [Real.exp_lt_exp.mpr (neg_lt_neg hxy)]
  have h1 : x / (1 + Real.exp (-x)) ≤ x / (1 + Real.exp (-y)) := by
    rcases (Set.mem_Ici.mp hx).eq_or_lt with rfl | hxpos
    · simp
    · exact le_of_lt (div_lt_div_of_pos_left hxpos hdy hdlt)
  have h2 : x / (1 + Real.exp (-y)) < y / (1 + Real.exp (-y)) :=
    div_lt_div_of_pos_right hxy hdy
  exact lt_of_le_of_lt h1 h2

/-- Explicit balancing coordinates `(b₁, b₂)` for Proposition S1 (Block 1 FFN). -/
noncomputable def balancingCoords (S Q R : ℝ) : ℝ × ℝ :=
  let D := 2 * (R ^ 2 - Q) - S ^ 2
  ((-S + Real.sqrt D) / 2, (-S - Real.sqrt D) / 2)

/-- **Proposition S1 balancing coordinates**: Whenever `2 * (R^2 - Q) ≥ S^2`, the explicit pair
`(b₁, b₂) = balancingCoords S Q R` satisfies `b₁ + b₂ + S = 0` and `b₁^2 + b₂^2 + Q = R^2`. -/
theorem balancing_coords_exist (S Q R : ℝ) (hR : 0 < R) (hcond : S ^ 2 ≤ 2 * (R ^ 2 - Q)) :
    let (b₁, b₂) := balancingCoords S Q R
    b₁ + b₂ + S = 0 ∧ b₁ ^ 2 + b₂ ^ 2 + Q = R ^ 2 := by
  have _ := hR
  dsimp only [balancingCoords]
  have hD : 0 ≤ 2 * (R ^ 2 - Q) - S ^ 2 := by linarith
  have hsq : Real.sqrt (2 * (R ^ 2 - Q) - S ^ 2) ^ 2 = 2 * (R ^ 2 - Q) - S ^ 2 :=
    Real.sq_sqrt hD
  constructor
  · ring
  · nlinarith [hsq]

/-- Prefix gathering encoding `z_{i-1} ∈ ℝ^{2(m-1)}` from Proposition S1 (`main.tex:1072`):
at slot `2 * t` (for `t < i`) stores `a t / (i * m)`, at slot `2 * t + 1` stores `e t / i`,
and `0` for `t ≥ i`. -/
noncomputable def prefixEncoding (m i : ℕ) (a : ℕ → ℕ) (e : ℕ → ℤ) :
    Fin (2 * (m - 1)) → ℝ :=
  fun k =>
    let t := k.val / 2
    if t < i then
      if k.val % 2 = 0 then (a t : ℝ) / ((i : ℝ) * (m : ℝ))
      else (e t : ℝ) / (i : ℝ)
    else 0

/-- **Proposition S1 prefix encoding separation**: Any two distinct prefixes
`(i, a, e) ≠ (i', a', e')` with `1 ≤ i, i' ≤ m - 1` and `e t, e' t ∈ {-1, +1}` have `L∞`
separation (and hence `L2` separation) at least `1 / (m * (m - 1))`. -/
theorem prefix_encoding_separation {m i i' : ℕ}
    {a a' : ℕ → ℕ} {e e' : ℕ → ℤ}
    (hi1 : 1 ≤ i) (hi2 : i ≤ m - 1)
    (hi'1 : 1 ≤ i') (hi'2 : i' ≤ m - 1)
    (he : ∀ t < i, e t = -1 ∨ e t = 1)
    (he' : ∀ t < i', e' t = -1 ∨ e' t = 1)
    (hne : i ≠ i' ∨ ∃ t < i, a t ≠ a' t ∨ e t ≠ e' t) :
    (∃ k : Fin (2 * (m - 1)),
      1 / ((m : ℝ) * ((m - 1 : ℕ) : ℝ)) ≤
        |prefixEncoding m i a e k - prefixEncoding m i' a' e' k|) ∧
    1 / ((m : ℝ) * ((m - 1 : ℕ) : ℝ)) ≤
      Real.sqrt (∑ k : Fin (2 * (m - 1)),
        (prefixEncoding m i a e k - prefixEncoding m i' a' e' k) ^ 2) := by
  have hm_ge2 : 2 ≤ m := by omega
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (by omega : 0 < m)
  have hm1_pos : (0 : ℝ) < ((m - 1 : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < m - 1)
  have hm_ge1 : (1 : ℝ) ≤ (m : ℝ) := by exact_mod_cast (by omega : 1 ≤ m)
  have hprod_pos : (0 : ℝ) < (m : ℝ) * ((m - 1 : ℕ) : ℝ) := mul_pos hm_pos hm1_pos
  have hLinf : ∃ k : Fin (2 * (m - 1)),
      1 / ((m : ℝ) * ((m - 1 : ℕ) : ℝ)) ≤
        |prefixEncoding m i a e k - prefixEncoding m i' a' e' k| := by
    by_cases hii' : i = i'
    · subst hii'
      rcases hne with hcontra | ⟨t, ht, hdiff⟩
      · exact absurd rfl hcontra
      · have hi_pos : (0 : ℝ) < (i : ℝ) := by exact_mod_cast (by omega : 0 < i)
        have hi_le : (i : ℝ) ≤ ((m - 1 : ℕ) : ℝ) := by exact_mod_cast hi2
        rcases hdiff with ha | hed
        · refine ⟨⟨2 * t, by omega⟩, ?_⟩
          have hdiv : (2 * t) / 2 = t := by omega
          have hmod : (2 * t) % 2 = 0 := by omega
          simp only [prefixEncoding, hdiv, hmod, ht, ↓reduceIte]
          rw [← sub_div, abs_div, abs_of_pos (mul_pos hi_pos hm_pos)]
          have habs_ge : (1 : ℝ) ≤ |(a t : ℝ) - (a' t : ℝ)| := by
            rcases Nat.lt_or_gt_of_ne ha with hlt | hgt
            · have hle : (a t : ℝ) + 1 ≤ (a' t : ℝ) := by exact_mod_cast hlt
              rw [abs_of_neg (by linarith)]
              linarith
            · have hle : (a' t : ℝ) + 1 ≤ (a t : ℝ) := by exact_mod_cast hgt
              rw [abs_of_pos (by linarith)]
              linarith
          have him_le : (i : ℝ) * (m : ℝ) ≤ (m : ℝ) * ((m - 1 : ℕ) : ℝ) := by
            nlinarith
          calc
            1 / ((m : ℝ) * ((m - 1 : ℕ) : ℝ))
                ≤ 1 / ((i : ℝ) * (m : ℝ)) :=
              one_div_le_one_div_of_le (mul_pos hi_pos hm_pos) him_le
            _ ≤ |(a t : ℝ) - (a' t : ℝ)| / ((i : ℝ) * (m : ℝ)) :=
              div_le_div_of_nonneg_right habs_ge (mul_pos hi_pos hm_pos).le
        · refine ⟨⟨2 * t + 1, by omega⟩, ?_⟩
          have hdiv : (2 * t + 1) / 2 = t := by omega
          have hmod : (2 * t + 1) % 2 = 1 := by omega
          simp only [prefixEncoding, hdiv, hmod, ht, ↓reduceIte, one_ne_zero]
          rw [← sub_div, abs_div, abs_of_pos hi_pos]
          have habs_ge : (1 : ℝ) ≤ |(e t : ℝ) - (e' t : ℝ)| := by
            rcases he t ht with h1 | h1 <;> rcases he' t ht with h2 | h2
            · exact absurd (h1.trans h2.symm) hed
            · rw [h1, h2]; norm_num
            · rw [h1, h2]; norm_num
            · exact absurd (h1.trans h2.symm) hed
          have hi_le_prod : (i : ℝ) ≤ (m : ℝ) * ((m - 1 : ℕ) : ℝ) := by nlinarith
          calc
            1 / ((m : ℝ) * ((m - 1 : ℕ) : ℝ))
                ≤ 1 / (i : ℝ) := one_div_le_one_div_of_le hi_pos hi_le_prod
            _ ≤ |(e t : ℝ) - (e' t : ℝ)| / (i : ℝ) :=
              div_le_div_of_nonneg_right habs_ge hi_pos.le
    · rcases Nat.lt_or_gt_of_ne hii' with hlt | hgt
      · refine ⟨⟨2 * i + 1, by omega⟩, ?_⟩
        have hdiv : (2 * i + 1) / 2 = i := by omega
        have hmod : (2 * i + 1) % 2 = 1 := by omega
        have hi'_pos : (0 : ℝ) < (i' : ℝ) := by exact_mod_cast (by omega : 0 < i')
        have hi'_le : (i' : ℝ) ≤ ((m - 1 : ℕ) : ℝ) := by exact_mod_cast hi'2
        simp only [prefixEncoding, hdiv, hmod, lt_irrefl, hlt, ↓reduceIte, one_ne_zero, zero_sub,
          abs_neg, abs_div, abs_of_pos hi'_pos]
        have habs1 : |(e' i : ℝ)| = 1 := by
          rcases he' i hlt with h | h <;> simp [h]
        rw [habs1]
        have hi'_le_prod : (i' : ℝ) ≤ (m : ℝ) * ((m - 1 : ℕ) : ℝ) := by nlinarith
        exact one_div_le_one_div_of_le hi'_pos hi'_le_prod
      · refine ⟨⟨2 * i' + 1, by omega⟩, ?_⟩
        have hdiv : (2 * i' + 1) / 2 = i' := by omega
        have hmod : (2 * i' + 1) % 2 = 1 := by omega
        have hi_pos : (0 : ℝ) < (i : ℝ) := by exact_mod_cast (by omega : 0 < i)
        have hi_le : (i : ℝ) ≤ ((m - 1 : ℕ) : ℝ) := by exact_mod_cast hi2
        simp only [prefixEncoding, hdiv, hmod, lt_irrefl, hgt, ↓reduceIte, one_ne_zero, sub_zero,
          abs_div, abs_of_pos hi_pos]
        have habs1 : |(e i' : ℝ)| = 1 := by
          rcases he i' hgt with h | h <;> simp [h]
        rw [habs1]
        have hi_le_prod : (i : ℝ) ≤ (m : ℝ) * ((m - 1 : ℕ) : ℝ) := by nlinarith
        exact one_div_le_one_div_of_le hi_pos hi_le_prod
  refine ⟨hLinf, ?_⟩
  rcases hLinf with ⟨k₀, hk₀⟩
  have hsingle : (prefixEncoding m i a e k₀ - prefixEncoding m i' a' e' k₀) ^ 2 ≤
      ∑ k : Fin (2 * (m - 1)), (prefixEncoding m i a e k - prefixEncoding m i' a' e' k) ^ 2 :=
    Finset.single_le_sum
      (f := fun k => (prefixEncoding m i a e k - prefixEncoding m i' a' e' k) ^ 2)
      (fun k _ => sq_nonneg _) (Finset.mem_univ k₀)
  calc
    1 / ((m : ℝ) * ((m - 1 : ℕ) : ℝ))
        ≤ |prefixEncoding m i a e k₀ - prefixEncoding m i' a' e' k₀| := hk₀
    _ = Real.sqrt ((prefixEncoding m i a e k₀ - prefixEncoding m i' a' e' k₀) ^ 2) :=
      (Real.sqrt_sq_eq_abs _).symm
    _ ≤ Real.sqrt (∑ k : Fin (2 * (m - 1)),
          (prefixEncoding m i a e k - prefixEncoding m i' a' e' k) ^ 2) :=
      Real.sqrt_le_sqrt hsingle

end PropS1

end TimetreeLM
