import TimetreeLM.EventBijection
import TimetreeLM.CongruenceFisher
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.InnerProductSpace.Projection.Submodule
import Mathlib.Analysis.Normed.Module.HahnBanach
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Series
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Analysis.Convex.SpecificFunctions.Basic

/-!
# Fixed-$d_{\mathrm{key}}$ Rank Obstruction and Retroactive Subtree Bottleneck (Proposition S2)

This file formalizes Proposition S2 (`prop:rank_obstruction`) from the paper:

1. **Part (1) — Rank bound**: For any query matrix `Q : Matrix (Fin r) (Fin d_key) ℝ` and key matrix
   `K : Matrix (Fin c) (Fin d_key) ℝ`, the bilinear logit residual matrix `Q * Kᵀ` (and its scaled
   version `(1 / √d_key) • (Q * Kᵀ)`) has rank at most `d_key`.
2. **Part (2a) — Feasibility of the `4 * K_par`-step isochronous construction**: For any
   `K_par ≥ 1`, `n ≥ 4 * K_par + 2`, `z : Fin K_par → Bool`, and choice `u_step : Fin K_par`,
   we construct a valid `EventSeq .iso n` whose prefix up to `r_0 = 2 * K_par - 1` is the
   deterministic complete-binary prefix `a_t = (t - 1) / 2` (independent of `z`), leaves
   `j_0 = K_par - 1` at `openLineages = 1` and each `j_u = K_par + u` at `openLineages = 2`,
   splits each `j_u` at step `r_0 + 1 + u` creating `c_u = 2 * K_par + u`, then branches `c_u`
   when `z u = true` or the newest open reservoir node when `z u = false`, leaving every `j_u` at
   `openLineages = 1` at step `i = 4 * K_par ≤ n - 2`.
3. **Part (2b) — Renormalization & global KL duality (`eq:iproj_dual`)**: Exact KL renormalization
   onto support `S` and global I-projection duality identity for `softmax(b + v)` with
   `v ∈ W ⊕ span(1)` and `w - p* ∈ W⊥`.
4. **Part (2c) — Odd perturbation & entropy Taylor lower bound (`eq:entropy_taylor`)**: Exact
   cancellation of `𝔼_z [⟨δ(z), b⟩]` for odd `δ`, entropy lower bound
   `H(p* + δ) - H(p*) ≥ -⟨log p*, δ⟩ - ∑ δ_u^2 / p*_u`, and specialization to the Boltzmann target
   `p*_u(z) = exp(β z_u) / ∑_v exp(β z_v)`.
5. **Part (2d) — Explicit `1 / 24` global KL lower bound (`eq:rank_kl_lower`)**: Exact Rademacher
   2nd and 4th moments for orthogonal projection `P`, Hölder and Cauchy–Schwarz lower bounds,
   Hoeffding maximal inequality `𝔼[max_u |(P ξ)_u|] ≤ √(2 log (2 K))`, and the explicit `1 / 24`
   global KL lower bound.
6. **Part (2e) — Scale-free constant `κ(β) > 0` for `K_par ≥ 4 (d_key + 1)`**: Hahn–Banach / LP
   duality on `(ℝ^K, ‖·‖_1)`, zero-coordinate perturbation via `1 ∈ W ⊕ span(1)`, Cover's
   hyperplane sign-counting theorem, Hamming-ball counting for `K ≥ 44` plus the `8 ≤ K < 44`
   fallback, yielding `κ(β) > 0` independent of `K_par` and `d_key`.
-/

namespace TimetreeLM

open scoped BigOperators RealInnerProductSpace Matrix

/-! ### Part (1): Bilinear Logit Residual Rank Bound -/

/-- **Proposition S2(1)** (unscaled): The bilinear logit matrix `Q * Kᵀ` has rank at most
`d_key`. -/
theorem bilinear_logit_rank_le {r c d_key : ℕ}
    (Q : Matrix (Fin r) (Fin d_key) ℝ) (K : Matrix (Fin c) (Fin d_key) ℝ) :
    (Q * Kᵀ).rank ≤ d_key :=
  (Matrix.rank_mul_le_left Q Kᵀ).trans (Matrix.rank_le_width Q)

/-- **Proposition S2(1)** (scaled): The scaled bilinear logit residual matrix
`(1 / √d_key) • (Q * Kᵀ)` has rank at most `d_key`. -/
theorem scaled_bilinear_logit_rank_le {r c d_key : ℕ}
    (Q : Matrix (Fin r) (Fin d_key) ℝ) (K : Matrix (Fin c) (Fin d_key) ℝ) :
    ((1 / Real.sqrt (d_key : ℝ)) • (Q * Kᵀ)).rank ≤ d_key := by
  rw [← Matrix.smul_mul]
  exact (Matrix.rank_mul_le_left _ Kᵀ).trans (Matrix.rank_le_width _)

/-- **Proposition S2(1)** (entrywise form): The matrix `(q_iᵀ k_j / √d_key)` has rank at most
`d_key`. -/
theorem scaled_bilinear_logit_matrix_rank_le {r c d_key : ℕ}
    (Q : Matrix (Fin r) (Fin d_key) ℝ) (K : Matrix (Fin c) (Fin d_key) ℝ) :
    (Matrix.of fun i : Fin r => fun j : Fin c =>
      (∑ k : Fin d_key, Q i k * K j k) / Real.sqrt (d_key : ℝ)).rank ≤ d_key := by
  have h : (Matrix.of fun i : Fin r => fun j : Fin c =>
      (∑ k : Fin d_key, Q i k * K j k) / Real.sqrt (d_key : ℝ)) =
      (1 / Real.sqrt (d_key : ℝ)) • (Q * Kᵀ) := by
    ext i j
    simp [Matrix.mul_apply, Matrix.transpose_apply, div_eq_inv_mul]
  rw [h]
  exact scaled_bilinear_logit_rank_le Q K

/-! ### Part (2a): Feasibility of the `4 * K_par`-Step Isochronous Construction -/

/-- Deterministic complete-binary prefix length `r_0 = 2 * K_par - 1`. -/
def prefixEnd (K_par : ℕ) : ℕ := 2 * K_par - 1

/-- Reservoir root `j_0 = K_par - 1`. -/
def reservoirRoot (K_par : ℕ) : ℕ := K_par - 1

/-- The `u`-th target parent `j_u = K_par + u` (`0 ≤ u < K_par`, corresponding to
`K_par - 1 + (u + 1)` in 1-based indexing). -/
def targetParent (K_par : ℕ) (u : Fin K_par) : ℕ := K_par + u.val

/-- The first child `c_u = 2 * K_par + u` (`0 ≤ u < K_par`, corresponding to `r_0 + (u + 1)`). -/
def firstChild (K_par : ℕ) (u : Fin K_par) : ℕ := 2 * K_par + u.val

/-- The newest open node in the reservoir subtree rooted at `j_0 = K_par - 1` immediately before
Phase-3 offset `k` (`0 ≤ k ≤ K_par`). Before any `z v = false`, this is `j_0`; after a step
`3 * K_par + v` with `z v = false`, the newly created node `3 * K_par + v` becomes the newest open
reservoir node. -/
def newestReservoirNode (K_par : ℕ) (z : Fin K_par → Bool) : ℕ → ℕ
  | 0 => K_par - 1
  | k + 1 =>
      if h : k < K_par then
        if z ⟨k, h⟩ = false then 3 * K_par + k else newestReservoirNode K_par z k
      else newestReservoirNode K_par z k

lemma newestReservoirNode_bounds {K_par : ℕ} (z : Fin K_par → Bool) :
    ∀ k ≤ K_par,
      newestReservoirNode K_par z k = K_par - 1 ∨
      (3 * K_par ≤ newestReservoirNode K_par z k ∧
        newestReservoirNode K_par z k < 3 * K_par + k) := by
  intro k
  induction k with
  | zero =>
      intro _
      left; rfl
  | succ k ih =>
      intro hk
      have hlt : k < K_par := by omega
      simp only [newestReservoirNode, hlt, ↓reduceDIte]
      split_ifs
      · right; omega
      · rcases ih (by omega) with h0 | ⟨h1, h2⟩
        · left; exact h0
        · right; omega

lemma newestReservoirNode_lt {K_par : ℕ} (hK : 1 ≤ K_par) (z : Fin K_par → Bool)
    {k : ℕ} (hk : k ≤ K_par) : newestReservoirNode K_par z k < 3 * K_par + k := by
  rcases newestReservoirNode_bounds z k hk with h0 | ⟨_, h2⟩ <;> omega

/-- Parent sequence `a_t` for the `4 * K_par`-step isochronous rank-obstruction construction. -/
def obstructionParent (K_par n : ℕ) (z : Fin K_par → Bool) (u_step : Fin K_par) (t : ℕ) : ℕ :=
  if 1 ≤ t ∧ t < size .iso n then
    if t ≤ 2 * K_par - 1 then
      (t - 1) / 2
    else if t < 3 * K_par then
      t - K_par
    else if h : t < 4 * K_par then
      if z ⟨t - 3 * K_par, by omega⟩ = true then
        t - K_par
      else
        newestReservoirNode K_par z (t - 3 * K_par)
    else if t = 4 * K_par then
      targetParent K_par u_step
    else
      t - 1
  else 0

/-- Diagonal increment sequence `e_t = 1` for `1 ≤ t < size .iso n` (isochronous regime). -/
def obstructionDiag (n : ℕ) (t : ℕ) : ℤ :=
  if 1 ≤ t ∧ t < size .iso n then 1 else 0

/-- Exact open-lineage formula during Phase 1 (`0 ≤ m ≤ 2 * K_par - 1`). -/
private lemma obstruction_openLineages_phase1 {K_par n : ℕ} (hK : 1 ≤ K_par)
    (hn : 4 * K_par + 2 ≤ n) (z : Fin K_par → Bool) (u_step : Fin K_par) :
    ∀ m ≤ 2 * K_par - 1, ∀ j,
      openLineages (obstructionParent K_par n z u_step) (obstructionDiag n) m j =
        if m < j then 0
        else if 2 * j + 2 ≤ m then 0
        else if 2 * j + 1 = m then 1
        else 2 := by
  intro m
  induction m with
  | zero =>
      intro _ j
      cases j <;> simp [openLineages]
  | succ m ih =>
      intro hm j
      have hm_lt : m + 1 < size .iso n := by simp [size]; omega
      have ha : obstructionParent K_par n z u_step (m + 1) = m / 2 := by
        unfold obstructionParent
        have h1 : 1 ≤ m + 1 ∧ m + 1 < size .iso n := ⟨by omega, hm_lt⟩
        have h2 : m + 1 ≤ 2 * K_par - 1 := hm
        simp [h1, h2]
      have he : obstructionDiag n (m + 1) = 1 := by
        unfold obstructionDiag
        have h1 : 1 ≤ m + 1 ∧ m + 1 < size .iso n := ⟨by omega, hm_lt⟩
        simp [h1]
      simp only [openLineages, ha, he]
      by_cases hj : j ≤ m
      · simp only [hj, ↓reduceIte, ih (by omega) j]
        split_ifs <;> omega
      · simp only [hj, ↓reduceIte]
        split_ifs <;> omega

/-- Exact open-lineage formula during Phase 2 (`m = 2 * K_par - 1 + k`, `0 ≤ k ≤ K_par`). -/
private lemma obstruction_openLineages_phase2 {K_par n : ℕ} (hK : 1 ≤ K_par)
    (hn : 4 * K_par + 2 ≤ n) (z : Fin K_par → Bool) (u_step : Fin K_par) :
    ∀ k ≤ K_par, ∀ j,
      openLineages (obstructionParent K_par n z u_step) (obstructionDiag n)
        (2 * K_par - 1 + k) j =
        if j < K_par - 1 then 0
        else if j = K_par - 1 then 1
        else if j < K_par + k then 1
        else if j ≤ 2 * K_par - 1 + k then 2
        else 0 := by
  intro k
  induction k with
  | zero =>
      intro _ j
      simp only [Nat.add_zero]
      rw [obstruction_openLineages_phase1 hK hn z u_step (2 * K_par - 1) le_rfl j]
      split_ifs <;> omega
  | succ k ih =>
      intro hk j
      have hstep_eq : 2 * K_par - 1 + (k + 1) = (2 * K_par - 1 + k) + 1 := by omega
      have hm_lt : (2 * K_par - 1 + k) + 1 < size .iso n := by simp [size]; omega
      have ha : obstructionParent K_par n z u_step ((2 * K_par - 1 + k) + 1) = K_par + k := by
        unfold obstructionParent
        have h1 : 1 ≤ (2 * K_par - 1 + k) + 1 := by omega
        have h2 : ¬((2 * K_par - 1 + k) + 1 ≤ 2 * K_par - 1) := by omega
        have h3 : (2 * K_par - 1 + k) + 1 < 3 * K_par := by omega
        simp only [h1, hm_lt, h2, h3, and_self, ↓reduceIte]
        omega
      have he : obstructionDiag n ((2 * K_par - 1 + k) + 1) = 1 := by
        unfold obstructionDiag
        have h1 : 1 ≤ (2 * K_par - 1 + k) + 1 ∧ (2 * K_par - 1 + k) + 1 < size .iso n :=
          ⟨by omega, hm_lt⟩
        simp [h1]
      rw [hstep_eq]
      simp only [openLineages, ha, he]
      by_cases hj : j ≤ 2 * K_par - 1 + k
      · simp only [hj, ↓reduceIte, ih (by omega) j]
        split_ifs <;> omega
      · simp only [hj, ↓reduceIte]
        split_ifs <;> omega

/-- Key invariant during Phase 3 (`m = 3 * K_par - 1 + k`, `0 ≤ k ≤ K_par`):
- every `j_u = K_par + u` still has `openLineages = 1`,
- every untouched `c_u = 2 * K_par + u` (`k ≤ u < K_par`) still has `openLineages = 2`,
- the newest open reservoir node `newestReservoirNode K_par z k` has `openLineages ≥ 1`
  (specifically `1` if it is `j_0`, and `2` if it is a reservoir node created in Phase 3). -/
private lemma obstruction_phase3_invariant {K_par n : ℕ} (hK : 1 ≤ K_par)
    (hn : 4 * K_par + 2 ≤ n) (z : Fin K_par → Bool) (u_step : Fin K_par) :
    ∀ k ≤ K_par,
      (∀ u : Fin K_par,
        openLineages (obstructionParent K_par n z u_step) (obstructionDiag n)
          (3 * K_par - 1 + k) (targetParent K_par u) = 1) ∧
      (∀ u : Fin K_par, k ≤ u.val →
        openLineages (obstructionParent K_par n z u_step) (obstructionDiag n)
          (3 * K_par - 1 + k) (firstChild K_par u) = 2) ∧
      1 ≤ openLineages (obstructionParent K_par n z u_step) (obstructionDiag n)
        (3 * K_par - 1 + k) (newestReservoirNode K_par z k) := by
  intro k
  induction k with
  | zero =>
      intro _
      have heq : 3 * K_par - 1 + 0 = 2 * K_par - 1 + K_par := by omega
      rw [heq]
      refine ⟨?_, ?_, ?_⟩
      · intro u
        rw [obstruction_openLineages_phase2 hK hn z u_step K_par le_rfl (targetParent K_par u)]
        unfold targetParent
        split_ifs <;> omega
      · intro u _
        rw [obstruction_openLineages_phase2 hK hn z u_step K_par le_rfl (firstChild K_par u)]
        unfold firstChild
        split_ifs <;> omega
      · rw [obstruction_openLineages_phase2 hK hn z u_step K_par le_rfl
          (newestReservoirNode K_par z 0)]
        simp only [newestReservoirNode]
        split_ifs <;> omega
  | succ k ih =>
      intro hk
      have ⟨ih_target, ih_child, ih_res⟩ := ih (by omega)
      have hstep_eq : 3 * K_par - 1 + (k + 1) = (3 * K_par - 1 + k) + 1 := by omega
      have hidx_eq : (3 * K_par - 1 + k) + 1 = 3 * K_par + k := by omega
      have hm_lt : (3 * K_par - 1 + k) + 1 < size .iso n := by simp [size]; omega
      have hk_lt : k < K_par := by omega
      have he : obstructionDiag n ((3 * K_par - 1 + k) + 1) = 1 := by
        unfold obstructionDiag
        have h1 : 1 ≤ (3 * K_par - 1 + k) + 1 ∧ (3 * K_par - 1 + k) + 1 < size .iso n :=
          ⟨by omega, hm_lt⟩
        simp [h1]
      have ha : obstructionParent K_par n z u_step ((3 * K_par - 1 + k) + 1) =
          if z ⟨k, hk_lt⟩ = true then 2 * K_par + k else newestReservoirNode K_par z k := by
        unfold obstructionParent
        have h1 : 1 ≤ (3 * K_par - 1 + k) + 1 := by omega
        have h2 : ¬((3 * K_par - 1 + k) + 1 ≤ 2 * K_par - 1) := by omega
        have h3 : ¬((3 * K_par - 1 + k) + 1 < 3 * K_par) := by omega
        have h4 : (3 * K_par - 1 + k) + 1 < 4 * K_par := by omega
        simp only [h1, hm_lt, h2, h3, h4, and_self, ↓reduceIte, ↓reduceDIte]
        have hsub : (3 * K_par - 1 + k) + 1 - 3 * K_par = k := by omega
        have hsub2 : (3 * K_par - 1 + k) + 1 - K_par = 2 * K_par + k := by omega
        simp only [hsub, hsub2]
      have hres_ne_target : ∀ u : Fin K_par,
          newestReservoirNode K_par z k ≠ targetParent K_par u := by
        intro u
        unfold targetParent
        rcases newestReservoirNode_bounds z k (by omega) with h0 | ⟨h1, _⟩ <;> omega
      have hres_ne_child : ∀ u : Fin K_par,
          newestReservoirNode K_par z k ≠ firstChild K_par u := by
        intro u
        unfold firstChild
        rcases newestReservoirNode_bounds z k (by omega) with h0 | ⟨h1, _⟩ <;> omega
      rw [hstep_eq]
      refine ⟨?_, ?_, ?_⟩
      · intro u
        have hle : targetParent K_par u ≤ 3 * K_par - 1 + k := by unfold targetParent; omega
        simp only [openLineages, hle, ↓reduceIte, ha]
        rw [ih_target u]
        have hne1 : targetParent K_par u ≠ 2 * K_par + k := by unfold targetParent; omega
        have hne2 : targetParent K_par u ≠ newestReservoirNode K_par z k :=
          (hres_ne_target u).symm
        split_ifs <;> omega
      · intro u hu
        have hle : firstChild K_par u ≤ 3 * K_par - 1 + k := by unfold firstChild; omega
        simp only [openLineages, hle, ↓reduceIte, ha]
        rw [ih_child u (by omega)]
        have hne1 : firstChild K_par u ≠ 2 * K_par + k := by unfold firstChild; omega
        have hne2 : firstChild K_par u ≠ newestReservoirNode K_par z k :=
          (hres_ne_child u).symm
        split_ifs <;> omega
      · simp only [newestReservoirNode, hk_lt, ↓reduceDIte]
        by_cases hz : z ⟨k, hk_lt⟩ = false
        · simp only [hz, ↓reduceIte, openLineages, he]
          have hnotle : ¬(3 * K_par + k ≤ 3 * K_par - 1 + k) := by omega
          rw [ite_eq_right_iff.mpr (fun h => absurd h hnotle),
            ite_eq_left_iff.mpr (fun h => absurd hidx_eq.symm h)]
          omega
        · rw [ite_eq_right_iff.mpr (fun h => absurd h hz)]
          have hz_true : z ⟨k, hk_lt⟩ = true := by cases hzv : z ⟨k, hk_lt⟩ <;> simp_all
          have hres_lt : newestReservoirNode K_par z k ≤ 3 * K_par - 1 + k := by
            have := newestReservoirNode_lt hK z (k := k) (by omega)
            omega
          simp only [openLineages, ha, hz_true, ↓reduceIte]
          rw [ite_eq_left_iff.mpr (fun h => absurd hres_lt h)]
          have hne : newestReservoirNode K_par z k ≠ 2 * K_par + k := by
            rcases newestReservoirNode_bounds z k (by omega) with h0 | ⟨h1, _⟩ <;> omega
          rw [ite_eq_right_iff.mpr (fun h => absurd h hne)]
          omega

/-- **Proposition S2(2a)**: Valid isochronous event sequence `EventSeq .iso n` for any `K_par ≥ 1`,
`n ≥ 4 * K_par + 2`, `z : Fin K_par → Bool`, and step-`4 * K_par` parent choice
`u_step : Fin K_par`. -/
def obstructionEventSeq (K_par n : ℕ) (hK : 1 ≤ K_par) (hn : 4 * K_par + 2 ≤ n)
    (z : Fin K_par → Bool) (u_step : Fin K_par) : EventSeq .iso n where
  a := obstructionParent K_par n z u_step
  e := obstructionDiag n
  valid_a := by
    intro i hi1 hi2
    have hbounds : 1 ≤ i ∧ i < size .iso n := ⟨hi1, hi2⟩
    by_cases h1 : i ≤ 2 * K_par - 1
    · have ha : obstructionParent K_par n z u_step i = (i - 1) / 2 := by
        unfold obstructionParent; simp [hbounds, h1]
      rw [ha]
      refine ⟨by omega, ?_⟩
      rw [obstruction_openLineages_phase1 hK hn z u_step (i - 1) (by omega) ((i - 1) / 2)]
      split_ifs <;> omega
    · by_cases h2 : i < 3 * K_par
      · have ha : obstructionParent K_par n z u_step i = i - K_par := by
          unfold obstructionParent; simp [hbounds, h1, h2]
        rw [ha]
        refine ⟨by omega, ?_⟩
        have heq : i - 1 = 2 * K_par - 1 + (i - 2 * K_par) := by omega
        rw [heq, obstruction_openLineages_phase2 hK hn z u_step (i - 2 * K_par) (by omega)]
        split_ifs <;> omega
      · by_cases h3 : i < 4 * K_par
        · have hk_lt : i - 3 * K_par < K_par := by omega
          have ha : obstructionParent K_par n z u_step i =
              if z ⟨i - 3 * K_par, hk_lt⟩ = true then i - K_par
              else newestReservoirNode K_par z (i - 3 * K_par) := by
            unfold obstructionParent; simp [hbounds, h1, h2, h3]
          rw [ha]
          have hinv := obstruction_phase3_invariant hK hn z u_step (i - 3 * K_par) (by omega)
          have heq : i - 1 = 3 * K_par - 1 + (i - 3 * K_par) := by omega
          split_ifs with hz
          · refine ⟨by omega, ?_⟩
            have hchild : i - K_par = firstChild K_par ⟨i - 3 * K_par, hk_lt⟩ := by
              simp only [firstChild]; omega
            rw [heq, hchild, hinv.2.1 ⟨i - 3 * K_par, hk_lt⟩ le_rfl]
            omega
          · refine ⟨?_, ?_⟩
            · have hlt := newestReservoirNode_lt hK z (k := i - 3 * K_par) (by omega)
              omega
            · rw [heq]
              exact hinv.2.2
        · by_cases h4 : i = 4 * K_par
          · have ha : obstructionParent K_par n z u_step i = targetParent K_par u_step := by
              unfold obstructionParent
              simp only [hi1, hi2, h1, h2, h3, and_self, ↓reduceIte, ↓reduceDIte]
              simp [h4]
            rw [ha]
            refine ⟨by unfold targetParent; omega, ?_⟩
            have hinv := obstruction_phase3_invariant hK hn z u_step K_par le_rfl
            have heq : i - 1 = 3 * K_par - 1 + K_par := by omega
            rw [heq, hinv.1 u_step]
          · have ha : obstructionParent K_par n z u_step i = i - 1 := by
              unfold obstructionParent
              simp only [hi1, hi2, h1, h2, h3, h4, and_self, ↓reduceIte, ↓reduceDIte]
            rw [ha]
            refine ⟨by omega, ?_⟩
            have hi_ge2 : 1 ≤ i - 1 := by omega
            have heq : i - 1 = (i - 2) + 1 := by omega
            have he_prev : obstructionDiag n (i - 1) = 1 := by
              unfold obstructionDiag
              have hb : 1 ≤ i - 1 ∧ i - 1 < size .iso n := ⟨hi_ge2, by omega⟩
              simp [hb]
            rw [heq]
            simp only [openLineages]
            have hnotle : ¬((i - 2) + 1 ≤ i - 2) := by omega
            rw [ite_eq_right_iff.mpr (fun h => absurd h hnotle)]
            simp only [↓reduceIte, ← heq, he_prev]
            omega
  valid_e := by
    intro i hi1 hi2
    simp [AdmissibleDiag, obstructionDiag, hi1, hi2]
  a_out := by
    intro i h
    simp [obstructionParent, h]
  e_out := by
    intro i h
    simp [obstructionDiag, h]

/-- **Proposition S2(2a)** full specification: step `i = 4 * K_par` is in bounds, the prefix up to
`r_0 = 2 * K_par - 1` is deterministic and identical across all `z`, every `j_u ≤ r_0` starts
with `D_{r_0, j_u} = 2`, drops to `D_{r_0 + K_par, j_u} = 1` with `D_{r_0 + K_par, c_u} = 2`, and
remains at `D_{4 * K_par - 1, j_u} = 1` (hence active at step `4 * K_par`) across all `z`. -/
theorem obstructionEventSeq_spec {K_par n : ℕ} (hK : 1 ≤ K_par) (hn : 4 * K_par + 2 ≤ n)
    (z : Fin K_par → Bool) (u_step : Fin K_par) :
    let s := obstructionEventSeq K_par n hK hn z u_step
    4 * K_par < size .iso n ∧
    (∀ u : Fin K_par, targetParent K_par u ≤ prefixEnd K_par) ∧
    (∀ t, 1 ≤ t → t ≤ prefixEnd K_par → s.a t = (t - 1) / 2) ∧
    totalLineages s.e (prefixEnd K_par) = 2 * (K_par : ℤ) + 1 ∧
    openLineages s.a s.e (prefixEnd K_par) (reservoirRoot K_par) = 1 ∧
    (∀ u : Fin K_par, openLineages s.a s.e (prefixEnd K_par) (targetParent K_par u) = 2) ∧
    (∀ u : Fin K_par,
      openLineages s.a s.e (prefixEnd K_par + K_par) (targetParent K_par u) = 1 ∧
      openLineages s.a s.e (prefixEnd K_par + K_par) (firstChild K_par u) = 2) ∧
    (∀ u : Fin K_par,
      openLineages s.a s.e (4 * K_par - 1) (targetParent K_par u) = 1 ∧
      targetParent K_par u ∈ activeParents s.a s.e (4 * K_par)) := by
  intro s
  have h4K : 4 * K_par < size .iso n := by simp [size]; omega
  refine ⟨h4K, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro u; unfold targetParent prefixEnd; omega
  · intro t ht1 ht2
    change obstructionParent K_par n z u_step t = (t - 1) / 2
    unfold obstructionParent
    have h1 : 1 ≤ t ∧ t < size .iso n := ⟨ht1, by simp [size]; unfold prefixEnd at ht2; omega⟩
    have h2 : t ≤ 2 * K_par - 1 := by unfold prefixEnd at ht2; omega
    simp [h1, h2]
  · rw [s.totalLineages_iso (by unfold prefixEnd; simp [size]; omega)]
    unfold prefixEnd; omega
  · change openLineages (obstructionParent K_par n z u_step) (obstructionDiag n)
      (2 * K_par - 1) (K_par - 1) = 1
    rw [obstruction_openLineages_phase1 hK hn z u_step (2 * K_par - 1) le_rfl (K_par - 1)]
    split_ifs <;> omega
  · intro u
    change openLineages (obstructionParent K_par n z u_step) (obstructionDiag n)
      (2 * K_par - 1) (targetParent K_par u) = 2
    rw [obstruction_openLineages_phase1 hK hn z u_step (2 * K_par - 1) le_rfl
      (targetParent K_par u)]
    unfold targetParent
    split_ifs <;> omega
  · intro u
    constructor
    · change openLineages (obstructionParent K_par n z u_step) (obstructionDiag n)
        (2 * K_par - 1 + K_par) (targetParent K_par u) = 1
      rw [obstruction_openLineages_phase2 hK hn z u_step K_par le_rfl (targetParent K_par u)]
      unfold targetParent
      split_ifs <;> omega
    · change openLineages (obstructionParent K_par n z u_step) (obstructionDiag n)
        (2 * K_par - 1 + K_par) (firstChild K_par u) = 2
      rw [obstruction_openLineages_phase2 hK hn z u_step K_par le_rfl (firstChild K_par u)]
      unfold firstChild
      split_ifs <;> omega
  · intro u
    have hinv := obstruction_phase3_invariant hK hn z u_step K_par le_rfl
    have heq : 4 * K_par - 1 = 3 * K_par - 1 + K_par := by omega
    have hD1 : openLineages s.a s.e (4 * K_par - 1) (targetParent K_par u) = 1 := by
      change openLineages (obstructionParent K_par n z u_step) (obstructionDiag n)
        (4 * K_par - 1) (targetParent K_par u) = 1
      rw [heq]
      exact hinv.1 u
    refine ⟨hD1, mem_activeParents.mpr ⟨by unfold targetParent; omega, by omega⟩⟩

/-- Prefix invariance across arbitrary `z₁, z₂ : Fin K_par → Bool` and `u₁, u₂ : Fin K_par`
for all steps `1 ≤ t ≤ r_0` (covering every target parent `j_u ≤ r_0`). -/
theorem obstructionEventSeq_prefix_invariant {K_par n : ℕ} (hK : 1 ≤ K_par)
    (hn : 4 * K_par + 2 ≤ n) (z₁ z₂ : Fin K_par → Bool) (u₁ u₂ : Fin K_par)
    {t : ℕ} (ht1 : 1 ≤ t) (ht2 : t ≤ prefixEnd K_par) :
    (obstructionEventSeq K_par n hK hn z₁ u₁).a t =
      (obstructionEventSeq K_par n hK hn z₂ u₂).a t ∧
    (obstructionEventSeq K_par n hK hn z₁ u₁).e t =
      (obstructionEventSeq K_par n hK hn z₂ u₂).e t := by
  have h1 := (obstructionEventSeq_spec hK hn z₁ u₁).2.2.1 t ht1 ht2
  have h2 := (obstructionEventSeq_spec hK hn z₂ u₂).2.2.1 t ht1 ht2
  exact ⟨h1.trans h2.symm, rfl⟩

/-! ### Part (2b): Discrete KL Divergence, Renormalization, and Global KL Duality -/

/-- Discrete Shannon entropy `H(p) = - ∑ a, p a * log (p a)`. -/
noncomputable def shannonEntropy {α : Type*} [Fintype α] (p : α → ℝ) : ℝ :=
  - ∑ a, p a * Real.log (p a)

lemma softmax_denom_pos {K : ℕ} (hK : 0 < K) (ℓ : Fin K → ℝ) :
    0 < ∑ v : Fin K, Real.exp (ℓ v) := by
  have : Nonempty (Fin K) := Fin.pos_iff_nonempty.mp hK
  exact Finset.sum_pos (fun v _ => Real.exp_pos (ℓ v)) Finset.univ_nonempty

lemma softmax_pos {K : ℕ} (hK : 0 < K) (ℓ : Fin K → ℝ) (u : Fin K) :
    0 < softmax ℓ u :=
  div_pos (Real.exp_pos (ℓ u)) (softmax_denom_pos hK ℓ)

lemma softmax_sum_eq_one {K : ℕ} (hK : 0 < K) (ℓ : Fin K → ℝ) :
    ∑ u : Fin K, softmax ℓ u = 1 := by
  unfold softmax
  rw [← Finset.sum_div, div_self (ne_of_gt (softmax_denom_pos hK ℓ))]

lemma log_softmax {K : ℕ} (hK : 0 < K) (ℓ : Fin K → ℝ) (u : Fin K) :
    Real.log (softmax ℓ u) = ℓ u - Real.log (∑ v : Fin K, Real.exp (ℓ v)) := by
  unfold softmax
  rw [Real.log_div (ne_of_gt (Real.exp_pos _)) (ne_of_gt (softmax_denom_pos hK ℓ)),
    Real.log_exp]

/-- Gibbs' inequality: `KL(p ‖ q) ≥ 0` for probability distributions `p, q` with `q > 0`. -/
theorem klDiv_nonneg {α : Type*} [Fintype α] {p q : α → ℝ}
    (hp_nonneg : ∀ a, 0 ≤ p a) (hp_sum : ∑ a, p a = 1)
    (hq_pos : ∀ a, 0 < q a) (hq_sum : ∑ a, q a = 1) :
    0 ≤ klDiv p q := by
  unfold klDiv
  have hterm : ∀ a : α, p a - q a ≤ p a * Real.log (p a / q a) := by
    intro a
    rcases (hp_nonneg a).eq_or_lt with hp0 | hp_pos
    · rw [← hp0]
      simp only [zero_sub, zero_mul, neg_nonpos]
      exact le_of_lt (hq_pos a)
    · have hlog := Real.log_le_sub_one_of_pos (div_pos (hq_pos a) hp_pos)
      have hdiv : Real.log (p a / q a) = - Real.log (q a / p a) := by
        rw [← Real.log_inv, inv_div]
      rw [hdiv]
      have hmul := mul_le_mul_of_nonneg_left hlog (le_of_lt hp_pos)
      have hcancel : p a * (q a / p a - 1) = q a - p a := by
        field_simp [ne_of_gt hp_pos]
      linarith
  have hsum := Finset.sum_le_sum (fun a (_ : a ∈ Finset.univ) => hterm a)
  rw [Finset.sum_sub_distrib, hp_sum, hq_sum, sub_self] at hsum
  exact hsum

/-- **Proposition S2(2b)** (Renormalization identity): If `p` is supported on `S` and `q > 0` on
`S` with `Q_S = ∑_{a ∈ S} q a`, then `KL(p ‖ q) = ∑_{a ∈ S} p_a log(p_a / q̄_a) - log Q_S`, where
`q̄_a = q_a / Q_S`. -/
theorem klDiv_renormalize_eq {α : Type*} [Fintype α]
    {S : Finset α} {p q : α → ℝ}
    (hp_supp : ∀ a, a ∉ S → p a = 0)
    (hp_sum : ∑ a ∈ S, p a = 1)
    (hq_pos : ∀ a ∈ S, 0 < q a)
    (hQ_pos : 0 < ∑ a ∈ S, q a) :
    let Q_S := ∑ a ∈ S, q a
    klDiv p q = (∑ a ∈ S, p a * Real.log (p a / (q a / Q_S))) - Real.log Q_S := by
  intro Q_S
  unfold klDiv
  have hrestr : ∑ a : α, p a * Real.log (p a / q a) = ∑ a ∈ S, p a * Real.log (p a / q a) := by
    symm
    refine Finset.sum_subset (Finset.subset_univ S) ?_
    intro a _ ha
    rw [hp_supp a ha, zero_mul]
  rw [hrestr]
  have hterm : ∀ a ∈ S, p a * Real.log (p a / q a) =
      p a * Real.log (p a / (q a / Q_S)) - p a * Real.log Q_S := by
    intro a ha
    by_cases hp0 : p a = 0
    · simp [hp0]
    · have hq0 : q a ≠ 0 := ne_of_gt (hq_pos a ha)
      have hQ0 : Q_S ≠ 0 := ne_of_gt hQ_pos
      have hdiv : p a / q a = (p a / (q a / Q_S)) / Q_S := by
        field_simp [hq0, hQ0]
      rw [hdiv, Real.log_div (div_ne_zero hp0 (div_ne_zero hq0 hQ0)) hQ0]
      ring
  rw [Finset.sum_congr rfl hterm, Finset.sum_sub_distrib, ← Finset.sum_mul, hp_sum, one_mul]

/-- **Proposition S2(2b)** (Renormalization inequality): When `0 < Q_S ≤ 1`,
`KL(p ‖ q) ≥ ∑_{a ∈ S} p_a log(p_a / q̄_a)`. -/
theorem klDiv_renormalize_ge {α : Type*} [Fintype α]
    {S : Finset α} {p q : α → ℝ}
    (hp_supp : ∀ a, a ∉ S → p a = 0)
    (hp_sum : ∑ a ∈ S, p a = 1)
    (hq_pos : ∀ a ∈ S, 0 < q a)
    (hQ_pos : 0 < ∑ a ∈ S, q a)
    (hQ_le : ∑ a ∈ S, q a ≤ 1) :
    let Q_S := ∑ a ∈ S, q a
    (∑ a ∈ S, p a * Real.log (p a / (q a / Q_S))) ≤ klDiv p q := by
  intro Q_S
  rw [klDiv_renormalize_eq hp_supp hp_sum hq_pos hQ_pos]
  have hlog : Real.log Q_S ≤ 0 := Real.log_nonpos (le_of_lt hQ_pos) hQ_le
  linarith

/-- Renormalization inequality indexed by an injective embedding `emb : Fin K → α`. -/
theorem klDiv_renormalize_indexed {K : ℕ} {α : Type*} [Fintype α] [DecidableEq α]
    (emb : Fin K → α) (hemb : Function.Injective emb)
    {p q : α → ℝ} {pStar qBar : Fin K → ℝ}
    (hp_supp : ∀ a, a ∉ Finset.univ.image emb → p a = 0)
    (hp_eq : ∀ u : Fin K, p (emb u) = pStar u)
    (hp_sum : ∑ u : Fin K, pStar u = 1)
    (hq_pos : ∀ u : Fin K, 0 < q (emb u))
    (hQ_pos : 0 < ∑ u : Fin K, q (emb u))
    (hQ_le : ∑ u : Fin K, q (emb u) ≤ 1)
    (hqBar_eq : ∀ u : Fin K, qBar u = q (emb u) / ∑ v : Fin K, q (emb v)) :
    klDiv pStar qBar ≤ klDiv p q := by
  let S := Finset.univ.image emb
  have hp_sum_S : ∑ a ∈ S, p a = 1 := by
    rw [Finset.sum_image (fun x _ y _ h => hemb h)]
    simpa [hp_eq] using hp_sum
  have hq_pos_S : ∀ a ∈ S, 0 < q a := by
    intro a ha
    rcases Finset.mem_image.mp ha with ⟨u, _, rfl⟩
    exact hq_pos u
  have hQ_eq : ∑ a ∈ S, q a = ∑ u : Fin K, q (emb u) :=
    Finset.sum_image (fun x _ y _ h => hemb h)
  have hge := klDiv_renormalize_ge hp_supp hp_sum_S hq_pos_S
    (by rw [hQ_eq]; exact hQ_pos) (by rw [hQ_eq]; exact hQ_le)
  refine le_trans ?_ hge
  unfold klDiv
  rw [Finset.sum_image (fun x _ y _ h => hemb h), hQ_eq]
  refine le_of_eq (Finset.sum_congr rfl fun u _ => ?_)
  rw [hp_eq u, hqBar_eq u]

/-! ### Subspace Structure: `V_0`, `W`, `W ⊕ span(1)`, and `W⊥` -/

/-- The all-ones vector `1 ∈ ℝ^K` inside `EuclideanSpace ℝ (Fin K)`. -/
noncomputable def onesVec (K : ℕ) : EuclideanSpace ℝ (Fin K) :=
  WithLp.toLp 2 (fun _ : Fin K => (1 : ℝ))

/-- Zero-sum subspace `V_0 = {u ∈ ℝ^K : ∑_i u_i = 0} = (span{1})⊥`. -/
noncomputable def zeroSumSubspace (K : ℕ) : Submodule ℝ (EuclideanSpace ℝ (Fin K)) :=
  (Submodule.span ℝ ({onesVec K} : Set (EuclideanSpace ℝ (Fin K))))ᗮ

lemma mem_zeroSumSubspace_iff {K : ℕ} (u : EuclideanSpace ℝ (Fin K)) :
    u ∈ zeroSumSubspace K ↔ ∑ i : Fin K, u i = 0 := by
  unfold zeroSumSubspace
  rw [Submodule.mem_orthogonal_singleton_iff_inner_left]
  simp [EuclideanSpace.inner_eq_star_dotProduct, dotProduct, onesVec]

/-- Column space of `K_act : Matrix (Fin K) (Fin d_key) ℝ` in `EuclideanSpace ℝ (Fin K)`. -/
noncomputable def colSubspace {K d_key : ℕ} (K_act : Matrix (Fin K) (Fin d_key) ℝ) :
    Submodule ℝ (EuclideanSpace ℝ (Fin K)) :=
  Submodule.span ℝ (Set.range fun j : Fin d_key => WithLp.toLp 2 (fun i : Fin K => K_act i j))

lemma mulVec_mem_colSubspace {K d_key : ℕ} (K_act : Matrix (Fin K) (Fin d_key) ℝ)
    (q : Fin d_key → ℝ) :
    WithLp.toLp 2 (K_act.mulVec q) ∈ colSubspace K_act := by
  have heq : WithLp.toLp 2 (K_act.mulVec q) =
      ∑ j : Fin d_key, q j • WithLp.toLp 2 (fun i : Fin K => K_act i j) := by
    ext i
    simp [Matrix.mulVec, dotProduct, mul_comm]
  rw [heq]
  exact Submodule.sum_mem _ fun j _ =>
    Submodule.smul_mem _ (q j) (Submodule.subset_span ⟨j, rfl⟩)

lemma finrank_colSubspace_le {K d_key : ℕ} (K_act : Matrix (Fin K) (Fin d_key) ℝ) :
    Module.finrank ℝ (colSubspace K_act) ≤ d_key := by
  unfold colSubspace
  let s : Set (EuclideanSpace ℝ (Fin K)) :=
    Set.range fun j : Fin d_key => WithLp.toLp 2 (fun i : Fin K => K_act i j)
  have h1 : Module.finrank ℝ (Submodule.span ℝ s) ≤ s.toFinset.card := finrank_span_le_card s
  have h2 : s.toFinset.card ≤ Fintype.card (Fin d_key) := by
    rw [show s.toFinset = Finset.univ.image (fun j : Fin d_key =>
      WithLp.toLp 2 (fun i : Fin K => K_act i j)) by ext x; simp [s]]
    exact Finset.card_image_le
  simpa using h1.trans h2

/-- The ambient subspace `W ⊕ span(1) = col(K_act) ⊔ span(1)` inside `EuclideanSpace ℝ (Fin K)`. -/
noncomputable def ambientSubspace {K d_key : ℕ} (K_act : Matrix (Fin K) (Fin d_key) ℝ) :
    Submodule ℝ (EuclideanSpace ℝ (Fin K)) :=
  colSubspace K_act ⊔ Submodule.span ℝ ({onesVec K} : Set (EuclideanSpace ℝ (Fin K)))

/-- The orthogonal complement `W⊥` inside `V_0`, equivalently `(col(K_act) ⊔ span(1))⊥`. -/
noncomputable def perpSubspace {K d_key : ℕ} (K_act : Matrix (Fin K) (Fin d_key) ℝ) :
    Submodule ℝ (EuclideanSpace ℝ (Fin K)) :=
  (ambientSubspace K_act)ᗮ

lemma onesVec_mem_ambientSubspace {K d_key : ℕ} (K_act : Matrix (Fin K) (Fin d_key) ℝ) :
    onesVec K ∈ ambientSubspace K_act :=
  Submodule.mem_sup_right (Submodule.subset_span (Set.mem_singleton _))

lemma colSubspace_le_ambientSubspace {K d_key : ℕ} (K_act : Matrix (Fin K) (Fin d_key) ℝ) :
    colSubspace K_act ≤ ambientSubspace K_act :=
  le_sup_left

lemma perpSubspace_le_zeroSumSubspace {K d_key : ℕ} (K_act : Matrix (Fin K) (Fin d_key) ℝ) :
    perpSubspace K_act ≤ zeroSumSubspace K :=
  Submodule.orthogonal_le le_sup_right

lemma finrank_ambientSubspace_le {K d_key : ℕ} (K_act : Matrix (Fin K) (Fin d_key) ℝ) :
    Module.finrank ℝ (ambientSubspace K_act) ≤ d_key + 1 := by
  unfold ambientSubspace
  have h1 := Submodule.finrank_sup_add_finrank_inf_eq (colSubspace K_act)
    (Submodule.span ℝ ({onesVec K} : Set (EuclideanSpace ℝ (Fin K))))
  have h2 := finrank_colSubspace_le K_act
  have h3 :
      Module.finrank ℝ (Submodule.span ℝ ({onesVec K} : Set (EuclideanSpace ℝ (Fin K)))) ≤ 1 := by
    have h := finrank_span_le_card (R := ℝ) ({onesVec K} : Set (EuclideanSpace ℝ (Fin K)))
    simpa using h
  omega

lemma finrank_perpSubspace_ge {K d_key : ℕ} (K_act : Matrix (Fin K) (Fin d_key) ℝ) :
    K - 1 - d_key ≤ Module.finrank ℝ (perpSubspace K_act) := by
  have hadd := Submodule.finrank_add_finrank_orthogonal (ambientSubspace K_act)
  have hdim : Module.finrank ℝ (EuclideanSpace ℝ (Fin K)) = K := by simp
  have hamb := finrank_ambientSubspace_le K_act
  change Module.finrank ℝ (ambientSubspace K_act) + Module.finrank ℝ (perpSubspace K_act) =
    Module.finrank ℝ (EuclideanSpace ℝ (Fin K)) at hadd
  omega

/-- **Proposition S2(2b)** (`eq:iproj_dual`, exact identity): For `q_bar = softmax (b + v)` with
`∑ u, (w u - p* u) * v u = 0`, we have the exact global duality identity
`KL(p* ‖ q_bar) = KL(w ‖ q_bar) + H(w) - H(p*) + ∑ u, (w u - p* u) * b u`. -/
theorem klDiv_softmax_duality_eq {K : ℕ} (hK : 0 < K)
    {pStar w b v : Fin K → ℝ}
    (hp_nonneg : ∀ u, 0 ≤ pStar u) (hp_sum : ∑ u, pStar u = 1)
    (hw_nonneg : ∀ u, 0 ≤ w u) (hw_sum : ∑ u, w u = 1)
    (horth : ∑ u, (w u - pStar u) * v u = 0) :
    let qBar := softmax (fun u => b u + v u)
    klDiv pStar qBar =
      klDiv w qBar + shannonEntropy w - shannonEntropy pStar +
        ∑ u, (w u - pStar u) * b u := by
  intro qBar
  have hkl_expand : ∀ p : Fin K → ℝ, (∀ u, 0 ≤ p u) → (∑ u, p u = 1) →
      klDiv p qBar = - shannonEntropy p - ∑ u, p u * (b u + v u) +
        Real.log (∑ u, Real.exp (b u + v u)) := by
    intro p hp0 hpsum
    unfold klDiv shannonEntropy
    have hterm : ∀ u : Fin K, p u * Real.log (p u / qBar u) =
        p u * Real.log (p u) - p u * Real.log (qBar u) := by
      intro u
      rcases (hp0 u).eq_or_lt with h0 | hpos
      · simp [← h0]
      · rw [Real.log_div (ne_of_gt hpos) (ne_of_gt (softmax_pos hK _ u))]
        ring
    rw [Finset.sum_congr rfl (fun u _ => hterm u), Finset.sum_sub_distrib]
    have hlog_sum : ∑ u : Fin K, p u * Real.log (qBar u) =
        (∑ u : Fin K, p u * (b u + v u)) - Real.log (∑ u, Real.exp (b u + v u)) := by
      have h1 : ∀ u : Fin K, p u * Real.log (qBar u) =
          p u * (b u + v u) - p u * Real.log (∑ u', Real.exp (b u' + v u')) := by
        intro u
        rw [log_softmax hK (fun u => b u + v u) u]
        ring
      rw [Finset.sum_congr rfl (fun u _ => h1 u), Finset.sum_sub_distrib,
        ← Finset.sum_mul, hpsum, one_mul]
    rw [hlog_sum]
    ring
  rw [hkl_expand pStar hp_nonneg hp_sum, hkl_expand w hw_nonneg hw_sum]
  have hdiff : ∑ u : Fin K, w u * (b u + v u) - ∑ u : Fin K, pStar u * (b u + v u) =
      (∑ u : Fin K, (w u - pStar u) * b u) + ∑ u : Fin K, (w u - pStar u) * v u := by
    rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun u _ => by ring
  linarith

/-- **Proposition S2(2b)** (`eq:iproj_dual`, inequality): Dropping the nonnegative `KL(w ‖ q_bar)`
term yields `H(w) - H(p*) + ∑ u, (w u - p* u) * b u ≤ KL(p* ‖ q_bar)`. -/
theorem klDiv_softmax_duality_ge {K : ℕ} (hK : 0 < K)
    {pStar w b v : Fin K → ℝ}
    (hp_nonneg : ∀ u, 0 ≤ pStar u) (hp_sum : ∑ u, pStar u = 1)
    (hw_nonneg : ∀ u, 0 ≤ w u) (hw_sum : ∑ u, w u = 1)
    (horth : ∑ u, (w u - pStar u) * v u = 0) :
    let qBar := softmax (fun u => b u + v u)
    shannonEntropy w - shannonEntropy pStar + ∑ u, (w u - pStar u) * b u ≤
      klDiv pStar qBar := by
  intro qBar
  rw [klDiv_softmax_duality_eq hK hp_nonneg hp_sum hw_nonneg hw_sum horth]
  have hnonneg : 0 ≤ klDiv w qBar :=
    klDiv_nonneg hw_nonneg hw_sum (softmax_pos hK _) (softmax_sum_eq_one hK _)
  linarith

/-- Orthogonality of `w - p* ∈ W⊥` against any `v ∈ W ⊕ span(1)` expressed coordinatewise. -/
lemma inner_zero_of_mem_perp_of_mem_ambient {K d_key : ℕ}
    {K_act : Matrix (Fin K) (Fin d_key) ℝ} {δ v : EuclideanSpace ℝ (Fin K)}
    (hδ : δ ∈ perpSubspace K_act) (hv : v ∈ ambientSubspace K_act) :
    ∑ u : Fin K, δ u * v u = 0 := by
  have h := hδ v hv
  simpa [EuclideanSpace.inner_eq_star_dotProduct, dotProduct, mul_comm] using h

/-! ### Part (2c): Odd Perturbation and Entropy Taylor Lower Bound -/

/-- Uniform expectation over `z ∈ {false, true}^K`. -/
noncomputable def rademacherExpect {K : ℕ} (f : (Fin K → Bool) → ℝ) : ℝ :=
  (1 / (2 : ℝ) ^ K) * ∑ z : Fin K → Bool, f z

/-- Bitwise negation involution on `Fin K → Bool`. -/
def flipBool {K : ℕ} (z : Fin K → Bool) : Fin K → Bool :=
  fun u => !(z u)

lemma flipBool_involutive {K : ℕ} : Function.Involutive (@flipBool K) := by
  intro z
  funext u
  simp [flipBool]

/-- Sign map `ξ_u(z) ∈ {-1, +1}`. -/
def rademacher {K : ℕ} (z : Fin K → Bool) (u : Fin K) : ℝ :=
  if z u then 1 else -1

/-- Indicator map `z_u ∈ {0, 1}`. -/
def boolToZeroOne (b : Bool) : ℝ :=
  if b then 1 else 0

/-- Rademacher sign vector `ξ(z) ∈ EuclideanSpace ℝ (Fin K)`. -/
noncomputable def rademacherVec {K : ℕ} (z : Fin K → Bool) : EuclideanSpace ℝ (Fin K) :=
  WithLp.toLp 2 (rademacher z)

lemma rademacher_flipBool {K : ℕ} (z : Fin K → Bool) (u : Fin K) :
    rademacher (flipBool z) u = - rademacher z u := by
  unfold rademacher flipBool
  cases z u <;> norm_num

lemma rademacherVec_flipBool {K : ℕ} (z : Fin K → Bool) :
    rademacherVec (flipBool z) = - rademacherVec z := by
  ext u
  exact rademacher_flipBool z u

lemma rademacher_sq {K : ℕ} (z : Fin K → Bool) (u : Fin K) :
    (rademacher z u) ^ 2 = 1 := by
  unfold rademacher
  cases z u <;> norm_num

lemma boolToZeroOne_eq_rademacher {K : ℕ} (z : Fin K → Bool) (u : Fin K) :
    boolToZeroOne (z u) = (rademacher z u + 1) / 2 := by
  unfold boolToZeroOne rademacher
  cases z u <;> norm_num

lemma rademacherExpect_const {K : ℕ} (c : ℝ) :
    rademacherExpect (K := K) (fun _ => c) = c := by
  unfold rademacherExpect
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin,
    nsmul_eq_mul]
  push_cast
  have hpos : (2 : ℝ) ^ K ≠ 0 := pow_ne_zero K two_ne_zero
  field_simp [hpos]

lemma rademacherExpect_add {K : ℕ} (f g : (Fin K → Bool) → ℝ) :
    rademacherExpect (fun z => f z + g z) = rademacherExpect f + rademacherExpect g := by
  unfold rademacherExpect
  rw [Finset.sum_add_distrib, mul_add]

lemma rademacherExpect_sub {K : ℕ} (f g : (Fin K → Bool) → ℝ) :
    rademacherExpect (fun z => f z - g z) = rademacherExpect f - rademacherExpect g := by
  unfold rademacherExpect
  rw [Finset.sum_sub_distrib, mul_sub]

lemma rademacherExpect_const_mul {K : ℕ} (c : ℝ) (f : (Fin K → Bool) → ℝ) :
    rademacherExpect (fun z => c * f z) = c * rademacherExpect f := by
  unfold rademacherExpect
  rw [← Finset.mul_sum]
  ring

lemma rademacherExpect_mono {K : ℕ} {f g : (Fin K → Bool) → ℝ} (h : ∀ z, f z ≤ g z) :
    rademacherExpect f ≤ rademacherExpect g := by
  unfold rademacherExpect
  exact mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun z _ => h z) (by positivity)

lemma rademacherExpect_nonneg {K : ℕ} {f : (Fin K → Bool) → ℝ} (h : ∀ z, 0 ≤ f z) :
    0 ≤ rademacherExpect f := by
  unfold rademacherExpect
  exact mul_nonneg (by positivity) (Finset.sum_nonneg fun z _ => h z)

lemma rademacherExpect_sum {K : ℕ} {ι : Type*} (s : Finset ι) (f : ι → (Fin K → Bool) → ℝ) :
    rademacherExpect (fun z => ∑ i ∈ s, f i z) = ∑ i ∈ s, rademacherExpect (f i) := by
  unfold rademacherExpect
  rw [Finset.sum_comm, Finset.mul_sum]

/-- **Proposition S2(2c)** (Oddness cancellation): For any odd perturbation `δ`,
`𝔼_z [⟨δ(z), b⟩] = 0`. -/
theorem rademacherExpect_odd_inner_eq_zero {K : ℕ} (δ : (Fin K → Bool) → (Fin K → ℝ))
    (hodd : ∀ z u, δ (flipBool z) u = -δ z u) (b : Fin K → ℝ) :
    rademacherExpect (fun z => ∑ u, δ z u * b u) = 0 := by
  unfold rademacherExpect
  have hsum : ∑ z : Fin K → Bool, ∑ u : Fin K, δ z u * b u =
      ∑ z : Fin K → Bool, ∑ u : Fin K, δ (flipBool z) u * b u := by
    symm
    exact Equiv.sum_comp (flipBool_involutive.toPerm) (fun z => ∑ u : Fin K, δ z u * b u)
  have hneg : ∑ z : Fin K → Bool, ∑ u : Fin K, δ (flipBool z) u * b u =
      - ∑ z : Fin K → Bool, ∑ u : Fin K, δ z u * b u := by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun z _ => ?_
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun u _ => ?_
    rw [hodd z u]
    ring
  have hzero : ∑ z : Fin K → Bool, ∑ u : Fin K, δ z u * b u = 0 := by linarith
  rw [hzero, mul_zero]

/-- Elementary scalar inequality `(1 + x) * log (1 + x) ≤ x + x^2` for all `x > -1`. -/
lemma one_add_mul_log_le {x : ℝ} (hx : -1 < x) :
    (1 + x) * Real.log (1 + x) ≤ x + x ^ 2 := by
  have hpos : 0 < 1 + x := by linarith
  have hlog : Real.log (1 + x) ≤ x := by
    linarith [Real.log_le_sub_one_of_pos hpos]
  nlinarith

/-- **Proposition S2(2c)** (`eq:entropy_taylor`, general form): For `p > 0` and any zero-sum
perturbation `δ` with `|δ_u| ≤ p_u / 2`,
`H(p + δ) - H(p) ≥ - ⟨log p, δ⟩ - ∑_u δ_u^2 / p_u`. -/
theorem shannonEntropy_sub_ge_taylor {K : ℕ} {p δ : Fin K → ℝ}
    (hp_pos : ∀ u, 0 < p u)
    (hδ_bound : ∀ u, |δ u| ≤ p u / 2)
    (hδ_sum : ∑ u, δ u = 0) :
    (- ∑ u, δ u * Real.log (p u)) - ∑ u, (δ u) ^ 2 / p u ≤
      shannonEntropy (fun u => p u + δ u) - shannonEntropy p := by
  unfold shannonEntropy
  have hterm : ∀ u : Fin K,
      (- δ u * Real.log (p u) - δ u - (δ u) ^ 2 / p u) ≤
        p u * Real.log (p u) - (p u + δ u) * Real.log (p u + δ u) := by
    intro u
    have hpu : 0 < p u := hp_pos u
    have habs := abs_le.mp (hδ_bound u)
    set x := δ u / p u
    have hx_gt : -1 < x := by
      have : -(1 / 2 : ℝ) ≤ x := by
        rw [le_div_iff₀ hpu]; linarith
      linarith
    have h1x_pos : 0 < 1 + x := by linarith
    have hpd : p u + δ u = p u * (1 + x) := by
      dsimp [x]; field_simp [ne_of_gt hpu]
    rw [hpd, Real.log_mul (ne_of_gt hpu) (ne_of_gt h1x_pos)]
    have hbound := mul_le_mul_of_nonneg_left (one_add_mul_log_le hx_gt) (le_of_lt hpu)
    have hpx : p u * x = δ u := by dsimp [x]; field_simp [ne_of_gt hpu]
    have hpx2 : p u * x ^ 2 = (δ u) ^ 2 / p u := by dsimp [x]; field_simp [ne_of_gt hpu]
    have hexp1 : p u * (1 + x) * (Real.log (p u) + Real.log (1 + x)) =
        p u * Real.log (p u) + δ u * Real.log (p u) + p u * ((1 + x) * Real.log (1 + x)) := by
      linear_combination hpx * Real.log (p u)
    have hexp2 : p u * (x + x ^ 2) = δ u + (δ u) ^ 2 / p u := by
      linear_combination hpx + hpx2
    linarith
  have hsum := Finset.sum_le_sum fun u (_ : u ∈ Finset.univ) => hterm u
  simp only [Finset.sum_sub_distrib, neg_mul, Finset.sum_neg_distrib] at hsum
  rw [hδ_sum] at hsum
  linarith

/-- Boltzmann retroactive target distribution `p*_u(z) = exp(β z_u) / ∑_v exp(β z_v)`. -/
noncomputable def targetDist {K : ℕ} (β : ℝ) (z : Fin K → Bool) : Fin K → ℝ :=
  softmax (fun u => β * boolToZeroOne (z u))

lemma targetDist_pos {K : ℕ} (hK : 0 < K) (β : ℝ) (z : Fin K → Bool) (u : Fin K) :
    0 < targetDist β z u :=
  softmax_pos hK _ u

lemma targetDist_sum_eq_one {K : ℕ} (hK : 0 < K) (β : ℝ) (z : Fin K → Bool) :
    ∑ u : Fin K, targetDist β z u = 1 :=
  softmax_sum_eq_one hK _

/-- Lower bound `p*_u(z) ≥ exp(-β) / K` for `β ≥ 0`. -/
lemma targetDist_ge {K : ℕ} (hK : 0 < K) {β : ℝ} (hβ : 0 ≤ β) (z : Fin K → Bool) (u : Fin K) :
    Real.exp (-β) / (K : ℝ) ≤ targetDist β z u := by
  unfold targetDist softmax
  have hK_pos : (0 : ℝ) < K := Nat.cast_pos.mpr hK
  have hnum : (1 : ℝ) ≤ Real.exp (β * boolToZeroOne (z u)) := by
    rw [← Real.exp_zero]
    apply Real.exp_le_exp.mpr
    unfold boolToZeroOne
    cases z u <;> simp [hβ]
  have hden : ∑ v : Fin K, Real.exp (β * boolToZeroOne (z v)) ≤ (K : ℝ) * Real.exp β := by
    calc ∑ v : Fin K, Real.exp (β * boolToZeroOne (z v))
        ≤ ∑ _v : Fin K, Real.exp β := by
          refine Finset.sum_le_sum fun v _ => Real.exp_le_exp.mpr ?_
          unfold boolToZeroOne
          cases z v <;> simp [hβ]
      _ = (K : ℝ) * Real.exp β := by simp
  have hden_pos : 0 < ∑ v : Fin K, Real.exp (β * boolToZeroOne (z v)) :=
    softmax_denom_pos hK _
  have hinv : Real.exp (-β) / (K : ℝ) = 1 / ((K : ℝ) * Real.exp β) := by
    rw [Real.exp_neg]
    field_simp [ne_of_gt hK_pos, ne_of_gt (Real.exp_pos β)]
  rw [hinv]
  calc 1 / ((K : ℝ) * Real.exp β)
      ≤ 1 / ∑ v : Fin K, Real.exp (β * boolToZeroOne (z v)) := by
        exact one_div_le_one_div_of_le hden_pos hden
    _ ≤ Real.exp (β * boolToZeroOne (z u)) / ∑ v : Fin K, Real.exp (β * boolToZeroOne (z v)) := by
        exact div_le_div_of_nonneg_right hnum (le_of_lt hden_pos)

/-- Exact identity `- ⟨log p*(z), δ⟩ = -(β / 2) ⟨ξ(z), δ⟩` for zero-sum `δ`. -/
lemma neg_sum_mul_log_targetDist {K : ℕ} (hK : 0 < K) (β : ℝ) (z : Fin K → Bool)
    {δ : Fin K → ℝ} (hδ_sum : ∑ u, δ u = 0) :
    - ∑ u : Fin K, δ u * Real.log (targetDist β z u) =
      -(β / 2) * ∑ u : Fin K, rademacher z u * δ u := by
  have hterm : ∀ u : Fin K, δ u * Real.log (targetDist β z u) =
      (β / 2) * (rademacher z u * δ u) +
        δ u * (β / 2 - Real.log (∑ v : Fin K, Real.exp (β * boolToZeroOne (z v)))) := by
    intro u
    unfold targetDist
    rw [log_softmax hK _ u, boolToZeroOne_eq_rademacher z u]
    ring
  rw [Finset.sum_congr rfl (fun u _ => hterm u), Finset.sum_add_distrib,
    ← Finset.mul_sum, ← Finset.sum_mul, hδ_sum, zero_mul, add_zero]
  ring

/-- **Proposition S2(2c)** (`eq:entropy_taylor` specialized to `p*(z)`). -/
theorem shannonEntropy_targetDist_taylor {K : ℕ} (hK : 0 < K) (β : ℝ) (z : Fin K → Bool)
    {δ : Fin K → ℝ}
    (hδ_bound : ∀ u, |δ u| ≤ targetDist β z u / 2)
    (hδ_sum : ∑ u, δ u = 0) :
    -(β / 2) * (∑ u : Fin K, rademacher z u * δ u) -
        ∑ u : Fin K, (δ u) ^ 2 / targetDist β z u ≤
      shannonEntropy (fun u => targetDist β z u + δ u) - shannonEntropy (targetDist β z) := by
  have h := shannonEntropy_sub_ge_taylor (targetDist_pos hK β z) hδ_bound hδ_sum
  rwa [neg_sum_mul_log_targetDist hK β z hδ_sum] at h

/-! ### Part (2d): Rademacher Moments, Hoeffding Maximal Inequality, and `1/24` KL Bound -/

/-- Orthogonal projection operator `P_S : ℝ^K →L[ℝ] ℝ^K` onto a subspace `S`. -/
noncomputable def projOp {K : ℕ} (S : Submodule ℝ (EuclideanSpace ℝ (Fin K))) :
    EuclideanSpace ℝ (Fin K) →L[ℝ] EuclideanSpace ℝ (Fin K) :=
  S.starProjection

/-- Entry `(u, v)` of the orthogonal projection matrix `P_S` in the standard basis. -/
noncomputable def projMat {K : ℕ} (S : Submodule ℝ (EuclideanSpace ℝ (Fin K)))
    (u v : Fin K) : ℝ :=
  let b := stdOrthonormalBasis ℝ S
  ∑ k : Fin (Module.finrank ℝ S),
    (b k : EuclideanSpace ℝ (Fin K)) u * (b k : EuclideanSpace ℝ (Fin K)) v

lemma projOp_mem {K : ℕ} (S : Submodule ℝ (EuclideanSpace ℝ (Fin K)))
    (x : EuclideanSpace ℝ (Fin K)) :
    projOp S x ∈ S :=
  S.starProjection_apply_mem x

lemma projOp_neg {K : ℕ} (S : Submodule ℝ (EuclideanSpace ℝ (Fin K)))
    (x : EuclideanSpace ℝ (Fin K)) :
    projOp S (-x) = - projOp S x :=
  map_neg (projOp S) x

lemma projMat_symm {K : ℕ} (S : Submodule ℝ (EuclideanSpace ℝ (Fin K))) (u v : Fin K) :
    projMat S u v = projMat S v u := by
  unfold projMat
  refine Finset.sum_congr rfl fun k _ => mul_comm _ _

lemma projOp_eq_sum_stdOrthonormalBasis {K : ℕ} (S : Submodule ℝ (EuclideanSpace ℝ (Fin K)))
    (x : EuclideanSpace ℝ (Fin K)) :
    let b := stdOrthonormalBasis ℝ S
    projOp S x = ∑ k : Fin (Module.finrank ℝ S),
      ⟪(b k : EuclideanSpace ℝ (Fin K)), x⟫ • (b k : EuclideanSpace ℝ (Fin K)) := by
  intro b
  let px : S := ⟨projOp S x, projOp_mem S x⟩
  have hrepr : px = ∑ k : Fin (Module.finrank ℝ S), ⟪b k, px⟫ • b k :=
    (b.sum_repr' px).symm
  have hval : projOp S x = (px : EuclideanSpace ℝ (Fin K)) := rfl
  rw [hval, hrepr]
  push_cast
  refine Finset.sum_congr rfl fun k _ => ?_
  congr 1
  have hsub : x - projOp S x ∈ Sᗮ := Submodule.sub_starProjection_mem_orthogonal x
  have horth : ⟪(b k : EuclideanSpace ℝ (Fin K)), x - projOp S x⟫ = 0 :=
    hsub (b k : EuclideanSpace ℝ (Fin K)) (b k).2
  rw [inner_sub_right] at horth
  have hinner_sub : ⟪b k, px⟫ = ⟪(b k : EuclideanSpace ℝ (Fin K)), projOp S x⟫ := rfl
  linarith

lemma projOp_apply_coord {K : ℕ} (S : Submodule ℝ (EuclideanSpace ℝ (Fin K)))
    (x : EuclideanSpace ℝ (Fin K)) (u : Fin K) :
    (projOp S x) u = ∑ v : Fin K, projMat S u v * x v := by
  rw [projOp_eq_sum_stdOrthonormalBasis S x]
  unfold projMat
  set b := stdOrthonormalBasis ℝ S
  simp only [WithLp.ofLp_sum, WithLp.ofLp_smul, Finset.sum_apply, Pi.smul_apply, smul_eq_mul,
    EuclideanSpace.inner_eq_star_dotProduct, star_trivial, dotProduct]
  have h1 : ∀ k : Fin (Module.finrank ℝ S),
      (∑ v : Fin K, x v * (b k : EuclideanSpace ℝ (Fin K)) v) *
        (b k : EuclideanSpace ℝ (Fin K)) u =
      ∑ v : Fin K, ((b k : EuclideanSpace ℝ (Fin K)) u *
        (b k : EuclideanSpace ℝ (Fin K)) v) * x v := by
    intro k
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun v _ => by ring
  rw [Finset.sum_congr rfl (fun k _ => h1 k), Finset.sum_comm]
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [Finset.sum_mul]

lemma projOp_inner_self {K : ℕ} (S : Submodule ℝ (EuclideanSpace ℝ (Fin K)))
    (x : EuclideanSpace ℝ (Fin K)) :
    ⟪x, projOp S x⟫ = ‖projOp S x‖ ^ 2 := by
  have hsub : x - projOp S x ∈ Sᗮ := Submodule.sub_starProjection_mem_orthogonal x
  have horth : ⟪x - projOp S x, projOp S x⟫ = 0 := by
    rw [real_inner_comm]
    exact hsub (projOp S x) (projOp_mem S x)
  rw [inner_sub_left, real_inner_self_eq_norm_sq] at horth
  linarith

lemma projOp_norm_sq_eq {K : ℕ} (S : Submodule ℝ (EuclideanSpace ℝ (Fin K)))
    (x : EuclideanSpace ℝ (Fin K)) :
    ‖projOp S x‖ ^ 2 = ∑ u : Fin K, ∑ v : Fin K, projMat S u v * x u * x v := by
  rw [← projOp_inner_self S x]
  simp only [EuclideanSpace.inner_eq_star_dotProduct, star_trivial, dotProduct]
  refine Finset.sum_congr rfl fun u _ => ?_
  rw [projOp_apply_coord S x u, Finset.sum_mul]
  refine Finset.sum_congr rfl fun v _ => by ring

lemma projOp_norm_le {K : ℕ} (S : Submodule ℝ (EuclideanSpace ℝ (Fin K)))
    (x : EuclideanSpace ℝ (Fin K)) :
    ‖projOp S x‖ ≤ ‖x‖ := by
  have hsub : x - projOp S x ∈ Sᗮ := Submodule.sub_starProjection_mem_orthogonal x
  have horth : ⟪projOp S x, x - projOp S x⟫ = 0 :=
    hsub (projOp S x) (projOp_mem S x)
  have hpyth : ‖x‖ ^ 2 = ‖projOp S x‖ ^ 2 + ‖x - projOp S x‖ ^ 2 := by
    have hx : x = projOp S x + (x - projOp S x) := by abel
    conv_lhs => rw [hx]
    rw [norm_add_sq_real, horth]
    ring
  have hsq : ‖projOp S x‖ ^ 2 ≤ ‖x‖ ^ 2 := by nlinarith [sq_nonneg ‖x - projOp S x‖]
  nlinarith [norm_nonneg (projOp S x), norm_nonneg x]

lemma projMat_trace {K : ℕ} (S : Submodule ℝ (EuclideanSpace ℝ (Fin K))) :
    ∑ u : Fin K, projMat S u u = (Module.finrank ℝ S : ℝ) := by
  unfold projMat
  set b := stdOrthonormalBasis ℝ S
  rw [Finset.sum_comm]
  have hterm : ∀ k : Fin (Module.finrank ℝ S),
      ∑ u : Fin K, (b k : EuclideanSpace ℝ (Fin K)) u * (b k : EuclideanSpace ℝ (Fin K)) u = 1 := by
    intro k
    have hnorm : ‖(b k : EuclideanSpace ℝ (Fin K))‖ = 1 := b.orthonormal.1 k
    have hsq : ⟪(b k : EuclideanSpace ℝ (Fin K)), (b k : EuclideanSpace ℝ (Fin K))⟫ = 1 := by
      rw [real_inner_self_eq_norm_sq, hnorm, one_pow]
    rw [EuclideanSpace.inner_eq_star_dotProduct, star_trivial, dotProduct] at hsq
    exact hsq
  rw [Finset.sum_congr rfl (fun k _ => hterm k)]
  simp

lemma projMat_mul_self {K : ℕ} (S : Submodule ℝ (EuclideanSpace ℝ (Fin K))) (u v : Fin K) :
    ∑ w : Fin K, projMat S u w * projMat S w v = projMat S u v := by
  unfold projMat
  set b := stdOrthonormalBasis ℝ S
  have hexp : ∀ w : Fin K,
      (∑ k : Fin (Module.finrank ℝ S),
          (b k : EuclideanSpace ℝ (Fin K)) u * (b k : EuclideanSpace ℝ (Fin K)) w) *
      (∑ l : Fin (Module.finrank ℝ S),
          (b l : EuclideanSpace ℝ (Fin K)) w * (b l : EuclideanSpace ℝ (Fin K)) v) =
      ∑ k : Fin (Module.finrank ℝ S), ∑ l : Fin (Module.finrank ℝ S),
        ((b k : EuclideanSpace ℝ (Fin K)) u * (b l : EuclideanSpace ℝ (Fin K)) v) *
        ((b k : EuclideanSpace ℝ (Fin K)) w * (b l : EuclideanSpace ℝ (Fin K)) w) := by
    intro w
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun l _ => by ring
  rw [Finset.sum_congr rfl (fun w _ => hexp w), Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Finset.sum_comm]
  have horth : ∀ l : Fin (Module.finrank ℝ S),
      ∑ w : Fin K,
        ((b k : EuclideanSpace ℝ (Fin K)) u * (b l : EuclideanSpace ℝ (Fin K)) v) *
        ((b k : EuclideanSpace ℝ (Fin K)) w * (b l : EuclideanSpace ℝ (Fin K)) w) =
      if k = l then (b k : EuclideanSpace ℝ (Fin K)) u * (b k : EuclideanSpace ℝ (Fin K)) v
      else 0 := by
    intro l
    rw [← Finset.mul_sum]
    have hinner : ∑ w : Fin K,
        (b k : EuclideanSpace ℝ (Fin K)) w * (b l : EuclideanSpace ℝ (Fin K)) w =
        if k = l then 1 else 0 := by
      have h1 : ⟪b k, b l⟫ = if k = l then 1 else 0 := by
        split_ifs with h
        · subst h; rw [real_inner_self_eq_norm_sq, b.orthonormal.1 k, one_pow]
        · exact b.orthonormal.2 h
      have h2 : ⟪b k, b l⟫ = ∑ w : Fin K,
          (b l : EuclideanSpace ℝ (Fin K)) w * (b k : EuclideanSpace ℝ (Fin K)) w := by
        change ⟪(b k : EuclideanSpace ℝ (Fin K)), (b l : EuclideanSpace ℝ (Fin K))⟫ = _
        simp [EuclideanSpace.inner_eq_star_dotProduct, dotProduct]
      rw [← h1, h2]
      refine Finset.sum_congr rfl fun w _ => mul_comm _ _
    rw [hinner]
    split_ifs with h
    · subst h; ring
    · ring
  rw [Finset.sum_congr rfl (fun l _ => horth l)]
  simp

lemma projMat_row_sq_sum {K : ℕ} (S : Submodule ℝ (EuclideanSpace ℝ (Fin K))) (u : Fin K) :
    ∑ v : Fin K, (projMat S u v) ^ 2 = projMat S u u := by
  have h := projMat_mul_self S u u
  rw [← h]
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [projMat_symm S v u, sq]

lemma projMat_diag_le_one {K : ℕ} (S : Submodule ℝ (EuclideanSpace ℝ (Fin K))) (u : Fin K) :
    projMat S u u ≤ 1 := by
  let e : EuclideanSpace ℝ (Fin K) := WithLp.toLp 2 (fun v : Fin K => if v = u then (1 : ℝ) else 0)
  have he_norm_sq : ‖e‖ ^ 2 = 1 := by
    rw [← real_inner_self_eq_norm_sq, EuclideanSpace.inner_eq_star_dotProduct, star_trivial,
      dotProduct]
    simp [e]
  have hproj_norm : ‖projOp S e‖ ^ 2 = projMat S u u := by
    rw [projOp_norm_sq_eq S e]
    simp [e]
  have hle := projOp_norm_le S e
  have hsq : ‖projOp S e‖ ^ 2 ≤ ‖e‖ ^ 2 :=
    sq_le_sq' (by linarith [norm_nonneg (projOp S e), norm_nonneg e]) hle
  linarith

/-! #### Exact Rademacher 2nd and 4th Moments -/

/-- Single-coordinate flip involution on `Fin K → Bool`. -/
def flipCoord {K : ℕ} (idx : Fin K) (z : Fin K → Bool) : Fin K → Bool :=
  Function.update z idx (!(z idx))

lemma flipCoord_involutive {K : ℕ} (idx : Fin K) : Function.Involutive (@flipCoord K idx) := by
  intro z
  funext u
  unfold flipCoord
  by_cases h : u = idx
  · subst h; simp
  · simp [Function.update_of_ne h]

lemma rademacher_flipCoord {K : ℕ} (idx : Fin K) (z : Fin K → Bool) (u : Fin K) :
    rademacher (flipCoord idx z) u =
      if u = idx then - rademacher z u else rademacher z u := by
  unfold rademacher flipCoord
  by_cases h : u = idx
  · subst h
    simp only [Function.update_self, ↓reduceIte]
    cases z u <;> norm_num
  · simp [h]

/-- If a function `f` is negated by flipping coordinate `idx`, its Rademacher expectation is `0`. -/
lemma rademacherExpect_eq_zero_of_flipCoord_neg {K : ℕ} (idx : Fin K)
    {f : (Fin K → Bool) → ℝ} (hneg : ∀ z, f (flipCoord idx z) = -f z) :
    rademacherExpect f = 0 := by
  unfold rademacherExpect
  have h1 : ∑ z : Fin K → Bool, f z = ∑ z : Fin K → Bool, f (flipCoord idx z) := by
    symm
    exact Equiv.sum_comp (flipCoord_involutive idx).toPerm f
  have h2 : ∑ z : Fin K → Bool, f (flipCoord idx z) = - ∑ z : Fin K → Bool, f z := by
    rw [← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun z _ => hneg z
  have h0 : ∑ z : Fin K → Bool, f z = 0 := by linarith
  rw [h0, mul_zero]

lemma rademacherExpect_mul_pair {K : ℕ} (u v : Fin K) :
    rademacherExpect (fun z => rademacher z u * rademacher z v) = if u = v then 1 else 0 := by
  by_cases h : u = v
  · subst h
    simp only [↓reduceIte]
    have hsq : (fun z : Fin K → Bool => rademacher z u * rademacher z u) = fun _ => 1 := by
      funext z; rw [← sq, rademacher_sq]
    rw [hsq, rademacherExpect_const]
  · simp only [h, ↓reduceIte]
    refine rademacherExpect_eq_zero_of_flipCoord_neg u fun z => ?_
    rw [rademacher_flipCoord u z u, rademacher_flipCoord u z v]
    simp [Ne.symm h]

lemma rademacherExpect_mul_quad {K : ℕ} (u v a b : Fin K) :
    rademacherExpect (fun z =>
        rademacher z u * rademacher z v * rademacher z a * rademacher z b) =
      (if u = v ∧ a = b then 1 else 0) +
      (if u = a ∧ v = b then 1 else 0) +
      (if u = b ∧ v = a then 1 else 0) -
      2 * (if u = v ∧ u = a ∧ u = b then 1 else 0) := by
  have hodd_idx : ∀ idx : Fin K,
      ((if u = idx then 1 else 0) + (if v = idx then 1 else 0) +
        (if a = idx then 1 else 0) + (if b = idx then 1 else 0) : ℕ) % 2 = 1 →
      rademacherExpect (fun z =>
        rademacher z u * rademacher z v * rademacher z a * rademacher z b) = 0 := by
    intro idx hodd
    refine rademacherExpect_eq_zero_of_flipCoord_neg idx fun z => ?_
    rw [rademacher_flipCoord idx z u, rademacher_flipCoord idx z v,
      rademacher_flipCoord idx z a, rademacher_flipCoord idx z b]
    by_cases hu : u = idx <;> by_cases hv : v = idx <;>
      by_cases ha : a = idx <;> by_cases hb : b = idx <;>
      simp [hu, hv, ha, hb] at hodd ⊢
  by_cases h1 : u = v ∧ a = b
  · rcases h1 with ⟨rfl, rfl⟩
    have hconst : (fun z : Fin K → Bool =>
        rademacher z u * rademacher z u * rademacher z a * rademacher z a) = fun _ => 1 := by
      funext z
      have hu := rademacher_sq z u
      have ha := rademacher_sq z a
      nlinarith
    rw [hconst, rademacherExpect_const]
    by_cases hua : u = a
    · subst hua; simp; norm_num
    · simp [hua]
  · by_cases h2 : u = a ∧ v = b
    · rcases h2 with ⟨rfl, rfl⟩
      have hconst : (fun z : Fin K → Bool =>
          rademacher z u * rademacher z v * rademacher z u * rademacher z v) = fun _ => 1 := by
        funext z
        have hu := rademacher_sq z u
        have hv := rademacher_sq z v
        nlinarith
      rw [hconst, rademacherExpect_const]
      have huv : u ≠ v := fun h => h1 ⟨h, h⟩
      simp [huv]
    · by_cases h3 : u = b ∧ v = a
      · rcases h3 with ⟨rfl, rfl⟩
        have hconst : (fun z : Fin K → Bool =>
            rademacher z u * rademacher z v * rademacher z v * rademacher z u) = fun _ => 1 := by
          funext z
          have hu := rademacher_sq z u
          have hv := rademacher_sq z v
          nlinarith
        rw [hconst, rademacherExpect_const]
        have huv : u ≠ v := fun h => h1 ⟨h, h.symm⟩
        simp [huv, Ne.symm huv]
      · have hrhs : (if u = v ∧ a = b then (1 : ℝ) else 0) +
            (if u = a ∧ v = b then 1 else 0) +
            (if u = b ∧ v = a then 1 else 0) -
            2 * (if u = v ∧ u = a ∧ u = b then 1 else 0) = 0 := by
          have h4 : ¬(u = v ∧ u = a ∧ u = b) := by
            rintro ⟨rfl, rfl, rfl⟩; exact h1 ⟨rfl, rfl⟩
          simp [h1, h2, h3, h4]
        rw [hrhs]
        by_cases huv : u = v
        · subst huv
          have hab : a ≠ b := fun h => h1 ⟨rfl, h⟩
          by_cases hua : u = a
          · subst hua
            exact hodd_idx b (by simp [hab])
          · exact hodd_idx a (by simp [hua, Ne.symm hab])
        · by_cases hua : u = a
          · subst hua
            have hvb : v ≠ b := fun h => h2 ⟨rfl, h⟩
            by_cases hub : u = b
            · subst hub
              exact hodd_idx v (by simp [huv])
            · exact hodd_idx b (by simp [hub, hvb])
          · by_cases hub : u = b
            · subst hub
              have hva : v ≠ a := fun h => h3 ⟨rfl, h⟩
              exact hodd_idx a (by simp [hua, hva])
            · exact hodd_idx u (by simp [Ne.symm huv, Ne.symm hua, Ne.symm hub])

/-- Exact 2nd moment: `𝔼[‖P_S ξ‖^2] = dim S`. -/
theorem rademacherExpect_proj_norm_sq {K : ℕ} (S : Submodule ℝ (EuclideanSpace ℝ (Fin K))) :
    rademacherExpect (fun z => ‖projOp S (rademacherVec z)‖ ^ 2) = (Module.finrank ℝ S : ℝ) := by
  have hfun : (fun z : Fin K → Bool => ‖projOp S (rademacherVec z)‖ ^ 2) =
      fun z => ∑ u : Fin K, ∑ v : Fin K,
        projMat S u v * (rademacher z u * rademacher z v) := by
    funext z
    rw [projOp_norm_sq_eq S (rademacherVec z)]
    refine Finset.sum_congr rfl fun u _ => Finset.sum_congr rfl fun v _ => by
      simp [rademacherVec]; ring
  rw [hfun, rademacherExpect_sum]
  have hinner : ∀ u : Fin K,
      rademacherExpect (fun z => ∑ v : Fin K,
        projMat S u v * (rademacher z u * rademacher z v)) = projMat S u u := by
    intro u
    rw [rademacherExpect_sum]
    have hterm : ∀ v : Fin K,
        rademacherExpect (fun z => projMat S u v * (rademacher z u * rademacher z v)) =
        if u = v then projMat S u u else 0 := by
      intro v
      rw [rademacherExpect_const_mul, rademacherExpect_mul_pair u v]
      split_ifs with h
      · subst h; ring
      · ring
    rw [Finset.sum_congr rfl (fun v _ => hterm v)]
    simp
  rw [Finset.sum_congr rfl (fun u _ => hinner u), projMat_trace S]

/-- Exact 4th moment bound: `𝔼[‖P_S ξ‖^4] ≤ 3 * (dim S)^2`. -/
theorem rademacherExpect_proj_norm_pow_four_le {K : ℕ}
    (S : Submodule ℝ (EuclideanSpace ℝ (Fin K))) :
    rademacherExpect (fun z => ‖projOp S (rademacherVec z)‖ ^ 4) ≤
      3 * (Module.finrank ℝ S : ℝ) ^ 2 := by
  have hfun : (fun z : Fin K → Bool => ‖projOp S (rademacherVec z)‖ ^ 4) =
      fun z => ∑ u : Fin K, ∑ v : Fin K, ∑ a : Fin K, ∑ b : Fin K,
        (projMat S u v * projMat S a b) *
          (rademacher z u * rademacher z v * rademacher z a * rademacher z b) := by
    funext z
    have h4 : ‖projOp S (rademacherVec z)‖ ^ 4 =
        (‖projOp S (rademacherVec z)‖ ^ 2) * (‖projOp S (rademacherVec z)‖ ^ 2) := by ring
    rw [h4, projOp_norm_sq_eq S (rademacherVec z)]
    simp only [rademacherVec, PiLp.toLp_apply, Finset.sum_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun u _ => Finset.sum_congr rfl fun v _ =>
      Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
  rw [hfun]
  simp only [rademacherExpect_sum, rademacherExpect_const_mul, rademacherExpect_mul_quad]
  have hsplit :
      (∑ u : Fin K, ∑ v : Fin K, ∑ a : Fin K, ∑ b : Fin K,
        (projMat S u v * projMat S a b) *
          ((if u = v ∧ a = b then (1 : ℝ) else 0) +
           (if u = a ∧ v = b then 1 else 0) +
           (if u = b ∧ v = a then 1 else 0) -
           2 * (if u = v ∧ u = a ∧ u = b then 1 else 0))) =
      (∑ u : Fin K, ∑ v : Fin K, ∑ a : Fin K, ∑ b : Fin K,
        if u = v ∧ a = b then projMat S u v * projMat S a b else 0) +
      (∑ u : Fin K, ∑ v : Fin K, ∑ a : Fin K, ∑ b : Fin K,
        if u = a ∧ v = b then projMat S u v * projMat S a b else 0) +
      (∑ u : Fin K, ∑ v : Fin K, ∑ a : Fin K, ∑ b : Fin K,
        if u = b ∧ v = a then projMat S u v * projMat S a b else 0) -
      2 * (∑ u : Fin K, ∑ v : Fin K, ∑ a : Fin K, ∑ b : Fin K,
        if u = v ∧ u = a ∧ u = b then projMat S u v * projMat S a b else 0) := by
    simp only [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun u _ => Finset.sum_congr rfl fun v _ =>
      Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
    split_ifs <;> ring
  rw [hsplit]
  have ht1 : (∑ u : Fin K, ∑ v : Fin K, ∑ a : Fin K, ∑ b : Fin K,
      if u = v ∧ a = b then projMat S u v * projMat S a b else 0) =
      (Module.finrank ℝ S : ℝ) ^ 2 := by
    have hinner : ∀ u : Fin K,
        (∑ v : Fin K, ∑ a : Fin K, ∑ b : Fin K,
          if u = v ∧ a = b then projMat S u v * projMat S a b else 0) =
        projMat S u u * (Module.finrank ℝ S : ℝ) := by
      intro u
      have h1 : ∀ v : Fin K,
          (∑ a : Fin K, ∑ b : Fin K,
            if u = v ∧ a = b then projMat S u v * projMat S a b else 0) =
          if u = v then projMat S u u * (Module.finrank ℝ S : ℝ) else 0 := by
        intro v
        by_cases huv : u = v
        · subst huv
          simp only [true_and, ↓reduceIte]
          have h2 : ∀ a : Fin K,
              (∑ b : Fin K, if a = b then projMat S u u * projMat S a b else 0) =
              projMat S u u * projMat S a a := by
            intro a; simp
          rw [Finset.sum_congr rfl (fun a _ => h2 a), ← Finset.mul_sum, projMat_trace S]
        · simp [huv]
      rw [Finset.sum_congr rfl (fun v _ => h1 v)]
      simp
    rw [Finset.sum_congr rfl (fun u _ => hinner u), ← Finset.sum_mul, projMat_trace S, sq]
  have ht2 : (∑ u : Fin K, ∑ v : Fin K, ∑ a : Fin K, ∑ b : Fin K,
      if u = a ∧ v = b then projMat S u v * projMat S a b else 0) =
      (Module.finrank ℝ S : ℝ) := by
    have hinner : ∀ u v : Fin K,
        (∑ a : Fin K, ∑ b : Fin K,
          if u = a ∧ v = b then projMat S u v * projMat S a b else 0) =
        (projMat S u v) ^ 2 := by
      intro u v
      have h1 : ∀ a : Fin K,
          (∑ b : Fin K, if u = a ∧ v = b then projMat S u v * projMat S a b else 0) =
          if u = a then (projMat S u v) ^ 2 else 0 := by
        intro a
        by_cases hua : u = a
        · subst hua; simp [sq]
        · simp [hua]
      rw [Finset.sum_congr rfl (fun a _ => h1 a)]
      simp
    simp only [hinner, projMat_row_sq_sum S, projMat_trace S]
  have ht3 : (∑ u : Fin K, ∑ v : Fin K, ∑ a : Fin K, ∑ b : Fin K,
      if u = b ∧ v = a then projMat S u v * projMat S a b else 0) =
      (Module.finrank ℝ S : ℝ) := by
    have hinner : ∀ u v : Fin K,
        (∑ a : Fin K, ∑ b : Fin K,
          if u = b ∧ v = a then projMat S u v * projMat S a b else 0) =
        (projMat S u v) ^ 2 := by
      intro u v
      have h1 : ∀ a : Fin K,
          (∑ b : Fin K, if u = b ∧ v = a then projMat S u v * projMat S a b else 0) =
          if v = a then (projMat S u v) ^ 2 else 0 := by
        intro a
        by_cases hva : v = a
        · subst hva
          simp only [and_true, ↓reduceIte]
          simp [projMat_symm S v u, sq]
        · simp [hva]
      rw [Finset.sum_congr rfl (fun a _ => h1 a)]
      simp
    simp only [hinner, projMat_row_sq_sum S, projMat_trace S]
  have ht4_nonneg : 0 ≤ (∑ u : Fin K, ∑ v : Fin K, ∑ a : Fin K, ∑ b : Fin K,
      if u = v ∧ u = a ∧ u = b then projMat S u v * projMat S a b else 0) := by
    refine Finset.sum_nonneg fun u _ => Finset.sum_nonneg fun v _ =>
      Finset.sum_nonneg fun a _ => Finset.sum_nonneg fun b _ => ?_
    split_ifs with h
    · rcases h with ⟨rfl, rfl, rfl⟩
      exact mul_self_nonneg _
    · exact le_rfl
  rw [ht1, ht2, ht3]
  set d : ℕ := Module.finrank ℝ S
  have hd_le : (d : ℝ) ≤ (d : ℝ) ^ 2 := by
    rcases Nat.eq_zero_or_pos d with hd0 | hdpos
    · simp [hd0]
    · have h1 : (1 : ℝ) ≤ d := by exact_mod_cast hdpos
      nlinarith
  linarith

/-! #### Hölder and Cauchy–Schwarz Inequalities for Rademacher Expectations -/

/-- Hölder inequality in polynomial form: for `Y ≥ 0`, `(𝔼[Y^2])^3 ≤ (𝔼[Y])^2 * 𝔼[Y^4]`. -/
lemma holder_sq_cube_le_first_sq_mul_fourth {K : ℕ} {Y : (Fin K → Bool) → ℝ}
    (hY : ∀ z, 0 ≤ Y z) :
    (rademacherExpect (fun z => Y z ^ 2)) ^ 3 ≤
      (rademacherExpect Y) ^ 2 * rademacherExpect (fun z => Y z ^ 4) := by
  have hcs1 : (∑ z : Fin K → Bool, Y z ^ 2) ^ 2 ≤
      (∑ z : Fin K → Bool, Y z) * (∑ z : Fin K → Bool, Y z ^ 3) := by
    have h := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin K → Bool))
      (fun z => Real.sqrt (Y z)) (fun z => Y z * Real.sqrt (Y z))
    have h1 : ∀ z, Real.sqrt (Y z) * (Y z * Real.sqrt (Y z)) = Y z ^ 2 := by
      intro z
      have hs := Real.mul_self_sqrt (hY z)
      calc Real.sqrt (Y z) * (Y z * Real.sqrt (Y z))
          = Y z * (Real.sqrt (Y z) * Real.sqrt (Y z)) := by ring
        _ = Y z * Y z := by rw [hs]
        _ = Y z ^ 2 := by ring
    have h2 : ∀ z, Real.sqrt (Y z) ^ 2 = Y z := fun z => Real.sq_sqrt (hY z)
    have h3 : ∀ z, (Y z * Real.sqrt (Y z)) ^ 2 = Y z ^ 3 := by
      intro z; rw [mul_pow, Real.sq_sqrt (hY z)]; ring
    simpa [h1, h2, h3] using h
  have hcs2 : (∑ z : Fin K → Bool, Y z ^ 3) ^ 2 ≤
      (∑ z : Fin K → Bool, Y z ^ 2) * (∑ z : Fin K → Bool, Y z ^ 4) := by
    have h := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin K → Bool))
      (fun z => Y z) (fun z => Y z ^ 2)
    have h1 : ∀ z, Y z * Y z ^ 2 = Y z ^ 3 := fun z => by ring
    have h3 : ∀ z, (Y z ^ 2) ^ 2 = Y z ^ 4 := fun z => by ring
    simpa [h1, h3] using h
  have hsum_nonneg : 0 ≤ ∑ z : Fin K → Bool, Y z ^ 2 :=
    Finset.sum_nonneg fun z _ => sq_nonneg _
  have hsum1_nonneg : 0 ≤ ∑ z : Fin K → Bool, Y z :=
    Finset.sum_nonneg fun z _ => hY z
  have hsum3_nonneg : 0 ≤ ∑ z : Fin K → Bool, Y z ^ 3 :=
    Finset.sum_nonneg fun z _ => pow_nonneg (hY z) 3
  have hmain : (∑ z : Fin K → Bool, Y z ^ 2) ^ 3 ≤
      (∑ z : Fin K → Bool, Y z) ^ 2 * (∑ z : Fin K → Bool, Y z ^ 4) := by
    rcases hsum_nonneg.eq_or_lt with h0 | hpos
    · rw [← h0, zero_pow (by norm_num)]
      exact mul_nonneg (sq_nonneg _) (Finset.sum_nonneg fun z _ => pow_nonneg (hY z) 4)
    · have h4 : (∑ z : Fin K → Bool, Y z ^ 2) ^ 4 ≤
          (∑ z : Fin K → Bool, Y z) ^ 2 *
          ((∑ z : Fin K → Bool, Y z ^ 2) * (∑ z : Fin K → Bool, Y z ^ 4)) := by
        calc (∑ z : Fin K → Bool, Y z ^ 2) ^ 4
            = ((∑ z : Fin K → Bool, Y z ^ 2) ^ 2) ^ 2 := by ring
          _ ≤ ((∑ z : Fin K → Bool, Y z) * (∑ z : Fin K → Bool, Y z ^ 3)) ^ 2 :=
              pow_le_pow_left₀ (sq_nonneg _) hcs1 2
          _ = (∑ z : Fin K → Bool, Y z) ^ 2 * (∑ z : Fin K → Bool, Y z ^ 3) ^ 2 := by ring
          _ ≤ (∑ z : Fin K → Bool, Y z) ^ 2 *
              ((∑ z : Fin K → Bool, Y z ^ 2) * (∑ z : Fin K → Bool, Y z ^ 4)) :=
              mul_le_mul_of_nonneg_left hcs2 (sq_nonneg _)
      nlinarith
  unfold rademacherExpect
  have hc : (0 : ℝ) ≤ (1 / (2 : ℝ) ^ K) ^ 3 := by positivity
  calc ((1 / (2 : ℝ) ^ K) * ∑ z, Y z ^ 2) ^ 3
      = (1 / (2 : ℝ) ^ K) ^ 3 * (∑ z, Y z ^ 2) ^ 3 := by ring
    _ ≤ (1 / (2 : ℝ) ^ K) ^ 3 * ((∑ z, Y z) ^ 2 * (∑ z, Y z ^ 4)) :=
        mul_le_mul_of_nonneg_left hmain hc
    _ = ((1 / (2 : ℝ) ^ K) * ∑ z, Y z) ^ 2 * ((1 / (2 : ℝ) ^ K) * ∑ z, Y z ^ 4) := by ring

/-- Lower bound `(dim S) / 3 ≤ (𝔼[‖P_S ξ‖])^2`. -/
lemma rademacherExpect_proj_norm_sq_ge {K : ℕ} (S : Submodule ℝ (EuclideanSpace ℝ (Fin K))) :
    (Module.finrank ℝ S : ℝ) / 3 ≤
      (rademacherExpect (fun z => ‖projOp S (rademacherVec z)‖)) ^ 2 := by
  set d : ℕ := Module.finrank ℝ S
  rcases Nat.eq_zero_or_pos d with hd0 | hdpos
  · rw [show (Module.finrank ℝ S : ℝ) = 0 by exact_mod_cast hd0, zero_div]
    exact sq_nonneg _
  · have hd_pos : (0 : ℝ) < d := Nat.cast_pos.mpr hdpos
    have hhold := holder_sq_cube_le_first_sq_mul_fourth (K := K)
      (Y := fun z => ‖projOp S (rademacherVec z)‖) (fun z => norm_nonneg _)
    rw [rademacherExpect_proj_norm_sq S] at hhold
    have h4 := rademacherExpect_proj_norm_pow_four_le S
    have hEY_sq_nonneg : 0 ≤ (rademacherExpect (fun z => ‖projOp S (rademacherVec z)‖)) ^ 2 :=
      sq_nonneg _
    have hcomb : (d : ℝ) ^ 3 ≤
        (rademacherExpect (fun z => ‖projOp S (rademacherVec z)‖)) ^ 2 * (3 * (d : ℝ) ^ 2) :=
      hhold.trans (mul_le_mul_of_nonneg_left h4 hEY_sq_nonneg)
    have h3d2 : 0 < 3 * (d : ℝ) ^ 2 := by positivity
    rw [div_le_iff₀ (by norm_num : (0 : ℝ) < 3)]
    nlinarith

/-- Cauchy–Schwarz ratio bound: `(𝔼[Y])^2 / 𝔼[M] ≤ 𝔼[Y^2 / M]` for `M > 0`. -/
lemma cauchy_schwarz_ratio_ge {K : ℕ} {Y M : (Fin K → Bool) → ℝ}
    (hM : ∀ z, 0 < M z) :
    (rademacherExpect Y) ^ 2 / rademacherExpect M ≤
      rademacherExpect (fun z => Y z ^ 2 / M z) := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin K → Bool))
    (fun z => Y z / Real.sqrt (M z)) (fun z => Real.sqrt (M z))
  have h1 : ∀ z, (Y z / Real.sqrt (M z)) * Real.sqrt (M z) = Y z := by
    intro z
    exact div_mul_cancel₀ _ (ne_of_gt (Real.sqrt_pos.mpr (hM z)))
  have h2 : ∀ z, (Y z / Real.sqrt (M z)) ^ 2 = Y z ^ 2 / M z := by
    intro z
    rw [div_pow, Real.sq_sqrt (le_of_lt (hM z))]
  have h3 : ∀ z, Real.sqrt (M z) ^ 2 = M z := fun z => Real.sq_sqrt (le_of_lt (hM z))
  simp only [h1, h2, h3] at hcs
  have hEM_pos : 0 < rademacherExpect M := by
    unfold rademacherExpect
    exact mul_pos (by positivity)
      (Finset.sum_pos (fun z _ => hM z) Finset.univ_nonempty)
  rw [div_le_iff₀ hEM_pos]
  unfold rademacherExpect
  have hc : (0 : ℝ) ≤ (1 / (2 : ℝ) ^ K) ^ 2 := by positivity
  calc ((1 / (2 : ℝ) ^ K) * ∑ z, Y z) ^ 2
      = (1 / (2 : ℝ) ^ K) ^ 2 * (∑ z, Y z) ^ 2 := by ring
    _ ≤ (1 / (2 : ℝ) ^ K) ^ 2 * ((∑ z, Y z ^ 2 / M z) * ∑ z, M z) :=
        mul_le_mul_of_nonneg_left hcs hc
    _ = ((1 / (2 : ℝ) ^ K) * ∑ z, Y z ^ 2 / M z) * ((1 / (2 : ℝ) ^ K) * ∑ z, M z) := by ring

/-! #### Hoeffding Maximal Inequality -/

private lemma two_pow_mul_factorial_le_double_factorial (n : ℕ) :
    2 ^ n * n.factorial ≤ (2 * n).factorial := by
  induction n with
  | zero => simp
  | succ n ih =>
      have h1 : 2 * (n + 1) = 2 * n + 2 := by omega
      rw [h1, Nat.factorial_succ, Nat.factorial_succ, pow_succ, Nat.factorial_succ]
      have hpos : 1 ≤ 2 * n + 1 := by omega
      calc 2 ^ n * 2 * ((n + 1) * n.factorial)
          = (2 * n + 2) * (2 ^ n * n.factorial) := by ring
        _ ≤ (2 * n + 2) * (2 * n).factorial := Nat.mul_le_mul_left _ ih
        _ ≤ (2 * n + 2) * ((2 * n + 1) * (2 * n).factorial) := by
            exact Nat.mul_le_mul_left _ (Nat.le_mul_of_pos_left _ (by omega))

/-- Sub-Gaussian inequality `cosh x ≤ exp (x^2 / 2)`. -/
lemma cosh_le_exp_half_sq (x : ℝ) : Real.cosh x ≤ Real.exp (x ^ 2 / 2) := by
  have hcosh := Real.hasSum_cosh x
  have hexp : HasSum (fun n : ℕ => (x ^ 2 / 2) ^ n / (n.factorial : ℝ)) (Real.exp (x ^ 2 / 2)) := by
    rw [Real.exp_eq_exp_ℝ]
    exact NormedSpace.expSeries_div_hasSum_exp (x ^ 2 / 2)
  rw [← hcosh.tsum_eq, ← hexp.tsum_eq]
  refine hcosh.summable.tsum_le_tsum (fun n => ?_) hexp.summable
  have hfac : (2 : ℝ) ^ n * (n.factorial : ℝ) ≤ ((2 * n).factorial : ℝ) := by
    exact_mod_cast two_pow_mul_factorial_le_double_factorial n
  have hfac_pos : (0 : ℝ) < (2 : ℝ) ^ n * (n.factorial : ℝ) := by positivity
  have hpow : x ^ (2 * n) = (x ^ 2) ^ n := by rw [pow_mul]
  have hpow_nonneg : 0 ≤ (x ^ 2) ^ n := pow_nonneg (sq_nonneg x) n
  have hrhs : (x ^ 2 / 2) ^ n / (n.factorial : ℝ) =
      (x ^ 2) ^ n / ((2 : ℝ) ^ n * (n.factorial : ℝ)) := by
    rw [div_pow, div_div]
  rw [hpow, hrhs]
  exact div_le_div_of_nonneg_left hpow_nonneg hfac_pos hfac

/-- Rademacher MGF bound: `𝔼[exp(t * ∑ v, a v * ξ_v)] ≤ exp(t^2 * (∑ v, a_v^2) / 2)`. -/
lemma rademacherExpect_exp_linear_le {K : ℕ} (a : Fin K → ℝ) (t : ℝ) :
    rademacherExpect (fun z => Real.exp (t * ∑ v : Fin K, a v * rademacher z v)) ≤
      Real.exp (t ^ 2 * (∑ v : Fin K, (a v) ^ 2) / 2) := by
  have hprod_sum :
      ∑ z : Fin K → Bool, ∏ v : Fin K, Real.exp (t * a v * rademacher z v) =
      ∏ v : Fin K, (Real.exp (t * a v) + Real.exp (-(t * a v))) := by
    unfold rademacher
    have h := Fintype.prod_sum (fun (v : Fin K) (b : Bool) =>
      Real.exp (t * a v * if b then (1 : ℝ) else -1))
    rw [← h]
    refine Finset.prod_congr rfl fun v _ => ?_
    simp
  have hexp_eq :
      rademacherExpect (fun z => Real.exp (t * ∑ v : Fin K, a v * rademacher z v)) =
      ∏ v : Fin K, Real.cosh (t * a v) := by
    unfold rademacherExpect
    have hrew : ∀ z : Fin K → Bool,
        Real.exp (t * ∑ v : Fin K, a v * rademacher z v) =
        ∏ v : Fin K, Real.exp (t * a v * rademacher z v) := by
      intro z
      rw [Finset.mul_sum, Real.exp_sum]
      refine Finset.prod_congr rfl fun v _ => by ring_nf
    rw [Finset.sum_congr rfl (fun z _ => hrew z), hprod_sum]
    have h2 : (1 / (2 : ℝ) ^ K) = ∏ _v : Fin K, (1 / (2 : ℝ)) := by
      simp [one_div]
    rw [h2, ← Finset.prod_mul_distrib]
    refine Finset.prod_congr rfl fun v _ => ?_
    rw [Real.cosh_eq]
    ring
  rw [hexp_eq]
  have hle : ∏ v : Fin K, Real.cosh (t * a v) ≤
      ∏ v : Fin K, Real.exp ((t * a v) ^ 2 / 2) := by
    have hprod_mono : ∀ (s : Finset (Fin K)),
        ∏ v ∈ s, Real.cosh (t * a v) ≤ ∏ v ∈ s, Real.exp ((t * a v) ^ 2 / 2) := by
      intro s
      induction s using Finset.cons_induction with
      | empty => simp
      | cons v s hv ih =>
          rw [Finset.prod_cons, Finset.prod_cons]
          exact mul_le_mul (cosh_le_exp_half_sq _) ih
            (Finset.prod_nonneg fun _ _ => le_of_lt (Real.cosh_pos _))
            (le_of_lt (Real.exp_pos _))
    exact hprod_mono Finset.univ
  refine hle.trans (le_of_eq ?_)
  rw [← Real.exp_sum]
  congr 1
  rw [← Finset.sum_div, Finset.mul_sum]
  refine congrArg (· / 2) (Finset.sum_congr rfl fun v _ => by ring)

/-- Maximum absolute coordinate `‖x‖_∞` of `x ∈ EuclideanSpace ℝ (Fin K)` (for `K > 0`). -/
noncomputable def maxAbsCoord {K : ℕ} (hK : 0 < K) (x : EuclideanSpace ℝ (Fin K)) : ℝ :=
  Finset.univ.sup' (by
    have : Nonempty (Fin K) := Fin.pos_iff_nonempty.mp hK
    exact Finset.univ_nonempty) (fun u : Fin K => |x u|)

lemma le_maxAbsCoord {K : ℕ} (hK : 0 < K) (x : EuclideanSpace ℝ (Fin K)) (u : Fin K) :
    |x u| ≤ maxAbsCoord hK x :=
  Finset.le_sup' (fun u : Fin K => |x u|) (Finset.mem_univ u)

lemma maxAbsCoord_nonneg {K : ℕ} (hK : 0 < K) (x : EuclideanSpace ℝ (Fin K)) :
    0 ≤ maxAbsCoord hK x :=
  (abs_nonneg _).trans (le_maxAbsCoord hK x ⟨0, hK⟩)

lemma maxAbsCoord_neg {K : ℕ} (hK : 0 < K) (x : EuclideanSpace ℝ (Fin K)) :
    maxAbsCoord hK (-x) = maxAbsCoord hK x := by
  unfold maxAbsCoord
  refine Finset.sup'_congr _ rfl fun u _ => ?_
  simp

/-- **Hoeffding maximal inequality**: `𝔼[max_u |(P_S ξ)_u|] ≤ √(2 log (2 K))`. -/
theorem rademacherExpect_maxAbsCoord_proj_le {K : ℕ} (hK : 0 < K)
    (S : Submodule ℝ (EuclideanSpace ℝ (Fin K))) :
    rademacherExpect (fun z => maxAbsCoord hK (projOp S (rademacherVec z))) ≤
      Real.sqrt (2 * Real.log (2 * (K : ℝ))) := by
  set Z : (Fin K → Bool) → ℝ := fun z => maxAbsCoord hK (projOp S (rademacherVec z))
  have h2K_gt_one : (1 : ℝ) < 2 * (K : ℝ) := by
    have : (1 : ℝ) ≤ K := by exact_mod_cast hK
    linarith
  have hlog_pos : 0 < Real.log (2 * (K : ℝ)) := Real.log_pos h2K_gt_one
  set t : ℝ := Real.sqrt (2 * Real.log (2 * (K : ℝ)))
  have ht_pos : 0 < t := Real.sqrt_pos.mpr (by linarith)
  -- Pointwise bound: exp(t * Z(z)) ≤ ∑_u (exp(t * X_u(z)) + exp(-t * X_u(z)))
  have hexp_pt : ∀ z : Fin K → Bool,
      Real.exp (t * Z z) ≤
        ∑ u : Fin K,
          (Real.exp (t * (projOp S (rademacherVec z)) u) +
           Real.exp ((-t) * (projOp S (rademacherVec z)) u)) := by
    intro z
    have hne : (Finset.univ : Finset (Fin K)).Nonempty := by
      have : Nonempty (Fin K) := Fin.pos_iff_nonempty.mp hK
      exact Finset.univ_nonempty
    obtain ⟨u0, _, hu0⟩ := Finset.exists_mem_eq_sup' hne
      (fun u : Fin K => |(projOp S (rademacherVec z)) u|)
    have hZ_eq : Z z = |(projOp S (rademacherVec z)) u0| := hu0
    rw [hZ_eq]
    have hsingle : Real.exp (t * |(projOp S (rademacherVec z)) u0|) ≤
        Real.exp (t * (projOp S (rademacherVec z)) u0) +
        Real.exp ((-t) * (projOp S (rademacherVec z)) u0) := by
      rcases le_or_gt 0 ((projOp S (rademacherVec z)) u0) with hge | hlt
      · rw [abs_of_nonneg hge]
        linarith [Real.exp_pos ((-t) * (projOp S (rademacherVec z)) u0)]
      · rw [abs_of_neg hlt, show t * -(projOp S (rademacherVec z)) u0 =
          (-t) * (projOp S (rademacherVec z)) u0 by ring]
        linarith [Real.exp_pos (t * (projOp S (rademacherVec z)) u0)]
    refine hsingle.trans ?_
    exact Finset.single_le_sum (f := fun u : Fin K =>
        Real.exp (t * (projOp S (rademacherVec z)) u) +
        Real.exp ((-t) * (projOp S (rademacherVec z)) u))
      (fun u _ => by positivity) (Finset.mem_univ u0)
  -- Bound each coordinate's MGF using ∑_v P_{uv}^2 = P_{uu} ≤ 1
  have hmgf : ∀ (u : Fin K) (s : ℝ),
      rademacherExpect (fun z => Real.exp (s * (projOp S (rademacherVec z)) u)) ≤
        Real.exp (s ^ 2 / 2) := by
    intro u s
    have hfun : (fun z : Fin K → Bool => Real.exp (s * (projOp S (rademacherVec z)) u)) =
        fun z => Real.exp (s * ∑ v : Fin K, projMat S u v * rademacher z v) := by
      funext z
      rw [projOp_apply_coord S (rademacherVec z) u]
      rfl
    rw [hfun]
    refine (rademacherExpect_exp_linear_le (projMat S u) s).trans ?_
    apply Real.exp_le_exp.mpr
    rw [projMat_row_sq_sum S u]
    have hle1 := projMat_diag_le_one S u
    have hs2 : 0 ≤ s ^ 2 := sq_nonneg s
    nlinarith
  have hE_exp_le : rademacherExpect (fun z => Real.exp (t * Z z)) ≤
      2 * (K : ℝ) * Real.exp (t ^ 2 / 2) := by
    calc rademacherExpect (fun z => Real.exp (t * Z z))
        ≤ rademacherExpect (fun z => ∑ u : Fin K,
            (Real.exp (t * (projOp S (rademacherVec z)) u) +
             Real.exp ((-t) * (projOp S (rademacherVec z)) u))) :=
          rademacherExpect_mono hexp_pt
      _ = ∑ u : Fin K, (rademacherExpect (fun z =>
              Real.exp (t * (projOp S (rademacherVec z)) u)) +
            rademacherExpect (fun z =>
              Real.exp ((-t) * (projOp S (rademacherVec z)) u))) := by
          rw [rademacherExpect_sum]
          refine Finset.sum_congr rfl fun u _ => rademacherExpect_add _ _
      _ ≤ ∑ _u : Fin K, (Real.exp (t ^ 2 / 2) + Real.exp (t ^ 2 / 2)) := by
          refine Finset.sum_le_sum fun u _ => add_le_add (hmgf u t) ?_
          simpa using hmgf u (-t)
      _ = 2 * (K : ℝ) * Real.exp (t ^ 2 / 2) := by
          simp; ring
  -- Apply Jensen's inequality on Real.exp
  have hjensen : Real.exp (t * rademacherExpect Z) ≤
      rademacherExpect (fun z => Real.exp (t * Z z)) := by
    have hsum_w : ∑ _z : Fin K → Bool, (1 / (2 : ℝ) ^ K) = 1 := by
      simp
    have h := convexOn_exp.map_sum_le (t := Finset.univ)
      (w := fun _ : Fin K → Bool => (1 / (2 : ℝ) ^ K))
      (p := fun z : Fin K → Bool => t * Z z)
      (fun _ _ => by positivity) hsum_w (fun _ _ => Set.mem_univ _)
    simp only [smul_eq_mul, ← Finset.mul_sum] at h
    have harg : (1 / (2 : ℝ) ^ K) * (t * ∑ z : Fin K → Bool, Z z) = t * rademacherExpect Z := by
      unfold rademacherExpect; ring
    rw [harg] at h
    exact h
  have hcomb : Real.exp (t * rademacherExpect Z) ≤ 2 * (K : ℝ) * Real.exp (t ^ 2 / 2) :=
    hjensen.trans hE_exp_le
  have hlog_ineq : t * rademacherExpect Z ≤ Real.log (2 * (K : ℝ)) + t ^ 2 / 2 := by
    have h1 := Real.log_le_log (Real.exp_pos _) hcomb
    rw [Real.log_exp, Real.log_mul (by linarith) (ne_of_gt (Real.exp_pos _)), Real.log_exp] at h1
    exact h1
  have ht2 : t ^ 2 = 2 * Real.log (2 * (K : ℝ)) := Real.sq_sqrt (by linarith)
  have hfinal : t * rademacherExpect Z ≤ t * t := by linarith
  exact le_of_mul_le_mul_left hfinal ht_pos

/-- Combined ratio bound:
`𝔼[‖P_S ξ‖^2 / max(1, ‖P_S ξ‖_∞)] ≥ dim(S) / (3 * (1 + √(2 log (2 K))))`. -/
theorem rademacherExpect_proj_ratio_ge {K : ℕ} (hK : 0 < K)
    (S : Submodule ℝ (EuclideanSpace ℝ (Fin K))) :
    (Module.finrank ℝ S : ℝ) / (3 * (1 + Real.sqrt (2 * Real.log (2 * (K : ℝ))))) ≤
      rademacherExpect (fun z =>
        ‖projOp S (rademacherVec z)‖ ^ 2 /
          max 1 (maxAbsCoord hK (projOp S (rademacherVec z)))) := by
  set Y : (Fin K → Bool) → ℝ := fun z => ‖projOp S (rademacherVec z)‖
  set M : (Fin K → Bool) → ℝ := fun z => max 1 (maxAbsCoord hK (projOp S (rademacherVec z)))
  have hM_pos : ∀ z, 0 < M z := fun z => lt_of_lt_of_le zero_lt_one (le_max_left _ _)
  have hcs := cauchy_schwarz_ratio_ge (Y := Y) (M := M) hM_pos
  have hEY2 := rademacherExpect_proj_norm_sq_ge S
  have hEM_le : rademacherExpect M ≤ 1 + Real.sqrt (2 * Real.log (2 * (K : ℝ))) := by
    have hpt : ∀ z, M z ≤ 1 + maxAbsCoord hK (projOp S (rademacherVec z)) := by
      intro z
      apply max_le
      · linarith [maxAbsCoord_nonneg hK (projOp S (rademacherVec z))]
      · linarith
    calc rademacherExpect M
        ≤ rademacherExpect (fun z => 1 + maxAbsCoord hK (projOp S (rademacherVec z))) :=
          rademacherExpect_mono hpt
      _ = 1 + rademacherExpect (fun z => maxAbsCoord hK (projOp S (rademacherVec z))) := by
          rw [rademacherExpect_add, rademacherExpect_const]
      _ ≤ 1 + Real.sqrt (2 * Real.log (2 * (K : ℝ))) :=
          add_le_add le_rfl (rademacherExpect_maxAbsCoord_proj_le hK S)
  have hEM_pos : 0 < rademacherExpect M := by
    unfold rademacherExpect
    exact mul_pos (by positivity) (Finset.sum_pos (fun z _ => hM_pos z) Finset.univ_nonempty)
  have hden_pos : 0 < 1 + Real.sqrt (2 * Real.log (2 * (K : ℝ))) := by
    linarith [Real.sqrt_nonneg (2 * Real.log (2 * (K : ℝ)))]
  have hdiv : ((Module.finrank ℝ S : ℝ) / 3) /
      (1 + Real.sqrt (2 * Real.log (2 * (K : ℝ)))) ≤
      (rademacherExpect Y) ^ 2 / rademacherExpect M := by
    calc ((Module.finrank ℝ S : ℝ) / 3) / (1 + Real.sqrt (2 * Real.log (2 * (K : ℝ))))
        ≤ ((Module.finrank ℝ S : ℝ) / 3) / rademacherExpect M :=
          div_le_div_of_nonneg_left (by positivity) hEM_pos hEM_le
      _ ≤ (rademacherExpect Y) ^ 2 / rademacherExpect M :=
          div_le_div_of_nonneg_right hEY2 (le_of_lt hEM_pos)
  calc (Module.finrank ℝ S : ℝ) / (3 * (1 + Real.sqrt (2 * Real.log (2 * (K : ℝ)))))
      = ((Module.finrank ℝ S : ℝ) / 3) / (1 + Real.sqrt (2 * Real.log (2 * (K : ℝ)))) := by
        rw [div_div]
    _ ≤ (rademacherExpect Y) ^ 2 / rademacherExpect M := hdiv
    _ ≤ rademacherExpect (fun z => Y z ^ 2 / M z) := hcs

/-- **Proposition S2(2)** (`eq:rank_kl_lower`): Explicit global `1 / 24` KL lower bound for any
`K > d_key + 1`, `β > 0`, key matrix `K_act : Matrix (Fin K) (Fin d_key) ℝ`, static bias `b`,
and arbitrary query map `q_query : (Fin K → Bool) → Fin d_key → ℝ`. -/
theorem rank_obstruction_kl_lower {K d_key : ℕ} (hK_gt : d_key + 1 < K)
    {β : ℝ} (hβ : 0 < β)
    (K_act : Matrix (Fin K) (Fin d_key) ℝ) (b : Fin K → ℝ)
    (q_query : (Fin K → Bool) → Fin d_key → ℝ) :
    let qBar := fun z => softmax (fun u => b u + (K_act.mulVec (q_query z)) u)
    0 < (β * min 1 (β / 2) * Real.exp (-β)) /
          (24 * (1 + Real.sqrt (2 * Real.log (2 * (K : ℝ))))) *
          (((K - 1 - d_key : ℕ) : ℝ) / (K : ℝ)) ∧
    (β * min 1 (β / 2) * Real.exp (-β)) /
        (24 * (1 + Real.sqrt (2 * Real.log (2 * (K : ℝ))))) *
        (((K - 1 - d_key : ℕ) : ℝ) / (K : ℝ)) ≤
      rademacherExpect (fun z => klDiv (targetDist β z) (qBar z)) := by
  intro qBar
  have hK : 0 < K := by omega
  have hK_pos : (0 : ℝ) < K := Nat.cast_pos.mpr hK
  have hgap_pos : (0 : ℝ) < (K - 1 - d_key : ℕ) := by
    exact_mod_cast (show 0 < K - 1 - d_key by omega)
  have hden_pos : 0 < 1 + Real.sqrt (2 * Real.log (2 * (K : ℝ))) := by
    linarith [Real.sqrt_nonneg (2 * Real.log (2 * (K : ℝ)))]
  have hmin_pos : 0 < min (1 : ℝ) (β / 2) := lt_min zero_lt_one (by linarith)
  have hpos : 0 < (β * min 1 (β / 2) * Real.exp (-β)) /
      (24 * (1 + Real.sqrt (2 * Real.log (2 * (K : ℝ))))) *
      (((K - 1 - d_key : ℕ) : ℝ) / (K : ℝ)) := by
    positivity
  refine ⟨hpos, ?_⟩
  set S := perpSubspace K_act
  set α : ℝ := min (1 / 2 : ℝ) (β / 4) * Real.exp (-β)
  have hα_pos : 0 < α := by
    have : 0 < min (1 / 2 : ℝ) (β / 4) := lt_min (by norm_num) (by linarith)
    positivity
  have hα_le_half : α ≤ (1 / 2 : ℝ) * Real.exp (-β) :=
    mul_le_mul_of_nonneg_right (min_le_left _ _) (le_of_lt (Real.exp_pos _))
  have hα_exp_le : α * Real.exp β ≤ β / 4 := by
    have hmul : α * Real.exp β = min (1 / 2 : ℝ) (β / 4) := by
      dsimp [α]
      rw [mul_assoc, ← Real.exp_add, neg_add_cancel, Real.exp_zero, mul_one]
    rw [hmul]
    exact min_le_right _ _
  set M : (Fin K → Bool) → ℝ := fun z => max 1 (maxAbsCoord hK (projOp S (rademacherVec z)))
  have hM_ge_one : ∀ z, 1 ≤ M z := fun z => le_max_left _ _
  have hM_pos : ∀ z, 0 < M z := fun z => lt_of_lt_of_le zero_lt_one (hM_ge_one z)
  have hM_even : ∀ z, M (flipBool z) = M z := by
    intro z
    dsimp [M]
    rw [rademacherVec_flipBool, projOp_neg, maxAbsCoord_neg]
  set δVec : (Fin K → Bool) → EuclideanSpace ℝ (Fin K) :=
    fun z => (-(α / ((K : ℝ) * M z))) • projOp S (rademacherVec z)
  set δ : (Fin K → Bool) → (Fin K → ℝ) := fun z u => (δVec z) u
  have hδ_mem : ∀ z, δVec z ∈ S := fun z => Submodule.smul_mem S _ (projOp_mem S _)
  have hδ_sum : ∀ z, ∑ u : Fin K, δ z u = 0 := fun z =>
    (mem_zeroSumSubspace_iff (δVec z)).mp (perpSubspace_le_zeroSumSubspace K_act (hδ_mem z))
  have hδ_odd : ∀ z u, δ (flipBool z) u = - δ z u := by
    intro z u
    have hvec : δVec (flipBool z) = - δVec z := by
      dsimp [δVec]
      rw [hM_even z, rademacherVec_flipBool, projOp_neg, smul_neg]
    simpa [δ] using congrArg (fun x : EuclideanSpace ℝ (Fin K) => x u) hvec
  have hδ_bound : ∀ z u, |δ z u| ≤ targetDist β z u / 2 := by
    intro z u
    have hcoord : |δ z u| = (α / ((K : ℝ) * M z)) * |(projOp S (rademacherVec z)) u| := by
      dsimp [δ, δVec]
      rw [abs_mul, abs_neg, abs_of_pos (div_pos hα_pos (mul_pos hK_pos (hM_pos z)))]
    rw [hcoord]
    have hmax_le : |(projOp S (rademacherVec z)) u| ≤ M z :=
      (le_maxAbsCoord hK _ u).trans (le_max_right _ _)
    have h1 : (α / ((K : ℝ) * M z)) * |(projOp S (rademacherVec z)) u| ≤ α / (K : ℝ) := by
      calc (α / ((K : ℝ) * M z)) * |(projOp S (rademacherVec z)) u|
          ≤ (α / ((K : ℝ) * M z)) * M z :=
            mul_le_mul_of_nonneg_left hmax_le
              (le_of_lt (div_pos hα_pos (mul_pos hK_pos (hM_pos z))))
        _ = α / (K : ℝ) := by field_simp [ne_of_gt hK_pos, ne_of_gt (hM_pos z)]
    have h2 : α / (K : ℝ) ≤ (Real.exp (-β) / (K : ℝ)) / 2 := by
      rw [div_div, div_le_div_iff₀ hK_pos (by positivity)]
      nlinarith
    have h3 := targetDist_ge hK (le_of_lt hβ) z u
    linarith
  -- Pointwise KL lower bound via duality + Taylor
  have hpt : ∀ z : Fin K → Bool,
      (α * β / (4 * (K : ℝ))) * (‖projOp S (rademacherVec z)‖ ^ 2 / M z) +
          ∑ u : Fin K, δ z u * b u ≤
        klDiv (targetDist β z) (qBar z) := by
    intro z
    set w : Fin K → ℝ := fun u => targetDist β z u + δ z u
    have hw_nonneg : ∀ u, 0 ≤ w u := by
      intro u
      have habs := abs_le.mp (hδ_bound z u)
      have hp := targetDist_pos hK β z u
      dsimp [w]; linarith
    have hw_sum : ∑ u : Fin K, w u = 1 := by
      dsimp [w]
      rw [Finset.sum_add_distrib, targetDist_sum_eq_one hK β z, hδ_sum z, add_zero]
    have horth : ∑ u : Fin K, (w u - targetDist β z u) * (K_act.mulVec (q_query z)) u = 0 := by
      have hdiff : ∀ u, w u - targetDist β z u = δ z u := fun u => by dsimp [w]; ring
      simp only [hdiff]
      exact inner_zero_of_mem_perp_of_mem_ambient (hδ_mem z)
        (colSubspace_le_ambientSubspace K_act (mulVec_mem_colSubspace K_act (q_query z)))
    have hdual := klDiv_softmax_duality_ge hK (b := b)
      (fun u => le_of_lt (targetDist_pos hK β z u)) (targetDist_sum_eq_one hK β z)
      hw_nonneg hw_sum horth
    have hdiff_b : ∑ u : Fin K, (w u - targetDist β z u) * b u = ∑ u : Fin K, δ z u * b u := by
      refine Finset.sum_congr rfl fun u _ => by dsimp [w]; ring
    rw [hdiff_b] at hdual
    have htaylor := shannonEntropy_targetDist_taylor hK β z (hδ_bound z) (hδ_sum z)
    -- Compute linear term: - (β / 2) ⟨ξ, δ⟩ = (α β / (2 K M)) ‖P ξ‖^2
    have hlin : -(β / 2) * ∑ u : Fin K, rademacher z u * δ z u =
        (α * β / (2 * (K : ℝ) * M z)) * ‖projOp S (rademacherVec z)‖ ^ 2 := by
      have hinner : ∑ u : Fin K, rademacher z u * δ z u =
          -(α / ((K : ℝ) * M z)) * ‖projOp S (rademacherVec z)‖ ^ 2 := by
        rw [← projOp_inner_self S (rademacherVec z)]
        have hsum : ∑ u : Fin K, rademacher z u * δ z u =
            -(α / ((K : ℝ) * M z)) *
              ∑ u : Fin K, rademacher z u * (projOp S (rademacherVec z)) u := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun u _ => ?_
          dsimp [δ, δVec]
          ring
        rw [hsum]
        congr 1
        simp [EuclideanSpace.inner_eq_star_dotProduct, dotProduct, rademacherVec, mul_comm]
      rw [hinner]
      ring
    -- Bound quadratic term: ∑ δ_u^2 / p*_u ≤ (α^2 exp(β) / (K M)) ‖P ξ‖^2
    have hquad : ∑ u : Fin K, (δ z u) ^ 2 / targetDist β z u ≤
        (α ^ 2 * Real.exp β / ((K : ℝ) * M z)) * ‖projOp S (rademacherVec z)‖ ^ 2 := by
      have hterm : ∀ u : Fin K, (δ z u) ^ 2 / targetDist β z u ≤
          ((K : ℝ) * Real.exp β) * (δ z u) ^ 2 := by
        intro u
        have hp_lb := targetDist_ge hK (le_of_lt hβ) z u
        have hpos_lb : 0 < Real.exp (-β) / (K : ℝ) := by positivity
        have h1 : (δ z u) ^ 2 / targetDist β z u ≤ (δ z u) ^ 2 / (Real.exp (-β) / (K : ℝ)) :=
          div_le_div_of_nonneg_left (sq_nonneg _) hpos_lb hp_lb
        have heq : (δ z u) ^ 2 / (Real.exp (-β) / (K : ℝ)) =
            ((K : ℝ) * Real.exp β) * (δ z u) ^ 2 := by
          rw [Real.exp_neg]
          field_simp [ne_of_gt hK_pos, ne_of_gt (Real.exp_pos β)]
        linarith
      have hsum_sq : ∑ u : Fin K, (δ z u) ^ 2 =
          (α / ((K : ℝ) * M z)) ^ 2 * ‖projOp S (rademacherVec z)‖ ^ 2 := by
        have hnorm : ‖projOp S (rademacherVec z)‖ ^ 2 =
            ∑ u : Fin K, ((projOp S (rademacherVec z)) u) ^ 2 := by
          rw [← real_inner_self_eq_norm_sq, EuclideanSpace.inner_eq_star_dotProduct, star_trivial,
            dotProduct]
          simp [sq]
        rw [hnorm, Finset.mul_sum]
        refine Finset.sum_congr rfl fun u _ => ?_
        dsimp [δ, δVec]
        ring
      calc ∑ u : Fin K, (δ z u) ^ 2 / targetDist β z u
          ≤ ∑ u : Fin K, ((K : ℝ) * Real.exp β) * (δ z u) ^ 2 :=
            Finset.sum_le_sum fun u _ => hterm u
        _ = ((K : ℝ) * Real.exp β) * ∑ u : Fin K, (δ z u) ^ 2 := by rw [← Finset.mul_sum]
        _ = (α ^ 2 * Real.exp β / ((K : ℝ) * (M z) ^ 2)) * ‖projOp S (rademacherVec z)‖ ^ 2 := by
            rw [hsum_sq]; field_simp [ne_of_gt hK_pos, ne_of_gt (hM_pos z)]
        _ ≤ (α ^ 2 * Real.exp β / ((K : ℝ) * M z)) * ‖projOp S (rademacherVec z)‖ ^ 2 := by
            refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
            refine div_le_div_of_nonneg_left (by positivity) (mul_pos hK_pos (hM_pos z)) ?_
            have := hM_ge_one z
            exact mul_le_mul_of_nonneg_left (by nlinarith) (le_of_lt hK_pos)
    have hcoeff : α * β / (4 * (K : ℝ)) * (‖projOp S (rademacherVec z)‖ ^ 2 / M z) ≤
        (α * β / (2 * (K : ℝ) * M z)) * ‖projOp S (rademacherVec z)‖ ^ 2 -
          (α ^ 2 * Real.exp β / ((K : ℝ) * M z)) * ‖projOp S (rademacherVec z)‖ ^ 2 := by
      have hdiff_c : (α * β / (2 * (K : ℝ) * M z)) - (α ^ 2 * Real.exp β / ((K : ℝ) * M z)) =
          (α / ((K : ℝ) * M z)) * (β / 2 - α * Real.exp β) := by
        field_simp [ne_of_gt hK_pos, ne_of_gt (hM_pos z)]
      have hlhs : α * β / (4 * (K : ℝ)) * (‖projOp S (rademacherVec z)‖ ^ 2 / M z) =
          (α / ((K : ℝ) * M z)) * (β / 4) * ‖projOp S (rademacherVec z)‖ ^ 2 := by
        field_simp [ne_of_gt hK_pos, ne_of_gt (hM_pos z)]
      have hrhs : (α * β / (2 * (K : ℝ) * M z)) * ‖projOp S (rademacherVec z)‖ ^ 2 -
          (α ^ 2 * Real.exp β / ((K : ℝ) * M z)) * ‖projOp S (rademacherVec z)‖ ^ 2 =
          (α / ((K : ℝ) * M z)) * (β / 2 - α * Real.exp β) * ‖projOp S (rademacherVec z)‖ ^ 2 := by
        rw [← sub_mul, hdiff_c]
      rw [hlhs, hrhs]
      refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
      refine mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    linarith
  -- Take expectation over z and combine with ratio bound + dim(S) ≥ K - 1 - d_key
  have hE := rademacherExpect_mono hpt
  rw [rademacherExpect_add, rademacherExpect_const_mul,
    rademacherExpect_odd_inner_eq_zero δ hδ_odd b, add_zero] at hE
  have hratio := rademacherExpect_proj_ratio_ge hK S
  have hdim_ge : ((K - 1 - d_key : ℕ) : ℝ) ≤ (Module.finrank ℝ S : ℝ) := by
    exact_mod_cast finrank_perpSubspace_ge K_act
  have hmin_half : min (1 / 2 : ℝ) (β / 4) = (1 / 2 : ℝ) * min 1 (β / 2) := by
    rw [mul_min_of_nonneg _ _ (by norm_num : (0 : ℝ) ≤ 1 / 2)]
    norm_num
    congr 1; ring
  have hstep1 :
      (α * β / (4 * (K : ℝ))) *
        ((Module.finrank ℝ S : ℝ) / (3 * (1 + Real.sqrt (2 * Real.log (2 * (K : ℝ)))))) ≤
      rademacherExpect (fun z => klDiv (targetDist β z) (qBar z)) :=
    (mul_le_mul_of_nonneg_left hratio (by positivity)).trans hE
  have hstep2 :
      (α * β / (4 * (K : ℝ))) *
        (((K - 1 - d_key : ℕ) : ℝ) / (3 * (1 + Real.sqrt (2 * Real.log (2 * (K : ℝ)))))) ≤
      (α * β / (4 * (K : ℝ))) *
        ((Module.finrank ℝ S : ℝ) / (3 * (1 + Real.sqrt (2 * Real.log (2 * (K : ℝ)))))) := by
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    exact div_le_div_of_nonneg_right hdim_ge (by positivity)
  have halg :
      (β * min 1 (β / 2) * Real.exp (-β)) /
        (24 * (1 + Real.sqrt (2 * Real.log (2 * (K : ℝ))))) *
        (((K - 1 - d_key : ℕ) : ℝ) / (K : ℝ)) =
      (α * β / (4 * (K : ℝ))) *
        (((K - 1 - d_key : ℕ) : ℝ) / (3 * (1 + Real.sqrt (2 * Real.log (2 * (K : ℝ)))))) := by
    dsimp [α]
    rw [hmin_half]
    field_simp [ne_of_gt hK_pos, ne_of_gt hden_pos]
    ring
  rw [halg]
  exact hstep2.trans hstep1

/-! ### Part (2e): LP Duality, Cover Sign Counting, and Scale-Free Constant `κ(β) > 0` -/

/-- The `ℓ_1` space `PiLp 1 (fun _ : Fin K => ℝ)` used for Hahn–Banach / LP duality. -/
private abbrev L1Space (K : ℕ) := PiLp 1 (fun _ : Fin K => ℝ)

private lemma l1Space_norm_eq {K : ℕ} (x : L1Space K) :
    ‖x‖ = ∑ i : Fin K, |x.ofLp i| := by
  rw [PiLp.norm_eq_sum (by norm_num : (0 : ℝ) < (1 : ENNReal).toReal)]
  simp

/-- **Hahn–Banach / LP duality** on `(ℝ^K, ‖·‖_1)`: for any subspace
`U ⊆ EuclideanSpace ℝ (Fin K)` and any `ξ : Fin K → ℝ`, there exists `u ∈ U⊥` with
`∀ i, |u i| ≤ 1` attaining `∑ i, u i * ξ i = inf_{v ∈ U} ∑ i, |ξ i - v i|`. -/
theorem exists_dual_linf_unit_l1_dist {K : ℕ} (U : Submodule ℝ (EuclideanSpace ℝ (Fin K)))
    (ξ : Fin K → ℝ) :
    ∃ u : EuclideanSpace ℝ (Fin K),
      u ∈ Uᗮ ∧
      (∀ i : Fin K, |u i| ≤ 1) ∧
      (∀ w ∈ Uᗮ, (∀ i : Fin K, |w i| ≤ 1) →
        ∑ i : Fin K, w i * ξ i ≤ ∑ i : Fin K, u i * ξ i) ∧
      (∀ v ∈ U, ∑ i : Fin K, u i * ξ i ≤ ∑ i : Fin K, |ξ i - v i|) ∧
      (∀ t : ℝ, (∀ v ∈ U, t ≤ ∑ i : Fin K, |ξ i - v i|) → t ≤ ∑ i : Fin K, u i * ξ i) := by
  let U1 : Submodule ℝ (L1Space K) :=
    { carrier := { x : L1Space K | WithLp.toLp 2 x.ofLp ∈ U }
      zero_mem' := by simp
      add_mem' := fun hx hy => by simpa using U.add_mem hx hy
      smul_mem' := fun c _ hx => by simpa using U.smul_mem c hx }
  let ξ1 : L1Space K := WithLp.toLp 1 ξ
  let Sdist : Set ℝ := { r : ℝ | ∃ v ∈ U1, r = ‖ξ1 - v‖ }
  have hS_ne : Sdist.Nonempty := ⟨‖ξ1 - 0‖, 0, U1.zero_mem, rfl⟩
  have hS_bdd : BddBelow Sdist := ⟨0, by rintro r ⟨v, _, rfl⟩; exact norm_nonneg _⟩
  set d : ℝ := sInf Sdist
  have hd_le : ∀ v ∈ U1, d ≤ ‖ξ1 - v‖ := fun v hv => csInf_le hS_bdd ⟨v, hv, rfl⟩
  have hle_d : ∀ t : ℝ, (∀ v ∈ U1, t ≤ ‖ξ1 - v‖) → t ≤ d := by
    intro t ht
    refine le_csInf hS_ne ?_
    rintro r ⟨v, hv, rfl⟩
    exact ht v hv
  have hd_nonneg : 0 ≤ d := hle_d 0 (fun v _ => norm_nonneg _)
  have hweak : ∀ w ∈ Uᗮ, (∀ i : Fin K, |w i| ≤ 1) → ∑ i : Fin K, w i * ξ i ≤ d := by
    intro w hw hwinf
    refine hle_d _ fun v hv => ?_
    have hv2 : WithLp.toLp 2 v.ofLp ∈ U := hv
    have horth : ∑ i : Fin K, w i * v.ofLp i = 0 := by
      have h := hw (WithLp.toLp 2 v.ofLp) hv2
      simpa [EuclideanSpace.inner_eq_star_dotProduct, dotProduct, mul_comm] using h
    rw [l1Space_norm_eq]
    have hdiff : ∑ i : Fin K, w i * ξ i = ∑ i : Fin K, w i * (ξ i - v.ofLp i) := by
      have hsub : ∑ i : Fin K, w i * (ξ i - v.ofLp i) =
          (∑ i : Fin K, w i * ξ i) - ∑ i : Fin K, w i * v.ofLp i := by
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun i _ => by ring
      linarith
    rw [hdiff]
    refine Finset.sum_le_sum fun i _ => ?_
    calc w i * (ξ i - v.ofLp i)
        ≤ |w i * (ξ i - v.ofLp i)| := le_abs_self _
      _ = |w i| * |ξ i - v.ofLp i| := abs_mul _ _
      _ ≤ 1 * |ξ i - v.ofLp i| := mul_le_mul_of_nonneg_right (hwinf i) (abs_nonneg _)
      _ = |(ξ1 - v).ofLp i| := by simp [ξ1]
  have hnorm_conv : ∀ v : EuclideanSpace ℝ (Fin K),
      ‖ξ1 - WithLp.toLp 1 v.ofLp‖ = ∑ i : Fin K, |ξ i - v i| := by
    intro v
    rw [l1Space_norm_eq]
    rfl
  by_cases hmem : ξ1 ∈ U1
  · have hd0 : d = 0 := by
      have h1 : d ≤ ‖ξ1 - ξ1‖ := hd_le ξ1 hmem
      simp only [sub_self, norm_zero] at h1
      linarith
    refine ⟨0, Uᗮ.zero_mem, fun _ => by simp, ?_, ?_, ?_⟩
    · intro w hw hwinf
      simpa [hd0] using hweak w hw hwinf
    · intro v _
      simp only [PiLp.zero_apply, zero_mul, Finset.sum_const_zero]
      exact Finset.sum_nonneg fun i _ => abs_nonneg _
    · intro t ht
      simp only [PiLp.zero_apply, zero_mul, Finset.sum_const_zero]
      have : t ≤ d := hle_d t fun v hv => by
        rw [l1Space_norm_eq]
        exact ht (WithLp.toLp 2 v.ofLp) hv
      linarith
  · -- Hahn–Banach extension from `P1 = U1 ⊔ span{ξ1}` to `L1Space K`
    let P1 : Submodule ℝ (L1Space K) := U1 ⊔ Submodule.span ℝ ({ξ1} : Set (L1Space K))
    have hdecomp : ∀ y : P1, ∃ c : ℝ, ∃ v ∈ U1, (y : L1Space K) = v + c • ξ1 := by
      intro y
      rcases Submodule.mem_sup.mp y.2 with ⟨v, hv, z, hz, hyz⟩
      rcases Submodule.mem_span_singleton.mp hz with ⟨c, rfl⟩
      exact ⟨c, v, hv, hyz.symm⟩
    have huniq : ∀ {v₁ v₂ : L1Space K} {c₁ c₂ : ℝ},
        v₁ ∈ U1 → v₂ ∈ U1 → v₁ + c₁ • ξ1 = v₂ + c₂ • ξ1 → c₁ = c₂ := by
      intro v₁ v₂ c₁ c₂ hv₁ hv₂ heq
      by_contra hne
      have hsub : (c₁ - c₂) • ξ1 = v₂ - v₁ := by
        rw [sub_smul]
        calc c₁ • ξ1 - c₂ • ξ1
            = (v₁ + c₁ • ξ1) - v₁ - c₂ • ξ1 := by abel
          _ = (v₂ + c₂ • ξ1) - v₁ - c₂ • ξ1 := by rw [heq]
          _ = v₂ - v₁ := by abel
      have hξ_eq : ξ1 = (c₁ - c₂)⁻¹ • (v₂ - v₁) := by
        rw [← hsub, smul_smul, inv_mul_cancel₀ (sub_ne_zero.mpr hne), one_smul]
      exact hmem (hξ_eq ▸ U1.smul_mem _ (U1.sub_mem hv₂ hv₁))
    let coeff : P1 → ℝ := fun y => (hdecomp y).choose
    have hcoeff_spec : ∀ y : P1, ∃ v ∈ U1, (y : L1Space K) = v + coeff y • ξ1 :=
      fun y => (hdecomp y).choose_spec
    have hcoeff_eq : ∀ (y : P1) (v : L1Space K) (c : ℝ),
        v ∈ U1 → (y : L1Space K) = v + c • ξ1 → coeff y = c := by
      intro y v c hv heq
      rcases hcoeff_spec y with ⟨v', hv', heq'⟩
      exact huniq hv' hv (heq'.symm.trans heq)
    let f0_lin : P1 →ₗ[ℝ] ℝ :=
      { toFun := fun y => coeff y * d
        map_add' := fun x y => by
          rcases hcoeff_spec x with ⟨vx, hvx, hx⟩
          rcases hcoeff_spec y with ⟨vy, hvy, hy⟩
          have hxy : ((x + y : P1) : L1Space K) = (vx + vy) + (coeff x + coeff y) • ξ1 := by
            simp only [Submodule.coe_add, hx, hy, add_smul]
            abel
          rw [hcoeff_eq (x + y) (vx + vy) (coeff x + coeff y) (U1.add_mem hvx hvy) hxy]
          ring
        map_smul' := fun r x => by
          rcases hcoeff_spec x with ⟨vx, hvx, hx⟩
          have hrx : ((r • x : P1) : L1Space K) = (r • vx) + (r * coeff x) • ξ1 := by
            simp only [SetLike.val_smul, hx, smul_add, smul_smul]
          rw [hcoeff_eq (r • x) (r • vx) (r * coeff x) (U1.smul_mem r hvx) hrx]
          simp [mul_assoc] }
    have hf0_bound : ∀ y : P1, ‖f0_lin y‖ ≤ 1 * ‖y‖ := by
      intro y
      rcases hcoeff_spec y with ⟨v, hv, hy⟩
      simp only [f0_lin, LinearMap.coe_mk, AddHom.coe_mk, Real.norm_eq_abs, one_mul,
        abs_mul, abs_of_nonneg hd_nonneg]
      by_cases hc : coeff y = 0
      · simp [hc]
      · have hvec : (y : L1Space K) = coeff y • (ξ1 - (-(coeff y)⁻¹ • v)) := by
          rw [hy, smul_sub, neg_smul, smul_neg, smul_smul, mul_inv_cancel₀ hc, one_smul]
          abel
        have hmem_v : -(coeff y)⁻¹ • v ∈ U1 := U1.smul_mem _ hv
        have hd_le' := hd_le (-(coeff y)⁻¹ • v) hmem_v
        have hynorm : ‖y‖ = |coeff y| * ‖ξ1 - (-(coeff y)⁻¹ • v)‖ := by
          change ‖(y : L1Space K)‖ = _
          rw [hvec, norm_smul, Real.norm_eq_abs]
        rw [hynorm]
        exact mul_le_mul_of_nonneg_left hd_le' (abs_nonneg _)
    let f0 : StrongDual ℝ P1 := f0_lin.mkContinuous 1 hf0_bound
    have hf0_norm : ‖f0‖ ≤ 1 := f0_lin.mkContinuous_norm_le zero_le_one hf0_bound
    obtain ⟨g, hg_ext, hg_norm⟩ := exists_extension_norm_eq P1 f0
    let e1 : Fin K → L1Space K :=
      fun i => WithLp.toLp 1 (fun j : Fin K => if j = i then (1 : ℝ) else 0)
    have he1_norm : ∀ i : Fin K, ‖e1 i‖ = 1 := by
      intro i
      rw [l1Space_norm_eq]
      have hterm : ∀ j : Fin K, |(e1 i).ofLp j| = if j = i then 1 else 0 := by
        intro j; dsimp [e1]; split_ifs <;> norm_num
      simp [hterm]
    let u : EuclideanSpace ℝ (Fin K) := WithLp.toLp 2 (fun i : Fin K => g (e1 i))
    have hu_inf : ∀ i : Fin K, |u i| ≤ 1 := by
      intro i
      have h1 : |g (e1 i)| ≤ ‖g‖ * ‖e1 i‖ := by
        simpa [Real.norm_eq_abs] using g.le_opNorm (e1 i)
      rw [hg_norm, he1_norm i, mul_one] at h1
      exact h1.trans hf0_norm
    have hg_sum : ∀ x : L1Space K, g x = ∑ i : Fin K, u i * x.ofLp i := by
      intro x
      have hx : x = ∑ i : Fin K, x.ofLp i • e1 i := by
        ext j
        simp [e1, WithLp.ofLp_sum, WithLp.ofLp_smul]
      conv_lhs => rw [hx]
      rw [map_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [map_smul, smul_eq_mul, mul_comm]
    have hu_orth : u ∈ Uᗮ := by
      intro v hv
      let v1 : L1Space K := WithLp.toLp 1 v.ofLp
      have hv1 : v1 ∈ U1 := hv
      have hv1_P : v1 ∈ P1 := Submodule.mem_sup_left hv1
      have hc0 : coeff ⟨v1, hv1_P⟩ = 0 :=
        hcoeff_eq ⟨v1, hv1_P⟩ v1 0 hv1 (by simp)
      have hgv : g v1 = 0 := by
        rw [hg_ext ⟨v1, hv1_P⟩]
        simp [f0, f0_lin, hc0]
      rw [hg_sum v1] at hgv
      simpa [EuclideanSpace.inner_eq_star_dotProduct, dotProduct, v1, mul_comm] using hgv
    have hu_val : ∑ i : Fin K, u i * ξ i = d := by
      have hξ_P : ξ1 ∈ P1 := Submodule.mem_sup_right (Submodule.subset_span (Set.mem_singleton _))
      have hc1 : coeff ⟨ξ1, hξ_P⟩ = 1 :=
        hcoeff_eq ⟨ξ1, hξ_P⟩ 0 1 U1.zero_mem (by simp)
      have hgξ : g ξ1 = d := by
        rw [hg_ext ⟨ξ1, hξ_P⟩]
        simp [f0, f0_lin, hc1]
      rw [← hgξ, hg_sum ξ1]
    refine ⟨u, hu_orth, hu_inf, ?_, ?_, ?_⟩
    · intro w hw hwinf
      rw [hu_val]
      exact hweak w hw hwinf
    · intro v hv
      rw [hu_val, ← hnorm_conv v]
      exact hd_le (WithLp.toLp 1 v.ofLp) hv
    · intro t ht
      rw [hu_val]
      refine hle_d t fun v hv => ?_
      rw [l1Space_norm_eq]
      exact ht (WithLp.toLp 2 v.ofLp) hv

/-- Symmetrized (odd) Hahn–Banach / LP dual maximizer `u* : (Fin K → Bool) → U⊥`. -/
theorem exists_odd_dual_linf_maximizer {K : ℕ} (U : Submodule ℝ (EuclideanSpace ℝ (Fin K))) :
    ∃ uStar : (Fin K → Bool) → EuclideanSpace ℝ (Fin K),
      (∀ z, uStar z ∈ Uᗮ) ∧
      (∀ z i, |uStar z i| ≤ 1) ∧
      (∀ z i, uStar (flipBool z) i = - uStar z i) ∧
      (∀ z, ∀ w ∈ Uᗮ, (∀ i, |w i| ≤ 1) →
        ∑ i : Fin K, w i * rademacher z i ≤ ∑ i : Fin K, uStar z i * rademacher z i) ∧
      (∀ z, ∀ t : ℝ, (∀ v ∈ U, t ≤ ∑ i : Fin K, |rademacher z i - v i|) →
        t ≤ ∑ i : Fin K, uStar z i * rademacher z i) := by
  have hex : ∀ z : Fin K → Bool,
      ∃ u : EuclideanSpace ℝ (Fin K),
        u ∈ Uᗮ ∧
        (∀ i : Fin K, |u i| ≤ 1) ∧
        (∀ w ∈ Uᗮ, (∀ i : Fin K, |w i| ≤ 1) →
          ∑ i : Fin K, w i * rademacher z i ≤ ∑ i : Fin K, u i * rademacher z i) ∧
        (∀ v ∈ U, ∑ i : Fin K, u i * rademacher z i ≤ ∑ i : Fin K, |rademacher z i - v i|) ∧
        (∀ t : ℝ, (∀ v ∈ U, t ≤ ∑ i : Fin K, |rademacher z i - v i|) →
          t ≤ ∑ i : Fin K, u i * rademacher z i) :=
    fun z => exists_dual_linf_unit_l1_dist U (rademacher z)
  let u0 : (Fin K → Bool) → EuclideanSpace ℝ (Fin K) := fun z => (hex z).choose
  have hu0 : ∀ z, u0 z ∈ Uᗮ ∧ (∀ i, |u0 z i| ≤ 1) ∧
      (∀ w ∈ Uᗮ, (∀ i, |w i| ≤ 1) →
        ∑ i, w i * rademacher z i ≤ ∑ i, u0 z i * rademacher z i) ∧
      (∀ v ∈ U, ∑ i, u0 z i * rademacher z i ≤ ∑ i, |rademacher z i - v i|) ∧
      (∀ t : ℝ, (∀ v ∈ U, t ≤ ∑ i, |rademacher z i - v i|) →
        t ≤ ∑ i, u0 z i * rademacher z i) := fun z => (hex z).choose_spec
  let uStar : (Fin K → Bool) → EuclideanSpace ℝ (Fin K) :=
    fun z => (1 / 2 : ℝ) • (u0 z - u0 (flipBool z))
  -- Value symmetry: `⟨u0 (flipBool z), ξ (flipBool z)⟩ = ⟨u0 z, ξ z⟩`
  have hval_symm : ∀ z : Fin K → Bool,
      ∑ i : Fin K, u0 (flipBool z) i * rademacher (flipBool z) i =
        ∑ i : Fin K, u0 z i * rademacher z i := by
    intro z
    have h1 : ∑ i : Fin K, u0 z i * rademacher z i ≤
        ∑ i : Fin K, u0 (flipBool z) i * rademacher (flipBool z) i := by
      refine (hu0 (flipBool z)).2.2.2.2 _ fun v hv => ?_
      have hnegv : -v ∈ U := U.neg_mem hv
      have hle := (hu0 z).2.2.2.1 (-v) hnegv
      refine hle.trans (le_of_eq ?_)
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [rademacher_flipBool z i]
      have : -(rademacher z i) - v i = -(rademacher z i - (-v) i) := by
        simp; ring
      rw [this, abs_neg]
    have h2 : ∑ i : Fin K, u0 (flipBool z) i * rademacher (flipBool z) i ≤
        ∑ i : Fin K, u0 z i * rademacher z i := by
      refine (hu0 z).2.2.2.2 _ fun v hv => ?_
      have hnegv : -v ∈ U := U.neg_mem hv
      have hle := (hu0 (flipBool z)).2.2.2.1 (-v) hnegv
      refine hle.trans (le_of_eq ?_)
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [rademacher_flipBool z i]
      have : -(rademacher z i) - (-v) i = -(rademacher z i - v i) := by
        simp; ring
      rw [this, abs_neg]
    linarith
  have hstar_val : ∀ z : Fin K → Bool,
      ∑ i : Fin K, uStar z i * rademacher z i = ∑ i : Fin K, u0 z i * rademacher z i := by
    intro z
    have hsplit : ∑ i : Fin K, uStar z i * rademacher z i =
        (1 / 2 : ℝ) * ((∑ i : Fin K, u0 z i * rademacher z i) +
          ∑ i : Fin K, u0 (flipBool z) i * rademacher (flipBool z) i) := by
      rw [← Finset.sum_add_distrib, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [rademacher_flipBool z i]
      dsimp [uStar]
      ring
    rw [hsplit, hval_symm z]
    ring
  refine ⟨uStar, ?_, ?_, ?_, ?_, ?_⟩
  · intro z
    exact Uᗮ.smul_mem _ (Uᗮ.sub_mem (hu0 z).1 (hu0 (flipBool z)).1)
  · intro z i
    have h1 := (hu0 z).2.1 i
    have h2 := (hu0 (flipBool z)).2.1 i
    dsimp [uStar]
    rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
    have htri : |u0 z i - u0 (flipBool z) i| ≤ |u0 z i| + |u0 (flipBool z) i| := abs_sub _ _
    linarith
  · intro z i
    have hff : flipBool (flipBool z) = z := flipBool_involutive z
    dsimp [uStar]
    rw [hff]
    ring
  · intro z w hw hwinf
    rw [hstar_val z]
    exact (hu0 z).2.2.1 w hw hwinf
  · intro z t ht
    rw [hstar_val z]
    exact (hu0 z).2.2.2.2 t ht

/-! #### Zero-Coordinate Perturbation (`1 ∈ U`) and Realizable Sign Patterns -/

/-- The finite set of strict sign patterns `s : Fin K → Bool` realized by some `w ∈ U`. -/
noncomputable def realizableSigns {K : ℕ} (U : Submodule ℝ (EuclideanSpace ℝ (Fin K))) :
    Finset (Fin K → Bool) := by
  classical
  exact Finset.univ.filter fun s : Fin K → Bool =>
    ∃ w ∈ U, ∀ i : Fin K, (s i = true → 0 < w i) ∧ (s i = false → w i < 0)

/-- Hamming distance between two Boolean vectors of length `K`. -/
def hammingDist {K : ℕ} (z s : Fin K → Bool) : ℕ :=
  (Finset.univ.filter fun i : Fin K => z i ≠ s i).card

/-- Perturbing any `v ∈ U` along `onesVec K ∈ U` removes zero coordinates without increasing
the Hamming-distance lower bound on `‖ξ(z) - v‖_1`. -/
lemma exists_realizableSign_hammingDist_le_l1 {K : ℕ}
    {U : Submodule ℝ (EuclideanSpace ℝ (Fin K))} (hones : onesVec K ∈ U)
    (z : Fin K → Bool) {v : EuclideanSpace ℝ (Fin K)} (hv : v ∈ U) :
    ∃ s ∈ realizableSigns U, (hammingDist z s : ℝ) ≤ ∑ i : Fin K, |rademacher z i - v i| := by
  classical
  let NZ : Finset (Fin K) := Finset.univ.filter (fun i : Fin K => v i ≠ 0)
  let ε : ℝ := if h : NZ.Nonempty then (NZ.inf' h (fun i => |v i|)) / 2 else 1
  have hε_pos : 0 < ε := by
    dsimp [ε]
    split_ifs with h
    · have hinf : 0 < NZ.inf' h (fun i => |v i|) := by
        rw [Finset.lt_inf'_iff]
        intro i hi
        exact abs_pos.mpr (Finset.mem_filter.mp hi).2
      linarith
    · norm_num
  have hε_lt : ∀ i : Fin K, v i ≠ 0 → ε < |v i| := by
    intro i hi
    have hi_mem : i ∈ NZ := Finset.mem_filter.mpr ⟨Finset.mem_univ i, hi⟩
    have hne : NZ.Nonempty := ⟨i, hi_mem⟩
    simp only [ε, hne, ↓reduceDIte]
    have hle : NZ.inf' hne (fun j => |v j|) ≤ |v i| := Finset.inf'_le (fun j => |v j|) hi_mem
    have hpos : 0 < |v i| := abs_pos.mpr hi
    linarith
  let w : EuclideanSpace ℝ (Fin K) := v + ε • onesVec K
  have hw_mem : w ∈ U := U.add_mem hv (U.smul_mem ε hones)
  let s : Fin K → Bool := fun i => decide (0 < w i)
  have hw_coord : ∀ i : Fin K, w i = v i + ε := by
    intro i; simp [w, onesVec]
  have hs_real : s ∈ realizableSigns U := by
    unfold realizableSigns
    rw [Finset.mem_filter]
    refine ⟨Finset.mem_univ s, w, hw_mem, fun i => ?_⟩
    constructor
    · intro hst
      exact of_decide_eq_true hst
    · intro hsf
      have hnot : ¬(0 < w i) := of_decide_eq_false hsf
      rw [hw_coord i] at hnot ⊢
      rcases lt_trichotomy (v i) 0 with hlt | h0 | hgt
      · have hlt' := hε_lt i (ne_of_lt hlt)
        rw [abs_of_neg hlt] at hlt'
        linarith
      · linarith
      · linarith
  refine ⟨s, hs_real, ?_⟩
  have hham : (hammingDist z s : ℝ) = ∑ i : Fin K, if z i ≠ s i then (1 : ℝ) else 0 := by
    unfold hammingDist
    rw [Finset.sum_boole]
  rw [hham]
  refine Finset.sum_le_sum fun i _ => ?_
  split_ifs with hne
  · rcases lt_trichotomy (v i) 0 with hlt | h0 | hgt
    · have hlt' := hε_lt i (ne_of_lt hlt)
      rw [abs_of_neg hlt] at hlt'
      have hwi : w i < 0 := by rw [hw_coord i]; linarith
      have hsi : s i = false := decide_eq_false (not_lt.mpr (le_of_lt hwi))
      have hzi : z i = true := by cases hzv : z i <;> simp_all
      have hrad : rademacher z i = 1 := by simp [rademacher, hzi]
      rw [hrad, abs_of_pos (by linarith)]
      linarith
    · rw [h0, sub_zero]
      unfold rademacher
      cases z i <;> norm_num
    · have hwi : 0 < w i := by rw [hw_coord i]; linarith
      have hsi : s i = true := decide_eq_true hwi
      have hzi : z i = false := by cases hzv : z i <;> simp_all
      have hrad : rademacher z i = -1 := by simp [rademacher, hzi]
      rw [hrad, abs_of_neg (by linarith)]
      linarith
  · exact abs_nonneg _

/-! #### Cover's Hyperplane Sign-Counting Theorem -/

/-- Cover's counting bound `2 * ∑_{j=0}^{D-1} C(K - 1, j)`. -/
def coverBound (K D : ℕ) : ℕ :=
  2 * ∑ j ∈ Finset.range D, Nat.choose (K - 1) j

lemma coverBound_mono_right {K D₁ D₂ : ℕ} (h : D₁ ≤ D₂) :
    coverBound K D₁ ≤ coverBound K D₂ := by
  unfold coverBound
  exact Nat.mul_le_mul_left 2
    (Finset.sum_le_sum_of_subset (Finset.range_mono h))

lemma coverBound_succ {K D : ℕ} (hK : 1 ≤ K) (hD : 1 ≤ D) :
    coverBound (K + 1) D = coverBound K D + coverBound K (D - 1) := by
  rcases Nat.exists_eq_succ_of_ne_zero (by omega : D ≠ 0) with ⟨d, rfl⟩
  unfold coverBound
  simp only [Nat.succ_eq_add_one, Nat.add_sub_cancel]
  have hKeq : K = (K - 1) + 1 := by omega
  have hsum : ∑ j ∈ Finset.range (d + 1), Nat.choose K j =
      (∑ j ∈ Finset.range (d + 1), Nat.choose (K - 1) j) +
      ∑ j ∈ Finset.range d, Nat.choose (K - 1) j := by
    rw [Finset.sum_range_succ', Finset.sum_range_succ' (f := fun j => Nat.choose (K - 1) j)]
    simp only [Nat.choose_zero_right]
    have hpascal : ∀ j ∈ Finset.range d,
        Nat.choose K (j + 1) = Nat.choose (K - 1) j + Nat.choose (K - 1) (j + 1) := by
      intro j _
      conv_lhs => rw [hKeq]
      exact Nat.choose_succ_succ (K - 1) j
    rw [Finset.sum_congr rfl hpascal, Finset.sum_add_distrib]
    omega
  rw [hsum]
  ring

/-- **Cover's hyperplane sign-counting theorem**: Any subspace `U ⊆ ℝ^K` (`K ≥ 1`) realizes at
most `2 * ∑_{j < dim U} C(K - 1, j)` strict sign patterns. -/
theorem cover_sign_count_le :
    ∀ {K : ℕ}, 1 ≤ K → ∀ (U : Submodule ℝ (EuclideanSpace ℝ (Fin K))),
      (realizableSigns U).card ≤ coverBound K (Module.finrank ℝ U) := by
  classical
  intro K hK
  induction K, hK using Nat.le_induction with
  | base =>
      intro U
      by_cases hD : Module.finrank ℝ U = 0
      · have hUbot : U = ⊥ := Submodule.finrank_eq_zero.mp hD
        have hempty : realizableSigns U = ∅ := by
          ext s
          simp only [realizableSigns, Finset.mem_filter, Finset.mem_univ, true_and,
            Finset.notMem_empty, iff_false, not_exists, not_and]
          intro w hw hall
          rw [hUbot, Submodule.mem_bot] at hw
          have h0 := hall 0
          rw [hw] at h0
          cases hs0 : s 0
          · have := h0.2 hs0; simp at this
          · have := h0.1 hs0; simp at this
        rw [hempty, Finset.card_empty]
        exact Nat.zero_le _
      · have hcard : (realizableSigns U).card ≤ 2 := by
          calc (realizableSigns U).card
              ≤ (Finset.univ : Finset (Fin 1 → Bool)).card := Finset.card_le_univ _
            _ = 2 := by simp
        have hcov : 2 ≤ coverBound 1 (Module.finrank ℝ U) := by
          calc 2 = coverBound 1 1 := by simp [coverBound]
            _ ≤ coverBound 1 (Module.finrank ℝ U) := coverBound_mono_right (by omega)
        exact hcard.trans hcov
  | succ K hK ih =>
      intro U
      by_cases hzero : ∀ w ∈ U, w (Fin.last K) = 0
      · have hempty : realizableSigns U = ∅ := by
          ext s
          simp only [realizableSigns, Finset.mem_filter, Finset.mem_univ, true_and,
            Finset.notMem_empty, iff_false, not_exists, not_and]
          intro w hw hall
          have hlast := hall (Fin.last K)
          rw [hzero w hw] at hlast
          cases hs : s (Fin.last K)
          · have := hlast.2 hs; linarith
          · have := hlast.1 hs; linarith
        rw [hempty, Finset.card_empty]
        exact Nat.zero_le _
      · push Not at hzero
        rcases hzero with ⟨w0, hw0_mem, hw0_ne⟩
        -- Projection onto first `K` coordinates
        let proj : EuclideanSpace ℝ (Fin (K + 1)) →ₗ[ℝ] EuclideanSpace ℝ (Fin K) :=
          { toFun := fun x => WithLp.toLp 2 (fun i : Fin K => x (Fin.castSucc i))
            map_add' := fun x y => by ext i; rfl
            map_smul' := fun c x => by ext i; rfl }
        -- Evaluation of the last coordinate on `U`
        let evalLast : U →ₗ[ℝ] ℝ :=
          { toFun := fun w => (w : EuclideanSpace ℝ (Fin (K + 1))) (Fin.last K)
            map_add' := fun x y => rfl
            map_smul' := fun c x => rfl }
        have hrange_top : LinearMap.range evalLast = ⊤ := by
          rw [eq_top_iff]
          intro r _
          refine ⟨(r / w0 (Fin.last K)) • ⟨w0, hw0_mem⟩, ?_⟩
          change (r / w0 (Fin.last K)) * w0 (Fin.last K) = r
          exact div_mul_cancel₀ r hw0_ne
        have hrn := LinearMap.finrank_range_add_finrank_ker evalLast
        rw [hrange_top, finrank_top, Module.finrank_self] at hrn
        have hD_pos : 1 ≤ Module.finrank ℝ U := by omega
        let U' : Submodule ℝ (EuclideanSpace ℝ (Fin K)) := U.map proj
        let U0 : Submodule ℝ (EuclideanSpace ℝ (Fin K)) :=
          ((LinearMap.ker evalLast).map U.subtype).map proj
        have hdim_U' : Module.finrank ℝ U' ≤ Module.finrank ℝ U :=
          Submodule.finrank_map_le proj U
        have hdim_U0 : Module.finrank ℝ U0 ≤ Module.finrank ℝ U - 1 := by
          have h1 : Module.finrank ℝ U0 ≤
              Module.finrank ℝ ((LinearMap.ker evalLast).map U.subtype) :=
            Submodule.finrank_map_le proj _
          have h2 : Module.finrank ℝ ((LinearMap.ker evalLast).map U.subtype) ≤
              Module.finrank ℝ (LinearMap.ker evalLast) :=
            Submodule.finrank_map_le U.subtype _
          omega
        -- Split `realizableSigns U` by the last sign bit
        let snocBool : (Fin K → Bool) → Bool → (Fin (K + 1) → Bool) :=
          fun s' b => Fin.snoc s' b
        let Rtrue : Finset (Fin K → Bool) :=
          Finset.univ.filter fun s' => snocBool s' true ∈ realizableSigns U
        let Rfalse : Finset (Fin K → Bool) :=
          Finset.univ.filter fun s' => snocBool s' false ∈ realizableSigns U
        have hcard_split : (realizableSigns U).card = Rtrue.card + Rfalse.card := by
          have hpart : realizableSigns U =
              (realizableSigns U).filter (fun s => s (Fin.last K) = true) ∪
              (realizableSigns U).filter (fun s => s (Fin.last K) = false) := by
            ext s
            simp only [Finset.mem_union, Finset.mem_filter]
            cases s (Fin.last K) <;> simp
          have hdisj : Disjoint
              ((realizableSigns U).filter (fun s => s (Fin.last K) = true))
              ((realizableSigns U).filter (fun s => s (Fin.last K) = false)) := by
            rw [Finset.disjoint_filter]
            intro s _ h1 h2; rw [h1] at h2; cases h2
          rw [hpart, Finset.card_union_of_disjoint hdisj]
          have hbij : ∀ b : Bool,
              ((realizableSigns U).filter (fun s => s (Fin.last K) = b)).card =
              (Finset.univ.filter fun s' : Fin K → Bool =>
                snocBool s' b ∈ realizableSigns U).card := by
            intro b
            refine Finset.card_bij
              (fun s _ => fun i : Fin K => s (Fin.castSucc i))
              (fun s hs => ?_) (fun s₁ hs₁ s₂ hs₂ h => ?_) (fun s' hs' => ?_)
            · rcases Finset.mem_filter.mp hs with ⟨hsU, hlast⟩
              rw [Finset.mem_filter]
              refine ⟨Finset.mem_univ _, ?_⟩
              have heq : snocBool (fun i => s (Fin.castSucc i)) b = s := by
                funext j
                refine Fin.lastCases ?_ (fun i => ?_) j
                · simp [snocBool, hlast]
                · simp [snocBool]
              rwa [heq]
            · rcases Finset.mem_filter.mp hs₁ with ⟨_, hl₁⟩
              rcases Finset.mem_filter.mp hs₂ with ⟨_, hl₂⟩
              funext j
              refine Fin.lastCases ?_ (fun i => ?_) j
              · rw [hl₁, hl₂]
              · exact congrFun h i
            · rcases Finset.mem_filter.mp hs' with ⟨_, hs'U⟩
              refine ⟨snocBool s' b, Finset.mem_filter.mpr ⟨hs'U, by simp [snocBool]⟩, ?_⟩
              funext i
              simp [snocBool]
          rw [hbij true, hbij false]
        have hunion_sub : Rtrue ∪ Rfalse ⊆ realizableSigns U' := by
          intro s' hs'
          have hex : ∃ b : Bool, snocBool s' b ∈ realizableSigns U := by
            rcases Finset.mem_union.mp hs' with ht | hf
            · exact ⟨true, (Finset.mem_filter.mp ht).2⟩
            · exact ⟨false, (Finset.mem_filter.mp hf).2⟩
          rcases hex with ⟨b, hb⟩
          rcases (Finset.mem_filter.mp hb).2 with ⟨w, hwU, hws⟩
          rw [realizableSigns, Finset.mem_filter]
          refine ⟨Finset.mem_univ s', proj w, ⟨w, hwU, rfl⟩, fun i => ?_⟩
          have hi := hws (Fin.castSucc i)
          simpa [snocBool, proj] using hi
        have hinter_sub : Rtrue ∩ Rfalse ⊆ realizableSigns U0 := by
          intro s' hs'
          rcases Finset.mem_inter.mp hs' with ⟨ht, hf⟩
          rcases (Finset.mem_filter.mp (Finset.mem_filter.mp ht).2).2 with ⟨w₁, hw₁U, hws₁⟩
          rcases (Finset.mem_filter.mp (Finset.mem_filter.mp hf).2).2 with ⟨w₂, hw₂U, hws₂⟩
          have hw₁_pos : 0 < w₁ (Fin.last K) := by
            have := (hws₁ (Fin.last K)).1 (by simp [snocBool])
            exact this
          have hw₂_neg : w₂ (Fin.last K) < 0 := by
            have := (hws₂ (Fin.last K)).2 (by simp [snocBool])
            exact this
          let w : EuclideanSpace ℝ (Fin (K + 1)) :=
            (-w₂ (Fin.last K)) • w₁ + (w₁ (Fin.last K)) • w₂
          have hwU : w ∈ U := U.add_mem (U.smul_mem _ hw₁U) (U.smul_mem _ hw₂U)
          have hw_last : w (Fin.last K) = 0 := by
            dsimp [w]
            ring
          have hw_U0 : proj w ∈ U0 := by
            refine ⟨w, ⟨⟨w, hwU⟩, ?_, rfl⟩, rfl⟩
            change w (Fin.last K) = 0
            exact hw_last
          rw [realizableSigns, Finset.mem_filter]
          refine ⟨Finset.mem_univ s', proj w, hw_U0, fun i => ?_⟩
          have h1 := hws₁ (Fin.castSucc i)
          have h2 := hws₂ (Fin.castSucc i)
          simp only [snocBool, Fin.snoc_castSucc] at h1 h2
          constructor
          · intro hst
            have ha := h1.1 hst
            have hb := h2.1 hst
            change (-w₂ (Fin.last K)) * w₁ (Fin.castSucc i) +
              w₁ (Fin.last K) * w₂ (Fin.castSucc i) > 0
            nlinarith
          · intro hsf
            have ha := h1.2 hsf
            have hb := h2.2 hsf
            change (-w₂ (Fin.last K)) * w₁ (Fin.castSucc i) +
              w₁ (Fin.last K) * w₂ (Fin.castSucc i) < 0
            nlinarith
        calc (realizableSigns U).card
            = Rtrue.card + Rfalse.card := hcard_split
          _ = (Rtrue ∪ Rfalse).card + (Rtrue ∩ Rfalse).card :=
              (Finset.card_union_add_card_inter Rtrue Rfalse).symm
          _ ≤ (realizableSigns U').card + (realizableSigns U0).card :=
              Nat.add_le_add (Finset.card_le_card hunion_sub) (Finset.card_le_card hinter_sub)
          _ ≤ coverBound K (Module.finrank ℝ U') + coverBound K (Module.finrank ℝ U0) :=
              Nat.add_le_add (ih U') (ih U0)
          _ ≤ coverBound K (Module.finrank ℝ U) + coverBound K (Module.finrank ℝ U - 1) :=
              Nat.add_le_add (coverBound_mono_right hdim_U') (coverBound_mono_right hdim_U0)
          _ = coverBound (K + 1) (Module.finrank ℝ U) :=
              (coverBound_succ hK hD_pos).symm

/-! #### Binomial Tail Bound and Hamming-Ball Counting -/

/-- Purely algebraic Chernoff / binomial tail bound:
if `0 < a`, `2 * a ≤ b`, `0 < R`, `b^b ≤ R^b * a^a * (b - a)^(b - a)`, and `b * k ≤ a * n`,
then `∑_{j=0}^k C(n, j) ≤ R^n`. -/
lemma sum_choose_le_pow {n k a b : ℕ} {R : ℝ}
    (ha : 0 < a) (h2a : 2 * a ≤ b) (hR : 0 < R)
    (hR_cond : (b : ℝ) ^ b ≤ R ^ b * ((a : ℝ) ^ a * ((b - a : ℕ) : ℝ) ^ (b - a)))
    (hk : b * k ≤ a * n) :
    (∑ j ∈ Finset.range (k + 1), (Nat.choose n j : ℝ)) ≤ R ^ n := by
  have hb_pos : 0 < b := by omega
  have hba_pos : 0 < b - a := by omega
  have hb_r : (0 : ℝ) < b := Nat.cast_pos.mpr hb_pos
  have ha_r : (0 : ℝ) < a := Nat.cast_pos.mpr ha
  have hba_r : (0 : ℝ) < (b - a : ℕ) := Nat.cast_pos.mpr hba_pos
  set p : ℝ := (a : ℝ) / (b : ℝ)
  set q : ℝ := ((b - a : ℕ) : ℝ) / (b : ℝ)
  have hp_pos : 0 < p := div_pos ha_r hb_r
  have hq_pos : 0 < q := div_pos hba_r hb_r
  have hp_le_q : p ≤ q := by
    apply div_le_div_of_nonneg_right _ (le_of_lt hb_r)
    exact_mod_cast (show a ≤ b - a by omega)
  have hpq_one : p + q = 1 := by
    dsimp [p, q]
    rw [← add_div, ← Nat.cast_add, Nat.add_sub_of_le (by omega : a ≤ b), div_self (ne_of_gt hb_r)]
  have hRp_ge : 1 ≤ R ^ b * (p ^ a * q ^ (b - a)) := by
    have hden : (0 : ℝ) < (b : ℝ) ^ b := pow_pos hb_r b
    have hpow_eq : (p ^ a * q ^ (b - a)) * (b : ℝ) ^ b =
        (a : ℝ) ^ a * ((b - a : ℕ) : ℝ) ^ (b - a) := by
      dsimp [p, q]
      rw [div_pow, div_pow]
      have hsplit : (b : ℝ) ^ b = (b : ℝ) ^ a * (b : ℝ) ^ (b - a) := by
        rw [← pow_add, Nat.add_sub_of_le (by omega : a ≤ b)]
      rw [hsplit]
      field_simp [ne_of_gt hb_r]
    rw [← mul_le_mul_iff_left₀ hden, one_mul, mul_assoc, hpow_eq]
    exact hR_cond
  have hk_le_n : k ≤ n := by
    have : b * k ≤ b * n := hk.trans (Nat.mul_le_mul_right n (by omega))
    exact Nat.le_of_mul_le_mul_left this hb_pos
  have hterm_ge : ∀ j ∈ Finset.range (k + 1), (1 : ℝ) ≤ R ^ n * (p ^ j * q ^ (n - j)) := by
    intro j hj
    have hj_le_k : j ≤ k := Nat.lt_succ_iff.mp (Finset.mem_range.mp hj)
    have hbj : b * j ≤ a * n := (Nat.mul_le_mul_left b hj_le_k).trans hk
    set m : ℕ := a * n - b * j
    have hbn_sub : b * (n - j) = (b - a) * n + m := by
      have h1 : b * (n - j) + b * j = b * n := by
        rw [← Nat.mul_add, Nat.sub_add_cancel (hj_le_k.trans hk_le_n)]
      have h2 : (b - a) * n + a * n = b * n := by
        rw [← Nat.add_mul, Nat.sub_add_cancel (by omega : a ≤ b)]
      omega
    have hpow_le : (p ^ a * q ^ (b - a)) ^ n ≤ (p ^ j * q ^ (n - j)) ^ b := by
      rw [mul_pow, mul_pow, ← pow_mul, ← pow_mul, ← pow_mul, ← pow_mul,
        Nat.mul_comm (n - j) b, hbn_sub, pow_add]
      have hpm : p ^ m ≤ q ^ m := pow_le_pow_left₀ (le_of_lt hp_pos) hp_le_q m
      have hadd : b * j + m = a * n := Nat.add_sub_of_le hbj
      calc p ^ (a * n) * q ^ ((b - a) * n)
          = p ^ (b * j + m) * q ^ ((b - a) * n) := by rw [hadd]
        _ = p ^ (b * j) * (q ^ ((b - a) * n) * p ^ m) := by rw [pow_add]; ring
        _ ≤ p ^ (b * j) * (q ^ ((b - a) * n) * q ^ m) := by
            exact mul_le_mul_of_nonneg_left
              (mul_le_mul_of_nonneg_left hpm (pow_nonneg (le_of_lt hq_pos) _))
              (pow_nonneg (le_of_lt hp_pos) _)
        _ = p ^ (j * b) * (q ^ ((b - a) * n) * q ^ m) := by rw [Nat.mul_comm]
    have hpow_ge1 : (1 : ℝ) ≤ (R ^ n * (p ^ j * q ^ (n - j))) ^ b := by
      calc (1 : ℝ) = 1 ^ n := by simp
        _ ≤ (R ^ b * (p ^ a * q ^ (b - a))) ^ n := pow_le_pow_left₀ zero_le_one hRp_ge n
        _ = R ^ (b * n) * (p ^ a * q ^ (b - a)) ^ n := by rw [mul_pow, ← pow_mul]
        _ ≤ R ^ (b * n) * (p ^ j * q ^ (n - j)) ^ b :=
            mul_le_mul_of_nonneg_left hpow_le (pow_nonneg (le_of_lt hR) _)
        _ = (R ^ n * (p ^ j * q ^ (n - j))) ^ b := by
            rw [mul_pow (R ^ n), ← pow_mul, Nat.mul_comm n b]
    by_contra hlt
    push Not at hlt
    have hlt_pow : (R ^ n * (p ^ j * q ^ (n - j))) ^ b < 1 ^ b :=
      pow_lt_pow_left₀ hlt (by positivity) (by omega)
    rw [one_pow] at hlt_pow
    linarith
  calc ∑ j ∈ Finset.range (k + 1), (Nat.choose n j : ℝ)
      ≤ ∑ j ∈ Finset.range (k + 1),
          (Nat.choose n j : ℝ) * (R ^ n * (p ^ j * q ^ (n - j))) := by
        refine Finset.sum_le_sum fun j hj => ?_
        have := hterm_ge j hj
        have hch : (0 : ℝ) ≤ (Nat.choose n j : ℝ) := Nat.cast_nonneg _
        nlinarith
    _ = R ^ n * ∑ j ∈ Finset.range (k + 1),
          (Nat.choose n j : ℝ) * (p ^ j * q ^ (n - j)) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ => by ring
    _ ≤ R ^ n * ∑ j ∈ Finset.range (n + 1),
          (Nat.choose n j : ℝ) * (p ^ j * q ^ (n - j)) := by
        refine mul_le_mul_of_nonneg_left ?_ (pow_nonneg (le_of_lt hR) n)
        exact Finset.sum_le_sum_of_subset_of_nonneg
          (Finset.range_mono (Nat.succ_le_succ hk_le_n))
          (fun j _ _ => by positivity)
    _ = R ^ n * (p + q) ^ n := by
        congr 1
        rw [add_pow]
        refine Finset.sum_congr rfl fun j _ => by ring
    _ = R ^ n := by rw [hpq_one, one_pow, mul_one]

/-- Exact cardinality of a Hamming ball of radius `r` in `{false, true}^K`. -/
lemma hammingBall_card_eq {K : ℕ} (s : Fin K → Bool) (r : ℕ) :
    ((Finset.univ : Finset (Fin K → Bool)).filter (fun z => hammingDist z s ≤ r)).card =
      ∑ j ∈ Finset.range (r + 1), Nat.choose K j := by
  have hbij : ((Finset.univ : Finset (Fin K → Bool)).filter (fun z => hammingDist z s ≤ r)).card =
      ((Finset.univ : Finset (Finset (Fin K))).filter (fun A => A.card ≤ r)).card := by
    refine Finset.card_bij
      (fun z _ => Finset.univ.filter fun i : Fin K => z i ≠ s i)
      (fun z hz => Finset.mem_filter.mpr ⟨Finset.mem_univ _, (Finset.mem_filter.mp hz).2⟩)
      (fun z₁ _ z₂ _ heq => ?_)
      (fun A hA => ?_)
    · funext i
      have hiff : z₁ i ≠ s i ↔ z₂ i ≠ s i := by
        have hmem := Finset.ext_iff.mp heq i
        simpa using hmem
      cases hz1 : z₁ i <;> cases hz2 : z₂ i <;> cases hs : s i <;> simp_all
    · refine ⟨fun i => if i ∈ A then !(s i) else s i, ?_, ?_⟩
      · rw [Finset.mem_filter]
        refine ⟨Finset.mem_univ _, ?_⟩
        have hset : (Finset.univ.filter fun i : Fin K =>
            (if i ∈ A then !(s i) else s i) ≠ s i) = A := by
          ext i
          by_cases hi : i ∈ A <;> simp [hi]
        unfold hammingDist
        rw [hset]
        exact (Finset.mem_filter.mp hA).2
      · ext i
        by_cases hi : i ∈ A <;> simp [hi]
  rw [hbij]
  have hpart : (Finset.univ : Finset (Finset (Fin K))).filter (fun A => A.card ≤ r) =
      (Finset.range (r + 1)).biUnion (fun j => (Finset.univ : Finset (Fin K)).powersetCard j) := by
    ext A
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_biUnion,
      Finset.mem_range, Finset.mem_powersetCard, Finset.subset_univ, Nat.lt_succ_iff]
    exact ⟨fun h => ⟨A.card, h, rfl⟩, fun ⟨_, hj, hcard⟩ => hcard ▸ hj⟩
  rw [hpart, Finset.card_biUnion]
  · refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.card_powersetCard, Finset.card_fin]
  · intro i _ j _ hij
    dsimp [Function.onFun]
    rw [Finset.disjoint_left]
    intro A hiA hjA
    have h1 := (Finset.mem_powersetCard.mp hiA).2
    have h2 := (Finset.mem_powersetCard.mp hjA).2
    exact hij (h1.symm.trans h2)

/-- Linear lower bound `𝔼[⟨u*(z), ξ(z)⟩] ≥ 0.01 * K` whenever `K ≥ 4 * (d_key + 1)`
(covering both `K ≥ 44` via Cover + Hamming ball and `8 ≤ K < 44` via the `P_S ξ / M` bound). -/
theorem rademacherExpect_dual_opt_ge_linear {K d_key : ℕ} (hd : 1 ≤ d_key)
    (hK_ge : 4 * (d_key + 1) ≤ K)
    (K_act : Matrix (Fin K) (Fin d_key) ℝ)
    (uStar : (Fin K → Bool) → EuclideanSpace ℝ (Fin K))
    (hu_max : ∀ z, ∀ w ∈ perpSubspace K_act, (∀ i, |w i| ≤ 1) →
      ∑ i : Fin K, w i * rademacher z i ≤ ∑ i : Fin K, uStar z i * rademacher z i)
    (hu_l1 : ∀ z, ∀ t : ℝ, (∀ v ∈ ambientSubspace K_act,
        t ≤ ∑ i : Fin K, |rademacher z i - v i|) →
      t ≤ ∑ i : Fin K, uStar z i * rademacher z i) :
    (1 / 100 : ℝ) * (K : ℝ) ≤
      rademacherExpect (fun z => ∑ i : Fin K, uStar z i * rademacher z i) := by
  have hK : 0 < K := by omega
  have hK_pos : (0 : ℝ) < K := Nat.cast_pos.mpr hK
  by_cases hK44 : 44 ≤ K
  · -- Regime `K ≥ 44`: Cover's sign-counting theorem + Hamming ball of radius `⌊K / 50⌋`
    set U := ambientSubspace K_act
    set S_sgn := realizableSigns U
    have hS_card_nat : S_sgn.card ≤ 2 * ∑ j ∈ Finset.range (d_key + 1), Nat.choose (K - 1) j := by
      calc S_sgn.card
          ≤ coverBound K (Module.finrank ℝ U) := cover_sign_count_le (by omega) U
        _ ≤ coverBound K (d_key + 1) := coverBound_mono_right (finrank_ambientSubspace_le K_act)
        _ = 2 * ∑ j ∈ Finset.range (d_key + 1), Nat.choose (K - 1) j := rfl
    have hS_card_real : (S_sgn.card : ℝ) ≤ 2 * (44 / 25 : ℝ) ^ (K - 1) := by
      have h1 : (S_sgn.card : ℝ) ≤
          2 * ∑ j ∈ Finset.range (d_key + 1), (Nat.choose (K - 1) j : ℝ) := by
        exact_mod_cast hS_card_nat
      have htail : (∑ j ∈ Finset.range (d_key + 1), (Nat.choose (K - 1) j : ℝ)) ≤
          (44 / 25 : ℝ) ^ (K - 1) :=
        sum_choose_le_pow (a := 1) (b := 4) (by omega) (by omega) (by norm_num)
          (by norm_num) (by omega)
      linarith
    set r : ℕ := K / 50
    have hball_real : ∀ s : Fin K → Bool,
        (((Finset.univ : Finset (Fin K → Bool)).filter (fun z => hammingDist z s ≤ r)).card : ℝ) ≤
          (111 / 100 : ℝ) ^ K := by
      intro s
      rw [hammingBall_card_eq s r]
      push_cast
      exact sum_choose_le_pow (a := 1) (b := 50) (by omega) (by omega) (by norm_num)
        (by norm_num) (by dsimp [r]; omega)
    let Covered : Finset (Fin K → Bool) :=
      S_sgn.biUnion fun s =>
        (Finset.univ : Finset (Fin K → Bool)).filter (fun z => hammingDist z s ≤ r)
    have hCov_card : (Covered.card : ℝ) ≤ (1 / 2 : ℝ) * (2 : ℝ) ^ K := by
      have hbi : Covered.card ≤ ∑ s ∈ S_sgn,
          ((Finset.univ : Finset (Fin K → Bool)).filter (fun z => hammingDist z s ≤ r)).card :=
        Finset.card_biUnion_le
      have hbi_r : (Covered.card : ℝ) ≤ ∑ s ∈ S_sgn,
          (((Finset.univ : Finset (Fin K → Bool)).filter
            (fun z => hammingDist z s ≤ r)).card : ℝ) := by
        exact_mod_cast hbi
      have hsum_le : ∑ s ∈ S_sgn,
          (((Finset.univ : Finset (Fin K → Bool)).filter
            (fun z => hammingDist z s ≤ r)).card : ℝ) ≤
          (S_sgn.card : ℝ) * (111 / 100 : ℝ) ^ K := by
        calc ∑ s ∈ S_sgn,
              (((Finset.univ : Finset (Fin K → Bool)).filter
                (fun z => hammingDist z s ≤ r)).card : ℝ)
            ≤ ∑ _s ∈ S_sgn, (111 / 100 : ℝ) ^ K := Finset.sum_le_sum fun s _ => hball_real s
          _ = (S_sgn.card : ℝ) * (111 / 100 : ℝ) ^ K := by simp
      have hpow_step : 2 * (44 / 25 : ℝ) ^ (K - 1) * (111 / 100 : ℝ) ^ K =
          ((25 / 22 : ℝ) * (1221 / 1250 : ℝ) ^ K) * (2 : ℝ) ^ K := by
        have hK1 : (44 / 25 : ℝ) ^ K = (44 / 25 : ℝ) ^ (K - 1) * (44 / 25 : ℝ) := by
          conv_lhs => rw [show K = (K - 1) + 1 by omega, pow_succ]
        have h1221 : (1221 / 1250 : ℝ) * 2 = (44 / 25 : ℝ) * (111 / 100 : ℝ) := by norm_num
        rw [mul_assoc (25 / 22 : ℝ), ← mul_pow, h1221, mul_pow, hK1]
        ring
      have h44_ineq : (25 / 22 : ℝ) * (1221 / 1250 : ℝ) ^ K ≤ 1 / 2 := by
        have hpow_dec : (1221 / 1250 : ℝ) ^ K ≤ (1221 / 1250 : ℝ) ^ 44 :=
          pow_le_pow_of_le_one (by norm_num) (by norm_num) hK44
        have hnum : (25 / 22 : ℝ) * (1221 / 1250 : ℝ) ^ 44 ≤ 1 / 2 := by norm_num
        linarith
      calc (Covered.card : ℝ)
          ≤ (S_sgn.card : ℝ) * (111 / 100 : ℝ) ^ K := hbi_r.trans hsum_le
        _ ≤ (2 * (44 / 25 : ℝ) ^ (K - 1)) * (111 / 100 : ℝ) ^ K :=
            mul_le_mul_of_nonneg_right hS_card_real (by positivity)
        _ = ((25 / 22 : ℝ) * (1221 / 1250 : ℝ) ^ K) * (2 : ℝ) ^ K := hpow_step
        _ ≤ (1 / 2 : ℝ) * (2 : ℝ) ^ K :=
            mul_le_mul_of_nonneg_right h44_ineq (by positivity)
    -- Every `z ∉ Covered` has `⟨u*(z), ξ(z)⟩ ≥ (K : ℝ) / 50`, and every `z` has `⟨u*(z), ξ(z)⟩ ≥ 0`
    have hnonneg_all : ∀ z : Fin K → Bool, 0 ≤ ∑ i : Fin K, uStar z i * rademacher z i := by
      intro z
      simpa using hu_max z 0 (perpSubspace K_act).zero_mem (fun _ => by simp)
    have hfar : ∀ z : Fin K → Bool, z ∉ Covered →
        (K : ℝ) / 50 ≤ ∑ i : Fin K, uStar z i * rademacher z i := by
      intro z hz
      refine hu_l1 z ((K : ℝ) / 50) fun v hv => ?_
      obtain ⟨s, hs_mem, hham_le⟩ :=
        exists_realizableSign_hammingDist_le_l1 (onesVec_mem_ambientSubspace K_act) z hv
      have hgt_r : r < hammingDist z s := by
        by_contra hle
        push Not at hle
        exact hz (Finset.mem_biUnion.mpr ⟨s, hs_mem,
          Finset.mem_filter.mpr ⟨Finset.mem_univ z, hle⟩⟩)
      have hge_nat : K < 50 * hammingDist z s := by
        dsimp [r] at hgt_r; omega
      have hge_real : (K : ℝ) / 50 ≤ (hammingDist z s : ℝ) := by
        rw [div_le_iff₀ (by norm_num : (0 : ℝ) < 50)]
        have : (K : ℝ) < 50 * (hammingDist z s : ℝ) := by exact_mod_cast hge_nat
        linarith
      exact hge_real.trans hham_le
    let Uncov : Finset (Fin K → Bool) := Finset.univ \ Covered
    have hUncov_card : (1 / 2 : ℝ) * (2 : ℝ) ^ K ≤ (Uncov.card : ℝ) := by
      have hcard_tot : Uncov.card + Covered.card = 2 ^ K := by
        have h1 := Finset.card_sdiff_add_card_eq_card (Finset.subset_univ Covered)
        simpa [Uncov] using h1
      have hcard_r : (Uncov.card : ℝ) + (Covered.card : ℝ) = (2 : ℝ) ^ K := by
        exact_mod_cast hcard_tot
      linarith
    unfold rademacherExpect
    have hsum_ge : (Uncov.card : ℝ) * ((K : ℝ) / 50) ≤
        ∑ z : Fin K → Bool, ∑ i : Fin K, uStar z i * rademacher z i := by
      calc (Uncov.card : ℝ) * ((K : ℝ) / 50)
          = ∑ _z ∈ Uncov, ((K : ℝ) / 50) := by simp
        _ ≤ ∑ z ∈ Uncov, ∑ i : Fin K, uStar z i * rademacher z i :=
            Finset.sum_le_sum fun z hz => hfar z (Finset.mem_sdiff.mp hz).2
        _ ≤ ∑ z : Fin K → Bool, ∑ i : Fin K, uStar z i * rademacher z i :=
            Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ Uncov)
              (fun z _ _ => hnonneg_all z)
    calc (1 / 100 : ℝ) * (K : ℝ)
        = (1 / (2 : ℝ) ^ K) * (((1 / 2 : ℝ) * (2 : ℝ) ^ K) * ((K : ℝ) / 50)) := by
          field_simp [pow_ne_zero K (two_ne_zero : (2 : ℝ) ≠ 0)]; ring
      _ ≤ (1 / (2 : ℝ) ^ K) * ((Uncov.card : ℝ) * ((K : ℝ) / 50)) := by
          exact mul_le_mul_of_nonneg_left
            (mul_le_mul_of_nonneg_right hUncov_card (by positivity)) (by positivity)
      _ ≤ (1 / (2 : ℝ) ^ K) * ∑ z : Fin K → Bool, ∑ i : Fin K, uStar z i * rademacher z i :=
          mul_le_mul_of_nonneg_left hsum_ge (by positivity)
  · -- Regime `8 ≤ K < 44`: plug `w(z) = P_{W⊥} ξ(z) / M(z)` into optimality of `u*(z)`
    set S := perpSubspace K_act
    set M : (Fin K → Bool) → ℝ := fun z => max 1 (maxAbsCoord hK (projOp S (rademacherVec z)))
    have hM_pos : ∀ z, 0 < M z := fun z => lt_of_lt_of_le zero_lt_one (le_max_left _ _)
    have hpt : ∀ z : Fin K → Bool,
        ‖projOp S (rademacherVec z)‖ ^ 2 / M z ≤ ∑ i : Fin K, uStar z i * rademacher z i := by
      intro z
      let w : EuclideanSpace ℝ (Fin K) := (1 / M z) • projOp S (rademacherVec z)
      have hw_mem : w ∈ S := Submodule.smul_mem S _ (projOp_mem S _)
      have hw_inf : ∀ i : Fin K, |w i| ≤ 1 := by
        intro i
        have hle : |(projOp S (rademacherVec z)) i| ≤ M z :=
          (le_maxAbsCoord hK _ i).trans (le_max_right _ _)
        dsimp [w]
        rw [abs_mul, abs_of_pos (one_div_pos.mpr (hM_pos z)), one_div_mul_eq_div,
          div_le_one (hM_pos z)]
        exact hle
      have hw_val : ∑ i : Fin K, w i * rademacher z i = ‖projOp S (rademacherVec z)‖ ^ 2 / M z := by
        rw [← projOp_inner_self S (rademacherVec z)]
        have hinner : ⟪rademacherVec z, projOp S (rademacherVec z)⟫ =
            ∑ i : Fin K, (projOp S (rademacherVec z)) i * rademacher z i := by
          simp [EuclideanSpace.inner_eq_star_dotProduct, dotProduct, rademacherVec]
        rw [hinner, Finset.sum_div]
        refine Finset.sum_congr rfl fun i _ => ?_
        dsimp [w]
        ring
      rw [← hw_val]
      exact hu_max z w hw_mem hw_inf
    have hE := (rademacherExpect_proj_ratio_ge hK S).trans (rademacherExpect_mono hpt)
    have hdim : (3 / 4 : ℝ) * (K : ℝ) ≤ (Module.finrank ℝ S : ℝ) := by
      have h1 : K - 1 - d_key ≤ Module.finrank ℝ S := finrank_perpSubspace_ge K_act
      have h2 : 3 * K ≤ 4 * (K - 1 - d_key) := by omega
      have h3 : (3 * K : ℝ) ≤ 4 * (Module.finrank ℝ S : ℝ) := by
        exact_mod_cast (h2.trans (by omega))
      linarith
    have hlog_bound : Real.log (2 * (K : ℝ)) ≤ 85 := by
      have h2K_pos : 0 < 2 * (K : ℝ) := by positivity
      have h2K_le : 2 * (K : ℝ) ≤ 86 := by exact_mod_cast (show 2 * K ≤ 86 by omega)
      linarith [Real.log_le_sub_one_of_pos h2K_pos]
    have hsqrt_le : Real.sqrt (2 * Real.log (2 * (K : ℝ))) ≤ 24 := by
      rw [Real.sqrt_le_iff]
      constructor
      · norm_num
      · linarith
    have hden_le : 3 * (1 + Real.sqrt (2 * Real.log (2 * (K : ℝ)))) ≤ 75 := by linarith
    have hden_pos : 0 < 3 * (1 + Real.sqrt (2 * Real.log (2 * (K : ℝ)))) := by
      linarith [Real.sqrt_nonneg (2 * Real.log (2 * (K : ℝ)))]
    have hstep : (1 / 100 : ℝ) * (K : ℝ) ≤
        (Module.finrank ℝ S : ℝ) / (3 * (1 + Real.sqrt (2 * Real.log (2 * (K : ℝ))))) := by
      rw [le_div_iff₀ hden_pos]
      nlinarith
    exact hstep.trans hE

/-- Explicit scale-free constant `κ(β) = (β / 400) * min(1/2, β / 400) * exp(-β) > 0`
for Proposition S2(2) when `K_par ≥ 4 * (d_key + 1)`. -/
noncomputable def scaleFreeKappa (β : ℝ) : ℝ :=
  (β / 400) * min (1 / 2 : ℝ) (β / 400) * Real.exp (-β)

lemma scaleFreeKappa_pos {β : ℝ} (hβ : 0 < β) : 0 < scaleFreeKappa β := by
  unfold scaleFreeKappa
  have hmin : 0 < min (1 / 2 : ℝ) (β / 400) := lt_min (by norm_num) (by linarith)
  positivity

/-- **Proposition S2(2)** (scale-free lower bound): Whenever `d_key ≥ 1` and
`K ≥ 4 * (d_key + 1)`, every rank-`≤ d_key` bilinear logit family incurs step-`i` expected KL
divergence at least `scaleFreeKappa β > 0`, independent of `K` and `d_key`. -/
theorem rank_obstruction_scale_free {K d_key : ℕ} (hd : 1 ≤ d_key)
    (hK_ge : 4 * (d_key + 1) ≤ K) {β : ℝ} (hβ : 0 < β)
    (K_act : Matrix (Fin K) (Fin d_key) ℝ) (b : Fin K → ℝ)
    (q_query : (Fin K → Bool) → Fin d_key → ℝ) :
    let qBar := fun z => softmax (fun u => b u + (K_act.mulVec (q_query z)) u)
    0 < scaleFreeKappa β ∧
    scaleFreeKappa β ≤ rademacherExpect (fun z => klDiv (targetDist β z) (qBar z)) := by
  intro qBar
  refine ⟨scaleFreeKappa_pos hβ, ?_⟩
  have hK : 0 < K := by omega
  have hK_pos : (0 : ℝ) < K := Nat.cast_pos.mpr hK
  obtain ⟨uStar, hu_mem, hu_inf, hu_odd, hu_max, hu_l1⟩ :=
    exists_odd_dual_linf_maximizer (ambientSubspace K_act)
  set α2 : ℝ := min (1 / 2 : ℝ) (β / 400) * Real.exp (-β)
  have hα2_pos : 0 < α2 := by
    have : 0 < min (1 / 2 : ℝ) (β / 400) := lt_min (by norm_num) (by linarith)
    positivity
  have hα2_le_half : α2 ≤ (1 / 2 : ℝ) * Real.exp (-β) :=
    mul_le_mul_of_nonneg_right (min_le_left _ _) (le_of_lt (Real.exp_pos _))
  have hα2_exp_le : α2 * Real.exp β ≤ β / 400 := by
    have hmul : α2 * Real.exp β = min (1 / 2 : ℝ) (β / 400) := by
      dsimp [α2]
      rw [mul_assoc, ← Real.exp_add, neg_add_cancel, Real.exp_zero, mul_one]
    rw [hmul]
    exact min_le_right _ _
  set δVec : (Fin K → Bool) → EuclideanSpace ℝ (Fin K) :=
    fun z => (-(α2 / (K : ℝ))) • uStar z
  set δ : (Fin K → Bool) → (Fin K → ℝ) := fun z u => (δVec z) u
  have hδ_mem : ∀ z, δVec z ∈ perpSubspace K_act := fun z =>
    Submodule.smul_mem (perpSubspace K_act) _ (hu_mem z)
  have hδ_sum : ∀ z, ∑ u : Fin K, δ z u = 0 := fun z =>
    (mem_zeroSumSubspace_iff (δVec z)).mp (perpSubspace_le_zeroSumSubspace K_act (hδ_mem z))
  have hδ_odd : ∀ z u, δ (flipBool z) u = - δ z u := by
    intro z u
    dsimp [δ, δVec]
    rw [hu_odd z u]
    ring
  have hδ_bound : ∀ z u, |δ z u| ≤ targetDist β z u / 2 := by
    intro z u
    have hcoord : |δ z u| ≤ α2 / (K : ℝ) := by
      dsimp [δ, δVec]
      rw [abs_mul, abs_neg, abs_of_pos (div_pos hα2_pos hK_pos)]
      calc (α2 / (K : ℝ)) * |uStar z u|
          ≤ (α2 / (K : ℝ)) * 1 := mul_le_mul_of_nonneg_left (hu_inf z u) (by positivity)
        _ = α2 / (K : ℝ) := mul_one _
    have h2 : α2 / (K : ℝ) ≤ (Real.exp (-β) / (K : ℝ)) / 2 := by
      rw [div_div, div_le_div_iff₀ hK_pos (by positivity)]
      nlinarith
    have h3 := targetDist_ge hK (le_of_lt hβ) z u
    linarith
  have hpt : ∀ z : Fin K → Bool,
      (β * α2 / (2 * (K : ℝ))) * (∑ u : Fin K, uStar z u * rademacher z u) -
          α2 ^ 2 * Real.exp β + ∑ u : Fin K, δ z u * b u ≤
        klDiv (targetDist β z) (qBar z) := by
    intro z
    set w : Fin K → ℝ := fun u => targetDist β z u + δ z u
    have hw_nonneg : ∀ u, 0 ≤ w u := by
      intro u
      have habs := abs_le.mp (hδ_bound z u)
      have hp := targetDist_pos hK β z u
      dsimp [w]; linarith
    have hw_sum : ∑ u : Fin K, w u = 1 := by
      dsimp [w]
      rw [Finset.sum_add_distrib, targetDist_sum_eq_one hK β z, hδ_sum z, add_zero]
    have horth : ∑ u : Fin K, (w u - targetDist β z u) * (K_act.mulVec (q_query z)) u = 0 := by
      have hdiff : ∀ u, w u - targetDist β z u = δ z u := fun u => by dsimp [w]; ring
      simp only [hdiff]
      exact inner_zero_of_mem_perp_of_mem_ambient (hδ_mem z)
        (colSubspace_le_ambientSubspace K_act (mulVec_mem_colSubspace K_act (q_query z)))
    have hdual := klDiv_softmax_duality_ge hK (b := b)
      (fun u => le_of_lt (targetDist_pos hK β z u)) (targetDist_sum_eq_one hK β z)
      hw_nonneg hw_sum horth
    have hdiff_b : ∑ u : Fin K, (w u - targetDist β z u) * b u = ∑ u : Fin K, δ z u * b u := by
      refine Finset.sum_congr rfl fun u _ => by dsimp [w]; ring
    rw [hdiff_b] at hdual
    have htaylor := shannonEntropy_targetDist_taylor hK β z (hδ_bound z) (hδ_sum z)
    have hlin : -(β / 2) * ∑ u : Fin K, rademacher z u * δ z u =
        (β * α2 / (2 * (K : ℝ))) * ∑ u : Fin K, uStar z u * rademacher z u := by
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun u _ => ?_
      dsimp [δ, δVec]
      ring
    have hquad : ∑ u : Fin K, (δ z u) ^ 2 / targetDist β z u ≤ α2 ^ 2 * Real.exp β := by
      have hterm : ∀ u : Fin K, (δ z u) ^ 2 / targetDist β z u ≤
          α2 ^ 2 * Real.exp β / (K : ℝ) := by
        intro u
        have hp_lb := targetDist_ge hK (le_of_lt hβ) z u
        have hpos_lb : 0 < Real.exp (-β) / (K : ℝ) := by positivity
        have hδ_sq : (δ z u) ^ 2 ≤ (α2 / (K : ℝ)) ^ 2 := by
          have habs : |δ z u| ≤ α2 / (K : ℝ) := by
            dsimp [δ, δVec]
            rw [abs_mul, abs_neg, abs_of_pos (div_pos hα2_pos hK_pos)]
            calc (α2 / (K : ℝ)) * |uStar z u|
                ≤ (α2 / (K : ℝ)) * 1 := mul_le_mul_of_nonneg_left (hu_inf z u) (by positivity)
              _ = α2 / (K : ℝ) := mul_one _
          rw [← sq_abs (δ z u)]
          exact pow_le_pow_left₀ (abs_nonneg _) habs 2
        calc (δ z u) ^ 2 / targetDist β z u
            ≤ (α2 / (K : ℝ)) ^ 2 / (Real.exp (-β) / (K : ℝ)) := by
              calc (δ z u) ^ 2 / targetDist β z u
                  ≤ (δ z u) ^ 2 / (Real.exp (-β) / (K : ℝ)) :=
                    div_le_div_of_nonneg_left (sq_nonneg _) hpos_lb hp_lb
                _ ≤ (α2 / (K : ℝ)) ^ 2 / (Real.exp (-β) / (K : ℝ)) :=
                    div_le_div_of_nonneg_right hδ_sq (le_of_lt hpos_lb)
          _ = α2 ^ 2 * Real.exp β / (K : ℝ) := by
              rw [Real.exp_neg]
              field_simp [ne_of_gt hK_pos, ne_of_gt (Real.exp_pos β)]
      calc ∑ u : Fin K, (δ z u) ^ 2 / targetDist β z u
          ≤ ∑ _u : Fin K, (α2 ^ 2 * Real.exp β / (K : ℝ)) :=
            Finset.sum_le_sum fun u _ => hterm u
        _ = α2 ^ 2 * Real.exp β := by
            simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
            field_simp [ne_of_gt hK_pos]
    linarith
  have hE := rademacherExpect_mono hpt
  rw [rademacherExpect_add, rademacherExpect_sub, rademacherExpect_const_mul,
    rademacherExpect_const, rademacherExpect_odd_inner_eq_zero δ hδ_odd b, add_zero] at hE
  have hlin_ge := rademacherExpect_dual_opt_ge_linear hd hK_ge K_act uStar hu_max hu_l1
  have hstep1 : (β * α2 / (2 * (K : ℝ))) * ((1 / 100 : ℝ) * (K : ℝ)) - α2 ^ 2 * Real.exp β ≤
      rademacherExpect (fun z => klDiv (targetDist β z) (qBar z)) := by
    have hmul := mul_le_mul_of_nonneg_left hlin_ge (by positivity : 0 ≤ β * α2 / (2 * (K : ℝ)))
    linarith
  have halg : (β * α2 / (2 * (K : ℝ))) * ((1 / 100 : ℝ) * (K : ℝ)) - α2 ^ 2 * Real.exp β =
      α2 * (β / 200 - α2 * Real.exp β) := by
    field_simp [ne_of_gt hK_pos]; ring
  rw [halg] at hstep1
  have hkappa_le : scaleFreeKappa β ≤ α2 * (β / 200 - α2 * Real.exp β) := by
    have heq : scaleFreeKappa β = α2 * (β / 400) := by
      unfold scaleFreeKappa; dsimp [α2]; ring
    rw [heq]
    exact mul_le_mul_of_nonneg_left (by linarith) (le_of_lt hα2_pos)
  exact hkappa_le.trans hstep1

/-! ### Full Proposition S2 Assembly (Renormalization + Both Global Lower Bounds) -/

/-- **Proposition S2(2)** (full distribution on `Fin (4 * K_par)` combining renormalization,
the explicit `1 / 24` global KL lower bound, and the scale-free `κ(β)` lower bound):
For any valid causal step-`4 * K_par` pointer-head distribution `q_full z : Fin (4 * K_par) → ℝ`
whose renormalization onto `S = {targetParent K_par u}` has softmax logits
`b u + (K_act.mulVec (q_query z)) u`, the expected full step-`4 * K_par` KL divergence satisfies
Eq. (`eq:rank_kl_lower`), and whenever `K_par ≥ 4 * (d_key + 1)` it is bounded below by
`scaleFreeKappa β > 0`. -/
theorem rank_obstruction_full {K_par d_key : ℕ} (hK_gt : d_key + 1 < K_par)
    {β : ℝ} (hβ : 0 < β)
    (K_act : Matrix (Fin K_par) (Fin d_key) ℝ) (b : Fin K_par → ℝ)
    (q_query : (Fin K_par → Bool) → Fin d_key → ℝ)
    (p_full q_full : (Fin K_par → Bool) → Fin (4 * K_par) → ℝ)
    (hp_supp : ∀ z (j : Fin (4 * K_par)),
      j ∉ Finset.univ.image (fun u : Fin K_par =>
        (⟨targetParent K_par u, by unfold targetParent; omega⟩ : Fin (4 * K_par))) →
      p_full z j = 0)
    (hp_eq : ∀ z (u : Fin K_par),
      p_full z ⟨targetParent K_par u, by unfold targetParent; omega⟩ = targetDist β z u)
    (hq_pos : ∀ z (u : Fin K_par),
      0 < q_full z ⟨targetParent K_par u, by unfold targetParent; omega⟩)
    (hQ_le : ∀ z,
      ∑ u : Fin K_par, q_full z ⟨targetParent K_par u, by unfold targetParent; omega⟩ ≤ 1)
    (hq_renorm : ∀ z (u : Fin K_par),
      q_full z ⟨targetParent K_par u, by unfold targetParent; omega⟩ /
        (∑ v : Fin K_par, q_full z ⟨targetParent K_par v, by unfold targetParent; omega⟩) =
      softmax (fun v => b v + (K_act.mulVec (q_query z)) v) u) :
    (β * min 1 (β / 2) * Real.exp (-β)) /
        (24 * (1 + Real.sqrt (2 * Real.log (2 * (K_par : ℝ))))) *
        (((K_par - 1 - d_key : ℕ) : ℝ) / (K_par : ℝ)) ≤
      rademacherExpect (fun z => klDiv (p_full z) (q_full z)) ∧
    (1 ≤ d_key → 4 * (d_key + 1) ≤ K_par →
      scaleFreeKappa β ≤ rademacherExpect (fun z => klDiv (p_full z) (q_full z))) := by
  have hK : 0 < K_par := by omega
  let emb : Fin K_par → Fin (4 * K_par) :=
    fun u => ⟨targetParent K_par u, by unfold targetParent; omega⟩
  have hemb : Function.Injective emb := by
    intro u₁ u₂ h
    have hval := congrArg Fin.val h
    simp only [emb, targetParent] at hval
    exact Fin.ext (by omega)
  have hrenorm : ∀ z : Fin K_par → Bool,
      klDiv (targetDist β z) (softmax (fun v => b v + (K_act.mulVec (q_query z)) v)) ≤
        klDiv (p_full z) (q_full z) := by
    intro z
    have hQ_pos : 0 < ∑ u : Fin K_par, q_full z (emb u) := by
      have : Nonempty (Fin K_par) := Fin.pos_iff_nonempty.mp hK
      exact Finset.sum_pos (fun u _ => hq_pos z u) Finset.univ_nonempty
    exact klDiv_renormalize_indexed emb hemb (hp_supp z) (hp_eq z)
      (targetDist_sum_eq_one hK β z) (hq_pos z) hQ_pos (hQ_le z) (fun u => (hq_renorm z u).symm)
  have hE_renorm :
      rademacherExpect (fun z =>
        klDiv (targetDist β z) (softmax (fun v => b v + (K_act.mulVec (q_query z)) v))) ≤
      rademacherExpect (fun z => klDiv (p_full z) (q_full z)) :=
    rademacherExpect_mono hrenorm
  refine ⟨(rank_obstruction_kl_lower hK_gt hβ K_act b q_query).2.trans hE_renorm, ?_⟩
  intro hd hK_ge
  exact (rank_obstruction_scale_free hd hK_ge hβ K_act b q_query).2.trans hE_renorm

end TimetreeLM
