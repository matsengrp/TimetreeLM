import TimetreeLM.EventBijection
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Nat.Factorial.Basic

/-!
# Exact Neutral Zero-Initialization (Corollary 1 & Theorem 1 Discrete Identities)

This file formalizes **Corollary 1** (`main.tex` L558-562) and the exact discrete algebraic
identities in the proof of **Theorem 1** (`main.tex` L889-897):
- `zero_init_softmax`: Parent logits `ℓ_{i, j} = log D_{i-1, j} + 0` on `A_i` produce
  `q^neut(a_i = j | s_{<i}) = D_{i-1, j} / N_{i-1}` identically for every `n ≥ 2` and step `i`.
- `qNeut_sum_one`: `q^neut(· | s_{<i})` is a normalized probability mass function on `A_i`.
- `neutral_prod_iso`: On `S_n^iso`, the product over steps `i = 1, ..., n - 2` equals the exact
  Yule / Kingman / Tajima / homogeneous birth-death law `2^{n - 1 - c(s)} / (n - 1)!`, where
  `c(s)` is the cherry count.
- `neutral_prod_het`: On `S_n^het`, the product over steps `i = 1, ..., 2n - 3` equals
  `2^{n - 1} / ∏_{i=1}^{2n-3} N_{i-1}`.
- `cor_zero_init_het_cond`: When the diagonal head depends on `(s_{<i}, a_i)` only through `e_{<i}`
  with `p(e) > 0`, zero-initialization yields the universal fixed-diagonal conditional law
  `p(s | e) = 2^{n - 1} / ∏_{i=1}^{2n-3} N_{i-1}`.
- `het_denom_eq_coalescent_prod`: Exact up-down lattice-path pairing identity
  `∏_{i=1}^{m-1} N_{i-1} = ∏_{0 ≤ i < m, i = 0 ∨ e_i = +1} N_i (N_i - 1)` (`main.tex` L894).
-/

namespace TimetreeLM

/-- Softmax probability assigned to `j` over a finite candidate set `A` given logits `ℓ`. -/
noncomputable def parentSoftmax (ℓ : ℕ → ℝ) (A : Finset ℕ) (j : ℕ) : ℝ :=
  Real.exp (ℓ j) / ∑ j' ∈ A, Real.exp (ℓ j')

/-- The neutral lineage-attachment probability `q^neut(a_i = j | s_{<i}) = D_{i-1, j} / N_{i-1}`. -/
noncomputable def qNeut {r : Regime} {n : ℕ} (s : EventSeq r n) (i j : ℕ) : ℝ :=
  (openLineages s.a s.e (i - 1) j : ℝ) / (totalLineages s.e (i - 1) : ℝ)

lemma sum_openLineages_activeParents {r : Regime} {n : ℕ} (s : EventSeq r n)
    {i : ℕ} (hi1 : 1 ≤ i) (hi2 : i < size r n) :
    ∑ j ∈ activeParents s.a s.e i, (openLineages s.a s.e (i - 1) j : ℝ) =
      (totalLineages s.e (i - 1) : ℝ) := by
  have hfilter :
      ∑ j ∈ activeParents s.a s.e i, openLineages s.a s.e (i - 1) j =
        ∑ j ∈ Finset.range i, openLineages s.a s.e (i - 1) j := by
    unfold activeParents
    refine Finset.sum_subset (Finset.filter_subset _ _) ?_
    intro j hj_range hj_not
    simp only [Finset.mem_filter, hj_range, true_and, not_le] at hj_not
    have hge := (s.openLineages_bounds (i := i - 1) (by omega) j).1
    omega
  have hi_eq : (i - 1) + 1 = i := by omega
  have hsum := s.sum_openLineages (i := i - 1) (by omega)
  rw [hi_eq] at hsum
  have hcast :
      (∑ j ∈ activeParents s.a s.e i, openLineages s.a s.e (i - 1) j : ℤ) =
        totalLineages s.e (i - 1) := by
    rw [hfilter, hsum]
  exact_mod_cast hcast

/-- **Corollary 1 (logit softmax)**: Zero-initialized parent logits
`ℓ_{i, j} = log D_{i-1, j} + 0` on `A_i` recover `q^neut(a_i = j | s_{<i}) = D_{i-1, j} / N_{i-1}`
identically for every `n ≥ 2`, `1 ≤ i < m`, and `j ∈ A_i`. -/
theorem zero_init_softmax {r : Regime} {n : ℕ} (s : EventSeq r n)
    {i j : ℕ} (hi1 : 1 ≤ i) (hi2 : i < size r n)
    (hj : j ∈ activeParents s.a s.e i) :
    parentSoftmax (fun j' => Real.log (openLineages s.a s.e (i - 1) j' : ℝ) + 0)
      (activeParents s.a s.e i) j = qNeut s i j := by
  unfold parentSoftmax qNeut
  have hj_pos : (0 : ℝ) < (openLineages s.a s.e (i - 1) j : ℝ) := by
    have h1 := (mem_activeParents.mp hj).2
    exact_mod_cast (show (0 : ℤ) < openLineages s.a s.e (i - 1) j by omega)
  have hnum : Real.exp (Real.log (openLineages s.a s.e (i - 1) j : ℝ) + 0) =
      (openLineages s.a s.e (i - 1) j : ℝ) := by
    rw [add_zero, Real.exp_log hj_pos]
  have hden : ∑ j' ∈ activeParents s.a s.e i,
      Real.exp (Real.log (openLineages s.a s.e (i - 1) j' : ℝ) + 0) =
      (totalLineages s.e (i - 1) : ℝ) := by
    rw [← sum_openLineages_activeParents s hi1 hi2]
    refine Finset.sum_congr rfl ?_
    intro j' hj'
    have hj'_pos : (0 : ℝ) < (openLineages s.a s.e (i - 1) j' : ℝ) := by
      have h1 := (mem_activeParents.mp hj').2
      exact_mod_cast (show (0 : ℤ) < openLineages s.a s.e (i - 1) j' by omega)
    rw [add_zero, Real.exp_log hj'_pos]
  rw [hnum, hden]

/-- `qNeut` is a normalized probability mass function on `activeParents s.a s.e i`. -/
theorem qNeut_nonneg {r : Regime} {n : ℕ} (s : EventSeq r n)
    {i j : ℕ} (hi1 : 1 ≤ i) (hi2 : i < size r n) :
    0 ≤ qNeut s i j := by
  unfold qNeut
  have hD : (0 : ℝ) ≤ (openLineages s.a s.e (i - 1) j : ℝ) := by
    exact_mod_cast (s.openLineages_bounds (i := i - 1) (by omega) j).1
  have hN : (0 : ℝ) ≤ (totalLineages s.e (i - 1) : ℝ) := by
    have := s.totalLineages_pos (i := i - 1) (by omega)
    exact_mod_cast (show (0 : ℤ) ≤ totalLineages s.e (i - 1) by omega)
  exact div_nonneg hD hN

theorem qNeut_sum_one {r : Regime} {n : ℕ} (s : EventSeq r n)
    {i : ℕ} (hi1 : 1 ≤ i) (hi2 : i < size r n) :
    ∑ j ∈ activeParents s.a s.e i, qNeut s i j = 1 := by
  unfold qNeut
  rw [← Finset.sum_div, sum_openLineages_activeParents s hi1 hi2]
  have hN_pos : (0 : ℝ) < (totalLineages s.e (i - 1) : ℝ) := by
    have := s.totalLineages_pos (i := i - 1) (by omega)
    exact_mod_cast (show (0 : ℤ) < totalLineages s.e (i - 1) by omega)
  exact div_self (ne_of_gt hN_pos)

/-! ### Exact Neutral Numerator & Denominator Products -/

/-- Branching nodes among `{0, ..., k}` that have been chosen at least once by step `k`
(i.e. `D_{k, j} ≤ 1`). -/
def chosenBranchNodes {r : Regime} {n : ℕ} (s : EventSeq r n) (k : ℕ) : Finset ℕ :=
  (Finset.range (k + 1)).filter (fun j => (j = 0 ∨ s.e j = 1) ∧ openLineages s.a s.e k j ≤ 1)

lemma openLineages_eq_zero_of_sample {r : Regime} {n : ℕ} (s : EventSeq r n)
    {k j : ℕ} (hk : k < size r n) (hj1 : 1 ≤ j) (hjk : j ≤ k) (hsamp : s.e j ≠ 1) :
    openLineages s.a s.e k j = 0 := by
  induction k with
  | zero => omega
  | succ k ih =>
      by_cases hjeq : j = k + 1
      · subst hjeq
        have hpm := s.e_eq_pm_one hj1 hk
        simp only [openLineages, show ¬(k + 1 ≤ k) by omega, ↓reduceIte]
        omega
      · have hle : j ≤ k := by omega
        have hprev := ih (by omega) hle
        have hge := (s.openLineages_bounds hk j).1
        simp only [openLineages, hle, ↓reduceIte] at hge ⊢
        split_ifs at hge ⊢ <;> omega

/-- Unified numerator invariant (`main.tex` L889 & L893): for every step `k < size r n`,
`∏_{i=1}^k D_{i-1, a_i} = 2 ^ |chosenBranchNodes s k|`. -/
theorem prod_openLineages_eq_two_pow {r : Regime} {n : ℕ} (s : EventSeq r n)
    {k : ℕ} (hk : k < size r n) :
    ∏ i ∈ Finset.Ico 1 (k + 1), openLineages s.a s.e (i - 1) (s.a i) =
      (2 : ℤ) ^ (chosenBranchNodes s k).card := by
  induction k with
  | zero =>
      simp only [zero_add, le_refl, Finset.Ico_eq_empty_of_le, Finset.prod_empty]
      have hempty : chosenBranchNodes s 0 = ∅ := by
        ext j
        simp only [chosenBranchNodes, Finset.mem_filter, Finset.mem_range, Finset.notMem_empty,
          iff_false, not_and, not_le]
        intro hj _
        have hj0 : j = 0 := by omega
        subst hj0
        simp [openLineages]
      rw [hempty, Finset.card_empty, pow_zero]
  | succ k ih =>
      rw [Finset.prod_Ico_succ_top (by omega : 1 ≤ k + 1), ih (by omega)]
      simp only [Nat.add_sub_cancel]
      set a := s.a (k + 1)
      have hva := s.valid_a (k + 1) (by omega) hk
      simp only [Nat.add_sub_cancel] at hva
      have ha_le : a ≤ k := by omega
      have ha_D_pos : 1 ≤ openLineages s.a s.e k a := hva.2
      have ha_D_le : openLineages s.a s.e k a ≤ 2 := (s.openLineages_bounds (by omega) a).2
      have ha_branch : a = 0 ∨ s.e a = 1 := by
        by_cases ha0 : a = 0
        · exact Or.inl ha0
        · right
          by_contra hne
          have hz := openLineages_eq_zero_of_sample s (by omega) (by omega) ha_le hne
          omega
      have hnew_not_mem : k + 1 ∉ chosenBranchNodes s (k + 1) := by
        simp only [chosenBranchNodes, Finset.mem_filter, Finset.mem_range, not_and, not_le]
        intro _ hbr
        have he1 : s.e (k + 1) = 1 := by
          rcases hbr with h0 | h1
          · omega
          · exact h1
        simp [openLineages, he1]
      by_cases ha2 : openLineages s.a s.e k a = 2
      · -- Case D_{k, a} = 2: node `a` enters `chosenBranchNodes`
        have ha_not_prev : a ∉ chosenBranchNodes s k := by
          simp only [chosenBranchNodes, Finset.mem_filter, Finset.mem_range, not_and, not_le]
          intro _ _
          omega
        have hset : chosenBranchNodes s (k + 1) = insert a (chosenBranchNodes s k) := by
          ext j
          simp only [chosenBranchNodes, Finset.mem_insert, Finset.mem_filter, Finset.mem_range]
          by_cases hja : j = a
          · subst hja
            simp only [true_or, iff_true]
            refine ⟨by omega, ha_branch, ?_⟩
            simp only [openLineages, ha_le, ↓reduceIte]
            omega
          · by_cases hjk1 : j = k + 1
            · subst hjk1
              constructor
              · intro h
                have : k + 1 ∈ chosenBranchNodes s (k + 1) := by
                  simp only [chosenBranchNodes, Finset.mem_filter, Finset.mem_range]
                  exact h
                exact False.elim (hnew_not_mem this)
              · rintro (h | h)
                · omega
                · omega
            · simp only [hja, false_or]
              have hlt_iff : j < k + 1 + 1 ↔ j < k + 1 := by omega
              rw [hlt_iff]
              by_cases hjk : j ≤ k
              · have hja' : j ≠ s.a (k + 1) := hja
                simp only [openLineages, hjk, hja', ↓reduceIte, sub_zero]
              · have h1 : ¬(j < k + 1) := by omega
                simp [h1]
        rw [hset, Finset.card_insert_of_notMem ha_not_prev, ha2, pow_succ]
      · -- Case D_{k, a} = 1: `chosenBranchNodes` is unchanged
        have ha1 : openLineages s.a s.e k a = 1 := by omega
        have hset : chosenBranchNodes s (k + 1) = chosenBranchNodes s k := by
          ext j
          simp only [chosenBranchNodes, Finset.mem_filter, Finset.mem_range]
          by_cases hja : j = a
          · subst hja
            simp only [show a < k + 1 + 1 by omega, show a < k + 1 by omega, ha_branch, true_and]
            simp only [openLineages, ha_le, ↓reduceIte]
            omega
          · by_cases hjk1 : j = k + 1
            · subst hjk1
              constructor
              · intro h
                have : k + 1 ∈ chosenBranchNodes s (k + 1) := by
                  simp only [chosenBranchNodes, Finset.mem_filter, Finset.mem_range]
                  exact h
                exact False.elim (hnew_not_mem this)
              · intro h; omega
            · have hlt_iff : j < k + 1 + 1 ↔ j < k + 1 := by omega
              rw [hlt_iff]
              by_cases hjk : j ≤ k
              · have hja' : j ≠ s.a (k + 1) := hja
                simp only [openLineages, hjk, hja', ↓reduceIte, sub_zero]
              · have h1 : ¬(j < k + 1) := by omega
                simp [h1]
        rw [hset, ha1, mul_one]

/-- Cherry count `c(s)` of an isochronous event sequence `s : EventSeq .iso n`: the number of
internal nodes `j ∈ {0, ..., n - 2}` with both descendant slots still open (`D_{n-2, j} = 2`). -/
def cherryCount {n : ℕ} (s : EventSeq .iso n) : ℕ :=
  ((Finset.range (n - 1)).filter (fun j => openLineages s.a s.e (n - 2) j = 2)).card

lemma iso_chosenBranchNodes_card {n : ℕ} (hn : 2 ≤ n) (s : EventSeq .iso n) :
    (chosenBranchNodes s (n - 2)).card = n - 1 - cherryCount s := by
  have hm : size .iso n = n - 1 := rfl
  have hn1 : n - 2 + 1 = n - 1 := by omega
  have hpart :
      (chosenBranchNodes s (n - 2)).card + cherryCount s = (Finset.range (n - 1)).card := by
    unfold chosenBranchNodes cherryCount
    rw [hn1]
    have hdisj : Disjoint
        ((Finset.range (n - 1)).filter (fun j =>
          (j = 0 ∨ s.e j = 1) ∧ openLineages s.a s.e (n - 2) j ≤ 1))
        ((Finset.range (n - 1)).filter (fun j => openLineages s.a s.e (n - 2) j = 2)) := by
      rw [Finset.disjoint_filter]
      intro j _ h1 h2
      omega
    rw [← Finset.card_union_of_disjoint hdisj]
    congr 1
    ext j
    simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_range]
    constructor
    · rintro (⟨hj, _⟩ | ⟨hj, _⟩) <;> exact hj
    · intro hj
      have hbr : j = 0 ∨ s.e j = 1 := by
        by_cases hj0 : j = 0
        · exact Or.inl hj0
        · exact Or.inr (s.valid_e j (by omega) (by rw [hm]; omega))
      have hbd := s.openLineages_bounds (i := n - 2) (by rw [hm]; omega) j
      by_cases h2 : openLineages s.a s.e (n - 2) j = 2
      · exact Or.inr ⟨hj, h2⟩
      · exact Or.inl ⟨hj, hbr, by omega⟩
  rw [Finset.card_range] at hpart
  omega

lemma iso_prod_totalLineages {n : ℕ} (hn : 2 ≤ n) (s : EventSeq .iso n) :
    ∏ i ∈ Finset.Ico 1 (n - 1), totalLineages s.e (i - 1) = ((n - 1).factorial : ℤ) := by
  have hrec : ∀ k, k ≤ n - 2 →
      ∏ i ∈ Finset.Ico 1 (k + 1), totalLineages s.e (i - 1) = ((k + 1).factorial : ℤ) := by
    intro k
    induction k with
    | zero =>
        intro _
        simp
    | succ k ih =>
        intro hk
        rw [Finset.prod_Ico_succ_top (by omega : 1 ≤ k + 1), ih (by omega)]
        simp only [Nat.add_sub_cancel]
        rw [s.totalLineages_iso (by simp [size]; omega)]
        conv_rhs => rw [Nat.factorial_succ (k + 1)]
        push_cast
        ring
  have h1 := hrec (n - 2) le_rfl
  have heq : n - 2 + 1 = n - 1 := by omega
  rwa [heq] at h1

/-- **Corollary 1 (isochronous)**: On `S_n^iso` (`n ≥ 2`), zero-initialization yields the exact
Yule / Kingman / Tajima / homogeneous birth-death distribution
`∏_{i=1}^{n-2} q^neut(a_i | s_{<i}) = 2^{n - 1 - c(s)} / (n - 1)!`. -/
theorem neutral_prod_iso {n : ℕ} (hn : 2 ≤ n) (s : EventSeq .iso n) :
    ∏ i ∈ Finset.Ico 1 (size .iso n), qNeut s i (s.a i) =
      (2 : ℝ) ^ (n - 1 - cherryCount s) / ((n - 1).factorial : ℝ) := by
  have hm : size .iso n = n - 1 := rfl
  rw [hm]
  unfold qNeut
  rw [Finset.prod_div_distrib]
  have hnum_z := prod_openLineages_eq_two_pow s (k := n - 2) (by rw [hm]; omega)
  have heq : n - 2 + 1 = n - 1 := by omega
  rw [heq, iso_chosenBranchNodes_card hn s] at hnum_z
  have hnum : ∏ i ∈ Finset.Ico 1 (n - 1), (openLineages s.a s.e (i - 1) (s.a i) : ℝ) =
      (2 : ℝ) ^ (n - 1 - cherryCount s) := by
    exact_mod_cast hnum_z
  have hden : ∏ i ∈ Finset.Ico 1 (n - 1), (totalLineages s.e (i - 1) : ℝ) =
      ((n - 1).factorial : ℝ) := by
    exact_mod_cast iso_prod_totalLineages hn s
  rw [hnum, hden]

lemma het_branchNodes_card {n : ℕ} (hn : 2 ≤ n) (s : EventSeq .het n) :
    ((Finset.range (size .het n)).filter (fun j => j = 0 ∨ s.e j = 1)).card = n - 1 := by
  have hm : size .het n = 2 * n - 2 := rfl
  set B := (Finset.Ico 1 (2 * n - 2)).filter (fun j => s.e j = 1)
  set S := (Finset.Ico 1 (2 * n - 2)).filter (fun j => s.e j = -1)
  have hdisj : Disjoint B S := by
    rw [Finset.disjoint_filter]
    intro j _ h1 h2; omega
  have hunion : B ∪ S = Finset.Ico 1 (2 * n - 2) := by
    ext j
    simp only [B, S, Finset.mem_union, Finset.mem_filter, Finset.mem_Ico]
    constructor
    · rintro (⟨hj, _⟩ | ⟨hj, _⟩) <;> exact hj
    · intro hj
      rcases s.e_eq_pm_one hj.1 (by rw [hm]; exact hj.2) with hm1 | hp1
      · exact Or.inr ⟨hj, hm1⟩
      · exact Or.inl ⟨hj, hp1⟩
  have hcard_sum : B.card + S.card = 2 * n - 3 := by
    rw [← Finset.card_union_of_disjoint hdisj, hunion, Nat.card_Ico]
    omega
  have hsum_e : ∑ i ∈ Finset.Ico 1 (2 * n - 2), s.e i = (B.card : ℤ) - (S.card : ℤ) := by
    rw [← hunion, Finset.sum_union hdisj]
    have hB : ∑ i ∈ B, s.e i = (B.card : ℤ) := by
      have : ∀ i ∈ B, s.e i = 1 := fun i hi => (Finset.mem_filter.mp hi).2
      rw [Finset.sum_congr rfl this, Finset.sum_const, nsmul_eq_mul, mul_one]
    have hS : ∑ i ∈ S, s.e i = -(S.card : ℤ) := by
      have : ∀ i ∈ S, s.e i = -1 := fun i hi => (Finset.mem_filter.mp hi).2
      rw [Finset.sum_congr rfl this, Finset.sum_const, nsmul_eq_mul]
      ring
    rw [hB, hS]
    ring
  have htel : ∀ k, k ≤ 2 * n - 3 →
      ∑ i ∈ Finset.Ico 1 (k + 1), s.e i = totalLineages s.e k - 2 := by
    intro k
    induction k with
    | zero => simp [totalLineages]
    | succ k ih =>
        intro hk
        rw [Finset.sum_Ico_succ_top (by omega : 1 ≤ k + 1), ih (by omega)]
        simp only [totalLineages]
        ring
  have htel_end := htel (2 * n - 3) le_rfl
  have heq : 2 * n - 3 + 1 = 2 * n - 2 := by omega
  rw [heq] at htel_end
  have hN_end : totalLineages s.e (2 * n - 3) = 1 := by
    have := (s.het_penultimate_and_last hn).2.2
    simpa [size, show 2 * n - 2 - 1 = 2 * n - 3 by omega] using this
  have hB_card : B.card = n - 2 := by omega
  have hfull : (Finset.range (size .het n)).filter (fun j => j = 0 ∨ s.e j = 1) =
      insert 0 B := by
    ext j
    simp only [B, hm, Finset.mem_insert, Finset.mem_filter, Finset.mem_range, Finset.mem_Ico]
    by_cases hj0 : j = 0
    · subst hj0
      simp only [true_or, iff_true, and_true]
      omega
    · simp only [hj0, false_or]
      constructor
      · rintro ⟨hj1, hj2⟩; exact ⟨⟨by omega, hj1⟩, hj2⟩
      · rintro ⟨⟨_, hj1⟩, hj2⟩; exact ⟨hj1, hj2⟩
  have h0_not : (0 : ℕ) ∉ B := by
    simp [B]
  rw [hfull, Finset.card_insert_of_notMem h0_not, hB_card]
  omega

lemma het_chosenBranchNodes_card {n : ℕ} (hn : 2 ≤ n) (s : EventSeq .het n) :
    (chosenBranchNodes s (size .het n - 1)).card = n - 1 := by
  have hm := size_het_ge_two hn
  have hN1 := (s.het_penultimate_and_last hn).2.2
  have hle1 : ∀ j < size .het n, openLineages s.a s.e (size .het n - 1) j ≤ 1 := by
    intro j hj
    have hsum := s.sum_openLineages (i := size .het n - 1) (by omega)
    have hm_eq : size .het n - 1 + 1 = size .het n := by omega
    rw [hm_eq, hN1] at hsum
    have hsingle : openLineages s.a s.e (size .het n - 1) j ≤
        ∑ u ∈ Finset.range (size .het n), openLineages s.a s.e (size .het n - 1) u :=
      Finset.single_le_sum (fun u _ => (s.openLineages_bounds (by omega) u).1)
        (Finset.mem_range.mpr hj)
    omega
  have hset : chosenBranchNodes s (size .het n - 1) =
      (Finset.range (size .het n)).filter (fun j => j = 0 ∨ s.e j = 1) := by
    ext j
    unfold chosenBranchNodes
    rw [show size .het n - 1 + 1 = size .het n by omega]
    simp only [Finset.mem_filter, Finset.mem_range]
    constructor
    · rintro ⟨hj, hbr, _⟩; exact ⟨hj, hbr⟩
    · rintro ⟨hj, hbr⟩; exact ⟨hj, hbr, hle1 j hj⟩
  rw [hset, het_branchNodes_card hn s]

/-- **Corollary 1 (heterochronous neutral product)**: On `S_n^het` (`n ≥ 2`),
`∏_{i=1}^{2n-3} q^neut(a_i | s_{<i}) = 2^{n - 1} / ∏_{i=1}^{2n-3} N_{i-1}`. -/
theorem neutral_prod_het {n : ℕ} (hn : 2 ≤ n) (s : EventSeq .het n) :
    ∏ i ∈ Finset.Ico 1 (size .het n), qNeut s i (s.a i) =
      (2 : ℝ) ^ (n - 1) / ∏ i ∈ Finset.Ico 1 (size .het n), (totalLineages s.e (i - 1) : ℝ) := by
  have hm := size_het_ge_two hn
  unfold qNeut
  rw [Finset.prod_div_distrib]
  have hnum_z := prod_openLineages_eq_two_pow s (k := size .het n - 1) (by omega)
  rw [show size .het n - 1 + 1 = size .het n by omega, het_chosenBranchNodes_card hn s] at hnum_z
  have hnum : ∏ i ∈ Finset.Ico 1 (size .het n),
      (openLineages s.a s.e (i - 1) (s.a i) : ℝ) = (2 : ℝ) ^ (n - 1) := by
    exact_mod_cast hnum_z
  rw [hnum]

/-- **Corollary 1 (heterochronous fixed-diagonal conditional law)** (`main.tex` L561-562):
If the diagonal transition probabilities `r(i, e, e_i)` depend only on the diagonal sequence `e`
and assign positive probability `p_diag(e) = ∏_{i=1}^{m-1} r(i, e, e_i) > 0`, then the
zero-initialized joint distribution `p(s) = (∏ q^neut) * p_diag(e)` satisfies
`p(s) / p_diag(e) = 2^{n - 1} / ∏_{i=1}^{m-1} N_{i-1}`. -/
theorem cor_zero_init_het_cond {n : ℕ} (hn : 2 ≤ n) (s : EventSeq .het n)
    (r_diag : ℕ → (ℕ → ℤ) → ℤ → ℝ)
    (hpos : 0 < ∏ i ∈ Finset.Ico 1 (size .het n), r_diag i s.e (s.e i)) :
    let p_diag := ∏ i ∈ Finset.Ico 1 (size .het n), r_diag i s.e (s.e i)
    let p_joint := (∏ i ∈ Finset.Ico 1 (size .het n), qNeut s i (s.a i)) * p_diag
    p_joint / p_diag =
      (2 : ℝ) ^ (n - 1) / ∏ i ∈ Finset.Ico 1 (size .het n), (totalLineages s.e (i - 1) : ℝ) := by
  intro p_diag p_joint
  have hne : p_diag ≠ 0 := ne_of_gt hpos
  simp only [p_joint, mul_div_cancel_right₀ _ hne]
  exact neutral_prod_het hn s

/-- **Up-down pairing denominator identity** (`main.tex` L894):
For every `s : EventSeq .het n` (`n ≥ 2`),
`∏_{i=1}^{m-1} N_{i-1} = ∏_{0 ≤ i < m, i = 0 ∨ e_i = +1} N_i (N_i - 1)`. -/
theorem het_denom_eq_coalescent_prod {n : ℕ} (hn : 2 ≤ n) (s : EventSeq .het n) :
    ∏ i ∈ Finset.Ico 1 (size .het n), totalLineages s.e (i - 1) =
      ∏ i ∈ (Finset.range (size .het n)).filter (fun i => i = 0 ∨ s.e i = 1),
        totalLineages s.e i * (totalLineages s.e i - 1) := by
  have hm := size_het_ge_two hn
  have htel : ∀ k, k < size .het n →
      (∏ i ∈ Finset.Ico 1 (k + 1), totalLineages s.e (i - 1)) *
        ((totalLineages s.e k).toNat.factorial : ℤ) =
      (∏ i ∈ (Finset.Ico 1 (k + 1)).filter (fun i => s.e i = 1),
        totalLineages s.e i * (totalLineages s.e i - 1)) * 2 := by
    intro k
    induction k with
    | zero =>
        intro _
        simp [totalLineages]
    | succ k ih =>
        intro hk
        have hN_prev_pos := s.totalLineages_pos (i := k) (by omega)
        have hN_curr_pos := s.totalLineages_pos (i := k + 1) hk
        have hprev := ih (by omega)
        rw [Finset.prod_Ico_succ_top (by omega : 1 ≤ k + 1)]
        simp only [Nat.add_sub_cancel]
        have hIco : Finset.Ico 1 (k + 1 + 1) = insert (k + 1) (Finset.Ico 1 (k + 1)) := by
          ext x
          simp only [Finset.mem_Ico, Finset.mem_insert]
          omega
        have hnot : k + 1 ∉ Finset.Ico 1 (k + 1) := by simp
        rw [hIco, Finset.filter_insert]
        rcases s.e_eq_pm_one (i := k + 1) (by omega) hk with hm1 | hp1
        · -- Down-step e_{k+1} = -1: N_{k+1} = N_k - 1
          have hne : ¬(s.e (k + 1) = 1) := by omega
          rw [ite_eq_right_iff.mpr (fun h => absurd h hne)]
          have hN_eq : totalLineages s.e (k + 1) = totalLineages s.e k - 1 := by
            simp [totalLineages, hm1]; ring
          have hfac : totalLineages s.e k * ((totalLineages s.e (k + 1)).toNat.factorial : ℤ) =
              ((totalLineages s.e k).toNat.factorial : ℤ) := by
            have hto : (totalLineages s.e k).toNat = (totalLineages s.e (k + 1)).toNat + 1 := by
              omega
            rw [hto, Nat.factorial_succ]
            have hcast : ((totalLineages s.e (k + 1)).toNat + 1 : ℤ) = totalLineages s.e k := by
              omega
            push_cast
            rw [hcast]
          calc
            (∏ i ∈ Finset.Ico 1 (k + 1), totalLineages s.e (i - 1)) * totalLineages s.e k *
                ((totalLineages s.e (k + 1)).toNat.factorial : ℤ)
              = (∏ i ∈ Finset.Ico 1 (k + 1), totalLineages s.e (i - 1)) *
                  (totalLineages s.e k * ((totalLineages s.e (k + 1)).toNat.factorial : ℤ)) := by
                ring
            _ = (∏ i ∈ Finset.Ico 1 (k + 1), totalLineages s.e (i - 1)) *
                  ((totalLineages s.e k).toNat.factorial : ℤ) := by rw [hfac]
            _ = (∏ i ∈ (Finset.Ico 1 (k + 1)).filter (fun i => s.e i = 1),
                  totalLineages s.e i * (totalLineages s.e i - 1)) * 2 := hprev
        · -- Up-step e_{k+1} = +1: N_{k+1} = N_k + 1
          rw [ite_eq_left_iff.mpr (fun h => absurd hp1 h)]
          have hnotf : k + 1 ∉ (Finset.Ico 1 (k + 1)).filter (fun i => s.e i = 1) := by
            simp [hnot]
          rw [Finset.prod_insert hnotf]
          have hN_eq : totalLineages s.e (k + 1) = totalLineages s.e k + 1 := by
            simp [totalLineages, hp1]
          have hfac : ((totalLineages s.e (k + 1)).toNat.factorial : ℤ) =
              totalLineages s.e (k + 1) * ((totalLineages s.e k).toNat.factorial : ℤ) := by
            have hto : (totalLineages s.e (k + 1)).toNat = (totalLineages s.e k).toNat + 1 := by
              omega
            rw [hto, Nat.factorial_succ]
            have hcast : ((totalLineages s.e k).toNat + 1 : ℤ) = totalLineages s.e (k + 1) := by
              omega
            push_cast
            rw [hcast]
          calc
            (∏ i ∈ Finset.Ico 1 (k + 1), totalLineages s.e (i - 1)) * totalLineages s.e k *
                ((totalLineages s.e (k + 1)).toNat.factorial : ℤ)
              = (totalLineages s.e (k + 1) * (totalLineages s.e (k + 1) - 1)) *
                  ((∏ i ∈ Finset.Ico 1 (k + 1), totalLineages s.e (i - 1)) *
                    ((totalLineages s.e k).toNat.factorial : ℤ)) := by
                rw [hfac, hN_eq]; ring
            _ = (totalLineages s.e (k + 1) * (totalLineages s.e (k + 1) - 1)) *
                  ((∏ i ∈ (Finset.Ico 1 (k + 1)).filter (fun i => s.e i = 1),
                    totalLineages s.e i * (totalLineages s.e i - 1)) * 2) := by
                rw [hprev]
            _ = totalLineages s.e (k + 1) * (totalLineages s.e (k + 1) - 1) *
                  (∏ i ∈ (Finset.Ico 1 (k + 1)).filter (fun i => s.e i = 1),
                    totalLineages s.e i * (totalLineages s.e i - 1)) * 2 := by
                ring
  have hend := htel (size .het n - 1) (by omega)
  have hm_eq : size .het n - 1 + 1 = size .het n := by omega
  have hN_end := (s.het_penultimate_and_last hn).2.2
  rw [hm_eq, hN_end] at hend
  simp only [Int.toNat_one, Nat.factorial_one, Nat.cast_one, mul_one] at hend
  have hset : (Finset.range (size .het n)).filter (fun i => i = 0 ∨ s.e i = 1) =
      insert 0 ((Finset.Ico 1 (size .het n)).filter (fun i => s.e i = 1)) := by
    ext i
    simp only [Finset.mem_insert, Finset.mem_filter, Finset.mem_range, Finset.mem_Ico]
    by_cases hi0 : i = 0
    · subst hi0; simp only [true_or, iff_true, and_true]; omega
    · simp only [hi0, false_or]
      constructor
      · rintro ⟨h1, h2⟩; exact ⟨⟨by omega, h1⟩, h2⟩
      · rintro ⟨⟨_, h1⟩, h2⟩; exact ⟨h1, h2⟩
  have h0_not : (0 : ℕ) ∉ (Finset.Ico 1 (size .het n)).filter (fun i => s.e i = 1) := by simp
  rw [hset, Finset.prod_insert h0_not]
  have h0_val : totalLineages s.e 0 * (totalLineages s.e 0 - 1) = 2 := by
    simp [totalLineages]
  rw [h0_val, mul_comm, hend]

end TimetreeLM
