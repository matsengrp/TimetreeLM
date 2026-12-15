import Mathlib.Data.Finset.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-!
# Open-Lineage Dynamics and Event-Rank Bijection (Definition 1, Lemma S1, Theorem S1)

This file formalizes:
- **Definition 1** (`main.tex` L516-533): Valid event sequences `EventSeq r n` (`S_n^iso` and
  `S_n^het`), admissible diagonal increments `AdmissibleDiag`, open-lineage counts `openLineages`
  (`D_{i,j}`), extant lineage counts `totalLineages` (`N_i`), and active parents `activeParents`
  (`A_i`).
- **Background Theorem S1** (`main.tex` L767-775): Valid `F`-matrices `FMatrix r n` (`F_n^iso` and
  `F_n^het`) with off-diagonal bounds `L_off`, `U_off` and diagonal bounds `L_diag`, `U_diag`.
- **Lemma S1** (`main.tex` L780-805): Open-lineage dynamics for every `F : FMatrix r n`.
- **Theorem S1** (`main.tex` L807-818): Explicit two-sided inverse maps
  `Phi : FMatrix r n → EventSeq r n` and `Psi : EventSeq r n → FMatrix r n`, packaged as
  `eventRankEquiv : FMatrix r n ≃ EventSeq r n`.
-/

namespace TimetreeLM

/-- The tree regime: isochronous (`m = n - 1`) or fully heterochronous (`m = 2n - 2`). -/
inductive Regime : Type
  | iso
  | het
  deriving DecidableEq, Repr

/-- Matrix size `m` as a function of regime and leaf count `n`. -/
def size (r : Regime) (n : ℕ) : ℕ :=
  match r with
  | .iso => n - 1
  | .het => 2 * n - 2

lemma size_pos {r : Regime} {n : ℕ} (hn : 2 ≤ n) : 1 ≤ size r n := by
  cases r <;> simp [size] <;> omega

lemma size_het_ge_two {n : ℕ} (hn : 2 ≤ n) : 2 ≤ size .het n := by
  simp [size]; omega

lemma size_het_even (n : ℕ) : size .het n % 2 = 0 := by
  simp [size]; omega

/-! ### Definition 1: Valid Event Sequences `S_n` -/

/-- Admissible diagonal increments `E_i^diag(N)` (`main.tex` Eq. `eq:def_Ediag_main`, L521-525). -/
def AdmissibleDiag (r : Regime) (m i : ℕ) (N e : ℤ) : Prop :=
  match r with
  | .iso => e = 1
  | .het => (e = -1 ∨ e = 1) ∧ 1 ≤ N + e ∧ N + e ≤ (m : ℤ) - (i : ℤ)

instance (r : Regime) (m i : ℕ) (N e : ℤ) : Decidable (AdmissibleDiag r m i N e) := by
  cases r <;> unfold AdmissibleDiag <;> infer_instance

/-- Open descendant edge counts `D_{i,j}` produced by running Definition 1 on `(a, e)`. -/
def openLineages (a : ℕ → ℕ) (e : ℕ → ℤ) : ℕ → ℕ → ℤ
  | 0, j => if j = 0 then 2 else 0
  | i + 1, j =>
      if j ≤ i then
        openLineages a e i j - (if j = a (i + 1) then 1 else 0)
      else if j = i + 1 then
        1 + e (i + 1)
      else 0

/-- Total extant lineages `N_i` after step `i` (`N_0 = 2`, `N_i = N_{i-1} + e_i`). -/
def totalLineages (e : ℕ → ℤ) : ℕ → ℤ
  | 0 => 2
  | i + 1 => totalLineages e i + e (i + 1)

/-- Active parent set `A_i = {j ∈ {0, ..., i - 1} : D_{i-1, j} ≥ 1}` for step `i ≥ 1`. -/
def activeParents (a : ℕ → ℕ) (e : ℕ → ℤ) (i : ℕ) : Finset ℕ :=
  (Finset.range i).filter (fun j => 1 ≤ openLineages a e (i - 1) j)

lemma mem_activeParents {a : ℕ → ℕ} {e : ℕ → ℤ} {i j : ℕ} :
    j ∈ activeParents a e i ↔ j < i ∧ 1 ≤ openLineages a e (i - 1) j := by
  simp [activeParents]

lemma openLineages_eq_zero_of_gt (a : ℕ → ℕ) (e : ℕ → ℤ) (i j : ℕ) (h : i < j) :
    openLineages a e i j = 0 := by
  cases i with
  | zero =>
      simp only [openLineages]
      rw [if_neg (by omega)]
  | succ i =>
      simp only [openLineages]
      rw [if_neg (by omega), if_neg (by omega)]

lemma openLineages_prefix_eq {a₁ a₂ : ℕ → ℕ} {e₁ e₂ : ℕ → ℤ} {i : ℕ}
    (ha : ∀ k, 1 ≤ k → k ≤ i → a₁ k = a₂ k)
    (he : ∀ k, 1 ≤ k → k ≤ i → e₁ k = e₂ k) :
    ∀ j, openLineages a₁ e₁ i j = openLineages a₂ e₂ i j := by
  induction i with
  | zero =>
      intro j; rfl
  | succ i ih =>
      intro j
      simp only [openLineages]
      have ha_i : a₁ (i + 1) = a₂ (i + 1) := ha (i + 1) (by omega) le_rfl
      have he_i : e₁ (i + 1) = e₂ (i + 1) := he (i + 1) (by omega) le_rfl
      rw [ha_i, he_i]
      by_cases h1 : j ≤ i
      · simp only [h1, ↓reduceIte]
        rw [ih (fun k hk1 hk2 => ha k hk1 (by omega)) (fun k hk1 hk2 => he k hk1 (by omega)) j]
      · simp only [h1, ↓reduceIte]

lemma totalLineages_prefix_eq {e₁ e₂ : ℕ → ℤ} {i : ℕ}
    (he : ∀ k, 1 ≤ k → k ≤ i → e₁ k = e₂ k) :
    totalLineages e₁ i = totalLineages e₂ i := by
  induction i with
  | zero => rfl
  | succ i ih =>
      simp only [totalLineages]
      rw [ih (fun k hk1 hk2 => he k hk1 (by omega)), he (i + 1) (by omega) le_rfl]

lemma sum_openLineages_eq_totalLineages {a : ℕ → ℕ} {e : ℕ → ℤ} {i : ℕ}
    (ha : ∀ k, 1 ≤ k → k ≤ i → a k < k) :
    ∑ j ∈ Finset.range (i + 1), openLineages a e i j = totalLineages e i := by
  induction i with
  | zero =>
      simp [openLineages, totalLineages]
  | succ i ih =>
      rw [Finset.sum_range_succ]
      have hdiag : openLineages a e (i + 1) (i + 1) = 1 + e (i + 1) := by
        simp [openLineages]
      rw [hdiag]
      have hbody : ∑ j ∈ Finset.range (i + 1), openLineages a e (i + 1) j =
          ∑ j ∈ Finset.range (i + 1),
            (openLineages a e i j - if j = a (i + 1) then (1 : ℤ) else 0) := by
        refine Finset.sum_congr rfl ?_
        intro j hj
        have hj' : j ≤ i := Nat.lt_succ_iff.mp (Finset.mem_range.mp hj)
        simp [openLineages, hj']
      rw [hbody, Finset.sum_sub_distrib,
        ih (fun k hk1 hk2 => ha k hk1 (by omega))]
      have hmem : a (i + 1) ∈ Finset.range (i + 1) :=
        Finset.mem_range.mpr (ha (i + 1) (by omega) le_rfl)
      have hsum_ind : ∑ j ∈ Finset.range (i + 1), (if j = a (i + 1) then (1 : ℤ) else 0) = 1 := by
        simp [hmem]
      rw [hsum_ind]
      simp [totalLineages]
      ring

/-- **Definition 1**: Space `S_n` (`S_n^iso` or `S_n^het`) of valid event sequences.
Values outside `1 ≤ i < size r n` are canonically normalized to `0`. -/
structure EventSeq (r : Regime) (n : ℕ) where
  a : ℕ → ℕ
  e : ℕ → ℤ
  valid_a : ∀ i, 1 ≤ i → i < size r n → a i < i ∧ 1 ≤ openLineages a e (i - 1) (a i)
  valid_e : ∀ i, 1 ≤ i → i < size r n → AdmissibleDiag r (size r n) i (totalLineages e (i - 1)) (e i)
  a_out : ∀ i, ¬(1 ≤ i ∧ i < size r n) → a i = 0
  e_out : ∀ i, ¬(1 ≤ i ∧ i < size r n) → e i = 0

@[ext]
lemma EventSeq.ext {r : Regime} {n : ℕ} {s₁ s₂ : EventSeq r n}
    (ha : ∀ i, 1 ≤ i → i < size r n → s₁.a i = s₂.a i)
    (he : ∀ i, 1 ≤ i → i < size r n → s₁.e i = s₂.e i) : s₁ = s₂ := by
  rcases s₁ with ⟨a₁, e₁, _, _, ha₁, he₁⟩
  rcases s₂ with ⟨a₂, e₂, _, _, ha₂, he₂⟩
  simp only [EventSeq.mk.injEq]
  constructor
  · funext i
    by_cases h : 1 ≤ i ∧ i < size r n
    · exact ha i h.1 h.2
    · rw [ha₁ i h, ha₂ i h]
  · funext i
    by_cases h : 1 ≤ i ∧ i < size r n
    · exact he i h.1 h.2
    · rw [he₁ i h, he₂ i h]

lemma EventSeq.e_eq_pm_one {r : Regime} {n : ℕ} (s : EventSeq r n) {i : ℕ}
    (hi1 : 1 ≤ i) (hi2 : i < size r n) : s.e i = -1 ∨ s.e i = 1 := by
  have hv := s.valid_e i hi1 hi2
  cases r with
  | iso => exact Or.inr hv
  | het => exact hv.1

lemma EventSeq.openLineages_bounds {r : Regime} {n : ℕ} (s : EventSeq r n) {i : ℕ}
    (hi : i < size r n) :
    ∀ j, 0 ≤ openLineages s.a s.e i j ∧ openLineages s.a s.e i j ≤ 2 := by
  induction i with
  | zero =>
      intro j
      simp only [openLineages]
      split_ifs <;> omega
  | succ i ih =>
      intro j
      have hi' : i < size r n := by omega
      have hih := ih hi'
      have hva := s.valid_a (i + 1) (by omega) hi
      have hve := s.e_eq_pm_one (by omega) hi
      simp only [openLineages]
      split_ifs with h1 h2 h3
      · subst h2
        have ⟨_, hle⟩ := hih (s.a (i + 1))
        simp only [Nat.add_sub_cancel] at hva
        omega
      · have := hih j
        omega
      · omega
      · omega

lemma EventSeq.sum_openLineages {r : Regime} {n : ℕ} (s : EventSeq r n) {i : ℕ}
    (hi : i < size r n) :
    ∑ j ∈ Finset.range (i + 1), openLineages s.a s.e i j = totalLineages s.e i :=
  sum_openLineages_eq_totalLineages (fun k hk1 hk2 => (s.valid_a k hk1 (by omega)).1)

lemma EventSeq.totalLineages_iso {n : ℕ} (s : EventSeq .iso n) {i : ℕ} (hi : i < size .iso n) :
    totalLineages s.e i = (i : ℤ) + 2 := by
  induction i with
  | zero => simp [totalLineages]
  | succ i ih =>
      have hv : s.e (i + 1) = 1 := s.valid_e (i + 1) (by omega) hi
      simp only [totalLineages, hv, ih (by omega)]
      push_cast
      ring

lemma EventSeq.totalLineages_pos {r : Regime} {n : ℕ} (s : EventSeq r n) {i : ℕ}
    (hi : i < size r n) : 1 ≤ totalLineages s.e i := by
  cases i with
  | zero => simp [totalLineages]
  | succ i =>
      cases r with
      | iso =>
          rw [s.totalLineages_iso hi]; omega
      | het =>
          have hv := s.valid_e (i + 1) (by omega) hi
          simp only [AdmissibleDiag, Nat.add_sub_cancel] at hv
          simp only [totalLineages]
          omega

lemma EventSeq.het_totalLineages_bounds {n : ℕ} (hn : 2 ≤ n) (s : EventSeq .het n)
    {i : ℕ} (hi : i < size .het n) :
    1 ≤ totalLineages s.e i ∧ totalLineages s.e i ≤ (size .het n : ℤ) - (i : ℤ) := by
  cases i with
  | zero =>
      have hm := size_het_ge_two hn
      simp only [totalLineages, CharP.cast_eq_zero, sub_zero]
      omega
  | succ i =>
      have hv := s.valid_e (i + 1) (by omega) hi
      simp only [AdmissibleDiag, Nat.add_sub_cancel] at hv
      simp only [totalLineages]
      exact ⟨hv.2.1, hv.2.2⟩

lemma EventSeq.het_totalLineages_parity {n : ℕ} (s : EventSeq .het n)
    {i : ℕ} (hi : i < size .het n) :
    totalLineages s.e i % 2 = (i : ℤ) % 2 := by
  induction i with
  | zero => simp [totalLineages]
  | succ i ih =>
      have hv := (s.valid_e (i + 1) (by omega) hi).1
      have hprev := ih (by omega)
      simp only [totalLineages]
      push_cast
      omega

lemma EventSeq.het_penultimate_and_last {n : ℕ} (hn : 2 ≤ n) (s : EventSeq .het n) :
    totalLineages s.e (size .het n - 2) = 2 ∧
    s.e (size .het n - 1) = -1 ∧
    totalLineages s.e (size .het n - 1) = 1 := by
  have hm := size_het_ge_two hn
  have heven := size_het_even n
  have hb2 := s.het_totalLineages_bounds hn (i := size .het n - 2) (by omega)
  have hp2 := s.het_totalLineages_parity (i := size .het n - 2) (by omega)
  have hN2 : totalLineages s.e (size .het n - 2) = 2 := by omega
  have hb1 := s.het_totalLineages_bounds hn (i := size .het n - 1) (by omega)
  have hN1 : totalLineages s.e (size .het n - 1) = 1 := by omega
  have hstep : totalLineages s.e (size .het n - 1) =
      totalLineages s.e (size .het n - 2) + s.e (size .het n - 1) := by
    have heq : size .het n - 1 = (size .het n - 2) + 1 := by omega
    conv_lhs => rw [heq]
    simp only [totalLineages, ← heq]
  exact ⟨hN2, by omega, hN1⟩

lemma EventSeq.activeParents_nonempty {r : Regime} {n : ℕ} (s : EventSeq r n)
    {i : ℕ} (hi1 : 1 ≤ i) (hi2 : i < size r n) :
    (activeParents s.a s.e i).Nonempty :=
  ⟨s.a i, mem_activeParents.mpr (s.valid_a i hi1 hi2)⟩

/-! ### Background Theorem S1: Valid `F`-Matrices `F_n` -/

/-- Convention `F_{i,j} = 0` for invalid indices `i < 0` or `j < 0`. -/
def getF (F : ℕ → ℕ → ℕ) (i j : ℤ) : ℤ :=
  if 0 ≤ i ∧ 0 ≤ j then (F i.toNat j.toNat : ℤ) else 0

lemma getF_nat (F : ℕ → ℕ → ℕ) (i j : ℕ) : getF F (i : ℤ) (j : ℤ) = (F i j : ℤ) := by
  simp [getF]

lemma getF_neg_right (F : ℕ → ℕ → ℕ) (i : ℤ) : getF F i (-1) = 0 := by
  simp [getF]

lemma getF_neg_left (F : ℕ → ℕ → ℕ) (j : ℤ) : getF F (-1) j = 0 := by
  simp [getF]

/-- Off-diagonal lower bound `L_F(i, j)` (`main.tex` Eq. `eq:supp_L_off`, L762). -/
def L_off (F : ℕ → ℕ → ℕ) (i j : ℕ) : ℤ :=
  max (getF F i ((j : ℤ) - 1))
    (max (getF F ((i : ℤ) - 1) j - 1)
         (getF F i ((j : ℤ) - 1) + getF F ((i : ℤ) - 1) j -
           getF F ((i : ℤ) - 1) ((j : ℤ) - 1) - 1))

/-- Off-diagonal upper bound `U_F(i, j)` (`main.tex` Eq. `eq:supp_U_off`, L763). -/
def U_off (F : ℕ → ℕ → ℕ) (i j : ℕ) : ℤ :=
  min (getF F ((i : ℤ) - 1) j)
      (getF F i ((j : ℤ) - 1) + getF F ((i : ℤ) - 1) j -
        getF F ((i : ℤ) - 1) ((j : ℤ) - 1))

/-- Diagonal bounds `L_F(i, i)` and `U_F(i, i)` (`main.tex` Eq. `eq:supp_LU_diag`, L764). -/
def L_diag (F : ℕ → ℕ → ℕ) (i : ℕ) : ℤ :=
  getF F ((i : ℤ) - 1) ((i : ℤ) - 1) - 1

def U_diag (F : ℕ → ℕ → ℕ) (i : ℕ) : ℤ :=
  getF F ((i : ℤ) - 1) ((i : ℤ) - 1) + 1

/-- Column difference `D_{i, j} := F_{i, j} - F_{i, j - 1}` (`main.tex` L778). -/
def colDiff (F : ℕ → ℕ → ℕ) (i j : ℕ) : ℤ :=
  getF F i j - getF F i ((j : ℤ) - 1)

/-- Row drop `Δ_{i, j} := F_{i - 1, j} - F_{i, j}` (`main.tex` L799), with `Δ_{i, -1} = 0`. -/
def rowDrop (F : ℕ → ℕ → ℕ) (i : ℕ) (j : ℤ) : ℤ :=
  getF F ((i : ℤ) - 1) j - getF F i j

lemma rowDrop_neg_one (F : ℕ → ℕ → ℕ) (i : ℕ) : rowDrop F i (-1) = 0 := by
  simp [rowDrop, getF_neg_right]

lemma sum_colDiff_eq (F : ℕ → ℕ → ℕ) (i k : ℕ) :
    ∑ j ∈ Finset.range (k + 1), colDiff F i j = (F i k : ℤ) := by
  induction k with
  | zero =>
      simp [colDiff, getF_nat, getF_neg_right]
  | succ k ih =>
      rw [Finset.sum_range_succ, ih]
      unfold colDiff
      have h1 : ((k + 1 : ℕ) : ℤ) - 1 = (k : ℤ) := by push_cast; ring
      rw [h1, getF_nat, getF_nat]
      ring

lemma getF_sub_U_off (F : ℕ → ℕ → ℕ) (i j : ℕ) :
    getF F ((i : ℤ) - 1) j - U_off F i j = max 0 (rowDrop F i ((j : ℤ) - 1)) := by
  unfold U_off rowDrop
  omega

lemma getF_sub_L_off (F : ℕ → ℕ → ℕ) (i j : ℕ) (hi : 1 ≤ i) :
    getF F ((i : ℤ) - 1) j - L_off F i j =
      min (colDiff F (i - 1) j + rowDrop F i ((j : ℤ) - 1))
          (min 1 (rowDrop F i ((j : ℤ) - 1) + 1)) := by
  unfold L_off colDiff rowDrop
  have hi_eq : ((i : ℤ) - 1) = ((i - 1 : ℕ) : ℤ) := by omega
  rw [hi_eq]
  omega

lemma colDiff_sub_eq_rowDrop_diff (F : ℕ → ℕ → ℕ) (i j : ℕ) (hi : 1 ≤ i) :
    colDiff F i j = colDiff F (i - 1) j - (rowDrop F i j - rowDrop F i ((j : ℤ) - 1)) := by
  unfold colDiff rowDrop
  have hi_eq : ((i : ℤ) - 1) = ((i - 1 : ℕ) : ℤ) := by omega
  rw [hi_eq]
  ring

/-- **Background Theorem S1** (`main.tex` L767-775): Characterization of valid `F`-matrices
`F_n` (`F_n^iso` or `F_n^het`). -/
structure FMatrix (r : Regime) (n : ℕ) where
  val : ℕ → ℕ → ℕ
  zero_out : ∀ i j, size r n ≤ i ∨ i < j → val i j = 0
  diag_pos : ∀ i, i < size r n → 1 ≤ val i i
  diag_cond : match r with
    | .iso => ∀ i, i < size .iso n → val i i = i + 2
    | .het => val 0 0 = 2 ∧
        (∀ i, i + 1 < size .het n →
          (val (i + 1) (i + 1) : ℤ) = (val i i : ℤ) + 1 ∨
          (val (i + 1) (i + 1) : ℤ) = (val i i : ℤ) - 1) ∧
        val (size .het n - 1) (size .het n - 1) = 1
  off_bounds : ∀ i j, i < size r n → j < i →
      (val i j : ℤ) = L_off val i j ∨ (val i j : ℤ) = U_off val i j
  off_forced : ∀ i j, i < size r n → j < i →
      val (i - 1) j = val (i - 1) (i - 1) → (val i j : ℤ) = L_off val i j

@[ext]
lemma FMatrix.ext {r : Regime} {n : ℕ} {F₁ F₂ : FMatrix r n}
    (h : ∀ i j, i < size r n → j ≤ i → F₁.val i j = F₂.val i j) : F₁ = F₂ := by
  rcases F₁ with ⟨v₁, hz₁, _, _, _, _⟩
  rcases F₂ with ⟨v₂, hz₂, _, _, _, _⟩
  simp only [FMatrix.mk.injEq]
  funext i j
  by_cases hij : i < size r n ∧ j ≤ i
  · exact h i j hij.1 hij.2
  · have hout : size r n ≤ i ∨ i < j := by omega
    rw [hz₁ i j hout, hz₂ i j hout]

/-! ### Lemma S1: Open-Lineage Dynamics -/

lemma FMatrix.val_zero_zero {r : Regime} {n : ℕ} (hn : 2 ≤ n) (F : FMatrix r n) :
    F.val 0 0 = 2 := by
  cases r with
  | iso => exact F.diag_cond 0 (size_pos hn)
  | het => exact F.diag_cond.1

lemma FMatrix.het_diag_parity {n : ℕ} (hn : 2 ≤ n) (F : FMatrix .het n)
    {i : ℕ} (hi : i < size .het n) :
    (F.val i i : ℤ) % 2 = (i : ℤ) % 2 := by
  induction i with
  | zero =>
      rw [F.val_zero_zero hn]
      simp
  | succ i ih =>
      have hstep := F.diag_cond.2.1 i hi
      have hprev := ih (by omega)
      push_cast
      omega

lemma FMatrix.het_diag_le {n : ℕ} (hn : 2 ≤ n) (F : FMatrix .het n)
    {i : ℕ} (hi : i < size .het n) :
    (F.val i i : ℤ) ≤ (size .het n : ℤ) - (i : ℤ) := by
  have hm := size_het_ge_two hn
  suffices h : ∀ d, d < size .het n →
      (F.val (size .het n - 1 - d) (size .het n - 1 - d) : ℤ) ≤ (d : ℤ) + 1 by
    have hd := h (size .het n - 1 - i) (by omega)
    have heq : size .het n - 1 - (size .het n - 1 - i) = i := by omega
    rw [heq] at hd
    omega
  intro d
  induction d with
  | zero =>
      intro _
      simp only [Nat.sub_zero, F.diag_cond.2.2]
      norm_num
  | succ d ih =>
      intro hd
      have hprev := ih (by omega)
      have hstep := F.diag_cond.2.1 (size .het n - 1 - (d + 1)) (by omega)
      have heq : size .het n - 1 - (d + 1) + 1 = size .het n - 1 - d := by omega
      rw [heq] at hstep
      omega

/-- **Lemma S1(3) diagonal part**: Diagonal increments `e_i = F_{i,i} - F_{i-1,i-1}` satisfy
`AdmissibleDiag`, and in `F_n^het`, `1 ≤ F_{i,i} ≤ m - i`, `F_{i,i} ≡ i (mod 2)`,
`F_{m-2, m-2} = 2`, and `e_{m-1} = -1`. -/
theorem FMatrix.diag_step_admissible {r : Regime} {n : ℕ} (hn : 2 ≤ n) (F : FMatrix r n)
    {i : ℕ} (hi1 : 1 ≤ i) (hi2 : i < size r n) :
    AdmissibleDiag r (size r n) i (F.val (i - 1) (i - 1) : ℤ)
      ((F.val i i : ℤ) - (F.val (i - 1) (i - 1) : ℤ)) := by
  cases r with
  | iso =>
      unfold AdmissibleDiag
      have h1 := F.diag_cond i hi2
      have h2 := F.diag_cond (i - 1) (by omega)
      omega
  | het =>
      unfold AdmissibleDiag
      have hstep := F.diag_cond.2.1 (i - 1) (by omega)
      have heq : i - 1 + 1 = i := by omega
      rw [heq] at hstep
      have hpos := F.diag_pos i hi2
      have hle := F.het_diag_le hn hi2
      refine ⟨by omega, by omega, by omega⟩

theorem FMatrix.het_penultimate_and_last {n : ℕ} (hn : 2 ≤ n) (F : FMatrix .het n) :
    F.val (size .het n - 2) (size .het n - 2) = 2 ∧
    (F.val (size .het n - 1) (size .het n - 1) : ℤ) -
      (F.val (size .het n - 2) (size .het n - 2) : ℤ) = -1 := by
  have hm := size_het_ge_two hn
  have heven := size_het_even n
  have hpos := F.diag_pos (size .het n - 2) (by omega)
  have hle := F.het_diag_le hn (i := size .het n - 2) (by omega)
  have hpar := F.het_diag_parity hn (i := size .het n - 2) (by omega)
  have h2 : F.val (size .het n - 2) (size .het n - 2) = 2 := by omega
  have h1 : F.val (size .het n - 1) (size .het n - 1) = 1 := F.diag_cond.2.2
  exact ⟨h2, by omega⟩

/-- Helper lemma for a single row transition `i - 1 → i` in Lemma S1. -/
private lemma rowDrop_step_properties {r : Regime} {n : ℕ} (F : FMatrix r n)
    {i : ℕ} (hi1 : 1 ≤ i) (hi2 : i < size r n)
    (hD_nonneg : ∀ j ≤ i - 1, 0 ≤ colDiff F.val (i - 1) j) :
    (∀ j < i,
      (rowDrop F.val i j = 0 ∨ rowDrop F.val i j = 1) ∧
      rowDrop F.val i ((j : ℤ) - 1) ≤ rowDrop F.val i j ∧
      (rowDrop F.val i ((j : ℤ) - 1) = 0 → colDiff F.val (i - 1) j = 0 → rowDrop F.val i j = 0) ∧
      (rowDrop F.val i ((j : ℤ) - 1) = 1 → rowDrop F.val i j = 1)) ∧
    rowDrop F.val i (i - 1 : ℕ) = 1 := by
  have hstep : ∀ j < i,
      (rowDrop F.val i j = 0 ∨ rowDrop F.val i j = 1) ∧
      rowDrop F.val i ((j : ℤ) - 1) ≤ rowDrop F.val i j ∧
      (rowDrop F.val i ((j : ℤ) - 1) = 0 → colDiff F.val (i - 1) j = 0 → rowDrop F.val i j = 0) ∧
      (rowDrop F.val i ((j : ℤ) - 1) = 1 → rowDrop F.val i j = 1) := by
    intro j
    induction j with
    | zero =>
        intro hj
        have hprev : rowDrop F.val i ((0 : ℕ) - 1 : ℤ) = 0 := by
          simpa using rowDrop_neg_one F.val i
        have hD0 := hD_nonneg 0 (by omega)
        have hmin := getF_sub_U_off F.val i 0
        have hmax := getF_sub_L_off F.val i 0 hi1
        have hbd := F.off_bounds i 0 hi2 hj
        have hrd : rowDrop F.val i (0 : ℕ) =
            getF F.val ((i : ℤ) - 1) (0 : ℕ) - (F.val i 0 : ℤ) := by
          unfold rowDrop
          rw [getF_nat]
        rcases hbd with hL | hU <;> omega
    | succ j ih =>
        intro hj
        have ⟨hprev01, _, _, _⟩ := ih (by omega)
        have hDj := hD_nonneg (j + 1) (by omega)
        have hmin := getF_sub_U_off F.val i (j + 1)
        have hmax := getF_sub_L_off F.val i (j + 1) hi1
        have hbd := F.off_bounds i (j + 1) hi2 hj
        have hrd : rowDrop F.val i (j + 1 : ℕ) =
            getF F.val ((i : ℤ) - 1) (j + 1 : ℕ) - (F.val i (j + 1) : ℤ) := by
          unfold rowDrop
          rw [getF_nat]
        have hsub : ((j + 1 : ℕ) : ℤ) - 1 = (j : ℤ) := by push_cast; ring
        rw [hsub] at hmin hmax ⊢
        rcases hbd with hL | hU <;> rcases hprev01 with hp0 | hp1 <;> omega
  refine ⟨hstep, ?_⟩
  -- Existence of j* = max {j ≤ i - 1 : D_{i-1, j} ≥ 1}, where F_{i-1, j*} = F_{i-1, i-1}
  have hsum_pos : 1 ≤ ∑ j ∈ Finset.range i, colDiff F.val (i - 1) j := by
    have heq : i = (i - 1) + 1 := by omega
    rw [heq, sum_colDiff_eq]
    exact_mod_cast F.diag_pos (i - 1) (by omega)
  have hex : ∃ j ∈ Finset.range i, 1 ≤ colDiff F.val (i - 1) j := by
    by_contra hall
    push_neg at hall
    have hzero : ∑ j ∈ Finset.range i, colDiff F.val (i - 1) j ≤ 0 := by
      refine Finset.sum_nonpos ?_
      intro j hj
      have := hall j hj
      omega
    omega
  set S := (Finset.range i).filter (fun j => 1 ≤ colDiff F.val (i - 1) j)
  have hSne : S.Nonempty := by
    rcases hex with ⟨j, hj1, hj2⟩
    exact ⟨j, Finset.mem_filter.mpr ⟨hj1, hj2⟩⟩
  set jstar := S.max' hSne
  have hjstar_mem : jstar ∈ S := Finset.max'_mem S hSne
  have hjstar_lt : jstar < i := Finset.mem_range.mp (Finset.mem_filter.mp hjstar_mem).1
  have hjstar_D : 1 ≤ colDiff F.val (i - 1) jstar := (Finset.mem_filter.mp hjstar_mem).2
  -- For all u with jstar < u < i, colDiff F.val (i - 1) u = 0
  have hzero_after : ∀ u, jstar < u → u < i → colDiff F.val (i - 1) u = 0 := by
    intro u hu1 hu2
    have hge := hD_nonneg u (by omega)
    by_contra hne
    have hu_mem : u ∈ S := Finset.mem_filter.mpr ⟨Finset.mem_range.mpr hu2, by omega⟩
    have hle := Finset.le_max' S u hu_mem
    omega
  -- Hence F_{i-1, jstar} = F_{i-1, i-1}
  have hF_eq : ∀ u, jstar ≤ u → u < i → F.val (i - 1) u = F.val (i - 1) jstar := by
    intro u hu1 hu2
    induction u with
    | zero =>
        have h0 : jstar = 0 := by omega
        rw [h0]
    | succ u ih =>
        by_cases hju : jstar ≤ u
        · have hz := hzero_after (u + 1) (by omega) hu2
          unfold colDiff at hz
          have hsub : ((u + 1 : ℕ) : ℤ) - 1 = (u : ℤ) := by push_cast; ring
          rw [hsub, getF_nat, getF_nat] at hz
          have ih' := ih hju (by omega)
          omega
        · have h1 : jstar = u + 1 := by omega
          rw [h1]
  have hforced_eq : F.val (i - 1) jstar = F.val (i - 1) (i - 1) :=
    (hF_eq (i - 1) (by omega) (by omega)).symm
  have hforced := F.off_forced i jstar hi2 hjstar_lt hforced_eq
  have hmax := getF_sub_L_off F.val i jstar hi1
  have hrd_jstar : rowDrop F.val i (jstar : ℕ) = 1 := by
    have hprev_nonneg : 0 ≤ rowDrop F.val i ((jstar : ℤ) - 1) := by
      rcases Nat.eq_zero_or_pos jstar with hj0 | hjpos
      · rw [hj0, show ((0 : ℕ) : ℤ) - 1 = -1 by norm_num, rowDrop_neg_one]
      · have hsub : (jstar : ℤ) - 1 = ((jstar - 1 : ℕ) : ℤ) := by omega
        rw [hsub]
        have ⟨h01, _, _, _⟩ := hstep (jstar - 1) (by omega)
        omega
    have hrd : rowDrop F.val i (jstar : ℕ) =
        getF F.val ((i : ℤ) - 1) (jstar : ℕ) - (F.val i jstar : ℤ) := by
      unfold rowDrop
      rw [getF_nat]
    omega
  -- Propagate rowDrop = 1 from jstar up to i - 1
  have hprop : ∀ u, jstar ≤ u → u < i → rowDrop F.val i (u : ℕ) = 1 := by
    intro u hu1 hu2
    induction u with
    | zero =>
        have h0 : jstar = 0 := by omega
        rwa [← h0]
    | succ u ih =>
        by_cases hju : jstar ≤ u
        · have hprev := ih hju (by omega)
          have ⟨_, _, _, h1⟩ := hstep (u + 1) hu2
          have hsub : ((u + 1 : ℕ) : ℤ) - 1 = (u : ℤ) := by push_cast; ring
          rw [hsub] at h1
          exact h1 hprev
        · have h1 : jstar = u + 1 := by omega
          rwa [← h1]
  exact hprop (i - 1) (by omega) (by omega)

/-- **Lemma S1(1)**: For every `F : FMatrix r n` (`n ≥ 2`) and `0 ≤ i < m`,
`D_{i, j} ∈ {0, 1, 2}` for all `j ≤ i` and `∑_{j=0}^i D_{i, j} = F_{i, i} ≥ 1`. -/
theorem FMatrix.colDiff_bounds {r : Regime} {n : ℕ} (hn : 2 ≤ n) (F : FMatrix r n)
    {i : ℕ} (hi : i < size r n) :
    ∀ j ≤ i, 0 ≤ colDiff F.val i j ∧ colDiff F.val i j ≤ 2 := by
  induction i with
  | zero =>
      intro j hj
      have hj0 : j = 0 := by omega
      subst hj0
      unfold colDiff
      rw [getF_nat, show ((0 : ℕ) : ℤ) - 1 = -1 by norm_num, getF_neg_right, F.val_zero_zero hn]
      omega
  | succ i ih =>
      have hi' : i < size r n := by omega
      have hprev := ih hi'
      have ⟨hstep, hlast⟩ := rowDrop_step_properties F (i := i + 1) (by omega) hi
        (fun j hj => (hprev j hj).1)
      intro j hj
      by_cases hji : j < i + 1
      · have hdiff := colDiff_sub_eq_rowDrop_diff F.val (i + 1) j (by omega)
        simp only [Nat.add_sub_cancel] at hdiff
        have ⟨h01, hmono, hzero, _⟩ := hstep j hji
        have hprev_j := hprev j (by omega)
        have hprev_rd : rowDrop F.val (i + 1) ((j : ℤ) - 1) = 0 ∨
            rowDrop F.val (i + 1) ((j : ℤ) - 1) = 1 := by
          cases j with
          | zero =>
              left
              simpa using rowDrop_neg_one F.val (i + 1)
          | succ k =>
              have hsub : ((k + 1 : ℕ) : ℤ) - 1 = (k : ℤ) := by push_cast; ring
              rw [hsub]
              exact (hstep k (by omega)).1
        rcases hprev_rd with hp0 | hp1
        · by_cases hD0 : colDiff F.val i j = 0
          · have hr0 := hzero hp0 hD0
            omega
          · omega
        · omega
      · have hjeq : j = i + 1 := by omega
        subst hjeq
        unfold colDiff
        have hsub : ((i + 1 : ℕ) : ℤ) - 1 = (i : ℤ) := by push_cast; ring
        rw [hsub, getF_nat, getF_nat]
        have hlast' : (F.val i i : ℤ) - (F.val (i + 1) i : ℤ) = 1 := by
          unfold rowDrop at hlast
          rw [show ((i + 1 : ℕ) : ℤ) - 1 = (i : ℤ) by push_cast; ring,
            Nat.add_sub_cancel, getF_nat, getF_nat] at hlast
          exact hlast
        have hadm := F.diag_step_admissible hn (i := i + 1) (by omega) hi
        simp only [Nat.add_sub_cancel] at hadm
        have he_pm : (F.val (i + 1) (i + 1) : ℤ) - (F.val i i : ℤ) = -1 ∨
            (F.val (i + 1) (i + 1) : ℤ) - (F.val i i : ℤ) = 1 := by
          cases r with
          | iso => exact Or.inr hadm
          | het => exact hadm.1
        omega

theorem FMatrix.sum_colDiff {r : Regime} {n : ℕ} (F : FMatrix r n) {i : ℕ} (hi : i < size r n) :
    ∑ j ∈ Finset.range (i + 1), colDiff F.val i j = (F.val i i : ℤ) ∧ 1 ≤ F.val i i :=
  ⟨sum_colDiff_eq F.val i i, F.diag_pos i hi⟩

/-- The set of columns `j < i` where `F_{i, j} < F_{i - 1, j}` (equivalently `rowDrop = 1`). -/
def FMatrix.dropCols {r : Regime} {n : ℕ} (F : FMatrix r n) (i : ℕ) : Finset ℕ :=
  (Finset.range i).filter (fun j => F.val i j < F.val (i - 1) j)

lemma FMatrix.dropCols_nonempty {r : Regime} {n : ℕ} (hn : 2 ≤ n) (F : FMatrix r n)
    {i : ℕ} (hi1 : 1 ≤ i) (hi2 : i < size r n) :
    (F.dropCols i).Nonempty := by
  have ⟨_, hlast⟩ := rowDrop_step_properties F hi1 hi2
    (fun j hj => (F.colDiff_bounds hn (by omega) j hj).1)
  refine ⟨i - 1, Finset.mem_filter.mpr ⟨Finset.mem_range.mpr (by omega), ?_⟩⟩
  have hi_eq : ((i : ℤ) - 1) = ((i - 1 : ℕ) : ℤ) := by omega
  unfold rowDrop at hlast
  rw [hi_eq, getF_nat, getF_nat] at hlast
  omega

/-- The unique parent rank `a_i` extracted from `F : FMatrix r n` at step `i` (`1 ≤ i < m`). -/
def FMatrix.parentRank {r : Regime} {n : ℕ} (hn : 2 ≤ n) (F : FMatrix r n) (i : ℕ) : ℕ :=
  if h : 1 ≤ i ∧ i < size r n then
    (F.dropCols i).min' (F.dropCols_nonempty hn h.1 h.2)
  else 0

/-- The diagonal increment `e_i = F_{i, i} - F_{i - 1, i - 1}` extracted from `F` at step `i`. -/
def FMatrix.diagStep {r : Regime} {n : ℕ} (F : FMatrix r n) (i : ℕ) : ℤ :=
  if 1 ≤ i ∧ i < size r n then
    (F.val i i : ℤ) - (F.val (i - 1) (i - 1) : ℤ)
  else 0

/-- **Lemma S1(2) & (3)**: For `F : FMatrix r n` (`n ≥ 2`) and `1 ≤ i < m`,
`a_i = F.parentRank hn i` is the unique active parent (`a_i < i`, `1 ≤ D_{i-1, a_i}`) satisfying:
- `F_{i-1, j} - F_{i, j} = I(a_i ≤ j)` for all `0 ≤ j < i`,
- `D_{i, j} = D_{i-1, j} - I(j = a_i)` for all `0 ≤ j < i`,
- `D_{i, i} = 1 + e_i ∈ {0, 2}`. -/
theorem FMatrix.parentRank_spec {r : Regime} {n : ℕ} (hn : 2 ≤ n) (F : FMatrix r n)
    {i : ℕ} (hi1 : 1 ≤ i) (hi2 : i < size r n) :
    let a := F.parentRank hn i
    let e := F.diagStep i
    a < i ∧
    1 ≤ colDiff F.val (i - 1) a ∧
    (∀ j < i, (F.val (i - 1) j : ℤ) - (F.val i j : ℤ) = if a ≤ j then 1 else 0) ∧
    (∀ j < i, colDiff F.val i j = colDiff F.val (i - 1) j - if j = a then 1 else 0) ∧
    colDiff F.val i i = 1 + e ∧
    (colDiff F.val i i = 0 ∨ colDiff F.val i i = 2) := by
  intro a e
  have ha_def : a = (F.dropCols i).min' (F.dropCols_nonempty hn hi1 hi2) := by
    simp [a, FMatrix.parentRank, hi1, hi2]
  have he_def : e = (F.val i i : ℤ) - (F.val (i - 1) (i - 1) : ℤ) := by
    simp [e, FMatrix.diagStep, hi1, hi2]
  have ⟨hstep, hlast⟩ := rowDrop_step_properties F hi1 hi2
    (fun j hj => (F.colDiff_bounds hn (by omega) j hj).1)
  have hi_eq : ((i : ℤ) - 1) = ((i - 1 : ℕ) : ℤ) := by omega
  have ha_mem : a ∈ F.dropCols i := by
    rw [ha_def]; exact Finset.min'_mem _ _
  have ha_lt : a < i := Finset.mem_range.mp (Finset.mem_filter.mp ha_mem).1
  have ha_drop_lt : F.val i a < F.val (i - 1) a := (Finset.mem_filter.mp ha_mem).2
  have hrd_eq : ∀ j < i, rowDrop F.val i (j : ℕ) = (F.val (i - 1) j : ℤ) - (F.val i j : ℤ) := by
    intro j _
    simp [rowDrop, hi_eq, getF_nat]
  have ha_rd : rowDrop F.val i (a : ℕ) = 1 := by
    have ⟨h01, _, _, _⟩ := hstep a ha_lt
    rw [hrd_eq a ha_lt] at h01 ⊢
    omega
  have hrd_char : ∀ j < i, rowDrop F.val i (j : ℕ) = if a ≤ j then 1 else 0 := by
    intro j hj
    by_cases hle : a ≤ j
    · rw [if_pos hle]
      -- Propagate from a up to j
      induction j with
      | zero =>
          have h0 : a = 0 := by omega
          rwa [← h0]
      | succ k ih =>
          by_cases hak : a ≤ k
          · have hprev := ih (by omega) hak
            have ⟨_, _, _, h1⟩ := hstep (k + 1) hj
            have hsub : ((k + 1 : ℕ) : ℤ) - 1 = (k : ℤ) := by push_cast; ring
            rw [hsub] at h1
            exact h1 hprev
          · have h1 : a = k + 1 := by omega
            rwa [← h1]
    · rw [if_neg hle]
      have hj_not : j ∉ F.dropCols i := by
        intro hm
        have hmin := Finset.min'_le (F.dropCols i) j hm
        omega
      simp only [FMatrix.dropCols, Finset.mem_filter, Finset.mem_range, hj, true_and,
        not_lt] at hj_not
      have ⟨h01, _, _, _⟩ := hstep j hj
      rw [hrd_eq j hj] at h01 ⊢
      omega
  have ha_D : 1 ≤ colDiff F.val (i - 1) a := by
    have hD_ge := (F.colDiff_bounds hn (i := i - 1) (by omega) a (by omega)).1
    have hprev_rd : rowDrop F.val i ((a : ℤ) - 1) = 0 := by
      rcases Nat.eq_zero_or_pos a with ha0 | hapos
      · rw [ha0, show ((0 : ℕ) : ℤ) - 1 = -1 by norm_num, rowDrop_neg_one]
      · have hsub : (a : ℤ) - 1 = ((a - 1 : ℕ) : ℤ) := by omega
        rw [hsub, hrd_char (a - 1) (by omega), ite_eq_right_iff.mpr (by omega)]
    have ⟨_, _, hzero, _⟩ := hstep a ha_lt
    by_contra hlt
    have hD0 : colDiff F.val (i - 1) a = 0 := by omega
    have := hzero hprev_rd hD0
    omega
  have hcol_off : ∀ j < i, colDiff F.val i j =
      colDiff F.val (i - 1) j - if j = a then 1 else 0 := by
    intro j hj
    rw [colDiff_sub_eq_rowDrop_diff F.val i j hi1, hrd_char j hj]
    have hprev : rowDrop F.val i ((j : ℤ) - 1) = if a < j then 1 else 0 := by
      cases j with
      | zero =>
          have : ((0 : ℕ) : ℤ) - 1 = -1 := by norm_num
          rw [this, rowDrop_neg_one, if_neg (by omega)]
      | succ k =>
          have hsub : ((k + 1 : ℕ) : ℤ) - 1 = (k : ℤ) := by push_cast; ring
          rw [hsub, hrd_char k (by omega)]
          have hiff : a ≤ k ↔ a < k + 1 := by omega
          simp only [hiff]
    rw [hprev]
    split_ifs <;> omega
  have hcol_diag : colDiff F.val i i = 1 + e := by
    unfold colDiff
    rw [hi_eq, getF_nat, getF_nat, he_def]
    have hlast' := hrd_char (i - 1) (by omega)
    rw [if_pos (by omega), hrd_eq (i - 1) (by omega)] at hlast'
    omega
  have hadm := F.diag_step_admissible hn hi1 hi2
  have he_pm : e = -1 ∨ e = 1 := by
    rw [he_def]
    cases r with
    | iso => exact Or.inr hadm
    | het => exact hadm.1
  refine ⟨ha_lt, ha_D, ?_, hcol_off, hcol_diag, by omega⟩
  intro j hj
  rw [← hrd_eq j hj, hrd_char j hj]

/-- Uniqueness of the parent rank in Lemma S1(2). -/
theorem FMatrix.parentRank_unique {r : Regime} {n : ℕ} (hn : 2 ≤ n) (F : FMatrix r n)
    {i a' : ℕ} (hi1 : 1 ≤ i) (hi2 : i < size r n) (ha' : a' < i)
    (hdrop : ∀ j < i, (F.val (i - 1) j : ℤ) - (F.val i j : ℤ) = if a' ≤ j then 1 else 0) :
    a' = F.parentRank hn i := by
  have ⟨ha_lt, _, hdrop_a, _, _, _⟩ := F.parentRank_spec hn hi1 hi2
  have h1 := hdrop (F.parentRank hn i) ha_lt
  have h2 := hdrop_a (F.parentRank hn i) ha_lt
  have h3 := hdrop a' ha'
  have h4 := hdrop_a a' ha'
  simp only [le_refl, ↓reduceIte] at h2 h3
  split_ifs at h1 h4 <;> omega

lemma FMatrix.openLineages_eq_colDiff {r : Regime} {n : ℕ} (hn : 2 ≤ n) (F : FMatrix r n)
    {i : ℕ} (hi : i < size r n) :
    ∀ j ≤ i, openLineages (F.parentRank hn) F.diagStep i j = colDiff F.val i j := by
  induction i with
  | zero =>
      intro j hj
      have hj0 : j = 0 := by omega
      subst hj0
      simp only [openLineages, ↓reduceIte, colDiff, getF_nat]
      rw [show ((0 : ℕ) : ℤ) - 1 = -1 by norm_num, getF_neg_right, F.val_zero_zero hn]
      norm_num
  | succ i ih =>
      intro j hj
      have hi' : i < size r n := by omega
      have hspec := F.parentRank_spec hn (i := i + 1) (by omega) hi
      simp only [Nat.add_sub_cancel] at hspec
      rcases hspec with ⟨_, _, _, hcol_off, hcol_diag, _⟩
      by_cases hji : j ≤ i
      · simp only [openLineages, hji, ↓reduceIte]
        rw [ih hi' j hji, hcol_off j (by omega)]
      · have hjeq : j = i + 1 := by omega
        subst hjeq
        simp only [openLineages, show ¬(i + 1 ≤ i) by omega, ↓reduceIte]
        exact hcol_diag.symm

lemma FMatrix.totalLineages_eq_diag {r : Regime} {n : ℕ} (hn : 2 ≤ n) (F : FMatrix r n)
    {i : ℕ} (hi : i < size r n) :
    totalLineages F.diagStep i = (F.val i i : ℤ) := by
  induction i with
  | zero =>
      simp only [totalLineages, F.val_zero_zero hn]
      norm_num
  | succ i ih =>
      simp only [totalLineages, ih (by omega), FMatrix.diagStep]
      rw [ite_eq_left_iff.mpr (fun h => absurd ⟨by omega, hi⟩ h), Nat.add_sub_cancel]
      ring

/-! ### Theorem S1: Event-Rank Bijection `Phi : F_n ≃ S_n : Psi` -/

/-- The forward map `Phi : F_n → S_n` (`main.tex` Theorem S1, L807-811). -/
def Phi {r : Regime} {n : ℕ} (hn : 2 ≤ n) (F : FMatrix r n) : EventSeq r n where
  a := F.parentRank hn
  e := F.diagStep
  valid_a := by
    intro i hi1 hi2
    have ⟨ha_lt, ha_D, _, _, _, _⟩ := F.parentRank_spec hn hi1 hi2
    refine ⟨ha_lt, ?_⟩
    rw [F.openLineages_eq_colDiff hn (by omega) _ (by omega)]
    exact ha_D
  valid_e := by
    intro i hi1 hi2
    rw [F.totalLineages_eq_diag hn (by omega)]
    have he : F.diagStep i = (F.val i i : ℤ) - (F.val (i - 1) (i - 1) : ℤ) := by
      simp [FMatrix.diagStep, hi1, hi2]
    rw [he]
    exact F.diag_step_admissible hn hi1 hi2
  a_out := by
    intro i hi
    simp [FMatrix.parentRank, hi]
  e_out := by
    intro i hi
    simp [FMatrix.diagStep, hi]

/-- Raw matrix entries constructed by `Psi` from an event sequence `s`. -/
def psiVal {r : Regime} {n : ℕ} (s : EventSeq r n) (i j : ℕ) : ℕ :=
  if i < size r n ∧ j ≤ i then
    (∑ u ∈ Finset.range (j + 1), openLineages s.a s.e i u).toNat
  else 0

lemma psiVal_cast {r : Regime} {n : ℕ} (s : EventSeq r n) {i j : ℕ}
    (hi : i < size r n) (hj : j ≤ i) :
    (psiVal s i j : ℤ) = ∑ u ∈ Finset.range (j + 1), openLineages s.a s.e i u := by
  simp only [psiVal, hi, hj, and_self, ↓reduceIte]
  have hnonneg : 0 ≤ ∑ u ∈ Finset.range (j + 1), openLineages s.a s.e i u := by
    refine Finset.sum_nonneg ?_
    intro u _
    exact (s.openLineages_bounds hi u).1
  exact Int.toNat_of_nonneg hnonneg

lemma psiVal_diag_cast {r : Regime} {n : ℕ} (s : EventSeq r n) {i : ℕ} (hi : i < size r n) :
    (psiVal s i i : ℤ) = totalLineages s.e i := by
  rw [psiVal_cast s hi le_rfl, s.sum_openLineages hi]

lemma psiVal_colDiff {r : Regime} {n : ℕ} (s : EventSeq r n) {i j : ℕ}
    (hi : i < size r n) (hj : j ≤ i) :
    colDiff (psiVal s) i j = openLineages s.a s.e i j := by
  unfold colDiff
  rw [getF_nat, psiVal_cast s hi hj]
  cases j with
  | zero =>
      rw [show ((0 : ℕ) : ℤ) - 1 = -1 by norm_num, getF_neg_right]
      simp
  | succ j =>
      have hsub : ((j + 1 : ℕ) : ℤ) - 1 = (j : ℤ) := by push_cast; ring
      rw [hsub, getF_nat, psiVal_cast s hi (by omega), Finset.sum_range_succ]
      ring

lemma psiVal_rowDrop {r : Regime} {n : ℕ} (s : EventSeq r n) {i j : ℕ}
    (hi1 : 1 ≤ i) (hi2 : i < size r n) (hj : j < i) :
    rowDrop (psiVal s) i (j : ℕ) = if s.a i ≤ j then 1 else 0 := by
  unfold rowDrop
  have hi_eq : ((i : ℤ) - 1) = ((i - 1 : ℕ) : ℤ) := by omega
  rw [hi_eq, getF_nat, getF_nat, psiVal_cast s (by omega) (by omega),
    psiVal_cast s hi2 (by omega)]
  have hstep : ∀ u ≤ j, openLineages s.a s.e i u =
      openLineages s.a s.e (i - 1) u - if u = s.a i then 1 else 0 := by
    intro u hu
    have heq : i = (i - 1) + 1 := by omega
    conv_lhs => rw [heq]
    simp only [openLineages, show u ≤ i - 1 by omega, ↓reduceIte, ← heq]
  have hsum : ∑ u ∈ Finset.range (j + 1), openLineages s.a s.e i u =
      ∑ u ∈ Finset.range (j + 1), openLineages s.a s.e (i - 1) u -
        ∑ u ∈ Finset.range (j + 1), (if u = s.a i then (1 : ℤ) else 0) := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl ?_
    intro u hu
    exact hstep u (Nat.lt_succ_iff.mp (Finset.mem_range.mp hu))
  rw [hsum]
  have hind : ∑ u ∈ Finset.range (j + 1), (if u = s.a i then (1 : ℤ) else 0) =
      if s.a i ≤ j then 1 else 0 := by
    by_cases hle : s.a i ≤ j
    · rw [if_pos hle]
      have hmem : s.a i ∈ Finset.range (j + 1) := Finset.mem_range.mpr (by omega)
      simp [hmem]
    · rw [if_neg hle]
      have hnot : s.a i ∉ Finset.range (j + 1) := by
        simp only [Finset.mem_range, not_lt]; omega
      simp [hnot]
  rw [hind]
  ring

/-- The inverse map `Psi : S_n → F_n` (`main.tex` Theorem S1, L810). -/
def Psi {r : Regime} {n : ℕ} (hn : 2 ≤ n) (s : EventSeq r n) : FMatrix r n where
  val := psiVal s
  zero_out := by
    intro i j hij
    simp only [psiVal]
    rw [if_neg (by omega)]
  diag_pos := by
    intro i hi
    have h1 := s.totalLineages_pos hi
    have h2 := psiVal_diag_cast s hi
    omega
  diag_cond := by
    cases r with
    | iso =>
        intro i hi
        have h1 := psiVal_diag_cast s hi
        have h2 := s.totalLineages_iso hi
        omega
    | het =>
        have hm := size_het_ge_two hn
        refine ⟨?_, ?_, ?_⟩
        · have h0 := psiVal_diag_cast s (i := 0) (by omega)
          simp only [totalLineages] at h0
          omega
        · intro i hi
          rw [psiVal_diag_cast s hi, psiVal_diag_cast s (by omega)]
          simp only [totalLineages]
          have hpm := s.e_eq_pm_one (i := i + 1) (by omega) hi
          omega
        · have hlast := (s.het_penultimate_and_last hn).2.2
          have hd := psiVal_diag_cast s (i := size .het n - 1) (by omega)
          omega
  off_bounds := by
    intro i j hi hj
    have hi1 : 1 ≤ i := by omega
    have hmin := getF_sub_U_off (psiVal s) i j
    have hmax := getF_sub_L_off (psiVal s) i j hi1
    have hrd := psiVal_rowDrop s hi1 hi hj
    have hprev : rowDrop (psiVal s) i ((j : ℤ) - 1) = if s.a i < j then 1 else 0 := by
      cases j with
      | zero =>
          have : ((0 : ℕ) : ℤ) - 1 = -1 := by norm_num
          rw [this, rowDrop_neg_one, if_neg (by omega)]
      | succ k =>
          have hsub : ((k + 1 : ℕ) : ℤ) - 1 = (k : ℤ) := by push_cast; ring
          rw [hsub, psiVal_rowDrop s hi1 hi (by omega)]
          have hiff : s.a i ≤ k ↔ s.a i < k + 1 := by omega
          simp only [hiff]
    have hD_eq := psiVal_colDiff s (i := i - 1) (j := j) (by omega) (by omega)
    have hD_ge := (s.openLineages_bounds (i := i - 1) (by omega) j).1
    have ha_D := (s.valid_a i hi1 hi).2
    have hrd_def : rowDrop (psiVal s) i (j : ℕ) =
        getF (psiVal s) ((i : ℤ) - 1) j - (psiVal s i j : ℤ) := by
      unfold rowDrop
      rw [getF_nat]
    rw [hprev] at hmin hmax
    rw [hD_eq] at hmax
    by_cases hlt : j < s.a i
    · right
      rw [if_neg (by omega)] at hrd hmin
      omega
    · by_cases heq : j = s.a i
      · left
        subst heq
        rw [if_pos le_rfl] at hrd
        rw [if_neg (by omega)] at hmax
        omega
      · left
        rw [if_pos (by omega)] at hrd
        rw [if_pos (by omega)] at hmax
        omega
  off_forced := by
    intro i j hi hj hF_eq
    have hi1 : 1 ≤ i := by omega
    -- Show s.a i ≤ j (otherwise D_{i-1, s.a i} ≥ 1 forces F_{i-1, j} < F_{i-1, i-1})
    have ha_le : s.a i ≤ j := by
      by_contra hlt
      have hj_lt_a : j < s.a i := by omega
      have ha_lt : s.a i < i := (s.valid_a i hi1 hi).1
      have ha_D : 1 ≤ openLineages s.a s.e (i - 1) (s.a i) := (s.valid_a i hi1 hi).2
      have h1 := psiVal_cast s (i := i - 1) (j := j) (by omega) (by omega)
      have h2 := psiVal_cast s (i := i - 1) (j := i - 1) (by omega) le_rfl
      have hsub_set : Finset.range (j + 1) ⊆ Finset.range i :=
        Finset.range_mono (by omega)
      have ha_in : s.a i ∈ Finset.range i \ Finset.range (j + 1) := by
        simp only [Finset.mem_sdiff, Finset.mem_range]
        omega
      have hsplit : ∑ u ∈ Finset.range i, openLineages s.a s.e (i - 1) u =
          ∑ u ∈ Finset.range i \ Finset.range (j + 1), openLineages s.a s.e (i - 1) u +
            ∑ u ∈ Finset.range (j + 1), openLineages s.a s.e (i - 1) u :=
        (Finset.sum_sdiff hsub_set).symm
      have htail : openLineages s.a s.e (i - 1) (s.a i) ≤
          ∑ u ∈ Finset.range i \ Finset.range (j + 1), openLineages s.a s.e (i - 1) u := by
        refine Finset.single_le_sum (fun u _ => (s.openLineages_bounds (by omega) u).1) ha_in
      have hi_succ : (i - 1) + 1 = i := by omega
      rw [hi_succ] at h2
      omega
    have hmax := getF_sub_L_off (psiVal s) i j hi1
    have hrd := psiVal_rowDrop s hi1 hi hj
    have hprev : rowDrop (psiVal s) i ((j : ℤ) - 1) = if s.a i < j then 1 else 0 := by
      cases j with
      | zero =>
          have : ((0 : ℕ) : ℤ) - 1 = -1 := by norm_num
          rw [this, rowDrop_neg_one, if_neg (by omega)]
      | succ k =>
          have hsub : ((k + 1 : ℕ) : ℤ) - 1 = (k : ℤ) := by push_cast; ring
          rw [hsub, psiVal_rowDrop s hi1 hi (by omega)]
          have hiff : s.a i ≤ k ↔ s.a i < k + 1 := by omega
          simp only [hiff]
    have hD_eq := psiVal_colDiff s (i := i - 1) (j := j) (by omega) (by omega)
    have hD_ge := (s.openLineages_bounds (i := i - 1) (by omega) j).1
    have ha_D := (s.valid_a i hi1 hi).2
    have hrd_def : rowDrop (psiVal s) i (j : ℕ) =
        getF (psiVal s) ((i : ℤ) - 1) j - (psiVal s i j : ℤ) := by
      simp [rowDrop, getF_nat]
    rw [if_pos ha_le] at hrd
    rw [hprev, hD_eq] at hmax
    by_cases heq : j = s.a i
    · subst heq
      rw [if_neg (by omega)] at hmax
      omega
    · rw [if_pos (by omega)] at hmax
      omega

/-- **Theorem S1 (left inverse)**: `Phi (Psi s) = s` for every `s : EventSeq r n`. -/
theorem Phi_Psi {r : Regime} {n : ℕ} (hn : 2 ≤ n) (s : EventSeq r n) :
    Phi hn (Psi hn s) = s := by
  ext i hi1 hi2
  · -- a_i matches
    have hdrop : ∀ j < i, ((Psi hn s).val (i - 1) j : ℤ) - ((Psi hn s).val i j : ℤ) =
        if s.a i ≤ j then 1 else 0 := by
      intro j hj
      have h := psiVal_rowDrop s hi1 hi2 hj
      have hi_eq : ((i : ℤ) - 1) = ((i - 1 : ℕ) : ℤ) := by omega
      unfold rowDrop at h
      rw [hi_eq, getF_nat, getF_nat] at h
      exact h
    exact ((Psi hn s).parentRank_unique hn hi1 hi2 (s.valid_a i hi1 hi2).1 hdrop).symm
  · -- e_i matches
    simp only [Phi, FMatrix.diagStep, hi1, hi2, and_self, ↓reduceIte, Psi]
    rw [psiVal_diag_cast s hi2, psiVal_diag_cast s (by omega)]
    have heq : i = (i - 1) + 1 := by omega
    conv_lhs => rw [heq]
    simp only [totalLineages, ← heq]
    ring

/-- **Theorem S1 (right inverse)**: `Psi (Phi F) = F` for every `F : FMatrix r n`. -/
theorem Psi_Phi {r : Regime} {n : ℕ} (hn : 2 ≤ n) (F : FMatrix r n) :
    Psi hn (Phi hn F) = F := by
  ext i j hi hj
  have hcast := psiVal_cast (Phi hn F) hi hj
  have hsum : ∑ u ∈ Finset.range (j + 1), openLineages (Phi hn F).a (Phi hn F).e i u =
      ∑ u ∈ Finset.range (j + 1), colDiff F.val i u := by
    refine Finset.sum_congr rfl ?_
    intro u hu
    have hu_le : u ≤ i := by
      have := Finset.mem_range.mp hu
      omega
    exact F.openLineages_eq_colDiff hn hi u hu_le
  rw [hsum, sum_colDiff_eq] at hcast
  exact Int.ofNat.inj hcast

/-- **Theorem S1**: Event-rank bijection `F_n ≃ S_n` for both isochronous and heterochronous
regimes (`n ≥ 2`). -/
def eventRankEquiv (r : Regime) {n : ℕ} (hn : 2 ≤ n) : FMatrix r n ≃ EventSeq r n where
  toFun := Phi hn
  invFun := Psi hn
  left_inv := Psi_Phi hn
  right_inv := Phi_Psi hn

end TimetreeLM
