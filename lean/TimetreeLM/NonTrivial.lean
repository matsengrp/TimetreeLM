import TimetreeLM.EventBijection
import Mathlib.Data.Fintype.Basic
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Fintype.Prod

/-!
# Active-Parent Characterization of Non-Trivial Entries (Lemma S3)

This file formalizes **Lemma S3** (`lem:supp_nontrivial`) together with:
- Strict lexicographic prefix agreement `AgreesBefore` on lower-triangular indices and the
  non-trivial entry predicates `IsNonTrivial` (`N(F)`) and `IsNonTrivialOff` (`N_{off, i}(F)`).
- Prefix extension lemmas (`extend_with_parent` and `extend_with_diag`) proving every valid
  prefix of an event sequence extends to a full valid sequence in `S_n`.
- **Lemma S3(1)** (`lemma_S2_nontrivial_off`, `lemma_S2_off_bounds`): Exact active-parent
  characterization `(i, j) ∈ N_{off, i}(F) ↔ j ∈ A_i ∧ j ≤ a_i ∧ j < max A_i`, together with
  `L_F(i, j) = F_{i-1, j} - 1 < F_{i-1, j} = U_F(i, j)` and `F_{i, j} = L_F(i, j) ↔ j = a_i`.
- **Lemma S3(2)** (`lemma_S2_nontrivial_diag_iso`, `lemma_S2_nontrivial_diag_het`): Triviality
  of all diagonal entries in `F_n^iso`, triviality of `(0,0)`, `(m-2,m-2)`, `(m-1,m-1)` in
  `F_n^het`, and exact characterization `2 ≤ F_{i-1,i-1} ≤ m - i - 1` for `1 ≤ i ≤ m - 3`.
- Finiteness (`Fintype (FMatrix r n)`) used in Theorem S2.
-/

namespace TimetreeLM

/-! ### Lexicographic Order and Non-Trivial Entries -/

/-- Strict row-major (lexicographic) order on matrix coordinates. -/
def LexLt (i' j' i j : ℕ) : Prop :=
  i' < i ∨ (i' = i ∧ j' < j)

/-- Two valid `F`-matrices agree strictly before `(i, j)` in lexicographic order. -/
def AgreesBefore {r : Regime} {n : ℕ} (F F' : FMatrix r n) (i j : ℕ) : Prop :=
  ∀ i' j', i' < size r n → j' ≤ i' → LexLt i' j' i j → F'.val i' j' = F.val i' j'

lemma agreesBefore_refl {r : Regime} {n : ℕ} (F : FMatrix r n) (i j : ℕ) :
    AgreesBefore F F i j :=
  fun _ _ _ _ _ => rfl

lemma agreesBefore_symm {r : Regime} {n : ℕ} {F F' : FMatrix r n} {i j : ℕ}
    (h : AgreesBefore F F' i j) : AgreesBefore F' F i j :=
  fun i' j' hi' hj' hlex => (h i' j' hi' hj' hlex).symm

lemma agreesBefore_trans {r : Regime} {n : ℕ} {F₁ F₂ F₃ : FMatrix r n} {i j : ℕ}
    (h₁ : AgreesBefore F₁ F₂ i j) (h₂ : AgreesBefore F₂ F₃ i j) : AgreesBefore F₁ F₃ i j :=
  fun i' j' hi' hj' hlex => (h₂ i' j' hi' hj' hlex).trans (h₁ i' j' hi' hj' hlex)

/-- Entry `(i, j)` belongs to `N(F)` (Supplementary Section S5): some valid `F' ∈ F_n` agrees with `F`
on all entries preceding `(i, j)` and differs from `F` at `(i, j)`. -/
def IsNonTrivial {r : Regime} {n : ℕ} (F : FMatrix r n) (i j : ℕ) : Prop :=
  i < size r n ∧ j ≤ i ∧ ∃ F' : FMatrix r n, AgreesBefore F F' i j ∧ F'.val i j ≠ F.val i j

/-- Off-diagonal non-trivial entries `N_{off, i}(F)` (Supplementary Section S5). -/
def IsNonTrivialOff {r : Regime} {n : ℕ} (F : FMatrix r n) (i j : ℕ) : Prop :=
  j < i ∧ IsNonTrivial F i j

/-! ### Prefix Extension for Valid Event Sequences -/

/-- Valid partial prefix of an event sequence up to (strictly before) step `k`. -/
private structure ValidPrefix (r : Regime) (n : ℕ) (k : ℕ) where
  a : ℕ → ℕ
  e : ℕ → ℤ
  hk : 1 ≤ k ∧ k ≤ size r n
  valid_a : ∀ i, 1 ≤ i → i < k → a i < i ∧ 1 ≤ openLineages a e (i - 1) (a i)
  valid_e : ∀ i, 1 ≤ i → i < k → AdmissibleDiag r (size r n) i (totalLineages e (i - 1)) (e i)

private lemma ValidPrefix.openLineages_nonneg {r : Regime} {n k : ℕ} (P : ValidPrefix r n k)
    {i : ℕ} (hi : i < k) : ∀ j, 0 ≤ openLineages P.a P.e i j := by
  induction i with
  | zero =>
      intro j; simp only [openLineages]; split_ifs <;> omega
  | succ i ih =>
      intro j
      have hprev := ih (by omega)
      have hva := P.valid_a (i + 1) (by omega) hi
      have hve := P.valid_e (i + 1) (by omega) hi
      have he_pm : P.e (i + 1) = -1 ∨ P.e (i + 1) = 1 := by
        cases r with
        | iso => exact Or.inr hve
        | het => exact hve.1
      simp only [openLineages]
      split_ifs with h1 h2
      · subst h2
        simp only [Nat.add_sub_cancel] at hva
        omega
      · have := hprev j; omega
      · omega
      · omega

private lemma ValidPrefix.totalLineages_pos {r : Regime} {n k : ℕ} (P : ValidPrefix r n k)
    {i : ℕ} (hi : i < k) : 1 ≤ totalLineages P.e i := by
  cases i with
  | zero => simp [totalLineages]
  | succ i =>
      cases r with
      | iso =>
          have hiso : ∀ u < k, totalLineages P.e u = (u : ℤ) + 2 := by
            intro u
            induction u with
            | zero => intro _; simp [totalLineages]
            | succ u ihu =>
                intro hu
                have he1 : P.e (u + 1) = 1 := P.valid_e (u + 1) (by omega) hu
                simp only [totalLineages, he1, ihu (by omega)]
                push_cast; ring
          rw [hiso (i + 1) hi]; omega
      | het =>
          have hve := P.valid_e (i + 1) (by omega) hi
          simp only [AdmissibleDiag, Nat.add_sub_cancel] at hve
          simp only [totalLineages]
          exact hve.2.1

private lemma ValidPrefix.het_bounds_parity {n k : ℕ} (hn : 2 ≤ n) (P : ValidPrefix .het n k)
    {i : ℕ} (hi : i < k) :
    1 ≤ totalLineages P.e i ∧
    totalLineages P.e i ≤ (size .het n : ℤ) - (i : ℤ) ∧
    totalLineages P.e i % 2 = (i : ℤ) % 2 := by
  have hm := size_het_ge_two hn
  induction i with
  | zero =>
      simp only [totalLineages, CharP.cast_eq_zero, sub_zero]
      omega
  | succ i ih =>
      have hprev := ih (by omega)
      have hve := P.valid_e (i + 1) (by omega) hi
      simp only [AdmissibleDiag, Nat.add_sub_cancel] at hve
      simp only [totalLineages]
      refine ⟨hve.2.1, hve.2.2, ?_⟩
      push_cast
      omega

private lemma ValidPrefix.activeParents_nonempty {r : Regime} {n k : ℕ} (P : ValidPrefix r n k) :
    (activeParents P.a P.e k).Nonempty := by
  have hk1 := P.hk.1
  have hsum : ∑ j ∈ Finset.range k, openLineages P.a P.e (k - 1) j = totalLineages P.e (k - 1) := by
    have hsum' := sum_openLineages_eq_totalLineages (a := P.a) (e := P.e) (i := k - 1)
      (fun u hu1 hu2 => (P.valid_a u hu1 (by omega)).1)
    rwa [show k - 1 + 1 = k by omega] at hsum'
  have hpos := P.totalLineages_pos (i := k - 1) (by omega)
  by_contra hempty
  have hall : ∀ j ∈ Finset.range k, openLineages P.a P.e (k - 1) j ≤ 0 := by
    intro j hj
    by_contra hlt
    have hj_mem : j ∈ activeParents P.a P.e k :=
      mem_activeParents.mpr ⟨Finset.mem_range.mp hj, by omega⟩
    exact hempty ⟨j, hj_mem⟩
  have hle0 : ∑ j ∈ Finset.range k, openLineages P.a P.e (k - 1) j ≤ 0 :=
    Finset.sum_nonpos hall
  omega

/-- Choose a greedy admissible diagonal increment at step `k` (`k < size r n`) from `N_{k-1}`. -/
private def greedyDiag (r : Regime) (N : ℤ) : ℤ :=
  match r with
  | .iso => 1
  | .het => if N = 1 then 1 else -1

private lemma greedyDiag_admissible {r : Regime} {n k : ℕ} (hn : 2 ≤ n)
    (P : ValidPrefix r n k) (hk : k < size r n) :
    AdmissibleDiag r (size r n) k (totalLineages P.e (k - 1))
      (greedyDiag r (totalLineages P.e (k - 1))) := by
  cases r with
  | iso =>
      simp [greedyDiag, AdmissibleDiag]
  | het =>
      have hk1 := P.hk.1
      have heven := size_het_even n
      have ⟨hge, hle, hpar⟩ := P.het_bounds_parity hn (i := k - 1) (by omega)
      simp only [greedyDiag, AdmissibleDiag]
      by_cases hN1 : totalLineages P.e (k - 1) = 1
      · rw [ite_eq_left_iff.mpr (fun h => absurd hN1 h)]
        -- N_{k-1} = 1 is odd, so k - 1 is odd; since m - 2 is even, k ≠ m - 1, hence k ≤ m - 2
        have hk_lt : k + 1 < size .het n := by omega
        refine ⟨Or.inr rfl, by omega, by omega⟩
      · rw [ite_eq_right_iff.mpr (fun h => absurd h hN1)]
        refine ⟨Or.inl rfl, by omega, by omega⟩

/-- Extend a valid prefix of length `k < size r n` by one step `(a_k, e_k)`. -/
private def ValidPrefix.extendOne {r : Regime} {n k : ℕ} (P : ValidPrefix r n k)
    (hk : k < size r n) (ak : ℕ) (ek : ℤ)
    (hak : ak ∈ activeParents P.a P.e k)
    (hek : AdmissibleDiag r (size r n) k (totalLineages P.e (k - 1)) ek) :
    ValidPrefix r n (k + 1) where
  a := fun i => if i = k then ak else P.a i
  e := fun i => if i = k then ek else P.e i
  hk := ⟨by omega, by omega⟩
  valid_a := by
    intro i hi1 hi2
    have hD_eq : ∀ j, openLineages (fun u => if u = k then ak else P.a u)
        (fun u => if u = k then ek else P.e u) (i - 1) j = openLineages P.a P.e (i - 1) j :=
      openLineages_prefix_eq (fun u _ hu2 => ite_eq_right_iff.mpr (fun h => by omega))
        (fun u _ hu2 => ite_eq_right_iff.mpr (fun h => by omega))
    by_cases hik : i = k
    · subst hik
      simp only [↓reduceIte, hD_eq]
      exact mem_activeParents.mp hak
    · rw [ite_eq_right_iff.mpr (fun h => absurd h hik), hD_eq]
      exact P.valid_a i hi1 (by omega)
  valid_e := by
    intro i hi1 hi2
    have hN_eq : totalLineages (fun u => if u = k then ek else P.e u) (i - 1) =
        totalLineages P.e (i - 1) :=
      totalLineages_prefix_eq (fun u _ hu2 => ite_eq_right_iff.mpr (fun h => by omega))
    by_cases hik : i = k
    · subst hik
      simp only [↓reduceIte, hN_eq]
      exact hek
    · rw [ite_eq_right_iff.mpr (fun h => absurd h hik), hN_eq]
      exact P.valid_e i hi1 (by omega)

/-- Extend any valid prefix `P : ValidPrefix r n k` to a full valid `EventSeq r n` agreeing
with `P` on all steps `1 ≤ u < k`. -/
private lemma ValidPrefix.exists_extension {r : Regime} {n : ℕ} (hn : 2 ≤ n) :
    ∀ d k, k + d = size r n → ∀ (P : ValidPrefix r n k),
      ∃ s : EventSeq r n, ∀ u, 1 ≤ u → u < k → s.a u = P.a u ∧ s.e u = P.e u := by
  intro d
  induction d with
  | zero =>
      intro k hk P
      have hkm : k = size r n := by omega
      subst hkm
      refine ⟨{
        a := fun i => if 1 ≤ i ∧ i < size r n then P.a i else 0
        e := fun i => if 1 ≤ i ∧ i < size r n then P.e i else 0
        valid_a := by
          intro i hi1 hi2
          have hD_eq := openLineages_prefix_eq
            (a₁ := fun u => if 1 ≤ u ∧ u < size r n then P.a u else 0) (a₂ := P.a)
            (e₁ := fun u => if 1 ≤ u ∧ u < size r n then P.e u else 0) (e₂ := P.e)
            (i := i - 1)
            (fun u hu1 hu2 => ite_eq_left_iff.mpr (fun h => absurd ⟨hu1, by omega⟩ h))
            (fun u hu1 hu2 => ite_eq_left_iff.mpr (fun h => absurd ⟨hu1, by omega⟩ h))
          rw [ite_eq_left_iff.mpr (fun h => absurd ⟨hi1, hi2⟩ h), hD_eq]
          exact P.valid_a i hi1 hi2
        valid_e := by
          intro i hi1 hi2
          have hN_eq := totalLineages_prefix_eq
            (e₁ := fun u => if 1 ≤ u ∧ u < size r n then P.e u else 0) (e₂ := P.e)
            (i := i - 1)
            (fun u hu1 hu2 => ite_eq_left_iff.mpr (fun h => absurd ⟨hu1, by omega⟩ h))
          rw [ite_eq_left_iff.mpr (fun h => absurd ⟨hi1, hi2⟩ h), hN_eq]
          exact P.valid_e i hi1 hi2
        a_out := fun i hi => ite_eq_right_iff.mpr (fun h => absurd h hi)
        e_out := fun i hi => ite_eq_right_iff.mpr (fun h => absurd h hi)
      }, ?_⟩
      intro u hu1 hu2
      simp [hu1, hu2]
  | succ d ih =>
      intro k hk P
      have hk_lt : k < size r n := by omega
      set ak := (activeParents P.a P.e k).min' P.activeParents_nonempty
      have hak : ak ∈ activeParents P.a P.e k := Finset.min'_mem _ _
      set ek := greedyDiag r (totalLineages P.e (k - 1))
      have hek := greedyDiag_admissible hn P hk_lt
      let P' := P.extendOne hk_lt ak ek hak hek
      obtain ⟨s, hs⟩ := ih (k + 1) (by omega) P'
      refine ⟨s, ?_⟩
      intro u hu1 hu2
      have ⟨ha, he⟩ := hs u hu1 (by omega)
      simp only [P', ValidPrefix.extendOne, show u ≠ k by omega, ↓reduceIte] at ha he
      exact ⟨ha, he⟩

/-- **Prefix extension with chosen parent**: Given `s : EventSeq r n`, `1 ≤ i < m`, and any
active parent `j ∈ A_i`, there exists `s' : EventSeq r n` agreeing with `s` on steps `< i`
with `s'.a i = j`. -/
theorem extend_with_parent {r : Regime} {n : ℕ} (hn : 2 ≤ n) (s : EventSeq r n)
    {i j : ℕ} (hi1 : 1 ≤ i) (hi2 : i < size r n) (hj : j ∈ activeParents s.a s.e i) :
    ∃ s' : EventSeq r n,
      (∀ u, 1 ≤ u → u < i → s'.a u = s.a u ∧ s'.e u = s.e u) ∧ s'.a i = j := by
  let P : ValidPrefix r n i := {
    a := s.a
    e := s.e
    hk := ⟨hi1, le_of_lt hi2⟩
    valid_a := fun u hu1 hu2 => s.valid_a u hu1 (by omega)
    valid_e := fun u hu1 hu2 => s.valid_e u hu1 (by omega)
  }
  set ei := greedyDiag r (totalLineages s.e (i - 1))
  have hei : AdmissibleDiag r (size r n) i (totalLineages P.e (i - 1)) ei :=
    greedyDiag_admissible hn P hi2
  let P' := P.extendOne hi2 j ei hj hei
  obtain ⟨s', hs'⟩ := P'.exists_extension hn (size r n - (i + 1)) (i + 1) (by omega)
  refine ⟨s', ?_, ?_⟩
  · intro u hu1 hu2
    have ⟨ha, he⟩ := hs' u hu1 (by omega)
    simp only [P', ValidPrefix.extendOne, P, show u ≠ i by omega, ↓reduceIte] at ha he
    exact ⟨ha, he⟩
  · have ⟨ha, _⟩ := hs' i hi1 (by omega)
    simpa [P', ValidPrefix.extendOne] using ha

/-- **Prefix extension with chosen diagonal increment**: Given `s : EventSeq r n`, `1 ≤ i < m`,
and any admissible `e' ∈ E_i^diag(N_{i-1})`, there exists `s' : EventSeq r n` agreeing with `s`
on steps `< i`, with `s'.a i = s.a i` and `s'.e i = e'`. -/
theorem extend_with_diag {r : Regime} {n : ℕ} (hn : 2 ≤ n) (s : EventSeq r n)
    {i : ℕ} (hi1 : 1 ≤ i) (hi2 : i < size r n) {e' : ℤ}
    (he' : AdmissibleDiag r (size r n) i (totalLineages s.e (i - 1)) e') :
    ∃ s' : EventSeq r n,
      (∀ u, 1 ≤ u → u < i → s'.a u = s.a u ∧ s'.e u = s.e u) ∧
      s'.a i = s.a i ∧ s'.e i = e' := by
  let P : ValidPrefix r n i := {
    a := s.a
    e := s.e
    hk := ⟨hi1, le_of_lt hi2⟩
    valid_a := fun u hu1 hu2 => s.valid_a u hu1 (by omega)
    valid_e := fun u hu1 hu2 => s.valid_e u hu1 (by omega)
  }
  have hai : s.a i ∈ activeParents P.a P.e i := mem_activeParents.mpr (s.valid_a i hi1 hi2)
  let P' := P.extendOne hi2 (s.a i) e' hai he'
  obtain ⟨s', hs'⟩ := P'.exists_extension hn (size r n - (i + 1)) (i + 1) (by omega)
  refine ⟨s', ?_, ?_, ?_⟩
  · intro u hu1 hu2
    have ⟨ha, he⟩ := hs' u hu1 (by omega)
    simp only [P', ValidPrefix.extendOne, P, show u ≠ i by omega, ↓reduceIte] at ha he
    exact ⟨ha, he⟩
  · have ⟨ha, _⟩ := hs' i hi1 (by omega)
    simpa [P', ValidPrefix.extendOne] using ha
  · have ⟨_, he⟩ := hs' i hi1 (by omega)
    simpa [P', ValidPrefix.extendOne] using he

/-! ### Prefix Correspondence Between `F_n` and `S_n` -/

lemma agreesBefore_rows_iff_seq_prefix {r : Regime} {n : ℕ} (hn : 2 ≤ n)
    (F F' : FMatrix r n) {i : ℕ} (hi : i < size r n) :
    (∀ i' j', i' < i → j' ≤ i' → F'.val i' j' = F.val i' j') ↔
    (∀ u, 1 ≤ u → u < i → (Phi hn F').a u = (Phi hn F).a u ∧ (Phi hn F').e u = (Phi hn F).e u) := by
  constructor
  · intro hrows u hu1 hu2
    have hu_lt : u < size r n := by omega
    have he_eq : (Phi hn F').e u = (Phi hn F).e u := by
      simp only [Phi, FMatrix.diagStep, hu1, hu_lt, and_self, ↓reduceIte]
      rw [hrows u u hu2 le_rfl, hrows (u - 1) (u - 1) (by omega) le_rfl]
    have ha_eq : (Phi hn F').a u = (Phi hn F).a u := by
      have hdrop : ∀ j < u, (F.val (u - 1) j : ℤ) - (F.val u j : ℤ) =
          if (Phi hn F').a u ≤ j then 1 else 0 := by
        intro j hj
        rw [← hrows (u - 1) j (by omega) (by omega), ← hrows u j hu2 (by omega)]
        exact (F'.parentRank_spec hn hu1 hu_lt).2.2.1 j hj
      have ha'_lt := (F'.parentRank_spec hn hu1 hu_lt).1
      exact F.parentRank_unique hn hu1 hu_lt ha'_lt hdrop
    exact ⟨ha_eq, he_eq⟩
  · intro hseq i' j' hi' hj'
    have hF : F = Psi hn (Phi hn F) := (Psi_Phi hn F).symm
    have hF' : F' = Psi hn (Phi hn F') := (Psi_Phi hn F').symm
    rw [hF, hF']
    simp only [Psi, psiVal, show i' < size r n by omega, hj', and_self, ↓reduceIte]
    congr 1
    refine Finset.sum_congr rfl ?_
    intro u _
    exact openLineages_prefix_eq
      (fun k hk1 hk2 => (hseq k hk1 (by omega)).1)
      (fun k hk1 hk2 => (hseq k hk1 (by omega)).2) u

lemma agreesBefore_off_iff {r : Regime} {n : ℕ} (hn : 2 ≤ n)
    (F F' : FMatrix r n) {i j : ℕ} (hi1 : 1 ≤ i) (hi2 : i < size r n) (hj : j < i) :
    AgreesBefore F F' i j ↔
      (∀ u, 1 ≤ u → u < i →
        (Phi hn F').a u = (Phi hn F).a u ∧ (Phi hn F').e u = (Phi hn F).e u) ∧
      (∀ v < j, ((Phi hn F').a i ≤ v ↔ (Phi hn F).a i ≤ v)) := by
  constructor
  · intro hagr
    have hrows : ∀ i' j', i' < i → j' ≤ i' → F'.val i' j' = F.val i' j' :=
      fun i' j' hi' hj' => hagr i' j' (by omega) hj' (Or.inl hi')
    have hseq := (agreesBefore_rows_iff_seq_prefix hn F F' hi2).mp hrows
    refine ⟨hseq, ?_⟩
    intro v hv
    have h1 := (F.parentRank_spec hn hi1 hi2).2.2.1 v (by omega)
    have h2 := (F'.parentRank_spec hn hi1 hi2).2.2.1 v (by omega)
    have hprev := hrows (i - 1) v (by omega) (by omega)
    have hcurr := hagr i v hi2 (by omega) (Or.inr ⟨rfl, hv⟩)
    rw [hprev, hcurr] at h2
    simp only [Phi]
    by_cases c1 : F.parentRank hn i ≤ v <;> by_cases c2 : F'.parentRank hn i ≤ v
    · exact iff_of_true c2 c1
    · simp only [c1, c2, ↓reduceIte] at h1 h2; omega
    · simp only [c1, c2, ↓reduceIte] at h1 h2; omega
    · exact iff_of_false c2 c1
  · rintro ⟨hseq, hrow⟩ i' j' hi' hj' hlex
    have hrows := (agreesBefore_rows_iff_seq_prefix hn F F' hi2).mpr hseq
    rcases hlex with hlt | ⟨rfl, hlt⟩
    · exact hrows i' j' hlt hj'
    · have h1 := (F.parentRank_spec hn hi1 hi2).2.2.1 j' (by omega)
      have h2 := (F'.parentRank_spec hn hi1 hi2).2.2.1 j' (by omega)
      have hprev := hrows (i' - 1) j' (by omega) (by omega)
      have hiff := hrow j' hlt
      simp only [Phi] at hiff
      rw [hprev] at h2
      by_cases ha : F.parentRank hn i' ≤ j'
      · have ha' : F'.parentRank hn i' ≤ j' := hiff.mpr ha
        simp only [ha, ha', ↓reduceIte] at h1 h2
        omega
      · have ha' : ¬(F'.parentRank hn i' ≤ j') := fun h => ha (hiff.mp h)
        simp only [ha, ha', ↓reduceIte] at h1 h2
        omega

lemma agreesBefore_diag_iff {r : Regime} {n : ℕ} (hn : 2 ≤ n)
    (F F' : FMatrix r n) {i : ℕ} (hi1 : 1 ≤ i) (hi2 : i < size r n) :
    AgreesBefore F F' i i ↔
      (∀ u, 1 ≤ u → u < i →
        (Phi hn F').a u = (Phi hn F).a u ∧ (Phi hn F').e u = (Phi hn F).e u) ∧
      (Phi hn F').a i = (Phi hn F).a i := by
  constructor
  · intro hagr
    have hrows : ∀ i' j', i' < i → j' ≤ i' → F'.val i' j' = F.val i' j' :=
      fun i' j' hi' hj' => hagr i' j' (by omega) hj' (Or.inl hi')
    have hseq := (agreesBefore_rows_iff_seq_prefix hn F F' hi2).mp hrows
    refine ⟨hseq, ?_⟩
    have hdrop : ∀ j < i, (F.val (i - 1) j : ℤ) - (F.val i j : ℤ) =
        if (Phi hn F').a i ≤ j then 1 else 0 := by
      intro j hj
      rw [← hrows (i - 1) j (by omega) (by omega),
        ← hagr i j hi2 (by omega) (Or.inr ⟨rfl, hj⟩)]
      exact (F'.parentRank_spec hn hi1 hi2).2.2.1 j hj
    exact F.parentRank_unique hn hi1 hi2 (F'.parentRank_spec hn hi1 hi2).1 hdrop
  · rintro ⟨hseq, ha_eq⟩ i' j' hi' hj' hlex
    have hrows := (agreesBefore_rows_iff_seq_prefix hn F F' hi2).mpr hseq
    rcases hlex with hlt | ⟨rfl, hlt⟩
    · exact hrows i' j' hlt hj'
    · have h1 := (F.parentRank_spec hn hi1 hi2).2.2.1 j' hlt
      have h2 := (F'.parentRank_spec hn hi1 hi2).2.2.1 j' hlt
      have hprev := hrows (i' - 1) j' (by omega) (by omega)
      simp only [Phi] at ha_eq
      rw [hprev, ha_eq] at h2
      omega

/-! ### Lemma S3: Active-Parent Characterization of Non-Trivial Entries -/

/-- **Lemma S3(1) characterization** (`lem:supp_nontrivial`):
For `1 ≤ i < m` and `0 ≤ j < i`, `(i, j) ∈ N_{off, i}(F)` if and only if
`j ∈ A_i`, `j ≤ a_i`, and `j < max A_i` (written `∃ j' ∈ A_i, j < j'`). -/
theorem lemma_S2_nontrivial_off {r : Regime} {n : ℕ} (hn : 2 ≤ n) (F : FMatrix r n)
    {i j : ℕ} (hi1 : 1 ≤ i) (hi2 : i < size r n) (hj : j < i) :
    let s := Phi hn F
    IsNonTrivialOff F i j ↔
      j ∈ activeParents s.a s.e i ∧ j ≤ s.a i ∧ ∃ j' ∈ activeParents s.a s.e i, j < j' := by
  intro s
  constructor
  · rintro ⟨_, _, _, F', hagr, hne⟩
    have ⟨hseq, hrow⟩ := (agreesBefore_off_iff hn F F' hi1 hi2 hj).mp hagr
    set s' := Phi hn F'
    have hA_eq : activeParents s'.a s'.e i = activeParents s.a s.e i := by
      ext u
      simp only [mem_activeParents]
      rw [openLineages_prefix_eq
        (fun k hk1 hk2 => (hseq k hk1 (by omega)).1)
        (fun k hk1 hk2 => (hseq k hk1 (by omega)).2) u]
    have hrows := (agreesBefore_rows_iff_seq_prefix hn F F' hi2).mpr hseq
    have h1 := (F.parentRank_spec hn hi1 hi2).2.2.1 j hj
    have h2 := (F'.parentRank_spec hn hi1 hi2).2.2.1 j hj
    rw [hrows (i - 1) j (by omega) (by omega)] at h2
    have hdiff : ¬(s'.a i ≤ j ↔ s.a i ≤ j) := by
      intro hiff
      simp only [s, s', Phi] at hiff
      by_cases ha : F.parentRank hn i ≤ j
      · have ha' := hiff.mpr ha
        simp only [ha, ha', ↓reduceIte] at h1 h2
        omega
      · have ha' : ¬(F'.parentRank hn i ≤ j) := fun h => ha (hiff.mp h)
        simp only [ha, ha', ↓reduceIte] at h1 h2
        omega
    have ha_mem : s.a i ∈ activeParents s.a s.e i :=
      mem_activeParents.mpr (s.valid_a i hi1 hi2)
    have ha'_mem : s'.a i ∈ activeParents s.a s.e i := by
      rw [← hA_eq]
      exact mem_activeParents.mpr (s'.valid_a i hi1 hi2)
    by_cases hle : s.a i ≤ j
    · have hgt : j < s'.a i := by
        by_contra hle'
        exact hdiff ⟨fun _ => hle, fun _ => by omega⟩
      have heq : s.a i = j := by
        by_contra hlt
        have h1' := (hrow (s.a i) (by omega)).mpr le_rfl
        change s'.a i ≤ s.a i at h1'
        omega
      rw [← heq]
      exact ⟨ha_mem, le_rfl, s'.a i, ha'_mem, by omega⟩
    · have hle' : s'.a i ≤ j := by
        by_contra hgt'
        exact hdiff ⟨fun h => absurd h hgt', fun h => absurd h hle⟩
      have heq' : s'.a i = j := by
        by_contra hlt'
        have h1' := (hrow (s'.a i) (by omega)).mp le_rfl
        change s.a i ≤ s'.a i at h1'
        omega
      rw [← heq']
      exact ⟨ha'_mem, by omega, s.a i, ha_mem, by omega⟩
  · rintro ⟨hj_mem, hj_le, j', hj'_mem, hjj'⟩
    refine ⟨hj, hi2, le_of_lt hj, ?_⟩
    by_cases hjeq : j = s.a i
    · -- Extend with alternative parent j' > j
      obtain ⟨s', hs'_pref, hs'_a⟩ := extend_with_parent hn s hi1 hi2 hj'_mem
      let F' := Psi hn s'
      have hPhi' : Phi hn F' = s' := Phi_Psi hn s'
      refine ⟨F', ?_, ?_⟩
      · rw [agreesBefore_off_iff hn F F' hi1 hi2 hj, hPhi']
        refine ⟨hs'_pref, ?_⟩
        intro v hv
        rw [hs'_a]
        change j' ≤ v ↔ s.a i ≤ v
        constructor <;> (intro; omega)
      · have h1 := (F.parentRank_spec hn hi1 hi2).2.2.1 j hj
        have h2 := (F'.parentRank_spec hn hi1 hi2).2.2.1 j hj
        have hrows := (agreesBefore_rows_iff_seq_prefix hn F F' hi2).mpr
          (by simpa [hPhi'] using hs'_pref)
        rw [hrows (i - 1) j (by omega) (by omega)] at h2
        have h1' : (F.val (i - 1) j : ℤ) - (F.val i j : ℤ) = if s.a i ≤ j then 1 else 0 := h1
        have h2' : (F.val (i - 1) j : ℤ) - (F'.val i j : ℤ) = if j' ≤ j then 1 else 0 := by
          have ha_F' : F'.parentRank hn i = j' := by
            have : (Phi hn F').a i = s'.a i := by rw [hPhi']
            simpa [Phi, hs'_a] using this
          simpa [ha_F'] using h2
        simp only [show s.a i ≤ j by omega, show ¬(j' ≤ j) by omega, ↓reduceIte] at h1' h2'
        omega
    · -- j < s.a i: extend with alternative parent j
      obtain ⟨s', hs'_pref, hs'_a⟩ := extend_with_parent hn s hi1 hi2 hj_mem
      let F' := Psi hn s'
      have hPhi' : Phi hn F' = s' := Phi_Psi hn s'
      refine ⟨F', ?_, ?_⟩
      · rw [agreesBefore_off_iff hn F F' hi1 hi2 hj, hPhi']
        refine ⟨hs'_pref, ?_⟩
        intro v hv
        rw [hs'_a]
        change j ≤ v ↔ s.a i ≤ v
        constructor <;> (intro; omega)
      · have h1 := (F.parentRank_spec hn hi1 hi2).2.2.1 j hj
        have h2 := (F'.parentRank_spec hn hi1 hi2).2.2.1 j hj
        have hrows := (agreesBefore_rows_iff_seq_prefix hn F F' hi2).mpr
          (by simpa [hPhi'] using hs'_pref)
        rw [hrows (i - 1) j (by omega) (by omega)] at h2
        have h1' : (F.val (i - 1) j : ℤ) - (F.val i j : ℤ) = if s.a i ≤ j then 1 else 0 := h1
        have h2' : (F.val (i - 1) j : ℤ) - (F'.val i j : ℤ) = if j ≤ j then 1 else 0 := by
          have ha_F' : F'.parentRank hn i = j := by
            have : (Phi hn F').a i = s'.a i := by rw [hPhi']
            simpa [Phi, hs'_a] using this
          simpa [ha_F'] using h2
        simp only [show ¬(s.a i ≤ j) by omega, le_refl, ↓reduceIte] at h1' h2'
        omega

/-- **Lemma S3(1) bounds** (`lem:supp_nontrivial`):
Whenever `(i, j) ∈ N_{off, i}(F)`, we have `L_F(i, j) = F_{i-1, j} - 1 < F_{i-1, j} = U_F(i, j)`
and `F_{i, j} = L_F(i, j) ↔ j = a_i`. -/
theorem lemma_S2_off_bounds {r : Regime} {n : ℕ} (hn : 2 ≤ n) (F : FMatrix r n)
    {i j : ℕ} (hi1 : 1 ≤ i) (hi2 : i < size r n) (hj : j < i)
    (hnt : IsNonTrivialOff F i j) :
    let s := Phi hn F
    L_off F.val i j = (F.val (i - 1) j : ℤ) - 1 ∧
    U_off F.val i j = (F.val (i - 1) j : ℤ) ∧
    L_off F.val i j < U_off F.val i j ∧
    ((F.val i j : ℤ) = L_off F.val i j ↔ j = s.a i) := by
  intro s
  have ⟨hj_mem, hj_le, _⟩ := (lemma_S2_nontrivial_off hn F hi1 hi2 hj).mp hnt
  change j ≤ s.a i at hj_le
  have hD_pos : 1 ≤ colDiff F.val (i - 1) j := by
    have h1 : 1 ≤ openLineages (F.parentRank hn) F.diagStep (i - 1) j :=
      (mem_activeParents.mp hj_mem).2
    rwa [F.openLineages_eq_colDiff hn (by omega) j (by omega)] at h1
  have hprev_rd : rowDrop F.val i ((j : ℤ) - 1) = 0 := by
    cases j with
    | zero =>
        rw [show ((0 : ℕ) : ℤ) - 1 = -1 by norm_num, rowDrop_neg_one]
    | succ k =>
        have hsub : ((k + 1 : ℕ) : ℤ) - 1 = (k : ℤ) := by push_cast; ring
        rw [hsub]
        have hdrop : (F.val (i - 1) k : ℤ) - (F.val i k : ℤ) = if s.a i ≤ k then 1 else 0 :=
          (F.parentRank_spec hn hi1 hi2).2.2.1 k (by omega)
        have hi_eq : ((i : ℤ) - 1) = ((i - 1 : ℕ) : ℤ) := by omega
        unfold rowDrop
        rw [hi_eq, getF_nat, getF_nat, hdrop]
        exact ite_eq_right_iff.mpr (fun h => by omega)
  have hmin := getF_sub_U_off F.val i j
  have hmax := getF_sub_L_off F.val i j hi1
  have hi_eq : ((i : ℤ) - 1) = ((i - 1 : ℕ) : ℤ) := by omega
  rw [hi_eq, getF_nat, hprev_rd] at hmin hmax
  have hL : L_off F.val i j = (F.val (i - 1) j : ℤ) - 1 := by omega
  have hU : U_off F.val i j = (F.val (i - 1) j : ℤ) := by omega
  have hdrop : (F.val (i - 1) j : ℤ) - (F.val i j : ℤ) = if s.a i ≤ j then 1 else 0 :=
    (F.parentRank_spec hn hi1 hi2).2.2.1 j hj
  refine ⟨hL, hU, by omega, ?_⟩
  rw [hL]
  by_cases hjeq : j = s.a i
  · subst hjeq
    simp only [le_refl, ↓reduceIte] at hdrop
    exact iff_of_true (by omega) rfl
  · have hnot : ¬(s.a i ≤ j) := by omega
    simp only [hnot, ↓reduceIte] at hdrop
    exact iff_of_false (by omega) hjeq

/-- **Lemma S3(2) isochronous**: Every diagonal entry is trivial in `F_n^iso`. -/
theorem lemma_S2_nontrivial_diag_iso {n : ℕ} (F : FMatrix .iso n) (i : ℕ) :
    ¬ IsNonTrivial F i i := by
  rintro ⟨hi, _, F', _, hne⟩
  have h1 := F.diag_cond i hi
  have h2 := F'.diag_cond i hi
  omega

/-- **Lemma S3(2) heterochronous boundary**: `(0, 0)`, `(m - 2, m - 2)`, and `(m - 1, m - 1)` are
always trivial in `F_n^het` (`n ≥ 2`). -/
theorem lemma_S2_nontrivial_diag_het_boundary {n : ℕ} (hn : 2 ≤ n) (F : FMatrix .het n) :
    ¬ IsNonTrivial F 0 0 ∧
    ¬ IsNonTrivial F (size .het n - 2) (size .het n - 2) ∧
    ¬ IsNonTrivial F (size .het n - 1) (size .het n - 1) := by
  refine ⟨?_, ?_, ?_⟩
  · rintro ⟨_, _, F', _, hne⟩
    exact hne (F'.val_zero_zero hn ▸ F.val_zero_zero hn ▸ rfl)
  · rintro ⟨_, _, F', _, hne⟩
    have h1 := (F.het_penultimate_and_last hn).1
    have h2 := (F'.het_penultimate_and_last hn).1
    omega
  · rintro ⟨_, _, F', _, hne⟩
    have h1 := F.diag_cond.2.2
    have h2 := F'.diag_cond.2.2
    omega

/-- **Lemma S3(2) heterochronous interior** (`lem:supp_nontrivial`):
For `1 ≤ i` with `i + 3 ≤ m` (`m = 2n - 2`), `(i, i) ∈ N(F)` if and only if
`2 ≤ F_{i-1, i-1} ≤ m - i - 1` (equivalently both `-1` and `+1` are admissible),
with `F_{i, i} = L_F(i, i) ↔ e_i = -1`. -/
theorem lemma_S2_nontrivial_diag_het {n : ℕ} (hn : 2 ≤ n) (F : FMatrix .het n)
    {i : ℕ} (hi1 : 1 ≤ i) (hi3 : i + 3 ≤ size .het n) :
    let m := size .het n
    let s := Phi hn F
    (IsNonTrivial F i i ↔ 2 ≤ F.val (i - 1) (i - 1) ∧ F.val (i - 1) (i - 1) ≤ m - i - 1) ∧
    (2 ≤ F.val (i - 1) (i - 1) ∧ F.val (i - 1) (i - 1) ≤ m - i - 1 ↔
      AdmissibleDiag .het m i (F.val (i - 1) (i - 1) : ℤ) (-1) ∧
      AdmissibleDiag .het m i (F.val (i - 1) (i - 1) : ℤ) 1) ∧
    ((F.val i i : ℤ) = L_diag F.val i ↔ s.e i = -1) ∧
    ((F.val i i : ℤ) = U_diag F.val i ↔ s.e i = 1) := by
  intro m s
  have hi2 : i < size .het n := by omega
  have hm_eq : m = size .het n := rfl
  have hadm_iff : (2 ≤ F.val (i - 1) (i - 1) ∧ F.val (i - 1) (i - 1) ≤ m - i - 1) ↔
      (AdmissibleDiag .het m i (F.val (i - 1) (i - 1) : ℤ) (-1) ∧
       AdmissibleDiag .het m i (F.val (i - 1) (i - 1) : ℤ) 1) := by
    simp only [AdmissibleDiag, hm_eq, or_true, true_or, true_and]
    omega
  have hdiag_L : (F.val i i : ℤ) = L_diag F.val i ↔ s.e i = -1 := by
    unfold L_diag
    have hi_eq : ((i : ℤ) - 1) = ((i - 1 : ℕ) : ℤ) := by omega
    rw [hi_eq, getF_nat]
    have hs_e : s.e i = (F.val i i : ℤ) - (F.val (i - 1) (i - 1) : ℤ) := by
      simp [s, Phi, FMatrix.diagStep, hi1, hi2]
    rw [hs_e]
    omega
  have hdiag_U : (F.val i i : ℤ) = U_diag F.val i ↔ s.e i = 1 := by
    unfold U_diag
    have hi_eq : ((i : ℤ) - 1) = ((i - 1 : ℕ) : ℤ) := by omega
    rw [hi_eq, getF_nat]
    have hs_e : s.e i = (F.val i i : ℤ) - (F.val (i - 1) (i - 1) : ℤ) := by
      simp [s, Phi, FMatrix.diagStep, hi1, hi2]
    rw [hs_e]
    omega
  refine ⟨?_, hadm_iff, hdiag_L, hdiag_U⟩
  constructor
  · rintro ⟨_, _, F', hagr, hne⟩
    have ⟨hseq, _⟩ := (agreesBefore_diag_iff hn F F' hi1 hi2).mp hagr
    have hrows := (agreesBefore_rows_iff_seq_prefix hn F F' hi2).mpr hseq
    have hprev : F'.val (i - 1) (i - 1) = F.val (i - 1) (i - 1) :=
      hrows (i - 1) (i - 1) (by omega) le_rfl
    have hadmF := F.diag_step_admissible hn hi1 hi2
    have hadmF' := F'.diag_step_admissible hn hi1 hi2
    rw [hprev] at hadmF'
    simp only [AdmissibleDiag] at hadmF hadmF'
    omega
  · intro hbd
    have ⟨hadm_neg, hadm_pos⟩ := hadm_iff.mp hbd
    have hN_eq : totalLineages s.e (i - 1) = (F.val (i - 1) (i - 1) : ℤ) :=
      F.totalLineages_eq_diag hn (by omega)
    refine ⟨hi2, le_rfl, ?_⟩
    rcases s.e_eq_pm_one hi1 hi2 with hm1 | hp1
    · -- Flip -1 to +1
      have hadm1 : AdmissibleDiag .het m i (totalLineages s.e (i - 1)) 1 := by
        rw [hN_eq]; exact hadm_pos
      obtain ⟨s', hs'_pref, hs'_a, hs'_e⟩ := extend_with_diag hn s hi1 hi2 hadm1
      let F' := Psi hn s'
      have hPhi' : Phi hn F' = s' := Phi_Psi hn s'
      refine ⟨F', ?_, ?_⟩
      · rw [agreesBefore_diag_iff hn F F' hi1 hi2, hPhi']
        exact ⟨hs'_pref, hs'_a⟩
      · have h1 := F.totalLineages_eq_diag hn hi2
        have h2 := F'.totalLineages_eq_diag hn hi2
        have hN_F' : totalLineages F'.diagStep i = totalLineages s'.e i := by
          change totalLineages (Phi hn F').e i = _; rw [hPhi']
        have hstep1 : totalLineages s.e i = totalLineages s.e (i - 1) + s.e i := by
          have heq : i = (i - 1) + 1 := by omega
          conv_lhs => rw [heq]; simp only [totalLineages, ← heq]
        have hstep2 : totalLineages s'.e i = totalLineages s'.e (i - 1) + s'.e i := by
          have heq : i = (i - 1) + 1 := by omega
          conv_lhs => rw [heq]; simp only [totalLineages, ← heq]
        have hprevN : totalLineages s'.e (i - 1) = totalLineages s.e (i - 1) :=
          totalLineages_prefix_eq (fun u hu1 hu2 => (hs'_pref u hu1 (by omega)).2)
        have hN_F : totalLineages F.diagStep i = totalLineages s.e i := rfl
        omega
    · -- Flip +1 to -1
      have hadm1 : AdmissibleDiag .het m i (totalLineages s.e (i - 1)) (-1) := by
        rw [hN_eq]; exact hadm_neg
      obtain ⟨s', hs'_pref, hs'_a, hs'_e⟩ := extend_with_diag hn s hi1 hi2 hadm1
      let F' := Psi hn s'
      have hPhi' : Phi hn F' = s' := Phi_Psi hn s'
      refine ⟨F', ?_, ?_⟩
      · rw [agreesBefore_diag_iff hn F F' hi1 hi2, hPhi']
        exact ⟨hs'_pref, hs'_a⟩
      · have h1 := F.totalLineages_eq_diag hn hi2
        have h2 := F'.totalLineages_eq_diag hn hi2
        have hN_F' : totalLineages F'.diagStep i = totalLineages s'.e i := by
          change totalLineages (Phi hn F').e i = _; rw [hPhi']
        have hstep1 : totalLineages s.e i = totalLineages s.e (i - 1) + s.e i := by
          have heq : i = (i - 1) + 1 := by omega
          conv_lhs => rw [heq]; simp only [totalLineages, ← heq]
        have hstep2 : totalLineages s'.e i = totalLineages s'.e (i - 1) + s'.e i := by
          have heq : i = (i - 1) + 1 := by omega
          conv_lhs => rw [heq]; simp only [totalLineages, ← heq]
        have hprevN : totalLineages s'.e (i - 1) = totalLineages s.e (i - 1) :=
          totalLineages_prefix_eq (fun u hu1 hu2 => (hs'_pref u hu1 (by omega)).2)
        have hN_F : totalLineages F.diagStep i = totalLineages s.e i := rfl
        omega

/-- Unified diagonal characterization: for any `1 ≤ i < m`, `(i, i) ∈ N(F)` iff both `-1` and
`+1` are admissible at step `i`. -/
theorem lemma_S2_nontrivial_diag_iff_two_admissible {r : Regime} {n : ℕ} (hn : 2 ≤ n)
    (F : FMatrix r n) {i : ℕ} (hi1 : 1 ≤ i) (hi2 : i < size r n) :
    IsNonTrivial F i i ↔
      AdmissibleDiag r (size r n) i (F.val (i - 1) (i - 1) : ℤ) (-1) ∧
      AdmissibleDiag r (size r n) i (F.val (i - 1) (i - 1) : ℤ) 1 := by
  cases r with
  | iso =>
      constructor
      · intro h; exact False.elim (lemma_S2_nontrivial_diag_iso F i h)
      · rintro ⟨h1, _⟩; simp [AdmissibleDiag] at h1
  | het =>
      have hm := size_het_ge_two hn
      by_cases hi3 : i + 3 ≤ size .het n
      · have ⟨h1, h2, _, _⟩ := lemma_S2_nontrivial_diag_het hn F hi1 hi3
        exact h1.trans h2
      · have hcase : i = size .het n - 2 ∨ i = size .het n - 1 := by omega
        rcases hcase with rfl | rfl
        · have htriv := (lemma_S2_nontrivial_diag_het_boundary hn F).2.1
          constructor
          · intro h; exact False.elim (htriv h)
          · rintro ⟨hneg, hpos⟩
            simp only [AdmissibleDiag] at hneg hpos
            have hpar := F.het_diag_parity hn (i := size .het n - 2 - 1) (by omega)
            have heven := size_het_even n
            -- N_{m-3} is odd, so N_{m-3} ∈ {1, 3} violates either N-1 ≥ 1 or N+1 ≤ 2
            omega
        · have htriv := (lemma_S2_nontrivial_diag_het_boundary hn F).2.2
          constructor
          · intro h; exact False.elim (htriv h)
          · rintro ⟨hneg, hpos⟩
            simp only [AdmissibleDiag] at hneg hpos
            omega

/-! ### Finiteness of `FMatrix r n` -/

lemma FMatrix.val_lt_bound {r : Regime} {n : ℕ} (F : FMatrix r n) (i j : ℕ) :
    F.val i j < size r n + 3 := by
  by_cases hn : 2 ≤ n
  · by_cases hij : i < size r n ∧ j ≤ i
    · have hle : (F.val i j : ℤ) ≤ (F.val i i : ℤ) := by
        have h1 := sum_colDiff_eq F.val i j
        have h2 := sum_colDiff_eq F.val i i
        have hsub : Finset.range (j + 1) ⊆ Finset.range (i + 1) := Finset.range_mono (by omega)
        have hnn : ∀ u ∈ Finset.range (i + 1), 0 ≤ colDiff F.val i u :=
          fun u hu => (F.colDiff_bounds hn hij.1 u (Nat.lt_succ_iff.mp (Finset.mem_range.mp hu))).1
        have hsum_le := Finset.sum_le_sum_of_subset_of_nonneg hsub (fun u hu _ => hnn u hu)
        omega
      have hdiag_le : F.val i i < size r n + 3 := by
        cases r with
        | iso =>
            rw [F.diag_cond i hij.1]; omega
        | het =>
            have h := F.het_diag_le hn hij.1; omega
      omega
    · rw [F.zero_out i j (by omega)]
      omega
  · have hsz : size r n = 0 := by cases r <;> simp [size] <;> omega
    rw [F.zero_out i j (by omega)]
    omega

noncomputable instance instFintypeFMatrix (r : Regime) (n : ℕ) :
    Fintype (FMatrix r n) := by
  classical
  let encode : FMatrix r n → (Fin (size r n) × Fin (size r n) → Fin (size r n + 3)) :=
    fun F p => ⟨F.val p.1.val p.2.val, F.val_lt_bound p.1.val p.2.val⟩
  have hinj : Function.Injective encode := by
    intro F₁ F₂ h
    ext i j hi hj
    have hval := congrFun h (⟨i, hi⟩, ⟨j, by omega⟩)
    exact Fin.mk.inj hval
  exact Fintype.ofInjective encode hinj

end TimetreeLM
