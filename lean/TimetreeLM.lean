import TimetreeLM.Ballot
import TimetreeLM.EventBijection
import TimetreeLM.Neutral
import TimetreeLM.NonTrivial
import TimetreeLM.HazardEquiv
import TimetreeLM.CongruenceFisher
import TimetreeLM.RankObstruction
import TimetreeLM.SemiMarkovCongruence

/-!
# TimetreeLM: Formalized Discrete Combinatorial and Algebraic Core

Root library file re-exporting all modules of the `TimetreeLM` formalization and connecting
the ballot-number transitions (`TimetreeLM.Ballot`) directly to valid heterochronous event
sequences (`EventSeq .het n`).
-/

namespace TimetreeLM

/-- Running `(diagX s.e i, diagY s.e i)` coordinates along any valid heterochronous event
sequence `s : EventSeq .het n` satisfy `x + y = i + 1`, `x - y = N_i - 1`, and
`0 ≤ y ≤ x ≤ n - 1` for every `i < 2n - 2`. -/
theorem EventSeq.het_diagXY_invariants {n : ℕ} (hn : 2 ≤ n) (s : EventSeq .het n)
    {i : ℕ} (hi : i < size .het n) :
    diagX s.e i + diagY s.e i = i + 1 ∧
    (diagX s.e i : ℤ) - (diagY s.e i : ℤ) = totalLineages s.e i - 1 ∧
    diagY s.e i ≤ diagX s.e i ∧
    diagX s.e i ≤ n - 1 := by
  have hm : size .het n = 2 * n - 2 := rfl
  have hxy : diagX s.e i + diagY s.e i = i + 1 ∧
      (diagX s.e i : ℤ) - (diagY s.e i : ℤ) = totalLineages s.e i - 1 := by
    induction i with
    | zero =>
        simp [diagX, diagY, totalLineages]
    | succ i ih =>
        have ⟨h1, h2⟩ := ih (by omega)
        rcases s.e_eq_pm_one (i := i + 1) (by omega) hi with hm1 | hp1
        · simp only [diagX, diagY, totalLineages, hm1,
            show (-1 : ℤ) ≠ 1 by omega, ↓reduceIte]
          push_cast
          constructor <;> omega
        · simp only [diagX, diagY, totalLineages, hp1,
            show (1 : ℤ) ≠ -1 by omega, ↓reduceIte]
          push_cast
          constructor <;> omega
  have ⟨hN_lo, hN_hi⟩ := s.het_totalLineages_bounds hn hi
  refine ⟨hxy.1, hxy.2, by omega, by omega⟩

/-- **Lemma S1(1) odds ratio on `EventSeq .het n`**: At any interior step `1 ≤ i < 2n - 2` where both
`-1` and `+1` are admissible (`|E_i^diag(N_{i-1})| = 2`), the ballot transition ratio satisfies
Eq. `eq:ballot_ratio`. -/
theorem EventSeq.het_ballot_ratio {n : ℕ} (hn : 2 ≤ n) (s : EventSeq .het n)
    {i : ℕ} (hi1 : 1 ≤ i) (hi2 : i < size .het n)
    (hadm_neg : AdmissibleDiag .het (size .het n) i (totalLineages s.e (i - 1)) (-1))
    (hadm_pos : AdmissibleDiag .het (size .het n) i (totalLineages s.e (i - 1)) 1) :
    let x := diagX s.e (i - 1)
    let y := diagY s.e (i - 1)
    let N := (totalLineages s.e (i - 1)).toNat
    (Bal n x (y + 1) : ℝ) / (Bal n (x + 1) y : ℝ) =
      ((N - 1 : ℕ) : ℝ) / ((N + 1 : ℕ) : ℝ) *
        (((n - y : ℕ) : ℝ) / ((n - 1 - x : ℕ) : ℝ)) := by
  have hm : size .het n = 2 * n - 2 := rfl
  have ⟨hsum, hdiff, hyx, _⟩ := s.het_diagXY_invariants hn (i := i - 1) (by omega)
  simp only [AdmissibleDiag, hm] at hadm_neg hadm_pos
  have hN_pos := s.totalLineages_pos (i := i - 1) (by omega)
  have hN_lo : 2 ≤ (totalLineages s.e (i - 1)).toNat := by omega
  have hN_hi : (totalLineages s.e (i - 1)).toNat ≤ 2 * n - 3 - i := by omega
  have hsum' : diagX s.e (i - 1) + diagY s.e (i - 1) = i := by omega
  have hdiff' : diagX s.e (i - 1) - diagY s.e (i - 1) =
      (totalLineages s.e (i - 1)).toNat - 1 := by omega
  exact (Bal_ratio_sample_div_branch hn hN_lo hN_hi hsum' hdiff' hyx).2.2

/-- **Lemma S1(1) transition probability on `EventSeq .het n`**: At any interior step `1 ≤ i < 2n - 2`
where both `-1` and `+1` are admissible (`|E_i^diag(N_{i-1})| = 2`), the sampling transition
probability simplifies to `((x - y) * (n - y)) / ((x - y + 1) * (2n - 2 - x - y))`. -/
theorem EventSeq.het_ballot_transition_prob {n : ℕ} (hn : 2 ≤ n) (s : EventSeq .het n)
    {i : ℕ} (hi1 : 1 ≤ i) (hi2 : i < size .het n)
    (hadm_neg : AdmissibleDiag .het (size .het n) i (totalLineages s.e (i - 1)) (-1))
    (hadm_pos : AdmissibleDiag .het (size .het n) i (totalLineages s.e (i - 1)) 1) :
    let x := diagX s.e (i - 1)
    let y := diagY s.e (i - 1)
    (Bal n x (y + 1) : ℝ) / (Bal n x y : ℝ) =
      (((x - y : ℕ) : ℝ) * ((n - y : ℕ) : ℝ)) /
        (((x - y + 1 : ℕ) : ℝ) * ((2 * n - 2 - x - y : ℕ) : ℝ)) := by
  have hm : size .het n = 2 * n - 2 := rfl
  have ⟨hsum, hdiff, hyx, _⟩ := s.het_diagXY_invariants hn (i := i - 1) (by omega)
  simp only [AdmissibleDiag, hm] at hadm_neg hadm_pos
  have hN_pos := s.totalLineages_pos (i := i - 1) (by omega)
  have hN_lo : 2 ≤ (totalLineages s.e (i - 1)).toNat := by omega
  have hN_hi : (totalLineages s.e (i - 1)).toNat ≤ 2 * n - 3 - i := by omega
  have hsum' : diagX s.e (i - 1) + diagY s.e (i - 1) = i := by omega
  have hdiff' : diagX s.e (i - 1) - diagY s.e (i - 1) =
      (totalLineages s.e (i - 1)).toNat - 1 := by omega
  exact Bal_transition_prob hn hN_lo hN_hi hsum' hdiff' hyx

/-- **Lemma S1(2) on `EventSeq .het n`**: For every valid heterochronous event sequence
`s : EventSeq .het n` (`n ≥ 2`), the product of ballot diagonal transition probabilities
telescopes identically to `1 / C_{n - 1}`. -/
theorem EventSeq.het_ballot_telescoping {n : ℕ} (hn : 2 ≤ n) (s : EventSeq .het n) :
    ∏ i ∈ Finset.Ico 1 (size .het n), ballotStepProb n s.e i =
      1 / (catalan (n - 1) : ℝ) := by
  have hm : size .het n = 2 * n - 2 := rfl
  rw [hm]
  have hvalid : ∀ i, i < 2 * n - 2 → diagY s.e i ≤ diagX s.e i ∧ diagX s.e i ≤ n - 1 := by
    intro i hi
    have ⟨_, _, h1, h2⟩ := s.het_diagXY_invariants hn (i := i) (by rw [hm]; exact hi)
    exact ⟨h1, h2⟩
  have ⟨hsum, hdiff, _, _⟩ := s.het_diagXY_invariants hn (i := 2 * n - 3) (by rw [hm]; omega)
  have hN_end : totalLineages s.e (2 * n - 3) = 1 := by
    have := (s.het_penultimate_and_last hn).2.2
    simpa [size, show 2 * n - 2 - 1 = 2 * n - 3 by omega] using this
  have hendX : diagX s.e (2 * n - 3) = n - 1 := by omega
  have hendY : diagY s.e (2 * n - 3) = n - 1 := by omega
  exact ballot_telescoping hn s.e hvalid hendX hendY

end TimetreeLM
