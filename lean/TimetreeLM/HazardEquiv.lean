import TimetreeLM.NonTrivial
import TimetreeLM.Neutral

/-!
# Discrete Hazard Telescoping and Exact Distributional Equivalence (Lemma S3 & Theorem S2)

This file formalizes **Lemma S3** (`main.tex` L839-856) and **Theorem S2** (`main.tex` L858-884):
- **Lemma S3** (on any nonempty finite set `A : Finset ℕ` and on `Fin κ` for `κ ≥ 1`):
  - `lemma_S3_set_forward` / `lemma_S3_hazard_forward`: Exact telescoping of discrete hazards
    `h_u = q(j_u) / S_u` (with arbitrary convention `c_u` on zero tails `S_u = 0`) to recover
    `q(j_k)` for all `k`, including the `k = κ` boundary and zero-tail edge cases.
  - `lemma_S3_set_converse` / `lemma_S3_hazard_converse`: Any hazards `h_u ∈ [0, 1]` induce a
    normalized PMF `q` with tail sums `S_r = ∏_{u < r} (1 - h_u)` and `q(j_u) / S_u = h_u`
    whenever `S_u > 0`.
- **Theorem S2**:
  - `thm_S2_event_to_cell`: Any event-level factorization `(q, r)` induces cell-level lower-value
    probabilities `p_{i,j}` via discrete hazard telescoping whose product over `N(F)` equals
    `∏_{i=1}^{m-1} q(a_i | s_{<i}) r(e_i | s_{<i}, a_i)` for every `F ∈ F_n`.
  - `thm_S2_any_dist_factorizes`: Every probability distribution `P` on `F_n` admits an exact
    event-level factorization `(q_P, r_P)` and matching cell-level factorization `p_P` satisfying
    `∏_{(i,j) ∈ N(F)} P(F_{i,j} | F_{<(i,j)}) = ∏_{i=1}^{m-1} q_P(a_i | s_{<i}) r_P(e_i | s_{<i}, a_i) = P(F)`.
  - `thm_S2_cell_to_event`: Conversely, any causal cell-level model `p_{i,j} ∈ [0, 1]` on `N(F)`
    depending only on `F_{<(i,j)}` induces an event-level factorization `(q, r)` with the
    identical joint distribution on `F_n`.
-/

namespace TimetreeLM

open scoped Classical

/-! ### Lemma S3: Discrete Hazard Telescoping (Finset and `Fin κ` forms) -/

/-- Tail sum `S_j = ∑_{j' ∈ A, j' ≥ j} q(j')` on a finite set `A : Finset ℕ`. -/
def tailSumSet (A : Finset ℕ) (q : ℕ → ℝ) (j : ℕ) : ℝ :=
  ∑ j' ∈ A.filter (fun j' => j ≤ j'), q j'

/-- Discrete hazard `h_j = q(j) / S_j` when `S_j > 0`, and arbitrary `c(j)` when `S_j = 0`. -/
noncomputable def hazardSet (A : Finset ℕ) (q c : ℕ → ℝ) (j : ℕ) : ℝ :=
  if 0 < tailSumSet A q j then q j / tailSumSet A q j else c j

/-- PMF reconstructed from discrete hazards `h` on `A`:
`(∏_{u ∈ A, u < k} (1 - h u)) * (if k < max A then h k else 1)`. -/
noncomputable def pmfFromHazardSet (A : Finset ℕ) (h : ℕ → ℝ) (k : ℕ) : ℝ :=
  (∏ u ∈ A.filter (fun u => u < k), (1 - h u)) * (if ∃ j' ∈ A, k < j' then h k else 1)

/-- **Lemma S3(1) on `Finset ℕ`**: For any nonempty `A : Finset ℕ`, any PMF `q` on `A`,
and any zero-tail convention `c`, discrete hazard telescoping recovers `q(k)` identically
for every `k ∈ A` (including `k = max A` and zero-tail cases). -/
theorem lemma_S3_set_forward :
    ∀ n (A : Finset ℕ), A.card = n → A.Nonempty →
      ∀ (q c : ℕ → ℝ), (∀ j ∈ A, 0 ≤ q j) → (∑ j ∈ A, q j = 1) →
        ∀ k ∈ A, q k = pmfFromHazardSet A (hazardSet A q c) k := by
  intro n
  induction n with
  | zero =>
      intro A hcard hne
      exact False.elim (Finset.card_ne_zero.mpr hne hcard)
  | succ n ih =>
      intro A hcard hne q c hq_nn hq_sum k hk
      set m₀ := A.min' hne
      have hm₀_mem : m₀ ∈ A := Finset.min'_mem A hne
      have hm₀_le : ∀ j ∈ A, m₀ ≤ j := fun j hj => Finset.min'_le A j hj
      set A' := A.erase m₀
      have hA'_card : A'.card = n := by
        rw [Finset.card_erase_of_mem hm₀_mem, hcard]; omega
      have htail_m₀ : tailSumSet A q m₀ = 1 := by
        unfold tailSumSet
        have hfilt : A.filter (fun j' => m₀ ≤ j') = A := by
          ext j
          simp only [Finset.mem_filter, and_iff_left_iff_imp]
          exact hm₀_le j
        rw [hfilt, hq_sum]
      have hh_m₀ : hazardSet A q c m₀ = q m₀ := by
        unfold hazardSet
        rw [htail_m₀, ite_eq_left_iff.mpr (fun h => absurd (by norm_num : (0 : ℝ) < 1) h), div_one]
      by_cases hA'_ne : A'.Nonempty
      · -- At least two elements in A
        have hm₀_lt_A' : ∀ j ∈ A', m₀ < j := by
          intro j hj
          have ⟨hne', hjA⟩ := Finset.mem_erase.mp hj
          have hle := hm₀_le j hjA
          omega
        by_cases hkm₀ : k = m₀
        · subst hkm₀
          unfold pmfFromHazardSet
          have hempty : A.filter (fun u => u < m₀) = ∅ := by
            ext u
            simp only [Finset.mem_filter, Finset.notMem_empty, iff_false, not_and, not_lt]
            exact hm₀_le u
          have hex : ∃ j' ∈ A, m₀ < j' := by
            rcases hA'_ne with ⟨j', hj'⟩
            exact ⟨j', Finset.mem_of_mem_erase hj', hm₀_lt_A' j' hj'⟩
          rw [hempty, Finset.prod_empty, one_mul,
            ite_eq_left_iff.mpr (fun h => absurd hex h), hh_m₀]
        · have hkA' : k ∈ A' := Finset.mem_erase.mpr ⟨hkm₀, hk⟩
          have hsum_split : q m₀ + ∑ j ∈ A', q j = 1 := by
            rw [← hq_sum, Finset.add_sum_erase A q hm₀_mem]
          have hA'_nn : ∀ j ∈ A', 0 ≤ q j := fun j hj => hq_nn j (Finset.mem_of_mem_erase hj)
          have hrem_nn : 0 ≤ ∑ j ∈ A', q j := Finset.sum_nonneg hA'_nn
          have hfilt_lt : A.filter (fun u => u < k) = insert m₀ (A'.filter (fun u => u < k)) := by
            ext u
            simp only [A', Finset.mem_filter, Finset.mem_insert, Finset.mem_erase]
            constructor
            · rintro ⟨huA, huk⟩
              by_cases hum : u = m₀
              · exact Or.inl hum
              · exact Or.inr ⟨⟨hum, huA⟩, huk⟩
            · rintro (rfl | ⟨⟨_, huA⟩, huk⟩)
              · exact ⟨hm₀_mem, hm₀_lt_A' k hkA'⟩
              · exact ⟨huA, huk⟩
          have hm₀_not : m₀ ∉ A'.filter (fun u => u < k) := by
            simp [A']
          have hex_iff : (∃ j' ∈ A, k < j') ↔ (∃ j' ∈ A', k < j') := by
            constructor
            · rintro ⟨j', hj'A, hkj'⟩
              refine ⟨j', Finset.mem_erase.mpr ⟨?_, hj'A⟩, hkj'⟩
              have := hm₀_lt_A' k hkA'; omega
            · rintro ⟨j', hj'A', hkj'⟩
              exact ⟨j', Finset.mem_of_mem_erase hj'A', hkj'⟩
          have hpmf_step : pmfFromHazardSet A (hazardSet A q c) k =
              (1 - q m₀) * pmfFromHazardSet A' (hazardSet A q c) k := by
            unfold pmfFromHazardSet
            rw [hfilt_lt, Finset.prod_insert hm₀_not, hh_m₀]
            simp only [hex_iff]
            ring
          rw [hpmf_step]
          by_cases hrem0 : ∑ j ∈ A', q j = 0
          · -- Zero-tail case: q m₀ = 1, so 1 - q m₀ = 0 and q k = 0
            have hqm₀ : q m₀ = 1 := by linarith
            have hqk0 : q k = 0 := by
              have hle : q k ≤ ∑ j ∈ A', q j :=
                Finset.single_le_sum hA'_nn hkA'
              have hge := hA'_nn k hkA'
              linarith
            rw [hqm₀, hqk0]; ring
          · -- Positive remaining mass s = 1 - q m₀ > 0
            set s := ∑ j ∈ A', q j
            have hs_pos : 0 < s := lt_of_le_of_ne hrem_nn (Ne.symm hrem0)
            have hs_eq : 1 - q m₀ = s := by linarith
            let q' : ℕ → ℝ := fun j => q j / s
            have hq'_nn : ∀ j ∈ A', 0 ≤ q' j := fun j hj => div_nonneg (hA'_nn j hj) (le_of_lt hs_pos)
            have hq'_sum : ∑ j ∈ A', q' j = 1 := by
              simp only [q', ← Finset.sum_div]
              exact div_self (ne_of_gt hs_pos)
            have htail_eq : ∀ j ∈ A', tailSumSet A' q' j = tailSumSet A q j / s := by
              intro j hj
              unfold tailSumSet
              have hfilt_eq : A.filter (fun j' => j ≤ j') = A'.filter (fun j' => j ≤ j') := by
                ext u
                simp only [A', Finset.mem_filter, Finset.mem_erase]
                constructor
                · rintro ⟨huA, hju⟩
                  refine ⟨⟨?_, huA⟩, hju⟩
                  have := hm₀_lt_A' j hj; omega
                · rintro ⟨⟨_, huA⟩, hju⟩; exact ⟨huA, hju⟩
              rw [hfilt_eq]
              simp only [q', ← Finset.sum_div]
            have hhaz_eq : ∀ j ∈ A', hazardSet A' q' c j = hazardSet A q c j := by
              intro j hj
              unfold hazardSet
              rw [htail_eq j hj]
              have hpos_iff : 0 < tailSumSet A q j / s ↔ 0 < tailSumSet A q j :=
                div_pos_iff_of_pos_right hs_pos
              by_cases hp : 0 < tailSumSet A q j
              · rw [ite_eq_left_iff.mpr (fun h => absurd (hpos_iff.mpr hp) h),
                  ite_eq_left_iff.mpr (fun h => absurd hp h)]
                simp only [q']
                rw [div_div_div_cancel_right₀ (ne_of_gt hs_pos)]
              · rw [ite_eq_right_iff.mpr (fun h => absurd (hpos_iff.mp h) hp),
                  ite_eq_right_iff.mpr (fun h => absurd h hp)]
            have hih := ih A' hA'_card hA'_ne q' c hq'_nn hq'_sum k hkA'
            have hpmf_congr : pmfFromHazardSet A' (hazardSet A' q' c) k =
                pmfFromHazardSet A' (hazardSet A q c) k := by
              unfold pmfFromHazardSet
              congr 1
              · refine Finset.prod_congr rfl ?_
                intro u hu
                rw [hhaz_eq u (Finset.mem_filter.mp hu).1]
              · split_ifs
                · exact hhaz_eq k hkA'
                · rfl
            rw [hpmf_congr] at hih
            rw [hs_eq, ← hih]
            simp only [q']
            rw [mul_div_cancel₀ _ (ne_of_gt hs_pos)]
      · -- Singleton A = {m₀}
        have hA_sing : A = {m₀} := by
          ext j
          simp only [Finset.mem_singleton]
          constructor
          · intro hj
            by_contra hne'
            exact hA'_ne ⟨j, Finset.mem_erase.mpr ⟨hne', hj⟩⟩
          · rintro rfl; exact hm₀_mem
        have hkm₀ : k = m₀ := by
          rw [hA_sing, Finset.mem_singleton] at hk; exact hk
        subst hkm₀
        rw [hA_sing] at hq_sum ⊢
        simp only [Finset.sum_singleton] at hq_sum
        unfold pmfFromHazardSet
        have hempty : ({m₀} : Finset ℕ).filter (fun u => u < m₀) = ∅ := by
          ext u; simp only [Finset.mem_filter, Finset.mem_singleton, Finset.notMem_empty,
            iff_false, not_and]; rintro rfl; omega
        have hnotex : ¬∃ j' ∈ ({m₀} : Finset ℕ), m₀ < j' := by simp
        rw [hempty, Finset.prod_empty, ite_eq_right_iff.mpr (fun h => absurd h hnotex), mul_one,
          hq_sum]

/-- **Lemma S3(2) on `Finset ℕ`**: Any discrete hazards `h_u ∈ [0, 1]` on `A \ {max A}` define
a normalized PMF `q = pmfFromHazardSet A h` on `A`, with exact tail sums
`tailSumSet A q r = ∏_{u ∈ A, u < r} (1 - h u)` for all `r ∈ A`, and `q(u) / S_u = h_u`
whenever `S_u > 0` and `u < max A`. -/
theorem lemma_S3_set_converse :
    ∀ n (A : Finset ℕ), A.card = n → A.Nonempty →
      ∀ (h : ℕ → ℝ), (∀ u ∈ A, (∃ j' ∈ A, u < j') → 0 ≤ h u ∧ h u ≤ 1) →
        (∀ k ∈ A, 0 ≤ pmfFromHazardSet A h k) ∧
        (∑ k ∈ A, pmfFromHazardSet A h k = 1) ∧
        (∀ r ∈ A, tailSumSet A (pmfFromHazardSet A h) r =
          ∏ u ∈ A.filter (fun u => u < r), (1 - h u)) ∧
        (∀ u ∈ A, (∃ j' ∈ A, u < j') → 0 < tailSumSet A (pmfFromHazardSet A h) u →
          pmfFromHazardSet A h u / tailSumSet A (pmfFromHazardSet A h) u = h u) := by
  intro n
  induction n with
  | zero =>
      intro A hcard hne
      exact False.elim (Finset.card_ne_zero.mpr hne hcard)
  | succ n ih =>
      intro A hcard hne h hh
      set m₀ := A.min' hne
      have hm₀_mem : m₀ ∈ A := Finset.min'_mem A hne
      have hm₀_le : ∀ j ∈ A, m₀ ≤ j := fun j hj => Finset.min'_le A j hj
      set A' := A.erase m₀
      have hA'_card : A'.card = n := by
        rw [Finset.card_erase_of_mem hm₀_mem, hcard]; omega
      by_cases hA'_ne : A'.Nonempty
      · have hm₀_lt_A' : ∀ j ∈ A', m₀ < j := by
          intro j hj
          have ⟨hne', hjA⟩ := Finset.mem_erase.mp hj
          have hle := hm₀_le j hjA; omega
        have hm₀_ex : ∃ j' ∈ A, m₀ < j' := by
          rcases hA'_ne with ⟨j', hj'⟩
          exact ⟨j', Finset.mem_of_mem_erase hj', hm₀_lt_A' j' hj'⟩
        have ⟨hm₀_ge0, hm₀_le1⟩ := hh m₀ hm₀_mem hm₀_ex
        have hh' : ∀ u ∈ A', (∃ j' ∈ A', u < j') → 0 ≤ h u ∧ h u ≤ 1 := by
          intro u hu ⟨j', hj', huj'⟩
          exact hh u (Finset.mem_of_mem_erase hu) ⟨j', Finset.mem_of_mem_erase hj', huj'⟩
        have ⟨hnn', hsum', htail', _⟩ := ih A' hA'_card hA'_ne h hh'
        have hpmf_m₀ : pmfFromHazardSet A h m₀ = h m₀ := by
          unfold pmfFromHazardSet
          have hempty : A.filter (fun u => u < m₀) = ∅ := by
            ext u
            simp only [Finset.mem_filter, Finset.notMem_empty, iff_false, not_and, not_lt]
            exact hm₀_le u
          rw [hempty, Finset.prod_empty, one_mul, ite_eq_left_iff.mpr (fun hc => absurd hm₀_ex hc)]
        have hpmf_rest : ∀ k ∈ A', pmfFromHazardSet A h k = (1 - h m₀) * pmfFromHazardSet A' h k := by
          intro k hk
          have hfilt_lt : A.filter (fun u => u < k) = insert m₀ (A'.filter (fun u => u < k)) := by
            ext u
            simp only [A', Finset.mem_filter, Finset.mem_insert, Finset.mem_erase]
            constructor
            · rintro ⟨huA, huk⟩
              by_cases hum : u = m₀
              · exact Or.inl hum
              · exact Or.inr ⟨⟨hum, huA⟩, huk⟩
            · rintro (rfl | ⟨⟨_, huA⟩, huk⟩)
              · exact ⟨hm₀_mem, hm₀_lt_A' k hk⟩
              · exact ⟨huA, huk⟩
          have hm₀_not : m₀ ∉ A'.filter (fun u => u < k) := by simp [A']
          have hex_iff : (∃ j' ∈ A, k < j') ↔ (∃ j' ∈ A', k < j') := by
            constructor
            · rintro ⟨j', hj'A, hkj'⟩
              refine ⟨j', Finset.mem_erase.mpr ⟨?_, hj'A⟩, hkj'⟩
              have := hm₀_lt_A' k hk; omega
            · rintro ⟨j', hj'A', hkj'⟩
              exact ⟨j', Finset.mem_of_mem_erase hj'A', hkj'⟩
          unfold pmfFromHazardSet
          rw [hfilt_lt, Finset.prod_insert hm₀_not]
          simp only [hex_iff]
          ring
        have hnn : ∀ k ∈ A, 0 ≤ pmfFromHazardSet A h k := by
          intro k hk
          by_cases hkm : k = m₀
          · subst hkm; rw [hpmf_m₀]; exact hm₀_ge0
          · have hk' : k ∈ A' := Finset.mem_erase.mpr ⟨hkm, hk⟩
            rw [hpmf_rest k hk']
            exact mul_nonneg (by linarith) (hnn' k hk')
        have hsum : ∑ k ∈ A, pmfFromHazardSet A h k = 1 := by
          rw [← Finset.add_sum_erase A _ hm₀_mem, hpmf_m₀]
          have : ∑ k ∈ A', pmfFromHazardSet A h k = (1 - h m₀) * ∑ k ∈ A', pmfFromHazardSet A' h k := by
            rw [Finset.mul_sum]
            exact Finset.sum_congr rfl hpmf_rest
          rw [this, hsum']
          ring
        have htail : ∀ r ∈ A, tailSumSet A (pmfFromHazardSet A h) r =
            ∏ u ∈ A.filter (fun u => u < r), (1 - h u) := by
          intro r hr
          by_cases hrm : r = m₀
          · subst hrm
            unfold tailSumSet
            have hfilt1 : A.filter (fun j' => m₀ ≤ j') = A := by
              ext j; simp only [Finset.mem_filter, and_iff_left_iff_imp]; exact hm₀_le j
            have hfilt2 : A.filter (fun u => u < m₀) = ∅ := by
              ext u; simp only [Finset.mem_filter, Finset.notMem_empty, iff_false, not_and, not_lt]
              exact hm₀_le u
            rw [hfilt1, hsum, hfilt2, Finset.prod_empty]
          · have hr' : r ∈ A' := Finset.mem_erase.mpr ⟨hrm, hr⟩
            unfold tailSumSet
            have hfilt_ge : A.filter (fun j' => r ≤ j') = A'.filter (fun j' => r ≤ j') := by
              ext u
              simp only [A', Finset.mem_filter, Finset.mem_erase]
              constructor
              · rintro ⟨huA, hru⟩
                refine ⟨⟨?_, huA⟩, hru⟩
                have := hm₀_lt_A' r hr'; omega
              · rintro ⟨⟨_, huA⟩, hru⟩; exact ⟨huA, hru⟩
            rw [hfilt_ge]
            have hsum_tail : ∑ j' ∈ A'.filter (fun j' => r ≤ j'), pmfFromHazardSet A h j' =
                (1 - h m₀) * tailSumSet A' (pmfFromHazardSet A' h) r := by
              unfold tailSumSet
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl ?_
              intro j' hj'
              exact hpmf_rest j' (Finset.mem_filter.mp hj').1
            rw [hsum_tail, htail' r hr']
            have hfilt_lt : A.filter (fun u => u < r) = insert m₀ (A'.filter (fun u => u < r)) := by
              ext u
              simp only [A', Finset.mem_filter, Finset.mem_insert, Finset.mem_erase]
              constructor
              · rintro ⟨huA, hur⟩
                by_cases hum : u = m₀
                · exact Or.inl hum
                · exact Or.inr ⟨⟨hum, huA⟩, hur⟩
              · rintro (rfl | ⟨⟨_, huA⟩, hur⟩)
                · exact ⟨hm₀_mem, hm₀_lt_A' r hr'⟩
                · exact ⟨huA, hur⟩
            have hm₀_not : m₀ ∉ A'.filter (fun u => u < r) := by simp [A']
            rw [hfilt_lt, Finset.prod_insert hm₀_not]
        refine ⟨hnn, hsum, htail, ?_⟩
        intro u hu hex hpos
        rw [htail u hu] at hpos ⊢
        unfold pmfFromHazardSet
        rw [ite_eq_left_iff.mpr (fun hc => absurd hex hc)]
        exact mul_div_cancel_left₀ (h u) (ne_of_gt hpos)
      · -- Singleton A = {m₀}
        have hA_sing : A = {m₀} := by
          ext j
          simp only [Finset.mem_singleton]
          constructor
          · intro hj
            by_contra hne'
            exact hA'_ne ⟨j, Finset.mem_erase.mpr ⟨hne', hj⟩⟩
          · rintro rfl; exact hm₀_mem
        rw [hA_sing]
        have hval : pmfFromHazardSet {m₀} h m₀ = 1 := by
          unfold pmfFromHazardSet
          have hempty : ({m₀} : Finset ℕ).filter (fun u => u < m₀) = ∅ := by
            ext u; simp only [Finset.mem_filter, Finset.mem_singleton, Finset.notMem_empty,
              iff_false, not_and]; rintro rfl; omega
          have hnotex : ¬∃ j' ∈ ({m₀} : Finset ℕ), m₀ < j' := by simp
          rw [hempty, Finset.prod_empty, ite_eq_right_iff.mpr (fun hc => absurd hc hnotex), mul_one]
        refine ⟨?_, ?_, ?_, ?_⟩
        · intro k hk; rw [Finset.mem_singleton.mp hk, hval]; norm_num
        · rw [Finset.sum_singleton, hval]
        · intro r hr
          rw [Finset.mem_singleton.mp hr]
          unfold tailSumSet
          have h1 : ({m₀} : Finset ℕ).filter (fun j' => m₀ ≤ j') = {m₀} := by
            ext j; simp only [Finset.mem_filter, Finset.mem_singleton, and_iff_left_iff_imp]
            rintro rfl; exact le_rfl
          have h2 : ({m₀} : Finset ℕ).filter (fun u => u < m₀) = ∅ := by
            ext u; simp only [Finset.mem_filter, Finset.mem_singleton, Finset.notMem_empty,
              iff_false, not_and]; rintro rfl; omega
          rw [h1, Finset.sum_singleton, hval, h2, Finset.prod_empty]
        · intro u hu hex
          rw [Finset.mem_singleton.mp hu] at hex
          rcases hex with ⟨j', hj', hlt⟩
          rw [Finset.mem_singleton.mp hj'] at hlt
          omega

/-- **Lemma S3(1) on `Fin κ`** (`main.tex` Eq. `eq:supp_hazard`, L843-848):
For any `κ ≥ 1`, any PMF `q : Fin κ → ℝ`, and arbitrary zero-tail convention `c : Fin κ → ℝ`,
defining `S_u = ∑_{v ≥ u} q(v)` and `h_u = q(u) / S_u` when `S_u > 0` (and `c(u)` when `S_u = 0`),
we have for every `k : Fin κ` (including `k = κ - 1` and zero-tail cases):
`q(k) = (∏_{u < k} (1 - h_u)) * (if k + 1 < κ then h_k else 1)`. -/
theorem lemma_S3_hazard_forward {κ : ℕ} (hκ : 1 ≤ κ) (q c : Fin κ → ℝ)
    (hq_nn : ∀ k, 0 ≤ q k) (hq_sum : ∑ k : Fin κ, q k = 1) :
    let S : Fin κ → ℝ := fun u => ∑ v : Fin κ with u.val ≤ v.val, q v
    let h : Fin κ → ℝ := fun u => if 0 < S u then q u / S u else c u
    ∀ k : Fin κ,
      q k = (∏ u : Fin κ with u.val < k.val, (1 - h u)) *
            (if k.val + 1 < κ then h k else 1) := by
  intro S h k
  let qN : ℕ → ℝ := fun u => if hu : u < κ then q ⟨u, hu⟩ else 0
  let cN : ℕ → ℝ := fun u => if hu : u < κ then c ⟨u, hu⟩ else 0
  have hsum_eq : ∑ u ∈ Finset.range κ, qN u = 1 := by
    rw [← hq_sum, ← Fin.sum_univ_eq_sum_range]
    refine Finset.sum_congr rfl ?_
    intro u _
    simp [qN]
  have hnn : ∀ u ∈ Finset.range κ, 0 ≤ qN u := by
    intro u hu
    have hu' := Finset.mem_range.mp hu
    simp only [qN, hu', ↓reduceDIte]
    exact hq_nn ⟨u, hu'⟩
  have htail_eq : ∀ u : Fin κ, tailSumSet (Finset.range κ) qN u.val = S u := by
    intro u
    unfold tailSumSet
    simp only [S]
    symm
    refine Finset.sum_bij (fun (v : Fin κ) _ => v.val) ?_ ?_ ?_ ?_
    · intro v hv
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hv
      exact Finset.mem_filter.mpr ⟨Finset.mem_range.mpr v.isLt, hv⟩
    · intro v₁ _ v₂ _ heq; exact Fin.ext heq
    · intro v hv
      have ⟨hv1, hv2⟩ := Finset.mem_filter.mp hv
      exact ⟨⟨v, Finset.mem_range.mp hv1⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hv2⟩, rfl⟩
    · intro v _
      simp [qN]
  have hhaz_eq : ∀ u : Fin κ, hazardSet (Finset.range κ) qN cN u.val = h u := by
    intro u
    unfold hazardSet
    rw [htail_eq u]
    simp only [h, qN, cN, u.isLt, ↓reduceDIte]
  have hres := lemma_S3_set_forward κ (Finset.range κ) (Finset.card_range κ)
    ⟨0, Finset.mem_range.mpr (by omega)⟩ qN cN hnn hsum_eq k.val (Finset.mem_range.mpr k.isLt)
  have hqk : qN k.val = q k := by simp [qN]
  rw [hqk] at hres
  rw [hres]
  unfold pmfFromHazardSet
  have hprod_eq : ∏ u ∈ (Finset.range κ).filter (fun u => u < k.val),
      (1 - hazardSet (Finset.range κ) qN cN u) =
      ∏ u : Fin κ with u.val < k.val, (1 - h u) := by
    symm
    refine Finset.prod_bij (fun (u : Fin κ) _ => u.val) ?_ ?_ ?_ ?_
    · intro u hu
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hu
      exact Finset.mem_filter.mpr ⟨Finset.mem_range.mpr u.isLt, hu⟩
    · intro u₁ _ u₂ _ heq; exact Fin.ext heq
    · intro u hu
      have ⟨hu1, hu2⟩ := Finset.mem_filter.mp hu
      exact ⟨⟨u, Finset.mem_range.mp hu1⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hu2⟩, rfl⟩
    · intro u _
      rw [hhaz_eq u]
  have hex_iff : (∃ j' ∈ Finset.range κ, k.val < j') ↔ k.val + 1 < κ := by
    constructor
    · rintro ⟨j', hj', hlt⟩; have := Finset.mem_range.mp hj'; omega
    · intro hlt; exact ⟨k.val + 1, Finset.mem_range.mpr hlt, by omega⟩
  rw [hprod_eq, hhaz_eq k]
  simp only [hex_iff]

/-- **Lemma S3(2) on `Fin κ`** (`main.tex` L849-850):
Any hazards `h : Fin κ → ℝ` with `h u ∈ [0, 1]` for `u + 1 < κ` define a normalized PMF `q`
with tail sums `S_r = ∏_{u < r} (1 - h_u)` and `q(u) / S_u = h_u` whenever `S_u > 0`. -/
theorem lemma_S3_hazard_converse {κ : ℕ} (hκ : 1 ≤ κ) (h : Fin κ → ℝ)
    (hh : ∀ u : Fin κ, u.val + 1 < κ → 0 ≤ h u ∧ h u ≤ 1) :
    let q : Fin κ → ℝ := fun k =>
      (∏ u : Fin κ with u.val < k.val, (1 - h u)) * (if k.val + 1 < κ then h k else 1)
    let S : Fin κ → ℝ := fun r => ∑ v : Fin κ with r.val ≤ v.val, q v
    (∀ k, 0 ≤ q k) ∧
    (∑ k : Fin κ, q k = 1) ∧
    (∀ r : Fin κ, S r = ∏ u : Fin κ with u.val < r.val, (1 - h u)) ∧
    (∀ u : Fin κ, u.val + 1 < κ → 0 < S u → q u / S u = h u) := by
  intro q S
  let hN : ℕ → ℝ := fun u => if hu : u < κ then h ⟨u, hu⟩ else 0
  have hhN : ∀ u ∈ Finset.range κ, (∃ j' ∈ Finset.range κ, u < j') → 0 ≤ hN u ∧ hN u ≤ 1 := by
    intro u hu ⟨j', hj', hlt⟩
    have hu' := Finset.mem_range.mp hu
    have hj'' := Finset.mem_range.mp hj'
    simp only [hN, hu', ↓reduceDIte]
    exact hh ⟨u, hu'⟩ (by dsimp; omega)
  have ⟨hnn, hsum, htail, hrec⟩ := lemma_S3_set_converse κ (Finset.range κ) (Finset.card_range κ)
    ⟨0, Finset.mem_range.mpr (by omega)⟩ hN hhN
  have hq_eq : ∀ k : Fin κ, pmfFromHazardSet (Finset.range κ) hN k.val = q k := by
    intro k
    unfold pmfFromHazardSet
    simp only [q]
    have hprod_eq : ∏ u ∈ (Finset.range κ).filter (fun u => u < k.val), (1 - hN u) =
        ∏ u : Fin κ with u.val < k.val, (1 - h u) := by
      symm
      refine Finset.prod_bij (fun (u : Fin κ) _ => u.val) ?_ ?_ ?_ ?_
      · intro u hu
        simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hu
        exact Finset.mem_filter.mpr ⟨Finset.mem_range.mpr u.isLt, hu⟩
      · intro u₁ _ u₂ _ heq; exact Fin.ext heq
      · intro u hu
        have ⟨hu1, hu2⟩ := Finset.mem_filter.mp hu
        exact ⟨⟨u, Finset.mem_range.mp hu1⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hu2⟩, rfl⟩
      · intro u _; simp [hN]
    have hex_iff : (∃ j' ∈ Finset.range κ, k.val < j') ↔ k.val + 1 < κ := by
      constructor
      · rintro ⟨j', hj', hlt⟩; have := Finset.mem_range.mp hj'; omega
      · intro hlt; exact ⟨k.val + 1, Finset.mem_range.mpr hlt, by omega⟩
    rw [hprod_eq]
    simp only [hex_iff, hN, k.isLt, ↓reduceDIte]
  have hS_eq : ∀ r : Fin κ, tailSumSet (Finset.range κ) (pmfFromHazardSet (Finset.range κ) hN) r.val = S r := by
    intro r
    unfold tailSumSet
    simp only [S]
    symm
    refine Finset.sum_bij (fun (v : Fin κ) _ => v.val) ?_ ?_ ?_ ?_
    · intro v hv
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hv
      exact Finset.mem_filter.mpr ⟨Finset.mem_range.mpr v.isLt, hv⟩
    · intro v₁ _ v₂ _ heq; exact Fin.ext heq
    · intro v hv
      have ⟨hv1, hv2⟩ := Finset.mem_filter.mp hv
      exact ⟨⟨v, Finset.mem_range.mp hv1⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hv2⟩, rfl⟩
    · intro v _; exact (hq_eq v).symm
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro k; rw [← hq_eq k]; exact hnn k.val (Finset.mem_range.mpr k.isLt)
  · rw [← hsum, ← Fin.sum_univ_eq_sum_range]
    exact Finset.sum_congr rfl (fun k _ => (hq_eq k).symm)
  · intro r
    rw [← hS_eq r, htail r.val (Finset.mem_range.mpr r.isLt)]
    symm
    refine Finset.prod_bij (fun (u : Fin κ) _ => u.val) ?_ ?_ ?_ ?_
    · intro u hu
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hu
      exact Finset.mem_filter.mpr ⟨Finset.mem_range.mpr u.isLt, hu⟩
    · intro u₁ _ u₂ _ heq; exact Fin.ext heq
    · intro u hu
      have ⟨hu1, hu2⟩ := Finset.mem_filter.mp hu
      exact ⟨⟨u, Finset.mem_range.mp hu1⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hu2⟩, rfl⟩
    · intro u _; simp [hN]
  · intro u hu hpos
    rw [← hS_eq u] at hpos
    rw [← hq_eq u, ← hS_eq u]
    have := hrec u.val (Finset.mem_range.mpr u.isLt) ⟨u.val + 1, Finset.mem_range.mpr hu, by omega⟩ hpos
    simpa [hN, u.isLt] using this

/-! ### Theorem S2: Exact Distributional Equivalence -/

/-- All lower-triangular cell coordinates `{(i, j) : 0 ≤ j ≤ i < m}`. -/
def allLowerCells (m : ℕ) : Finset (ℕ × ℕ) :=
  (Finset.range m).biUnion (fun i => (Finset.range (i + 1)).image (fun j => (i, j)))

/-- Finite set `N(F)` of all non-trivial entries of `F : FMatrix r n`. -/
noncomputable def nonTrivialCells {r : Regime} {n : ℕ} (F : FMatrix r n) : Finset (ℕ × ℕ) :=
  (allLowerCells (size r n)).filter (fun p => IsNonTrivial F p.1 p.2)

/-- Finite set `N_{off, i}(F)` of off-diagonal non-trivial columns in row `i`. -/
noncomputable def nonTrivialOffCols {r : Regime} {n : ℕ} (F : FMatrix r n) (i : ℕ) : Finset ℕ :=
  (Finset.range i).filter (fun j => IsNonTrivialOff F i j)

/-- Per-cell probability factor `P(F_{i,j} | F_{<(i,j)})`:
`p F i j` if `F_{i,j} = L_F(i,j)` and `1 - p F i j` otherwise (`main.tex` L873). -/
noncomputable def cellProb {r : Regime} {n : ℕ} (p : FMatrix r n → ℕ → ℕ → ℝ)
    (F : FMatrix r n) (i j : ℕ) : ℝ :=
  if j < i then
    if (F.val i j : ℤ) = L_off F.val i j then p F i j else 1 - p F i j
  else
    if (F.val i i : ℤ) = L_diag F.val i then p F i i else 1 - p F i i

/-- Cell-level joint probability `∏_{(i, j) ∈ N(F)} P(F_{i, j} | F_{<(i, j)})`. -/
noncomputable def cellModelProb {r : Regime} {n : ℕ} (p : FMatrix r n → ℕ → ℕ → ℝ)
    (F : FMatrix r n) : ℝ :=
  ∏ c ∈ nonTrivialCells F, cellProb p F c.1 c.2

/-- Event-level joint probability `∏_{i=1}^{m-1} q(a_i | s_{<i}) * r(e_i | s_{<i}, a_i)`. -/
noncomputable def eventModelProb {r : Regime} {n : ℕ}
    (q : ℕ → (ℕ → ℕ) → (ℕ → ℤ) → ℕ → ℝ)
    (r_ev : ℕ → (ℕ → ℕ) → (ℕ → ℤ) → ℤ → ℝ)
    (s : EventSeq r n) : ℝ :=
  ∏ i ∈ Finset.Ico 1 (size r n), q i s.a s.e (s.a i) * r_ev i s.a s.e (s.e i)

lemma row_zero_trivial {r : Regime} {n : ℕ} (hn : 2 ≤ n) (F : FMatrix r n) :
    ¬ IsNonTrivial F 0 0 := by
  rintro ⟨_, _, F', _, hne⟩
  exact hne (F'.val_zero_zero hn ▸ F.val_zero_zero hn ▸ rfl)

/-- Row-by-row factorization of `cellModelProb p F` into off-diagonal and diagonal parts. -/
lemma cellModelProb_eq_prod_rows {r : Regime} {n : ℕ} (hn : 2 ≤ n)
    (p : FMatrix r n → ℕ → ℕ → ℝ) (F : FMatrix r n) :
    cellModelProb p F =
      ∏ i ∈ Finset.Ico 1 (size r n),
        (∏ j ∈ nonTrivialOffCols F i, cellProb p F i j) *
        (if IsNonTrivial F i i then cellProb p F i i else 1) := by
  unfold cellModelProb
  let rowSet : ℕ → Finset (ℕ × ℕ) := fun i =>
    ((nonTrivialOffCols F i).image (fun j => (i, j))) ∪
      (if IsNonTrivial F i i then {(i, i)} else ∅)
  have hpart : nonTrivialCells F = (Finset.Ico 1 (size r n)).biUnion rowSet := by
    ext ⟨i, j⟩
    simp only [nonTrivialCells, allLowerCells, rowSet, Finset.mem_filter, Finset.mem_biUnion,
      Finset.mem_range, Finset.mem_image, Finset.mem_Ico, Finset.mem_union]
    constructor
    · rintro ⟨⟨i', hi', j', hj', heq⟩, hnt⟩
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj heq
      have hi1 : 1 ≤ i' := by
        by_contra h0
        have hi0 : i' = 0 := by omega
        have hj0 : j' = 0 := by omega
        subst hi0; subst hj0
        exact row_zero_trivial hn F hnt
      refine ⟨i', ⟨hi1, hi'⟩, ?_⟩
      by_cases hji : j' < i'
      · left
        refine ⟨j', ?_, rfl⟩
        exact Finset.mem_filter.mpr ⟨Finset.mem_range.mpr hji, hji, hnt⟩
      · right
        have hjeq : j' = i' := by omega
        subst hjeq
        rw [ite_eq_left_iff.mpr (fun h => absurd hnt h)]
        simp
    · rintro ⟨i', ⟨hi'1, hi'2⟩, hmem⟩
      rcases hmem with ⟨j', hj', heq⟩ | hdiag
      · obtain ⟨rfl, rfl⟩ := Prod.mk.inj heq
        have ⟨hj_r, hji, hnt⟩ := Finset.mem_filter.mp hj'
        exact ⟨⟨i', hi'2, j', by omega, rfl⟩, hnt⟩
      · by_cases hnt : IsNonTrivial F i' i'
        · rw [ite_eq_left_iff.mpr (fun h => absurd hnt h), Finset.mem_singleton] at hdiag
          obtain ⟨rfl, rfl⟩ := Prod.mk.inj hdiag
          exact ⟨⟨_, hi'2, _, by omega, rfl⟩, hnt⟩
        · rw [ite_eq_right_iff.mpr (fun h => absurd h hnt)] at hdiag
          simp at hdiag
  have hdisj : Set.PairwiseDisjoint (Finset.Ico 1 (size r n) : Set ℕ) rowSet := by
    intro i₁ _ i₂ _ hne
    change Disjoint (rowSet i₁) (rowSet i₂)
    rw [Finset.disjoint_left]
    intro ⟨a, b⟩ h1 h2
    have ha1 : a = i₁ := by
      simp only [rowSet, Finset.mem_union, Finset.mem_image] at h1
      rcases h1 with ⟨_, _, heq⟩ | hdiag
      · exact (Prod.mk.inj heq).1.symm
      · split_ifs at hdiag
        · exact (Prod.mk.inj (Finset.mem_singleton.mp hdiag)).1
        · simp at hdiag
    have ha2 : a = i₂ := by
      simp only [rowSet, Finset.mem_union, Finset.mem_image] at h2
      rcases h2 with ⟨_, _, heq⟩ | hdiag
      · exact (Prod.mk.inj heq).1.symm
      · split_ifs at hdiag
        · exact (Prod.mk.inj (Finset.mem_singleton.mp hdiag)).1
        · simp at hdiag
    exact hne (ha1.symm.trans ha2)
  rw [hpart, Finset.prod_biUnion hdisj]
  refine Finset.prod_congr rfl ?_
  intro i _
  have hdisj_row : Disjoint ((nonTrivialOffCols F i).image (fun j => (i, j)))
      (if IsNonTrivial F i i then {(i, i)} else ∅) := by
    rw [Finset.disjoint_left]
    intro ⟨a, b⟩ h1 h2
    rcases Finset.mem_image.mp h1 with ⟨j, hj, heq⟩
    injection heq with ha hb
    subst ha; subst hb
    have hji : j < i := Finset.mem_range.mp (Finset.mem_filter.mp hj).1
    split_ifs at h2 with hnt
    · have := Finset.mem_singleton.mp h2
      injection this with _ hj_eq
      omega
    · simp at h2
  simp only [rowSet]
  rw [Finset.prod_union hdisj_row]
  congr 1
  · rw [Finset.prod_image (fun x _ y _ h => (Prod.mk.inj h).2)]
  · split_ifs <;> simp

/-- Off-diagonal row product equals `pmfFromHazardSet` evaluated at `a_i`. -/
lemma off_row_prod_eq_pmfFromHazard {r : Regime} {n : ℕ} (hn : 2 ≤ n)
    (p : FMatrix r n → ℕ → ℕ → ℝ) (F : FMatrix r n) {i : ℕ} (hi1 : 1 ≤ i) (hi2 : i < size r n) :
    ∏ j ∈ nonTrivialOffCols F i, cellProb p F i j =
      pmfFromHazardSet (activeParents (Phi hn F).a (Phi hn F).e i) (fun j => p F i j)
        ((Phi hn F).a i) := by
  set s := Phi hn F
  set A := activeParents s.a s.e i
  have ha_mem : s.a i ∈ A := mem_activeParents.mpr (s.valid_a i hi1 hi2)
  have hcols : nonTrivialOffCols F i =
      A.filter (fun j => j ≤ s.a i ∧ ∃ j' ∈ A, j < j') := by
    ext j
    simp only [nonTrivialOffCols, Finset.mem_filter, Finset.mem_range]
    constructor
    · rintro ⟨hj, hnt⟩
      have hchar := (lemma_S2_nontrivial_off hn F hi1 hi2 hj).mp hnt
      exact ⟨hchar.1, hchar.2.1, hchar.2.2⟩
    · rintro ⟨hjA, hjle, hex⟩
      have hjlt : j < i := (mem_activeParents.mp hjA).1
      exact ⟨hjlt, (lemma_S2_nontrivial_off hn F hi1 hi2 hjlt).mpr ⟨hjA, hjle, hex⟩⟩
  rw [hcols]
  unfold pmfFromHazardSet
  by_cases hex : ∃ j' ∈ A, s.a i < j'
  · -- s.a i < max A: non-trivial columns are insert (s.a i) (A.filter (< s.a i))
    rw [ite_eq_left_iff.mpr (fun h => absurd hex h)]
    have hset : A.filter (fun j => j ≤ s.a i ∧ ∃ j' ∈ A, j < j') =
        insert (s.a i) (A.filter (fun j => j < s.a i)) := by
      ext j
      simp only [Finset.mem_filter, Finset.mem_insert]
      constructor
      · rintro ⟨hjA, hjle, _⟩
        by_cases hjeq : j = s.a i
        · exact Or.inl hjeq
        · exact Or.inr ⟨hjA, by omega⟩
      · rintro (rfl | ⟨hjA, hjlt⟩)
        · exact ⟨ha_mem, le_rfl, hex⟩
        · exact ⟨hjA, le_of_lt hjlt, s.a i, ha_mem, hjlt⟩
    have ha_not : s.a i ∉ A.filter (fun j => j < s.a i) := by simp
    rw [hset, Finset.prod_insert ha_not, mul_comm]
    have ha_lt : s.a i < i := (mem_activeParents.mp ha_mem).1
    have ha_nt : IsNonTrivialOff F i (s.a i) :=
      (lemma_S2_nontrivial_off hn F hi1 hi2 ha_lt).mpr ⟨ha_mem, le_rfl, hex⟩
    have ha_L := (lemma_S2_off_bounds hn F hi1 hi2 ha_lt ha_nt).2.2.2.mpr rfl
    have hcell_a : cellProb p F i (s.a i) = p F i (s.a i) := by
      unfold cellProb
      rw [ite_eq_left_iff.mpr (fun h => absurd ha_lt h),
        ite_eq_left_iff.mpr (fun h => absurd ha_L h)]
    rw [hcell_a]
    congr 1
    refine Finset.prod_congr rfl ?_
    intro u hu
    have ⟨huA, hult⟩ := Finset.mem_filter.mp hu
    have hu_lt : u < i := (mem_activeParents.mp huA).1
    have hu_nt : IsNonTrivialOff F i u :=
      (lemma_S2_nontrivial_off hn F hi1 hi2 hu_lt).mpr ⟨huA, le_of_lt hult, s.a i, ha_mem, hult⟩
    have hu_notL : (F.val i u : ℤ) ≠ L_off F.val i u := by
      intro hL
      have h := (lemma_S2_off_bounds hn F hi1 hi2 hu_lt hu_nt).2.2.2.mp hL
      change u = s.a i at h
      omega
    unfold cellProb
    rw [ite_eq_left_iff.mpr (fun h => absurd hu_lt h),
      ite_eq_right_iff.mpr (fun h => absurd h hu_notL)]
  · -- s.a i = max A: non-trivial columns are exactly A.filter (< s.a i)
    rw [ite_eq_right_iff.mpr (fun h => absurd h hex), mul_one]
    have hset : A.filter (fun j => j ≤ s.a i ∧ ∃ j' ∈ A, j < j') =
        A.filter (fun j => j < s.a i) := by
      ext j
      simp only [Finset.mem_filter]
      constructor
      · rintro ⟨hjA, hjle, hex'⟩
        refine ⟨hjA, ?_⟩
        by_contra hge
        have hjeq : j = s.a i := by omega
        subst hjeq
        exact hex hex'
      · rintro ⟨hjA, hjlt⟩
        exact ⟨hjA, le_of_lt hjlt, s.a i, ha_mem, hjlt⟩
    rw [hset]
    refine Finset.prod_congr rfl ?_
    intro u hu
    have ⟨huA, hult⟩ := Finset.mem_filter.mp hu
    have hu_lt : u < i := (mem_activeParents.mp huA).1
    have hu_nt : IsNonTrivialOff F i u :=
      (lemma_S2_nontrivial_off hn F hi1 hi2 hu_lt).mpr ⟨huA, le_of_lt hult, s.a i, ha_mem, hult⟩
    have hu_notL : (F.val i u : ℤ) ≠ L_off F.val i u := by
      intro hL
      have h := (lemma_S2_off_bounds hn F hi1 hi2 hu_lt hu_nt).2.2.2.mp hL
      change u = s.a i at h
      omega
    unfold cellProb
    rw [ite_eq_left_iff.mpr (fun h => absurd hu_lt h),
      ite_eq_right_iff.mpr (fun h => absurd h hu_notL)]

/-- Cell-level lower-value probabilities `p_{i, j}` induced by an event-level model `(q, r_ev)`
via discrete hazard telescoping (`main.tex` Eq. `eq:main_hazard`, L864-866), with arbitrary
zero-tail convention `c`. -/
noncomputable def cellProbsFromEvent {r : Regime} {n : ℕ} (hn : 2 ≤ n)
    (q : ℕ → (ℕ → ℕ) → (ℕ → ℤ) → ℕ → ℝ)
    (r_ev : ℕ → (ℕ → ℕ) → (ℕ → ℤ) → ℤ → ℝ)
    (c : FMatrix r n → ℕ → ℕ → ℝ)
    (F : FMatrix r n) (i j : ℕ) : ℝ :=
  let s := Phi hn F
  if j < i then
    hazardSet (activeParents s.a s.e i) (q i s.a s.e) (c F i) j
  else
    r_ev i s.a s.e (-1)

/-- **Theorem S2 (forward direction: event-level → cell-level)** (`main.tex` Eq. `eq:supp_product`):
For any event-level factorization `(q, r_ev)` (where `q` is a PMF on `A_i` and `r_ev` is a PMF on
admissible diagonal increments) and arbitrary zero-tail convention `c`, the induced cell-level
probabilities `p = cellProbsFromEvent hn q r_ev c` satisfy
`cellModelProb p F = eventModelProb q r_ev (Phi hn F)` for every `F : FMatrix r n`. -/
theorem thm_S2_event_to_cell {r : Regime} {n : ℕ} (hn : 2 ≤ n)
    (q : ℕ → (ℕ → ℕ) → (ℕ → ℤ) → ℕ → ℝ)
    (r_ev : ℕ → (ℕ → ℕ) → (ℕ → ℤ) → ℤ → ℝ)
    (c : FMatrix r n → ℕ → ℕ → ℝ)
    (hq_nn : ∀ (s : EventSeq r n) i, 1 ≤ i → i < size r n →
      ∀ j ∈ activeParents s.a s.e i, 0 ≤ q i s.a s.e j)
    (hq_sum : ∀ (s : EventSeq r n) i, 1 ≤ i → i < size r n →
      ∑ j ∈ activeParents s.a s.e i, q i s.a s.e j = 1)
    (hr_sum : ∀ (s : EventSeq r n) i, 1 ≤ i → i < size r n →
      AdmissibleDiag r (size r n) i (totalLineages s.e (i - 1)) (-1) →
      AdmissibleDiag r (size r n) i (totalLineages s.e (i - 1)) 1 →
      r_ev i s.a s.e (-1) + r_ev i s.a s.e 1 = 1)
    (hr_forced : ∀ (s : EventSeq r n) i, 1 ≤ i → i < size r n →
      ¬(AdmissibleDiag r (size r n) i (totalLineages s.e (i - 1)) (-1) ∧
        AdmissibleDiag r (size r n) i (totalLineages s.e (i - 1)) 1) →
      r_ev i s.a s.e (s.e i) = 1) :
    ∀ F : FMatrix r n,
      cellModelProb (cellProbsFromEvent hn q r_ev c) F = eventModelProb q r_ev (Phi hn F) := by
  intro F
  set s := Phi hn F
  rw [cellModelProb_eq_prod_rows hn]
  unfold eventModelProb
  refine Finset.prod_congr rfl ?_
  intro i hi
  have ⟨hi1, hi2⟩ := Finset.mem_Ico.mp hi
  congr 1
  · -- Off-diagonal factor equals q i s.a s.e (s.a i)
    rw [off_row_prod_eq_pmfFromHazard hn _ F hi1 hi2]
    have hpmf_congr :
        pmfFromHazardSet (activeParents s.a s.e i) (fun j => cellProbsFromEvent hn q r_ev c F i j)
          (s.a i) =
        pmfFromHazardSet (activeParents s.a s.e i)
          (hazardSet (activeParents s.a s.e i) (q i s.a s.e) (c F i)) (s.a i) := by
      unfold pmfFromHazardSet
      congr 1
      · refine Finset.prod_congr rfl ?_
        intro u hu
        have hu_lt : u < i := (mem_activeParents.mp (Finset.mem_filter.mp hu).1).1
        simp [cellProbsFromEvent, hu_lt, s]
      · split_ifs
        · have ha_lt : s.a i < i := (s.valid_a i hi1 hi2).1
          simp [cellProbsFromEvent, ha_lt, s]
        · rfl
    rw [hpmf_congr]
    exact (lemma_S3_set_forward (activeParents s.a s.e i).card (activeParents s.a s.e i) rfl
      (s.activeParents_nonempty hi1 hi2) (q i s.a s.e) (c F i)
      (hq_nn s i hi1 hi2) (hq_sum s i hi1 hi2) (s.a i)
      (mem_activeParents.mpr (s.valid_a i hi1 hi2))).symm
  · -- Diagonal factor equals r_ev i s.a s.e (s.e i)
    have hN_eq : totalLineages s.e (i - 1) = (F.val (i - 1) (i - 1) : ℤ) :=
      F.totalLineages_eq_diag hn (by omega)
    have hnt_iff := lemma_S2_nontrivial_diag_iff_two_admissible hn F hi1 hi2
    by_cases hnt : IsNonTrivial F i i
    · rw [ite_eq_left_iff.mpr (fun h => absurd hnt h)]
      have ⟨hadm_neg, hadm_pos⟩ := hnt_iff.mp hnt
      rw [← hN_eq] at hadm_neg hadm_pos
      have hsum1 := hr_sum s i hi1 hi2 hadm_neg hadm_pos
      unfold cellProb
      rw [ite_eq_right_iff.mpr (fun h => by omega)]
      simp only [cellProbsFromEvent, lt_irrefl, ↓reduceIte]
      have hL_iff : (F.val i i : ℤ) = L_diag F.val i ↔ s.e i = -1 := by
        unfold L_diag
        have hi_eq : ((i : ℤ) - 1) = ((i - 1 : ℕ) : ℤ) := by omega
        rw [hi_eq, getF_nat]
        have hs_e : s.e i = (F.val i i : ℤ) - (F.val (i - 1) (i - 1) : ℤ) := by
          simp [s, Phi, FMatrix.diagStep, hi1, hi2]
        rw [hs_e]; omega
      rcases s.e_eq_pm_one hi1 hi2 with hm1 | hp1
      · have hL : (F.val i i : ℤ) = L_diag F.val i := hL_iff.mpr hm1
        rw [ite_eq_left_iff.mpr (fun h => absurd hL h), hm1]
      · have hnotL : (F.val i i : ℤ) ≠ L_diag F.val i := by
          intro hL; have := hL_iff.mp hL; omega
        rw [ite_eq_right_iff.mpr (fun h => absurd h hnotL), hp1]
        linarith
    · rw [ite_eq_right_iff.mpr (fun h => absurd h hnt)]
      have hnot_two : ¬(AdmissibleDiag r (size r n) i (totalLineages s.e (i - 1)) (-1) ∧
          AdmissibleDiag r (size r n) i (totalLineages s.e (i - 1)) 1) := by
        rw [hN_eq]; exact fun h => hnt (hnt_iff.mpr h)
      exact (hr_forced s i hi1 hi2 hnot_two).symm

/-! ### Theorem S2 (Arbitrary Distribution `P` on `F_n` Admits Both Factorizations) -/

/-- Prefix marginal probability `P(s_{<i})` of a distribution `P` on `FMatrix r n`. -/
noncomputable def prefixProb {r : Regime} {n : ℕ} (hn : 2 ≤ n) (P : FMatrix r n → ℝ)
    (i : ℕ) (a : ℕ → ℕ) (e : ℕ → ℤ) : ℝ :=
  ∑ F' : FMatrix r n with
    (∀ u, 1 ≤ u → u < i → (Phi hn F').a u = a u ∧ (Phi hn F').e u = e u), P F'

/-- Prefix + parent marginal probability `P(s_{<i}, a_i = j)`. -/
noncomputable def parentProb {r : Regime} {n : ℕ} (hn : 2 ≤ n) (P : FMatrix r n → ℝ)
    (i : ℕ) (a : ℕ → ℕ) (e : ℕ → ℤ) (j : ℕ) : ℝ :=
  ∑ F' : FMatrix r n with
    ((∀ u, 1 ≤ u → u < i → (Phi hn F').a u = a u ∧ (Phi hn F').e u = e u) ∧
      (Phi hn F').a i = j), P F'

/-- Prefix + full step `i` marginal probability `P(s_{<i}, a_i = j, e_i = e')`. -/
noncomputable def stepProb {r : Regime} {n : ℕ} (hn : 2 ≤ n) (P : FMatrix r n → ℝ)
    (i : ℕ) (a : ℕ → ℕ) (e : ℕ → ℤ) (j : ℕ) (e' : ℤ) : ℝ :=
  ∑ F' : FMatrix r n with
    ((∀ u, 1 ≤ u → u < i → (Phi hn F').a u = a u ∧ (Phi hn F').e u = e u) ∧
      (Phi hn F').a i = j ∧ (Phi hn F').e i = e'), P F'

/-- Canonical conditional parent distribution `q_P(a_i = j | s_{<i})` with neutral fallback on
zero-probability prefixes. -/
noncomputable def condQ {r : Regime} {n : ℕ} (hn : 2 ≤ n) (P : FMatrix r n → ℝ)
    (i : ℕ) (a : ℕ → ℕ) (e : ℕ → ℤ) (j : ℕ) : ℝ :=
  if 0 < prefixProb hn P i a e then
    parentProb hn P i a e j / prefixProb hn P i a e
  else
    (openLineages a e (i - 1) j : ℝ) / (totalLineages e (i - 1) : ℝ)

/-- Canonical conditional diagonal distribution `r_P(e_i = e' | s_{<i}, a_i)` with admissible
fallback on zero-probability prefixes. -/
noncomputable def condR {r : Regime} {n : ℕ} (hn : 2 ≤ n) (P : FMatrix r n → ℝ)
    (i : ℕ) (a : ℕ → ℕ) (e : ℕ → ℤ) (e' : ℤ) : ℝ :=
  if 0 < parentProb hn P i a e (a i) then
    stepProb hn P i a e (a i) e' / parentProb hn P i a e (a i)
  else
    if AdmissibleDiag r (size r n) i (totalLineages e (i - 1)) (-1) ∧
       AdmissibleDiag r (size r n) i (totalLineages e (i - 1)) 1 then
      1 / 2
    else
      if AdmissibleDiag r (size r n) i (totalLineages e (i - 1)) e' then 1 else 0

lemma sum_parentProb_eq_prefixProb {r : Regime} {n : ℕ} (hn : 2 ≤ n)
    (P : FMatrix r n → ℝ) (s : EventSeq r n) {i : ℕ} (hi1 : 1 ≤ i) (hi2 : i < size r n) :
    ∑ j ∈ activeParents s.a s.e i, parentProb hn P i s.a s.e j =
      prefixProb hn P i s.a s.e := by
  unfold parentProb prefixProb
  rw [← Finset.sum_biUnion]
  · congr 1
    ext F'
    simp only [Finset.mem_biUnion, Finset.mem_filter, Finset.mem_univ, true_and]
    constructor
    · rintro ⟨j, _, hpref, _⟩; exact hpref
    · intro hpref
      refine ⟨(Phi hn F').a i, ?_, hpref, rfl⟩
      have hA : activeParents (Phi hn F').a (Phi hn F').e i = activeParents s.a s.e i := by
        ext u
        simp only [mem_activeParents]
        rw [openLineages_prefix_eq
          (fun k hk1 hk2 => (hpref k hk1 (by omega)).1)
          (fun k hk1 hk2 => (hpref k hk1 (by omega)).2) u]
      rw [← hA]
      exact mem_activeParents.mpr ((Phi hn F').valid_a i hi1 hi2)
  · intro j₁ _ j₂ _ hne
    change Disjoint _ _
    rw [Finset.disjoint_left]
    intro F' h1 h2
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at h1 h2
    exact hne (h1.2.symm.trans h2.2)

lemma stepProb_eq_next_prefixProb {r : Regime} {n : ℕ} (hn : 2 ≤ n)
    (P : FMatrix r n → ℝ) (s : EventSeq r n) {i : ℕ} (hi1 : 1 ≤ i) :
    stepProb hn P i s.a s.e (s.a i) (s.e i) = prefixProb hn P (i + 1) s.a s.e := by
  unfold stepProb prefixProb
  congr 1
  ext F'
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  constructor
  · rintro ⟨hpref, ha, he⟩ u hu1 hu2
    by_cases hui : u = i
    · subst hui; exact ⟨ha, he⟩
    · exact hpref u hu1 (by omega)
  · intro hpref
    exact ⟨fun u hu1 hu2 => hpref u hu1 (by omega), (hpref i hi1 (by omega)).1,
      (hpref i hi1 (by omega)).2⟩

/-- **Theorem S2 (exact factorization of any distribution `P` on `F_n`)** (`main.tex` L860-873):
Every probability distribution `P` on `FMatrix r n` (`0 ≤ P F`, `∑ F, P F = 1`) admits the
event-level factorization `(condQ hn P, condR hn P)` AND the hazard-telescoped cell-level
factorization `cellProbsFromEvent hn (condQ hn P) (condR hn P) c` (for any zero-tail convention
`c`), satisfying
`cellModelProb p_P F = eventModelProb (condQ hn P) (condR hn P) (Phi hn F) = P F`
for every `F : FMatrix r n`. -/
theorem thm_S2_any_dist_factorizes {r : Regime} {n : ℕ} (hn : 2 ≤ n)
    (P : FMatrix r n → ℝ) (hP_nn : ∀ F, 0 ≤ P F) (hP_sum : ∑ F : FMatrix r n, P F = 1)
    (c : FMatrix r n → ℕ → ℕ → ℝ) :
    let q := condQ hn P
    let r_ev := condR hn P
    let p := cellProbsFromEvent hn q r_ev c
    ∀ F : FMatrix r n,
      cellModelProb p F = eventModelProb q r_ev (Phi hn F) ∧
      eventModelProb q r_ev (Phi hn F) = P F := by
  intro q r_ev p
  have hq_nn : ∀ (s : EventSeq r n) i, 1 ≤ i → i < size r n →
      ∀ j ∈ activeParents s.a s.e i, 0 ≤ q i s.a s.e j := by
    intro s i hi1 hi2 j hj
    simp only [q, condQ]
    split_ifs with hp
    · exact div_nonneg (Finset.sum_nonneg (fun F' _ => hP_nn F')) (le_of_lt hp)
    · exact qNeut_nonneg s hi1 hi2
  have hq_sum : ∀ (s : EventSeq r n) i, 1 ≤ i → i < size r n →
      ∑ j ∈ activeParents s.a s.e i, q i s.a s.e j = 1 := by
    intro s i hi1 hi2
    simp only [q, condQ]
    by_cases hp : 0 < prefixProb hn P i s.a s.e
    · simp only [hp, ↓reduceIte, ← Finset.sum_div, sum_parentProb_eq_prefixProb hn P s hi1 hi2]
      exact div_self (ne_of_gt hp)
    · simp only [hp, ↓reduceIte]
      exact qNeut_sum_one s hi1 hi2
  have hr_sum : ∀ (s : EventSeq r n) i, 1 ≤ i → i < size r n →
      AdmissibleDiag r (size r n) i (totalLineages s.e (i - 1)) (-1) →
      AdmissibleDiag r (size r n) i (totalLineages s.e (i - 1)) 1 →
      r_ev i s.a s.e (-1) + r_ev i s.a s.e 1 = 1 := by
    intro s i hi1 hi2 hneg hpos
    simp only [r_ev, condR]
    by_cases hp : 0 < parentProb hn P i s.a s.e (s.a i)
    · simp only [hp, ↓reduceIte, ← add_div]
      have hadd : stepProb hn P i s.a s.e (s.a i) (-1) + stepProb hn P i s.a s.e (s.a i) 1 =
          parentProb hn P i s.a s.e (s.a i) := by
        unfold stepProb parentProb
        rw [← Finset.sum_union]
        · congr 1
          ext F'
          simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and]
          constructor
          · rintro (⟨h1, h2, _⟩ | ⟨h1, h2, _⟩) <;> exact ⟨h1, h2⟩
          · rintro ⟨h1, h2⟩
            rcases (Phi hn F').e_eq_pm_one hi1 hi2 with hm | hp'
            · exact Or.inl ⟨h1, h2, hm⟩
            · exact Or.inr ⟨h1, h2, hp'⟩
        · rw [Finset.disjoint_left]
          intro F' h1 h2
          simp only [Finset.mem_filter, Finset.mem_univ, true_and] at h1 h2
          omega
      rw [hadd, div_self (ne_of_gt hp)]
    · simp only [hp, hneg, hpos, and_self, ↓reduceIte]
      norm_num
  have hr_forced : ∀ (s : EventSeq r n) i, 1 ≤ i → i < size r n →
      ¬(AdmissibleDiag r (size r n) i (totalLineages s.e (i - 1)) (-1) ∧
        AdmissibleDiag r (size r n) i (totalLineages s.e (i - 1)) 1) →
      r_ev i s.a s.e (s.e i) = 1 := by
    intro s i hi1 hi2 hnot
    simp only [r_ev, condR]
    by_cases hp : 0 < parentProb hn P i s.a s.e (s.a i)
    · simp only [hp, ↓reduceIte]
      have heq_sum : stepProb hn P i s.a s.e (s.a i) (s.e i) =
          parentProb hn P i s.a s.e (s.a i) := by
        unfold stepProb parentProb
        congr 1
        ext F'
        simp only [Finset.mem_filter, Finset.mem_univ, true_and]
        constructor
        · rintro ⟨h1, h2, _⟩; exact ⟨h1, h2⟩
        · rintro ⟨h1, h2⟩
          refine ⟨h1, h2, ?_⟩
          have hN_eq : totalLineages (Phi hn F').e (i - 1) = totalLineages s.e (i - 1) :=
            totalLineages_prefix_eq (fun k hk1 hk2 => (h1 k hk1 (by omega)).2)
          have hv1 := s.valid_e i hi1 hi2
          have hv2 := (Phi hn F').valid_e i hi1 hi2
          rw [hN_eq] at hv2
          rcases s.e_eq_pm_one hi1 hi2 with h1' | h1' <;>
            rcases (Phi hn F').e_eq_pm_one hi1 hi2 with h2' | h2'
          · rw [h1', h2']
          · rw [h1'] at hv1; rw [h2'] at hv2; exact False.elim (hnot ⟨hv1, hv2⟩)
          · rw [h1'] at hv1; rw [h2'] at hv2; exact False.elim (hnot ⟨hv2, hv1⟩)
          · rw [h1', h2']
      rw [heq_sum, div_self (ne_of_gt hp)]
    · simp only [hp, hnot, ↓reduceIte, s.valid_e i hi1 hi2]
  intro F
  refine ⟨thm_S2_event_to_cell hn q r_ev c hq_nn hq_sum hr_sum hr_forced F, ?_⟩
  set s := Phi hn F
  -- Telescoping prefix product: ∏_{i=1}^k q_i * r_i = prefixProb (k + 1)
  have htel : ∀ k, k < size r n →
      ∏ i ∈ Finset.Ico 1 (k + 1), q i s.a s.e (s.a i) * r_ev i s.a s.e (s.e i) =
        prefixProb hn P (k + 1) s.a s.e := by
    intro k
    induction k with
    | zero =>
        intro _
        simp only [zero_add, le_refl, Finset.Ico_eq_empty_of_le, Finset.prod_empty]
        unfold prefixProb
        have hall : (Finset.univ.filter (fun F' : FMatrix r n =>
            ∀ u, 1 ≤ u → u < 1 → (Phi hn F').a u = s.a u ∧ (Phi hn F').e u = s.e u)) =
            Finset.univ := by
          ext F'; simp only [Finset.mem_filter, Finset.mem_univ, true_and, iff_true]
          intro u hu1 hu2; omega
        rw [hall, hP_sum]
    | succ k ih =>
        intro hk
        rw [Finset.prod_Ico_succ_top (by omega : 1 ≤ k + 1), ih (by omega)]
        have hstep_eq := stepProb_eq_next_prefixProb hn P s (i := k + 1) (by omega)
        rw [← hstep_eq]
        have hle_par : parentProb hn P (k + 1) s.a s.e (s.a (k + 1)) ≤
            prefixProb hn P (k + 1) s.a s.e := by
          unfold parentProb prefixProb
          refine Finset.sum_le_sum_of_subset_of_nonneg ?_ (fun F' _ _ => hP_nn F')
          intro F' hF'
          simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hF' ⊢
          exact hF'.1
        have hle_step : stepProb hn P (k + 1) s.a s.e (s.a (k + 1)) (s.e (k + 1)) ≤
            parentProb hn P (k + 1) s.a s.e (s.a (k + 1)) := by
          unfold stepProb parentProb
          refine Finset.sum_le_sum_of_subset_of_nonneg ?_ (fun F' _ _ => hP_nn F')
          intro F' hF'
          simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hF' ⊢
          exact ⟨hF'.1, hF'.2.1⟩
        have hstep_nn : 0 ≤ stepProb hn P (k + 1) s.a s.e (s.a (k + 1)) (s.e (k + 1)) :=
          Finset.sum_nonneg (fun F' _ => hP_nn F')
        have hpar_nn : 0 ≤ parentProb hn P (k + 1) s.a s.e (s.a (k + 1)) :=
          Finset.sum_nonneg (fun F' _ => hP_nn F')
        have hpref_nn : 0 ≤ prefixProb hn P (k + 1) s.a s.e :=
          Finset.sum_nonneg (fun F' _ => hP_nn F')
        by_cases hpref_pos : 0 < prefixProb hn P (k + 1) s.a s.e
        · by_cases hpar_pos : 0 < parentProb hn P (k + 1) s.a s.e (s.a (k + 1))
          · simp only [q, condQ, r_ev, condR, hpref_pos, hpar_pos, ↓reduceIte]
            field_simp
          · have hpar0 : parentProb hn P (k + 1) s.a s.e (s.a (k + 1)) = 0 := by linarith
            have hstep0 : stepProb hn P (k + 1) s.a s.e (s.a (k + 1)) (s.e (k + 1)) = 0 := by
              linarith
            simp only [q, condQ, hpref_pos, ↓reduceIte, hpar0, zero_div, zero_mul, mul_zero, hstep0]
        · have hpref0 : prefixProb hn P (k + 1) s.a s.e = 0 := by linarith
          have hstep0 : stepProb hn P (k + 1) s.a s.e (s.a (k + 1)) (s.e (k + 1)) = 0 := by
            linarith
          rw [hpref0, zero_mul, hstep0]
  have hm := size_pos (r := r) hn
  have hfull := htel (size r n - 1) (by omega)
  rw [show size r n - 1 + 1 = size r n by omega] at hfull
  unfold eventModelProb
  rw [hfull]
  unfold prefixProb
  have hsing : (Finset.univ.filter (fun F' : FMatrix r n =>
      ∀ u, 1 ≤ u → u < size r n → (Phi hn F').a u = s.a u ∧ (Phi hn F').e u = s.e u)) = {F} := by
    ext F'
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton]
    constructor
    · intro h
      have hseq : Phi hn F' = s := by
        ext u hu1 hu2
        · exact (h u hu1 hu2).1
        · exact (h u hu1 hu2).2
      have := congrArg (Psi hn) hseq
      simpa [s, Psi_Phi hn] using this
    · rintro rfl u _ _; exact ⟨rfl, rfl⟩
  rw [hsing, Finset.sum_singleton]

/-! ### Theorem S2 (Converse: Causal Cell-Level Model → Event-Level Factorization) -/

/-- For any valid prefix `(s_{<i})`, pick a canonical valid matrix `F_ref` agreeing on `< i`
with `a_i = max A_i`, so that for every `j < max A_i`, `F_ref` has `F_{i, v} = F_{i-1, v}` for
all `v < j` (matching every `F` with prefix `s_{<i}` and `a_i ≥ j` on `F_{<(i, j)}`). -/
private lemma exists_max_parent_matrix {r : Regime} {n : ℕ} (hn : 2 ≤ n)
    (s : EventSeq r n) {i : ℕ} (hi1 : 1 ≤ i) (hi2 : i < size r n) :
    ∃ Fref : FMatrix r n,
      (∀ u, 1 ≤ u → u < i → (Phi hn Fref).a u = s.a u ∧ (Phi hn Fref).e u = s.e u) ∧
      (Phi hn Fref).a i = (activeParents s.a s.e i).max' (s.activeParents_nonempty hi1 hi2) := by
  set jmax := (activeParents s.a s.e i).max' (s.activeParents_nonempty hi1 hi2)
  have hjmax : jmax ∈ activeParents s.a s.e i := Finset.max'_mem _ _
  obtain ⟨s', hpref, ha⟩ := extend_with_parent hn s hi1 hi2 hjmax
  refine ⟨Psi hn s', ?_, ?_⟩
  · intro u hu1 hu2
    rw [Phi_Psi hn s']
    exact hpref u hu1 hu2
  · rw [Phi_Psi hn s']
    exact ha

/-- **Theorem S2 (converse direction: cell-level → event-level)** (`main.tex` L874, L883):
Any causal cell-level model `p : FMatrix r n → ℕ → ℕ → ℝ` assigning probabilities
`p F i j ∈ [0, 1]` on `N(F)` depending only on `F_{<(i, j)}` induces an event-level
factorization `(q, r_ev)` (where `q` is a normalized PMF on `A_i` depending only on `s_{<i}`,
and `r_ev` is a normalized PMF on admissible diagonal increments depending only on `(s_{<i}, a_i)`)
whose joint probability equals `cellModelProb p F` identically for every `F : FMatrix r n`. -/
theorem thm_S2_cell_to_event {r : Regime} {n : ℕ} (hn : 2 ≤ n)
    (p : FMatrix r n → ℕ → ℕ → ℝ)
    (hp_unit : ∀ (F : FMatrix r n) i j, IsNonTrivial F i j → 0 ≤ p F i j ∧ p F i j ≤ 1)
    (hp_causal : ∀ (F F' : FMatrix r n) i j, AgreesBefore F F' i j → p F i j = p F' i j) :
    ∃ (q : ℕ → (ℕ → ℕ) → (ℕ → ℤ) → ℕ → ℝ)
      (r_ev : ℕ → (ℕ → ℕ) → (ℕ → ℤ) → ℤ → ℝ),
      -- (1) q depends only on s_{<i} and is a normalized PMF on A_i
      (∀ s₁ s₂ : EventSeq r n, ∀ i, 1 ≤ i → i < size r n →
        (∀ u, 1 ≤ u → u < i → s₁.a u = s₂.a u ∧ s₁.e u = s₂.e u) →
        ∀ j, q i s₁.a s₁.e j = q i s₂.a s₂.e j) ∧
      (∀ s : EventSeq r n, ∀ i, 1 ≤ i → i < size r n →
        (∀ j ∈ activeParents s.a s.e i, 0 ≤ q i s.a s.e j) ∧
        ∑ j ∈ activeParents s.a s.e i, q i s.a s.e j = 1) ∧
      -- (2) r_ev depends only on (s_{<i}, a_i) and is a normalized PMF on admissible increments
      (∀ s₁ s₂ : EventSeq r n, ∀ i, 1 ≤ i → i < size r n →
        (∀ u, 1 ≤ u → u < i → s₁.a u = s₂.a u ∧ s₁.e u = s₂.e u) →
        s₁.a i = s₂.a i →
        ∀ e', r_ev i s₁.a s₁.e e' = r_ev i s₂.a s₂.e e') ∧
      (∀ s : EventSeq r n, ∀ i, 1 ≤ i → i < size r n →
        (AdmissibleDiag r (size r n) i (totalLineages s.e (i - 1)) (-1) →
         AdmissibleDiag r (size r n) i (totalLineages s.e (i - 1)) 1 →
         0 ≤ r_ev i s.a s.e (-1) ∧ 0 ≤ r_ev i s.a s.e 1 ∧
         r_ev i s.a s.e (-1) + r_ev i s.a s.e 1 = 1) ∧
        (¬(AdmissibleDiag r (size r n) i (totalLineages s.e (i - 1)) (-1) ∧
           AdmissibleDiag r (size r n) i (totalLineages s.e (i - 1)) 1) →
         r_ev i s.a s.e (s.e i) = 1)) ∧
      -- (3) Exact joint distribution equivalence on every F ∈ F_n
      (∀ F : FMatrix r n, eventModelProb q r_ev (Phi hn F) = cellModelProb p F) := by
  -- Helper: canonical off-diagonal hazard extracted from p using a reference matrix for prefix s_{<i}
  let hasMaxRef (i : ℕ) (a : ℕ → ℕ) (e : ℕ → ℤ) : Prop :=
    ∃ Fref : FMatrix r n,
      (∀ u, 1 ≤ u → u < i → (Phi hn Fref).a u = a u ∧ (Phi hn Fref).e u = e u) ∧
      (∀ j' ∈ activeParents a e i, j' ≤ (Phi hn Fref).a i)
  let h_cell : ℕ → (ℕ → ℕ) → (ℕ → ℤ) → ℕ → ℝ := fun i a e j =>
    if h : hasMaxRef i a e then p (Classical.choose h) i j else 0
  let q : ℕ → (ℕ → ℕ) → (ℕ → ℤ) → ℕ → ℝ := fun i a e j =>
    pmfFromHazardSet (activeParents a e i) (h_cell i a e) j
  let hasDiagRef (i : ℕ) (a : ℕ → ℕ) (e : ℕ → ℤ) : Prop :=
    ∃ Fref : FMatrix r n,
      (∀ u, 1 ≤ u → u < i → (Phi hn Fref).a u = a u ∧ (Phi hn Fref).e u = e u) ∧
      (Phi hn Fref).a i = a i
  let r_ev : ℕ → (ℕ → ℕ) → (ℕ → ℤ) → ℤ → ℝ := fun i a e e' =>
    if AdmissibleDiag r (size r n) i (totalLineages e (i - 1)) (-1) ∧
       AdmissibleDiag r (size r n) i (totalLineages e (i - 1)) 1 then
      let pii := if h : hasDiagRef i a e then p (Classical.choose h) i i else 0
      if e' = -1 then pii else 1 - pii
    else
      if AdmissibleDiag r (size r n) i (totalLineages e (i - 1)) e' then 1 else 0
  -- Key invariance lemma: for any F with s = Phi hn F, on every u ∈ A_i with u ≤ s.a i and
  -- u < max A_i, h_cell i s.a s.e u = p F i u!
  have h_hasMax : ∀ (s : EventSeq r n) i, 1 ≤ i → i < size r n → hasMaxRef i s.a s.e := by
    intro s i hi1 hi2
    obtain ⟨Fref, hpref, ha⟩ := exists_max_parent_matrix hn s hi1 hi2
    exact ⟨Fref, hpref, fun j' hj' => ha ▸ Finset.le_max' _ j' hj'⟩
  have h_cell_eq : ∀ (F : FMatrix r n) i, 1 ≤ i → i < size r n →
      ∀ u ∈ activeParents (Phi hn F).a (Phi hn F).e i,
        u ≤ (Phi hn F).a i → (∃ j' ∈ activeParents (Phi hn F).a (Phi hn F).e i, u < j') →
        h_cell i (Phi hn F).a (Phi hn F).e u = p F i u := by
    intro F i hi1 hi2 u huA hule hex
    have hhas := h_hasMax (Phi hn F) i hi1 hi2
    simp only [h_cell, hhas, ↓reduceDIte]
    have ⟨hpref, hmax⟩ := Classical.choose_spec hhas
    have hu_lt : u < i := (mem_activeParents.mp huA).1
    have hagr : AgreesBefore F (Classical.choose hhas) i u := by
      rw [agreesBefore_off_iff hn F (Classical.choose hhas) hi1 hi2 hu_lt]
      refine ⟨hpref, ?_⟩
      intro v hv
      rcases hex with ⟨j', hj'A, huj'⟩
      have hmax_le : j' ≤ (Phi hn (Classical.choose hhas)).a i := hmax j' hj'A
      constructor <;> (intro; omega)
    exact (hp_causal F (Classical.choose hhas) i u hagr).symm
  have h_cell_prefix : ∀ (s₁ s₂ : EventSeq r n) i, 1 ≤ i → i < size r n →
      (∀ u, 1 ≤ u → u < i → s₁.a u = s₂.a u ∧ s₁.e u = s₂.e u) →
      ∀ u ∈ activeParents s₁.a s₁.e i, (∃ j' ∈ activeParents s₁.a s₁.e i, u < j') →
      h_cell i s₁.a s₁.e u = h_cell i s₂.a s₂.e u := by
    intro s₁ s₂ i hi1 hi2 hpref u huA hex
    have hA_eq : activeParents s₁.a s₁.e i = activeParents s₂.a s₂.e i := by
      ext v; simp only [mem_activeParents]
      rw [openLineages_prefix_eq (fun k hk1 hk2 => (hpref k hk1 (by omega)).1)
        (fun k hk1 hk2 => (hpref k hk1 (by omega)).2) v]
    have hhas1 := h_hasMax s₁ i hi1 hi2
    have hhas2 := h_hasMax s₂ i hi1 hi2
    simp only [h_cell, hhas1, hhas2, ↓reduceDIte]
    set F₁ := Classical.choose hhas1
    set F₂ := Classical.choose hhas2
    have ⟨hp1, hm1⟩ := Classical.choose_spec hhas1
    have ⟨hp2, hm2⟩ := Classical.choose_spec hhas2
    have hu_lt : u < i := (mem_activeParents.mp huA).1
    have hagr : AgreesBefore F₁ F₂ i u := by
      rw [agreesBefore_off_iff hn F₁ F₂ hi1 hi2 hu_lt]
      refine ⟨fun k hk1 hk2 =>
        ⟨(hp2 k hk1 hk2).1.trans ((hpref k hk1 hk2).1.symm.trans (hp1 k hk1 hk2).1.symm),
         (hp2 k hk1 hk2).2.trans ((hpref k hk1 hk2).2.symm.trans (hp1 k hk1 hk2).2.symm)⟩, ?_⟩
      intro v hv
      rcases hex with ⟨j', hj'A, huj'⟩
      have h1 : j' ≤ (Phi hn F₁).a i := hm1 j' hj'A
      have h2 : j' ≤ (Phi hn F₂).a i := hm2 j' (hA_eq ▸ hj'A)
      constructor <;> (intro; omega)
    exact hp_causal F₁ F₂ i u hagr
  have h_cell_unit : ∀ (s : EventSeq r n) i, 1 ≤ i → i < size r n →
      ∀ u ∈ activeParents s.a s.e i, (∃ j' ∈ activeParents s.a s.e i, u < j') →
      0 ≤ h_cell i s.a s.e u ∧ h_cell i s.a s.e u ≤ 1 := by
    intro s i hi1 hi2 u huA hex
    have hhas := h_hasMax s i hi1 hi2
    simp only [h_cell, hhas, ↓reduceDIte]
    set Fref := Classical.choose hhas
    have ⟨hpref, hmax⟩ := Classical.choose_spec hhas
    have hA_eq : activeParents (Phi hn Fref).a (Phi hn Fref).e i = activeParents s.a s.e i := by
      ext v; simp only [mem_activeParents]
      rw [openLineages_prefix_eq (fun k hk1 hk2 => (hpref k hk1 (by omega)).1)
        (fun k hk1 hk2 => (hpref k hk1 (by omega)).2) v]
    have hu_lt : u < i := (mem_activeParents.mp huA).1
    have hnt_off : IsNonTrivialOff Fref i u := by
      refine (lemma_S2_nontrivial_off hn Fref hi1 hi2 hu_lt).mpr ?_
      rw [hA_eq]
      exact ⟨huA, hmax u huA, hex⟩
    exact hp_unit Fref i u hnt_off.2
  have h_hasDiag : ∀ (s : EventSeq r n) i, 1 ≤ i → i < size r n → hasDiagRef i s.a s.e := by
    intro s i _ _
    refine ⟨Psi hn s, fun u _ _ => ?_, ?_⟩
    · rw [Phi_Psi hn s]; exact ⟨rfl, rfl⟩
    · rw [Phi_Psi hn s]
  refine ⟨q, r_ev, ?_, ?_, ?_, ?_, ?_⟩
  · -- (1a) q depends only on s_{<i}
    intro s₁ s₂ i hi1 hi2 hpref j
    have hA_eq : activeParents s₁.a s₁.e i = activeParents s₂.a s₂.e i := by
      ext v; simp only [mem_activeParents]
      rw [openLineages_prefix_eq (fun k hk1 hk2 => (hpref k hk1 (by omega)).1)
        (fun k hk1 hk2 => (hpref k hk1 (by omega)).2) v]
    simp only [q, pmfFromHazardSet]
    rw [← hA_eq]
    congr 1
    · refine Finset.prod_congr rfl ?_
      intro u hu
      have ⟨huA, huj⟩ := Finset.mem_filter.mp hu
      by_cases hjA : j ∈ activeParents s₁.a s₁.e i
      · rw [h_cell_prefix s₁ s₂ i hi1 hi2 hpref u huA ⟨j, hjA, huj⟩]
      · -- Even if j ∉ A_i, if u < j then either ∃ j' ∈ A_i with u < j' or u = max A_i;
        -- wait: q is only evaluated on j ∈ A_i, or for arbitrary j: if u = max A_i,
        -- then F₁ and F₂ agree on (i, u) only if u < max A_i! Wait: let's handle general j!
        by_cases hex : ∃ j' ∈ activeParents s₁.a s₁.e i, u < j'
        · rw [h_cell_prefix s₁ s₂ i hi1 hi2 hpref u huA hex]
        · -- u = max A_i: both F₁ and F₂ have a_i = u = max A_i, so they agree before (i, u)!
          have hhas1 := h_hasMax s₁ i hi1 hi2
          have hhas2 := h_hasMax s₂ i hi1 hi2
          simp only [h_cell, hhas1, hhas2, ↓reduceDIte]
          have ⟨hp1, hm1⟩ := Classical.choose_spec hhas1
          have ⟨hp2, hm2⟩ := Classical.choose_spec hhas2
          have hu_lt : u < i := (mem_activeParents.mp huA).1
          have ha1_eq : (Phi hn (Classical.choose hhas1)).a i = u := by
            have h1 := hm1 u huA
            have hA1 : activeParents (Phi hn (Classical.choose hhas1)).a
                (Phi hn (Classical.choose hhas1)).e i = activeParents s₁.a s₁.e i := by
              have : ∀ (a₁ a₂ : ℕ → ℕ) (e₁ e₂ : ℕ → ℤ),
                  (∀ k, 1 ≤ k → k < i → a₁ k = a₂ k ∧ e₁ k = e₂ k) →
                  activeParents a₁ e₁ i = activeParents a₂ e₂ i := by
                intro a₁ a₂ e₁ e₂ hp
                ext v; simp only [mem_activeParents]
                rw [openLineages_prefix_eq (i := i - 1) (fun k hk1 hk2 => (hp k hk1 (by omega)).1)
                  (fun k hk1 hk2 => (hp k hk1 (by omega)).2) v]
              exact this _ _ _ _ hp1
            have ha1_mem : (Phi hn (Classical.choose hhas1)).a i ∈ activeParents s₁.a s₁.e i := by
              have hm := mem_activeParents.mpr ((Phi hn (Classical.choose hhas1)).valid_a i hi1 hi2)
              rwa [hA1] at hm
            by_contra hne
            exact hex ⟨(Phi hn (Classical.choose hhas1)).a i, ha1_mem, by omega⟩
          have ha2_eq : (Phi hn (Classical.choose hhas2)).a i = u := by
            have h2 := hm2 u (hA_eq ▸ huA)
            have hA2 : activeParents (Phi hn (Classical.choose hhas2)).a
                (Phi hn (Classical.choose hhas2)).e i = activeParents s₂.a s₂.e i := by
              have : ∀ (a₁ a₂ : ℕ → ℕ) (e₁ e₂ : ℕ → ℤ),
                  (∀ k, 1 ≤ k → k < i → a₁ k = a₂ k ∧ e₁ k = e₂ k) →
                  activeParents a₁ e₁ i = activeParents a₂ e₂ i := by
                intro a₁ a₂ e₁ e₂ hp
                ext v; simp only [mem_activeParents]
                rw [openLineages_prefix_eq (i := i - 1) (fun k hk1 hk2 => (hp k hk1 (by omega)).1)
                  (fun k hk1 hk2 => (hp k hk1 (by omega)).2) v]
              exact this _ _ _ _ hp2
            have ha2_mem : (Phi hn (Classical.choose hhas2)).a i ∈ activeParents s₁.a s₁.e i := by
              have hm := mem_activeParents.mpr ((Phi hn (Classical.choose hhas2)).valid_a i hi1 hi2)
              rw [hA2] at hm
              exact hA_eq.symm ▸ hm
            by_contra hne
            exact hex ⟨(Phi hn (Classical.choose hhas2)).a i, ha2_mem, by omega⟩
          have hagr : AgreesBefore (Classical.choose hhas1) (Classical.choose hhas2) i u := by
            rw [agreesBefore_off_iff hn (Classical.choose hhas1) (Classical.choose hhas2) hi1 hi2 hu_lt]
            refine ⟨fun k hk1 hk2 =>
              ⟨(hp2 k hk1 hk2).1.trans ((hpref k hk1 hk2).1.symm.trans (hp1 k hk1 hk2).1.symm),
               (hp2 k hk1 hk2).2.trans ((hpref k hk1 hk2).2.symm.trans (hp1 k hk1 hk2).2.symm)⟩, ?_⟩
            intro v hv; rw [ha1_eq, ha2_eq]
          rw [hp_causal (Classical.choose hhas1) (Classical.choose hhas2) i u hagr]
    · split_ifs with hex
      · by_cases hjA : j ∈ activeParents s₁.a s₁.e i
        · exact h_cell_prefix s₁ s₂ i hi1 hi2 hpref j hjA hex
        · -- j ∉ A_i but ∃ j' ∈ A_i, j < j': still j < i and both F₁, F₂ have a_i ≥ j' > j!
          have hhas1 := h_hasMax s₁ i hi1 hi2
          have hhas2 := h_hasMax s₂ i hi1 hi2
          simp only [h_cell, hhas1, hhas2, ↓reduceDIte]
          set F₁ := Classical.choose hhas1
          set F₂ := Classical.choose hhas2
          have ⟨hp1, hm1⟩ := Classical.choose_spec hhas1
          have ⟨hp2, hm2⟩ := Classical.choose_spec hhas2
          rcases hex with ⟨j', hj'A, hjj'⟩
          have hj_lt : j < i := by have := (mem_activeParents.mp hj'A).1; omega
          have h1 : j' ≤ (Phi hn F₁).a i := hm1 j' hj'A
          have h2 : j' ≤ (Phi hn F₂).a i := hm2 j' (hA_eq ▸ hj'A)
          have hagr : AgreesBefore F₁ F₂ i j := by
            rw [agreesBefore_off_iff hn F₁ F₂ hi1 hi2 hj_lt]
            refine ⟨fun k hk1 hk2 =>
              ⟨(hp2 k hk1 hk2).1.trans ((hpref k hk1 hk2).1.symm.trans (hp1 k hk1 hk2).1.symm),
               (hp2 k hk1 hk2).2.trans ((hpref k hk1 hk2).2.symm.trans (hp1 k hk1 hk2).2.symm)⟩, ?_⟩
            intro v hv; constructor <;> (intro; omega)
          exact hp_causal F₁ F₂ i j hagr
      · rfl
  · -- (1b) q is a normalized PMF on A_i
    intro s i hi1 hi2
    have hconv := lemma_S3_set_converse (activeParents s.a s.e i).card (activeParents s.a s.e i) rfl
      (s.activeParents_nonempty hi1 hi2) (h_cell i s.a s.e) (h_cell_unit s i hi1 hi2)
    exact ⟨hconv.1, hconv.2.1⟩
  · -- (2a) r_ev depends only on (s_{<i}, a_i)
    intro s₁ s₂ i hi1 hi2 hpref ha_eq e'
    have hN_eq : totalLineages s₁.e (i - 1) = totalLineages s₂.e (i - 1) :=
      totalLineages_prefix_eq (fun k hk1 hk2 => (hpref k hk1 (by omega)).2)
    dsimp only [r_ev]
    rw [hN_eq]
    by_cases htwo : AdmissibleDiag r (size r n) i (totalLineages s₂.e (i - 1)) (-1) ∧
        AdmissibleDiag r (size r n) i (totalLineages s₂.e (i - 1)) 1
    · rw [ite_eq_left_iff.mpr (fun h => absurd htwo h),
        ite_eq_left_iff.mpr (fun h => absurd htwo h)]
      have hhas1 := h_hasDiag s₁ i hi1 hi2
      have hhas2 := h_hasDiag s₂ i hi1 hi2
      simp only [hhas1, hhas2, ↓reduceDIte]
      have ⟨hp1, ha1⟩ := Classical.choose_spec hhas1
      have ⟨hp2, ha2⟩ := Classical.choose_spec hhas2
      have hagr : AgreesBefore (Classical.choose hhas1) (Classical.choose hhas2) i i := by
        rw [agreesBefore_diag_iff hn (Classical.choose hhas1) (Classical.choose hhas2) hi1 hi2]
        exact ⟨fun k hk1 hk2 =>
          ⟨(hp2 k hk1 hk2).1.trans ((hpref k hk1 hk2).1.symm.trans (hp1 k hk1 hk2).1.symm),
           (hp2 k hk1 hk2).2.trans ((hpref k hk1 hk2).2.symm.trans (hp1 k hk1 hk2).2.symm)⟩,
          ha2.trans (ha_eq.symm.trans ha1.symm)⟩
      rw [hp_causal (Classical.choose hhas1) (Classical.choose hhas2) i i hagr]
    · rw [ite_eq_right_iff.mpr (fun h => absurd h htwo),
        ite_eq_right_iff.mpr (fun h => absurd h htwo)]
  · -- (2b) r_ev is a normalized PMF on admissible diagonal increments
    intro s i hi1 hi2
    constructor
    · intro hneg hpos
      have hhas := h_hasDiag s i hi1 hi2
      simp only [r_ev, hneg, hpos, and_self, ↓reduceIte, hhas, ↓reduceDIte,
        show (1 : ℤ) ≠ -1 by omega]
      set Fref := Classical.choose hhas
      have ⟨hpref, _⟩ := Classical.choose_spec hhas
      have hN_Fref : (Fref.val (i - 1) (i - 1) : ℤ) = totalLineages s.e (i - 1) := by
        rw [← Fref.totalLineages_eq_diag hn (by omega)]
        exact totalLineages_prefix_eq (fun k hk1 hk2 => (hpref k hk1 (by omega)).2)
      have hnt : IsNonTrivial Fref i i := by
        rw [lemma_S2_nontrivial_diag_iff_two_admissible hn Fref hi1 hi2, hN_Fref]
        exact ⟨hneg, hpos⟩
      have ⟨hge, hle⟩ := hp_unit Fref i i hnt
      exact ⟨hge, by linarith, by ring⟩
    · intro hnot
      simp only [r_ev, hnot, ↓reduceIte, s.valid_e i hi1 hi2]
  · -- (3) Exact joint distribution equivalence on every F ∈ F_n
    intro F
    set s := Phi hn F
    rw [cellModelProb_eq_prod_rows hn]
    unfold eventModelProb
    refine Finset.prod_congr rfl ?_
    intro i hi
    have ⟨hi1, hi2⟩ := Finset.mem_Ico.mp hi
    congr 1
    · -- Off-diagonal factor
      rw [off_row_prod_eq_pmfFromHazard hn p F hi1 hi2]
      simp only [q, pmfFromHazardSet]
      have ha_mem : s.a i ∈ activeParents s.a s.e i := mem_activeParents.mpr (s.valid_a i hi1 hi2)
      congr 1
      · refine Finset.prod_congr rfl ?_
        intro u hu
        have ⟨huA, hult⟩ := Finset.mem_filter.mp hu
        rw [h_cell_eq F i hi1 hi2 u huA (le_of_lt hult) ⟨s.a i, ha_mem, hult⟩]
      · split_ifs with hex
        · exact h_cell_eq F i hi1 hi2 (s.a i) ha_mem le_rfl hex
        · rfl
    · -- Diagonal factor
      have hN_eq : totalLineages s.e (i - 1) = (F.val (i - 1) (i - 1) : ℤ) :=
        F.totalLineages_eq_diag hn (by omega)
      have hnt_iff := lemma_S2_nontrivial_diag_iff_two_admissible hn F hi1 hi2
      by_cases hnt : IsNonTrivial F i i
      · rw [ite_eq_left_iff.mpr (fun h => absurd hnt h)]
        have htwo : AdmissibleDiag r (size r n) i (totalLineages s.e (i - 1)) (-1) ∧
            AdmissibleDiag r (size r n) i (totalLineages s.e (i - 1)) 1 := by
          rw [hN_eq]; exact hnt_iff.mp hnt
        have hhas := h_hasDiag s i hi1 hi2
        have ⟨hpref, ha_eq⟩ := Classical.choose_spec hhas
        have hagr : AgreesBefore F (Classical.choose hhas) i i := by
          rw [agreesBefore_diag_iff hn F (Classical.choose hhas) hi1 hi2]
          exact ⟨hpref, ha_eq⟩
        have hp_eq : p (Classical.choose hhas) i i = p F i i :=
          (hp_causal F (Classical.choose hhas) i i hagr).symm
        dsimp only [r_ev]
        rw [ite_eq_left_iff.mpr (fun h => absurd htwo h)]
        simp only [hhas, ↓reduceDIte]
        rw [hp_eq]
        unfold cellProb
        rw [ite_eq_right_iff.mpr (fun h : i < i => absurd h (lt_irrefl i))]
        have hL_iff : (F.val i i : ℤ) = L_diag F.val i ↔ s.e i = -1 := by
          unfold L_diag
          have hi_eq : ((i : ℤ) - 1) = ((i - 1 : ℕ) : ℤ) := by omega
          rw [hi_eq, getF_nat]
          have hs_e : s.e i = (F.val i i : ℤ) - (F.val (i - 1) (i - 1) : ℤ) := by
            simp [s, Phi, FMatrix.diagStep, hi1, hi2]
          rw [hs_e]; omega
        by_cases hm1 : s.e i = -1
        · rw [ite_eq_left_iff.mpr (fun h => absurd hm1 h),
            ite_eq_left_iff.mpr (fun h => absurd (hL_iff.mpr hm1) h)]
        · rw [ite_eq_right_iff.mpr (fun h => absurd h hm1),
            ite_eq_right_iff.mpr (fun h => absurd (hL_iff.mp h) hm1)]
      · rw [ite_eq_right_iff.mpr (fun h => absurd h hnt)]
        have hnot_two : ¬(AdmissibleDiag r (size r n) i (totalLineages s.e (i - 1)) (-1) ∧
            AdmissibleDiag r (size r n) i (totalLineages s.e (i - 1)) 1) := by
          rw [hN_eq]; exact fun h => hnt (hnt_iff.mpr h)
        simp only [r_ev, hnot_two, ↓reduceIte, s.valid_e i hi1 hi2]

end TimetreeLM
