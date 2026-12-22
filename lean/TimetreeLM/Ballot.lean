import Mathlib.Combinatorics.Enumerative.Catalan.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic

/-!
# Ballot Numbers and Uniform Dyck-Path Transitions (Lemma S1 & Eq. `eq:ballot_ratio`)

This file formalizes Lemma S1 (`lem:supp_ballot`) and Equation `eq:ballot_ratio` of the `TimetreeLM` manuscript:
- Combinatorial definition of `Bal n x y` as the exact number of lattice paths from `(x, y)` to
  `(n - 1, n - 1)` taking unit `+x` and `+y` steps inside the region `{x' ≥ y'}`.
- Recurrence, reflection-difference formula, closed form
  `Bal n x y = ((x - y + 1) / (n - y)) * choose (2 * n - 2 - x - y) (n - 1 - x)`,
  and Catalan specialization `Bal n 1 0 = catalan (n - 1) = choose (2 * n - 2) (n - 1) / n`.
- Exact transition ratio `Bal(x, y + 1) / Bal(x + 1, y)` (and its reciprocal and log-odds),
  both in `(x, y)` coordinates and in `(m, i, N_{i-1})` coordinates.
- Exact telescoping of the ballot diagonal transition probabilities to `1 / C_{n-1}` for every
  valid heterochronous diagonal sequence.
-/

namespace TimetreeLM

/-- Predicate stating that `p : List Bool` is a valid lattice path from `(x, y)` to
`(n - 1, n - 1)` taking unit `+x` (`true`) and `+y` (`false`) steps while staying inside
`{x' ≥ y'}` (and `x' ≤ n - 1`). -/
def IsValidBallotPath (n : ℕ) : ℕ → ℕ → List Bool → Prop
  | x, y, [] => y ≤ x ∧ x = n - 1 ∧ y = n - 1
  | x, y, true :: rest => y ≤ x ∧ x + 1 ≤ n - 1 ∧ IsValidBallotPath n (x + 1) y rest
  | x, y, false :: rest => y ≤ x ∧ x ≤ n - 1 ∧ y + 1 ≤ x ∧ IsValidBallotPath n x (y + 1) rest

/-- Recursive enumeration of all valid ballot paths from `(x, y)` to `(n - 1, n - 1)` with
fuel `k`. -/
def validBallotPathsAux (n : ℕ) : ℕ → ℕ → ℕ → Finset (List Bool)
  | 0, x, y =>
      if y ≤ x ∧ x = n - 1 ∧ y = n - 1 then {[]} else ∅
  | k + 1, x, y =>
      if y ≤ x ∧ x ≤ n - 1 then
        if x = n - 1 ∧ y = n - 1 then {[]}
        else
          (if x + 1 ≤ n - 1 then
            (validBallotPathsAux n k (x + 1) y).image (List.cons true)
           else ∅) ∪
          (if y + 1 ≤ x then
            (validBallotPathsAux n k x (y + 1)).image (List.cons false)
           else ∅)
      else ∅

/-- The finite set of all valid ballot lattice paths from `(x, y)` to `(n - 1, n - 1)`. -/
def validBallotPaths (n x y : ℕ) : Finset (List Bool) :=
  validBallotPathsAux n ((n - 1 - x) + (n - 1 - y)) x y

/-- The ballot number `Bal n x y`: the exact number of valid lattice paths from `(x, y)` to
`(n - 1, n - 1)` inside `{x' ≥ y'}`. -/
def Bal (n x y : ℕ) : ℕ :=
  (validBallotPaths n x y).card

lemma isValidBallotPath_length {n x y : ℕ} {p : List Bool}
    (hp : IsValidBallotPath n x y p) :
    y ≤ x ∧ x ≤ n - 1 ∧ p.length = (n - 1 - x) + (n - 1 - y) := by
  induction p generalizing x y with
  | nil =>
      rcases hp with ⟨h1, rfl, rfl⟩
      simp only [List.length_nil]
      omega
  | cons b rest ih =>
      cases b with
      | true =>
          rcases hp with ⟨h1, h2, hrest⟩
          have ⟨_, _, hlen⟩ := ih hrest
          simp only [List.length_cons]
          omega
      | false =>
          rcases hp with ⟨h1, h2, h3, hrest⟩
          have ⟨_, _, hlen⟩ := ih hrest
          simp only [List.length_cons]
          omega

lemma mem_validBallotPathsAux {n k x y : ℕ} {p : List Bool}
    (hk : (n - 1 - x) + (n - 1 - y) ≤ k) :
    p ∈ validBallotPathsAux n k x y ↔ IsValidBallotPath n x y p := by
  induction k generalizing x y p with
  | zero =>
      simp only [validBallotPathsAux]
      constructor
      · intro h
        split_ifs at h with hc
        · rw [Finset.mem_singleton] at h
          subst h
          exact hc
        · simp at h
      · intro hp
        have ⟨h1, h2, hlen⟩ := isValidBallotPath_length hp
        have hnil : p = [] := List.eq_nil_of_length_eq_zero (by omega)
        subst hnil
        rcases hp with ⟨_, hb, hc⟩
        simp [hb, hc]
  | succ k ih =>
      simp only [validBallotPathsAux]
      by_cases h : y ≤ x ∧ x ≤ n - 1
      · rw [if_pos h]
        by_cases hdone : x = n - 1 ∧ y = n - 1
        · rw [if_pos hdone]
          rcases hdone with ⟨rfl, rfl⟩
          constructor
          · intro hm
            rw [Finset.mem_singleton] at hm
            subst hm
            exact ⟨h.1, rfl, rfl⟩
          · intro hp
            have ⟨_, _, hlen⟩ := isValidBallotPath_length hp
            have hnil : p = [] := List.eq_nil_of_length_eq_zero (by omega)
            subst hnil
            simp
        · rw [if_neg hdone]
          constructor
          · intro hm
            rw [Finset.mem_union] at hm
            rcases hm with hm | hm
            · by_cases hx : x + 1 ≤ n - 1
              · rw [if_pos hx, Finset.mem_image] at hm
                rcases hm with ⟨rest, hrest, rfl⟩
                exact ⟨h.1, hx, (ih (by omega)).mp hrest⟩
              · rw [if_neg hx] at hm; simp at hm
            · by_cases hy : y + 1 ≤ x
              · rw [if_pos hy, Finset.mem_image] at hm
                rcases hm with ⟨rest, hrest, rfl⟩
                exact ⟨h.1, h.2, hy, (ih (by omega)).mp hrest⟩
              · rw [if_neg hy] at hm; simp at hm
          · intro hp
            cases p with
            | nil =>
                rcases hp with ⟨_, hx, hy⟩
                exact False.elim (hdone ⟨hx, hy⟩)
            | cons b rest =>
                rw [Finset.mem_union]
                cases b with
                | true =>
                    left
                    rcases hp with ⟨_, hx, hrest⟩
                    rw [if_pos hx, Finset.mem_image]
                    exact ⟨rest, (ih (by omega)).mpr hrest, rfl⟩
                | false =>
                    right
                    rcases hp with ⟨_, _, hy, hrest⟩
                    rw [if_pos hy, Finset.mem_image]
                    exact ⟨rest, (ih (by omega)).mpr hrest, rfl⟩
      · rw [if_neg h]
        constructor
        · intro hm; simp at hm
        · intro hp
          have ⟨h1, h2, _⟩ := isValidBallotPath_length hp
          exact False.elim (h ⟨h1, h2⟩)

/-- Exact characterization of `validBallotPaths n x y` as the set of valid ballot paths. -/
theorem mem_validBallotPaths {n x y : ℕ} {p : List Bool} :
    p ∈ validBallotPaths n x y ↔ IsValidBallotPath n x y p :=
  mem_validBallotPathsAux le_rfl

lemma validBallotPathsAux_eq_of_le {n k₁ k₂ x y : ℕ}
    (h₁ : (n - 1 - x) + (n - 1 - y) ≤ k₁) (h₂ : (n - 1 - x) + (n - 1 - y) ≤ k₂) :
    validBallotPathsAux n k₁ x y = validBallotPathsAux n k₂ x y := by
  ext p
  rw [mem_validBallotPathsAux h₁, mem_validBallotPathsAux h₂]

lemma Bal_of_gt {n x y : ℕ} (h : x < y ∨ n - 1 < x) : Bal n x y = 0 := by
  unfold Bal
  rw [Finset.card_eq_zero, Finset.eq_empty_iff_forall_notMem]
  intro p hp
  rw [mem_validBallotPaths] at hp
  have ⟨h1, h2, _⟩ := isValidBallotPath_length hp
  omega

lemma Bal_end (n : ℕ) : Bal n (n - 1) (n - 1) = 1 := by
  unfold Bal validBallotPaths
  have : (n - 1 - (n - 1)) + (n - 1 - (n - 1)) = 0 := by omega
  rw [this]
  simp [validBallotPathsAux]

/-- Fundamental recurrence: for any `(x, y)` in `{y ≤ x ≤ n - 1}` strictly before `(n - 1, n - 1)`,
`Bal n x y = Bal n (x + 1) y + Bal n x (y + 1)`. -/
theorem Bal_recurrence {n x y : ℕ} (hxy : y ≤ x) (hx : x ≤ n - 1)
    (hne : ¬(x = n - 1 ∧ y = n - 1)) :
    Bal n x y = Bal n (x + 1) y + Bal n x (y + 1) := by
  have hk_pos : 1 ≤ (n - 1 - x) + (n - 1 - y) := by omega
  obtain ⟨k, hk⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : (n - 1 - x) + (n - 1 - y) ≠ 0)
  have hS : validBallotPaths n x y =
      (if x + 1 ≤ n - 1 then (validBallotPaths n (x + 1) y).image (List.cons true) else ∅) ∪
      (if y + 1 ≤ x then (validBallotPaths n x (y + 1)).image (List.cons false) else ∅) := by
    ext p
    rw [mem_validBallotPaths, Finset.mem_union]
    cases p with
    | nil =>
        simp only [IsValidBallotPath, hne, and_false, false_iff, not_or]
        constructor <;> (split_ifs <;> simp)
    | cons b rest =>
        cases b with
        | true =>
            simp only [IsValidBallotPath, hxy, true_and]
            constructor
            · rintro ⟨hx1, hrest⟩
              left
              simp only [hx1, ↓reduceIte, Finset.mem_image]
              exact ⟨rest, mem_validBallotPaths.mpr hrest, rfl⟩
            · rintro (hm | hm)
              · split_ifs at hm with hx1
                · rw [Finset.mem_image] at hm
                  rcases hm with ⟨r, hr, heq⟩
                  injection heq with _ hr'
                  subst hr'
                  exact ⟨hx1, mem_validBallotPaths.mp hr⟩
                · simp at hm
              · split_ifs at hm with hy1
                · rw [Finset.mem_image] at hm
                  rcases hm with ⟨r, _, heq⟩
                  simp at heq
                · simp at hm
        | false =>
            simp only [IsValidBallotPath, hxy, hx, true_and]
            constructor
            · rintro ⟨hy1, hrest⟩
              right
              simp only [hy1, ↓reduceIte, Finset.mem_image]
              exact ⟨rest, mem_validBallotPaths.mpr hrest, rfl⟩
            · rintro (hm | hm)
              · split_ifs at hm with hx1
                · rw [Finset.mem_image] at hm
                  rcases hm with ⟨r, _, heq⟩
                  simp at heq
                · simp at hm
              · split_ifs at hm with hy1
                · rw [Finset.mem_image] at hm
                  rcases hm with ⟨r, hr, heq⟩
                  injection heq with _ hr'
                  subst hr'
                  exact ⟨hy1, mem_validBallotPaths.mp hr⟩
                · simp at hm
  have hdisj : Disjoint
      (if x + 1 ≤ n - 1 then (validBallotPaths n (x + 1) y).image (List.cons true) else ∅)
      (if y + 1 ≤ x then (validBallotPaths n x (y + 1)).image (List.cons false) else ∅) := by
    rw [Finset.disjoint_left]
    intro p hp1 hp2
    split_ifs at hp1 hp2 with hx1 hy1
    · rw [Finset.mem_image] at hp1 hp2
      rcases hp1 with ⟨r1, _, rfl⟩
      rcases hp2 with ⟨r2, _, heq⟩
      simp at heq
    all_goals simp at hp1 hp2
  unfold Bal
  rw [hS, Finset.card_union_of_disjoint hdisj]
  have h1 : (if x + 1 ≤ n - 1 then (validBallotPaths n (x + 1) y).image (List.cons true)
      else ∅).card = Bal n (x + 1) y := by
    split_ifs with hx1
    · rw [Finset.card_image_of_injective _ (fun _ _ h => (List.cons.inj h).2)]
      rfl
    · simp only [Finset.card_empty]
      exact (Bal_of_gt (Or.inr (by omega))).symm
  have h2 : (if y + 1 ≤ x then (validBallotPaths n x (y + 1)).image (List.cons false)
      else ∅).card = Bal n x (y + 1) := by
    split_ifs with hy1
    · rw [Finset.card_image_of_injective _ (fun _ _ h => (List.cons.inj h).2)]
      rfl
    · simp only [Finset.card_empty]
      exact (Bal_of_gt (Or.inl (by omega))).symm
  exact congrArg₂ (· + ·) h1 h2

/-- Helper closed-form formula in remaining steps `a = n - 1 - x` and `b = n - 1 - y`. -/
private def balFormula (a b : ℕ) : ℕ :=
  if a = 0 then 1 else Nat.choose (a + b) a - Nat.choose (a + b) (a - 1)

private lemma choose_le_choose_of_le {a b : ℕ} (ha : 1 ≤ a) (hab : a ≤ b) :
    Nat.choose (a + b) (a - 1) ≤ Nat.choose (a + b) a := by
  have hmul : (a + b - (a - 1)) * Nat.choose (a + b) (a - 1) =
      a * Nat.choose (a + b) a := by
    have := Nat.choose_succ_right_eq (a + b) (a - 1)
    have ha1 : a - 1 + 1 = a := by omega
    rw [ha1] at this
    linarith
  have hcoef : a ≤ a + b - (a - 1) := by omega
  nlinarith

private lemma balFormula_step {a b : ℕ} (hab : a ≤ b) (hpos : 0 < a + b) :
    balFormula a b =
      (if 1 ≤ a then balFormula (a - 1) b else 0) +
      (if a + 1 ≤ b then balFormula a (b - 1) else 0) := by
  by_cases ha0 : a = 0
  · subst ha0
    have hb : 1 ≤ b := by omega
    simp [balFormula, hb]
  · have ha1 : 1 ≤ a := by omega
    by_cases ha_eq_1 : a = 1
    · subst ha_eq_1
      by_cases hb1 : b = 1
      · subst hb1
        simp [balFormula]
      · have hb2 : 2 ≤ b := by omega
        simp only [balFormula, show (1 : ℕ) ≠ 0 by omega, ↓reduceIte, Nat.sub_self,
          show 1 + 1 ≤ b by omega, show 1 ≤ 1 by omega]
        have h1 : Nat.choose (1 + b) 1 = b + 1 := by
          rw [Nat.choose_one_right]; omega
        have h2 : Nat.choose (1 + b) 0 = 1 := Nat.choose_zero_right _
        have h3 : Nat.choose (1 + (b - 1)) 1 = b := by
          rw [Nat.choose_one_right]; omega
        have h4 : Nat.choose (1 + (b - 1)) 0 = 1 := Nat.choose_zero_right _
        omega
    · have ha2 : 2 ≤ a := by omega
      have hsub1 : a - 1 ≠ 0 := by omega
      by_cases hab_eq : a = b
      · subst hab_eq
        simp only [balFormula, ha0, hsub1, ha1, ↓reduceIte,
          show ¬(a + 1 ≤ a) by omega, add_zero]
        have hsum : a + a = (a - 1 + a).succ := by omega
        have ha_eq : a = (a - 1).succ := by omega
        have ha_sub : a - 1 = (a - 2).succ := by omega
        have hsym : Nat.choose (a - 1 + a) a = Nat.choose (a - 1 + a) (a - 1) := by
          have := Nat.choose_symm (show a ≤ a - 1 + a by omega)
          have hsub : a - 1 + a - a = a - 1 := by omega
          rw [hsub] at this
          exact this.symm
        have hp1 : Nat.choose (a + a) a =
            Nat.choose (a - 1 + a) (a - 1) + Nat.choose (a - 1 + a) a := by
          have h := Nat.choose_succ_succ (a - 1 + a) (a - 1)
          rwa [← hsum, ← ha_eq] at h
        have hp2 : Nat.choose (a + a) (a - 1) =
            Nat.choose (a - 1 + a) (a - 2) + Nat.choose (a - 1 + a) (a - 1) := by
          have h := Nat.choose_succ_succ (a - 1 + a) (a - 2)
          rwa [← hsum, ← ha_sub] at h
        have hle1 : Nat.choose (a - 1 + a) (a - 2) ≤ Nat.choose (a - 1 + a) (a - 1) := by
          have := choose_le_choose_of_le (a := a - 1) (b := a) (by omega) (by omega)
          rwa [show a - 1 - 1 = a - 2 by omega] at this
        have hsub2 : a - 1 - 1 = a - 2 := by omega
        rw [hsub2]
        omega
      · have hab_lt : a + 1 ≤ b := by omega
        simp only [balFormula, ha0, hsub1, ha1, hab_lt, ↓reduceIte]
        have hsum1 : a + b = (a - 1 + b).succ := by omega
        have hsum2 : a - 1 + b = a + (b - 1) := by omega
        have ha_eq : a = (a - 1).succ := by omega
        have ha_sub : a - 1 = (a - 2).succ := by omega
        have hp1 : Nat.choose (a + b) a =
            Nat.choose (a - 1 + b) (a - 1) + Nat.choose (a + (b - 1)) a := by
          have h := Nat.choose_succ_succ (a - 1 + b) (a - 1)
          rw [← hsum1, ← ha_eq] at h
          rw [h, hsum2]
        have hp2 : Nat.choose (a + b) (a - 1) =
            Nat.choose (a - 1 + b) (a - 2) + Nat.choose (a + (b - 1)) (a - 1) := by
          have h := Nat.choose_succ_succ (a - 1 + b) (a - 2)
          rw [← hsum1, ← ha_sub] at h
          rw [h, hsum2]
        have hle1 : Nat.choose (a - 1 + b) (a - 2) ≤ Nat.choose (a - 1 + b) (a - 1) := by
          have := choose_le_choose_of_le (a := a - 1) (b := b) (by omega) (by omega)
          rwa [show a - 1 - 1 = a - 2 by omega] at this
        have hle2 : Nat.choose (a + (b - 1)) (a - 1) ≤ Nat.choose (a + (b - 1)) a :=
          choose_le_choose_of_le (by omega) (by omega)
        have hsub2 : a - 1 - 1 = a - 2 := by omega
        rw [hsub2]
        omega

/-- Reflection-principle difference formula for `Bal n x y` (following Jennings-Shaffer et al., §5.2). -/
theorem Bal_eq_choose_sub {n x y : ℕ} (hxy : y ≤ x) (hx : x ≤ n - 1) :
    Bal n x y =
      if x = n - 1 then 1
      else Nat.choose (2 * n - 2 - x - y) (n - 1 - x) -
           Nat.choose (2 * n - 2 - x - y) (n - 2 - x) := by
  have hmain : ∀ k x y, y ≤ x → x ≤ n - 1 → (n - 1 - x) + (n - 1 - y) = k →
      Bal n x y = balFormula (n - 1 - x) (n - 1 - y) := by
    intro k
    induction k with
    | zero =>
        intro x y hxy hx hk
        have hx' : x = n - 1 := by omega
        have hy' : y = n - 1 := by omega
        subst hx'; subst hy'
        rw [Bal_end]
        simp [balFormula]
    | succ k ih =>
        intro x y hxy hx hk
        have hne : ¬(x = n - 1 ∧ y = n - 1) := by omega
        rw [Bal_recurrence hxy hx hne]
        have hstep := balFormula_step (a := n - 1 - x) (b := n - 1 - y) (by omega) (by omega)
        rw [hstep]
        congr 1
        · by_cases hx1 : x + 1 ≤ n - 1
          · have h1 : 1 ≤ n - 1 - x := by omega
            simp only [h1, ↓reduceIte]
            rw [ih (x + 1) y (by omega) hx1 (by omega)]
            have : n - 1 - (x + 1) = n - 1 - x - 1 := by omega
            rw [this]
          · have h1 : ¬(1 ≤ n - 1 - x) := by omega
            simp only [h1, ↓reduceIte]
            exact Bal_of_gt (Or.inr (by omega))
        · by_cases hy1 : y + 1 ≤ x
          · have h2 : n - 1 - x + 1 ≤ n - 1 - y := by omega
            simp only [h2, ↓reduceIte]
            rw [ih x (y + 1) hy1 hx (by omega)]
            have : n - 1 - (y + 1) = n - 1 - y - 1 := by omega
            rw [this]
          · have h2 : ¬(n - 1 - x + 1 ≤ n - 1 - y) := by omega
            simp only [h2, ↓reduceIte]
            exact Bal_of_gt (Or.inl (by omega))
  rw [hmain ((n - 1 - x) + (n - 1 - y)) x y hxy hx rfl]
  unfold balFormula
  have hiff : n - 1 - x = 0 ↔ x = n - 1 := by omega
  simp only [hiff]
  split_ifs with h
  · rfl
  · have hsum : n - 1 - x + (n - 1 - y) = 2 * n - 2 - x - y := by omega
    have hsub : n - 1 - x - 1 = n - 2 - x := by omega
    rw [hsum, hsub]

/-- Exact natural-number ballot identity
`(n - y) * Bal n x y = (x - y + 1) * C(2n - 2 - x - y, n - 1 - x)`. -/
theorem Bal_mul_eq {n x y : ℕ} (hn : 1 ≤ n) (hxy : y ≤ x) (hx : x ≤ n - 1) :
    (n - y) * Bal n x y = (x - y + 1) * Nat.choose (2 * n - 2 - x - y) (n - 1 - x) := by
  rw [Bal_eq_choose_sub hxy hx]
  split_ifs with hxn
  · subst hxn
    have h0 : n - 1 - (n - 1) = 0 := by omega
    rw [h0, Nat.choose_zero_right]
    omega
  · set a := n - 1 - x
    set b := n - 1 - y
    have ha : 1 ≤ a := by omega
    have hab : a ≤ b := by omega
    have hsum : 2 * n - 2 - x - y = a + b := by omega
    have hsub : n - 2 - x = a - 1 := by omega
    have hny : n - y = b + 1 := by omega
    have hxy1 : x - y + 1 = b + 1 - a := by omega
    rw [hsum, hsub, hny, hxy1]
    have hmul : (b + 1) * Nat.choose (a + b) (a - 1) = a * Nat.choose (a + b) a := by
      have := Nat.choose_succ_right_eq (a + b) (a - 1)
      have ha1 : a - 1 + 1 = a := by omega
      have hba : a + b - (a - 1) = b + 1 := by omega
      rw [ha1, hba] at this
      linarith
    have hle : Nat.choose (a + b) (a - 1) ≤ Nat.choose (a + b) a :=
      choose_le_choose_of_le ha hab
    rw [Nat.mul_sub_left_distrib, hmul, ← Nat.mul_sub_right_distrib]

/-- **Lemma S1 (ballot count)**: Closed-form ballot formula over `ℝ`:
`Bal(x, y) = ((x - y + 1) / (n - y)) * C(2n - 2 - x - y, n - 1 - x)`. -/
theorem Bal_closed_form {n x y : ℕ} (hn : 1 ≤ n) (hxy : y ≤ x) (hx : x ≤ n - 1) :
    (Bal n x y : ℝ) =
      ((x - y + 1 : ℕ) : ℝ) / ((n - y : ℕ) : ℝ) *
        (Nat.choose (2 * n - 2 - x - y) (n - 1 - x) : ℝ) := by
  have hnat := Bal_mul_eq hn hxy hx
  have hcast : ((n - y : ℕ) : ℝ) * (Bal n x y : ℝ) =
      ((x - y + 1 : ℕ) : ℝ) * (Nat.choose (2 * n - 2 - x - y) (n - 1 - x) : ℝ) := by
    exact_mod_cast hnat
  have hny_pos : (0 : ℝ) < ((n - y : ℕ) : ℝ) := by
    exact_mod_cast (show 0 < n - y by omega)
  have hny_ne : ((n - y : ℕ) : ℝ) ≠ 0 := ne_of_gt hny_pos
  rw [div_mul_eq_mul_div, eq_div_iff hny_ne]
  linarith

/-- Positivity of `Bal n x y` on the valid region `{y ≤ x ≤ n - 1}`. -/
theorem Bal_pos {n x y : ℕ} (hn : 1 ≤ n) (hxy : y ≤ x) (hx : x ≤ n - 1) :
    0 < Bal n x y := by
  have hmul := Bal_mul_eq hn hxy hx
  have hch : 0 < Nat.choose (2 * n - 2 - x - y) (n - 1 - x) :=
    Nat.choose_pos (by omega)
  have hrhs : 0 < (x - y + 1) * Nat.choose (2 * n - 2 - x - y) (n - 1 - x) :=
    Nat.mul_pos (by omega) hch
  nlinarith

/-- **Lemma S1 (Catalan specialization)**: `n * Bal n 1 0 = C(2n - 2, n - 1)` for `n ≥ 2`. -/
theorem Bal_one_zero_mul {n : ℕ} (hn : 2 ≤ n) :
    n * Bal n 1 0 = Nat.choose (2 * n - 2) (n - 1) := by
  have h1 := Bal_mul_eq (n := n) (x := 1) (y := 0) (by omega) (by omega) (by omega)
  simp only [Nat.sub_zero] at h1
  have hch : 2 * Nat.choose (2 * n - 3) (n - 2) = Nat.choose (2 * n - 2) (n - 1) := by
    have h2 : 2 * n - 2 = (2 * n - 3).succ := by omega
    have h3 : n - 1 = (n - 2).succ := by omega
    have hsym : Nat.choose (2 * n - 3) (n - 1) = Nat.choose (2 * n - 3) (n - 2) := by
      have := Nat.choose_symm (show n - 2 ≤ 2 * n - 3 by omega)
      have hsub : 2 * n - 3 - (n - 2) = n - 1 := by omega
      rw [hsub] at this
      exact this
    have hp := Nat.choose_succ_succ (2 * n - 3) (n - 2)
    rw [← h2, ← h3, hsym] at hp
    omega
  have harg : 2 * n - 2 - 1 = 2 * n - 3 := by omega
  have harg2 : n - 1 - 1 = n - 2 := by omega
  rw [harg, harg2] at h1
  linarith

/-- **Lemma S1 (Catalan formula over `ℝ`)**: `Bal(1, 0) = C_{n-1} = C(2n - 2, n - 1) / n`. -/
theorem Bal_one_zero_eq_catalan {n : ℕ} (hn : 2 ≤ n) :
    (Bal n 1 0 : ℝ) = (Nat.choose (2 * n - 2) (n - 1) : ℝ) / (n : ℝ) := by
  have hcast : (n : ℝ) * (Bal n 1 0 : ℝ) = (Nat.choose (2 * n - 2) (n - 1) : ℝ) := by
    exact_mod_cast Bal_one_zero_mul hn
  have hn_ne : (n : ℝ) ≠ 0 := by positivity
  rw [eq_div_iff hn_ne]
  linarith

/-- `Bal n 1 0` equals Mathlib's `catalan (n - 1)` for `n ≥ 2`. -/
theorem Bal_one_zero_eq_mathlib_catalan {n : ℕ} (hn : 2 ≤ n) :
    Bal n 1 0 = catalan (n - 1) := by
  have h1 := Bal_one_zero_mul hn
  have h2 := catalan_eq_centralBinom_div (n - 1)
  have hcb : Nat.centralBinom (n - 1) = Nat.choose (2 * n - 2) (n - 1) := by
    unfold Nat.centralBinom
    congr 1; omega
  have hn1 : n - 1 + 1 = n := by omega
  rw [hcb, hn1] at h2
  have hdvd : n ∣ Nat.choose (2 * n - 2) (n - 1) := ⟨Bal n 1 0, h1.symm⟩
  have h3 : n * catalan (n - 1) = Nat.choose (2 * n - 2) (n - 1) := by
    rw [h2, Nat.mul_div_cancel' hdvd]
  have hn_pos : 0 < n := by omega
  exact Nat.eq_of_mul_eq_mul_left hn_pos (h1.trans h3.symm)

/-- **Lemma S1(1) odds ratio**: Exact ballot transition ratio `Bal(x, y + 1) / Bal(x + 1, y)` in `(x, y, N)`
coordinates whenever both diagonal transitions are admissible (`2 ≤ N ≤ 2n - 3 - i`). -/
theorem Bal_ratio_sample_div_branch {n i N x y : ℕ}
    (hn : 2 ≤ n)
    (hN_lo : 2 ≤ N)
    (hN_hi : N ≤ 2 * n - 3 - i)
    (hsum : x + y = i)
    (hdiff : x - y = N - 1)
    (hyx : y ≤ x) :
    1 ≤ N - 1 ∧ 1 ≤ n - 1 - x ∧
    (Bal n x (y + 1) : ℝ) / (Bal n (x + 1) y : ℝ) =
      ((N - 1 : ℕ) : ℝ) / ((N + 1 : ℕ) : ℝ) *
        (((n - y : ℕ) : ℝ) / ((n - 1 - x : ℕ) : ℝ)) := by
  have hx_lt : x + 1 ≤ n - 1 := by omega
  have hy_lt : y + 1 ≤ x := by omega
  refine ⟨by omega, by omega, ?_⟩
  have hnum := Bal_closed_form (n := n) (x := x) (y := y + 1) (by omega) hy_lt (by omega)
  have hden := Bal_closed_form (n := n) (x := x + 1) (y := y) (by omega) (by omega) hx_lt
  -- Binomial ratio: (n - 1 - x) * C(L, n - 1 - x) = (n - 1 - y) * C(L, n - 2 - x)
  set L := 2 * n - 2 - x - (y + 1)
  have hL_eq : 2 * n - 2 - (x + 1) - y = L := by omega
  have hk_eq : n - 1 - (x + 1) = n - 2 - x := by omega
  have hchoose_rel :
      (n - 1 - x) * Nat.choose L (n - 1 - x) =
        (n - 1 - y) * Nat.choose L (n - 2 - x) := by
    have := Nat.choose_succ_right_eq L (n - 2 - x)
    have h1 : n - 2 - x + 1 = n - 1 - x := by omega
    have h2 : L - (n - 2 - x) = n - 1 - y := by omega
    rw [h1, h2] at this
    linarith
  have hchoose_pos : (0 : ℝ) < (Nat.choose L (n - 2 - x) : ℝ) := by
    exact_mod_cast Nat.choose_pos (show n - 2 - x ≤ L by omega)
  have hchoose_cast :
      ((n - 1 - x : ℕ) : ℝ) * (Nat.choose L (n - 1 - x) : ℝ) =
        ((n - 1 - y : ℕ) : ℝ) * (Nat.choose L (n - 2 - x) : ℝ) := by
    exact_mod_cast hchoose_rel
  have h_xy_sub : x - (y + 1) + 1 = N - 1 := by omega
  have h_xy_add : x + 1 - y + 1 = N + 1 := by omega
  have h_ny_sub : n - (y + 1) = n - 1 - y := by omega
  rw [hnum, hden, hL_eq, hk_eq, h_xy_sub, h_xy_add, h_ny_sub]
  have hN1_pos : (0 : ℝ) < ((N + 1 : ℕ) : ℝ) := by positivity
  have hny_pos : (0 : ℝ) < ((n - y : ℕ) : ℝ) := by
    exact_mod_cast (show 0 < n - y by omega)
  have hny1_pos : (0 : ℝ) < ((n - 1 - y : ℕ) : ℝ) := by
    exact_mod_cast (show 0 < n - 1 - y by omega)
  have hnx1_pos : (0 : ℝ) < ((n - 1 - x : ℕ) : ℝ) := by
    exact_mod_cast (show 0 < n - 1 - x by omega)
  field_simp
  nlinarith

/-- **Eq. `eq:ballot_ratio`**: Log-odds form of the ballot transition ratio. -/
theorem Bal_log_odds {n i N x y : ℕ}
    (hn : 2 ≤ n)
    (hN_lo : 2 ≤ N)
    (hN_hi : N ≤ 2 * n - 3 - i)
    (hsum : x + y = i)
    (hdiff : x - y = N - 1)
    (hyx : y ≤ x) :
    Real.log ((Bal n x (y + 1) : ℝ) / (Bal n (x + 1) y : ℝ)) =
      Real.log (((N - 1 : ℕ) : ℝ) / ((N + 1 : ℕ) : ℝ) *
        (((n - y : ℕ) : ℝ) / ((n - 1 - x : ℕ) : ℝ))) := by
  rw [(Bal_ratio_sample_div_branch hn hN_lo hN_hi hsum hdiff hyx).2.2]

/-- **Lemma S1(1) transition probability**: Exact closed-form sampling transition probability
`Bal(x, y + 1) / Bal(x, y) = ((x - y) * (n - y)) / ((x - y + 1) * (2 * n - 2 - x - y))`
whenever both diagonal transitions are admissible (`2 ≤ N ≤ 2n - 3 - i`). -/
theorem Bal_transition_prob {n i N x y : ℕ}
    (hn : 2 ≤ n)
    (hN_lo : 2 ≤ N)
    (hN_hi : N ≤ 2 * n - 3 - i)
    (hsum : x + y = i)
    (hdiff : x - y = N - 1)
    (hyx : y ≤ x) :
    (Bal n x (y + 1) : ℝ) / (Bal n x y : ℝ) =
      (((x - y : ℕ) : ℝ) * ((n - y : ℕ) : ℝ)) /
        (((x - y + 1 : ℕ) : ℝ) * ((2 * n - 2 - x - y : ℕ) : ℝ)) := by
  have hx_lt : x + 1 ≤ n - 1 := by omega
  have hy_lt : y + 1 ≤ x := by omega
  have hne : ¬(x = n - 1 ∧ y = n - 1) := by omega
  have hrec_nat : Bal n x y = Bal n (x + 1) y + Bal n x (y + 1) :=
    Bal_recurrence hyx (by omega) hne
  have hrec : (Bal n x y : ℝ) = (Bal n (x + 1) y : ℝ) + (Bal n x (y + 1) : ℝ) := by
    exact_mod_cast hrec_nat
  have hratio := (Bal_ratio_sample_div_branch hn hN_lo hN_hi hsum hdiff hyx).2.2
  have hpos_y1 : (0 : ℝ) < (Bal n x (y + 1) : ℝ) := by
    exact_mod_cast Bal_pos (by omega) hy_lt (by omega)
  have hpos_x1 : (0 : ℝ) < (Bal n (x + 1) y : ℝ) := by
    exact_mod_cast Bal_pos (by omega) (by omega) hx_lt
  have hN1_pos : (0 : ℝ) < ((N + 1 : ℕ) : ℝ) := by positivity
  have hnx1_pos : (0 : ℝ) < ((n - 1 - x : ℕ) : ℝ) := by
    exact_mod_cast (show 0 < n - 1 - x by omega)
  have hxy1_pos : (0 : ℝ) < ((x - y + 1 : ℕ) : ℝ) := by positivity
  have hrem_pos : (0 : ℝ) < ((2 * n - 2 - x - y : ℕ) : ℝ) := by
    exact_mod_cast (show 0 < 2 * n - 2 - x - y by omega)
  have hcross :
      (Bal n x (y + 1) : ℝ) * (((N + 1 : ℕ) : ℝ) * ((n - 1 - x : ℕ) : ℝ)) =
        (Bal n (x + 1) y : ℝ) * (((N - 1 : ℕ) : ℝ) * ((n - y : ℕ) : ℝ)) := by
    rw [div_mul_div_comm,
      div_eq_div_iff (ne_of_gt hpos_x1) (ne_of_gt (mul_pos hN1_pos hnx1_pos))] at hratio
    exact hratio.trans (mul_comm _ _)
  have h1 : ((N - 1 : ℕ) : ℝ) = ((x - y : ℕ) : ℝ) := by
    exact_mod_cast hdiff.symm
  have h2 : ((N + 1 : ℕ) : ℝ) = ((x - y : ℕ) : ℝ) + 2 := by
    exact_mod_cast (show N + 1 = (x - y) + 2 by omega)
  have h3 : ((x - y + 1 : ℕ) : ℝ) = ((x - y : ℕ) : ℝ) + 1 := by
    exact_mod_cast (show x - y + 1 = (x - y) + 1 by omega)
  have h4 : ((2 * n - 2 - x - y : ℕ) : ℝ) =
      2 * ((n - 1 - x : ℕ) : ℝ) + ((x - y : ℕ) : ℝ) := by
    exact_mod_cast (show 2 * n - 2 - x - y = 2 * (n - 1 - x) + (x - y) by omega)
  have h5 : ((n - y : ℕ) : ℝ) =
      ((n - 1 - x : ℕ) : ℝ) + ((x - y : ℕ) : ℝ) + 1 := by
    exact_mod_cast (show n - y = (n - 1 - x) + (x - y) + 1 by omega)
  rw [h1, h2, h5] at hcross
  rw [hrec, div_eq_div_iff (ne_of_gt (add_pos hpos_x1 hpos_y1))
    (ne_of_gt (mul_pos hxy1_pos hrem_pos)), h3, h4, h5]
  calc
    (Bal n x (y + 1) : ℝ) *
        ((((x - y : ℕ) : ℝ) + 1) * (2 * ((n - 1 - x : ℕ) : ℝ) + ((x - y : ℕ) : ℝ)))
      = (Bal n x (y + 1) : ℝ) * ((((x - y : ℕ) : ℝ) + 2) * ((n - 1 - x : ℕ) : ℝ)) +
          (((x - y : ℕ) : ℝ) * (((n - 1 - x : ℕ) : ℝ) + ((x - y : ℕ) : ℝ) + 1)) *
            (Bal n x (y + 1) : ℝ) := by ring
    _ = (Bal n (x + 1) y : ℝ) *
          (((x - y : ℕ) : ℝ) * (((n - 1 - x : ℕ) : ℝ) + ((x - y : ℕ) : ℝ) + 1)) +
          (((x - y : ℕ) : ℝ) * (((n - 1 - x : ℕ) : ℝ) + ((x - y : ℕ) : ℝ) + 1)) *
            (Bal n x (y + 1) : ℝ) := by rw [hcross]
    _ = (((x - y : ℕ) : ℝ) * (((n - 1 - x : ℕ) : ℝ) + ((x - y : ℕ) : ℝ) + 1)) *
          ((Bal n (x + 1) y : ℝ) + (Bal n x (y + 1) : ℝ)) := by ring

/-- Reciprocal ballot transition ratio `Bal(x + 1, y) / Bal(x, y + 1)` expressed directly in
`(m, i, N)` where `m = 2 * n - 2`, `x + y = i`, `x - y = N - 1`:
`Bal(x + 1, y) / Bal(x, y + 1) = ((m - i - N + 1) * (N + 1)) / ((m - i + N + 1) * (N - 1))`. -/
theorem Bal_ratio_branch_div_sample_miN {n i N x y : ℕ}
    (hn : 2 ≤ n)
    (hN_lo : 2 ≤ N)
    (hN_hi : N ≤ 2 * n - 3 - i)
    (hsum : x + y = i)
    (hdiff : x - y = N - 1)
    (hyx : y ≤ x) :
    let m := 2 * n - 2
    (Bal n (x + 1) y : ℝ) / (Bal n x (y + 1) : ℝ) =
      (((m - i - N + 1 : ℕ) : ℝ) * ((N + 1 : ℕ) : ℝ)) /
        (((m - i + N + 1 : ℕ) : ℝ) * ((N - 1 : ℕ) : ℝ)) := by
  intro m
  have hrec := (Bal_ratio_sample_div_branch hn hN_lo hN_hi hsum hdiff hyx).2.2
  have hpos1 : (0 : ℝ) < (Bal n x (y + 1) : ℝ) := by
    exact_mod_cast Bal_pos (by omega) (by omega) (by omega)
  have hpos2 : (0 : ℝ) < (Bal n (x + 1) y : ℝ) := by
    exact_mod_cast Bal_pos (by omega) (by omega) (by omega)
  have h2nx : 2 * (n - 1 - x) = m - i - N + 1 := by omega
  have h2ny : 2 * (n - y) = m - i + N + 1 := by omega
  have h2nx_r : (2 : ℝ) * ((n - 1 - x : ℕ) : ℝ) = ((m - i - N + 1 : ℕ) : ℝ) := by
    exact_mod_cast h2nx
  have h2ny_r : (2 : ℝ) * ((n - y : ℕ) : ℝ) = ((m - i + N + 1 : ℕ) : ℝ) := by
    exact_mod_cast h2ny
  have hN1_pos : (0 : ℝ) < ((N - 1 : ℕ) : ℝ) := by
    exact_mod_cast (show 0 < N - 1 by omega)
  have hN2_pos : (0 : ℝ) < ((N + 1 : ℕ) : ℝ) := by positivity
  have hny_pos : (0 : ℝ) < ((n - y : ℕ) : ℝ) := by
    exact_mod_cast (show 0 < n - y by omega)
  have hnx_pos : (0 : ℝ) < ((n - 1 - x : ℕ) : ℝ) := by
    exact_mod_cast (show 0 < n - 1 - x by omega)
  have hm1_pos : (0 : ℝ) < ((m - i + N + 1 : ℕ) : ℝ) := by linarith
  have hinv : (Bal n (x + 1) y : ℝ) / (Bal n x (y + 1) : ℝ) =
      ((Bal n x (y + 1) : ℝ) / (Bal n (x + 1) y : ℝ))⁻¹ := by
    rw [inv_div]
  rw [hinv, hrec, ← h2nx_r, ← h2ny_r]
  field_simp

/-- Running `(x, y)` coordinates along a diagonal sequence `e : ℕ → ℤ` starting at `(1, 0)`
(corresponding to the root branching event `e 0 = +1`). -/
def diagX (e : ℕ → ℤ) : ℕ → ℕ
  | 0 => 1
  | i + 1 => diagX e i + if e (i + 1) = 1 then 1 else 0

def diagY (e : ℕ → ℤ) : ℕ → ℕ
  | 0 => 0
  | i + 1 => diagY e i + if e (i + 1) = -1 then 1 else 0

/-- Ballot transition probability for step `i` (`1 ≤ i < 2 * n - 2`) along diagonal sequence `e`. -/
noncomputable def ballotStepProb (n : ℕ) (e : ℕ → ℤ) (i : ℕ) : ℝ :=
  (Bal n (diagX e i) (diagY e i) : ℝ) / (Bal n (diagX e (i - 1)) (diagY e (i - 1)) : ℝ)

/-- **Lemma S1(2)**: For any valid heterochronous diagonal path from `(1, 0)` to `(n - 1, n - 1)`
staying in `{x ≥ y}` (i.e., `diagY e i ≤ diagX e i ≤ n - 1` for all `i < 2 * n - 2` and
`diagX e (2 * n - 3) = n - 1`, `diagY e (2 * n - 3) = n - 1`), the product of ballot step
probabilities telescopes identically to `1 / C_{n-1}`. -/
theorem ballot_telescoping {n : ℕ} (hn : 2 ≤ n) (e : ℕ → ℤ)
    (hvalid : ∀ i, i < 2 * n - 2 → diagY e i ≤ diagX e i ∧ diagX e i ≤ n - 1)
    (hendX : diagX e (2 * n - 3) = n - 1)
    (hendY : diagY e (2 * n - 3) = n - 1) :
    ∏ i ∈ Finset.Ico 1 (2 * n - 2), ballotStepProb n e i =
      1 / (catalan (n - 1) : ℝ) := by
  have hprod : ∀ k, k ≤ 2 * n - 3 →
      ∏ i ∈ Finset.Ico 1 (k + 1), ballotStepProb n e i =
        (Bal n (diagX e k) (diagY e k) : ℝ) / (Bal n 1 0 : ℝ) := by
    intro k
    induction k with
    | zero =>
        intro _
        simp only [zero_add, le_refl, Finset.Ico_eq_empty_of_le, Finset.prod_empty, diagX, diagY]
        have hpos : (0 : ℝ) < (Bal n 1 0 : ℝ) := by
          exact_mod_cast Bal_pos (by omega) (by omega) (by omega)
        exact (div_self (ne_of_gt hpos)).symm
    | succ k ih =>
        intro hk
        rw [Finset.prod_Ico_succ_top (by omega : 1 ≤ k + 1)]
        rw [ih (by omega)]
        unfold ballotStepProb
        simp only [Nat.add_sub_cancel]
        have hpos : (0 : ℝ) < (Bal n (diagX e k) (diagY e k) : ℝ) := by
          have ⟨h1, h2⟩ := hvalid k (by omega)
          exact_mod_cast Bal_pos (by omega) h1 h2
        have hne : (Bal n (diagX e k) (diagY e k) : ℝ) ≠ 0 := ne_of_gt hpos
        field_simp
  have hm : 2 * n - 2 = (2 * n - 3) + 1 := by omega
  rw [hm, hprod (2 * n - 3) le_rfl, hendX, hendY, Bal_end, Bal_one_zero_eq_mathlib_catalan hn]
  norm_num

end TimetreeLM
