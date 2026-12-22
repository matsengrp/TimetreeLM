# TimetreeLM Lean 4 Formalization

Machine-checked Lean 4 (Mathlib `v4.36.0`) formalization of the discrete combinatorial and algebraic core of the `TimetreeLM` manuscript (`main.tex`), with **0 `sorry`s** and only standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`).

## Building and Verifying

Ensure `~/.elan/bin` is on your `PATH`, fetch prebuilt Mathlib oleans (do **not** compile Mathlib from source), and build:

```bash
export PATH="$HOME/.elan/bin:$PATH"
cd lean
lake exe cache get
lake build
```

Verify 0 `sorry`s:

```bash
grep -rn "sorry" TimetreeLM.lean TimetreeLM/
```

## Module Overview & Theorem Mapping to `main.tex`

| Manuscript Reference (`main.tex`) | Lean Module | Lean Definitions / Theorems |
| --- | --- | --- |
| **Definition 1** (Valid event sequences $\mathcal{S}_n^{\mathrm{iso}}, \mathcal{S}_n^{\mathrm{het}}$, `def:S_n_main`) | `TimetreeLM/EventBijection.lean` | `Regime`, `size`, `AdmissibleDiag`, `openLineages`, `totalLineages`, `activeParents`, `EventSeq` |
| **Corollary 1** (Exact neutral zero-initialization, `cor:zero_init_main`) & **Theorem 1** discrete algebraic identities (`thm:neutral_main`) | `TimetreeLM/Neutral.lean` | `parentSoftmax`, `qNeut`, `zero_init_softmax`, `qNeut_nonneg`, `qNeut_sum_one`, `prod_openLineages_eq_two_pow`, `cherryCount`, `neutral_prod_iso` ($2^{n-1-c(\mathbf{s})}/(n-1)!$), `neutral_prod_het` ($2^{n-1}/\prod N_{i-1}$), `cor_zero_init_het_cond`, `het_denom_eq_coalescent_prod` ($\prod_{i=1}^{m-1} N_{i-1} = \prod_{0 \le i < m,\, e_i = +1} N_i(N_i - 1)$) |
| **Lemma S1** & **Eq. `eq:ballot_ratio`** (`lem:supp_ballot`: ballot closed form, Catalan specialization, transition probability & log-odds, Dyck-path telescoping) | `TimetreeLM/Ballot.lean`, `TimetreeLM.lean` | `IsValidBallotPath`, `validBallotPaths`, `Bal`, `Bal_recurrence`, `Bal_eq_choose_sub`, `Bal_mul_eq`, `Bal_closed_form`, `Bal_one_zero_eq_catalan`, `Bal_one_zero_eq_mathlib_catalan`, `Bal_ratio_sample_div_branch`, `Bal_log_odds`, `Bal_transition_prob`, `Bal_ratio_branch_div_sample_miN`, `ballot_telescoping`, `EventSeq.het_diagXY_invariants`, `EventSeq.het_ballot_ratio`, `EventSeq.het_ballot_transition_prob`, `EventSeq.het_ballot_telescoping` |
| **Background Theorem S1** ($\mathbf{F}$-matrix characterization $\mathcal{F}_n$, Eqs. `eq:supp_L_off`–`eq:supp_LU_diag`) | `TimetreeLM/EventBijection.lean` | `getF`, `L_off`, `U_off`, `L_diag`, `U_diag`, `colDiff`, `rowDrop`, `FMatrix` |
| **Lemma S2** (`lem:supp_dynamics`: open-lineage dynamics) | `TimetreeLM/EventBijection.lean` | `FMatrix.colDiff_bounds`, `FMatrix.sum_colDiff`, `FMatrix.parentRank_spec`, `FMatrix.parentRank_unique`, `FMatrix.diag_step_admissible`, `FMatrix.het_diag_parity`, `FMatrix.het_diag_le`, `FMatrix.het_penultimate_and_last` |
| **Theorem S1** (`thm:supp_bijection`: event-rank bijection $\Phi : \mathcal{F}_n \leftrightarrow \mathcal{S}_n : \Psi$) | `TimetreeLM/EventBijection.lean` | `Phi`, `Psi`, `Phi_Psi`, `Psi_Phi`, `eventRankEquiv : FMatrix r n ≃ EventSeq r n` |
| **Lemma S3** (`lem:supp_nontrivial`: shared-prefix description and active-parent characterization of non-trivial entries $\mathcal{N}_{\mathrm{off},i}(F)$ and diagonal $\mathcal{N}(F)$) | `TimetreeLM/NonTrivial.lean` | `LexLt`, `AgreesBefore`, `IsNonTrivial`, `IsNonTrivialOff`, `extend_with_parent`, `extend_with_diag`, `agreesBefore_rows_iff_seq_prefix`, `agreesBefore_off_iff` (shared prefix, $j < i$), `agreesBefore_diag_iff` (shared prefix, $j = i$), `lemma_S2_nontrivial_off`, `lemma_S2_off_bounds`, `lemma_S2_nontrivial_diag_iso`, `lemma_S2_nontrivial_diag_het_boundary`, `lemma_S2_nontrivial_diag_het`, `lemma_S2_nontrivial_diag_iff_two_admissible`, `instFintypeFMatrix` |
| **Lemma S4** (`lem:supp_hazard`: discrete hazard telescoping, Eq. `eq:supp_hazard`, incl. $k = \kappa$ boundary and zero-tail edge cases) | `TimetreeLM/HazardEquiv.lean` | `tailSumSet`, `hazardSet`, `pmfFromHazardSet`, `lemma_S3_set_forward`, `lemma_S3_set_converse`, `lemma_S3_hazard_forward`, `lemma_S3_hazard_converse` |
| **Theorem S2** (`thm:supp_likelihood_equiv`: exact distributional equivalence, Eqs. `eq:main_hazard` & `eq:supp_product`) | `TimetreeLM/HazardEquiv.lean` | `nonTrivialCells`, `nonTrivialOffCols`, `cellProb`, `cellModelProb`, `eventModelProb`, `cellProbsFromEvent`, `thm_S2_event_to_cell`, `thm_S2_any_dist_factorizes`, `thm_S2_cell_to_event` |

## File Layout

- `TimetreeLM.lean`: Root module re-exporting all submodules and linking `Bal` directly to `EventSeq .het n`.
- `TimetreeLM/Ballot.lean`: Lemma S1 (`lem:supp_ballot`): combinatorial definition of `Bal n x y` as the exact cardinality of valid Dyck lattice paths, closed-form ballot formula, Catalan specialization, exact transition ratios, and telescoping to $1 / C_{n-1}$.
- `TimetreeLM/EventBijection.lean`: Definition 1 (`EventSeq`), Background Theorem S1 (`FMatrix`), Lemma S2 (`lem:supp_dynamics`: open-lineage dynamics), and Theorem S1 (`eventRankEquiv : FMatrix r n ≃ EventSeq r n`).
- `TimetreeLM/Neutral.lean`: Corollary 1 (zero-initialized parent softmax, isochronous $2^{n-1-c(\mathbf{s})}/(n-1)!$ and heterochronous $2^{n-1}/\prod N_{i-1}$ products, fixed-diagonal conditional law, and up-down denominator pairing identity).
- `TimetreeLM/NonTrivial.lean`: Prefix extension for valid event sequences, Lemma S3 (`lem:supp_nontrivial`: active-parent characterization of off-diagonal and diagonal non-trivial entries), and `Fintype (FMatrix r n)`.
- `TimetreeLM/HazardEquiv.lean`: Lemma S4 (`lem:supp_hazard`: discrete hazard telescoping, both directions on `Finset ℕ` and `Fin κ`, including boundary and zero-tail edge cases) and Theorem S2 (event-to-cell, arbitrary distribution $P$ factorization, and causal cell-to-event converse).
