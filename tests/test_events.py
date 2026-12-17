"""Unit tests for core event sequences, neutral laws, and tree conversions."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from timetreelm.events import (
    EventSequence,
    ballot_diagonal_log_prob,
    ballot_diagonal_prob_minus,
    enumerate_event_sequences,
    neutral_conditional_log_prob,
    neutral_joint_log_prob,
    neutral_parent_probs,
    replay_open_lineages,
    sample_neutral,
)
from timetreelm.hazards import event_conditionals_to_cell_grid, q_to_cell_hazards
from timetreelm.shim import (
    events_to_d_matrix,
    events_to_f_matrix,
    f_matrix_to_events,
    nontrivial_entries,
)
from timetreelm.tree import events_to_tree, newick_to_events, tree_to_events


def test_worked_4_leaf_example_tables_1_to_3() -> None:
    """Verify every number in Section 1.2 & Section 4.2 (Tables 1-3, Eq. 19)."""
    seq = EventSequence.from_pairs(
        [(0, 1), (1, 1), (2, -1), (1, -1), (0, -1)],
        n_tips=4,
        isochronous=False,
    )
    assert seq.m == 6
    assert seq.length == 5

    # Panel (b) of Figure 1: F and D matrices.
    expected_f = torch.tensor(
        [
            [2, 0, 0, 0, 0, 0],
            [1, 3, 0, 0, 0, 0],
            [1, 2, 4, 0, 0, 0],
            [1, 2, 3, 3, 0, 0],
            [1, 1, 2, 2, 2, 0],
            [0, 0, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    expected_d = torch.tensor(
        [
            [2, 0, 0, 0, 0, 0],
            [1, 2, 0, 0, 0, 0],
            [1, 1, 2, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [1, 0, 1, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    assert torch.equal(events_to_f_matrix(seq), expected_f)
    assert torch.equal(events_to_d_matrix(seq), expected_d)
    assert f_matrix_to_events(expected_f, isochronous=False) == seq

    # Table 1: exactly 8 non-trivial F-matrix entries in lexicographic order.
    expected_nontrivial = [
        (1, 1),
        (2, 0),
        (2, 2),
        (3, 0),
        (3, 1),
        (4, 0),
        (4, 1),
        (5, 0),
    ]
    assert nontrivial_entries(seq) == expected_nontrivial

    # Node depths from Section 4.2: (0, 1, 2, 3, 2) for tokens 0..4, and depth(5)=1.
    d_rows, n_open, depths = replay_open_lineages(seq)
    assert depths[:5].tolist() == [0, 1, 2, 3, 2]
    assert n_open.tolist() == [2, 3, 4, 3, 2, 1]

    # Table 3: neutral conditional prob = 1/18, ballot diagonal prob = (3/5)*(1/3) = 1/5.
    assert math.isclose(
        math.exp(neutral_conditional_log_prob(seq)), 1.0 / 18.0, rel_tol=1e-14
    )
    assert math.isclose(ballot_diagonal_prob_minus(1, 4, 2), 2.0 / 5.0, rel_tol=1e-14)
    assert math.isclose(ballot_diagonal_prob_minus(2, 4, 3), 2.0 / 3.0, rel_tol=1e-14)
    assert math.isclose(
        math.exp(ballot_diagonal_log_prob(seq)), 1.0 / 5.0, rel_tol=1e-14
    )
    assert math.isclose(
        math.exp(neutral_joint_log_prob(seq)), 1.0 / 90.0, rel_tol=1e-14
    )

    # Table 3 cell hazards under neutral distribution.
    q_list = [
        torch.as_tensor(neutral_parent_probs(d_rows[i - 1], i), dtype=torch.float64)
        for i in range(1, seq.m)
    ]
    r_list = [
        ballot_diagonal_prob_minus(i, 4, int(n_open[i - 1])) for i in range(1, seq.m)
    ]
    cell_p, cell_lp, mask = event_conditionals_to_cell_grid(seq, q_list, r_list)
    assert int(mask.sum().item()) == 8
    assert math.isclose(cell_p[2, 0].item(), 1.0 / 3.0, rel_tol=1e-14)
    assert math.isclose(cell_p[3, 0].item(), 1.0 / 4.0, rel_tol=1e-14)
    assert math.isclose(cell_p[3, 1].item(), 1.0 / 3.0, rel_tol=1e-14)
    assert math.isclose(cell_p[4, 0].item(), 1.0 / 3.0, rel_tol=1e-14)
    assert math.isclose(cell_p[4, 1].item(), 1.0 / 2.0, rel_tol=1e-14)
    assert math.isclose(cell_p[5, 0].item(), 1.0 / 2.0, rel_tol=1e-14)
    assert math.isclose(
        cell_lp.sum().item(), neutral_joint_log_prob(seq), rel_tol=1e-14
    )

    # Eq. (19): illustrative non-neutral residual Delta l_3 = (log 2, 0, 0).
    d2 = torch.tensor([1.0, 1.0, 2.0], dtype=torch.float64)
    logits = torch.log(d2) + torch.tensor(
        [math.log(2.0), 0.0, 0.0], dtype=torch.float64
    )
    q3 = torch.softmax(logits, dim=-1)
    assert torch.allclose(
        q3, torch.tensor([2.0 / 5.0, 1.0 / 5.0, 2.0 / 5.0], dtype=torch.float64)
    )
    h3 = q_to_cell_hazards(q3, d2 > 0)
    assert math.isclose(h3[0].item(), 2.0 / 5.0, rel_tol=1e-14)
    assert math.isclose(h3[1].item(), 1.0 / 3.0, rel_tol=1e-14)
    assert math.isclose(
        (1.0 - h3[0].item()) * (1.0 - h3[1].item()), q3[2].item(), rel_tol=1e-14
    )


def test_boundary_n2_cases() -> None:
    """Verify n = 2 boundary behavior in both isochronous and heterochronous regimes."""
    iso_seqs = enumerate_event_sequences(2, isochronous=True)
    assert len(iso_seqs) == 1
    assert iso_seqs[0].parents == ()
    assert iso_seqs[0].events == ()
    assert nontrivial_entries(iso_seqs[0]) == []
    assert neutral_joint_log_prob(iso_seqs[0]) == 0.0
    assert torch.equal(events_to_f_matrix(iso_seqs[0]), torch.tensor([[2]]))

    het_seqs = enumerate_event_sequences(2, isochronous=False)
    assert len(het_seqs) == 1
    assert het_seqs[0].pairs() == ((0, -1),)
    assert nontrivial_entries(het_seqs[0]) == []
    assert neutral_joint_log_prob(het_seqs[0]) == 0.0
    assert torch.equal(events_to_f_matrix(het_seqs[0]), torch.tensor([[2, 0], [1, 1]]))


def test_event_sequence_validation_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="n_tips must be >= 2"):
        EventSequence(parents=(), events=(), n_tips=1, isochronous=True)

    # Selecting closed parent j=1 at step 5 in the 4-leaf example must fail.
    with pytest.raises(ValueError, match="no open lineages"):
        EventSequence.from_pairs(
            [(0, 1), (1, 1), (2, -1), (1, -1), (1, -1)],
            n_tips=4,
            isochronous=False,
        )

    # Exceeding upper diagonal bound at step 3 (n_open=4, m-step=3 -> must go down).
    with pytest.raises(ValueError, match="not in admissible set"):
        EventSequence.from_pairs(
            [(0, 1), (1, 1), (2, 1), (1, -1), (0, -1)],
            n_tips=4,
            isochronous=False,
        )


@pytest.mark.parametrize("n_tips", [2, 3, 4, 5, 6, 7])
def test_isochronous_neutral_sums_to_one(n_tips: int) -> None:
    seqs = enumerate_event_sequences(n_tips, isochronous=True)
    total_prob = sum(math.exp(neutral_joint_log_prob(s)) for s in seqs)
    assert math.isclose(total_prob, 1.0, rel_tol=1e-12, abs_tol=1e-12)


@pytest.mark.parametrize("n_tips", [2, 3, 4, 5])
def test_heterochronous_neutral_and_ballot_identities(n_tips: int) -> None:
    seqs = enumerate_event_sequences(n_tips, isochronous=False)
    catalan = math.comb(2 * (n_tips - 1), n_tips - 1) // n_tips
    total_prob = 0.0
    for s in seqs:
        # Ballot diagonal probability is identically 1 / C_{n-1}.
        assert math.isclose(
            math.exp(ballot_diagonal_log_prob(s)), 1.0 / catalan, rel_tol=1e-12
        )
        # Fixed-diagonal uniformity: P^neut(F | e) = 2^{n-1} / prod F_{i-1,i-1}.
        _, n_open, _ = replay_open_lineages(s)
        expected_cond = (2 ** (n_tips - 1)) / math.prod(int(x) for x in n_open[:-1])
        assert math.isclose(
            math.exp(neutral_conditional_log_prob(s)), expected_cond, rel_tol=1e-12
        )
        total_prob += math.exp(neutral_joint_log_prob(s))
    assert math.isclose(total_prob, 1.0, rel_tol=1e-12, abs_tol=1e-12)


@pytest.mark.parametrize("isochronous", [True, False])
def test_tree_round_trip_enumerated_and_large(isochronous: bool) -> None:
    max_n = 6 if isochronous else 4
    for n in range(2, max_n + 1):
        for seq in enumerate_event_sequences(n, isochronous=isochronous):
            tree = events_to_tree(seq)
            assert len(tree.leaves()) == n
            recovered = tree_to_events(tree, isochronous=isochronous)
            assert recovered == seq

    rng = np.random.default_rng(12345)
    for n in [10, 50, 200]:
        seq = sample_neutral(n, isochronous=isochronous, rng=rng)
        tree = events_to_tree(seq)
        assert len(tree.leaves()) == n
        assert tree_to_events(tree, isochronous=isochronous) == seq


def test_newick_to_events_basic() -> None:
    rng = np.random.default_rng(42)
    # Unambiguous heterochronous tree matching the 4-leaf worked example:
    # edges: 0->1 (1), 0->5 (5), 1->2 (1), 1->4 (3), 2->3 (1), 2->6 (4)
    nwk = "(((a:1,b:4):1,c:3):1,d:5);"
    seq = newick_to_events(nwk, rng=rng)
    expected = EventSequence.from_pairs(
        [(0, 1), (1, 1), (2, -1), (1, -1), (0, -1)],
        n_tips=4,
        isochronous=False,
    )
    assert seq == expected
