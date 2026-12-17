"""Unit tests for discrete hazard telescoping (Lemma 3 & Theorem 2)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from timetreelm.events import (
    is_diagonal_nontrivial,
    neutral_parent_probs,
    replay_open_lineages,
    sample_neutral,
)
from timetreelm.hazards import (
    cell_hazards_to_q,
    event_conditionals_to_cell_grid,
    neutral_cell_hazards,
    q_to_cell_hazards,
)


def test_hazard_round_trip_strictly_positive() -> None:
    gen = torch.Generator().manual_seed(0)
    for batch, k in [(16, 1), (16, 5), (8, 50), (4, 500)]:
        # Guarantee at least one active element per row.
        active = torch.rand((batch, k), generator=gen) > 0.35
        active[:, 0] = True
        logits = torch.randn((batch, k), generator=gen, dtype=torch.float64)
        logits = logits.masked_fill(~active, float("-inf"))
        q = torch.softmax(logits, dim=-1)

        h = q_to_cell_hazards(q, active)
        q_rec = cell_hazards_to_q(h, active)
        assert torch.allclose(q_rec, q, atol=1e-13, rtol=1e-12)
        assert torch.allclose(
            q_rec.sum(dim=-1), torch.ones(batch, dtype=torch.float64), atol=1e-13
        )


def test_hazard_round_trip_with_exact_zeros_and_ones() -> None:
    """Lemma 3 must hold even when q assigns 0 mass to tail entries (S_k = 0)."""
    active = torch.tensor(
        [
            [True, False, True, True, True],
            [True, True, True, False, True],
            [True, False, False, False, False],
        ]
    )
    q = torch.tensor(
        [
            [0.4, 0.0, 0.6, 0.0, 0.0],  # tail sum becomes 0 after index 2
            [0.0, 0.0, 0.0, 0.0, 1.0],  # all mass on final active element
            [1.0, 0.0, 0.0, 0.0, 0.0],  # single active element (kappa = 1)
        ],
        dtype=torch.float64,
    )
    for default_c in [0.0, 0.37, 1.0]:
        h = q_to_cell_hazards(q, active, zero_tail_default=default_c)
        q_rec = cell_hazards_to_q(h, active)
        assert torch.allclose(q_rec, q, atol=1e-14)


def test_neutral_cell_hazards_match_q_to_cell_hazards() -> None:
    rng = np.random.default_rng(7)
    for isochronous in [True, False]:
        for n in [4, 20, 100]:
            seq = sample_neutral(n, isochronous=isochronous, rng=rng)
            d_rows, _, _ = replay_open_lineages(seq)
            for i in range(1, seq.m):
                d_prev = torch.as_tensor(d_rows[i - 1, :i], dtype=torch.long)
                q_neut = torch.as_tensor(
                    neutral_parent_probs(d_rows[i - 1], i), dtype=torch.float64
                )
                h_from_q = q_to_cell_hazards(q_neut, d_prev > 0)
                h_closed = neutral_cell_hazards(d_prev)
                assert torch.allclose(h_from_q, h_closed, atol=1e-14, rtol=1e-13)


@pytest.mark.parametrize("isochronous", [True, False])
@pytest.mark.parametrize("n_tips", [2, 3, 4, 10, 50, 200])
def test_event_to_cell_grid_product_identity(isochronous: bool, n_tips: int) -> None:
    """Theorem 2 Eq. (14): product of cell probabilities equals product of event probabilities."""
    rng = np.random.default_rng(100 + n_tips + int(isochronous))
    gen = torch.Generator().manual_seed(200 + n_tips)
    seq = sample_neutral(n_tips, isochronous=isochronous, rng=rng)
    d_rows, n_open, _ = replay_open_lineages(seq)

    q_list: list[torch.Tensor] = []
    r_list: list[torch.Tensor | None] = []
    event_log_prob = torch.tensor(0.0, dtype=torch.float64)

    for i in range(1, seq.m):
        active = torch.as_tensor(d_rows[i - 1, :i] > 0)
        logits = torch.randn(i, generator=gen, dtype=torch.float64)
        logits = logits.masked_fill(~active, float("-inf"))
        q_i = torch.softmax(logits, dim=-1)
        q_list.append(q_i)
        event_log_prob = event_log_prob + torch.log(q_i[seq.parents[i - 1]])

        if is_diagonal_nontrivial(i, seq.m, int(n_open[i - 1]), isochronous):
            r_minus = torch.sigmoid(torch.randn((), generator=gen, dtype=torch.float64))
            r_list.append(r_minus)
            p_e = r_minus if seq.events[i - 1] == -1 else (1.0 - r_minus)
            event_log_prob = event_log_prob + torch.log(p_e)
        else:
            r_list.append(None)

    _, cell_log_prob, _ = event_conditionals_to_cell_grid(seq, q_list, r_list)
    assert torch.allclose(cell_log_prob.sum(), event_log_prob, atol=1e-11, rtol=1e-11)
