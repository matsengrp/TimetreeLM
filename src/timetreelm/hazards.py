"""Exact discrete hazard telescoping between event-level and cell-level probabilities.

Implements Lemma 3 and Theorem 2 of pointer_formulation.tex:
- q -> cell hazards p_{i,j} = q(j) / sum_{j' >= j} q(j')
- cell hazards p_{i,j} -> q(j_k) = prod_{u < k} (1 - h_u) * (h_k if k < kappa else 1)
- Closed-form neutral cell hazards p_{i,j}^neut = D_{i-1,j} / sum_{u >= j} D_{i-1,u}
- Recovery of lower-triangular cell probability and log-probability grids from
  event-level (q, r) conditionals.
"""

from __future__ import annotations

import torch

from timetreelm.events import (
    EventSequence,
    is_diagonal_nontrivial,
    replay_open_lineages,
)


def q_to_cell_hazards(
    q: torch.Tensor,
    active_mask: torch.Tensor,
    zero_tail_default: float = 0.0,
) -> torch.Tensor:
    """Convert event-level parent PMFs q to discrete cell hazards (Lemma 3(1)).

    Args:
        q: Tensor of shape (..., K) containing parent probabilities (0 where inactive).
        active_mask: Boolean tensor of shape (..., K) marking active parents A_i.
        zero_tail_default: Value assigned to active positions whose tail sum S_u == 0.

    Returns:
        Tensor of shape (..., K) with h_j = q_j / sum_{j' >= j} q_{j'} at active
        positions (with positive tail sum) and 0 at inactive positions.
    """
    q_masked = torch.where(active_mask, q, torch.zeros_like(q))
    tail_sums = q_masked.flip(dims=[-1]).cumsum(dim=-1).flip(dims=[-1])
    safe_tail = torch.where(tail_sums > 0, tail_sums, torch.ones_like(tail_sums))
    hazards = torch.where(
        tail_sums > 0,
        q_masked / safe_tail,
        torch.full_like(q_masked, zero_tail_default),
    )
    return torch.where(active_mask, hazards.clamp(0.0, 1.0), torch.zeros_like(hazards))


def cell_hazards_to_q(
    hazards: torch.Tensor,
    active_mask: torch.Tensor,
) -> torch.Tensor:
    """Convert cell-level discrete hazards to an event-level parent PMF (Lemma 3(2)).

    For each row with active set A = {j_1 < ... < j_kappa}, the hazard at j_kappa is
    ignored (its factor is 1) and
        q(j_k) = (prod_{u < k} (1 - h_{j_u})) * (h_{j_k} if k < kappa else 1).

    Handles exact 0 and 1 hazards cleanly without log(0) NaNs.

    Args:
        hazards: Tensor of shape (..., K) with h_j in [0, 1] at active non-final j.
        active_mask: Boolean tensor of shape (..., K) marking active parents A_i.

    Returns:
        Tensor of shape (..., K) containing normalized PMF q supported on active_mask.
    """
    if hazards.shape != active_mask.shape:
        raise ValueError(
            f"hazards shape {hazards.shape} != active_mask shape {active_mask.shape}"
        )
    # Identify the last active position max(A) along the last axis.
    # Suffix count of active positions equals 1 iff this position is max(A).
    active_int = active_mask.to(torch.long)
    suffix_active = active_int.flip(dims=[-1]).cumsum(dim=-1).flip(dims=[-1])
    is_last_active = active_mask & (suffix_active == 1)

    # Effective per-position factor for survival:
    # inactive positions have factor 1; active non-last positions have factor (1 - h);
    # the last active position does not affect any later active position.
    one = torch.ones_like(hazards)
    survive_step = torch.where(active_mask & ~is_last_active, 1.0 - hazards, one)

    # Exclusive prefix product: survival_before[..., k] = prod_{u < k} survive_step[..., u]
    shifted = torch.cat(
        [torch.ones_like(survive_step[..., :1]), survive_step[..., :-1]], dim=-1
    )
    survival_before = shifted.cumprod(dim=-1)

    # Effective selection probability at each active position: h for non-last, 1 for last.
    select_factor = torch.where(is_last_active, one, hazards)
    q = torch.where(
        active_mask, survival_before * select_factor, torch.zeros_like(hazards)
    )
    return q


def neutral_cell_hazards(d_prev: torch.Tensor) -> torch.Tensor:
    """Closed-form neutral cell hazards p_{i,j}^neut = D_{i-1,j} / sum_{u >= j} D_{i-1,u}.

    Args:
        d_prev: Tensor of shape (..., K) containing open-lineage counts D_{i-1,j}.

    Returns:
        Tensor of shape (..., K) with neutral hazards at active positions (0 elsewhere).
    """
    active = d_prev > 0
    counts = torch.where(
        active, d_prev.to(torch.float64), torch.zeros_like(d_prev, dtype=torch.float64)
    )
    tail_sums = counts.flip(dims=[-1]).cumsum(dim=-1).flip(dims=[-1])
    safe_tail = torch.where(tail_sums > 0, tail_sums, torch.ones_like(tail_sums))
    return torch.where(active, counts / safe_tail, torch.zeros_like(counts))


def event_conditionals_to_cell_grid(
    seq: EventSequence,
    q_list: list[torch.Tensor],
    r_minus_list: list[torch.Tensor | float | None] | None = None,
    eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map event-level conditionals (q, r) to lower-triangular F-matrix cell grids.

    Implements Eq. (13) and Eq. (14) of Theorem 2 on the m x m lower-triangular grid.

    Args:
        seq: Valid EventSequence in S_n.
        q_list: Length-(m - 1) list where q_list[i - 1] is a 1D tensor of length >= i
            giving q(a_i = j | s_{<i}) for 0 <= j < i.
        r_minus_list: Optional length-(m - 1) list where r_minus_list[i - 1] is
            r(e_i = -1 | s_{<i}, a_i) for heterochronous trees (ignored when trivial
            or isochronous).
        eps: Optional small floor for log probabilities (0.0 for exact log).

    Returns:
        cell_p_lower: (m, m) tensor of p_{i,j} = P(F_{i,j} = L_F(i,j) | F_{<(i,j)}) on N(F).
        cell_log_prob: (m, m) tensor of log P(F_{i,j} | F_{<(i,j)}) on N(F) (0 elsewhere).
        nontrivial_mask: (m, m) boolean tensor marking N(F) per Lemma 2.
    """
    m = seq.m
    if len(q_list) != m - 1:
        raise ValueError(f"Expected {m - 1} parent PMFs, got {len(q_list)}")
    if r_minus_list is not None and len(r_minus_list) != m - 1:
        raise ValueError(f"Expected {m - 1} diagonal probs, got {len(r_minus_list)}")

    dtype = q_list[0].dtype if len(q_list) > 0 else torch.float64
    device = q_list[0].device if len(q_list) > 0 else torch.device("cpu")

    cell_p_lower = torch.zeros((m, m), dtype=dtype, device=device)
    cell_log_prob = torch.zeros((m, m), dtype=dtype, device=device)
    nontrivial_mask = torch.zeros((m, m), dtype=torch.bool, device=device)

    d_rows, n_open, _ = replay_open_lineages(seq)

    for step in range(1, m):
        a = seq.parents[step - 1]
        e = seq.events[step - 1]

        d_prev = torch.as_tensor(d_rows[step - 1, :step], device=device)
        active = d_prev > 0
        q_i = q_list[step - 1][:step].to(dtype=dtype, device=device)
        hazards = q_to_cell_hazards(q_i, active)

        active_indices = torch.nonzero(active, as_tuple=False).squeeze(-1)
        max_active = int(active_indices[-1].item())

        # Lemma 2(1): (i, j) in N_{off, i}(F) iff j in A_i, j <= a_i, j < max(A_i).
        for j_tensor in active_indices:
            j = int(j_tensor.item())
            if j <= a and j < max_active:
                p_low = hazards[j]
                nontrivial_mask[step, j] = True
                cell_p_lower[step, j] = p_low
                chosen_prob = p_low if j == a else (1.0 - p_low)
                if eps > 0.0:
                    chosen_prob = chosen_prob.clamp(min=eps)
                cell_log_prob[step, j] = torch.log(chosen_prob)

        # Lemma 2(2): diagonal (i, i) in N(F) iff heterochronous and |E_i^diag| == 2.
        if is_diagonal_nontrivial(step, m, int(n_open[step - 1]), seq.isochronous):
            if r_minus_list is None or r_minus_list[step - 1] is None:
                raise ValueError(
                    f"Missing diagonal probability r(e_{step} = -1) for non-trivial step {step}"
                )
            p_minus = torch.as_tensor(
                r_minus_list[step - 1], dtype=dtype, device=device
            )
            nontrivial_mask[step, step] = True
            cell_p_lower[step, step] = p_minus
            chosen_prob = p_minus if e == -1 else (1.0 - p_minus)
            if eps > 0.0:
                chosen_prob = chosen_prob.clamp(min=eps)
            cell_log_prob[step, step] = torch.log(chosen_prob)

    return cell_p_lower, cell_log_prob, nontrivial_mask
