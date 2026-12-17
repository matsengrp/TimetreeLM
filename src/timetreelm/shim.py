"""Compatibility shim between event-level sequences and F-matrix models.

Keeps all F-matrix conversions (Phi / Psi), non-trivial cell indexing (Lemma 2),
and bridges to the reference ../farmrats codebase cleanly isolated from the core
event-level pipeline.
"""

from __future__ import annotations

import torch

from timetreelm.events import (
    EventSequence,
    is_diagonal_nontrivial,
    replay_open_lineages,
)
from timetreelm.hazards import cell_hazards_to_q


def events_to_d_matrix(
    seq: EventSequence,
    dtype: torch.dtype = torch.long,
) -> torch.Tensor:
    """Compute the m x m open-lineage matrix D from an EventSequence."""
    d_rows, _, _ = replay_open_lineages(seq)
    return torch.as_tensor(d_rows, dtype=dtype)


def events_to_e_matrix(
    seq: EventSequence,
    dtype: torch.dtype = torch.long,
) -> torch.Tensor:
    """Compute the m x m edge matrix E from an EventSequence (Lemma 1(2))."""
    d_mat = events_to_d_matrix(seq, dtype=dtype)
    m = seq.m
    e_mat = torch.zeros((m, m), dtype=dtype)
    for i in range(1, m):
        e_mat[i - 1, seq.parents[i - 1]] = 1
    e_mat[m - 1, :] = d_mat[m - 1, :]
    return e_mat


def events_to_f_matrix(
    seq: EventSequence,
    dtype: torch.dtype = torch.long,
) -> torch.Tensor:
    """Inverse bijection Psi: S_n -> F_n (Theorem 1).

    Computes F_{i,j} = sum_{u=0}^j D_{i,u} for 0 <= j <= i <= m - 1.
    """
    d_mat = events_to_d_matrix(seq, dtype=dtype)
    f_mat = d_mat.cumsum(dim=1)
    tril_mask = torch.tril(torch.ones((seq.m, seq.m), dtype=torch.bool))
    return torch.where(tril_mask, f_mat, torch.zeros_like(f_mat))


def unpad_f_matrix(f_mat: torch.Tensor) -> torch.Tensor:
    """Remove trailing zero-padded rows/columns from a variable-tips F-matrix."""
    if f_mat.ndim != 2 or f_mat.shape[0] != f_mat.shape[1]:
        raise ValueError(f"Expected square 2D F-matrix, got shape {tuple(f_mat.shape)}")
    diag = torch.diagonal(f_mat)
    nonzero = torch.nonzero(diag != 0, as_tuple=False)
    if nonzero.numel() == 0:
        raise ValueError("F-matrix has all-zero diagonal")
    m = int(nonzero[-1].item()) + 1
    return f_mat[:m, :m]


def f_matrix_to_events(
    f_mat: torch.Tensor,
    isochronous: bool = False,
    *,
    unpad: bool = False,
) -> EventSequence:
    """Forward bijection Phi: F_n -> S_n (Lemma 1 & Theorem 1).

    Args:
        f_mat: Lower-triangular m x m F-matrix tensor (int or float).
        isochronous: True for isochronous F-matrices, False for heterochronous.
        unpad: If True, strip trailing zero-padding from variable-tips F-matrices.

    Returns:
        Validated EventSequence in S_n.
    """
    if unpad:
        f_mat = unpad_f_matrix(f_mat)
    if f_mat.ndim != 2 or f_mat.shape[0] != f_mat.shape[1]:
        raise ValueError(f"Expected square 2D F-matrix, got shape {tuple(f_mat.shape)}")

    m = f_mat.shape[0]
    if isochronous:
        n_tips = m + 1
    else:
        if m % 2 != 0 or m < 2:
            raise ValueError(
                f"Heterochronous F-matrix size m must be even >= 2, got {m}"
            )
        n_tips = (m + 2) // 2

    f_int = torch.round(f_mat).to(torch.long)
    if not torch.equal(f_mat.to(torch.float64), f_int.to(torch.float64)):
        raise ValueError("F-matrix entries must be integers")

    parents: list[int] = []
    events: list[int] = []

    for i in range(1, m):
        # Row differences Delta_{i, j} = F_{i-1, j} - F_{i, j} = I(a_i <= j)
        row_diff = f_int[i - 1, :i] - f_int[i, :i]
        ones = torch.nonzero(row_diff == 1, as_tuple=False)
        if ones.numel() == 0:
            raise ValueError(
                f"Invalid F-matrix row {i}: expected a step from 0 to 1 in "
                f"F[{i - 1}, :i] - F[{i}, :i] = {row_diff.tolist()}"
            )
        a_i = int(ones[0].item())
        # Verify exact step-function structure I(a_i <= j).
        expected = torch.arange(i, dtype=torch.long) >= a_i
        if not torch.equal(row_diff, expected.to(torch.long)):
            raise ValueError(
                f"Invalid F-matrix row {i}: row difference {row_diff.tolist()} "
                f"is not an indicator I({a_i} <= j)"
            )

        e_i = int((f_int[i, i] - f_int[i - 1, i - 1]).item())
        parents.append(a_i)
        events.append(e_i)

    seq = EventSequence(
        parents=tuple(parents),
        events=tuple(events),
        n_tips=n_tips,
        isochronous=isochronous,
    )

    # Confirm exact round-trip (catches corrupted upper triangle or invalid F[0,0]).
    reconstructed = events_to_f_matrix(seq, dtype=torch.long)
    if not torch.equal(reconstructed, f_int):
        raise ValueError(
            "Input matrix failed exact F-matrix validation against Psi(Phi(F))"
        )
    return seq


def nontrivial_entries(seq: EventSequence) -> list[tuple[int, int]]:
    """Return all non-trivial F-matrix entries N(F) in lexicographic order (Lemma 2)."""
    d_rows, n_open, _ = replay_open_lineages(seq)
    m = seq.m
    entries: list[tuple[int, int]] = []
    for i in range(1, m):
        a_i = seq.parents[i - 1]
        active = [j for j in range(i) if d_rows[i - 1, j] >= 1]
        max_active = active[-1]
        for j in active:
            if j <= a_i and j < max_active:
                entries.append((i, j))
        if is_diagonal_nontrivial(i, m, int(n_open[i - 1]), seq.isochronous):
            entries.append((i, i))
    return entries


def _extend_prefix_with_max_parent(
    seq: EventSequence,
    step: int,
    d_prev: list[int],
    n_open_prev: int,
) -> EventSequence:
    """Build a valid sequence agreeing with seq on steps < step, choosing max(A_step) at step."""
    m = seq.m
    parents = list(seq.parents[: step - 1])
    events = list(seq.events[: step - 1])
    d = list(d_prev)
    n_open = n_open_prev

    # At `step`, choose max active parent so all earlier off-diagonal cells take U_F.
    max_active = max(j for j in range(step) if d[j] >= 1)
    # Pick any valid diagonal event at `step` and all subsequent steps.
    for s in range(step, m):
        a = max_active if s == step else max(j for j in range(s) if d[j] >= 1)
        if seq.isochronous:
            e = 1
        else:
            # Prefer -1 if valid, else +1 (always valid per proof of Lemma 2).
            e = -1 if n_open >= 2 else 1
        parents.append(a)
        events.append(e)
        d[a] -= 1
        d.append(1 + e)
        n_open += e

    return EventSequence(
        parents=tuple(parents),
        events=tuple(events),
        n_tips=seq.n_tips,
        isochronous=seq.isochronous,
    )


def pad_f_matrix(f_mat: torch.Tensor, target_m: int) -> torch.Tensor:
    """Zero-pad an m x m F-matrix to target_m x target_m for variable-tips models."""
    m = f_mat.shape[0]
    if m == target_m:
        return f_mat
    if m > target_m:
        raise ValueError(f"F-matrix size {m} exceeds target_m={target_m}")
    out = torch.zeros((target_m, target_m), dtype=f_mat.dtype, device=f_mat.device)
    out[:m, :m] = f_mat
    return out


@torch.no_grad()
def cell_model_to_event_conditionals(
    cell_model: torch.nn.Module,
    seq: EventSequence,
    *,
    probe_batch_size: int = 4,
) -> tuple[list[torch.Tensor], list[torch.Tensor | None]]:
    """Extract exact event-level conditionals (q, r) from a lexicographic farmrats model.

    Requires `cell_model` to be a lexicographic `farmrats.model.FMatrixModel` (or
    `FMatrixVariableTipsModel`). For each step i = 1..m-1:
    - Evaluates `cell_model` on a valid completion choosing a_i = max(A_i) so every
      non-trivial off-diagonal hazard h_u = p_{i, j_u} (1 <= u < kappa) is observed
      under the exact prefix F_{<(i, j_u)}, then maps hazards -> q(. | s_{<i}) via
      Lemma 3(2).
    - Evaluates `cell_model` on F = Psi(seq) to read p_{i,i} = r(e_i = -1 | s_{<i}, a_i)
      at every non-trivial diagonal entry.

    Returns:
        q_list: Length-(m - 1) list of 1D tensors q_i of shape (i,) on CPU float64.
        r_minus_list: Length-(m - 1) list of scalar float64 tensors r_i(e_i = -1) for
            non-trivial diagonal steps, or None for forced/isochronous steps.
    """
    traversal = getattr(cell_model, "traversal", None)
    if (
        traversal is not None
        and str(getattr(traversal, "value", traversal)) != "lexicographic"
    ):
        raise ValueError(
            f"Exact event-level extraction requires lexicographic traversal, got {traversal!r}"
        )

    device = cell_model.current_device()
    target_m = int(cell_model.m_size)
    m = seq.m
    if m > target_m:
        raise ValueError(
            f"Sequence matrix size {m} exceeds cell_model.m_size={target_m}"
        )

    # Index lookup: (i, j) -> position in cell_model.fixed_indices
    pos_map: dict[tuple[int, int], int] = {
        tuple(idx): pos for pos, idx in enumerate(cell_model.fixed_indices)
    }

    d_rows, n_open, _ = replay_open_lineages(seq)

    # Batch F = Psi(seq) together with the (m - 1) max-parent probe matrices.
    probe_mats = [pad_f_matrix(events_to_f_matrix(seq, dtype=torch.float32), target_m)]
    for step in range(1, m):
        d_prev = d_rows[step - 1, :step].tolist()
        probe_seq = _extend_prefix_with_max_parent(
            seq, step, d_prev, int(n_open[step - 1])
        )
        probe_mats.append(
            pad_f_matrix(events_to_f_matrix(probe_seq, dtype=torch.float32), target_m)
        )

    p_lower_chunks: list[torch.Tensor] = []
    for start in range(0, len(probe_mats), probe_batch_size):
        batch = torch.stack(probe_mats[start : start + probe_batch_size], dim=0).to(
            device
        )
        entry_log_probs, _ = cell_model.f_mats_to_entry_log_probs(
            batch, return_possible=True
        )
        p_lower_chunks.append(
            entry_log_probs[:, :, 0].exp().to(dtype=torch.float64, device="cpu")
        )
    p_lower_all = torch.cat(p_lower_chunks, dim=0)

    q_list: list[torch.Tensor] = []
    r_minus_list: list[torch.Tensor | None] = []

    for step in range(1, m):
        d_prev_t = torch.as_tensor(d_rows[step - 1, :step], dtype=torch.long)
        active = d_prev_t > 0
        active_indices = torch.nonzero(active, as_tuple=False).squeeze(-1).tolist()
        max_active = active_indices[-1]

        hazards = torch.zeros(step, dtype=torch.float64)
        for j in active_indices:
            if j < max_active:
                pos = pos_map[(step, j)]
                hazards[j] = p_lower_all[step, pos]

        q_i = cell_hazards_to_q(hazards, active)
        q_list.append(q_i)

        if is_diagonal_nontrivial(step, m, int(n_open[step - 1]), seq.isochronous):
            diag_pos = pos_map[(step, step)]
            r_minus_list.append(p_lower_all[0, diag_pos])
        else:
            r_minus_list.append(None)

    return q_list, r_minus_list


def event_conditionals_log_prob(
    seq: EventSequence,
    q_list: list[torch.Tensor],
    r_minus_list: list[torch.Tensor | None],
) -> torch.Tensor:
    """Compute log P(seq) = sum_i [log q_i(a_i) + log r_i(e_i)] in float64."""
    total = torch.tensor(0.0, dtype=torch.float64)
    for step in range(1, seq.m):
        a = seq.parents[step - 1]
        e = seq.events[step - 1]
        total = total + torch.log(q_list[step - 1][a].to(torch.float64))
        r_minus = r_minus_list[step - 1]
        if r_minus is not None:
            prob_e = (
                r_minus.to(torch.float64)
                if e == -1
                else (1.0 - r_minus.to(torch.float64))
            )
            total = total + torch.log(prob_e)
    return total
