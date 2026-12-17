"""Causal 7-feature event tokenizer and variable-tip batch collation.

Implements Section 4.1 (Eq. 17) of pointer_formulation.tex directly in event space
without constructing F-matrices.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset

from timetreelm.events import (
    EventSequence,
    ballot_diagonal_log_odds,
    is_diagonal_nontrivial,
    replay_open_lineages,
)

TOKEN_DIM = 7
DepthNorm = Literal["log2", "m", "log1p"]


def normalize_depth(depth: float, n_tips: int, m: int, depth_norm: DepthNorm) -> float:
    """Normalize a node depth according to the chosen scheme (Eq. 17)."""
    if depth_norm == "log2":
        return depth / math.log2(n_tips)
    if depth_norm == "m":
        return depth / m
    if depth_norm == "log1p":
        return math.log1p(depth)
    raise ValueError(
        f"Unknown depth_norm {depth_norm!r}; expected 'log2', 'm', or 'log1p'"
    )


def tokenize_event_sequence(
    seq: EventSequence,
    *,
    depth_norm: DepthNorm = "log2",
) -> np.ndarray:
    """Map an EventSequence to its (m - 1, 7) causal input token sequence (u_0..u_{m-2}).

    Matches Eq. (17) and Table 2 of pointer_formulation.tex:
        u_0 = (+1, 0, 0, 0, 2/n, 0, log n)
        u_i = (e_i, a_i/m, (i - a_i)/m, i/m, F_{i,i}/n, depth(i)/log_2(n), log n)
    for 1 <= i <= m - 2.
    """
    m = seq.m
    length = m - 1
    tokens = np.zeros((length, TOKEN_DIM), dtype=np.float32)
    if length == 0:
        return tokens

    n = seq.n_tips
    log_n = math.log(n)
    _, n_open, depths = replay_open_lineages(seq)

    # Root sentinel u_0
    tokens[0, 0] = 1.0
    tokens[0, 1] = 0.0
    tokens[0, 2] = 0.0
    tokens[0, 3] = 0.0
    tokens[0, 4] = 2.0 / n
    tokens[0, 5] = 0.0
    tokens[0, 6] = log_n

    # Prefix tokens u_1 .. u_{m-2}
    for i in range(1, length):
        a_i = seq.parents[i - 1]
        e_i = seq.events[i - 1]
        tokens[i, 0] = float(e_i)
        tokens[i, 1] = a_i / m
        tokens[i, 2] = (i - a_i) / m
        tokens[i, 3] = i / m
        tokens[i, 4] = float(n_open[i]) / n
        tokens[i, 5] = normalize_depth(float(depths[i]), n, m, depth_norm)
        tokens[i, 6] = log_n

    return tokens


@dataclass
class TokenizedEventExample:
    """Precomputed arrays for a single EventSequence (fast repeated batching)."""

    tokens: np.ndarray  # (L, 7) float32
    parents: np.ndarray  # (L,) int64
    events: np.ndarray  # (L,) int64
    open_before: np.ndarray  # (L, L) int8  (D_{t, j} for 0 <= j <= t < L)
    n_open_before: np.ndarray  # (L,) float32 (N_t = F_{i-1, i-1} for i = t + 1)
    diag_nontrivial: np.ndarray  # (L,) bool
    ballot_log_odds: np.ndarray  # (L,) float32
    n_tips: int
    m: int
    isochronous: bool

    @property
    def length(self) -> int:
        return self.m - 1


def prepare_event_example(
    seq: EventSequence,
    *,
    depth_norm: DepthNorm = "log2",
    float_dtype: np.dtype | type = np.float32,
) -> TokenizedEventExample:
    """Precompute token features and open-lineage state arrays for an EventSequence."""
    m = seq.m
    length = m - 1
    n = seq.n_tips
    log_n = math.log(n)

    d_rows, n_open, depths = replay_open_lineages(seq)
    tokens = np.zeros((length, TOKEN_DIM), dtype=float_dtype)
    if length > 0:
        tokens[0] = (1.0, 0.0, 0.0, 0.0, 2.0 / n, 0.0, log_n)
        for i in range(1, length):
            a_i = seq.parents[i - 1]
            e_i = seq.events[i - 1]
            tokens[i] = (
                float(e_i),
                a_i / m,
                (i - a_i) / m,
                i / m,
                float(n_open[i]) / n,
                normalize_depth(float(depths[i]), n, m, depth_norm),
                log_n,
            )

    open_before = d_rows[:length, :length].astype(np.int8, copy=True)
    n_open_before = n_open[:length].astype(float_dtype, copy=True)

    diag_nontriv = np.zeros(length, dtype=np.bool_)
    ballot_odds = np.zeros(length, dtype=float_dtype)
    if not seq.isochronous:
        for t in range(length):
            step = t + 1
            n_prev = int(n_open[t])
            if is_diagonal_nontrivial(step, m, n_prev, isochronous=False):
                diag_nontriv[t] = True
                ballot_odds[t] = float(ballot_diagonal_log_odds(step, n, n_prev))

    return TokenizedEventExample(
        tokens=tokens,
        parents=np.asarray(seq.parents, dtype=np.int64),
        events=np.asarray(seq.events, dtype=np.int64),
        open_before=open_before,
        n_open_before=n_open_before,
        diag_nontrivial=diag_nontriv,
        ballot_log_odds=ballot_odds,
        n_tips=n,
        m=m,
        isochronous=seq.isochronous,
    )


@dataclass
class EventBatch:
    """Padded batch of variable-tip event sequences ready for FARMRATS-Pointer."""

    tokens: torch.Tensor  # (B, L_max, 7) float32
    step_mask: torch.Tensor  # (B, L_max) bool
    target_parents: torch.Tensor  # (B, L_max) long
    target_events: torch.Tensor  # (B, L_max) long
    open_before: torch.Tensor  # (B, L_max, L_max) float32
    n_open_before: torch.Tensor  # (B, L_max) float32
    diag_nontrivial: torch.Tensor  # (B, L_max) bool
    ballot_log_odds: torch.Tensor  # (B, L_max) float32
    n_tips: torch.Tensor  # (B,) long
    m_sizes: torch.Tensor  # (B,) long
    lengths: torch.Tensor  # (B,) long
    isochronous: bool

    @property
    def batch_size(self) -> int:
        return int(self.n_tips.shape[0])

    @property
    def max_len(self) -> int:
        return int(self.tokens.shape[1])

    def to(self, device: torch.device | str) -> EventBatch:
        return EventBatch(
            tokens=self.tokens.to(device),
            step_mask=self.step_mask.to(device),
            target_parents=self.target_parents.to(device),
            target_events=self.target_events.to(device),
            open_before=self.open_before.to(device),
            n_open_before=self.n_open_before.to(device),
            diag_nontrivial=self.diag_nontrivial.to(device),
            ballot_log_odds=self.ballot_log_odds.to(device),
            n_tips=self.n_tips.to(device),
            m_sizes=self.m_sizes.to(device),
            lengths=self.lengths.to(device),
            isochronous=self.isochronous,
        )


def collate_events(
    items: list[EventSequence] | list[TokenizedEventExample],
    *,
    depth_norm: DepthNorm = "log2",
    dtype: torch.dtype = torch.float32,
) -> EventBatch:
    """Collate variable-tip EventSequences or TokenizedEventExamples into an EventBatch."""
    if not items:
        raise ValueError("Cannot collate an empty list of event sequences")

    np_dtype = np.float64 if dtype == torch.float64 else np.float32
    examples: list[TokenizedEventExample] = [
        item
        if isinstance(item, TokenizedEventExample)
        else prepare_event_example(item, depth_norm=depth_norm, float_dtype=np_dtype)
        for item in items
    ]
    isochronous = examples[0].isochronous
    if any(ex.isochronous != isochronous for ex in examples):
        raise ValueError(
            "Cannot mix isochronous and heterochronous sequences in one batch"
        )

    batch_size = len(examples)
    max_len = max(ex.length for ex in examples)

    tokens = torch.zeros((batch_size, max_len, TOKEN_DIM), dtype=dtype)
    step_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
    target_parents = torch.zeros((batch_size, max_len), dtype=torch.long)
    target_events = torch.ones((batch_size, max_len), dtype=torch.long)
    open_before = torch.zeros((batch_size, max_len, max_len), dtype=dtype)
    n_open_before = torch.ones((batch_size, max_len), dtype=dtype)
    diag_nontrivial = torch.zeros((batch_size, max_len), dtype=torch.bool)
    ballot_log_odds = torch.zeros((batch_size, max_len), dtype=dtype)
    n_tips = torch.tensor([ex.n_tips for ex in examples], dtype=torch.long)
    m_sizes = torch.tensor([ex.m for ex in examples], dtype=torch.long)
    lengths = torch.tensor([ex.length for ex in examples], dtype=torch.long)

    for b, ex in enumerate(examples):
        L = ex.length
        if L == 0:
            continue
        tokens[b, :L] = torch.from_numpy(ex.tokens).to(dtype=dtype)
        step_mask[b, :L] = True
        target_parents[b, :L] = torch.from_numpy(ex.parents)
        target_events[b, :L] = torch.from_numpy(ex.events)
        open_before[b, :L, :L] = torch.from_numpy(ex.open_before).to(dtype=dtype)
        n_open_before[b, :L] = torch.from_numpy(ex.n_open_before).to(dtype=dtype)
        diag_nontrivial[b, :L] = torch.from_numpy(ex.diag_nontrivial)
        ballot_log_odds[b, :L] = torch.from_numpy(ex.ballot_log_odds).to(dtype=dtype)

    return EventBatch(
        tokens=tokens,
        step_mask=step_mask,
        target_parents=target_parents,
        target_events=target_events,
        open_before=open_before,
        n_open_before=n_open_before,
        diag_nontrivial=diag_nontrivial,
        ballot_log_odds=ballot_log_odds,
        n_tips=n_tips,
        m_sizes=m_sizes,
        lengths=lengths,
        isochronous=isochronous,
    )


class EventDataset(Dataset[TokenizedEventExample]):
    """Dataset of pre-tokenized EventSequences supporting variable tip counts."""

    def __init__(
        self,
        sequences: list[EventSequence],
        *,
        depth_norm: DepthNorm = "log2",
    ) -> None:
        if not sequences:
            raise ValueError("EventDataset requires at least one EventSequence")
        self.isochronous = sequences[0].isochronous
        self.depth_norm: DepthNorm = depth_norm
        self.examples = [
            prepare_event_example(seq, depth_norm=depth_norm) for seq in sequences
        ]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> TokenizedEventExample:
        return self.examples[idx]
