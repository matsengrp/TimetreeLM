"""Full unlabeled timetree representation, Newick round-trip, and interval tokenization.

Implements the exact (F, Delta t) representation from Section 5 of sbi_direction.tex:
- EventSequence s (ranked binary tree shape)
- Strictly positive inter-event waiting times Delta t_1, ..., Delta t_m > 0
  where m = 2n - 2 (heterochronous) or n - 1 (isochronous)
- Optional origin-to-MRCA root stem Delta t_0 = t_0 > 0 for origin-rooted
  birth-death processes (e.g., PhyloDeep / Stadler 2010).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from timetreelm.events import EventSequence, replay_open_lineages
from timetreelm.phylodynamics import SimulatedTimetree, tree_to_newick
from timetreelm.tokenizer import DepthNorm, normalize_depth
from timetreelm.tree import (
    TreeNode,
    parse_newick,
    rank_time_tree_heterochronous,
    tree_to_events,
)

# Per-interval structural feature dimension for the bidirectional shape encoder:
# [is_root_stem, is_terminal, event_sign, parent_frac, lag_frac, step_frac,
#  n_open_before/n, log(n_open_before), depth_norm, log_n]
TIMING_SHAPE_DIM = 10


@dataclass(frozen=True)
class Timetree:
    """Unlabeled binary timetree represented as (EventSequence, waiting_times).

    Attributes:
        seq: Ranked tree shape EventSequence.
        waiting_times: Strictly positive inter-event waiting times of shape (m,),
            with Delta t_i = t_i - t_{i-1} for i = 1..m (including terminal interval Delta t_m).
        root_stem: Optional origin-to-MRCA waiting time Delta t_0 = t_0 > 0.
        last_parent: Optional parent rank of the final forced leaf (rank 2n - 2) for
            exact heterochronous Newick reconstruction.
    """

    seq: EventSequence
    waiting_times: np.ndarray
    root_stem: float | None = None
    last_parent: int | None = None

    def __post_init__(self) -> None:
        wt = np.asarray(self.waiting_times, dtype=np.float64)
        if wt.ndim != 1 or wt.shape[0] != self.seq.m:
            raise ValueError(
                f"Expected waiting_times of shape ({self.seq.m},), got {wt.shape}"
            )
        if not np.all(np.isfinite(wt)) or np.any(wt <= 0.0):
            raise ValueError(
                "All inter-event waiting times must be finite and strictly positive"
            )
        if self.root_stem is not None and (
            not math.isfinite(self.root_stem) or self.root_stem <= 0.0
        ):
            raise ValueError(f"root_stem must be positive if set, got {self.root_stem}")
        object.__setattr__(self, "waiting_times", wt)

    @property
    def n_tips(self) -> int:
        return self.seq.n_tips

    @property
    def m(self) -> int:
        return self.seq.m

    def event_times(self, *, from_origin: bool = True) -> np.ndarray:
        """Return strictly increasing event times (t_0, t_1, ..., t_m) of length m + 1."""
        t0 = (
            float(self.root_stem)
            if (from_origin and self.root_stem is not None)
            else 0.0
        )
        return np.concatenate(([t0], t0 + np.cumsum(self.waiting_times)))

    def interval_waiting_times(self, *, include_root_stem: bool = False) -> np.ndarray:
        """Return waiting times vector of length m (or m + 1 with root stem prepended)."""
        if not include_root_stem:
            return self.waiting_times
        if self.root_stem is None:
            raise ValueError(
                "include_root_stem=True requested, but Timetree.root_stem is None"
            )
        return np.concatenate(([float(self.root_stem)], self.waiting_times))

    def n_open_before_intervals(self, *, include_root_stem: bool = False) -> np.ndarray:
        """Return active lineage counts N_{i-1} immediately before each waiting interval."""
        _, n_open_after, _ = replay_open_lineages(self.seq)
        # Before step 1..m-1, active count is n_open_after[0..m-2]; before terminal step m,
        # active count is n_open_after[m-1] (= 1 for heterochronous, n for isochronous).
        n_before = n_open_after[: self.seq.m].astype(np.float64)
        if include_root_stem:
            return np.concatenate(([1.0], n_before))
        return n_before


def simulated_to_timetree(
    sim: SimulatedTimetree,
    *,
    include_root_stem: bool = True,
    min_dt: float = 1e-9,
) -> Timetree:
    """Convert a SimulatedTimetree directly into a Timetree."""
    wt = np.maximum(np.diff(sim.event_times), min_dt)
    stem = max(float(sim.root_stem), min_dt) if include_root_stem else None
    return Timetree(
        seq=sim.seq,
        waiting_times=wt,
        root_stem=stem,
        last_parent=sim.last_parent,
    )


def newick_to_timetree(
    newick: str,
    *,
    include_root_stem: bool = True,
    min_dt: float = 1e-9,
    rng: np.random.Generator | None = None,
) -> Timetree:
    """Parse a dated binary Newick string directly into a heterochronous Timetree."""
    root = parse_newick(newick)
    rank_time_tree_heterochronous(root, rng=rng)
    seq = tree_to_events(root, isochronous=False)

    # Compute distance from MRCA for every node in rank order 0..2n-2.
    all_nodes = root.iter_nodes()
    dist_from_mrca: dict[int, float] = {id(root): 0.0}
    stack = [root]
    while stack:
        nd = stack.pop()
        d = dist_from_mrca[id(nd)]
        for ch in nd.children:
            dist_from_mrca[id(ch)] = d + float(ch.dist)
            stack.append(ch)

    ranked = sorted(all_nodes, key=lambda nd: -1 if nd.rank is None else nd.rank)
    mrca_times = np.array([dist_from_mrca[id(nd)] for nd in ranked], dtype=np.float64)
    wt = np.maximum(np.diff(mrca_times), min_dt)

    last_node = ranked[-1]
    last_parent = (
        int(last_node.parent.rank)
        if (last_node.parent is not None and last_node.parent.rank is not None)
        else None
    )
    stem = max(float(root.dist), min_dt) if include_root_stem else None
    return Timetree(seq=seq, waiting_times=wt, root_stem=stem, last_parent=last_parent)


def timetree_to_tree(tt: Timetree) -> TreeNode:
    """Reconstruct a dated TreeNode hierarchy with exact continuous branch lengths."""
    if tt.seq.isochronous:
        times = tt.event_times(from_origin=True)
        root = TreeNode(name="n0", dist=float(times[0]), rank=0)
        nodes: list[TreeNode] = [root]
        open_slots: list[int] = [2]
        for step in range(1, tt.m):
            p = tt.seq.parents[step - 1]
            ch = nodes[p].add_child(name=f"n{step}", dist=float(times[step] - times[p]))
            ch.rank = step
            nodes.append(ch)
            open_slots[p] -= 1
            open_slots.append(2)
        t_end = float(times[-1])
        leaf_idx = 0
        for j, rem in enumerate(open_slots):
            for _ in range(rem):
                lf = nodes[j].add_child(
                    name=f"leaf_{leaf_idx}", dist=float(t_end - times[j])
                )
                lf.rank = tt.m
                leaf_idx += 1
        return root

    # Heterochronous: find unique remaining open parent for the forced final leaf if needed.
    times = tt.event_times(from_origin=True)
    n_nodes = 2 * tt.n_tips - 1
    nodes = [TreeNode(name=f"n{i}", dist=0.0, rank=i) for i in range(n_nodes)]
    nodes[0].dist = float(times[0])
    open_slots = [2]
    for step in range(1, tt.m):
        p = tt.seq.parents[step - 1]
        e = tt.seq.events[step - 1]
        nodes[step].dist = float(times[step] - times[p])
        nodes[p].add_child(nodes[step])
        open_slots[p] -= 1
        open_slots.append(1 + e)

    final_parent = tt.last_parent
    if final_parent is None:
        remaining = [j for j, rem in enumerate(open_slots) if rem > 0]
        if len(remaining) != 1 or open_slots[remaining[0]] != 1:
            raise ValueError(
                f"Expected exactly 1 open slot for final leaf, found {remaining}"
            )
        final_parent = remaining[0]
    nodes[-1].dist = float(times[-1] - times[final_parent])
    nodes[final_parent].add_child(nodes[-1])
    return nodes[0]


def timetree_to_newick(tt: Timetree, *, include_root_stem: bool = True) -> str:
    """Serialize a Timetree directly to a dated Newick string."""
    return tree_to_newick(timetree_to_tree(tt), include_root_stem=include_root_stem)


# ======================================================================
# Tokenization and collation for the Shape-First timing decoder
# ======================================================================


def tokenize_timetree_intervals(
    tt: Timetree,
    *,
    include_root_stem: bool = False,
    depth_norm: DepthNorm = "log2",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build per-interval structural features, waiting times, and active lineage counts.

    Returns:
        shape_tokens: (T, TIMING_SHAPE_DIM) float32 features describing each interval's
            endpoints in the ranked tree shape s (independent of waiting times Delta t).
        waiting_times: (T,) float64 strictly positive interval lengths Delta t_i.
        n_open_before: (T,) float64 active lineage counts N_{i-1} during each interval.
    """
    seq = tt.seq
    m = seq.m
    n = seq.n_tips
    log_n = math.log(n)
    _, n_open_after, depths = replay_open_lineages(seq)

    # Find forced final parent for heterochronous terminal step m.
    final_parent = tt.last_parent
    if final_parent is None and not seq.isochronous:
        open_slots = [2]
        for step in range(1, m):
            open_slots[seq.parents[step - 1]] -= 1
            open_slots.append(1 + seq.events[step - 1])
        final_parent = next(j for j, c in enumerate(open_slots) if c > 0)

    n_intervals = m + 1 if include_root_stem else m
    feats = np.zeros((n_intervals, TIMING_SHAPE_DIM), dtype=np.float32)

    row = 0
    if include_root_stem:
        # Interval 0: origin -> MRCA (branching at rank 0, 1 active lineage before MRCA).
        feats[row, 0] = 1.0  # is_root_stem
        feats[row, 1] = 0.0  # is_terminal
        feats[row, 2] = 1.0  # MRCA is a branching event
        feats[row, 3] = 0.0
        feats[row, 4] = 0.0
        feats[row, 5] = 0.0
        feats[row, 6] = 1.0 / float(n)
        feats[row, 7] = 0.0  # log(1)
        feats[row, 8] = 0.0
        feats[row, 9] = log_n
        row += 1

    # Intervals 1..m-1 correspond to events (a_i, e_i) for i = 1..m-1.
    for step in range(1, m):
        a_i = seq.parents[step - 1]
        e_i = seq.events[step - 1]
        n_before = float(n_open_after[step - 1])
        feats[row, 0] = 0.0
        feats[row, 1] = 0.0
        feats[row, 2] = float(e_i)
        feats[row, 3] = float(a_i) / float(m)
        feats[row, 4] = float(step - a_i) / float(m)
        feats[row, 5] = float(step) / float(m)
        feats[row, 6] = n_before / float(n)
        feats[row, 7] = math.log(n_before)
        feats[row, 8] = normalize_depth(float(depths[step]), n, m, depth_norm)
        feats[row, 9] = log_n
        row += 1

    # Terminal interval m: leads to the final leaf (heterochronous) or contemporaneous tips (isochronous).
    n_before_end = float(n_open_after[m - 1])
    feats[row, 0] = 0.0
    feats[row, 1] = 1.0  # is_terminal
    feats[row, 2] = -1.0  # terminal sampling
    if not seq.isochronous and final_parent is not None:
        feats[row, 3] = float(final_parent) / float(m)
        feats[row, 4] = float(m - final_parent) / float(m)
        feats[row, 8] = normalize_depth(
            float(depths[final_parent] + 1), n, m, depth_norm
        )
    feats[row, 5] = 1.0
    feats[row, 6] = n_before_end / float(n)
    feats[row, 7] = math.log(n_before_end)
    feats[row, 9] = log_n

    wt = tt.interval_waiting_times(include_root_stem=include_root_stem)
    n_open = tt.n_open_before_intervals(include_root_stem=include_root_stem)
    return feats, wt, n_open


@dataclass(frozen=True)
class TokenizedTimetreeExample:
    """Pre-tokenized timing intervals for fast DataLoader batching."""

    shape_tokens: np.ndarray  # (T, TIMING_SHAPE_DIM) float32
    waiting_times: np.ndarray  # (T,) float64
    n_open_before: np.ndarray  # (T,) float64
    n_tips: int
    include_root_stem: bool


@dataclass
class TimetreeBatch:
    """Padded batch of variable-length timetree waiting intervals."""

    shape_tokens: torch.Tensor  # (B, T_max, TIMING_SHAPE_DIM)
    waiting_times: torch.Tensor  # (B, T_max) positive float (1.0 on padding)
    n_open_before: torch.Tensor  # (B, T_max) positive float (1.0 on padding)
    step_mask: torch.Tensor  # (B, T_max) bool
    n_tips: torch.Tensor  # (B,) long
    lengths: torch.Tensor  # (B,) long
    include_root_stem: bool

    @property
    def batch_size(self) -> int:
        return int(self.n_tips.shape[0])

    @property
    def max_len(self) -> int:
        return int(self.shape_tokens.shape[1])

    def to(self, device: torch.device | str) -> TimetreeBatch:
        return TimetreeBatch(
            shape_tokens=self.shape_tokens.to(device),
            waiting_times=self.waiting_times.to(device),
            n_open_before=self.n_open_before.to(device),
            step_mask=self.step_mask.to(device),
            n_tips=self.n_tips.to(device),
            lengths=self.lengths.to(device),
            include_root_stem=self.include_root_stem,
        )


def prepare_timetree_example(
    tt: Timetree,
    *,
    include_root_stem: bool = False,
    depth_norm: DepthNorm = "log2",
) -> TokenizedTimetreeExample:
    feats, wt, n_open = tokenize_timetree_intervals(
        tt, include_root_stem=include_root_stem, depth_norm=depth_norm
    )
    return TokenizedTimetreeExample(
        shape_tokens=feats,
        waiting_times=wt,
        n_open_before=n_open,
        n_tips=tt.n_tips,
        include_root_stem=include_root_stem,
    )


def collate_timetrees(
    items: list[Timetree] | list[TokenizedTimetreeExample],
    *,
    include_root_stem: bool = False,
    depth_norm: DepthNorm = "log2",
    dtype: torch.dtype = torch.float32,
) -> TimetreeBatch:
    if len(items) == 0:
        raise ValueError("Cannot collate an empty list of timetrees")
    examples = [
        it
        if isinstance(it, TokenizedTimetreeExample)
        else prepare_timetree_example(
            it, include_root_stem=include_root_stem, depth_norm=depth_norm
        )
        for it in items
    ]
    inc_stem = examples[0].include_root_stem
    if any(ex.include_root_stem != inc_stem for ex in examples):
        raise ValueError(
            "Cannot mix include_root_stem=True and False in one TimetreeBatch"
        )

    bsz = len(examples)
    lengths = [int(ex.waiting_times.shape[0]) for ex in examples]
    max_t = max(lengths)

    shape_tokens = torch.zeros((bsz, max_t, TIMING_SHAPE_DIM), dtype=dtype)
    waiting_times = torch.ones((bsz, max_t), dtype=dtype)
    n_open_before = torch.ones((bsz, max_t), dtype=dtype)
    step_mask = torch.zeros((bsz, max_t), dtype=torch.bool)
    n_tips = torch.tensor([ex.n_tips for ex in examples], dtype=torch.long)
    lengths_t = torch.tensor(lengths, dtype=torch.long)

    for b, ex in enumerate(examples):
        t_len = lengths[b]
        shape_tokens[b, :t_len] = torch.from_numpy(ex.shape_tokens).to(dtype=dtype)
        waiting_times[b, :t_len] = torch.from_numpy(ex.waiting_times).to(dtype=dtype)
        n_open_before[b, :t_len] = torch.from_numpy(ex.n_open_before).to(dtype=dtype)
        step_mask[b, :t_len] = True

    return TimetreeBatch(
        shape_tokens=shape_tokens,
        waiting_times=waiting_times,
        n_open_before=n_open_before,
        step_mask=step_mask,
        n_tips=n_tips,
        lengths=lengths_t,
        include_root_stem=inc_stem,
    )
