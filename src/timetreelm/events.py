"""Core event-level parent-pointer representation of ranked tree shapes.

Implements the 0-indexed event-rank sequence space S_n (Definition 2), open-lineage
dynamics D_{i,j} (Lemma 1), the exact neutral parent-attachment law q^neut (Theorem 3),
and the closed-form ballot-number diagonal transition distribution for fully
heterochronous trees.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def matrix_size(n_tips: int, isochronous: bool = False) -> int:
    """Return m = n - 1 (isochronous) or m = 2n - 2 (heterochronous)."""
    if n_tips < 2:
        raise ValueError(f"n_tips must be >= 2, got {n_tips}")
    return n_tips - 1 if isochronous else 2 * n_tips - 2


def sequence_length(n_tips: int, isochronous: bool = False) -> int:
    """Return event-sequence length m - 1 = n - 2 (iso) or 2n - 3 (het)."""
    return matrix_size(n_tips, isochronous) - 1


def admissible_diagonal_steps(
    step: int,
    m: int,
    n_open: int,
    isochronous: bool = False,
) -> tuple[int, ...]:
    """Return admissible diagonal increments E_i^diag(N_{i-1}) at event step i.

    Args:
        step: 1-indexed event step i in {1, ..., m - 1}.
        m: Matrix/rank bound m = n - 1 (iso) or 2n - 2 (het).
        n_open: Number of open lineages N_{i-1} = F_{i-1, i-1} entering step i.
        isochronous: Whether the tree is isochronous.
    """
    if step < 1 or step >= m:
        raise ValueError(f"step must satisfy 1 <= step <= {m - 1}, got {step}")
    if n_open < 1:
        raise ValueError(f"n_open must be >= 1, got {n_open}")
    if isochronous:
        return (1,)

    upper = m - step
    admissible: list[int] = []
    if 1 <= n_open - 1 <= upper:
        admissible.append(-1)
    if 1 <= n_open + 1 <= upper:
        admissible.append(1)
    if not admissible:
        raise ValueError(
            f"No admissible diagonal step at step={step}, m={m}, n_open={n_open}"
        )
    return tuple(admissible)


def is_diagonal_nontrivial(
    step: int,
    m: int,
    n_open: int,
    isochronous: bool = False,
) -> bool:
    """Return True iff |E_i^diag(N_{i-1})| == 2 (Lemma 2(2))."""
    if isochronous:
        return False
    return 1 <= step <= m - 3 and 2 <= n_open <= m - step - 1


@dataclass(frozen=True)
class EventSequence:
    """A valid event-level parent-pointer sequence in S_n.

    Attributes:
        parents: Tuple (a_1, ..., a_{m-1}) of 0-indexed parent ranks.
        events: Tuple (e_1, ..., e_{m-1}) of diagonal increments in {-1, +1}
            (+1 for branching, -1 for sampling; always +1 when isochronous).
        n_tips: Number of leaves n >= 2.
        isochronous: True for isochronous ranked tree shapes, False for fully
            heterochronous ranked tree shapes.
    """

    parents: tuple[int, ...]
    events: tuple[int, ...]
    n_tips: int
    isochronous: bool = False

    def __post_init__(self) -> None:
        m = matrix_size(self.n_tips, self.isochronous)
        expected_len = m - 1
        if len(self.parents) != expected_len:
            raise ValueError(
                f"Expected {expected_len} parents for n_tips={self.n_tips} "
                f"(isochronous={self.isochronous}), got {len(self.parents)}"
            )
        if len(self.events) != expected_len:
            raise ValueError(
                f"Expected {expected_len} events for n_tips={self.n_tips} "
                f"(isochronous={self.isochronous}), got {len(self.events)}"
            )

        # Replay Definition 2 in O(m) to guarantee validity.
        open_counts = [2]
        n_open = 2
        for step in range(1, m):
            a = self.parents[step - 1]
            e = self.events[step - 1]
            if not (0 <= a < step):
                raise ValueError(f"Parent a_{step}={a} out of range [0, {step - 1}]")
            if open_counts[a] < 1:
                raise ValueError(
                    f"Parent a_{step}={a} has no open lineages (D_{step - 1},{a}=0)"
                )
            allowed = admissible_diagonal_steps(step, m, n_open, self.isochronous)
            if e not in allowed:
                raise ValueError(
                    f"Event e_{step}={e} not in admissible set {allowed} "
                    f"(n_open={n_open}, m={m})"
                )
            open_counts[a] -= 1
            open_counts.append(1 + e)
            n_open += e

    @classmethod
    def from_pairs(
        cls,
        pairs: list[tuple[int, int]] | tuple[tuple[int, int], ...],
        n_tips: int,
        isochronous: bool = False,
    ) -> EventSequence:
        """Construct an EventSequence from ((a_1, e_1), ..., (a_{m-1}, e_{m-1}))."""
        if len(pairs) == 0:
            return cls(parents=(), events=(), n_tips=n_tips, isochronous=isochronous)
        parents, events = zip(*pairs, strict=True)
        return cls(
            parents=tuple(int(a) for a in parents),
            events=tuple(int(e) for e in events),
            n_tips=n_tips,
            isochronous=isochronous,
        )

    @classmethod
    def from_isochronous_parents(
        cls,
        parents: list[int] | tuple[int, ...],
        n_tips: int | None = None,
    ) -> EventSequence:
        """Construct an isochronous EventSequence from (a_1, ..., a_{n-2})."""
        parents_t = tuple(int(a) for a in parents)
        inferred_n = len(parents_t) + 2
        if n_tips is not None and n_tips != inferred_n:
            raise ValueError(
                f"n_tips={n_tips} disagrees with len(parents) + 2 = {inferred_n}"
            )
        return cls(
            parents=parents_t,
            events=(1,) * len(parents_t),
            n_tips=inferred_n,
            isochronous=True,
        )

    @property
    def m(self) -> int:
        return matrix_size(self.n_tips, self.isochronous)

    @property
    def length(self) -> int:
        return len(self.parents)

    def pairs(self) -> tuple[tuple[int, int], ...]:
        return tuple(zip(self.parents, self.events, strict=True))


def replay_open_lineages(
    seq: EventSequence,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replay open-lineage counts D_{i,j}, totals N_i = F_{i,i}, and node depths.

    Returns:
        d_rows: int64 array of shape (m, m) with d_rows[i, j] = D_{i,j} for j <= i.
        n_open: int64 array of shape (m,) with n_open[i] = N_i = F_{i,i}.
        depths: int64 array of shape (m,) with depths[0] = 0 and
            depths[i] = depths[a_i] + 1 for 1 <= i <= m - 1.
    """
    m = seq.m
    d_rows = np.zeros((m, m), dtype=np.int64)
    n_open = np.zeros(m, dtype=np.int64)
    depths = np.zeros(m, dtype=np.int64)

    d_rows[0, 0] = 2
    n_open[0] = 2
    depths[0] = 0

    for i in range(1, m):
        a = seq.parents[i - 1]
        e = seq.events[i - 1]
        d_rows[i, :i] = d_rows[i - 1, :i]
        d_rows[i, a] -= 1
        d_rows[i, i] = 1 + e
        n_open[i] = n_open[i - 1] + e
        depths[i] = depths[a] + 1

    return d_rows, n_open, depths


def enumerate_event_sequences(
    n_tips: int,
    isochronous: bool = False,
) -> list[EventSequence]:
    """Enumerate all valid event sequences in S_n (Definition 2)."""
    m = matrix_size(n_tips, isochronous)
    results: list[EventSequence] = []
    open_counts = [2]
    parents: list[int] = []
    events: list[int] = []

    def dfs(step: int, n_open: int) -> None:
        if step == m:
            results.append(
                EventSequence(
                    parents=tuple(parents),
                    events=tuple(events),
                    n_tips=n_tips,
                    isochronous=isochronous,
                )
            )
            return

        allowed_events = admissible_diagonal_steps(step, m, n_open, isochronous)
        for a in range(step):
            if open_counts[a] < 1:
                continue
            open_counts[a] -= 1
            parents.append(a)
            for e in allowed_events:
                open_counts.append(1 + e)
                events.append(e)
                dfs(step + 1, n_open + e)
                events.pop()
                open_counts.pop()
            parents.pop()
            open_counts[a] += 1

    dfs(1, 2)
    return results


def neutral_parent_probs(d_prev: np.ndarray, step: int) -> np.ndarray:
    """Return neutral attachment PMF q^neut(a_i = j | s_{<i}) = D_{i-1,j} / N_{i-1}.

    Args:
        d_prev: 1D array with entries D_{i-1, 0..step-1}.
        step: Event step i >= 1.

    Returns:
        float64 array of shape (step,) summing to 1.
    """
    counts = np.asarray(d_prev[:step], dtype=np.float64)
    total = float(counts.sum())
    if total <= 0:
        raise ValueError(f"Expected positive open lineage count, got {total}")
    return counts / total


def neutral_conditional_log_prob(seq: EventSequence) -> float:
    """Compute sum_{i=1}^{m-1} log(D_{i-1, a_i} / N_{i-1}).

    In the isochronous case this is the exact full Yule / Kingman / Tajima
    log-probability. In the heterochronous case this is the universal fixed-diagonal
    conditional log-probability log P^neut(F | e) = (n-1) log 2 - sum log F_{i-1,i-1}.
    """
    open_counts = [2]
    n_open = 2
    log_p = 0.0
    for step in range(1, seq.m):
        a = seq.parents[step - 1]
        e = seq.events[step - 1]
        log_p += math.log(open_counts[a]) - math.log(n_open)
        open_counts[a] -= 1
        open_counts.append(1 + e)
        n_open += e
    return log_p


def ballot_diagonal_log_odds(step: int, n_tips: int, n_open: int) -> float:
    """Return log(N(x, y + 1) / N(x + 1, y)) for a non-trivial heterochronous step.

    Here x = (step + n_open - 1) // 2 is the number of branching events in {0..step-1}
    and y = (step - n_open + 1) // 2 is the number of sampling events in {0..step-1}.
    The ratio simplifies without factorials to:
        ((n_open - 1) / (n_open + 1)) * ((n_tips - y) / (n_tips - 1 - x)).
    """
    m = matrix_size(n_tips, isochronous=False)
    if not is_diagonal_nontrivial(step, m, n_open, isochronous=False):
        raise ValueError(
            f"Diagonal step {step} is forced (n_tips={n_tips}, n_open={n_open})"
        )
    if (step + n_open - 1) % 2 != 0:
        raise ValueError(
            f"Parity violation: step={step} and n_open={n_open} must have opposite parity"
        )
    x = (step + n_open - 1) // 2
    y = (step - n_open + 1) // 2
    ratio = ((n_open - 1) / (n_open + 1)) * ((n_tips - y) / (n_tips - 1 - x))
    return math.log(ratio)


def ballot_diagonal_prob_minus(step: int, n_tips: int, n_open: int) -> float:
    """Return r_ballot(e_i = -1 | e_{<i}) in [0, 1] for a heterochronous step."""
    m = matrix_size(n_tips, isochronous=False)
    allowed = admissible_diagonal_steps(step, m, n_open, isochronous=False)
    if allowed == (-1,):
        return 1.0
    if allowed == (1,):
        return 0.0
    logit = ballot_diagonal_log_odds(step, n_tips, n_open)
    if logit >= 0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def ballot_diagonal_log_prob(seq: EventSequence) -> float:
    """Return sum_{i=1}^{m-1} log r_ballot(e_i | e_{<i}) (0.0 if isochronous).

    For any valid heterochronous sequence with n leaves, this equals -log C_{n-1},
    where C_{n-1} is the (n-1)-th Catalan number.
    """
    if seq.isochronous:
        return 0.0
    n_open = 2
    log_p = 0.0
    m = seq.m
    for step in range(1, m):
        e = seq.events[step - 1]
        if is_diagonal_nontrivial(step, m, n_open, isochronous=False):
            logit = ballot_diagonal_log_odds(step, seq.n_tips, n_open)
            # log sigmoid(logit) if e == -1 else log sigmoid(-logit)
            if e == -1:
                log_p += (
                    -math.log1p(math.exp(-logit))
                    if logit >= 0
                    else logit - math.log1p(math.exp(logit))
                )
            else:
                log_p += (
                    -math.log1p(math.exp(logit))
                    if logit <= 0
                    else -logit - math.log1p(math.exp(-logit))
                )
        n_open += e
    return log_p


def neutral_joint_log_prob(seq: EventSequence) -> float:
    """Return exact neutral log-probability (Yule/Kingman if iso; ballot top-down if het)."""
    return neutral_conditional_log_prob(seq) + ballot_diagonal_log_prob(seq)


def sample_neutral(
    n_tips: int,
    isochronous: bool = False,
    rng: np.random.Generator | None = None,
) -> EventSequence:
    """Sample a ranked tree shape from the exact neutral distribution in O(n) steps.

    - Isochronous: exact Yule / Kingman / Tajima / homogeneous birth-death law.
    - Heterochronous: exact uniform Dyck-path diagonal (ballot law) paired with
      the exchangeable lineage-attachment law q^neut(a_i = j | s_{<i}) = D_{i-1,j}/N_{i-1}.
    """
    if rng is None:
        rng = np.random.default_rng()
    m = matrix_size(n_tips, isochronous)
    open_counts = [2]
    n_open = 2
    parents: list[int] = []
    events: list[int] = []

    for step in range(1, m):
        # Pick one of the n_open open lineages uniformly at random.
        draw = int(rng.integers(0, n_open))
        cumulative = 0
        chosen_parent = 0
        for j, count in enumerate(open_counts):
            cumulative += count
            if draw < cumulative:
                chosen_parent = j
                break

        if isochronous:
            chosen_event = 1
        else:
            p_minus = ballot_diagonal_prob_minus(step, n_tips, n_open)
            chosen_event = -1 if rng.random() < p_minus else 1

        parents.append(chosen_parent)
        events.append(chosen_event)
        open_counts[chosen_parent] -= 1
        open_counts.append(1 + chosen_event)
        n_open += chosen_event

    return EventSequence(
        parents=tuple(parents),
        events=tuple(events),
        n_tips=n_tips,
        isochronous=isochronous,
    )
