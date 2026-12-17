"""Parametric phylogenetic ranked tree-shape simulators and exact likelihoods.

Provides clean event-space implementations of three parametric families for SBI
parameter-recovery validation (sbi_direction.tex Stage 0 and farmrats-models-tex):
1. Ranked Aldous beta-splitting (isochronous, beta > -2):
   Aldous (1996) / Sainudiin & Veber (2016) with uniform linear-extension ranking.
2. Heterochronous Discriminatory Coalescent (DC, discount d in [0, 1), premium p >= 0):
   from farmrats-models-tex (exact full-cherry coalescent when d = p = 0).
3. Deterministic Heterochronous Parametric Pointer model (theta in R^4):
   from sbi_direction.tex Section 4.1 (full-rank 4D Fisher information).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import gammaln

from timetreelm.events import (
    EventSequence,
    admissible_diagonal_steps,
    is_diagonal_nontrivial,
    matrix_size,
    replay_open_lineages,
)
from timetreelm.tree import TreeNode, events_to_tree

# ======================================================================
# 1. Ranked Aldous Beta-Splitting (isochronous, beta > -2)
# ======================================================================


def _aldous_split_probs(k: int, beta: float) -> np.ndarray:
    """Return Aldous beta-splitting PMF q_k^beta(i) for i = 1, ..., k - 1."""
    if k < 2:
        raise ValueError(f"Clade size k must be >= 2, got {k}")
    if beta <= -2.0:
        raise ValueError(f"beta must be > -2, got {beta}")
    i = np.arange(1, k, dtype=np.float64)
    log_w = (
        gammaln(i + beta + 1.0)
        + gammaln((k - i) + beta + 1.0)
        - gammaln(i + 1.0)
        - gammaln((k - i) + 1.0)
    )
    log_w -= np.max(log_w)
    w = np.exp(log_w)
    return w / w.sum()


def aldous_beta_sample(
    n_tips: int,
    beta: float,
    rng: np.random.Generator | None = None,
) -> EventSequence:
    """Sample an isochronous ranked tree shape from ranked Aldous beta-splitting.

    Each open internal clade of leaf count k >= 2 splits next with probability
    proportional to (k - 1), assigning a uniform valid ranking over the tree's
    internal nodes. At beta = 0 this reproduces the exact Yule / Kingman law.
    """
    if n_tips < 2:
        raise ValueError(f"n_tips must be >= 2, got {n_tips}")
    if beta <= -2.0:
        raise ValueError(f"beta must be > -2, got {beta}")
    if rng is None:
        rng = np.random.default_rng()

    # Track open clades as list of (parent_rank, clade_size) with clade_size >= 2.
    # Start with root (rank 0) having size n_tips.
    probs_cache: dict[int, np.ndarray] = {}

    def split_size(k: int) -> int:
        if k not in probs_cache:
            probs_cache[k] = _aldous_split_probs(k, beta)
        return int(rng.choice(k - 1, p=probs_cache[k])) + 1

    # Root splits immediately at rank 0.
    left_k = split_size(n_tips)
    right_k = n_tips - left_k
    open_clades: list[tuple[int, int]] = []
    if left_k >= 2:
        open_clades.append((0, left_k))
    if right_k >= 2:
        open_clades.append((0, right_k))

    parents: list[int] = []
    for rank in range(1, n_tips - 1):
        # Pick which open clade splits at this rank with prob proportional to (k - 1).
        weights = np.array([k - 1 for _, k in open_clades], dtype=np.float64)
        weights /= weights.sum()
        idx = int(rng.choice(len(open_clades), p=weights))
        parent_rank, k = open_clades.pop(idx)
        parents.append(parent_rank)

        lk = split_size(k)
        rk = k - lk
        if lk >= 2:
            open_clades.append((rank, lk))
        if rk >= 2:
            open_clades.append((rank, rk))

    return EventSequence.from_isochronous_parents(parents, n_tips=n_tips)


def aldous_beta_log_prob(seq: EventSequence, beta: float) -> float:
    """Exact log-probability of an isochronous EventSequence under ranked Aldous beta-splitting.

    Formula:
        P_beta(s) = (2^{n - 1 - c(s)} / (n - 1)!) * prod_{v in int(s)} (k_v - 1) q_{k_v}^beta(k_L(v)).
    At beta = 0, (k_v - 1) q_{k_v}^0(k_L) = 1 for all v, recovering P_Kingman identically.
    """
    if not seq.isochronous:
        raise ValueError("aldous_beta_log_prob requires an isochronous EventSequence")
    if beta <= -2.0:
        raise ValueError(f"beta must be > -2, got {beta}")

    n = seq.n_tips
    if n == 2:
        return 0.0

    root = events_to_tree(seq)
    # Post-order traversal to compute subtree leaf counts.
    order: list[TreeNode] = []
    stack = [root]
    while stack:
        node = stack.pop()
        order.append(node)
        stack.extend(node.children)

    leaf_count: dict[int, int] = {}
    probs_cache: dict[int, np.ndarray] = {}
    cherries = 0
    log_prod = 0.0

    for node in reversed(order):
        if node.is_leaf:
            leaf_count[id(node)] = 1
        else:
            c0, c1 = node.children
            k0 = leaf_count[id(c0)]
            k1 = leaf_count[id(c1)]
            k = k0 + k1
            leaf_count[id(node)] = k
            if k == 2:
                cherries += 1
            else:
                if k not in probs_cache:
                    probs_cache[k] = _aldous_split_probs(k, beta)
                q_val = float(probs_cache[k][k0 - 1])
                log_prod += math.log(k - 1) + math.log(q_val)

    return (n - 1 - cherries) * math.log(2.0) - math.lgamma(n) + log_prod


# ======================================================================
# 2. Heterochronous Discriminatory Coalescent (DC) (farmrats-models-tex)
# ======================================================================


def dc_sample(
    n_tips: int,
    discount: float,
    premium: float,
    rng: np.random.Generator | None = None,
) -> EventSequence:
    """Sample a heterochronous EventSequence from the Discriminatory Coalescent (d, p).

    Implements Equations (1)-(2) of farmrats-models-tex directly via backward-in-time
    mergers of 2n leaves (cherry sampling) and internal lineages, then converts directly
    to EventSequence in O(n).
    """
    if n_tips < 2:
        raise ValueError(f"n_tips must be >= 2, got {n_tips}")
    if not (0.0 <= discount < 1.0):
        raise ValueError(f"discount must be in [0, 1), got {discount}")
    if premium < 0.0:
        raise ValueError(f"premium must be >= 0, got {premium}")
    if rng is None:
        rng = np.random.default_rng()

    # Backward steps rank = 2n - 2 down to 0.
    # Each active internal lineage stores its creation rank; a leaf cherry merger at
    # rank r corresponds to a sampling event (e_r = -1) in the heterochronous shape,
    # whereas merging two internal lineages r1, r2 creates an internal branching node r
    # (e_r = +1) whose children in the heterochronous tree are r1 and r2!
    n_leaves = 2 * n_tips
    unfavored: list[int] = []
    favored: int | None = None

    # Record parent_of[child_rank] = parent_rank and is_branch[rank]
    parent_of: dict[int, int] = {}
    is_branch: dict[int, bool] = {}

    for rank in range(2 * n_tips - 2, -1, -1):
        w_leaf = math.comb(n_leaves, 2)
        u_cnt = len(unfavored)
        if favored is None:
            w_uu = math.comb(u_cnt, 2)
            total = w_leaf + w_uu
            u_draw = rng.random() * total
            if u_draw < w_leaf:
                # Two leaves merge -> sampling event at `rank`, becomes unfavored internal lineage
                n_leaves -= 2
                unfavored.append(rank)
                is_branch[rank] = False
            else:
                # Two unfavored internal nodes merge -> creates the first favored node!
                i, j = rng.choice(u_cnt, size=2, replace=False)
                i, j = (int(i), int(j)) if i < j else (int(j), int(i))
                c2 = unfavored.pop(j)
                c1 = unfavored.pop(i)
                parent_of[c1] = rank
                parent_of[c2] = rank
                favored = rank
                is_branch[rank] = True
        else:
            w_uu = (1.0 - discount) * math.comb(u_cnt, 2)
            w_fu = (1.0 + premium) * u_cnt
            total = w_leaf + w_uu + w_fu
            u_draw = rng.random() * total
            if u_draw < w_leaf:
                n_leaves -= 2
                unfavored.append(rank)
                is_branch[rank] = False
            elif u_draw < w_leaf + w_uu:
                i, j = rng.choice(u_cnt, size=2, replace=False)
                i, j = (int(i), int(j)) if i < j else (int(j), int(i))
                c2 = unfavored.pop(j)
                c1 = unfavored.pop(i)
                parent_of[c1] = rank
                parent_of[c2] = rank
                unfavored.append(rank)
                is_branch[rank] = True
            else:
                idx = int(rng.integers(0, u_cnt))
                c_unfav = unfavored.pop(idx)
                parent_of[favored] = rank
                parent_of[c_unfav] = rank
                favored = rank
                is_branch[rank] = True

    # Build EventSequence for steps i = 1 .. 2n - 3 (rank 0 is root, rank 2n - 2 is final leaf).
    m = 2 * n_tips - 2
    parents = tuple(parent_of[i] for i in range(1, m))
    events = tuple(1 if is_branch[i] else -1 for i in range(1, m))
    return EventSequence(
        parents=parents, events=events, n_tips=n_tips, isochronous=False
    )


def dc_log_prob(seq: EventSequence, discount: float, premium: float) -> float:
    """Exact log-probability of a heterochronous EventSequence under the DC(d, p) model.

    Evaluates Equations (1)-(2) of farmrats-models-tex directly from the event sequence
    by tracing backward from rank 2n - 2 to 0 in O(n) time without constructing F.
    """
    if seq.isochronous:
        raise ValueError("dc_log_prob requires a heterochronous EventSequence")
    if not (0.0 <= discount < 1.0):
        raise ValueError(f"discount must be in [0, 1), got {discount}")
    if premium < 0.0:
        raise ValueError(f"premium must be >= 0, got {premium}")

    n = seq.n_tips
    m = seq.m  # 2n - 2
    # Determine children of each branching node (including the forced terminal leaf at rank m).
    children: list[list[int]] = [[] for _ in range(m + 1)]
    open_counts = [2]
    for i in range(1, m):
        a = seq.parents[i - 1]
        e = seq.events[i - 1]
        children[a].append(i)
        open_counts[a] -= 1
        open_counts.append(1 + e)
    # Final leaf m attaches to the single node with open_counts[j] == 1.
    last_parent = next(j for j, c in enumerate(open_counts) if c == 1)
    children[last_parent].append(m)

    n_leaves = 2 * n
    unfavored: set[int] = set()
    favored: int | None = None
    log_p = 0.0

    for rank in range(m, -1, -1):
        w_leaf = math.comb(n_leaves, 2)
        u_cnt = len(unfavored)
        ch = children[rank]
        is_leaf_cherry = len(ch) == 0

        if favored is None:
            w_uu = math.comb(u_cnt, 2)
            denom = w_leaf + w_uu
            if is_leaf_cherry:
                log_p += math.log(w_leaf) - math.log(denom)
                n_leaves -= 2
                unfavored.add(rank)
            else:
                # Two unfavored lineages merge -> creates the favored lineage.
                log_p += -math.log(denom)
                c0, c1 = ch
                unfavored.remove(c0)
                unfavored.remove(c1)
                favored = rank
        else:
            w_uu = (1.0 - discount) * math.comb(u_cnt, 2)
            w_fu = (1.0 + premium) * u_cnt
            denom = w_leaf + w_uu + w_fu
            if is_leaf_cherry:
                log_p += math.log(w_leaf) - math.log(denom)
                n_leaves -= 2
                unfavored.add(rank)
            else:
                c0, c1 = ch
                if c0 == favored or c1 == favored:
                    log_p += math.log(1.0 + premium) - math.log(denom)
                    other = c1 if c0 == favored else c0
                    unfavored.remove(other)
                    favored = rank
                else:
                    log_p += math.log(1.0 - discount) - math.log(denom)
                    unfavored.remove(c0)
                    unfavored.remove(c1)
                    unfavored.add(rank)

    return log_p


# ======================================================================
# 3. Deterministic Heterochronous Parametric Pointer Model (sbi_direction.tex Stage 0)
# ======================================================================


def parametric_pointer_sample(
    n_tips: int,
    theta: np.ndarray | tuple[float, float, float, float],
    rng: np.random.Generator | None = None,
) -> EventSequence:
    """Sample from the 4D parametric pointer model of sbi_direction.tex Stage 0.

    Logits on active parents j in A_i:
        l_{i,j}(theta) = log D_{i-1,j} + theta_1 * (i - j) / m + theta_2 * I(D_{i-1,j} = 2)
    Diagonal sampling logit on non-trivial steps:
        eta_i(theta) = theta_0 + theta_3 * (i / m),  r(e_i = -1) = sigmoid(eta_i).
    """
    theta_arr = np.asarray(theta, dtype=np.float64)
    if theta_arr.shape != (4,):
        raise ValueError(f"Expected 4D theta, got shape {theta_arr.shape}")
    if rng is None:
        rng = np.random.default_rng()

    t0, t1, t2, t3 = theta_arr.tolist()
    m = matrix_size(n_tips, isochronous=False)
    open_counts = [2]
    n_open = 2
    parents: list[int] = []
    events: list[int] = []

    for step in range(1, m):
        active = [j for j in range(step) if open_counts[j] >= 1]
        logits = np.array(
            [
                math.log(open_counts[j])
                + t1 * ((step - j) / m)
                + t2 * (1.0 if open_counts[j] == 2 else 0.0)
                for j in active
            ],
            dtype=np.float64,
        )
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= probs.sum()
        a_step = active[int(rng.choice(len(active), p=probs))]

        allowed = admissible_diagonal_steps(step, m, n_open, isochronous=False)
        if len(allowed) == 1:
            e_step = allowed[0]
        else:
            eta = t0 + t3 * (step / m)
            p_minus = (
                1.0 / (1.0 + math.exp(-eta))
                if eta >= 0
                else math.exp(eta) / (1.0 + math.exp(eta))
            )
            e_step = -1 if rng.random() < p_minus else 1

        parents.append(a_step)
        events.append(e_step)
        open_counts[a_step] -= 1
        open_counts.append(1 + e_step)
        n_open += e_step

    return EventSequence(
        parents=tuple(parents), events=tuple(events), n_tips=n_tips, isochronous=False
    )


def parametric_pointer_log_prob(
    seq: EventSequence,
    theta: np.ndarray | tuple[float, float, float, float],
) -> float:
    """Exact log-probability under the 4D parametric pointer model."""
    if seq.isochronous:
        raise ValueError(
            "parametric_pointer_log_prob requires a heterochronous EventSequence"
        )
    theta_arr = np.asarray(theta, dtype=np.float64)
    if theta_arr.shape != (4,):
        raise ValueError(f"Expected 4D theta, got shape {theta_arr.shape}")

    t0, t1, t2, t3 = theta_arr.tolist()
    m = seq.m
    d_rows, n_open, _ = replay_open_lineages(seq)
    log_p = 0.0

    for step in range(1, m):
        a = seq.parents[step - 1]
        e = seq.events[step - 1]
        d_prev = d_rows[step - 1, :step]
        active = np.nonzero(d_prev > 0)[0]
        d_act = d_prev[active].astype(np.float64)
        logits = (
            np.log(d_act)
            + t1 * ((step - active) / m)
            + t2 * (d_act == 2.0).astype(np.float64)
        )
        max_l = float(np.max(logits))
        lse = max_l + math.log(float(np.exp(logits - max_l).sum()))
        chosen_idx = int(np.searchsorted(active, a))
        log_p += float(logits[chosen_idx]) - lse

        if is_diagonal_nontrivial(step, m, int(n_open[step - 1]), isochronous=False):
            eta = t0 + t3 * (step / m)
            if e == -1:
                log_p += (
                    -math.log1p(math.exp(-eta))
                    if eta >= 0
                    else eta - math.log1p(math.exp(eta))
                )
            else:
                log_p += (
                    -math.log1p(math.exp(eta))
                    if eta <= 0
                    else -eta - math.log1p(math.exp(-eta))
                )

    return log_p
