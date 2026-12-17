"""Isochronous macroevolutionary simulators, empirical loaders, and diagnostics.

Implements fast pure-NumPy extant-only ultrametric branching-process simulators
for Trophy A (Macroevolution: answering de-la-Pena2026-dz + Maliet2018-bm):
1. CRBD (Constant-Rate Birth-Death): exact lineage-exchangeable null control
   (I_shape == 0 identically; analytical density provided with Table 1 cherry offset).
2. DD (Diversity-Dependent Diversification, Etienne et al. 2012 / de-la-Pena2026-dz):
   carrying-capacity slowdown (lineage-exchangeable waiting-time signal, I_shape == 0).
3. Protracted (Protracted Birth-Death Speciation with Extinction, Etienne & Rosindell 2012):
   incipient -> good species maturation delay (intractable full tree-shape + timing law).
4. ClaDS (ClaDS2 Heritable Lineage-Specific Diversification Rates, Maliet et al. 2019):
   each daughter independently inherits lognormal-shifted speciation rate with constant
   turnover (strong heritable ranked-shape + timing signal).

Also provides isochronous Newick / R-phylo -> Timetree conversion, monotone clock-warp
utilities, and tree-balance / branching-time adequacy statistics (Colless, Sackin, gamma).
"""

from __future__ import annotations

import heapq
import math
from collections import defaultdict
from collections.abc import Callable

import numpy as np

from timetreelm.events import (
    EventSequence,
    neutral_joint_log_prob,
    replay_open_lineages,
)
from timetreelm.timetree import Timetree
from timetreelm.tree import TreeNode, parse_newick

# ======================================================================
# Isochronous Timetree extraction, R phylo bridge, and clock warps
# ======================================================================


def tree_to_isochronous_timetree(
    root: TreeNode,
    *,
    min_dt: float = 1e-9,
    rng: np.random.Generator | None = None,
) -> Timetree:
    """Convert an ultrametric binary TreeNode into an isochronous Timetree.

    Internal nodes are ordered by root-to-node depth (breaking ties randomly while
    preserving parent < child ancestry order) to assign ranks 0..n-2. The n - 1
    waiting times are (t_1 - t_0, ..., t_{n-2} - t_{n-3}, H - t_{n-2}) where
    H is the mean crown-to-tip height.
    """
    if rng is None:
        rng = np.random.default_rng()

    all_nodes = root.iter_nodes()
    leaves = [nd for nd in all_nodes if nd.is_leaf]
    internal = [nd for nd in all_nodes if not nd.is_leaf]
    n_tips = len(leaves)
    if n_tips < 2:
        raise ValueError(f"Tree must have at least 2 leaves, got {n_tips}")
    if len(internal) != n_tips - 1:
        raise ValueError(
            f"Expected strictly binary tree with {n_tips - 1} internal nodes, got {len(internal)}"
        )

    # Compute root-to-node depths.
    depths: dict[int, float] = {id(root): 0.0}
    stack = [root]
    while stack:
        nd = stack.pop()
        d = depths[id(nd)]
        for ch in nd.children:
            depths[id(ch)] = d + float(ch.dist)
            stack.append(ch)

    crown_height = float(np.mean([depths[id(lf)] for lf in leaves]))

    # Order internal nodes strictly parent-before-child by depth (randomizing exact ties).
    by_depth: dict[float, list[TreeNode]] = defaultdict(list)
    for nd in internal:
        by_depth[depths[id(nd)]].append(nd)

    ranked_internal: list[TreeNode] = []
    placed_ids: set[int] = set()
    for d_val in sorted(by_depth.keys()):
        group = list(by_depth[d_val])
        if len(group) == 1:
            ranked_internal.append(group[0])
            placed_ids.add(id(group[0]))
            continue
        # Topological order within tied depth group, breaking independent ties randomly.
        remaining = list(group)
        while remaining:
            ready = [
                nd
                for nd in remaining
                if nd.parent is None or id(nd.parent) in placed_ids
            ]
            if not ready:
                raise RuntimeError("Cycle or unranked ancestor in tied depth group")
            perm = rng.permutation(len(ready))
            for idx in perm:
                chosen = ready[int(idx)]
                ranked_internal.append(chosen)
                placed_ids.add(id(chosen))
            ready_ids = {id(nd) for nd in ready}
            remaining = [nd for nd in remaining if id(nd) not in ready_ids]

    rank_of = {id(nd): r for r, nd in enumerate(ranked_internal)}
    parents = tuple(rank_of[id(nd.parent)] for nd in ranked_internal[1:])  # type: ignore[arg-type]
    seq = EventSequence.from_isochronous_parents(parents, n_tips=n_tips)

    node_times = np.array(
        [depths[id(nd)] for nd in ranked_internal] + [crown_height], dtype=np.float64
    )
    wt = np.maximum(np.diff(node_times), min_dt)
    return Timetree(seq=seq, waiting_times=wt, root_stem=None)


def newick_to_isochronous_timetree(
    newick: str,
    *,
    min_dt: float = 1e-9,
    rng: np.random.Generator | None = None,
) -> Timetree:
    """Parse an ultrametric binary Newick string directly into an isochronous Timetree."""
    root = parse_newick(newick)
    return tree_to_isochronous_timetree(root, min_dt=min_dt, rng=rng)


def r_phylo_to_tree(
    edge: np.ndarray,
    edge_length: np.ndarray,
    tip_labels: list[str] | None = None,
) -> TreeNode:
    """Convert an R ape::phylo edge matrix (1-indexed) into a TreeNode hierarchy."""
    edges = np.asarray(edge, dtype=np.int64)
    lengths = np.asarray(edge_length, dtype=np.float64).reshape(-1)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.shape[0] != len(lengths):
        raise ValueError(
            f"Invalid R phylo edge/length shapes: {edges.shape}, {lengths.shape}"
        )

    parents_set = set(edges[:, 0].tolist())
    children_set = set(edges[:, 1].tolist())
    roots = list(parents_set - children_set)
    if len(roots) != 1:
        raise ValueError(f"Expected 1 root node in R phylo, found {roots}")
    root_id = roots[0]

    all_ids = parents_set | children_set
    nodes: dict[int, TreeNode] = {}
    n_tips = len(children_set - parents_set)
    for nid in all_ids:
        if tip_labels is not None and 1 <= nid <= n_tips:
            name = str(tip_labels[nid - 1])
        else:
            name = f"n{nid}"
        nodes[nid] = TreeNode(name=name, dist=0.0)

    for (p_id, c_id), length in zip(edges, lengths, strict=True):
        child = nodes[int(c_id)]
        child.dist = float(length)
        nodes[int(p_id)].add_child(child)

    return nodes[root_id]


def warp_isochronous_timetree(
    tt: Timetree,
    warp_fn: Callable[[float, float], float],
    *,
    min_dt: float = 1e-9,
) -> Timetree:
    """Apply a strictly increasing monotone global clock warp to an isochronous Timetree.

    Preserves crown height H and leaves the ranked shape EventSequence bit-for-bit identical.
    """
    if not tt.seq.isochronous:
        raise ValueError("warp_isochronous_timetree requires an isochronous Timetree")
    times = tt.event_times(from_origin=False)  # [0, t_1, ..., t_{n-2}, H]
    total_h = float(times[-1])
    warped_times = np.array(
        [float(warp_fn(float(t), total_h)) for t in times], dtype=np.float64
    )
    wt = np.maximum(np.diff(warped_times), min_dt)
    return Timetree(seq=tt.seq, waiting_times=wt, root_stem=None)


# ======================================================================
# Adequacy & Tree-Balance Summary Statistics (Colless, Sackin, Pybus-Harvey gamma)
# ======================================================================


def _clade_sizes_isochronous(seq: EventSequence) -> tuple[np.ndarray, list[list[int]]]:
    """Return subtree leaf counts and children lists for every internal node 0..n-2."""
    if not seq.isochronous:
        raise ValueError("Expected an isochronous EventSequence")
    n = seq.n_tips
    m = n - 1
    children: list[list[int]] = [[] for _ in range(m)]
    for step in range(1, m):
        children[seq.parents[step - 1]].append(step)

    sizes = np.zeros(m, dtype=np.int64)
    for node in range(m - 1, -1, -1):
        ch = children[node]
        # Each internal node has degree 2; missing children are pendant leaves (size 1 each).
        n_leaves_direct = 2 - len(ch)
        sizes[node] = n_leaves_direct + sum(int(sizes[c]) for c in ch)
    return sizes, children


def colless_index(seq: EventSequence, *, normalized: bool = True) -> float:
    """Compute Colless tree-imbalance index (Yule-normalized or classic 2/((n-1)(n-2)))."""
    n = seq.n_tips
    if n <= 2:
        return 0.0
    sizes, children = _clade_sizes_isochronous(seq)
    total = 0
    for node in range(n - 1):
        ch = children[node]
        if len(ch) == 2:
            total += abs(int(sizes[ch[0]]) - int(sizes[ch[1]]))
        elif len(ch) == 1:
            total += abs(int(sizes[ch[0]]) - 1)
        # len(ch) == 0 is a cherry (1 vs 1 -> |1 - 1| = 0)
    if not normalized:
        return float(total)
    return float(2.0 * total) / float((n - 1) * (n - 2))


def sackin_index(seq: EventSequence, *, normalized: bool = True) -> float:
    """Compute Sackin tree-imbalance index (sum of leaf depths, optionally normalized)."""
    n = seq.n_tips
    if n <= 2:
        return float(n)
    _, _, depths = replay_open_lineages(seq)
    open_slots = [2] * (n - 1)
    for step in range(1, n - 1):
        open_slots[seq.parents[step - 1]] -= 1
    total = 0.0
    for node, rem in enumerate(open_slots):
        if rem > 0:
            total += rem * float(depths[node] + 1)
    if not normalized:
        return total
    # Yule expected Sackin = 2*n*(H_n - 1); normalize by n*log(n) or return ratio.
    h_n = sum(1.0 / k for k in range(1, n + 1))
    return total / (2.0 * n * (h_n - 1.0))


def pybus_harvey_gamma(tt: Timetree) -> float:
    """Compute Pybus & Harvey (2000) gamma statistic for waiting-time slowdown (<0) vs burst (>0)."""
    if not tt.seq.isochronous:
        raise ValueError("pybus_harvey_gamma requires an isochronous Timetree")
    n = tt.n_tips
    if n < 4:
        return 0.0
    g = tt.waiting_times  # length n - 1; g[k] has k + 2 active lineages (k = 0..n-2).
    k_vec = np.arange(2, n + 1, dtype=np.float64)
    t_total = float(np.sum(k_vec * g))
    cum_kg = np.cumsum(k_vec[:-1] * g[:-1])  # sums for i = 2..n-1
    mean_cum = float(np.mean(cum_kg))
    return (mean_cum - 0.5 * t_total) / (t_total * math.sqrt(1.0 / (12.0 * (n - 2))))


def cherry_count(seq: EventSequence) -> int:
    """Count cherries c(F) = #{j : D_{n-2, j} = 2} in an isochronous ranked tree shape."""
    if not seq.isochronous:
        raise ValueError("cherry_count requires an isochronous EventSequence")
    open_counts, _, _ = replay_open_lineages(seq)
    return int(np.sum(open_counts[-1] == 2))


# ======================================================================
# Fast Pure-NumPy Isochronous Macroevolutionary Simulators
# ======================================================================


def _prune_extant_isochronous(
    parent: list[int],
    left: list[int],
    right: list[int],
    split_time: list[float],
    extant_leaves: list[int],
    stop_time: float,
    min_dt: float = 1e-9,
) -> Timetree | None:
    """Prune extinct lineages and extract crown-rooted isochronous Timetree.

    Returns None if the two crown subtrees do not both have extant descendants.
    """
    n_tips = len(extant_leaves)
    n_raw = len(parent)
    is_extant = [False] * n_raw
    for u in extant_leaves:
        is_extant[u] = True

    rep = [-1] * n_raw
    kept_children: dict[int, tuple[int, int]] = {}
    for u in range(n_raw - 1, -1, -1):
        lch = left[u]
        rch = right[u]
        if lch == -1:
            if is_extant[u]:
                rep[u] = u
        else:
            rl = rep[lch]
            rr = rep[rch]
            if rl != -1 and rr != -1:
                rep[u] = u
                kept_children[u] = (rl, rr)
            elif rl != -1:
                rep[u] = rl
            elif rr != -1:
                rep[u] = rr

    # Require root node 0 to remain the crown MRCA (both initial crown lineages survived).
    if rep[0] != 0 or 0 not in kept_children:
        return None

    kept_internal: list[int] = []
    kept_parent: dict[int, int] = {0: -1}
    stack = [0]
    while stack:
        u = stack.pop()
        if u in kept_children:
            kept_internal.append(u)
            c1, c2 = kept_children[u]
            kept_parent[c1] = u
            kept_parent[c2] = u
            stack.append(c1)
            stack.append(c2)

    if len(kept_internal) != n_tips - 1:
        return None

    kept_internal.sort(key=lambda u: (split_time[u], u))
    rank_of = {u: r for r, u in enumerate(kept_internal)}
    parents = tuple(rank_of[kept_parent[u]] for u in kept_internal[1:])
    seq = EventSequence.from_isochronous_parents(parents, n_tips=n_tips)

    times = np.array(
        [split_time[u] for u in kept_internal] + [stop_time], dtype=np.float64
    )
    wt = np.maximum(np.diff(times), min_dt)
    return Timetree(seq=seq, waiting_times=wt, root_stem=None)


def simulate_crbd(
    lam: float,
    turnover: float,
    n_tips: int,
    *,
    max_trials: int = 500,
    max_events: int = 500_000,
    rng: np.random.Generator | None = None,
) -> Timetree:
    """Simulate a crown-conditioned Constant-Rate Birth-Death (CRBD) extant timetree.

    Starts with 2 crown lineages at t = 0, stops at first reaching n_tips extant
    lineages plus one final exponential waiting interval Exp(n * (lam + mu)) (GSA/TreeSim
    taxa-conditioned convention), and requires both crown subtrees to survive.
    """
    if lam <= 0.0 or not (0.0 <= turnover < 1.0) or n_tips < 2:
        raise ValueError("Invalid CRBD parameters")
    if rng is None:
        rng = np.random.default_rng()

    mu = turnover * lam
    rate_per_lin = lam + mu
    p_birth = lam / rate_per_lin

    for _ in range(max_trials):
        # Crown node 0 splits at t = 0 into lineages 1 and 2.
        parent = [-1, 0, 0]
        left = [1, -1, -1]
        right = [2, -1, -1]
        split_time = [0.0, 0.0, 0.0]
        active = [1, 2]
        t = 0.0
        n_ev = 0

        while len(active) > 0 and len(active) < n_tips and n_ev < max_events:
            k = len(active)
            t += float(rng.exponential(1.0 / (k * rate_per_lin)))
            n_ev += 1

            idx = int(rng.integers(k))
            u = active[idx]
            active[idx] = active[-1]
            active.pop()

            if float(rng.random()) < p_birth:
                split_time[u] = t
                c1 = len(parent)
                c2 = c1 + 1
                parent.append(u)
                parent.append(u)
                left.append(-1)
                left.append(-1)
                right.append(-1)
                right.append(-1)
                split_time.append(t)
                split_time.append(t)
                left[u] = c1
                right[u] = c2
                active.append(c1)
                active.append(c2)

        if len(active) == n_tips:
            t += float(rng.exponential(1.0 / (n_tips * rate_per_lin)))
            tt = _prune_extant_isochronous(parent, left, right, split_time, active, t)
            if tt is not None:
                return tt

    raise RuntimeError(
        f"CRBD simulation failed to reach {n_tips} extant tips (lam={lam}, turnover={turnover})"
    )


def simulate_dd(
    lam0: float,
    turnover: float,
    sat_frac: float,
    n_tips: int,
    *,
    max_trials: int = 500,
    max_events: int = 500_000,
    rng: np.random.Generator | None = None,
) -> Timetree:
    """Simulate a crown-conditioned Diversity-Dependent (DD) extant timetree.

    Linear carrying-capacity slowdown parameterized by equilibrium saturation fraction
    sat_frac = n_tips / K_eq in (0, 1), where K_eq = K_cap * (1 - turnover) is the
    diversity-dependent equilibrium (lambda(K_eq) = mu):
        K_cap = n_tips / (sat_frac * (1 - turnover)),
        lambda(N) = max(0, lam0 * (1 - N / K_cap)),   mu = turnover * lam0.
    This guarantees lambda(N) > mu for all N <= n_tips (approaching equilibrium as
    sat_frac -> 1), avoiding impossible subcritical barriers when turnover > 0.
    """
    if (
        lam0 <= 0.0
        or not (0.0 <= turnover < 0.8)
        or not (0.05 <= sat_frac < 1.0)
        or n_tips < 2
    ):
        raise ValueError("Invalid DD parameters")
    if rng is None:
        rng = np.random.default_rng()

    k_cap = float(n_tips) / (sat_frac * (1.0 - turnover))
    mu = turnover * lam0

    for _ in range(max_trials):
        parent = [-1, 0, 0]
        left = [1, -1, -1]
        right = [2, -1, -1]
        split_time = [0.0, 0.0, 0.0]
        active = [1, 2]
        t = 0.0
        n_ev = 0

        while len(active) > 0 and len(active) < n_tips and n_ev < max_events:
            k = len(active)
            lam_k = max(0.0, lam0 * (1.0 - float(k) / k_cap))
            r_tot = k * (lam_k + mu)
            if r_tot <= 0.0:
                break
            t += float(rng.exponential(1.0 / r_tot))
            n_ev += 1

            idx = int(rng.integers(k))
            u = active[idx]
            active[idx] = active[-1]
            active.pop()

            if float(rng.random()) < (lam_k / (lam_k + mu)):
                split_time[u] = t
                c1 = len(parent)
                c2 = c1 + 1
                parent.append(u)
                parent.append(u)
                left.append(-1)
                left.append(-1)
                right.append(-1)
                right.append(-1)
                split_time.append(t)
                split_time.append(t)
                left[u] = c1
                right[u] = c2
                active.append(c1)
                active.append(c2)

        if len(active) == n_tips:
            lam_end = max(1e-6 * lam0, lam0 * (1.0 - float(n_tips) / k_cap))
            t += float(rng.exponential(1.0 / (n_tips * (lam_end + mu))))
            tt = _prune_extant_isochronous(parent, left, right, split_time, active, t)
            if tt is not None:
                return tt

    raise RuntimeError(
        f"DD simulation failed to reach {n_tips} extant tips (lam0={lam0}, sat_frac={sat_frac})"
    )


def simulate_protracted(
    b1: float,
    turnover: float,
    comp_ratio: float,
    n_tips: int,
    *,
    max_trials: int = 500,
    max_events: int = 500_000,
    rng: np.random.Generator | None = None,
) -> Timetree:
    """Simulate a Protracted Birth-Death (PBD) extant species timetree (Etienne & Rosindell 2012).

    - Good species initiate incipient lineages at rate b1 and go extinct at mu = turnover * b1.
    - Incipient lineages initiate incipient lineages at rate b2 = b1, complete into good species
      at rate lam2 = comp_ratio * b1, and go extinct at mu = turnover * b1.
    - Starts at crown t = 0 with 2 good species; stops when n_tips good species are extant
      (plus final exponential interval) and returns the reconstructed extant good-species tree.
    """
    if b1 <= 0.0 or not (0.0 <= turnover < 0.85) or comp_ratio <= 0.0 or n_tips < 2:
        raise ValueError("Invalid Protracted parameters")
    if rng is None:
        rng = np.random.default_rng()

    mu = turnover * b1
    lam2 = comp_ratio * b1

    for _ in range(max_trials):
        parent = [-1, 0, 0]
        left = [1, -1, -1]
        right = [2, -1, -1]
        split_time = [0.0, 0.0, 0.0]

        good = [1, 2]
        incip: list[int] = []
        t = 0.0
        n_ev = 0

        while (good or incip) and len(good) < n_tips and n_ev < max_events:
            ng = len(good)
            ni = len(incip)
            r_bg = b1 * ng
            r_mg = mu * ng
            r_bi = b1 * ni
            r_comp = lam2 * ni
            r_mi = mu * ni
            r_tot = r_bg + r_mg + r_bi + r_comp + r_mi
            if r_tot <= 0.0:
                break

            t += float(rng.exponential(1.0 / r_tot))
            n_ev += 1
            draw = float(rng.random()) * r_tot

            if draw < r_bg:
                # Good species initiates an incipient daughter (parent stays good).
                idx = int(rng.integers(ng))
                u = good[idx]
                good[idx] = good[-1]
                good.pop()
                split_time[u] = t
                c1 = len(parent)
                c2 = c1 + 1
                parent.append(u)
                parent.append(u)
                left.append(-1)
                left.append(-1)
                right.append(-1)
                right.append(-1)
                split_time.append(t)
                split_time.append(t)
                left[u] = c1
                right[u] = c2
                good.append(c1)
                incip.append(c2)
            elif draw < r_bg + r_mg:
                # Good species goes extinct.
                idx = int(rng.integers(ng))
                good[idx] = good[-1]
                good.pop()
            elif draw < r_bg + r_mg + r_bi:
                # Incipient lineage initiates another incipient lineage.
                idx = int(rng.integers(ni))
                u = incip[idx]
                incip[idx] = incip[-1]
                incip.pop()
                split_time[u] = t
                c1 = len(parent)
                c2 = c1 + 1
                parent.append(u)
                parent.append(u)
                left.append(-1)
                left.append(-1)
                right.append(-1)
                right.append(-1)
                split_time.append(t)
                split_time.append(t)
                left[u] = c1
                right[u] = c2
                incip.append(c1)
                incip.append(c2)
            elif draw < r_bg + r_mg + r_bi + r_comp:
                # Incipient lineage completes speciation -> becomes a good species!
                idx = int(rng.integers(ni))
                u = incip[idx]
                incip[idx] = incip[-1]
                incip.pop()
                good.append(u)
            else:
                # Incipient lineage goes extinct.
                idx = int(rng.integers(ni))
                incip[idx] = incip[-1]
                incip.pop()

        if len(good) == n_tips:
            r_end = (b1 + mu) * len(good) + (b1 + lam2 + mu) * len(incip)
            t += float(rng.exponential(1.0 / max(r_end, 1e-12)))
            tt = _prune_extant_isochronous(parent, left, right, split_time, good, t)
            if tt is not None:
                return tt

    raise RuntimeError(
        f"Protracted simulation failed to reach {n_tips} good tips "
        f"(b1={b1}, turnover={turnover}, comp_ratio={comp_ratio})"
    )


def simulate_clads(
    lam0: float,
    sigma: float,
    alpha_clads: float,
    turnover: float,
    n_tips: int,
    *,
    max_rate_ratio: float = 1e4,
    max_trials: int = 500,
    max_events: int = 500_000,
    rng: np.random.Generator | None = None,
) -> Timetree:
    """Simulate a crown-conditioned ClaDS2 extant timetree (Maliet, Hartig & Morlon 2019).

    Matches OdileMaliet/ClaDS `sim_ClaDS.R` with `new_lamb_law="lognormal*shift"` and
    `new_mu_law="turnover"`:
    - At each speciation event of a lineage with rate lambda_p, each of the 2 daughters
      independently inherits lambda_c ~ LogNormal(log(lambda_p * alpha_clads), sigma)
      and mu_c = turnover * lambda_c.
    - Stops upon reaching n_tips extant lineages plus one final exponential interval
      Exp(sum_alive (lambda_i + mu_i)) and requires both crown subtrees to survive.
    """
    if (
        lam0 <= 0.0
        or sigma < 0.0
        or alpha_clads <= 0.0
        or not (0.0 <= turnover < 0.95)
        or n_tips < 2
    ):
        raise ValueError("Invalid ClaDS parameters")
    if rng is None:
        rng = np.random.default_rng()

    log_alpha = math.log(alpha_clads)
    min_lam = lam0 / max_rate_ratio
    max_lam = lam0 * max_rate_ratio
    p_birth = 1.0 / (1.0 + turnover)  # constant across all lineages in ClaDS2!
    rate_mult = 1.0 + turnover

    for _ in range(max_trials):
        parent = [-1, 0, 0]
        left = [1, -1, -1]
        right = [2, -1, -1]
        split_time = [0.0, 0.0, 0.0]

        # Crown split at t = 0: both initial daughter lineages inherit shifted rates.
        lam_c1 = float(
            np.clip(
                lam0 * math.exp(log_alpha + sigma * float(rng.standard_normal())),
                min_lam,
                max_lam,
            )
        )
        lam_c2 = float(
            np.clip(
                lam0 * math.exp(log_alpha + sigma * float(rng.standard_normal())),
                min_lam,
                max_lam,
            )
        )
        active = [1, 2]
        active_lams = [lam_c1, lam_c2]
        sum_lam = lam_c1 + lam_c2
        t = 0.0
        n_ev = 0

        while len(active) > 0 and len(active) < n_tips and n_ev < max_events:
            total_rate = rate_mult * sum_lam
            if total_rate <= 0.0:
                break
            t += float(rng.exponential(1.0 / total_rate))
            n_ev += 1

            # Pick active lineage proportional to its speciation rate lambda_i.
            target = float(rng.random()) * sum_lam
            acc = 0.0
            chosen_idx = len(active) - 1
            for i, li in enumerate(active_lams):
                acc += li
                if acc >= target:
                    chosen_idx = i
                    break

            u = active[chosen_idx]
            lam_u = active_lams[chosen_idx]
            sum_lam -= lam_u
            active[chosen_idx] = active[-1]
            active.pop()
            active_lams[chosen_idx] = active_lams[-1]
            active_lams.pop()

            if float(rng.random()) < p_birth:
                split_time[u] = t
                c1 = len(parent)
                c2 = c1 + 1
                parent.append(u)
                parent.append(u)
                left.append(-1)
                left.append(-1)
                right.append(-1)
                right.append(-1)
                split_time.append(t)
                split_time.append(t)
                left[u] = c1
                right[u] = c2

                l1 = float(
                    np.clip(
                        lam_u
                        * math.exp(log_alpha + sigma * float(rng.standard_normal())),
                        min_lam,
                        max_lam,
                    )
                )
                l2 = float(
                    np.clip(
                        lam_u
                        * math.exp(log_alpha + sigma * float(rng.standard_normal())),
                        min_lam,
                        max_lam,
                    )
                )
                active.append(c1)
                active.append(c2)
                active_lams.append(l1)
                active_lams.append(l2)
                sum_lam += l1 + l2

        if len(active) == n_tips and sum_lam > 0.0:
            t += float(rng.exponential(1.0 / (rate_mult * sum_lam)))
            tt = _prune_extant_isochronous(parent, left, right, split_time, active, t)
            if tt is not None:
                return tt

    raise RuntimeError(
        f"ClaDS simulation failed to reach {n_tips} extant tips "
        f"(lam0={lam0}, sigma={sigma}, alpha={alpha_clads}, turnover={turnover})"
    )


def simulate_ads(
    lam0: float,
    phi_s: float,
    turnover: float,
    n_tips: int,
    *,
    symmetric: bool = False,
    max_trials: int = 500,
    max_events: int = 500_000,
    rng: np.random.Generator | None = None,
) -> Timetree:
    """Simulate a crown-conditioned Age-Dependent Speciation (ADS) extant timetree.

    Implements the non-Markovian Weibull Bellman-Harris branching process of
    Hagen, Hartmann, Steel & Stadler (Syst. Biol. 2015; TreeSimGM):
    - Speciation waiting times follow Weibull(shape=phi_s, scale=beta_s) parameterized
      by mean speciation time theta_s = 1 / lam0 = beta_s * Gamma(1 + 1 / phi_s).
      Values phi_s < 1 yield decreasing speciation hazard with species age and
      empirically imbalanced trees (approaching PDA as phi_s -> 0); phi_s = 1
      reduces identically to CRBD.
    - Extinction follows a constant-rate exponential process with rate mu = turnover * lam0.
    - Under the default asymmetric (peripatric) mode, one daughter resets to age 0 while
      the mother retains her current age; under symmetric (allopatric) mode both daughters
      reset to age 0.
    - Stops upon reaching n_tips extant lineages at the next scheduled event time
      (exact match to CRBD/DD/Protracted/ClaDS stopping convention).
    """
    if (
        lam0 <= 0.0
        or not (0.15 <= phi_s <= 3.0)
        or not (0.0 <= turnover < 0.90)
        or n_tips < 2
    ):
        raise ValueError(
            f"Invalid ADS parameters (lam0={lam0}, phi_s={phi_s}, turnover={turnover}, n_tips={n_tips})"
        )
    if rng is None:
        rng = np.random.default_rng()

    log_beta = -math.lgamma(1.0 + 1.0 / phi_s) - math.log(lam0)
    beta_s = math.exp(log_beta)
    inv_phi = 1.0 / phi_s
    mu = turnover * lam0

    def _draw_next_spec_time(birth_t: float, cur_age: float) -> float:
        e_draw = float(rng.exponential(1.0))
        if cur_age <= 0.0:
            log_next_age = log_beta + math.log(max(e_draw, 1e-300)) * inv_phi
        else:
            h_cur = (cur_age / beta_s) ** phi_s
            log_next_age = log_beta + math.log(h_cur + e_draw) * inv_phi
        if log_next_age > 50.0:
            return math.inf
        return birth_t + math.exp(log_next_age)

    def _draw_ext_time(cur_t: float) -> float:
        if mu <= 0.0:
            return math.inf
        return cur_t + float(rng.exponential(1.0 / mu))

    for _ in range(max_trials):
        parent = [-1, 0, 0]
        left = [1, -1, -1]
        right = [2, -1, -1]
        split_time = [0.0, 0.0, 0.0]

        # Priority queue entries: (event_time, node_id, is_birth, birth_time, ext_time)
        heap: list[tuple[float, int, bool, float, float]] = []
        for u in (1, 2):
            ts = _draw_next_spec_time(0.0, 0.0)
            te = _draw_ext_time(0.0)
            if ts <= te:
                heapq.heappush(heap, (ts, u, True, 0.0, te))
            else:
                heapq.heappush(heap, (te, u, False, 0.0, te))

        n_ev = 0
        while heap and len(heap) < n_tips and n_ev < max_events:
            t, u, is_birth, birth_u, te_u = heapq.heappop(heap)
            if not math.isfinite(t):
                break
            n_ev += 1

            if is_birth:
                split_time[u] = t
                c1 = len(parent)
                c2 = c1 + 1
                parent.append(u)
                parent.append(u)
                left.append(-1)
                left.append(-1)
                right.append(-1)
                right.append(-1)
                split_time.append(t)
                split_time.append(t)
                left[u] = c1
                right[u] = c2

                # Daughter c1 always starts at age 0.
                ts1 = _draw_next_spec_time(t, 0.0)
                te1 = _draw_ext_time(t)
                if ts1 <= te1:
                    heapq.heappush(heap, (ts1, c1, True, t, te1))
                else:
                    heapq.heappush(heap, (te1, c1, False, t, te1))

                # Daughter c2: inherits mother's age under asymmetric mode, or resets to 0.
                if symmetric:
                    ts2 = _draw_next_spec_time(t, 0.0)
                    te2 = _draw_ext_time(t)
                    b2 = t
                else:
                    b2 = birth_u
                    ts2 = _draw_next_spec_time(b2, t - b2)
                    te2 = te_u  # memoryless exponential extinction
                if ts2 <= te2:
                    heapq.heappush(heap, (ts2, c2, True, b2, te2))
                else:
                    heapq.heappush(heap, (te2, c2, False, b2, te2))

        if len(heap) == n_tips and math.isfinite(heap[0][0]):
            t_stop = heap[0][0]
            extant = [item[1] for item in heap]
            tt = _prune_extant_isochronous(
                parent, left, right, split_time, extant, t_stop
            )
            if tt is not None:
                return tt

    raise RuntimeError(
        f"ADS simulation failed to reach {n_tips} extant tips "
        f"(lam0={lam0}, phi_s={phi_s}, turnover={turnover})"
    )


# ======================================================================
# Exact Analytical Isochronous Yule / CRBD Density & Table 1 Cherry Offset
# ======================================================================


def yule_unlabeled_timetree_log_density(
    tt: Timetree,
    *,
    lam: float,
) -> float:
    """Exact log-density of an unlabeled crown-conditioned Yule (mu = 0) timetree.

    Under pure birth (turnover = 0) stopped at n extant tips + final Exp(n * lam):
    - Ranked shape s has exact Kingman/Yule PMF P_Yule(s) = 2^{n - 1 - c(s)} / (n - 1)!.
    - Waiting times Delta t_k (k = 1..n-1) are independent Exp((k + 1) * lam).
    """
    if not tt.seq.isochronous or lam <= 0.0:
        raise ValueError(
            "yule_unlabeled_timetree_log_density requires isochronous Timetree and lam > 0"
        )
    n = tt.n_tips
    lp_shape = neutral_joint_log_prob(tt.seq)
    k_vec = np.arange(2, n + 1, dtype=np.float64)
    rates = k_vec * lam
    lp_timing = float(np.sum(np.log(rates) - rates * tt.waiting_times))
    return lp_shape + lp_timing


def yule_labeled_timetree_log_density(
    tt: Timetree,
    *,
    lam: float,
) -> float:
    """Exact log-density of a labeled crown-conditioned Yule timetree (Table 1 of sbi_direction.tex).

    Differs from unlabeled density by Delta_aut = log(n!) - c(F) * log(2), where c(F)
    is the cherry count of the ranked tree shape.
    """
    n = tt.n_tips
    c = cherry_count(tt.seq)
    delta_aut = math.lgamma(n + 1) - c * math.log(2.0)
    return yule_unlabeled_timetree_log_density(tt, lam=lam) - delta_aut
