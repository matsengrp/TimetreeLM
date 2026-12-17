"""Fast pure-NumPy Gillespie phylodynamic simulators (BD, BDEI, BDSS) and utilities.

Implements the three compartmental birth-death models from Voznica et al. (2022)
(PhyloDeep) without requiring ete3:
- BD: constant-rate birth-death with incomplete sampling
- BDEI: birth-death with exposed-infectious latency period
- BDSS: birth-death with two-class superspreading (normal + superspreader)

Each simulation returns a SimulatedTimetree containing both the heterochronous
EventSequence (ranked tree shape) and exact continuous event times / Newick
serialization, enabling both ranked-shape SBI (Track A) and full-timetree NLE
(Track B). Also provides exact monotone clock-warping utilities for testing
timescale invariance and exact constant-rate BD analytical timetree densities.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from timetreelm.events import EventSequence
from timetreelm.tree import TreeNode, parse_newick

# PhyloDeep LARGE-regime prior bounds (Voznica et al., Nat Commun 2022).
PHYLODEEP_LARGE_TIPS = (200, 500)
PHYLODEEP_SMALL_TIPS = (50, 199)

PHYLODEEP_R0_BOUNDS = (1.0, 5.0)
PHYLODEEP_INFECTIOUS_PERIOD_BOUNDS = (1.0, 10.0)
PHYLODEEP_SAMPLING_PROBA_BOUNDS = (0.01, 1.0)
PHYLODEEP_INCUBATION_RATIO_BOUNDS = (0.2, 5.0)  # incubation_period / infectious_period
PHYLODEEP_X_TRANSMISSION_BOUNDS = (3.0, 10.0)
PHYLODEEP_FRACTION_SS_BOUNDS = (0.05, 0.20)


@dataclass(frozen=True)
class SimulatedTimetree:
    """Pruned reconstructed timetree from a continuous-time birth-death process.

    Attributes:
        seq: Heterochronous EventSequence of the reconstructed binary tree.
        event_times: Strictly increasing times (t_0, t_1, ..., t_{2n-2}) measured
            from the epidemic origin (t = 0). t_0 >= 0 is the MRCA time (root stem).
        last_parent: Parent rank a_{2n-2} of the forced final leaf (rank 2n - 2).
        origin_time: Total simulation stop time (equals event_times[-1]).
        n_trials: Number of Gillespie attempts needed to reach n_tips sampled tips.
    """

    seq: EventSequence
    event_times: np.ndarray
    last_parent: int
    origin_time: float
    n_trials: int = 1

    @property
    def n_tips(self) -> int:
        return self.seq.n_tips

    @property
    def root_stem(self) -> float:
        return float(self.event_times[0])

    @property
    def waiting_times(self) -> np.ndarray:
        """Strictly positive inter-event waiting times Delta t_i = t_i - t_{i-1}."""
        return np.diff(self.event_times)

    def to_tree(self) -> TreeNode:
        """Build a TreeNode hierarchy with exact continuous branch lengths."""
        n_nodes = 2 * self.n_tips - 1
        nodes = [TreeNode(name=f"n{i}", dist=0.0, rank=i) for i in range(n_nodes)]
        nodes[0].dist = float(self.event_times[0])
        for step in range(1, self.seq.m):
            p = self.seq.parents[step - 1]
            nodes[step].dist = float(self.event_times[step] - self.event_times[p])
            nodes[p].add_child(nodes[step])
        # Attach forced final leaf (rank 2n - 2).
        final_idx = n_nodes - 1
        nodes[final_idx].dist = float(
            self.event_times[final_idx] - self.event_times[self.last_parent]
        )
        nodes[self.last_parent].add_child(nodes[final_idx])
        return nodes[0]

    def to_newick(self, include_root_stem: bool = True) -> str:
        """Serialize the timetree to a Newick string (PhyloDeep-compatible)."""
        return tree_to_newick(self.to_tree(), include_root_stem=include_root_stem)


def tree_to_newick(root: TreeNode, include_root_stem: bool = True) -> str:
    """Serialize a TreeNode hierarchy into a standard Newick string iteratively."""
    # Iterative post-order serialization to avoid recursion limits on large trees.
    parts: dict[int, str] = {}
    stack: list[tuple[TreeNode, bool]] = [(root, False)]
    while stack:
        node, visited = stack.pop()
        if visited:
            label = node.name if node.name else ""
            if node.is_leaf:
                parts[id(node)] = f"{label}:{node.dist:.15g}"
            else:
                child_str = ",".join(parts[id(c)] for c in node.children)
                if node is root and not include_root_stem:
                    parts[id(node)] = f"({child_str}){label}"
                else:
                    parts[id(node)] = f"({child_str}){label}:{node.dist:.15g}"
        else:
            stack.append((node, True))
            for c in reversed(node.children):
                stack.append((c, False))
    return parts[id(root)] + ";"


def _prune_and_build_timetree(
    parent: list[int],
    left: list[int],
    right: list[int],
    stop_time: list[float],
    sampled: list[bool],
    n_tips: int,
    origin_time: float,
    n_trials: int,
) -> SimulatedTimetree:
    """Prune unsampled lineages and extract (EventSequence, event_times) in O(N + n log n)."""
    n_raw = len(parent)
    # Post-order pass (node indices are strictly increasing from parent to child).
    # rep[u] = index of the retained descendant node representing subtree u, or -1 if empty.
    rep = [-1] * n_raw
    kept_children: dict[int, tuple[int, int]] = {}

    for u in range(n_raw - 1, -1, -1):
        lch = left[u]
        rch = right[u]
        if lch == -1:
            if sampled[u]:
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

    root_id = rep[0]
    if root_id == -1:
        raise RuntimeError("No sampled tips found when pruning simulated tree")

    # Collect retained nodes and their reconstructed parent pointers.
    kept_nodes: list[int] = []
    kept_parent: dict[int, int] = {root_id: -1}
    stack = [root_id]
    while stack:
        u = stack.pop()
        kept_nodes.append(u)
        if u in kept_children:
            c1, c2 = kept_children[u]
            kept_parent[c1] = u
            kept_parent[c2] = u
            stack.append(c1)
            stack.append(c2)

    expected_nodes = 2 * n_tips - 1
    if len(kept_nodes) != expected_nodes:
        raise RuntimeError(
            f"Expected {expected_nodes} pruned nodes for {n_tips} tips, got {len(kept_nodes)}"
        )

    # Sort kept nodes by exact continuous event time (tie-break by raw node index,
    # which guarantees parent < child even under float rounding).
    kept_nodes.sort(key=lambda u: (stop_time[u], u))
    rank_of = {u: r for r, u in enumerate(kept_nodes)}

    event_times = np.array([stop_time[u] for u in kept_nodes], dtype=np.float64)
    # Ensure strictly increasing event_times against any sub-ulp tie.
    for i in range(1, len(event_times)):
        if event_times[i] <= event_times[i - 1]:
            event_times[i] = np.nextafter(event_times[i - 1], np.inf)

    parents_list: list[int] = []
    events_list: list[int] = []
    for r in range(1, expected_nodes - 1):
        u = kept_nodes[r]
        parents_list.append(rank_of[kept_parent[u]])
        events_list.append(1 if u in kept_children else -1)

    last_node = kept_nodes[-1]
    last_parent_rank = rank_of[kept_parent[last_node]]

    seq = EventSequence(
        parents=tuple(parents_list),
        events=tuple(events_list),
        n_tips=n_tips,
        isochronous=False,
    )
    return SimulatedTimetree(
        seq=seq,
        event_times=event_times,
        last_parent=last_parent_rank,
        origin_time=origin_time,
        n_trials=n_trials,
    )


def simulate_bd(
    r0: float,
    infectious_period: float,
    sampling_proba: float,
    n_tips: int,
    *,
    max_trials: int = 500,
    max_events: int = 500_000,
    rng: np.random.Generator | None = None,
) -> SimulatedTimetree:
    """Simulate a constant-rate Birth-Death (BD) reconstructed timetree.

    Matches PhyloDeep's TreeGen_BD_refactored.py exactly:
    - removal_rate gamma = 1 / infectious_period
    - transmission_rate lambda = r0 * gamma
    - starts with 1 infectious lineage at t = 0
    - stops immediately when n_tips lineages have been sampled upon removal.
    """
    if r0 <= 0.0 or infectious_period <= 0.0:
        raise ValueError("r0 and infectious_period must be positive")
    if not (0.0 < sampling_proba <= 1.0):
        raise ValueError(f"sampling_proba must be in (0, 1], got {sampling_proba}")
    if n_tips < 2:
        raise ValueError(f"n_tips must be >= 2, got {n_tips}")
    if rng is None:
        rng = np.random.default_rng()

    gamma = 1.0 / infectious_period
    lam = r0 * gamma
    total_per_inf = lam + gamma
    p_trans = lam / total_per_inf

    for trial in range(1, max_trials + 1):
        parent = [-1]
        left = [-1]
        right = [-1]
        stop_time = [0.0]
        sampled = [False]

        active = [0]
        n_sampled = 0
        t = 0.0
        n_ev = 0

        while active and n_sampled < n_tips and n_ev < max_events:
            k = len(active)
            t += float(rng.exponential(1.0 / (total_per_inf * k)))
            n_ev += 1

            # O(1) swap-and-pop uniform lineage selection.
            idx = int(rng.integers(k))
            u = active[idx]
            active[idx] = active[-1]
            active.pop()
            stop_time[u] = t

            if float(rng.random()) < p_trans:
                c1 = len(parent)
                c2 = c1 + 1
                parent.append(u)
                parent.append(u)
                left.append(-1)
                left.append(-1)
                right.append(-1)
                right.append(-1)
                stop_time.append(t)
                stop_time.append(t)
                sampled.append(False)
                sampled.append(False)
                left[u] = c1
                right[u] = c2
                active.append(c1)
                active.append(c2)
            else:
                if float(rng.random()) < sampling_proba:
                    sampled[u] = True
                    n_sampled += 1

        if n_sampled == n_tips:
            return _prune_and_build_timetree(
                parent, left, right, stop_time, sampled, n_tips, t, trial
            )

    raise RuntimeError(
        f"BD simulation failed to reach {n_tips} sampled tips after {max_trials} trials "
        f"(r0={r0}, infectious_period={infectious_period}, sampling_proba={sampling_proba})"
    )


def simulate_bdei(
    r0: float,
    infectious_period: float,
    incubation_ratio: float,
    sampling_proba: float,
    n_tips: int,
    *,
    max_trials: int = 500,
    max_events: int = 500_000,
    rng: np.random.Generator | None = None,
) -> SimulatedTimetree:
    """Simulate a Birth-Death Exposed-Infectious (BDEI) reconstructed timetree.

    Matches PhyloDeep's TreeGen_BDEI_refactored.py exactly:
    - removal_rate gamma = 1 / infectious_period
    - transmission_rate lambda = r0 * gamma
    - incubation_period = incubation_ratio * infectious_period
    - incubation_rate epsilon = 1 / incubation_period = gamma / incubation_ratio
    - starts with 1 infectious lineage at t = 0
    - transmission keeps donor infectious and creates 1 exposed recipient.
    """
    if r0 <= 0.0 or infectious_period <= 0.0 or incubation_ratio <= 0.0:
        raise ValueError("r0, infectious_period, and incubation_ratio must be positive")
    if not (0.0 < sampling_proba <= 1.0):
        raise ValueError(f"sampling_proba must be in (0, 1], got {sampling_proba}")
    if n_tips < 2:
        raise ValueError(f"n_tips must be >= 2, got {n_tips}")
    if rng is None:
        rng = np.random.default_rng()

    gamma = 1.0 / infectious_period
    lam = r0 * gamma
    eps = gamma / incubation_ratio

    for trial in range(1, max_trials + 1):
        parent = [-1]
        left = [-1]
        right = [-1]
        stop_time = [0.0]
        sampled = [False]

        infectious = [0]
        exposed: list[int] = []
        n_sampled = 0
        t = 0.0
        n_ev = 0

        while (infectious or exposed) and n_sampled < n_tips and n_ev < max_events:
            n_inf = len(infectious)
            n_exp = len(exposed)
            r_inc = eps * n_exp
            r_trans = lam * n_inf
            r_rem = gamma * n_inf
            r_tot = r_inc + r_trans + r_rem

            t += float(rng.exponential(1.0 / r_tot))
            n_ev += 1
            draw = float(rng.random()) * r_tot

            if draw < r_inc:
                # Exposed -> Infectious transition (no branching).
                idx = int(rng.integers(n_exp))
                u = exposed[idx]
                exposed[idx] = exposed[-1]
                exposed.pop()
                infectious.append(u)
            elif draw < r_inc + r_trans:
                # Infectious transmission: donor stays I, recipient starts E.
                idx = int(rng.integers(n_inf))
                u = infectious[idx]
                infectious[idx] = infectious[-1]
                infectious.pop()
                stop_time[u] = t

                donor = len(parent)
                recip = donor + 1
                parent.append(u)
                parent.append(u)
                left.append(-1)
                left.append(-1)
                right.append(-1)
                right.append(-1)
                stop_time.append(t)
                stop_time.append(t)
                sampled.append(False)
                sampled.append(False)
                left[u] = donor
                right[u] = recip
                infectious.append(donor)
                exposed.append(recip)
            else:
                # Infectious removal (sampled with prob sampling_proba).
                idx = int(rng.integers(n_inf))
                u = infectious[idx]
                infectious[idx] = infectious[-1]
                infectious.pop()
                stop_time[u] = t
                if float(rng.random()) < sampling_proba:
                    sampled[u] = True
                    n_sampled += 1

        if n_sampled == n_tips:
            return _prune_and_build_timetree(
                parent, left, right, stop_time, sampled, n_tips, t, trial
            )

    raise RuntimeError(
        f"BDEI simulation failed to reach {n_tips} sampled tips after {max_trials} trials "
        f"(r0={r0}, incubation_ratio={incubation_ratio}, sampling_proba={sampling_proba})"
    )


def bdss_rates_from_epi(
    r0: float,
    infectious_period: float,
    x_transmission: float,
    fraction_ss: float,
) -> tuple[float, float, float]:
    """Convert BDSS epidemiological parameters to (lambda_S, lambda_N, gamma).

    In PhyloDeep's BDSS model:
    - fraction_ss = f in (0, 1) is the equilibrium fraction of superspreaders (type S).
    - x_transmission = X >= 1 is the transmission-rate ratio lambda_S / lambda_N.
    - Every recipient becomes type S with probability f and type N with prob 1 - f.
    - R_0 = (f * lambda_S + (1 - f) * lambda_N) / gamma.
    """
    if r0 <= 0.0 or infectious_period <= 0.0 or x_transmission <= 0.0:
        raise ValueError("r0, infectious_period, and x_transmission must be positive")
    if not (0.0 < fraction_ss < 1.0):
        raise ValueError(f"fraction_ss must be in (0, 1), got {fraction_ss}")
    gamma = 1.0 / infectious_period
    lam_n = (r0 * gamma) / (1.0 - fraction_ss + fraction_ss * x_transmission)
    lam_s = x_transmission * lam_n
    return lam_s, lam_n, gamma


def simulate_bdss(
    r0: float,
    infectious_period: float,
    x_transmission: float,
    fraction_ss: float,
    sampling_proba: float,
    n_tips: int,
    *,
    max_trials: int = 500,
    max_events: int = 500_000,
    rng: np.random.Generator | None = None,
) -> SimulatedTimetree:
    """Simulate a Birth-Death with Superspreading (BDSS) reconstructed timetree.

    Matches PhyloDeep's TreeGen_BDSS_refactored.py exactly:
    - Initial index case is superspreader (S) with prob fraction_ss, else normal (N).
    - S transmits at total rate lambda_S; N transmits at total rate lambda_N.
    - Any new recipient becomes S with probability fraction_ss, else N.
    - Both S and N are removed at rate gamma = 1 / infectious_period and sampled
      upon removal with probability sampling_proba.
    """
    if not (0.0 < sampling_proba <= 1.0):
        raise ValueError(f"sampling_proba must be in (0, 1], got {sampling_proba}")
    if n_tips < 2:
        raise ValueError(f"n_tips must be >= 2, got {n_tips}")
    if rng is None:
        rng = np.random.default_rng()

    lam_s, lam_n, gamma = bdss_rates_from_epi(
        r0, infectious_period, x_transmission, fraction_ss
    )

    for trial in range(1, max_trials + 1):
        parent = [-1]
        left = [-1]
        right = [-1]
        stop_time = [0.0]
        sampled = [False]

        if float(rng.random()) < fraction_ss:
            inf_s = [0]
            inf_n: list[int] = []
        else:
            inf_s = []
            inf_n = [0]

        n_sampled = 0
        t = 0.0
        n_ev = 0

        while (inf_s or inf_n) and n_sampled < n_tips and n_ev < max_events:
            n_s = len(inf_s)
            n_n = len(inf_n)
            r_ts = lam_s * n_s
            r_tn = lam_n * n_n
            r_rs = gamma * n_s
            r_rn = gamma * n_n
            r_tot = r_ts + r_tn + r_rs + r_rn

            t += float(rng.exponential(1.0 / r_tot))
            n_ev += 1
            draw = float(rng.random()) * r_tot

            if draw < r_ts:
                # Superspreader transmits.
                idx = int(rng.integers(n_s))
                u = inf_s[idx]
                inf_s[idx] = inf_s[-1]
                inf_s.pop()
                stop_time[u] = t

                donor = len(parent)
                recip = donor + 1
                parent.append(u)
                parent.append(u)
                left.append(-1)
                left.append(-1)
                right.append(-1)
                right.append(-1)
                stop_time.append(t)
                stop_time.append(t)
                sampled.append(False)
                sampled.append(False)
                left[u] = donor
                right[u] = recip
                inf_s.append(donor)
                if float(rng.random()) < fraction_ss:
                    inf_s.append(recip)
                else:
                    inf_n.append(recip)
            elif draw < r_ts + r_tn:
                # Normal spreader transmits.
                idx = int(rng.integers(n_n))
                u = inf_n[idx]
                inf_n[idx] = inf_n[-1]
                inf_n.pop()
                stop_time[u] = t

                donor = len(parent)
                recip = donor + 1
                parent.append(u)
                parent.append(u)
                left.append(-1)
                left.append(-1)
                right.append(-1)
                right.append(-1)
                stop_time.append(t)
                stop_time.append(t)
                sampled.append(False)
                sampled.append(False)
                left[u] = donor
                right[u] = recip
                inf_n.append(donor)
                if float(rng.random()) < fraction_ss:
                    inf_s.append(recip)
                else:
                    inf_n.append(recip)
            elif draw < r_ts + r_tn + r_rs:
                # Superspreader removed.
                idx = int(rng.integers(n_s))
                u = inf_s[idx]
                inf_s[idx] = inf_s[-1]
                inf_s.pop()
                stop_time[u] = t
                if float(rng.random()) < sampling_proba:
                    sampled[u] = True
                    n_sampled += 1
            else:
                # Normal spreader removed.
                idx = int(rng.integers(n_n))
                u = inf_n[idx]
                inf_n[idx] = inf_n[-1]
                inf_n.pop()
                stop_time[u] = t
                if float(rng.random()) < sampling_proba:
                    sampled[u] = True
                    n_sampled += 1

        if n_sampled == n_tips:
            return _prune_and_build_timetree(
                parent, left, right, stop_time, sampled, n_tips, t, trial
            )

    raise RuntimeError(
        f"BDSS simulation failed to reach {n_tips} sampled tips after {max_trials} trials "
        f"(r0={r0}, x_transmission={x_transmission}, fraction_ss={fraction_ss}, "
        f"sampling_proba={sampling_proba})"
    )


# ======================================================================
# Monotone clock-warp utilities (for Track A timescale-invariance testing)
# ======================================================================


def warp_tree_times(
    root: TreeNode,
    warp_fn: Callable[[float, float], float],
) -> TreeNode:
    """Apply a strictly increasing global time-warp tau(t, T) to a dated tree.

    Args:
        root: Dated binary TreeNode (root.dist is the origin-to-MRCA stem >= 0).
        warp_fn: Strictly increasing map (t, T) -> t' with t in [0, T],
            preserving ordering of all node times (origin at t = 0).

    Returns:
        Deep copy of the tree with warped branch lengths. The ranked tree shape
        (EventSequence) is guaranteed invariant whenever warp_fn is strictly increasing.
    """
    # Compute original times from origin (t = 0) for every node.
    orig_nodes = root.iter_nodes()
    orig_times: dict[int, float] = {id(root): float(root.dist)}
    for node in orig_nodes:
        t_node = orig_times[id(node)]
        for child in node.children:
            orig_times[id(child)] = t_node + float(child.dist)
    total_time = max(orig_times.values())
    if total_time <= 0.0:
        raise ValueError("Cannot warp a tree with non-positive total height")

    # Deep copy and set warped branch lengths.
    copies: dict[int, TreeNode] = {}
    for node in orig_nodes:
        copies[id(node)] = TreeNode(name=node.name, dist=0.0, rank=node.rank)
    warped_times = {nid: float(warp_fn(t, total_time)) for nid, t in orig_times.items()}

    copies[id(root)].dist = warped_times[id(root)]
    for node in orig_nodes:
        parent_copy = copies[id(node)]
        t_parent = warped_times[id(node)]
        for child in node.children:
            child_copy = copies[id(child)]
            dt = warped_times[id(child)] - t_parent
            if dt < 0.0:
                raise ValueError(
                    f"warp_fn must be non-decreasing: got warped dt={dt:.6g}"
                )
            child_copy.dist = dt
            parent_copy.add_child(child_copy)
    return copies[id(root)]


def warp_newick(
    newick: str,
    warp_fn: Callable[[float, float], float],
    *,
    include_root_stem: bool = True,
) -> str:
    """Parse a Newick string, apply a monotone global time-warp, and re-serialize."""
    root = parse_newick(newick)
    warped = warp_tree_times(root, warp_fn)
    return tree_to_newick(warped, include_root_stem=include_root_stem)


def power_clock_warp(alpha: float) -> Callable[[float, float], float]:
    """Return power-law clock warp tau(t, T) = T * (t / T)^alpha (preserves total height T)."""
    if alpha <= 0.0:
        raise ValueError(f"Power warp exponent alpha must be positive, got {alpha}")

    def _warp(t: float, total_time: float) -> float:
        if t <= 0.0:
            return 0.0
        return total_time * ((t / total_time) ** alpha)

    return _warp


def piecewise_clock_warp(
    split_frac: float = 0.5, rate_ratio: float = 4.0
) -> Callable[[float, float], float]:
    """Return a continuous piecewise-linear rate shift preserving total height T."""
    if not (0.0 < split_frac < 1.0) or rate_ratio <= 0.0:
        raise ValueError("split_frac must be in (0, 1) and rate_ratio must be > 0")
    # Slope s1 on [0, split_frac * T], slope s2 = rate_ratio * s1 on [split_frac * T, T],
    # normalized so tau(T) = T.
    s1 = 1.0 / (split_frac + rate_ratio * (1.0 - split_frac))
    s2 = rate_ratio * s1

    def _warp(t: float, total_time: float) -> float:
        t_cut = split_frac * total_time
        if t <= t_cut:
            return s1 * t
        return s1 * t_cut + s2 * (t - t_cut)

    return _warp


# ======================================================================
# Exact constant-rate heterochronous BD timetree density (Stadler 2010)
# ======================================================================


def bd_prob_reach_n(r0: float, sampling_proba: float, n_tips: int) -> float:
    """Exact probability that a single-lineage BD process reaches at least n_tips samples.

    Uses the exact first-step generating function
        u(z) = (1 - sqrt(1 - 4*q*(1-q)*(1 - p + p*z))) / (2*q)
    where q = R_0 / (R_0 + 1) is the branching probability per jump, expanded in O(n).
    """
    if r0 <= 0.0 or not (0.0 < sampling_proba <= 1.0) or n_tips < 1:
        raise ValueError("Invalid parameters for bd_prob_reach_n")
    q = r0 / (r0 + 1.0)
    a = 4.0 * q * (1.0 - q)
    c0 = 1.0 - a * (1.0 - sampling_proba)
    c1 = -a * sampling_proba
    r = c1 / c0
    sqrt_c0 = math.sqrt(c0)

    p_total_lt_n = (1.0 - sqrt_c0) / (2.0 * q)
    b_k = 1.0
    for k in range(1, n_tips):
        b_k *= ((0.5 - (k - 1)) / k) * r
        p_k = -sqrt_c0 * b_k / (2.0 * q)
        p_total_lt_n += p_k
    return max(0.0, 1.0 - p_total_lt_n)


def bd_unlabeled_timetree_log_density(
    event_times: np.ndarray,
    events: tuple[int, ...] | np.ndarray,
    *,
    lam: float,
    gamma: float,
    sampling_proba: float,
    condition_on_n: bool = True,
) -> float:
    """Exact log-density of an unlabeled heterochronous BD timetree stopped at the n-th sample.

    Matches Stadler (2010, Theorem 3.5) with sequential psi-sampling (rho = 0, p_0(0) = 1),
    including the exact 2^{n-1} orientation multiplicity over all distinct ranked times
    and optional conditioning on reaching n_tips sampled lineages.

    Under continuous event times, all 2n - 1 node times are distinct so |Aut(T)| = 1;
    the labeled timetree density differs by exactly -log(n!) (Table 1 of sbi_direction.tex).
    """
    if lam <= 0.0 or gamma <= 0.0 or not (0.0 < sampling_proba <= 1.0):
        raise ValueError("Invalid BD rates")

    times = np.asarray(event_times, dtype=np.float64)
    n_nodes = len(times)
    if n_nodes < 3 or n_nodes % 2 == 0:
        raise ValueError(f"Expected odd number of nodes >= 3, got {n_nodes}")
    n_tips = (n_nodes + 1) // 2

    t_end = float(times[-1])
    psi = gamma * sampling_proba
    c1 = math.sqrt((lam - gamma) ** 2 + 4.0 * lam * psi)
    c2 = -(lam - gamma) / c1

    def log_q_tilde(tau: float) -> float:
        e1 = math.exp(-c1 * tau)
        e2 = e1 * e1
        inner = (1.0 + c2) ** 2 + 2.0 * (1.0 - c2 * c2) * e1 + ((1.0 - c2) ** 2) * e2
        return math.log(4.0) - (c1 * tau + math.log(inner))

    branch_taus = [t_end - float(times[0])]
    sample_taus = [0.0]
    for idx, ev in enumerate(events):
        tau = t_end - float(times[idx + 1])
        if int(ev) == 1:
            branch_taus.append(tau)
        else:
            sample_taus.append(tau)

    if len(branch_taus) != n_tips - 1 or len(sample_taus) != n_tips:
        raise ValueError("Mismatch between event_times and events counts")

    log_p = (n_tips - 1) * math.log(2.0) + log_q_tilde(t_end)
    for tau in branch_taus:
        log_p += math.log(lam) + log_q_tilde(tau)
    for tau in sample_taus:
        log_p += math.log(psi) - log_q_tilde(tau)

    if condition_on_n:
        p_reach = bd_prob_reach_n(lam / gamma, sampling_proba, n_tips)
        log_p -= math.log(p_reach)
    return log_p


def bd_labeled_timetree_log_density(
    event_times: np.ndarray,
    events: tuple[int, ...] | np.ndarray,
    *,
    lam: float,
    gamma: float,
    sampling_proba: float,
    condition_on_n: bool = True,
) -> float:
    """Exact log-density of a labeled heterochronous BD timetree (= unlabeled - log(n!))."""
    n_tips = (len(event_times) + 1) // 2
    return bd_unlabeled_timetree_log_density(
        event_times,
        events,
        lam=lam,
        gamma=gamma,
        sampling_proba=sampling_proba,
        condition_on_n=condition_on_n,
    ) - math.lgamma(n_tips + 1)
