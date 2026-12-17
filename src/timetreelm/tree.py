"""Pure-Python ranked tree representation and Newick <-> EventSequence conversion.

Operates directly between ranked trees / Newick strings and EventSequence without
constructing F-, D-, or E-matrices or requiring ete3.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from timetreelm.events import EventSequence


@dataclass
class TreeNode:
    """Lightweight rooted binary tree node."""

    name: str = ""
    dist: float = 0.0
    children: list[TreeNode] = field(default_factory=list)
    parent: TreeNode | None = field(default=None, repr=False)
    rank: int | None = None

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def add_child(
        self, child: TreeNode | None = None, *, name: str = "", dist: float = 0.0
    ) -> TreeNode:
        if child is None:
            child = TreeNode(name=name, dist=dist)
        child.parent = self
        self.children.append(child)
        return child

    def iter_nodes(self) -> list[TreeNode]:
        """Return all nodes in pre-order traversal."""
        out: list[TreeNode] = []
        stack = [self]
        while stack:
            node = stack.pop()
            out.append(node)
            stack.extend(reversed(node.children))
        return out

    def leaves(self) -> list[TreeNode]:
        return [n for n in self.iter_nodes() if n.is_leaf]


def events_to_tree(seq: EventSequence) -> TreeNode:
    """Construct a ranked binary tree directly from an EventSequence in O(n).

    Node ranks follow Section 1.1:
    - Isochronous: internal nodes have ranks 0, ..., n - 2; all n leaves have rank n - 1.
    - Heterochronous: all 2n - 1 nodes have distinct ranks 0, ..., 2n - 2.
    Branch lengths are set to unit inter-event spacing (child.rank - parent.rank).
    """
    root = TreeNode(name="0", dist=0.0, rank=0)
    nodes: list[TreeNode] = [root]
    open_slots: list[int] = [2]

    for step in range(1, seq.m):
        a = seq.parents[step - 1]
        e = seq.events[step - 1]
        parent = nodes[a]
        child = parent.add_child(name=str(step), dist=float(step - a))
        child.rank = step
        nodes.append(child)
        open_slots[a] -= 1
        open_slots.append(1 + e)

    # Attach remaining terminal leaves.
    final_rank = seq.m
    for j, remaining in enumerate(open_slots):
        for _ in range(remaining):
            parent = nodes[j]
            leaf = parent.add_child(
                name=f"leaf_{j}_{final_rank}",
                dist=float(final_rank - j),
            )
            leaf.rank = final_rank

    return root


def tree_to_events(root: TreeNode, isochronous: bool = False) -> EventSequence:
    """Extract an EventSequence directly from a ranked binary tree in O(n log n).

    Expects:
    - Root has rank 0.
    - In heterochronous mode, all 2n - 1 nodes have distinct integer ranks 0..2n-2
      increasing strictly from parent to child.
    - In isochronous mode, all n - 1 internal nodes have distinct ranks 0..n-2
      increasing strictly from parent to child (leaves may have rank n - 1 or None).
    """
    all_nodes = root.iter_nodes()
    leaves = [n for n in all_nodes if n.is_leaf]
    n_tips = len(leaves)
    if n_tips < 2:
        raise ValueError(f"Tree must have at least 2 leaves, got {n_tips}")

    if root.rank != 0:
        raise ValueError(f"Root node must have rank 0, got {root.rank}")

    if isochronous:
        ranked = [n for n in all_nodes if not n.is_leaf]
        if len(ranked) != n_tips - 1:
            raise ValueError(
                f"Expected {n_tips - 1} internal nodes for binary tree with "
                f"{n_tips} leaves, got {len(ranked)}"
            )
        ranked.sort(key=lambda n: -1 if n.rank is None else n.rank)
        expected_ranks = list(range(n_tips - 1))
        actual_ranks = [n.rank for n in ranked]
        if actual_ranks != expected_ranks:
            raise ValueError(
                f"Internal node ranks must be 0..{n_tips - 2}, got {actual_ranks}"
            )
        parents = tuple(int(node.parent.rank) for node in ranked[1:])  # type: ignore[union-attr]
        events = (1,) * len(parents)
        return EventSequence(
            parents=parents, events=events, n_tips=n_tips, isochronous=True
        )

    # Heterochronous: all 2n - 1 nodes must carry unique ranks 0..2n-2.
    expected_total = 2 * n_tips - 1
    if len(all_nodes) != expected_total:
        raise ValueError(
            f"Expected {expected_total} nodes for binary tree with {n_tips} leaves, "
            f"got {len(all_nodes)}"
        )
    ranked = sorted(all_nodes, key=lambda n: -1 if n.rank is None else n.rank)
    actual_ranks = [n.rank for n in ranked]
    if actual_ranks != list(range(expected_total)):
        raise ValueError(
            f"Node ranks must be 0..{expected_total - 1}, got {actual_ranks}"
        )

    # Steps i = 1 .. 2n - 3 (the final node rank 2n - 2 is the forced last leaf).
    parents_list: list[int] = []
    events_list: list[int] = []
    for node in ranked[1:-1]:
        if node.parent is None or node.parent.rank is None:
            raise ValueError(f"Ranked node {node.rank} is missing a ranked parent")
        parents_list.append(int(node.parent.rank))
        events_list.append(-1 if node.is_leaf else 1)

    return EventSequence(
        parents=tuple(parents_list),
        events=tuple(events_list),
        n_tips=n_tips,
        isochronous=False,
    )


def clip_trifurcation(newick: str, root_name: str = "naive") -> str:
    """Remove a named outgroup/root branch from a trifurcating Newick string.

    Matches the preprocessing used for human B-cell lineage trees (Tang / Wyatt-Jaffe).
    """
    pos0 = newick.index(root_name)
    pos1 = newick.index(",", pos0) + 1
    return newick[:pos0] + newick[pos1:]


def parse_newick(newick: str) -> TreeNode:
    """Parse a Newick tree string into a TreeNode hierarchy."""
    s = newick.strip()
    if s.endswith(";"):
        s = s[:-1].strip()
    if not s:
        raise ValueError("Empty Newick string")

    pos = 0
    n = len(s)

    def read_label_and_dist() -> tuple[str, float]:
        nonlocal pos
        start = pos
        while pos < n and s[pos] not in ",():":
            pos += 1
        name = s[start:pos].strip()
        dist = 0.0
        if pos < n and s[pos] == ":":
            pos += 1
            d_start = pos
            while pos < n and s[pos] not in ",()":
                pos += 1
            dist_str = s[d_start:pos].strip()
            if dist_str:
                dist = float(dist_str)
        return name, dist

    def parse_subtree() -> TreeNode:
        nonlocal pos
        node = TreeNode()
        if pos < n and s[pos] == "(":
            pos += 1  # consume '('
            while True:
                child = parse_subtree()
                node.add_child(child)
                if pos < n and s[pos] == ",":
                    pos += 1
                    continue
                if pos < n and s[pos] == ")":
                    pos += 1
                    break
                raise ValueError(
                    f"Malformed Newick near position {pos}: {s[pos : pos + 20]!r}"
                )
        name, dist = read_label_and_dist()
        node.name = name
        node.dist = dist
        return node

    root = parse_subtree()
    if pos != n:
        raise ValueError(
            f"Trailing characters in Newick at position {pos}: {s[pos:]!r}"
        )
    return root


def rank_time_tree_heterochronous(
    root: TreeNode,
    rng: np.random.Generator | None = None,
) -> TreeNode:
    """Assign a valid total heterochronous rank order 0..2n-2 to a binary time tree.

    Nodes are ordered by root-to-node distance; ties (including zero-length branches)
    are broken randomly while preserving parent < child ancestry order.
    """
    if rng is None:
        rng = np.random.default_rng()

    # Ensure root's children are strictly below root if any has zero branch length.
    if any(c.dist == 0.0 for c in root.children):
        for c in root.children:
            c.dist += 1.0

    # Compute distance from root for every node.
    common_heights: dict[float, list[TreeNode]] = defaultdict(list)
    distances: dict[int, float] = {id(root): 0.0}
    stack = [root]
    all_nodes: list[TreeNode] = []
    while stack:
        node = stack.pop()
        all_nodes.append(node)
        d = distances[id(node)]
        common_heights[d].append(node)
        for child in node.children:
            distances[id(child)] = d + child.dist
            stack.append(child)

    root.rank = 0
    # Process heights from largest (deepest) to smallest (root), assigning ranks downwards.
    rank = len(all_nodes) - 1
    for height in sorted(common_heights.keys(), reverse=True):
        tied = common_heights[height]
        tied_ids = {id(n) for n in tied}
        if len(tied) == 1:
            tied[0].rank = rank
            rank -= 1
            continue

        # Partition tied nodes by subtree height within the tied set so parents are
        # guaranteed to be placed before their tied children.
        nodes_with_tied_children = [
            n for n in tied if any(id(c) in tied_ids for c in n.children)
        ]
        remaining_ids = {id(n) for n in nodes_with_tied_children}
        first_level = [n for n in tied if id(n) not in remaining_ids]
        perm = rng.permutation(len(first_level))
        ordered: list[TreeNode] = [first_level[int(idx)] for idx in perm]

        while nodes_with_tied_children:
            this_level = [
                n
                for n in nodes_with_tied_children
                if not any(id(c) in remaining_ids for c in n.children)
            ]
            perm = rng.permutation(len(this_level))
            for idx in perm:
                node = this_level[int(idx)]
                child_positions = [
                    ordered.index(c) for c in node.children if c in ordered
                ]
                last_index = min(child_positions) if child_positions else len(ordered)
                insert_pos = int(rng.integers(0, last_index + 1))
                ordered.insert(insert_pos, node)
            this_ids = {id(n) for n in this_level}
            remaining_ids -= this_ids
            nodes_with_tied_children = [
                n for n in nodes_with_tied_children if id(n) not in this_ids
            ]

        for node in reversed(ordered):
            node.rank = rank
            rank -= 1

    return root


def newick_to_events(
    newick: str,
    *,
    clip_root_name: str | None = None,
    rng: np.random.Generator | None = None,
) -> EventSequence:
    """Parse a Newick string directly into a heterochronous EventSequence."""
    if clip_root_name is not None:
        newick = clip_trifurcation(newick, root_name=clip_root_name)
    root = parse_newick(newick)
    rank_time_tree_heterochronous(root, rng=rng)
    return tree_to_events(root, isochronous=False)
