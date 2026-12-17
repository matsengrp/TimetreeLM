"""Tests for pure-Python Newick parsing and ranked tree conversion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from timetreelm.shim import events_to_f_matrix, f_matrix_to_events
from timetreelm.tree import (
    clip_trifurcation,
    events_to_tree,
    newick_to_events,
    tree_to_events,
)


def test_clip_trifurcation_and_zero_length_ties() -> None:
    """Zero-length branches and tied node heights still produce valid EventSequences."""
    rng = np.random.default_rng(7)
    # Trifurcating root with outgroup 'naive' plus tied zero-length internal branches.
    nwk = "(naive:0.0,(a:0.0,b:0.0):0.0,(c:1.0,d:1.0):0.0);"
    clipped = clip_trifurcation(nwk, root_name="naive")
    assert "naive" not in clipped
    for _ in range(20):
        seq = newick_to_events(nwk, clip_root_name="naive", rng=rng)
        assert seq.n_tips == 4
        assert not seq.isochronous
        assert tree_to_events(events_to_tree(seq), isochronous=False) == seq
        assert f_matrix_to_events(events_to_f_matrix(seq), isochronous=False) == seq


DATA_DIR = Path("/fh/fast/matsen_e/shared/farmrats/data")


@pytest.mark.skipif(
    not (
        DATA_DIR / "wyatt-10x-1p5m_fs-all-UnmutInv_paired-merged_trees_2024-11-22.csv"
    ).exists(),
    reason="Human B-cell CSV datasets not mounted",
)
@pytest.mark.parametrize(
    "filename",
    [
        "wyatt-10x-1p5m_fs-all-UnmutInv_paired-merged_trees_2024-11-22.csv",
        "tang-deepshm-prod-UnmutInv_igh_trees_2024-08-08.csv",
    ],
)
def test_real_bcell_newick_sample_round_trip(filename: str) -> None:
    """Parse 100 real human B-cell trees directly to EventSequences without ete3."""
    path = DATA_DIR / filename
    df = pd.read_csv(path, nrows=100)
    rng = np.random.default_rng(42)
    for nwk in df["newick"]:
        seq = newick_to_events(nwk, clip_root_name="naive", rng=rng)
        assert seq.n_tips >= 2
        assert tree_to_events(events_to_tree(seq), isochronous=False) == seq
