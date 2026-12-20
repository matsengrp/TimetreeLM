"""Tests for shared Track A / Track B viral timetree caching and parity verification."""

from __future__ import annotations

import copy
import numpy as np
import pytest

from benchmarks.phylodeep_track_a import (
    MODEL_NAMES,
    SHAPE_PARAM_INDICES,
    extract_shape_dataset,
    simulate_training_split,
)
from benchmarks.phylodeep_track_b import (
    simulate_timetree_split,
    verify_timetree_cache_matches_track_a,
)


def test_track_a_and_track_b_simulate_identical_timetrees() -> None:
    """Track A and Track B simulation workers must consume the exact same RNG stream."""
    base_seed = 2026
    stride = 100_000
    n_train, n_val = 4, 2

    ds_a = {}
    ds_b = {}
    legacy_a = {}

    for idx, m in enumerate(MODEL_NAMES):
        s = base_seed + stride * idx
        ds_a[m] = simulate_training_split(m, n_train, n_val, seed=s, n_workers=1)
        ds_b[m] = simulate_timetree_split(m, n_train, n_val, seed=s, n_workers=1)

        # Exact Timetree parity (seq, waiting_times, root_stem, and full thetas)
        for split in ("train", "val"):
            tts_a = ds_a[m][f"{split}_tts"]
            tts_b = ds_b[m][f"{split}_tts"]
            assert len(tts_a) == len(tts_b)
            for ta, tb in zip(tts_a, tts_b, strict=True):
                assert ta.seq == tb.seq
                assert np.array_equal(ta.waiting_times, tb.waiting_times)
                assert ta.root_stem == tb.root_stem
            assert np.array_equal(ds_a[m][f"{split}_thetas"], ds_b[m][f"{split}_thetas"])

        # Legacy shape-only format extracted from Track A
        legacy_a[m] = extract_shape_dataset(ds_a[m], m)
        assert legacy_a[m]["train_thetas"].shape == (n_train, len(SHAPE_PARAM_INDICES[m]))
        assert legacy_a[m]["val_thetas"].shape == (n_val, len(SHAPE_PARAM_INDICES[m]))
        # Idempotent on legacy format
        assert extract_shape_dataset(legacy_a[m], m) is legacy_a[m]

    # Verify parity checker passes against both full-Timetree and legacy Track A caches
    counts_full = verify_timetree_cache_matches_track_a(ds_b, ds_a)
    counts_legacy = verify_timetree_cache_matches_track_a(ds_b, legacy_a)
    expected = {m: {"n_train": n_train, "n_val": n_val} for m in MODEL_NAMES}
    assert counts_full == expected
    assert counts_legacy == expected


def test_verify_parity_catches_theta_and_seq_mismatch() -> None:
    ds_b = {
        m: simulate_timetree_split(m, 3, 1, seed=42 + 100_000 * i, n_workers=1)
        for i, m in enumerate(MODEL_NAMES)
    }
    legacy_a = {m: extract_shape_dataset(ds_b[m], m) for m in MODEL_NAMES}

    # Perturb one theta entry
    bad_theta = copy.deepcopy(legacy_a)
    bad_theta["BDEI"]["train_thetas"][1, 0] += np.float32(1e-4)
    with pytest.raises(AssertionError, match="theta mismatch"):
        verify_timetree_cache_matches_track_a(ds_b, bad_theta)

    # Swap two EventSequences
    bad_seq = copy.deepcopy(legacy_a)
    bad_seq["BDSS"]["train_seqs"][0], bad_seq["BDSS"]["train_seqs"][1] = (
        bad_seq["BDSS"]["train_seqs"][1],
        bad_seq["BDSS"]["train_seqs"][0],
    )
    with pytest.raises(AssertionError, match="EventSequence mismatch"):
        verify_timetree_cache_matches_track_a(ds_b, bad_seq)

    # Wrong timescale
    bad_tau = copy.deepcopy(ds_b)
    bad_tau["BD"]["val_thetas"][0, 1] = np.float32(2.0)
    with pytest.raises(AssertionError, match="unit timescale"):
        verify_timetree_cache_matches_track_a(bad_tau, legacy_a)
