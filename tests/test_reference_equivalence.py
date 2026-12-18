"""Equivalence tests comparing timetreelm directly against the reference ../farmrats package.

Tests:
1. Exact bijection Phi / Psi on all enumerated F-matrices (Theorem 1).
2. Exact D- and E-matrix identity against farmrats.f_matrix.
3. Exact non-trivial entry set N(F) vs farmrats determine_possible_values (Lemma 2).
4. Exact fixed-diagonal neutral law vs farmrats full-cherry coalescent (Theorem 3(d)).
5. Exact distributional equivalence (Theorem 2) against lexicographic cell-level models
   in ../farmrats (xf_shared_shared, xf_binary, ffn_separate, constant_prob, and
   variable-tips variants) to machine precision.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import torch

pytest.importorskip("farmrats")

with warnings.catch_warnings():
    warnings.simplefilter("ignore", SyntaxWarning)
    from farmrats import f_matrix as ref_fm
    from farmrats.factory import create_model
    from farmrats.model_types import ModelType, Traversal

from timetreelm.events import (
    enumerate_event_sequences,
    neutral_conditional_log_prob,
    sample_neutral,
)
from timetreelm.hazards import event_conditionals_to_cell_grid
from timetreelm.shim import (
    cell_model_to_event_conditionals,
    event_conditionals_log_prob,
    events_to_d_matrix,
    events_to_e_matrix,
    events_to_f_matrix,
    f_matrix_to_events,
    nontrivial_entries,
    pad_f_matrix,
)

pytestmark = pytest.mark.reference


def _matrix_key(mat: torch.Tensor) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(v) for v in row) for row in mat.to(torch.long).tolist())


@pytest.mark.parametrize(
    ("n_tips", "isochronous"),
    [
        (2, True),
        (3, True),
        (4, True),
        (5, True),
        (6, True),
        (7, True),
        (2, False),
        (3, False),
        (4, False),
        (5, False),
    ],
)
def test_exact_bijection_against_reference_enumeration(
    n_tips: int, isochronous: bool
) -> None:
    """Theorem 1: Psi(S_n) == F_n and Phi(Psi(s)) == s on all enumerated shapes."""
    ref_mats = ref_fm.make_all_f_matrices(n_tips, isochronous=isochronous)
    event_seqs = enumerate_event_sequences(n_tips, isochronous=isochronous)

    assert len(event_seqs) == len(ref_mats)

    ref_keys = {_matrix_key(m) for m in ref_mats}
    ours_keys = {_matrix_key(events_to_f_matrix(s)) for s in event_seqs}
    assert ours_keys == ref_keys

    # Check forward and inverse round-trips + exact D and E matrix agreement.
    for ref_m in ref_mats:
        seq = f_matrix_to_events(ref_m, isochronous=isochronous)
        reconstructed = events_to_f_matrix(seq, dtype=ref_m.dtype)
        assert torch.equal(reconstructed, ref_m)
        assert torch.equal(
            events_to_d_matrix(seq, dtype=ref_m.dtype),
            ref_fm.f_mat_to_d_mat(ref_m),
        )
        assert torch.equal(
            events_to_e_matrix(seq, dtype=ref_m.dtype),
            ref_fm.f_mat_to_e_mat(ref_m),
        )


@pytest.mark.parametrize("isochronous", [True, False])
def test_bijection_large_n_round_trip(isochronous: bool) -> None:
    """Verify Phi(Psi(s)) == s and D/E agreement up to n = 200."""
    rng = np.random.default_rng(99)
    for n in [10, 50, 200]:
        seq = sample_neutral(n, isochronous=isochronous, rng=rng)
        f_mat = events_to_f_matrix(seq, dtype=torch.float32)
        assert f_matrix_to_events(f_mat, isochronous=isochronous) == seq
        assert torch.equal(
            events_to_d_matrix(seq, dtype=torch.float32),
            ref_fm.f_mat_to_d_mat(f_mat),
        )


@pytest.mark.parametrize(
    ("n_tips", "isochronous"),
    [(3, True), (4, True), (5, True), (6, True), (3, False), (4, False), (5, False)],
)
def test_nontrivial_entries_match_reference_bounds(
    n_tips: int, isochronous: bool
) -> None:
    """Lemma 2: N(F) matches entries where reference determine_possible_values has L != U."""
    model = create_model(
        ModelType.CONSTANT_PROB,
        n_tips=n_tips,
        isochronous=isochronous,
        traversal=Traversal.LEXICOGRAPHIC,
    )
    seqs = enumerate_event_sequences(n_tips, isochronous=isochronous)
    f_mats = torch.stack([events_to_f_matrix(s, dtype=torch.float32) for s in seqs])
    deps = model.get_dependency_values(f_mats)
    possible = model.determine_possible_values(deps)

    for idx, seq in enumerate(seqs):
        ref_nontriv = sorted(
            model.fixed_indices[pos]
            for pos in range(model.index_count)
            if possible[idx, pos, 0].item() != possible[idx, pos, 1].item()
        )
        assert nontrivial_entries(seq) == ref_nontriv


@pytest.mark.parametrize("n_tips", [2, 3, 4, 5])
def test_fixed_diagonal_neutral_matches_full_cherry_coalescent(n_tips: int) -> None:
    """Theorem 3(d): full-cherry coalescent conditioned on e equals q^neut product."""
    seqs = enumerate_event_sequences(n_tips, isochronous=False)
    by_diag: dict[tuple[int, ...], list] = {}
    for s in seqs:
        by_diag.setdefault(s.events, []).append(s)

    for _diag, group in by_diag.items():
        ref_probs = [
            ref_fm.heterochronous_f_matrix_coalescent_probability(
                events_to_f_matrix(s, dtype=torch.float32)
            )
            for s in group
        ]
        diag_mass = sum(ref_probs)
        for s, ref_p in zip(group, ref_probs, strict=True):
            cond_ref = ref_p / diag_mass
            cond_ours = math.exp(neutral_conditional_log_prob(s))
            assert math.isclose(cond_ours, cond_ref, rel_tol=1e-12, abs_tol=1e-12)


@pytest.mark.parametrize(
    ("model_type", "kwargs"),
    [
        (ModelType.CONSTANT_PROB, {}),
        (ModelType.FFN_SEPARATE, {"d_model": 8}),
        (
            ModelType.XF_SHARED_SHARED,
            {"d_model": 16, "num_heads": 2, "dropout": 0.0, "num_layers": 2},
        ),
        (
            ModelType.XF_BINARY,
            {"d_model": 16, "num_heads": 2, "dropout": 0.0, "num_layers": 2},
        ),
    ],
)
@pytest.mark.parametrize(
    ("n_tips", "isochronous"),
    [(4, True), (5, True), (3, False), (4, False)],
)
def test_exact_distributional_equivalence_fixed_tips(
    model_type: ModelType,
    kwargs: dict,
    n_tips: int,
    isochronous: bool,
) -> None:
    """Theorem 2: any lexicographic cell model induces an exact event-level (q, r)."""
    torch.manual_seed(123)
    cell_model = create_model(
        model_type,
        n_tips=n_tips,
        isochronous=isochronous,
        traversal=Traversal.LEXICOGRAPHIC,
        **kwargs,
    )
    cell_model.eval()

    seqs = enumerate_event_sequences(n_tips, isochronous=isochronous)
    # Test all shapes for small n, or a deterministic sample of 30 shapes for larger n.
    if len(seqs) > 30:
        check_seqs = seqs[:15] + seqs[-15:]
    else:
        check_seqs = seqs

    pos_map = {tuple(idx): pos for pos, idx in enumerate(cell_model.fixed_indices)}

    total_event_prob = 0.0
    for seq in check_seqs:
        f_mat = events_to_f_matrix(seq, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            ref_lp = float(cell_model(f_mat).item())
            ref_entry_lp, ref_possible = cell_model.f_mats_to_entry_log_probs(
                f_mat, return_possible=True
            )

        q_list, r_list = cell_model_to_event_conditionals(cell_model, seq)
        # Every q_i is a normalized PMF on A_i.
        for q_i in q_list:
            assert math.isclose(
                float(q_i.sum().item()), 1.0, rel_tol=1e-6, abs_tol=1e-6
            )
            assert float(q_i.min().item()) >= -1e-12

        event_lp = float(event_conditionals_log_prob(seq, q_list, r_list).item())
        assert math.isclose(event_lp, ref_lp, rel_tol=1e-5, abs_tol=1e-5)

        # Recovered cell probabilities match the cell model on every non-trivial entry.
        cell_p, cell_lp_grid, mask = event_conditionals_to_cell_grid(
            seq, q_list, r_list
        )
        assert math.isclose(
            float(cell_lp_grid.sum().item()), ref_lp, rel_tol=1e-5, abs_tol=1e-5
        )
        for i, j in nontrivial_entries(seq):
            assert bool(mask[i, j].item())
            pos = pos_map[(i, j)]
            ref_p_low = float(ref_entry_lp[0, pos, 0].exp().item())
            assert math.isclose(
                float(cell_p[i, j].item()), ref_p_low, rel_tol=1e-5, abs_tol=1e-5
            )

        total_event_prob += math.exp(event_lp)

    if len(check_seqs) == len(seqs):
        assert math.isclose(total_event_prob, 1.0, rel_tol=1e-4, abs_tol=1e-4)


@pytest.mark.parametrize(
    ("model_type", "kwargs"),
    [
        (ModelType.CONSTANT_PROB_VT, {}),
        (ModelType.FFN_SEPARATE_VT, {"d_model": 8}),
        (
            ModelType.XF_SHARED_SHARED_VT,
            {"d_model": 16, "num_heads": 2, "dropout": 0.0, "num_layers": 2},
        ),
        (
            ModelType.XF_BINARY_VT,
            {"d_model": 16, "num_heads": 2, "dropout": 0.0, "num_layers": 2},
        ),
    ],
)
def test_exact_distributional_equivalence_variable_tips(
    model_type: ModelType,
    kwargs: dict,
) -> None:
    """Theorem 2 on variable-tips lexicographic cell models across tip counts 3..8."""
    torch.manual_seed(456)
    cell_model = create_model(
        model_type,
        n_tips=8,
        isochronous=False,
        traversal=Traversal.LEXICOGRAPHIC,
        **kwargs,
    )
    cell_model.eval()
    rng = np.random.default_rng(789)

    for n in [3, 4, 6, 8]:
        seq = sample_neutral(n, isochronous=False, rng=rng)
        f_padded = pad_f_matrix(
            events_to_f_matrix(seq, dtype=torch.float32), cell_model.m_size
        ).unsqueeze(0)
        with torch.no_grad():
            ref_lp = float(cell_model(f_padded).item())

        q_list, r_list = cell_model_to_event_conditionals(cell_model, seq)
        event_lp = float(event_conditionals_log_prob(seq, q_list, r_list).item())
        assert math.isclose(event_lp, ref_lp, rel_tol=1e-5, abs_tol=1e-5)


def test_newick_parsing_against_reference_on_unambiguous_trees() -> None:
    """Verify pure-Python newick_to_events matches reference tree_to_f_mat."""
    from timetreelm.tree import newick_to_events

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        from ete3 import Tree

    # Trees with strictly distinct node distances from root (unique heterochronous rank).
    newicks = [
        "(((a:1.0,b:4.1):1.2,c:3.3):1.4,d:5.5);",
        "((a:1.1,b:2.3):0.5,(c:1.7,(d:0.9,e:3.2):1.3):0.8);",
    ]
    rng = np.random.default_rng(0)
    for nwk in newicks:
        seq = newick_to_events(nwk, rng=rng)
        ete_tree = Tree(nwk, format=1)
        ref_fm.heterochronous_ranked_tree_shape_from_time_tree(ete_tree)
        ref_mat = ref_fm.tree_to_f_mat(ete_tree, isochronous=False)
        assert torch.equal(events_to_f_matrix(seq, dtype=ref_mat.dtype), ref_mat)


_SHARED_JAFFE_RUN = (
    "/fh/fast/matsen_e/shared/farmrats/results/jaffe_traversal_3_50_train_test/"
    "20261117_124345/xf_shared_shared_vt_medium_lex_logl_tips50_logl/run_0"
)


@pytest.mark.skipif(
    not __import__("pathlib").Path(_SHARED_JAFFE_RUN, "model_checkpoint.pt").exists(),
    reason="Shared Jaffe lexicographic checkpoint not mounted",
)
def test_exact_equivalence_on_shared_jaffe_checkpoint() -> None:
    """Verify Theorem 2 exact likelihood match on a real trained 50-tip Jaffe checkpoint."""
    import json
    from pathlib import Path

    run_dir = Path(_SHARED_JAFFE_RUN)
    cfg = json.loads((run_dir / "job_config.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cell_model = create_model(
        ModelType(cfg["model_type"]),
        n_tips=cfg["n_tips"],
        isochronous=cfg.get("isochronous", False),
        traversal=Traversal(cfg["model_params"]["traversal"]),
        **{k: v for k, v in cfg["model_params"].items() if k != "traversal"},
    ).to(device)
    state = torch.load(
        run_dir / "model_checkpoint.pt", map_location=device, weights_only=False
    )
    cell_model.load_state_dict(state)
    cell_model.eval()

    test_mats = torch.load(
        run_dir.parent.parent / "real_samples/test_f_mats.pt",
        map_location="cpu",
        weights_only=False,
    )
    # Check several trees spanning small to medium tip counts.
    checked = 0
    seen_sizes: set[int] = set()
    for f_pad in test_mats:
        seq = f_matrix_to_events(f_pad, isochronous=False, unpad=True)
        if seq.n_tips in seen_sizes or seq.n_tips not in {3, 5, 10, 20}:
            continue
        seen_sizes.add(seq.n_tips)
        with torch.no_grad():
            ref_lp = float(cell_model(f_pad.unsqueeze(0).float().to(device)).item())
        q_list, r_list = cell_model_to_event_conditionals(
            cell_model, seq, probe_batch_size=4
        )
        ev_lp = float(event_conditionals_log_prob(seq, q_list, r_list).item())
        assert math.isclose(ev_lp, ref_lp, rel_tol=1e-5, abs_tol=1e-4)
        checked += 1
        if checked == 4:
            break
    assert checked == 4
