"""Tests for isochronous macroevolutionary simulators, diagnostics, and Yule/CRBD parity."""

from __future__ import annotations

import math
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from timetreelm.conditional import ConditionalFarmratsPointer, ConditionalPointerConfig
from timetreelm.events import enumerate_event_sequences
from timetreelm.macroevolution import (
    cherry_count,
    colless_index,
    newick_to_isochronous_timetree,
    pybus_harvey_gamma,
    r_phylo_to_tree,
    sackin_index,
    simulate_ads,
    simulate_clads,
    simulate_crbd,
    simulate_dd,
    simulate_protracted,
    tree_to_isochronous_timetree,
    warp_isochronous_timetree,
    yule_labeled_timetree_log_density,
    yule_unlabeled_timetree_log_density,
)
from timetreelm.phylodynamics import power_clock_warp
from timetreelm.timetree import Timetree, timetree_to_newick
from timetreelm.timetree_model import (
    ConditionalTimingDecoder,
    ShapeFirstTimetreeModel,
    TimingDecoderConfig,
    train_timing_decoder,
)
from timetreelm.training import TrainConfig


def test_isochronous_simulators_roundtrip_and_timescale_equivariance() -> None:
    rng = np.random.default_rng(42)
    trees = [
        simulate_crbd(1.2, 0.3, 40, rng=rng),
        simulate_dd(1.2, 0.2, 0.85, 40, rng=rng),
        simulate_protracted(1.2, 0.2, 0.4, 40, rng=rng),
        simulate_clads(1.2, 0.55, 0.75, 0.15, 40, rng=rng),
        simulate_ads(1.2, 0.45, 0.25, 40, rng=rng),
        simulate_ads(1.2, 0.45, 0.25, 40, symmetric=True, rng=rng),
    ]
    for tt in trees:
        assert tt.seq.isochronous
        assert tt.n_tips == 40
        assert tt.root_stem is None
        assert len(tt.waiting_times) == 39
        assert np.all(tt.waiting_times > 0.0)

        nwk = timetree_to_newick(tt, include_root_stem=False)
        tt2 = newick_to_isochronous_timetree(nwk)
        assert tt2.seq == tt.seq
        assert np.allclose(tt2.waiting_times, tt.waiting_times, rtol=1e-10, atol=1e-12)

    # Scaling initial rate by 0.25x scales all waiting times by 4x and preserves exact shape.
    c1 = simulate_clads(1.0, 0.5, 0.8, 0.2, 30, rng=np.random.default_rng(77))
    c2 = simulate_clads(0.25, 0.5, 0.8, 0.2, 30, rng=np.random.default_rng(77))
    assert c1.seq == c2.seq
    assert np.allclose(c2.waiting_times, 4.0 * c1.waiting_times, rtol=1e-12)

    a1 = simulate_ads(1.0, 0.45, 0.25, 30, rng=np.random.default_rng(77))
    a2 = simulate_ads(0.25, 0.45, 0.25, 30, rng=np.random.default_rng(77))
    assert a1.seq == a2.seq
    assert np.allclose(a2.waiting_times, 4.0 * a1.waiting_times, rtol=1e-12)


def test_isochronous_clock_warp_invariance_and_biological_signatures() -> None:
    rng = np.random.default_rng(123)
    crbd_trees = [simulate_crbd(1.0, 0.2, 60, rng=rng) for _ in range(30)]
    dd_trees = [simulate_dd(1.0, 0.0, 0.95, 60, rng=rng) for _ in range(30)]
    clads_trees = [simulate_clads(1.0, 0.70, 0.70, 0.1, 60, rng=rng) for _ in range(30)]

    # Clock warp preserves exact ranked shape while changing gamma statistic
    # (alpha < 1 pushes nodes toward present -> higher gamma; alpha > 1 -> lower gamma).
    tt = clads_trees[0]
    w_early = warp_isochronous_timetree(tt, power_clock_warp(0.5))
    w_late = warp_isochronous_timetree(tt, power_clock_warp(2.0))
    assert w_early.seq == tt.seq == w_late.seq
    assert (
        pybus_harvey_gamma(w_late)
        < pybus_harvey_gamma(tt)
        < pybus_harvey_gamma(w_early)
    )

    # ClaDS produces substantially more unbalanced trees (higher Colless & Sackin) than CRBD.
    c_crbd = np.mean([colless_index(t.seq) for t in crbd_trees])
    c_clads = np.mean([colless_index(t.seq) for t in clads_trees])
    s_crbd = np.mean([sackin_index(t.seq) for t in crbd_trees])
    s_clads = np.mean([sackin_index(t.seq) for t in clads_trees])
    assert c_clads > c_crbd + 0.03
    assert s_clads > s_crbd + 0.10

    # Strong diversity-dependence produces strongly negative Pybus-Harvey gamma (slowdown).
    g_crbd = np.mean([pybus_harvey_gamma(t) for t in crbd_trees])
    g_dd = np.mean([pybus_harvey_gamma(t) for t in dd_trees])
    assert g_dd < g_crbd - 1.5


def test_yule_analytical_density_cherry_offset_and_shape_first_parity() -> None:
    lam = 1.7
    rng = np.random.default_rng(9)

    # 1. Verify exact Table 1 cherry automorphism offset log(n!) - c(F)*log(2) at n = 4.
    seqs_4 = enumerate_event_sequences(4, isochronous=True)
    for s in seqs_4:
        tt = Timetree(seq=s, waiting_times=np.array([0.4, 0.25, 0.15]))
        c = cherry_count(s)
        diff = yule_unlabeled_timetree_log_density(
            tt, lam=lam
        ) - yule_labeled_timetree_log_density(tt, lam=lam)
        assert math.isclose(diff, math.lgamma(5) - c * math.log(2.0), rel_tol=1e-12)

    # 2. Verify exact MC normalization over all shapes x R_{>0}^3 at n = 4.
    n_mc = 40_000
    prop_rate = 2.0 * lam
    dts = rng.exponential(1.0 / prop_rate, size=(n_mc, 3))
    log_q = 3.0 * math.log(prop_rate) - prop_rate * dts.sum(axis=1)
    tot = 0.0
    for s in seqs_4:
        vals = [
            math.exp(
                yule_unlabeled_timetree_log_density(
                    Timetree(seq=s, waiting_times=dts[i]), lam=lam
                )
                - log_q[i]
            )
            for i in range(n_mc)
        ]
        tot += float(np.mean(vals))
    assert abs(tot - 1.0) < 0.03

    # 3. Isochronous Shape-First Yule parity: zero-init shape model is EXACT Yule,
    #    and trained ConditionalTimingDecoder matches exact Yule waiting-time density!
    n_train, n_val = 600, 100
    tts = [
        simulate_crbd(1.0, 0.0, int(rng.integers(10, 21)), rng=rng)
        for _ in range(n_train + n_val)
    ]
    thetas = np.zeros((n_train + n_val, 2), dtype=np.float32)
    thetas[:, 1] = 1.0  # (turnover=0, tau=1)

    shape_m = ConditionalFarmratsPointer(
        ConditionalPointerConfig(
            theta_dim=1,
            isochronous=True,
            d_model=16,
            d_cond=16,
            num_heads=2,
            num_layers=1,
        )
    )
    timing_m = ConditionalTimingDecoder(
        TimingDecoderConfig(
            theta_dim=2,
            timescale_index=1,
            include_root_stem=False,
            d_model=32,
            d_cond=32,
            num_heads=2,
            num_encoder_layers=1,
            num_decoder_layers=1,
            num_mixtures=6,
        )
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    shape_m.to(device).eval()
    train_timing_decoder(
        timing_m,
        tts[:n_train],
        thetas[:n_train],
        val_timetrees=tts[n_train:],
        val_thetas=thetas[n_train:],
        config=TrainConfig(
            epochs=20, batch_size=64, lr=3e-3, seed=0, device=device, restore_best=True
        ),
    )
    joint = ShapeFirstTimetreeModel(shape_m, timing_m, shape_param_indices=(0,))
    joint.eval()

    # Test parity at a DIFFERENT timescale tau = 1 / 2.5 = 0.4 (testing exact equivariance!).
    test_lam = 2.5
    test_tts = [simulate_crbd(test_lam, 0.0, 15, rng=rng) for _ in range(40)]
    th_t = torch.tensor([0.0, 1.0 / test_lam], dtype=torch.float32)
    with torch.no_grad():
        exact_lps = np.array(
            [yule_unlabeled_timetree_log_density(t, lam=test_lam) for t in test_tts]
        )
        surr_lps = joint.log_prob(test_tts, th_t).cpu().numpy()
    gap_per_event = float(np.mean(np.abs(surr_lps - exact_lps)) / 14.0)
    corr = float(np.corrcoef(exact_lps, surr_lps)[0, 1])
    assert gap_per_event < 0.03, (
        f"Isochronous Yule parity gap {gap_per_event:.4f} nats/event"
    )
    assert corr > 0.99


_DEEP_BD_DIR = Path.home() / "local" / "src" / "deep_birth_death" / "empirical"
_CLADS_BIRDS_ZIP = (
    Path.home()
    / "local"
    / "src"
    / "ClaDS"
    / "birds_MCC_results"
    / "birds_MCC_results.zip"
)


@pytest.mark.skipif(
    not (_DEEP_BD_DIR.exists() and _CLADS_BIRDS_ZIP.exists()),
    reason="Optional empirical macroevolution repos not cloned in ~/local/src",
)
def test_load_empirical_macroevolution_clades() -> None:
    import rdata

    expected_tips = {"cetaceans": 87, "conifers": 489, "eucalypts": 674}
    for name, n_exp in expected_tips.items():
        nwk = (_DEEP_BD_DIR / f"{name}.nwk").read_text().strip()
        tt = newick_to_isochronous_timetree(nwk)
        assert tt.n_tips == n_exp and tt.seq.isochronous

    with zipfile.ZipFile(_CLADS_BIRDS_ZIP) as zf:
        names = sorted(n for n in zf.namelist() if n.endswith(".Rdata"))
        assert len(names) == 42
        conv = rdata.conversion.convert(rdata.parser.parse_data(zf.read(names[0])))
        tr = conv["tree"]
        root = r_phylo_to_tree(tr["edge"], tr["edge.length"], list(tr["tip.label"]))
        tt = tree_to_isochronous_timetree(root)
        assert tt.n_tips == len(tr["tip.label"]) and tt.seq.isochronous
