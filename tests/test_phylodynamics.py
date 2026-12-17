"""Tests for phylodynamic simulators (BD/BDEI/BDSS), clock warps, BD density, QMC, and KL."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from timetreelm.conditional import ConditionalFarmratsPointer, ConditionalPointerConfig
from timetreelm.events import enumerate_event_sequences
from timetreelm.phylodynamics import (
    bd_labeled_timetree_log_density,
    bd_prob_reach_n,
    bd_unlabeled_timetree_log_density,
    bdss_rates_from_epi,
    piecewise_clock_warp,
    power_clock_warp,
    simulate_bd,
    simulate_bdei,
    simulate_bdss,
    warp_newick,
)
from timetreelm.sbi import (
    load_conditional_checkpoint,
    per_event_kl_divergence,
    qmc_log_evidence_and_posterior,
    save_conditional_checkpoint,
)
from timetreelm.tree import newick_to_events, parse_newick


def test_bd_bdei_bdss_simulators_and_newick_roundtrip() -> None:
    rng = np.random.default_rng(123)
    trees = [
        simulate_bd(
            r0=2.5, infectious_period=4.0, sampling_proba=0.4, n_tips=35, rng=rng
        ),
        simulate_bdei(
            r0=2.5,
            infectious_period=4.0,
            incubation_ratio=1.8,
            sampling_proba=0.4,
            n_tips=35,
            rng=rng,
        ),
        simulate_bdss(
            r0=2.5,
            infectious_period=4.0,
            x_transmission=6.0,
            fraction_ss=0.12,
            sampling_proba=0.4,
            n_tips=35,
            rng=rng,
        ),
    ]
    for tr in trees:
        assert tr.n_tips == 35
        assert not tr.seq.isochronous
        assert len(tr.event_times) == 2 * 35 - 1
        assert np.all(np.diff(tr.event_times) > 0.0)
        assert tr.root_stem >= 0.0

        nwk = tr.to_newick(include_root_stem=True)
        parsed = parse_newick(nwk)
        assert len(parsed.leaves()) == 35
        assert math.isclose(parsed.dist, tr.root_stem, rel_tol=1e-6, abs_tol=1e-7)
        assert newick_to_events(nwk) == tr.seq


def test_bd_bdei_bdss_timescale_invariance_of_ranked_shape() -> None:
    """Multiplying infectious_period by 10x leaves the ranked shape identical under same RNG."""
    tr1 = simulate_bd(2.8, 1.5, 0.5, 25, rng=np.random.default_rng(99))
    tr2 = simulate_bd(2.8, 15.0, 0.5, 25, rng=np.random.default_rng(99))
    assert tr1.seq == tr2.seq
    assert np.allclose(tr2.event_times, 10.0 * tr1.event_times, rtol=1e-12)

    e1 = simulate_bdei(2.8, 1.5, 2.0, 0.5, 25, rng=np.random.default_rng(100))
    e2 = simulate_bdei(2.8, 15.0, 2.0, 0.5, 25, rng=np.random.default_rng(100))
    assert e1.seq == e2.seq
    assert np.allclose(e2.event_times, 10.0 * e1.event_times, rtol=1e-12)

    s1 = simulate_bdss(2.8, 1.5, 7.0, 0.1, 0.5, 25, rng=np.random.default_rng(101))
    s2 = simulate_bdss(2.8, 15.0, 7.0, 0.1, 0.5, 25, rng=np.random.default_rng(101))
    assert s1.seq == s2.seq
    assert np.allclose(s2.event_times, 10.0 * s1.event_times, rtol=1e-12)


def test_bdss_rates_from_epi_identities() -> None:
    r0, inf_p, x_ss, f_ss = 3.2, 4.5, 7.5, 0.12
    lam_s, lam_n, gamma = bdss_rates_from_epi(r0, inf_p, x_ss, f_ss)
    assert math.isclose(gamma, 1.0 / inf_p, rel_tol=1e-12)
    assert math.isclose(lam_s / lam_n, x_ss, rel_tol=1e-12)
    # Next-generation matrix trace equals R_0.
    r0_check = (f_ss * lam_s + (1.0 - f_ss) * lam_n) / gamma
    assert math.isclose(r0_check, r0, rel_tol=1e-12)
    # Degenerate X_SS = 1 reduces to homogeneous BD.
    ls1, ln1, g1 = bdss_rates_from_epi(r0, inf_p, 1.0, f_ss)
    assert math.isclose(ls1, r0 * g1, rel_tol=1e-12)
    assert math.isclose(ln1, r0 * g1, rel_tol=1e-12)


def test_monotone_clock_warps_preserve_event_sequence() -> None:
    rng = np.random.default_rng(7)
    tr = simulate_bdss(3.0, 5.0, 8.0, 0.1, 0.5, 40, rng=rng)
    nwk = tr.to_newick()
    for warp in [
        power_clock_warp(0.4),
        power_clock_warp(2.5),
        piecewise_clock_warp(0.5, 4.0),
    ]:
        warped_nwk = warp_newick(nwk, warp)
        assert warped_nwk != nwk
        assert newick_to_events(warped_nwk) == tr.seq


def test_bd_analytical_density_normalization_and_automorphism_offset() -> None:
    lam, gamma, p = 2.5, 1.0, 0.5
    p_exact_2 = bd_prob_reach_n(lam / gamma, p, 2)
    p_exact_3 = bd_prob_reach_n(lam / gamma, p, 3)
    assert 0.0 < p_exact_3 < p_exact_2 < 1.0

    # Verify exact +log(n!) difference between unlabeled and labeled densities.
    rng = np.random.default_rng(11)
    for n in [2, 3, 6]:
        tr = simulate_bd(lam / gamma, 1.0 / gamma, p, n, rng=rng)
        lp_unlab = bd_unlabeled_timetree_log_density(
            tr.event_times, tr.seq.events, lam=lam, gamma=gamma, sampling_proba=p
        )
        lp_lab = bd_labeled_timetree_log_density(
            tr.event_times, tr.seq.events, lam=lam, gamma=gamma, sampling_proba=p
        )
        assert math.isclose(lp_unlab - lp_lab, math.lgamma(n + 1), rel_tol=1e-12)

    # Verify exact exchangeability across different topologies with same event types at n=3.
    seqs_3 = enumerate_event_sequences(3, isochronous=False)
    same_e = [s for s in seqs_3 if s.events == (1, -1, -1)]
    assert len(same_e) == 3
    times = np.array([0.2, 0.5, 0.9, 1.4, 2.0])
    lps = [
        bd_unlabeled_timetree_log_density(
            times, s.events, lam=lam, gamma=gamma, sampling_proba=p
        )
        for s in same_e
    ]
    assert np.allclose(lps, lps[0], rtol=1e-13)

    # Importance-sampling check that f_unlabeled integrates to 1 at n=2.
    n_mc = 40_000
    dts = rng.exponential(1.0, size=(n_mc, 3))
    log_q = -dts.sum(axis=1)
    ts = np.cumsum(dts, axis=1)
    vals = [
        math.exp(
            bd_unlabeled_timetree_log_density(
                ts[i],
                (-1,),
                lam=lam,
                gamma=gamma,
                sampling_proba=p,
                condition_on_n=True,
            )
            - log_q[i]
        )
        for i in range(n_mc)
    ]
    assert abs(float(np.mean(vals)) - 1.0) < 0.03


def test_qmc_evidence_kl_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = ConditionalPointerConfig(
        theta_dim=2, isochronous=False, d_model=16, d_cond=16, num_heads=2, num_layers=1
    )
    model = ConditionalFarmratsPointer(cfg)
    model.set_theta_normalization(torch.tensor([2.5, 0.5]), torch.tensor([1.0, 0.2]))

    # Checkpoint round-trip.
    ckpt_path = tmp_path / "cond.pt"
    save_conditional_checkpoint(ckpt_path, model, extra={"tag": "unit_test"})
    loaded, extra = load_conditional_checkpoint(ckpt_path, device="cpu")
    assert extra == {"tag": "unit_test"}

    rng = np.random.default_rng(5)
    seqs = [simulate_bd(2.5, 3.0, 0.5, 12, rng=rng).seq for _ in range(3)]
    fixed = np.array([[0.0, 0.5]] * 3, dtype=np.float64)

    res1 = qmc_log_evidence_and_posterior(
        model,
        seqs,
        free_indices=(0,),
        free_bounds=((1.0, 5.0),),
        fixed_values_per_tree=fixed,
        n_samples=16,
        amp=False,
    )
    res2 = qmc_log_evidence_and_posterior(
        loaded,
        seqs,
        free_indices=(0,),
        free_bounds=((1.0, 5.0),),
        fixed_values_per_tree=fixed,
        n_samples=16,
        amp=False,
    )
    assert math.isclose(res1.log_evidence, res2.log_evidence, rel_tol=1e-6)
    assert np.allclose(res1.posterior_mean, res2.posterior_mean, atol=1e-6)
    assert res1.ci_05[0] <= res1.posterior_mean[0] <= res1.ci_95[0]

    # Per-event KL: KL(P || P) == 0; KL(P || Q) >= 0 and additive.
    th = np.array([2.5, 0.5])
    kl_self = per_event_kl_divergence(model, th, model, th, seqs, n_bins=5)
    assert math.isclose(kl_self.mean_tree_kl_total, 0.0, abs_tol=1e-10)

    # Perturb weights so model_q differs from model_p.
    with torch.no_grad():
        for p_param in loaded.parameters():
            p_param.add_(0.05 * torch.randn_like(p_param))
    kl_diff = per_event_kl_divergence(model, th, loaded, th, seqs, n_bins=5)
    assert kl_diff.mean_tree_kl_offdiag >= 0.0
    assert kl_diff.mean_tree_kl_diag >= 0.0
    assert math.isclose(
        kl_diff.mean_tree_kl_offdiag + kl_diff.mean_tree_kl_diag,
        kl_diff.mean_tree_kl_total,
        rel_tol=1e-12,
    )
    assert kl_diff.mean_tree_kl_total > 0.0
