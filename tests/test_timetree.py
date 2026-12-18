"""Tests for Track B Shape-First full-timetree representation, model, and BD density parity."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from timetreelm.conditional import ConditionalShapeLM, ConditionalShapeLMConfig
from timetreelm.phylodynamics import (
    bd_labeled_timetree_log_density,
    bd_unlabeled_timetree_log_density,
    simulate_bd,
    simulate_bdei,
    simulate_bdss,
)
from timetreelm.sbi import train_conditional_shape_lm
from timetreelm.timetree import (
    Timetree,
    collate_timetrees,
    newick_to_timetree,
    simulated_to_timetree,
    timetree_to_newick,
)
from timetreelm.timetree_model import (
    ConditionalTimingDecoder,
    EnsembleTimingDecoder,
    ShapeFirstTimetreeModel,
    TimetreeLM,
    TimingDecoderConfig,
    load_timing_checkpoint,
    nested_fisher_decomposition,
    save_timing_checkpoint,
    train_timing_decoder,
)
from timetreelm.training import TrainConfig


def test_timetree_newick_roundtrip() -> None:
    rng = np.random.default_rng(42)
    for sim in [
        simulate_bd(2.5, 3.0, 0.5, 25, rng=rng),
        simulate_bdei(2.5, 3.0, 1.5, 0.5, 25, rng=rng),
        simulate_bdss(2.5, 3.0, 6.0, 0.12, 0.5, 25, rng=rng),
    ]:
        tt = simulated_to_timetree(sim, include_root_stem=True)
        nwk = timetree_to_newick(tt, include_root_stem=True)
        tt2 = newick_to_timetree(nwk, include_root_stem=True)
        assert tt2.seq == tt.seq
        assert tt2.root_stem is not None and tt.root_stem is not None
        assert math.isclose(tt2.root_stem, tt.root_stem, rel_tol=1e-11, abs_tol=1e-12)
        assert np.allclose(tt2.waiting_times, tt.waiting_times, rtol=1e-10, atol=1e-12)
        assert np.allclose(
            tt2.event_times(from_origin=True),
            sim.event_times,
            rtol=1e-10,
            atol=1e-12,
        )


def test_timing_decoder_strict_causality_and_dimensional_equivariance() -> None:
    torch.manual_seed(0)
    cfg = TimingDecoderConfig(
        theta_dim=3,
        timescale_index=1,
        include_root_stem=True,
        d_model=16,
        d_cond=16,
        num_heads=2,
        num_encoder_layers=1,
        num_decoder_layers=1,
        num_mixtures=4,
    )
    model = ConditionalTimingDecoder(cfg).double()
    # Perturb weights away from zero-init so AdaLN and decoder blocks are active.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    model.eval()

    rng = np.random.default_rng(7)
    tt = simulated_to_timetree(
        simulate_bd(2.5, 4.0, 0.5, 10, rng=rng), include_root_stem=True
    )
    theta = torch.tensor([[2.5, 4.0, 0.5]], dtype=torch.float64)

    # 1. Strict causality: perturbing waiting_times[k] cannot alter mixture params at j <= k.
    b1 = collate_timetrees([tt], include_root_stem=True, dtype=torch.float64)
    wt_pert = tt.waiting_times.copy()
    k_mod = 5  # interval index k_mod + 1 in full vector with root_stem
    wt_pert[k_mod] *= 3.7
    tt_pert = Timetree(
        seq=tt.seq,
        waiting_times=wt_pert,
        root_stem=tt.root_stem,
        last_parent=tt.last_parent,
    )
    b2 = collate_timetrees([tt_pert], include_root_stem=True, dtype=torch.float64)

    lp1, mu1, sig1, _ = model.forward_mixture_params(b1, theta)
    lp2, mu2, sig2, _ = model.forward_mixture_params(b2, theta)
    cut = k_mod + 2  # positions 0..k_mod+1 inclusive must be identical
    assert torch.allclose(lp1[:, :cut], lp2[:, :cut], atol=1e-13)
    assert torch.allclose(mu1[:, :cut], mu2[:, :cut], atol=1e-13)
    assert torch.allclose(sig1[:, :cut], sig2[:, :cut], atol=1e-13)
    # Downstream position must actually depend on the perturbed interval.
    assert not torch.allclose(mu1[:, cut:], mu2[:, cut:], atol=1e-6)

    # 2. Exact dimensional equivariance: scaling Delta t and tau by c shifts log_prob by -T*log(c).
    c_scale = 5.3
    tt_scaled = Timetree(
        seq=tt.seq,
        waiting_times=tt.waiting_times * c_scale,
        root_stem=tt.root_stem * c_scale if tt.root_stem is not None else None,
        last_parent=tt.last_parent,
    )
    theta_scaled = torch.tensor([[2.5, 4.0 * c_scale, 0.5]], dtype=torch.float64)
    logp_base = float(model.log_prob(tt, theta)[0].item())
    logp_scaled = float(model.log_prob(tt_scaled, theta_scaled)[0].item())
    t_len = tt.m + 1
    assert math.isclose(
        logp_scaled - logp_base,
        -t_len * math.log(c_scale),
        rel_tol=1e-11,
        abs_tol=1e-11,
    )


def test_timing_decoder_density_normalizes_to_one_and_checkpoint_roundtrip(
    tmp_path: Path,
) -> None:
    torch.manual_seed(1)
    cfg = TimingDecoderConfig(
        theta_dim=3,
        timescale_index=1,
        include_root_stem=True,
        d_model=16,
        d_cond=16,
        num_heads=2,
        num_encoder_layers=1,
        num_decoder_layers=1,
        num_mixtures=4,
    )
    model = ConditionalTimingDecoder(cfg)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    model.eval()

    # Checkpoint round-trip.
    ckpt = tmp_path / "timing.pt"
    save_timing_checkpoint(ckpt, model, extra={"check": True})
    loaded, extra = load_timing_checkpoint(ckpt, device="cpu")
    assert extra == {"check": True}

    rng = np.random.default_rng(13)
    sim = simulate_bd(2.5, 2.0, 0.5, 2, rng=rng)
    seq = sim.seq  # n = 2 -> m = 2, T = 3 intervals with root stem.
    theta = torch.tensor([2.5, 2.0, 0.5], dtype=torch.float32)

    # Autoregressive sampling produces valid Timetree with matching log_prob on loaded model.
    gen = torch.Generator().manual_seed(5)
    tt_samp = model.sample_waiting_times(seq, theta, generator=gen)
    assert tt_samp.seq == seq and tt_samp.root_stem is not None
    assert math.isclose(
        float(model.log_prob(tt_samp, theta)[0].item()),
        float(loaded.log_prob(tt_samp, theta)[0].item()),
        rel_tol=1e-6,
    )

    # Monte Carlo importance-sampling check that integral over R_{>0}^3 equals 1.0!
    n_mc = 4096
    # Draw log(dt) ~ N(0, 2^2) so proposal covers wide support on R_{>0}^3.
    u_draw = rng.normal(loc=0.0, scale=2.0, size=(n_mc, 3))
    dt_draw = np.exp(u_draw)
    # Proposal density in dt: q(dt) = prod N(log dt; 0, 4) / dt.
    log_q = np.sum(
        -0.5 * math.log(2.0 * math.pi * 4.0) - 0.5 * (u_draw**2) / 4.0 - u_draw, axis=1
    )
    tts = [
        Timetree(seq=seq, waiting_times=dt_draw[i, 1:], root_stem=float(dt_draw[i, 0]))
        for i in range(n_mc)
    ]
    with torch.no_grad():
        log_p = model.log_prob(tts, theta).numpy().astype(np.float64)
    integral_est = float(np.mean(np.exp(log_p - log_q)))
    assert abs(integral_est - 1.0) < 0.06, (
        f"Expected integral ~ 1.0, got {integral_est:.4f}"
    )


def test_bd_analytical_density_parity_and_nested_fisher() -> None:
    """Gate G1: Train small Shape-First NLE on BD (n in [4, 7]) and verify exact BD parity."""
    rng = np.random.default_rng(2026)
    n_train = 1200
    n_val = 200
    train_tts: list[Timetree] = []
    train_th_full: list[list[float]] = []
    train_th_shape: list[list[float]] = []

    for _ in range(n_train + n_val):
        n_tips = int(rng.integers(4, 8))
        r0 = float(rng.uniform(1.5, 4.0))
        inf_p = float(rng.uniform(1.0, 5.0))
        p = float(rng.uniform(0.2, 0.9))
        sim = simulate_bd(r0, inf_p, p, n_tips, rng=rng)
        train_tts.append(simulated_to_timetree(sim, include_root_stem=True))
        train_th_full.append([r0, inf_p, p])
        train_th_shape.append([r0, p])

    th_full_arr = np.asarray(train_th_full, dtype=np.float32)
    th_shape_arr = np.asarray(train_th_shape, dtype=np.float32)
    tr_tts, va_tts = train_tts[:n_train], train_tts[n_train:]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    shape_model = ConditionalShapeLM(
        ConditionalShapeLMConfig(
            theta_dim=2,
            isochronous=False,
            d_model=32,
            d_cond=32,
            num_heads=2,
            num_layers=2,
        )
    )
    train_conditional_shape_lm(
        shape_model,
        [tt.seq for tt in tr_tts],
        th_shape_arr[:n_train],
        val_seqs=[tt.seq for tt in va_tts],
        val_thetas=th_shape_arr[n_train:],
        config=TrainConfig(
            epochs=15, batch_size=64, lr=3e-3, seed=0, device=device, restore_best=True
        ),
    )

    timing_model = ConditionalTimingDecoder(
        TimingDecoderConfig(
            theta_dim=3,
            timescale_index=1,
            include_root_stem=True,
            d_model=32,
            d_cond=32,
            num_heads=2,
            num_encoder_layers=2,
            num_decoder_layers=2,
            num_mixtures=6,
        )
    )
    train_timing_decoder(
        timing_model,
        tr_tts,
        th_full_arr[:n_train],
        val_timetrees=va_tts,
        val_thetas=th_full_arr[n_train:],
        config=TrainConfig(
            epochs=25, batch_size=64, lr=3e-3, seed=1, device=device, restore_best=True
        ),
    )

    joint = TimetreeLM(
        shape_model, timing_model, shape_param_indices=(0, 2)
    )
    joint.eval()

    # Evaluate exact analytical unlabeled BD density vs Shape-First surrogate on held-out trees!
    exact_unlab = []
    exact_lab_plus_fac = []
    surr_lp = []
    n_events_list = []
    with torch.no_grad():
        for i, tt in enumerate(va_tts):
            r0, inf_p, p = [float(x) for x in th_full_arr[n_train + i]]
            gamma = 1.0 / inf_p
            lam = r0 * gamma
            ev_times = tt.event_times(from_origin=True)
            lp_u = bd_unlabeled_timetree_log_density(
                ev_times, tt.seq.events, lam=lam, gamma=gamma, sampling_proba=p
            )
            lp_l = bd_labeled_timetree_log_density(
                ev_times, tt.seq.events, lam=lam, gamma=gamma, sampling_proba=p
            )
            th_t = torch.tensor([r0, inf_p, p], dtype=torch.float32)
            lp_s = float(joint.log_prob(tt, th_t)[0].item())
            exact_unlab.append(lp_u)
            exact_lab_plus_fac.append(lp_l + math.lgamma(tt.n_tips + 1))
            surr_lp.append(lp_s)
            n_events_list.append(2 * tt.n_tips - 1)

    eu = np.asarray(exact_unlab)
    el = np.asarray(exact_lab_plus_fac)
    sl = np.asarray(surr_lp)
    assert np.allclose(eu, el, rtol=1e-12)  # exact +log(n!) Table 1 identity

    mean_exact_nll = float(-np.mean(eu))
    mean_surr_nll = float(-np.mean(sl))
    nll_gap_per_event = abs(mean_surr_nll - mean_exact_nll) / float(
        np.mean(n_events_list)
    )
    corr = float(np.corrcoef(eu, sl)[0, 1])
    assert nll_gap_per_event < 0.08, (
        f"BD density parity gap too large: {nll_gap_per_event:.4f} nats/event "
        f"(exact={mean_exact_nll:.3f}, surr={mean_surr_nll:.3f})"
    )
    assert corr > 0.97, (
        f"Expected high log-density correlation with exact BD, got r={corr:.4f}"
    )

    # Verify nested Fisher decomposition: I_shape(inf_p, inf_p) == 0, I_timing(inf_p, inf_p) > 0!
    fixed_tts = [
        simulated_to_timetree(
            simulate_bd(2.5, 3.0, 0.5, 6, rng=rng), include_root_stem=True
        )
        for _ in range(25)
    ]
    nf = nested_fisher_decomposition(joint, fixed_tts, np.array([2.5, 3.0, 0.5]))
    assert math.isclose(float(nf.fisher_shape[1, 1]), 0.0, abs_tol=1e-12)
    assert float(nf.fisher_timing[1, 1]) > 0.1
    assert float(nf.shape_fraction_diag[1]) == 0.0


@pytest.mark.parametrize("isochronous", [True, False])
def test_ensemble_conditional_pointer_normalization_and_jensen(
    isochronous: bool,
) -> None:
    """Per-step mixture ensemble is strictly normalized and obeys Jensen's inequality."""
    from timetreelm.conditional import (
        ConditionalShapeLM,
        ConditionalShapeLMConfig,
        EnsembleConditionalShapeLM,
    )
    from timetreelm.events import enumerate_event_sequences

    n_tips = 4
    seqs = enumerate_event_sequences(n_tips, isochronous=isochronous)
    members = []
    for seed in range(3):
        torch.manual_seed(100 + seed)
        m = ConditionalShapeLM(
            ConditionalShapeLMConfig(
                theta_dim=2,
                isochronous=isochronous,
                d_model=16,
                d_cond=16,
                num_heads=2,
                num_layers=1,
            )
        )
        # Perturb output heads away from zero so members genuinely differ.
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.25 * torch.randn_like(p))
        m.eval()
        members.append(m)

    ens = EnsembleConditionalShapeLM(members)
    theta = torch.tensor([1.5, 0.4], dtype=torch.float32)
    with torch.no_grad():
        ens_lps = ens.log_prob(seqs, theta)
        total_prob = float(torch.exp(ens_lps).sum().item())
        assert math.isclose(total_prob, 1.0, rel_tol=1e-5, abs_tol=1e-5)

        member_lps = torch.stack([m.log_prob(seqs, theta) for m in members], dim=0)
        mean_member_nll = float(-member_lps.mean().item())
        ens_nll = float(-ens_lps.mean().item())
        assert ens_nll < mean_member_nll

        # Verify event_conditionals returns exact per-step probability average
        ec_ens = ens.event_conditionals(seqs[0], theta)
        ec_members = [m.event_conditionals(seqs[0], theta) for m in members]
        avg_parent = np.mean([c.parent_probs for c in ec_members], axis=0)
        avg_diag = np.mean([c.diag_prob_minus for c in ec_members], axis=0)
        np.testing.assert_allclose(ec_ens.parent_probs, avg_parent, atol=1e-6)
        np.testing.assert_allclose(ec_ens.diag_prob_minus, avg_diag, atol=1e-6)


def test_ensemble_timing_decoder_equivariance_and_jensen() -> None:
    """Per-step timing ensemble preserves exact dimensional equivariance and Jensen's inequality."""
    from timetreelm.timetree_model import EnsembleTimingDecoder

    rng = np.random.default_rng(77)
    tts = [
        simulated_to_timetree(
            simulate_bd(2.5, 3.0, 0.5, 8, rng=rng), include_root_stem=True
        )
        for _ in range(6)
    ]
    members = []
    for seed in range(3):
        torch.manual_seed(200 + seed)
        m = ConditionalTimingDecoder(
            TimingDecoderConfig(
                theta_dim=3,
                timescale_index=1,
                include_root_stem=True,
                d_model=16,
                d_cond=16,
                num_heads=2,
                num_encoder_layers=1,
                num_decoder_layers=1,
                num_mixtures=4,
            )
        )
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.15 * torch.randn_like(p))
        m.eval()
        members.append(m)

    ens = EnsembleTimingDecoder(members)
    theta = torch.tensor([2.5, 3.0, 0.5], dtype=torch.float32)
    scale = 2.75
    scaled_tts = [
        Timetree(
            seq=tt.seq,
            waiting_times=tt.waiting_times * scale,
            root_stem=None if tt.root_stem is None else tt.root_stem * scale,
        )
        for tt in tts
    ]
    theta_scaled = torch.tensor([2.5, 3.0 * scale, 0.5], dtype=torch.float32)
    with torch.no_grad():
        lp_orig = ens.log_prob(tts, theta)
        lp_scaled = ens.log_prob(scaled_tts, theta_scaled)
        n_intervals = torch.tensor(
            [
                len(tt.waiting_times) + (1 if tt.root_stem is not None else 0)
                for tt in tts
            ],
            dtype=lp_orig.dtype,
        )
        expected = lp_orig - n_intervals * math.log(scale)
        assert torch.allclose(lp_scaled, expected, atol=1e-4, rtol=1e-4)

        member_lps = torch.stack([m.log_prob(tts, theta) for m in members], dim=0)
        assert float(-lp_orig.mean().item()) < float(-member_lps.mean().item())


def test_timetreelm_alias_and_joint_sampling() -> None:
    """TimetreeLM is the primary joint class (with ShapeFirstTimetreeModel alias) and samples full timetrees."""
    assert ShapeFirstTimetreeModel is TimetreeLM

    torch.manual_seed(0)
    shape_m = ConditionalShapeLM(
        ConditionalShapeLMConfig(
            theta_dim=2,
            isochronous=False,
            d_model=16,
            num_heads=2,
            num_layers=1,
            d_ff=32,
        )
    )
    timing_members = [
        ConditionalTimingDecoder(
            TimingDecoderConfig(
                theta_dim=3,
                timescale_index=1,
                include_root_stem=True,
                d_model=16,
                num_heads=2,
                num_encoder_layers=1,
                num_decoder_layers=1,
                d_ff=32,
                num_mixtures=4,
            )
        )
        for _ in range(2)
    ]
    shape_m.eval()
    for m in timing_members:
        m.eval()

    theta = torch.tensor([2.5, 4.0, 0.4], dtype=torch.float32)

    for timing_comp in (timing_members[0], EnsembleTimingDecoder(timing_members)):
        joint = TimetreeLM(shape_m, timing_comp, shape_param_indices=(0, 2))
        gen = torch.Generator().manual_seed(7)
        tts, lps = joint.sample(n_tips=8, theta=theta, n_samples=3, generator=gen)
        assert len(tts) == 3
        assert lps.shape == (3,)
        for tt in tts:
            assert tt.n_tips == 8
            assert not tt.seq.isochronous
            assert tt.root_stem is not None and tt.root_stem > 0.0
            assert np.all(tt.waiting_times > 0.0)
        recomputed = joint.log_prob(tts, theta)
        assert torch.allclose(lps, recomputed, atol=1e-5, rtol=1e-5)

