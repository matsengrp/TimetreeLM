"""Tests for cached shape encoding and viral pooled adaptive-tau + box refinement (#2)."""

from __future__ import annotations

import math
import os
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.special import gammaln

from benchmarks.phylodeep_track_b import (
    build_factored_grid,
    summarize_weighted_posterior,
)
from benchmarks.viral_adaptive_inference import (
    NeuralViralGroupEvaluator,
    evaluate_group_adaptive_tau,
    refine_viral_group_posterior,
)
from timetreelm.conditional import ConditionalShapeLM, ConditionalShapeLMConfig
from timetreelm.phylodynamics import (
    PHYLODEEP_INFECTIOUS_PERIOD_BOUNDS,
    PHYLODEEP_R0_BOUNDS,
    bd_prob_reach_n,
    bd_unlabeled_timetree_log_density,
    simulate_bd,
)
from timetreelm.timetree import (
    Timetree,
    collate_timetrees,
    newick_to_timetree,
    simulated_to_timetree,
)
from timetreelm.timetree_model import (
    ConditionalTimingDecoder,
    EnsembleTimingDecoder,
    TimetreeLM,
    TimingDecoderConfig,
)


def _bd_log_density_vec(
    tt: Timetree, r0: np.ndarray, tau: np.ndarray, rho: float
) -> np.ndarray:
    """Vectorized fp64 Stadler (2010) unlabeled BD log-density matching scalar to ~1e-12."""
    ev_t = tt.event_times(from_origin=True)
    events = np.asarray(tt.seq.events, dtype=np.int64)
    n_tips = tt.n_tips
    t_end = float(ev_t[-1])

    branch_taus = np.concatenate(
        [np.array([t_end - float(ev_t[0])]), t_end - ev_t[1:-1][events == 1]]
    )
    sample_taus = np.concatenate(
        [np.array([0.0]), t_end - ev_t[1:-1][events != 1]]
    )

    r0 = np.asarray(r0, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)
    gamma = 1.0 / tau
    lam = r0 * gamma
    psi = gamma * rho

    c1 = np.sqrt((lam - gamma) ** 2 + 4.0 * lam * psi)
    c2 = -(lam - gamma) / c1

    def log_q_tilde(t_arr: np.ndarray) -> np.ndarray:
        e1 = np.exp(-c1[..., None] * t_arr)
        e2 = e1 * e1
        c2e = c2[..., None]
        inner = (1.0 + c2e) ** 2 + 2.0 * (1.0 - c2e * c2e) * e1 + ((1.0 - c2e) ** 2) * e2
        return math.log(4.0) - (c1[..., None] * t_arr + np.log(inner))

    log_p = (
        (n_tips - 1) * math.log(2.0)
        + log_q_tilde(np.array([t_end]))[..., 0]
        + (n_tips - 1) * np.log(lam)
        + np.sum(log_q_tilde(branch_taus), axis=-1)
        + n_tips * np.log(psi)
        - np.sum(log_q_tilde(sample_taus), axis=-1)
    )

    # Exact probability of reaching n_tips depends only on r0 and rho.
    r0_flat, inv = np.unique(r0.reshape(-1), return_inverse=True)
    log_p_reach_u = np.array(
        [math.log(bd_prob_reach_n(float(r), rho, n_tips)) for r in r0_flat],
        dtype=np.float64,
    )
    log_p_reach = log_p_reach_u[inv].reshape(r0.shape)
    return log_p - log_p_reach


def _bd_log_density_grid(
    tt: Timetree, r0_1d: np.ndarray, tau_1d: np.ndarray, rho: float
) -> np.ndarray:
    """Fast exact Stadler (2010) unlabeled BD log-density on (len(r0_1d), len(tau_1d)).

    Memory-efficient chunked evaluation over r0_1d for 400 x 2,000 trapezoid references.
    """
    ev_t = tt.event_times(from_origin=True)
    events = np.asarray(tt.seq.events, dtype=np.int64)
    n_tips = tt.n_tips
    t_end = float(ev_t[-1])

    branch_taus = np.concatenate(
        [np.array([t_end - float(ev_t[0])]), t_end - ev_t[1:-1][events == 1]]
    )
    sample_taus = np.concatenate(
        [np.array([0.0]), t_end - ev_t[1:-1][events != 1]]
    )

    r0 = np.asarray(r0_1d, dtype=np.float64)
    tau = np.asarray(tau_1d, dtype=np.float64)
    inv_tau = 1.0 / tau  # (U,)
    # c1(r0, tau) = inv_tau * g1(r0), c2(r0) independent of tau!
    g1 = np.sqrt((r0 - 1.0) ** 2 + 4.0 * r0 * rho)  # (R,)
    c2 = -(r0 - 1.0) / g1  # (R,)
    a_c = (1.0 + c2) ** 2
    b_c = 2.0 * (1.0 - c2 * c2)
    d_c = (1.0 - c2) ** 2

    log_p_reach = np.array(
        [math.log(bd_prob_reach_n(float(r), rho, n_tips)) for r in r0],
        dtype=np.float64,
    )  # (R,)

    # Constant + rate terms:
    # (n-1)*log(2) + (n-1)*log(r0/tau) + n*log(rho/tau) + log_q(t_end) - log_p_reach
    # Note: log_q_tilde(tau_k) = log(4) - c1*tau_k - log(a + b*e1 + d*e1^2).
    # Sum over (n-1) branch_taus + t_end minus n sample_taus: log(4) cancels completely!
    sum_b = float(np.sum(branch_taus)) + t_end
    sum_s = float(np.sum(sample_taus))
    net_linear_t = sum_s - sum_b  # coefficient of c1 in +sum_b(-c1*t) - sum_s(-c1*t)

    # All event times for inner-log term: positive sign for sample_taus, negative for branch_taus + t_end
    pos_t = sample_taus[sample_taus > 0.0]  # tau=0 has inner=(1+c2)^2+2(1-c2^2)+(1-c2)^2 = 4 -> log(4)
    neg_t = np.concatenate([branch_taus, np.array([t_end])])
    n_zero_s = int(np.sum(sample_taus == 0.0))

    out = np.empty((len(r0), len(tau)), dtype=np.float64)
    const_term = (
        (n_tips - 1) * math.log(2.0)
        + n_tips * math.log(rho)
        + n_zero_s * math.log(4.0)
    )
    log_tau = np.log(tau)

    # Process in small R-chunks so peak RAM stays < 20 MB and cache-hot.
    for i in range(len(r0)):
        c1_row = g1[i] * inv_tau  # (U,)
        ai, bi, di = a_c[i], b_c[i], d_c[i]
        acc = (
            const_term
            + (n_tips - 1) * math.log(r0[i])
            - (2 * n_tips - 1) * log_tau
            + c1_row * net_linear_t
            - log_p_reach[i]
        )
        # Sum -log(a + b*e1 + d*e1^2) over neg_t in sub-chunks
        for s0 in range(0, len(neg_t), 64):
            e1 = np.exp(-np.outer(c1_row, neg_t[s0 : s0 + 64]))
            acc -= np.log(ai + e1 * (bi + di * e1)).sum(axis=1)
        for s0 in range(0, len(pos_t), 64):
            e1 = np.exp(-np.outer(c1_row, pos_t[s0 : s0 + 64]))
            acc += np.log(ai + e1 * (bi + di * e1)).sum(axis=1)
        out[i] = acc
    return out


def _reference_from_ll_grid(
    ll: np.ndarray, r0_grid: np.ndarray, u_grid: np.ndarray
) -> dict[str, float]:
    r0_lo, r0_hi = float(r0_grid[0]), float(r0_grid[-1])
    t_lo, t_hi = math.exp(float(u_grid[0])), math.exp(float(u_grid[-1]))
    dr0 = r0_grid[1] - r0_grid[0]
    du = u_grid[1] - u_grid[0]

    w_r0 = np.full(len(r0_grid), dr0 / (r0_hi - r0_lo))
    w_r0[0] *= 0.5
    w_r0[-1] *= 0.5
    w_u = np.full(len(u_grid), du / (t_hi - t_lo))
    w_u[0] *= 0.5
    w_u[-1] *= 0.5

    log_prior_w = np.log(w_r0)[:, None] + np.log(w_u)[None, :] + u_grid[None, :]
    lw = ll + log_prior_w
    mx = float(np.max(lw))
    w = np.exp(lw - mx)
    s_w = float(np.sum(w))
    log_z = mx + math.log(s_w)
    w /= s_w

    w_r0_marg = w.sum(axis=1)
    w_u_marg = w.sum(axis=0)
    tau_grid = np.exp(u_grid)

    def q_1d(vals: np.ndarray, weights: np.ndarray, q: float) -> float:
        cdf = (np.cumsum(weights) - 0.5 * weights) / float(np.sum(weights))
        return float(np.interp(q, cdf, vals))

    return {
        "log_z": log_z,
        "r0_q05": q_1d(r0_grid, w_r0_marg, 0.05),
        "r0_q95": q_1d(r0_grid, w_r0_marg, 0.95),
        "tau_q05": q_1d(tau_grid, w_u_marg, 0.05),
        "tau_q95": q_1d(tau_grid, w_u_marg, 0.95),
    }


def _exact_bd_group_log_density(
    tts: list[Timetree], rho: float, r0: np.ndarray, tau: np.ndarray
) -> np.ndarray:
    """Sum exact unlabeled Stadler BD log-density across tts for broadcastable (r0, tau)."""
    tot = np.zeros(np.broadcast_shapes(r0.shape, tau.shape), dtype=np.float64)
    for tt in tts:
        tot += _bd_log_density_vec(tt, r0, tau, rho)
    return tot


def test_vectorized_bd_matches_scalar():
    rng = np.random.default_rng(7)
    sim = simulate_bd(2.4, 4.5, 0.3, 60, rng=rng)
    tt = simulated_to_timetree(sim, include_root_stem=True)
    ev_t = tt.event_times(from_origin=True)
    r0s = np.array([1.5, 2.4, 3.8])
    taus = np.array([2.0, 4.5, 8.2])
    vec = _bd_log_density_vec(tt, r0s, taus, 0.3)
    for i in range(len(r0s)):
        gamma = 1.0 / taus[i]
        lam = r0s[i] * gamma
        ref = bd_unlabeled_timetree_log_density(
            ev_t, tt.seq.events, lam=lam, gamma=gamma, sampling_proba=0.3
        )
        assert abs(vec[i] - ref) < 1e-10


def test_cached_shape_encoding_exact_parity():
    torch.manual_seed(0)
    rng = np.random.default_rng(11)
    tts = [
        simulated_to_timetree(
            simulate_bd(2.2, 3.0, 0.4, 25, rng=rng), include_root_stem=True
        )
        for _ in range(2)
    ]
    cfg_t = TimingDecoderConfig(
        theta_dim=3,
        timescale_index=1,
        include_root_stem=True,
        d_model=32,
        d_cond=32,
        num_heads=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        num_mixtures=4,
    )
    members = [ConditionalTimingDecoder(cfg_t).eval() for _ in range(3)]
    ens = EnsembleTimingDecoder(members).eval()

    cfg_s = ConditionalShapeLMConfig(
        theta_dim=2, isochronous=False, d_model=32, d_cond=32, num_heads=4, num_layers=2
    )
    shape_m = ConditionalShapeLM(cfg_s).eval()
    joint = TimetreeLM(shape_m, ens, shape_param_indices=(0, 2))

    # Single member and ensemble parity against standard forward()
    batch = collate_timetrees(tts, include_root_stem=True)
    theta = torch.tensor([[2.1, 3.4, 0.4], [3.5, 6.2, 0.4]], dtype=torch.float32)
    tau = theta[:, 1]
    with torch.no_grad():
        ref_single = members[0](batch, theta)
        c0, h0 = members[0].encode_condition_and_shape(batch, theta)
        got_single = members[0].forward_from_encoded(batch, c0, h0, tau)
        torch.testing.assert_close(got_single, ref_single, atol=1e-5, rtol=1e-5)

        ref_ens = ens(batch, theta)
        enc_ens = ens.encode_condition_and_shape(batch, theta)
        got_ens = ens.forward_from_encoded(batch, enc_ens, tau)
        torch.testing.assert_close(got_ens, ref_ens, atol=1e-5, rtol=1e-5)

    # NeuralViralGroupEvaluator parity against evaluate_group_adaptive_tau with standard forward
    ev_neural = NeuralViralGroupEvaluator(
        joint, tts, np.array([0.4, 0.4]), amp=False, shape_batch_size=8, timing_batch_size=16
    )
    pts = np.array([[1.8], [2.6], [3.9]], dtype=np.float64)
    got = ev_neural.evaluate_adaptive_tau(pts, tau_coarse=8, tau_grid=6)

    def ref_timing(dpts: np.ndarray, tau_mat: np.ndarray) -> np.ndarray:
        s_n, g_n = tau_mat.shape
        out = np.zeros((s_n, g_n), dtype=np.float64)
        with torch.no_grad():
            for tt in tts:
                b = collate_timetrees([tt] * (s_n * g_n), include_root_stem=True)
                th = np.empty((s_n * g_n, 3), dtype=np.float32)
                th[:, 0] = np.repeat(dpts[:, 0], g_n)
                th[:, 1] = tau_mat.reshape(-1)
                th[:, 2] = 0.4
                lp = ens(b, torch.from_numpy(th)).numpy().reshape(s_n, g_n)
                out += lp
        return out

    ref = evaluate_group_adaptive_tau(
        ev_neural.eval_shape, ref_timing, pts, tau_coarse=8, tau_grid=6
    )
    np.testing.assert_allclose(got["total_marg_ll"], ref["total_marg_ll"], atol=1e-4)
    np.testing.assert_allclose(got["t_ll"], ref["t_ll"], atol=1e-4)


@pytest.mark.parametrize("tau_bounds", [(1.0, 10.0), (1.0, 20.0)])
def test_uniform_tau_prior_normalization(tau_bounds):
    pts = np.array([[1.5], [3.0], [4.5]])
    ev = evaluate_group_adaptive_tau(
        lambda x: np.zeros(len(x)),
        lambda x, t: np.zeros_like(t),
        pts,
        tau_bounds=tau_bounds,
        tau_coarse=24,
        tau_grid=20,
    )
    np.testing.assert_allclose(ev["timing_marg_ll"], 0.0, atol=1e-12)


def _load_or_simulate_bd_groups() -> list[dict]:
    cache = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "phylodeep_track_a"
        / "multi_k_data_g20_k20_s2803.pkl"
    )
    if cache.exists():
        from benchmarks.phylodeep_track_a import load_pickle_compat

        groups = load_pickle_compat(cache)
        return [g for g in groups if g["model"] == "BD"]

    # Deterministic fallback if the cached multi-K pickle is absent (e.g. clean CI checkout).
    rng = np.random.default_rng(2803)
    out = []
    for _ in range(6):
        r0 = float(rng.uniform(1.3, 4.5))
        tau = float(rng.uniform(1.5, 9.0))
        rho = float(rng.uniform(0.1, 0.8))
        tts = [
            simulated_to_timetree(
                simulate_bd(r0, tau, rho, int(rng.integers(200, 350)), rng=rng),
                include_root_stem=True,
            )
            for _ in range(20)
        ]
        out.append({"model": "BD", "params": {"sampling_proba": rho}, "tts": tts})
    return out


def test_exact_bd_integrator_matches_dense_reference():
    """Exact-BD no-network criterion from matsengrp/timetreelm#2 across all 20 BD groups.

    Evaluates K = 1, 5, 20 in one pass per group against the exact 400 (R0) x 2,000 (log tau)
    trapezoid reference on [1, 5] x [1, 10] with Jacobian tau.
    Pass criteria:
      - |dlogZ| <= 0.05 nats in every cell;
      - 5% and 95% quantiles of R0 and tau within 5% of reference interval width;
      - ESS >= 100 in every cell;
      - old 16-node linear tau x 64-Sobol grid fails the same check.
    """
    bd_groups = _load_or_simulate_bd_groups()
    if (
        os.environ.get(
            "TIMETREELM_FULL_BD_CHECK",
            os.environ.get("FARMRATS2_FULL_BD_CHECK", "0"),
        )
        != "1"
    ):
        bd_groups = bd_groups[:4]
    r0_grid = np.linspace(*PHYLODEEP_R0_BOUNDS, 400)
    u_grid = np.linspace(
        math.log(PHYLODEEP_INFECTIOUS_PERIOD_BOUNDS[0]),
        math.log(PHYLODEEP_INFECTIOUS_PERIOD_BOUNDS[1]),
        2000,
    )
    tau_grid = np.exp(u_grid)

    max_dlogz = {1: 0.0, 5: 0.0, 20: 0.0}
    min_ess = {1: float("inf"), 5: float("inf"), 20: float("inf")}
    old_max_err = {1: 0.0, 5: 0.0, 20: 0.0}

    _, _, old_lw, old_pts = build_factored_grid("BD", seed=303, tau_grid_override=16)

    for g_idx, grp in enumerate(bd_groups):
        rho = float(grp["params"]["sampling_proba"])
        all_tts = (
            grp["tts"]
            if "tts" in grp
            else [
                newick_to_timetree(nwk, include_root_stem=True)
                for nwk in grp["newicks"][:20]
            ]
        )

        # Accumulate exact 400 x 2,000 reference grid incrementally across trees 0..19.
        ll_ref_acc = np.zeros((400, 2000), dtype=np.float64)
        old_ll_acc = np.zeros(len(old_pts), dtype=np.float64)
        for t_idx, tt in enumerate(all_tts):
            ll_ref_acc += _bd_log_density_grid(tt, r0_grid, tau_grid, rho)
            old_ll_acc += _bd_log_density_vec(tt, old_pts[:, 0], old_pts[:, 1], rho)
            k_pool = t_idx + 1
            if k_pool not in (1, 5, 20):
                continue

            ref = _reference_from_ll_grid(ll_ref_acc, r0_grid, u_grid)
            tts_k = all_tts[:k_pool]

            def eval_fn(
                dimless_pts: np.ndarray,
                *,
                tau_search_bounds: tuple[float, float] | None = None,
                tau_coarse: int = 20,
                tau_grid: int = 16,
                coarse_only: bool = False,
                _tts=tts_k,
                _rho=rho,
            ) -> dict[str, np.ndarray]:
                return evaluate_group_adaptive_tau(
                    lambda x: np.zeros(len(x), dtype=np.float64),
                    lambda x, tau_mat: _exact_bd_group_log_density(
                        _tts, _rho, x[:, 0:1], tau_mat
                    ),
                    dimless_pts,
                    tau_search_bounds=tau_search_bounds,
                    tau_coarse=tau_coarse,
                    tau_grid=tau_grid,
                    tau_drop=20.0,
                    coarse_only=coarse_only,
                )

            res = refine_viral_group_posterior(
                "BD",
                eval_fn,
                stage_counts=(96, 96, 384),
                log_drop=15.0,
                seed=303 + g_idx,
            )

            dlogz = abs(res["log_evidence"] - ref["log_z"])
            max_dlogz[k_pool] = max(max_dlogz[k_pool], dlogz)
            min_ess[k_pool] = min(min_ess[k_pool], res["ess"])

            assert dlogz <= 0.05, (
                f"BD K={k_pool} group {g_idx}: |dlogZ|={dlogz:.4f} > 0.05 "
                f"(got {res['log_evidence']:.4f}, ref {ref['log_z']:.4f})"
            )
            assert res["ess"] >= 100.0, (
                f"BD K={k_pool} group {g_idx}: ESS={res['ess']:.1f} < 100"
            )

            r0_w = max(ref["r0_q95"] - ref["r0_q05"], 1e-6)
            tau_w = max(ref["tau_q95"] - ref["tau_q05"], 1e-6)
            assert abs(res["ci_05"][0] - ref["r0_q05"]) <= 0.05 * r0_w
            assert abs(res["ci_95"][0] - ref["r0_q95"]) <= 0.05 * r0_w
            assert abs(res["ci_05"][1] - ref["tau_q05"]) <= 0.05 * tau_w
            assert abs(res["ci_95"][1] - ref["tau_q95"]) <= 0.05 * tau_w

            old_ev = summarize_weighted_posterior(old_pts, old_ll_acc, old_lw)["log_evidence"]
            old_max_err[k_pool] = max(old_max_err[k_pool], abs(old_ev - ref["log_z"]))

    for k_pool in (1, 5, 20):
        print(
            f"  [Exact BD K={k_pool:2d}] max |dlogZ|={max_dlogz[k_pool]:.5f} nats | "
            f"min ESS={min_ess[k_pool]:.1f} | old 16-node max |dlogZ|={old_max_err[k_pool]:.3f} nats"
        )
        assert old_max_err[k_pool] > 0.5, (
            f"Expected old 16-node grid to fail at K={k_pool}, got max err {old_max_err[k_pool]:.4f}"
        )


def test_defensive_student_t_3d_curved_ridge():
    """Verify defensive Student-t5 + uniform-box Stage 2 IS on a sharp 3D curved BDSS-like ridge.

    Checks exact unbiased log Z, 5%/95% quantiles, and ESS >= 150 against a 200k-point
    exact-marginalized reference on a banana-shaped (R_0, x_transmission, fraction_ss) + tau target.
    """
    from benchmarks.viral_adaptive_inference import VIRAL_DIMLESS_BOUNDS

    bounds = VIRAL_DIMLESS_BOUNDS["BDSS"]
    lo0 = np.array([b[0] for b in bounds], dtype=np.float64)
    hi0 = np.array([b[1] for b in bounds], dtype=np.float64)
    log_v0 = float(np.sum(np.log(hi0 - lo0)))
    tau_bounds = (1.0, 10.0)
    t_lo, t_hi = tau_bounds

    def shape_ll(pts: np.ndarray) -> np.ndarray:
        r0 = pts[:, 0]
        x = pts[:, 1]
        f = pts[:, 2]
        # Curved superspreading ridge: f * (x - 1) ~ 0.65 (tight across ridge, broad along it)
        ridge = f * (x - 1.0) - 0.65
        return (
            -0.5 * ((r0 - 1.55) / 0.14) ** 2
            - 0.5 * (ridge / 0.08) ** 2
            - 0.5 * ((x - 6.0) / 1.8) ** 2
        )

    def timing_ll(pts: np.ndarray, tau_mat: np.ndarray) -> np.ndarray:
        # Coupled log-tau peak shifting with R_0, width ~0.08 in log(tau)
        u_peak = np.log(4.5) + 0.25 * (pts[:, 0:1] - 1.55)
        u = np.log(tau_mat)
        return -0.5 * ((u - u_peak) / 0.08) ** 2

    # High-precision reference via 200k Sobol draws in eta x exact 64-node GL in log(tau)
    from scipy.stats import qmc

    unit = qmc.Sobol(d=3, scramble=True, seed=99).random_base2(m=17)  # 131,072 pts
    ref_pts = qmc.scale(unit, lo0, hi0)
    s_ref = shape_ll(ref_pts)
    gl_x, gl_w = np.polynomial.legendre.leggauss(64)
    u_lo, u_hi = math.log(t_lo), math.log(t_hi)
    u_nodes = 0.5 * (u_lo + u_hi) + 0.5 * (u_hi - u_lo) * gl_x
    log_w_u = np.log(0.5 * (u_hi - u_lo) * gl_w) + u_nodes - math.log(t_hi - t_lo)
    # Chunked reference marginalization
    tm_ref = np.empty(len(ref_pts), dtype=np.float64)
    tau_mean_cond = np.empty(len(ref_pts), dtype=np.float64)
    tau_1d = np.exp(u_nodes)
    for st in range(0, len(ref_pts), 8192):
        en = min(st + 8192, len(ref_pts))
        tll = timing_ll(ref_pts[st:en], np.broadcast_to(tau_1d[None, :], (en - st, 64)))
        lw = tll + log_w_u[None, :]
        m = lw.max(axis=1, keepdims=True)
        w = np.exp(lw - m)
        tm_ref[st:en] = m[:, 0] + np.log(w.sum(axis=1))
        tau_mean_cond[st:en] = (w @ tau_1d) / w.sum(axis=1)

    tot_ref = s_ref + tm_ref
    m_r = float(tot_ref.max())
    w_r = np.exp(tot_ref - m_r)
    ref_log_z = m_r + math.log(float(w_r.mean()))
    w_r /= float(w_r.sum())
    ref_mean_r0 = float(np.sum(w_r * ref_pts[:, 0]))
    ref_mean_tau = float(np.sum(w_r * tau_mean_cond))
    ref_mean_x = float(np.sum(w_r * ref_pts[:, 1]))
    ref_mean_f = float(np.sum(w_r * ref_pts[:, 2]))

    def eval_fn(
        dimless_pts: np.ndarray,
        *,
        tau_search_bounds: tuple[float, float] | None = None,
        tau_coarse: int = 20,
        tau_grid: int = 16,
        coarse_only: bool = False,
    ) -> dict[str, np.ndarray]:
        return evaluate_group_adaptive_tau(
            shape_ll,
            timing_ll,
            dimless_pts,
            tau_bounds=tau_bounds,
            tau_search_bounds=tau_search_bounds,
            tau_coarse=tau_coarse,
            tau_grid=tau_grid,
            coarse_only=coarse_only,
        )

    r_st1 = refine_viral_group_posterior(
        "BDSS", eval_fn, stage_counts=(256, 256, 512), seed=101, use_student_t_final=True
    )
    r_st2 = refine_viral_group_posterior(
        "BDSS", eval_fn, stage_counts=(256, 256, 512), seed=202, use_student_t_final=True
    )
    r_unif = refine_viral_group_posterior(
        "BDSS", eval_fn, stage_counts=(256, 256, 512), seed=101, use_student_t_final=False
    )

    assert r_st1["stages"][-1]["proposal"] == "defensive_qmc_student_t5"
    assert abs(r_st1["log_evidence"] - ref_log_z) <= 0.05, (
        f"Student-t5 |dlogZ|={abs(r_st1['log_evidence'] - ref_log_z):.4f}"
    )
    assert abs(r_st1["log_evidence"] - r_st2["log_evidence"]) <= 0.05
    widths_3d = np.maximum(np.array(r_st1["ci_95"]) - np.array(r_st1["ci_05"]), 1e-6)
    d_lo_3d = float(np.max(np.abs(np.array(r_st1["ci_05"]) - np.array(r_st2["ci_05"])) / widths_3d))
    d_hi_3d = float(np.max(np.abs(np.array(r_st1["ci_95"]) - np.array(r_st2["ci_95"])) / widths_3d))
    print(
        f"  [3D Curved Ridge QMC] |dlogZ_ref|={abs(r_st1['log_evidence'] - ref_log_z):.4f} "
        f"|dlogZ_2seed|={abs(r_st1['log_evidence'] - r_st2['log_evidence']):.4f} "
        f"max_ci_diff={100*max(d_lo_3d, d_hi_3d):.2f}% ESS={r_st1['ess']:.1f} (vs unif {r_unif['ess']:.1f})"
    )
    assert max(d_lo_3d, d_hi_3d) <= 0.05, f"2-seed CI diff {100*max(d_lo_3d, d_hi_3d):.2f}% > 5%"
    assert r_st1["ess"] >= 150.0, f"Expected ESS >= 150, got {r_st1['ess']:.1f}"
    assert r_st1["ess"] > 2.0 * r_unif["ess"], (
        f"Expected >2x ESS over uniform box: got {r_st1['ess']:.1f} vs {r_unif['ess']:.1f}"
    )
    ref_means = [ref_mean_r0, ref_mean_tau, ref_mean_x, ref_mean_f]
    for j in range(4):
        w_ci = max(r_st1["ci_95"][j] - r_st1["ci_05"][j], 1e-6)
        assert abs(r_st1["mean"][j] - ref_means[j]) <= 0.05 * w_ci

