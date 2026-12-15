"""Unified fp32 pooled adaptive-tau and Sobol box-refinement inference for viral models.

Implements matsengrp/farmrats2#2, bringing Track B (B1 single trees, B2 multi-K pooling,
and empirical viral trees such as Zurich HIV-1) onto the same adaptive-tau + box-refinement
paradigm introduced for macroevolution in matsengrp/farmrats2#1:

1. At every dimensionless parameter point eta, integrate out the shared infectious period
   tau = 1 / gamma in u = log(tau) on [log(tau_lo), log(tau_hi)] under the exact
   Uniform(tau_lo, tau_hi) prior (density e^u / (tau_hi - tau_lo) in u):
   - Coarse scan of tau_coarse evenly spaced log-tau nodes on the group's SUMMED
     timing log-likelihood plus log-Jacobian u;
   - Window [a, b] spanning every coarse node within tau_drop nats of the peak,
     padded by one coarse spacing h and clamped to [log(tau_lo), log(tau_hi)];
   - tau_grid Gauss-Legendre nodes on [a, b] carrying exact log-weights
     log((b - a)/2 * w_g) + u_g - log(tau_hi - tau_lo).
2. Refine the posterior over dimensionless eta in three Sobol stages (dense -> local -> final),
   all evaluated in float32 (amp=False), applying the exact log(V / V0) volume correction
   and recording wall_mass and ESS at every stage.
3. Extract posterior moments and quantiles of all parameters (eta, tau, and derived BDEI
   incubation_period = inc_ratio * tau) directly from the normalized joint weights of the
   final stage's (eta_s, tau_{s,g}) pairs.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any, Callable

import numpy as np
import torch
from scipy.stats import qmc

from farmrats2.phylodynamics import (
    PHYLODEEP_FRACTION_SS_BOUNDS,
    PHYLODEEP_INCUBATION_RATIO_BOUNDS,
    PHYLODEEP_INFECTIOUS_PERIOD_BOUNDS,
    PHYLODEEP_R0_BOUNDS,
    PHYLODEEP_X_TRANSMISSION_BOUNDS,
)
from farmrats2.timetree import Timetree, collate_timetrees, prepare_timetree_example
from farmrats2.timetree_model import (
    ConditionalTimingDecoder,
    EnsembleTimingDecoder,
    ShapeFirstTimetreeModel,
)
from farmrats2.tokenizer import collate_events, prepare_event_example

VIRAL_DIMLESS_BOUNDS: dict[str, tuple[tuple[float, float], ...]] = {
    "BD": (PHYLODEEP_R0_BOUNDS,),
    "BDEI": (PHYLODEEP_R0_BOUNDS, PHYLODEEP_INCUBATION_RATIO_BOUNDS),
    "BDSS": (
        PHYLODEEP_R0_BOUNDS,
        PHYLODEEP_X_TRANSMISSION_BOUNDS,
        PHYLODEEP_FRACTION_SS_BOUNDS,
    ),
}

VIRAL_ALL_FREE_NAMES: dict[str, tuple[str, ...]] = {
    "BD": ("R_0", "infectious_period"),
    "BDEI": ("R_0", "infectious_period", "inc_ratio"),
    "BDSS": ("R_0", "infectious_period", "x_transmission", "fraction_ss"),
}

VIRAL_DIMLESS_NAMES: dict[str, tuple[str, ...]] = {
    "BD": ("R_0",),
    "BDEI": ("R_0", "inc_ratio"),
    "BDSS": ("R_0", "x_transmission", "fraction_ss"),
}

# Default stage sizes (n_dense, n_local, n_final) tuned for ESS >= 100 across d=1,2,3
# using uniform Sobol in d=1 and defensive Student-t5 + uniform-box IS in d>=2.
DEFAULT_STAGE_COUNTS: dict[str, dict[str, tuple[int, int, int]]] = {
    "single": {
        "BD": (64, 64, 384),
        "BDEI": (128, 128, 384),
        "BDSS": (256, 256, 512),
    },
    "pooled": {
        "BD": (96, 96, 384),
        "BDEI": (192, 192, 512),
        "BDSS": (384, 256, 640),
    },
}

# Stage-specific (tau_coarse, tau_grid) schedule:
#   - Stage 0 (dense): 24 coarse + 12 GL so even ultra-narrow K=20 peaks between coarse
#     nodes are integrated accurately when sizing the active eta box.
#   - Stage 1 (local): 16 zoomed coarse + 12 GL to fit the defensive Student-t5 proposal.
#   - Stage 2 (final): 16 zoomed coarse + 20 GL for sub-millinat evidence & exact quantiles.
DEFAULT_STAGE_TAU_SCHEDULE: tuple[tuple[int, int], tuple[int, int], tuple[int, int]] = (
    (24, 12),
    (16, 12),
    (16, 16),
)


def sobol_in_box(lo: np.ndarray, hi: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Draw n scrambled Sobol points uniformly in [lo, hi]."""
    sampler = qmc.Sobol(d=len(lo), scramble=True, seed=seed)
    m_pow = int(math.ceil(math.log2(max(2, n))))
    unit = sampler.random_base2(m=m_pow)[:n]
    return qmc.scale(unit, lo, hi)


def box_around_mass(
    pts: np.ndarray,
    ll: np.ndarray,
    lo0: np.ndarray,
    hi0: np.ndarray,
    log_drop: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned box over points within log_drop nats of max, padded by one grid spacing."""
    keep = ll >= float(np.max(ll)) - log_drop
    d = pts.shape[1]
    span = np.maximum(pts.max(axis=0) - pts.min(axis=0), 1e-12)
    spacing = span / (len(pts) ** (1.0 / d))
    lo = np.maximum(pts[keep].min(axis=0) - spacing, lo0)
    hi = np.minimum(pts[keep].max(axis=0) + spacing, hi0)
    # Guard against degenerate zero-width interval if only one point survived.
    degenerate = hi <= lo + 1e-12
    if np.any(degenerate):
        mid = 0.5 * (lo + hi)
        lo = np.where(degenerate, np.maximum(mid - spacing, lo0), lo)
        hi = np.where(degenerate, np.minimum(mid + spacing, hi0), hi)
    return lo, hi


def wall_mass_box(
    pts: np.ndarray,
    ll: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    lo0: np.ndarray,
    hi0: np.ndarray,
    log_eta_weights: np.ndarray | None = None,
) -> float:
    """Posterior mass within one grid spacing of any non-prior box wall."""
    lw = ll if log_eta_weights is None else (ll + log_eta_weights)
    w = np.exp(lw - float(np.max(lw)))
    w /= float(np.sum(w))
    h = (hi - lo) / (len(pts) ** (1.0 / pts.shape[1]))
    near = np.zeros(len(pts), dtype=bool)
    for j in range(pts.shape[1]):
        if lo[j] > lo0[j] + 1e-12:
            near |= pts[:, j] < lo[j] + h[j]
        if hi[j] < hi0[j] - 1e-12:
            near |= pts[:, j] > hi[j] - h[j]
    return float(w[near].sum())


def _multivariate_t_logpdf(
    pts: np.ndarray, mu: np.ndarray, chol: np.ndarray, df: float = 5.0
) -> np.ndarray:
    """Exact log PDF of multivariate Student-t(df, mu, chol @ chol.T)."""
    d = len(mu)
    diff = (pts - mu[None, :]).T  # (d, N)
    sol = np.linalg.solve(chol, diff)
    quad = np.sum(sol**2, axis=0)
    log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
    c = (
        math.lgamma(0.5 * (df + d))
        - math.lgamma(0.5 * df)
        - 0.5 * d * math.log(df * math.pi)
        - 0.5 * log_det
    )
    return c - 0.5 * (df + d) * np.log1p(quad / df)


def _sample_defensive_student_t_in_box(
    lo: np.ndarray,
    hi: np.ndarray,
    mu: np.ndarray,
    cov: np.ndarray,
    n_total: int,
    log_v0: float,
    *,
    alpha: float = 0.25,
    df: float = 5.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Stratified defensive mixture on B=[lo, hi]: (1-alpha)*t_df|_B + alpha*Unif(B).

    Returns (pts, log_eta_weights, proposal_name) where
      log_eta_weights[i] = log pi(pts[i]) - log q_B(pts[i]) - log(n_total)
    so that sum_i exp(ll[i] + log_eta_weights[i]) is strictly unbiased for Z on B,
    and importance weights are bounded above by (1/alpha) * (V_B / V_0) / n_total.
    """
    d = len(lo)
    span = np.maximum(hi - lo, 1e-12)
    log_v_box = float(np.sum(np.log(span)))
    log_vol_frac = log_v_box - log_v0

    # Regularize covariance to guarantee SPD and inflate slightly for heavy-tail safety.
    cov_reg = (1.35**2) * cov + np.diag((0.04 * span) ** 2)
    try:
        chol = np.linalg.cholesky(cov_reg)
    except np.linalg.LinAlgError:
        pts_u = sobol_in_box(lo, hi, n_total, seed=seed)
        lw_u = np.full(n_total, log_vol_frac - math.log(n_total), dtype=np.float64)
        return pts_u, lw_u, "uniform_box_fallback"

    rng = np.random.default_rng(seed + 7919)
    n_unif_target = max(1, int(round(alpha * n_total)))
    n_t_target = n_total - n_unif_target

    # Rejection-sample n_t_target draws from t_df(mu, cov_reg) inside [lo, hi],
    # simultaneously estimating exact truncation mass p_in = P(X in [lo, hi]) with >= 100k draws.
    accepted: list[np.ndarray] = []
    n_acc = 0
    total_trials = 0
    total_hits = 0
    batch_sz = max(4 * n_t_target, 4096)
    for _ in range(25):
        z = rng.standard_normal((batch_sz, d))
        g = rng.chisquare(df, size=batch_sz) / df
        draws = mu[None, :] + (z @ chol.T) / np.sqrt(g)[:, None]
        inside = np.all((draws >= lo[None, :]) & (draws <= hi[None, :]), axis=1)
        hits = int(np.sum(inside))
        total_trials += batch_sz
        total_hits += hits
        if n_acc < n_t_target and hits > 0:
            take = min(n_t_target - n_acc, hits)
            accepted.append(draws[inside][:take])
            n_acc += take
        if n_acc >= n_t_target and total_trials >= 100_000:
            break
        if total_trials >= 20_000 and total_hits / total_trials < 0.01:
            break

    # Top up MC trials for p_in precision (SE < 0.0015 -> < 0.0015 nat in log Z).
    if total_trials < 100_000 and (total_hits / max(1, total_trials)) >= 0.01:
        rem = 100_000 - total_trials
        z = rng.standard_normal((rem, d))
        g = rng.chisquare(df, size=rem) / df
        draws = mu[None, :] + (z @ chol.T) / np.sqrt(g)[:, None]
        total_hits += int(
            np.sum(np.all((draws >= lo[None, :]) & (draws <= hi[None, :]), axis=1))
        )
        total_trials += rem

    p_in = total_hits / float(max(1, total_trials))
    if n_acc == 0 or p_in < 0.01:
        pts_u = sobol_in_box(lo, hi, n_total, seed=seed)
        lw_u = np.full(n_total, log_vol_frac - math.log(n_total), dtype=np.float64)
        return pts_u, lw_u, "uniform_box_fallback"

    t_pts = np.concatenate(accepted, axis=0)[:n_t_target]
    n_t_actual = len(t_pts)
    n_unif_actual = n_total - n_t_actual
    u_pts = sobol_in_box(lo, hi, n_unif_actual, seed=seed)
    pts = np.concatenate([t_pts, u_pts], axis=0)

    alpha_eff = n_unif_actual / float(n_total)
    log_t_trunc = _multivariate_t_logpdf(pts, mu, chol, df=df) - math.log(p_in)
    log_u_box = -log_v_box
    log_q_box = np.logaddexp(
        math.log(1.0 - alpha_eff) + log_t_trunc,
        math.log(alpha_eff) + log_u_box,
    )
    log_eta_weights = -log_v0 - log_q_box - math.log(n_total)
    return pts, log_eta_weights, f"defensive_student_t{int(df)}"


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Unbiased midpoint-CDF weighted quantile, collapsing tied quadrature nodes."""
    u_vals, inv = np.unique(values, return_inverse=True)
    u_w = np.bincount(inv, weights=weights)
    w_sum = float(np.sum(u_w))
    cdf = (np.cumsum(u_w) - 0.5 * u_w) / w_sum
    return float(np.interp(q, cdf, u_vals))


def evaluate_group_adaptive_tau(
    eval_shape_fn: Callable[[np.ndarray], np.ndarray],
    eval_timing_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    dimless_pts: np.ndarray,
    *,
    tau_bounds: tuple[float, float] = PHYLODEEP_INFECTIOUS_PERIOD_BOUNDS,
    tau_search_bounds: tuple[float, float] | None = None,
    tau_coarse: int = 24,
    tau_grid: int = 16,
    tau_drop: float = 20.0,
    coarse_only: bool = False,
) -> dict[str, np.ndarray]:
    """Marginalize shared tau = 1/gamma adaptively in u = log(tau) for a group of K trees.

    Prior on tau is Uniform(tau_lo, tau_hi), which has density e^u / (tau_hi - tau_lo)
    in u = log(tau). The adaptive window [a_s, b_s] for each dimensionless point eta_s is
    chosen from the group's summed log-likelihood plus log-Jacobian u.
    Optional tau_search_bounds restricts the coarse scan bracket while keeping exact
    prior normalization on tau_bounds. When coarse_only=True (for preliminary box-finding
    stages), returns the coarse midpoint-rule integral directly without a GL pass.
    """
    pts = np.asarray(dimless_pts, dtype=np.float64)
    s_n = pts.shape[0]
    t_lo, t_hi = float(tau_bounds[0]), float(tau_bounds[1])
    u_lo, u_hi = math.log(t_lo), math.log(t_hi)
    log_tau_span = math.log(t_hi - t_lo)

    if tau_search_bounds is not None:
        su_lo = max(u_lo, math.log(float(tau_search_bounds[0])))
        su_hi = min(u_hi, math.log(float(tau_search_bounds[1])))
    else:
        su_lo, su_hi = u_lo, u_hi

    shape_ll = np.asarray(eval_shape_fn(pts), dtype=np.float64)

    # 1. Coarse scan on evenly spaced u = log(tau) nodes over [su_lo, su_hi].
    h = (su_hi - su_lo) / float(tau_coarse)
    coarse_u = su_lo + h * (np.arange(tau_coarse, dtype=np.float64) + 0.5)
    coarse_tau = np.broadcast_to(np.exp(coarse_u)[None, :], (s_n, tau_coarse))
    c_ll = np.asarray(eval_timing_fn(pts, coarse_tau), dtype=np.float64)

    if coarse_only or tau_grid <= 0:
        log_w_c = np.broadcast_to(
            (math.log(h) + coarse_u - log_tau_span)[None, :], (s_n, tau_coarse)
        ).copy()
        lw_c = c_ll + log_w_c
        m_row = np.max(lw_c, axis=1, keepdims=True)
        timing_marg_ll = m_row[:, 0] + np.log(np.sum(np.exp(lw_c - m_row), axis=1))
        return {
            "shape_ll": shape_ll,
            "timing_marg_ll": timing_marg_ll,
            "total_marg_ll": shape_ll + timing_marg_ll,
            "tau_nodes": coarse_tau.copy(),
            "t_ll": c_ll,
            "log_w_tau": log_w_c,
        }

    # Include log-Jacobian u when locating the integrand peak.
    c_score = c_ll + coarse_u[None, :]
    kept = c_score >= (np.max(c_score, axis=1, keepdims=True) - tau_drop)
    a = np.maximum(np.where(kept, coarse_u[None, :], np.inf).min(axis=1) - h, u_lo)
    b = np.minimum(np.where(kept, coarse_u[None, :], -np.inf).max(axis=1) + h, u_hi)

    # 2. Gauss-Legendre quadrature on [a_s, b_s] with exact uniform-in-tau prior weights.
    gl_x, gl_w = np.polynomial.legendre.leggauss(tau_grid)
    half = 0.5 * (b - a)[:, None]
    u_nodes = 0.5 * (a + b)[:, None] + half * gl_x[None, :]  # (S, G)
    tau_nodes = np.exp(u_nodes)
    log_w_tau = np.log(half * gl_w[None, :]) + u_nodes - log_tau_span

    t_ll = np.asarray(eval_timing_fn(pts, tau_nodes), dtype=np.float64)
    lw_tau = t_ll + log_w_tau
    m_row = np.max(lw_tau, axis=1, keepdims=True)
    timing_marg_ll = m_row[:, 0] + np.log(np.sum(np.exp(lw_tau - m_row), axis=1))
    total_marg_ll = shape_ll + timing_marg_ll

    return {
        "shape_ll": shape_ll,
        "timing_marg_ll": timing_marg_ll,
        "total_marg_ll": total_marg_ll,
        "tau_nodes": tau_nodes,
        "t_ll": t_ll,
        "log_w_tau": log_w_tau,
    }


def _pack_full_theta(
    dimless_pts: np.ndarray, tau_vals: np.ndarray, p_val: float
) -> np.ndarray:
    """Pack [R_0, tau, (other dimless...), p_val] matching TIMETREE_SPECS column order."""
    n = dimless_pts.shape[0]
    d_dimless = dimless_pts.shape[1]
    out = np.empty((n, d_dimless + 2), dtype=np.float64)
    out[:, 0] = dimless_pts[:, 0]
    out[:, 1] = tau_vals
    if d_dimless > 1:
        out[:, 2 : d_dimless + 1] = dimless_pts[:, 1:]
    out[:, -1] = p_val
    return out


def _expand_event_batch(b1, n: int):
    """Zero-copy GPU expand of a single-tree EventBatch to batch size n."""
    from farmrats2.tokenizer import EventBatch

    return EventBatch(
        tokens=b1.tokens.expand(n, -1, -1),
        target_parents=b1.target_parents.expand(n, -1),
        target_events=b1.target_events.expand(n, -1),
        open_before=b1.open_before.expand(n, -1, -1),
        n_open_before=b1.n_open_before.expand(n, -1),
        step_mask=b1.step_mask.expand(n, -1),
        diag_nontrivial=b1.diag_nontrivial.expand(n, -1),
        ballot_log_odds=b1.ballot_log_odds.expand(n, -1),
        n_tips=b1.n_tips.expand(n),
        m_sizes=b1.m_sizes.expand(n),
        lengths=b1.lengths.expand(n),
        isochronous=b1.isochronous,
    )


def _expand_timetree_batch(b1, n: int):
    """Zero-copy GPU expand of a single-tree TimetreeBatch to batch size n."""
    from farmrats2.timetree import TimetreeBatch

    return TimetreeBatch(
        shape_tokens=b1.shape_tokens.expand(n, -1, -1),
        waiting_times=b1.waiting_times.expand(n, -1),
        n_open_before=b1.n_open_before.expand(n, -1),
        step_mask=b1.step_mask.expand(n, -1),
        n_tips=b1.n_tips.expand(n),
        lengths=b1.lengths.expand(n),
        include_root_stem=b1.include_root_stem,
    )


class NeuralViralGroupEvaluator:
    """Strict fp32 evaluator for a viral ShapeFirstTimetreeModel on a group of K trees.

    Pre-stages single-tree EventBatch / TimetreeBatch tensors on GPU (zero-copy .expand)
    and caches the timescale-independent bidirectional shape encoding (cond, h_shape) per
    eta-chunk so encode_shape runs ONCE per (tree, eta) instead of tau_coarse + tau_grid times.
    """

    def __init__(
        self,
        joint_model: ShapeFirstTimetreeModel,
        timetrees: list[Timetree],
        sampling_probas: np.ndarray | list[float],
        *,
        amp: bool = False,
        shape_batch_size: int = 256,
        timing_batch_size: int = 512,
    ) -> None:
        self.shape_model = joint_model.shape_model
        self.timing_model = joint_model.timing_model
        self.shape_model.eval()
        self.timing_model.eval()
        self.timetrees = timetrees
        self.sampling_probas = np.asarray(sampling_probas, dtype=np.float64)
        self.amp = amp
        self.shape_batch_size = shape_batch_size
        self.timing_batch_size = timing_batch_size

        self.dev = self.timing_model.current_device()
        self.dtype = self.timing_model.current_dtype()
        self.s_batches_1 = [
            collate_events(
                [prepare_event_example(tt.seq, depth_norm=self.shape_model.config.depth_norm)],
                dtype=self.dtype,
            ).to(self.dev)
            for tt in timetrees
        ]
        self.t_batches_1 = [
            collate_timetrees(
                [
                    prepare_timetree_example(
                        tt,
                        include_root_stem=self.timing_model.config.include_root_stem,
                        depth_norm=self.timing_model.config.depth_norm,
                    )
                ],
                dtype=self.dtype,
            ).to(self.dev)
            for tt in timetrees
        ]

    def _ctx(self):
        if self.amp and self.dev.type == "cuda":
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    @torch.no_grad()
    def eval_shape(self, dimless_pts: np.ndarray) -> np.ndarray:
        """Return group-summed shape log-likelihood of shape (S,)."""
        pts = np.asarray(dimless_pts, dtype=np.float64)
        s_n, d_dim = pts.shape
        total = np.zeros(s_n, dtype=np.float64)
        ctx = self._ctx()
        for k_idx, s_b1 in enumerate(self.s_batches_1):
            p_val = float(self.sampling_probas[k_idx])
            th_s = np.empty((s_n, d_dim + 1), dtype=np.float64)
            th_s[:, :-1] = pts
            th_s[:, -1] = p_val
            for start in range(0, s_n, self.shape_batch_size):
                end = min(start + self.shape_batch_size, s_n)
                chunk = end - start
                s_batch = _expand_event_batch(s_b1, chunk)
                th_t = torch.tensor(th_s[start:end], device=self.dev, dtype=self.dtype)
                with ctx:
                    lp = self.shape_model(s_batch, th_t).float()
                total[start:end] += lp.cpu().numpy()
        return total

    @torch.no_grad()
    def _decode_chunk_for_tree(
        self,
        t_b1,
        encoded,
        tau_mat_chunk: np.ndarray,
    ) -> np.ndarray:
        """Decode (chunk, G) tau values reusing precomputed (cond, h_shape) of size chunk."""
        c_n, g_n = tau_mat_chunk.shape
        flat_n = c_n * g_n
        tau_flat = tau_mat_chunk.reshape(-1)
        out = np.empty(flat_n, dtype=np.float64)
        is_ens = isinstance(self.timing_model, EnsembleTimingDecoder)
        assert isinstance(
            self.timing_model, (ConditionalTimingDecoder, EnsembleTimingDecoder)
        )
        ctx = self._ctx()
        for start in range(0, flat_n, self.timing_batch_size):
            end = min(start + self.timing_batch_size, flat_n)
            idx_eta = torch.arange(start, end, device=self.dev) // g_n
            t_batch = _expand_timetree_batch(t_b1, end - start)
            tau_t = torch.tensor(tau_flat[start:end], device=self.dev, dtype=self.dtype)
            with ctx:
                if is_ens:
                    sub_enc = [(c[idx_eta], h[idx_eta]) for c, h in encoded]
                    lp = self.timing_model.forward_from_encoded(
                        t_batch, sub_enc, tau_t
                    ).float()
                else:
                    c, h = encoded
                    lp = self.timing_model.forward_from_encoded(
                        t_batch, c[idx_eta], h[idx_eta], tau_t
                    ).float()
            out[start:end] = lp.cpu().numpy()
        return out.reshape(c_n, g_n)

    @torch.no_grad()
    def evaluate_adaptive_tau(
        self,
        dimless_pts: np.ndarray,
        *,
        tau_bounds: tuple[float, float] = PHYLODEEP_INFECTIOUS_PERIOD_BOUNDS,
        tau_search_bounds: tuple[float, float] | None = None,
        tau_coarse: int = 20,
        tau_grid: int = 16,
        tau_drop: float = 20.0,
        coarse_only: bool = False,
    ) -> dict[str, np.ndarray]:
        """Adaptive pooled log-tau evaluation with single-pass cached shape encoding."""
        pts = np.asarray(dimless_pts, dtype=np.float64)
        s_n = pts.shape[0]
        k_trees = len(self.t_batches_1)
        shape_ll = self.eval_shape(pts)

        t_lo, t_hi = float(tau_bounds[0]), float(tau_bounds[1])
        u_lo, u_hi = math.log(t_lo), math.log(t_hi)
        log_tau_span = math.log(t_hi - t_lo)
        if tau_search_bounds is not None:
            su_lo = max(u_lo, math.log(float(tau_search_bounds[0])))
            su_hi = min(u_hi, math.log(float(tau_search_bounds[1])))
        else:
            su_lo, su_hi = u_lo, u_hi
        h_step = (su_hi - su_lo) / float(tau_coarse)
        coarse_u = su_lo + h_step * (np.arange(tau_coarse, dtype=np.float64) + 0.5)
        coarse_tau_1d = np.exp(coarse_u)

        do_coarse_only = coarse_only or tau_grid <= 0
        out_g = tau_coarse if do_coarse_only else tau_grid
        gl_x, gl_w = (
            (None, None) if do_coarse_only else np.polynomial.legendre.leggauss(tau_grid)
        )

        tau_nodes_all = np.empty((s_n, out_g), dtype=np.float64)
        t_ll_all = np.empty((s_n, out_g), dtype=np.float64)
        log_w_tau_all = np.empty((s_n, out_g), dtype=np.float64)
        timing_marg_ll = np.empty(s_n, dtype=np.float64)

        # Keep cached h_shape bounded (~150-300 MB VRAM) regardless of K.
        eta_chunk = max(1, min(32, 64 // max(1, k_trees)))
        ctx = self._ctx()

        for s_start in range(0, s_n, eta_chunk):
            s_end = min(s_start + eta_chunk, s_n)
            c_n = s_end - s_start
            pts_c = pts[s_start:s_end]
            dummy_tau = np.ones(c_n, dtype=np.float64)

            # 1. Encode shape ONCE per tree for this eta chunk, and accumulate coarse scan.
            encoded_per_tree = [] if not do_coarse_only else None
            c_ll = np.zeros((c_n, tau_coarse), dtype=np.float64)
            coarse_tau_mat = np.broadcast_to(coarse_tau_1d[None, :], (c_n, tau_coarse))
            for k_idx, t_b1 in enumerate(self.t_batches_1):
                p_val = float(self.sampling_probas[k_idx])
                th_enc = _pack_full_theta(pts_c, dummy_tau, p_val)
                t_batch = _expand_timetree_batch(t_b1, c_n)
                th_t = torch.tensor(th_enc, device=self.dev, dtype=self.dtype)
                with ctx:
                    enc = self.timing_model.encode_condition_and_shape(t_batch, th_t)
                c_ll += self._decode_chunk_for_tree(t_b1, enc, coarse_tau_mat)
                if encoded_per_tree is not None:
                    encoded_per_tree.append(enc)
                else:
                    del enc

            if do_coarse_only:
                log_w_c = np.broadcast_to(
                    (math.log(h_step) + coarse_u - log_tau_span)[None, :],
                    (c_n, tau_coarse),
                )
                lw_c = c_ll + log_w_c
                m_row = np.max(lw_c, axis=1, keepdims=True)
                timing_marg_ll[s_start:s_end] = m_row[:, 0] + np.log(
                    np.sum(np.exp(lw_c - m_row), axis=1)
                )
                tau_nodes_all[s_start:s_end] = coarse_tau_mat
                t_ll_all[s_start:s_end] = c_ll
                log_w_tau_all[s_start:s_end] = log_w_c
                continue

            # 2. Pick adaptive [a, b] window on the GROUP-SUMMED log-likelihood + u.
            c_score = c_ll + coarse_u[None, :]
            kept = c_score >= (np.max(c_score, axis=1, keepdims=True) - tau_drop)
            a = np.maximum(
                np.where(kept, coarse_u[None, :], np.inf).min(axis=1) - h_step, u_lo
            )
            b = np.minimum(
                np.where(kept, coarse_u[None, :], -np.inf).max(axis=1) + h_step, u_hi
            )
            half = 0.5 * (b - a)[:, None]
            assert gl_x is not None and gl_w is not None and encoded_per_tree is not None
            u_nodes = 0.5 * (a + b)[:, None] + half * gl_x[None, :]
            tau_nodes = np.exp(u_nodes)
            log_w_tau = np.log(half * gl_w[None, :]) + u_nodes - log_tau_span

            # 3. Fine Gauss-Legendre decode reusing the exact cached shape encodings.
            t_ll = np.zeros((c_n, tau_grid), dtype=np.float64)
            for k_idx, t_b1 in enumerate(self.t_batches_1):
                t_ll += self._decode_chunk_for_tree(
                    t_b1, encoded_per_tree[k_idx], tau_nodes
                )

            lw_tau = t_ll + log_w_tau
            m_row = np.max(lw_tau, axis=1, keepdims=True)
            timing_marg_ll[s_start:s_end] = m_row[:, 0] + np.log(
                np.sum(np.exp(lw_tau - m_row), axis=1)
            )
            tau_nodes_all[s_start:s_end] = tau_nodes
            t_ll_all[s_start:s_end] = t_ll
            log_w_tau_all[s_start:s_end] = log_w_tau
            del encoded_per_tree

        return {
            "shape_ll": shape_ll,
            "timing_marg_ll": timing_marg_ll,
            "total_marg_ll": shape_ll + timing_marg_ll,
            "tau_nodes": tau_nodes_all,
            "t_ll": t_ll_all,
            "log_w_tau": log_w_tau_all,
        }


def _upsample_gl_tau_posterior(
    t_ll: np.ndarray,
    tau_nodes: np.ndarray,
    w_eta: np.ndarray,
    m_fine: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate each row's smooth log-likelihood on canonical GL nodes to m_fine tau points.

    Eliminates discrete Gauss-Legendre knot jumps in marginal tau and derived-parameter
    quantiles with zero extra model evaluations (single BLAS matmul on the canonical GL grid).
    Returns (tau_fine (S, M), w_joint (S, M)) summing to 1.0.
    """
    from scipy.interpolate import CubicSpline

    g_n = t_ll.shape[1]
    if g_n < 4:
        # Degenerate tiny grid fallback: use raw nodes directly.
        u_nodes = np.log(tau_nodes)
        lw = t_ll + u_nodes
        lw -= np.max(lw, axis=1, keepdims=True)
        wc = np.exp(lw)
        wc /= np.sum(wc, axis=1, keepdims=True)
        return tau_nodes, w_eta[:, None] * wc

    gl_x, _ = np.polynomial.legendre.leggauss(g_n)
    x_fine = np.linspace(gl_x[0], gl_x[-1], m_fine)
    cs_mat = CubicSpline(gl_x, np.eye(g_n), bc_type="natural")(x_fine).T  # (G, M)

    u_nodes = np.log(tau_nodes)
    u_lo_s = u_nodes[:, 0:1]
    u_hi_s = u_nodes[:, -1:]
    frac = (x_fine - gl_x[0]) / (gl_x[-1] - gl_x[0])
    u_fine = u_lo_s + (u_hi_s - u_lo_s) * frac[None, :]  # (S, M)
    t_ll_fine = t_ll @ cs_mat  # (S, M)

    trap = np.ones(m_fine, dtype=np.float64)
    trap[0] = 0.5
    trap[-1] = 0.5
    lw_c = t_ll_fine + u_fine + np.log(trap)[None, :]
    lw_c -= np.max(lw_c, axis=1, keepdims=True)
    wc = np.exp(lw_c)
    wc /= np.sum(wc, axis=1, keepdims=True)
    return np.exp(u_fine), w_eta[:, None] * wc


def _summarize_joint_final(
    model_name: str,
    dimless_pts: np.ndarray,
    ev: dict[str, np.ndarray],
    log_eta_weights: np.ndarray,
) -> dict[str, Any]:
    """Extract exact posterior summary over all (eta_s, tau) pairs."""
    s_n, d_dim = dimless_pts.shape
    tau_nodes = ev["tau_nodes"]  # (S, G)

    # Exact marginal weights over eta_s for ESS and log_evidence (from GL quadrature).
    tot_ll = ev["total_marg_ll"]
    lw_eta = tot_ll + log_eta_weights
    m_eta = float(np.max(lw_eta))
    w_eta_un = np.exp(lw_eta - m_eta)
    sum_eta = float(np.sum(w_eta_un))
    log_evidence = m_eta + math.log(sum_eta)
    w_eta = w_eta_un / sum_eta
    eta_ess = float(1.0 / np.sum(w_eta**2))

    # Raw GL joint ESS diagnostic.
    raw_joint_lw = (
        ev["shape_ll"][:, None]
        + ev["t_ll"]
        + ev["log_w_tau"]
        + log_eta_weights[:, None]
    ).reshape(-1)
    m_rj = float(np.max(raw_joint_lw))
    w_rj = np.exp(raw_joint_lw - m_rj)
    w_rj /= float(np.sum(w_rj))
    joint_ess = float(1.0 / np.sum(w_rj**2))

    # Smooth upsampled conditional tau posterior for unbiased continuous quantiles.
    tau_fine, w_j_mat = _upsample_gl_tau_posterior(ev["t_ll"], tau_nodes, w_eta, m_fine=128)
    m_f = tau_fine.shape[1]
    w_j = w_j_mat.reshape(-1)

    # Assemble full_free array matching VIRAL_ALL_FREE_NAMES[model_name]:
    # [R_0, infectious_period, (other dimless...)]
    n_joint = s_n * m_f
    full_free = np.empty((n_joint, d_dim + 1), dtype=np.float64)
    full_free[:, 0] = np.repeat(dimless_pts[:, 0], m_f)
    full_free[:, 1] = tau_fine.reshape(-1)
    if d_dim > 1:
        full_free[:, 2:] = np.repeat(dimless_pts[:, 1:], m_f, axis=0)

    d_free = full_free.shape[1]
    mean = (w_j[:, None] * full_free).sum(axis=0)
    median = np.array([_weighted_quantile(full_free[:, j], w_j, 0.5) for j in range(d_free)])
    ci_05 = np.array([_weighted_quantile(full_free[:, j], w_j, 0.05) for j in range(d_free)])
    ci_95 = np.array([_weighted_quantile(full_free[:, j], w_j, 0.95) for j in range(d_free)])
    ci_025 = np.array([_weighted_quantile(full_free[:, j], w_j, 0.025) for j in range(d_free)])
    ci_975 = np.array([_weighted_quantile(full_free[:, j], w_j, 0.975) for j in range(d_free)])

    # MAP over evaluated (eta_s, tau_{s,g}) points.
    g_n = tau_nodes.shape[1]
    best_flat = int(np.argmax(ev["shape_ll"][:, None] + ev["t_ll"]))
    b_s, b_g = divmod(best_flat, g_n)
    map_pt = np.empty(d_dim + 1, dtype=np.float64)
    map_pt[0] = dimless_pts[b_s, 0]
    map_pt[1] = tau_nodes[b_s, b_g]
    if d_dim > 1:
        map_pt[2:] = dimless_pts[b_s, 1:]

    out: dict[str, Any] = {
        "log_evidence": float(log_evidence),
        "ess": eta_ess,
        "joint_ess": joint_ess,
        "param_names": list(VIRAL_ALL_FREE_NAMES[model_name]),
        "mean": mean.tolist(),
        "median": median.tolist(),
        "ci_05": ci_05.tolist(),
        "ci_95": ci_95.tolist(),
        "ci_025": ci_025.tolist(),
        "ci_975": ci_975.tolist(),
        "map": map_pt.tolist(),
    }
    if model_name == "BDEI":
        inc_vals = full_free[:, 1] * full_free[:, 2]
        out["incubation_period"] = {
            "mean": float(np.sum(w_j * inc_vals)),
            "median": _weighted_quantile(inc_vals, w_j, 0.5),
            "ci_05": _weighted_quantile(inc_vals, w_j, 0.05),
            "ci_95": _weighted_quantile(inc_vals, w_j, 0.95),
            "ci_025": _weighted_quantile(inc_vals, w_j, 0.025),
            "ci_975": _weighted_quantile(inc_vals, w_j, 0.975),
        }
    return out


def _summarize_shape_final(
    model_name: str,
    dimless_pts: np.ndarray,
    shape_ll: np.ndarray,
    log_eta_weights: np.ndarray,
) -> dict[str, Any]:
    d_dim = dimless_pts.shape[1]
    lw = shape_ll + log_eta_weights
    m_v = float(np.max(lw))
    w_un = np.exp(lw - m_v)
    sum_w = float(np.sum(w_un))
    log_ev = m_v + math.log(sum_w)
    w = w_un / sum_w
    ess = float(1.0 / np.sum(w**2))
    mean = (w[:, None] * dimless_pts).sum(axis=0)
    median = np.array([_weighted_quantile(dimless_pts[:, j], w, 0.5) for j in range(d_dim)])
    ci_05 = np.array([_weighted_quantile(dimless_pts[:, j], w, 0.05) for j in range(d_dim)])
    ci_95 = np.array([_weighted_quantile(dimless_pts[:, j], w, 0.95) for j in range(d_dim)])
    ci_025 = np.array([_weighted_quantile(dimless_pts[:, j], w, 0.025) for j in range(d_dim)])
    ci_975 = np.array([_weighted_quantile(dimless_pts[:, j], w, 0.975) for j in range(d_dim)])
    return {
        "log_evidence": float(log_ev),
        "ess": ess,
        "param_names": list(VIRAL_DIMLESS_NAMES[model_name]),
        "mean": mean.tolist(),
        "median": median.tolist(),
        "ci_05": ci_05.tolist(),
        "ci_95": ci_95.tolist(),
        "ci_025": ci_025.tolist(),
        "ci_975": ci_975.tolist(),
        "map": dimless_pts[int(np.argmax(shape_ll))].tolist(),
    }


def _active_tau_search_bounds(
    ev: dict[str, np.ndarray],
    tau_bounds: tuple[float, float],
    log_drop: float,
    pad_log: float = 0.25,
) -> tuple[float, float]:
    """Bracket the posterior support of tau from the previous stage's (eta, tau) weights."""
    joint_score = ev["shape_ll"][:, None] + ev["t_ll"] + np.log(ev["tau_nodes"])
    keep = joint_score >= float(np.max(joint_score)) - (log_drop + 5.0)
    u_active = np.log(ev["tau_nodes"][keep])
    u_lo = max(math.log(tau_bounds[0]), float(np.min(u_active)) - pad_log)
    u_hi = min(math.log(tau_bounds[1]), float(np.max(u_active)) + pad_log)
    return math.exp(u_lo), math.exp(u_hi)


def refine_viral_group_posterior(
    model_name: str,
    eval_fn: Callable[..., dict[str, np.ndarray]],
    *,
    stage_counts: tuple[int, int, int] | None = None,
    stage_tau_schedule: tuple[tuple[int, int], tuple[int, int], tuple[int, int]] | None = None,
    log_drop: float = 15.0,
    seed: int = 0,
    shape_only: bool = False,
    tau_bounds: tuple[float, float] = PHYLODEEP_INFECTIOUS_PERIOD_BOUNDS,
    use_student_t_final: bool = True,
) -> dict[str, Any]:
    """3-stage adaptive refinement (dense -> local -> final) for a viral tree or group.

    Stages 0 and 1 run scrambled Sobol boxes (with coarse-only log-tau scans when supported)
    to locate the active eta box and zoomed tau bracket. Stage 2 (final) evaluates full
    adaptive Gauss-Legendre tau quadrature using uniform Sobol in d=1 and a defensive
    Student-t5 + uniform-box stratified importance proposal in d>=2 (strictly unbiased for
    log Z with bounded weights and high ESS on curved ridges such as BDSS).
    """
    import inspect

    sig_params = inspect.signature(eval_fn).parameters
    accepts_search_bounds = not shape_only and "tau_search_bounds" in sig_params
    accepts_stage_tau = not shape_only and (
        "tau_coarse" in sig_params and "tau_grid" in sig_params and "coarse_only" in sig_params
    )

    bounds = VIRAL_DIMLESS_BOUNDS[model_name]
    d_dim = len(bounds)
    lo0 = np.array([b[0] for b in bounds], dtype=np.float64)
    hi0 = np.array([b[1] for b in bounds], dtype=np.float64)
    log_v0 = float(np.sum(np.log(hi0 - lo0)))

    if stage_counts is None:
        stage_counts = DEFAULT_STAGE_COUNTS["pooled"][model_name]
    n_dense, n_local, n_final = stage_counts
    if stage_tau_schedule is None:
        stage_tau_schedule = DEFAULT_STAGE_TAU_SCHEDULE

    def _call_eval(
        pts_arr: np.ndarray, stage_idx: int, tau_sb: tuple[float, float] | None
    ) -> dict[str, np.ndarray]:
        kw: dict[str, Any] = {}
        if accepts_search_bounds:
            kw["tau_search_bounds"] = tau_sb
        if accepts_stage_tau:
            tc, tg = stage_tau_schedule[stage_idx]
            kw["tau_coarse"] = int(tc)
            kw["tau_grid"] = int(tg)
            kw["coarse_only"] = bool(tg <= 0)
        return eval_fn(pts_arr, **kw)

    stages: list[dict[str, Any]] = []

    # Stage 0: dense Sobol over full prior box.
    pts = sobol_in_box(lo0, hi0, n_dense, seed=seed)
    ev = _call_eval(pts, 0, None)
    ll = ev["shape_ll"] if shape_only else ev["total_marg_ll"]
    lw = ll - math.log(len(pts))
    m_v = float(np.max(lw))
    w = np.exp(lw - m_v)
    log_ev_dense = m_v + math.log(float(np.sum(w)))
    w /= float(np.sum(w))
    stages.append(
        {
            "stage": "dense",
            "proposal": "uniform_box",
            "n_points": int(len(pts)),
            "ess": float(1.0 / np.sum(w**2)),
            "log_evidence": float(log_ev_dense),
            "wall_mass": 0.0,
            "box_lo": lo0.tolist(),
            "box_hi": hi0.tolist(),
        }
    )

    # Stages 1 (local) and 2 (final).
    lo, hi = lo0.copy(), hi0.copy()
    log_eta_w = np.full(len(pts), -math.log(len(pts)), dtype=np.float64)
    for s_idx, (sname, n_pts) in enumerate((("local", n_local), ("final", n_final))):
        prev_pts, prev_ll, prev_w = pts, ll, w
        lo, hi = box_around_mass(prev_pts, prev_ll, lo0, hi0, log_drop)
        log_frac = float(np.sum(np.log(hi - lo))) - log_v0
        tau_sb = (
            _active_tau_search_bounds(
                ev, tau_bounds, log_drop, pad_log=0.25 if s_idx == 0 else 0.12
            )
            if accepts_search_bounds
            else None
        )

        # Use defensive Student-t5 + uniform-box IS on the final stage for d >= 2.
        prev_ess = float(1.0 / np.sum(prev_w**2))
        if s_idx == 1 and use_student_t_final and d_dim >= 2 and prev_ess >= 6.0:
            mu_hat = np.sum(prev_w[:, None] * prev_pts, axis=0)
            diff = prev_pts - mu_hat[None, :]
            cov_hat = (diff * prev_w[:, None]).T @ diff
            pts, log_eta_w, prop_name = _sample_defensive_student_t_in_box(
                lo, hi, mu_hat, cov_hat, n_pts, log_v0, alpha=0.25, df=5.0, seed=seed + 1 + s_idx
            )
        else:
            pts = sobol_in_box(lo, hi, n_pts, seed=seed + 1 + s_idx)
            log_eta_w = np.full(n_pts, log_frac - math.log(n_pts), dtype=np.float64)
            prop_name = "uniform_box"

        ev = _call_eval(pts, s_idx + 1, tau_sb)
        ll = ev["shape_ll"] if shape_only else ev["total_marg_ll"]
        lw = ll + log_eta_w
        m_v = float(np.max(lw))
        w = np.exp(lw - m_v)
        log_ev_s = m_v + math.log(float(np.sum(w)))
        w /= float(np.sum(w))
        wm = wall_mass_box(pts, ll, lo, hi, lo0, hi0, log_eta_weights=log_eta_w)
        stages.append(
            {
                "stage": sname,
                "proposal": prop_name,
                "n_points": int(len(pts)),
                "ess": float(1.0 / np.sum(w**2)),
                "log_evidence": float(log_ev_s),
                "wall_mass": float(wm),
                "box_lo": lo.tolist(),
                "box_hi": hi.tolist(),
            }
        )

    final_summary = (
        _summarize_shape_final(model_name, pts, ll, log_eta_w)
        if shape_only
        else _summarize_joint_final(model_name, pts, ev, log_eta_w)
    )
    final_summary["wall_mass"] = stages[-1]["wall_mass"]
    final_summary["stages"] = stages
    final_summary["delta_log_evidence_local_to_final"] = float(
        abs(stages[-1]["log_evidence"] - stages[-2]["log_evidence"])
    )
    return final_summary
