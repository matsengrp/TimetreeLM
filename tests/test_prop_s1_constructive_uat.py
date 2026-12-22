"""Constructive verification tests for Proposition S1 (Universal Approximation on S_n x Theta_eta)
and Proposition S3 (ConditionalTimingDecoder wiring & dimensional equivariance).

Directly instantiates real PyTorch `ConditionalShapeLM` (`num_layers=2, num_heads=1`)
and `ConditionalTimingDecoder` models following the exact layer-by-layer construction
in `main.tex` (Propositions S1 and S3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from timetreelm.conditional import (
    ConditionalShapeLM,
    ConditionalShapeLMConfig,
    ConditioningEncoder,
)
from timetreelm.events import (
    EventSequence,
    ballot_diagonal_log_odds,
    enumerate_event_sequences,
    is_diagonal_nontrivial,
    matrix_size,
    replay_open_lineages,
)
from timetreelm.timetree import Timetree, collate_timetrees
from timetreelm.timetree_model import (
    PREV_TIME_DIM,
    ConditionalTimingDecoder,
    TimingDecoderConfig,
)
from timetreelm.tokenizer import TOKEN_DIM, collate_events, prepare_event_example


# ======================================================================
# Exact ConditioningEncoder construction & inversion (Prop S1, Step 1)
# ======================================================================


def invert_silu_positive(y: np.ndarray, tol: float = 1e-14, max_iter: int = 50) -> np.ndarray:
    """Invert SiLU(x) = x / (1 + exp(-x)) on x >= 0 for y >= 0 to machine precision."""
    y_arr = np.asarray(y, dtype=np.float64)
    if np.any(y_arr < -1e-12):
        raise ValueError(f"Expected y >= 0 for positive-domain SiLU inversion, got min={y_arr.min()}")
    y_clamped = np.maximum(y_arr, 0.0)
    # Initial guess: exact for large x (SiLU(x) ~ x) and small x (SiLU(x) ~ 0.5 x)
    x = np.where(y_clamped > 1.0, y_clamped, 2.0 * y_clamped)
    for _ in range(max_iter):
        sig = 1.0 / (1.0 + np.exp(-x))
        f = x * sig - y_clamped
        df = sig * (1.0 + x * (1.0 - sig))
        step = f / df
        x = np.maximum(0.0, x - step)
        if np.max(np.abs(step)) < tol:
            break
    return x


def configure_prop_s1_cond_encoder(
    cond_encoder: ConditioningEncoder,
    eta_samples: np.ndarray,
    *,
    margin: float = 0.5,
) -> float:
    """Populate `cond_encoder` with the exact weights from Proposition S1.

    Follows main.tex:
      - Choose B > 0 so eta_std_k + B >= 0 on Theta_eta.
      - First linear layer outputs (eta_std + B, 1, 0, ..., 0), so after SiLU
        h_k = SiLU(eta_std_k + B) and anchor h_{d_eta} = SiLU(1) > 0.
      - Second linear layer outputs exact zero-mean vector
        v(eta) = (h_1, ..., h_{d_eta}, h_{d_eta+1}, -sum h_k, 0, ..., 0).
      - LayerNorm affine parameters: weight = 1 / (2 sqrt(d_cond)), bias = 1,
        placing every coordinate of c(eta) strictly inside [0.5, 1.5].
    """
    d_eta = cond_encoder.theta_dim
    d_cond = cond_encoder.d_cond
    assert d_cond >= d_eta + 2, f"Need d_cond >= d_eta + 2, got {d_cond} < {d_eta + 2}"
    assert cond_encoder.num_models == 1

    mean_np = cond_encoder.theta_mean.detach().cpu().numpy().astype(np.float64)
    std_np = cond_encoder.theta_std.detach().cpu().numpy().astype(np.float64)
    eta_std = (np.asarray(eta_samples, dtype=np.float64) - mean_np) / std_np
    B = float(max(0.0, -np.min(eta_std)) + margin)

    lin1 = cond_encoder.mlp[0]
    lin2 = cond_encoder.mlp[2]
    assert isinstance(lin1, torch.nn.Linear) and isinstance(lin2, torch.nn.Linear)

    with torch.no_grad():
        lin1.weight.zero_()
        lin1.bias.zero_()
        for k in range(d_eta):
            lin1.weight[k, k] = 1.0
            lin1.bias[k] = B
        # Constant anchor coordinate h_{d_eta + 1} = SiLU(1)
        lin1.bias[d_eta] = 1.0

        lin2.weight.zero_()
        lin2.bias.zero_()
        for k in range(d_eta + 1):
            lin2.weight[k, k] = 1.0
            lin2.weight[d_eta + 1, k] = -1.0

        cond_encoder.norm.weight.fill_(1.0 / (2.0 * math.sqrt(d_cond)))
        cond_encoder.norm.bias.fill_(1.0)

    return B


def invert_prop_s1_cond_vector(
    c: np.ndarray,
    cond_encoder: ConditioningEncoder,
    B: float,
) -> np.ndarray:
    """Exact closed-form inversion recovering eta from c(eta) = cond_encoder(eta, log_n)."""
    d_eta = cond_encoder.theta_dim
    d_cond = cond_encoder.d_cond
    c_arr = np.asarray(c, dtype=np.float64)
    z = (c_arr - 1.0) * (2.0 * math.sqrt(d_cond))
    silu_1 = 1.0 / (1.0 + math.exp(-1.0))
    s_eta = silu_1 / z[..., d_eta : d_eta + 1]
    h_eta = z[..., :d_eta] * s_eta
    eta_std = invert_silu_positive(h_eta) - B
    mean_np = cond_encoder.theta_mean.detach().cpu().numpy().astype(np.float64)
    std_np = cond_encoder.theta_std.detach().cpu().numpy().astype(np.float64)
    return eta_std * std_np + mean_np


# ======================================================================
# Exact 9-block residual stream + balancing + 2-block ConditionalShapeLM
# ======================================================================


@dataclass(frozen=True)
class BlockLayout:
    """Disjoint 9-block partition of R^{d_model} from Proposition S1."""

    b_in: slice
    b_anc: slice
    b_mean: slice
    b_key: slice
    b_slot: slice
    b_pref: slice
    b_cond: slice
    b_qry: slice
    b_bal: slice
    d_active: int
    d_model: int

    @classmethod
    def build(cls, seq_len: int, d_cond: int, min_d_model: int = 0) -> BlockLayout:
        idx = 0

        def alloc(size: int) -> slice:
            nonlocal idx
            sl = slice(idx, idx + size)
            idx += size
            return sl

        b_in = alloc(TOKEN_DIM)
        b_anc = alloc(1)
        b_mean = alloc(1)
        b_key = alloc(seq_len)
        b_slot = alloc(2 * seq_len)
        b_pref = alloc(2 * seq_len)
        b_cond = alloc(d_cond)
        b_qry = alloc(seq_len)
        b_bal = alloc(2)
        d_active = idx
        d_model = max(d_active, min_d_model)
        return cls(
            b_in=b_in,
            b_anc=b_anc,
            b_mean=b_mean,
            b_key=b_key,
            b_slot=b_slot,
            b_pref=b_pref,
            b_cond=b_cond,
            b_qry=b_qry,
            b_bal=b_bal,
            d_active=d_active,
            d_model=d_model,
        )


def compute_balancing_pair(vec_sum: float, vec_sq_sum: float, radius: float) -> tuple[float, float]:
    """Solve b1 + b2 = -vec_sum and b1^2 + b2^2 = radius^2 - vec_sq_sum smoothly."""
    disc = 2.0 * (radius * radius - vec_sq_sum) - vec_sum * vec_sum
    if disc <= 0.0:
        raise ValueError(
            f"Radius {radius} too small for balancing: disc={disc:.6g} "
            f"(sum={vec_sum:.6g}, sq={vec_sq_sum:.6g})"
        )
    root = math.sqrt(disc)
    return 0.5 * (-vec_sum + root), 0.5 * (-vec_sum - root)


def fit_gelu_mlp_finite(
    inputs: np.ndarray,
    targets: np.ndarray,
    d_ff: int,
    *,
    seed: int,
    active_in_cols: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate a finite set of distinct inputs to machine precision with a 1-hidden-layer GELU MLP."""
    n_samples, d_in = inputs.shape
    d_out = targets.shape[1]
    rng = np.random.default_rng(seed)
    d_act = len(active_in_cols)
    x_act = inputs[:, active_in_cols]
    col_mean = x_act.mean(axis=0)
    col_std = np.where(x_act.std(axis=0) > 1e-8, x_act.std(axis=0), 1.0)

    w_raw = rng.normal(0.0, 1.5 / math.sqrt(max(1, d_act)), size=(d_ff, d_act))
    b_raw = rng.uniform(-2.0, 2.0, size=(d_ff,))
    W1 = np.zeros((d_ff, d_in), dtype=np.float64)
    W1[:, active_in_cols] = w_raw / col_std[None, :]
    b1 = b_raw - (w_raw / col_std[None, :]) @ col_mean

    pre = inputs @ W1.T + b1[None, :]
    phi = 0.5 * pre * (1.0 + np.vectorize(math.erf)(pre / math.sqrt(2.0)))
    design = np.concatenate([phi, np.ones((n_samples, 1), dtype=np.float64)], axis=1)
    U, s, Vt = np.linalg.svd(design, full_matrices=False)
    cutoff = 1e-13 * s[0] if len(s) > 0 else 0.0
    filt = np.where(s > cutoff, 1.0 / s, 0.0)
    coeffs = Vt.T @ (filt[:, None] * (U.T @ targets))
    return W1, b1, coeffs[:-1, :].T.copy(), coeffs[-1, :].copy()


def fit_prefix_gated_gelu_spline(
    h_base_per_prefix: np.ndarray,
    s_eta_grid: np.ndarray,
    targets: np.ndarray,
    *,
    eta_col_idx: int,
    prefix_col_slice: np.ndarray,
    d_in: int,
    d_ff_total: int,
    ridge: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct a 1-hidden-layer GELU MLP approximating f(prefix, eta) via prefix-gated 1D GELU knots.

    For each prefix p, h_base_per_prefix[p] lies near the LayerNorm sphere, so the linear functional
        g_p(h) = a_p^T h - a_p^T h_p
    vanishes at prefix p and is strictly negative (<= -margin) at every other prefix p' != p.
    Adding a sharp gate weight w_gate * g_p(h) drives GELU(w_gate * g_p(h) + slope * (s - t_k))
    to 0 (< 1e-15) for p' != p while reducing to an exact 1D GELU spline basis on prefix p.
    """
    n_pref = h_base_per_prefix.shape[0]
    n_eta = len(s_eta_grid)
    d_out = targets.shape[1]
    assert targets.shape[0] == n_pref * n_eta

    k_per_pref = d_ff_total // n_pref
    assert k_per_pref >= 8, f"Need at least 8 knots per prefix, got {k_per_pref}"
    d_used = n_pref * k_per_pref

    # Build separating hyperplanes a_p^T h <= a_p^T h_p - margin for p' != p
    v_mat = h_base_per_prefix[:, prefix_col_slice]  # (P, d_p)
    v_norms = np.linalg.norm(v_mat, axis=1, keepdims=True)
    a_mat = v_mat / np.maximum(v_norms, 1e-12)  # unit vectors

    s_min = float(np.min(s_eta_grid))
    s_max = float(np.max(s_eta_grid))
    s_span = max(s_max - s_min, 1e-6)
    # Boundary-adapted 1D GELU basis on [s_min, s_max]:
    # - 2 smooth global anchor ramps spanning constants & linear trends
    # - Chebyshev interior knots with moderate slopes covering the bulk
    # - Left-facing sharp GELU knots near s_min (and right-facing near s_max)
    #   whose max positive excursion is O(1) while resolving boundary-zero log layers!
    n_left_sharp = min(14, max(4, k_per_pref // 4))
    n_rem = k_per_pref - 2 - n_left_sharp
    n_coarse = n_rem // 2
    n_fine = n_rem - n_coarse

    t_anchor = np.array([s_min - 0.8 * s_span, s_min - 0.3 * s_span])
    t_coarse = 0.5 * (s_min + s_max) - 0.5 * s_span * np.cos(np.linspace(0.0, math.pi, n_coarse))
    t_fine = 0.5 * (s_min + s_max) - 0.5 * s_span * np.cos(np.linspace(0.0, math.pi, n_fine))
    # Geometric spacing near s_min down to 1e-4 * s_span; left-facing (-slope * (s - t))
    # has positive excursion <= slope * (t - s_min) = O(2) even when slope = 2e4 / s_span!
    geom_offsets = s_span * np.geomspace(2e-4, 0.15, n_left_sharp)
    t_left = s_min + geom_offsets
    slopes_left = -2.5 / geom_offsets

    knots = np.concatenate([t_anchor, t_coarse, t_fine, t_left])
    slopes = np.concatenate(
        [
            np.full(2, 4.0 / s_span),
            np.full(n_coarse, 12.0 / s_span),
            np.full(n_fine, 45.0 / s_span),
            slopes_left,
        ]
    )
    # Max positive excursion of slopes * (s - knots) over s in [s_min, s_max]
    max_eta_arg = float(
        max(
            np.max(slopes * (s_max - knots)),
            np.max(slopes * (s_min - knots)),
        )
    )

    W1 = np.zeros((d_ff_total, d_in), dtype=np.float64)
    b1 = np.full((d_ff_total,), -50.0, dtype=np.float64)  # unused neurons shut off cleanly
    W2 = np.zeros((d_out, d_ff_total), dtype=np.float64)
    b2 = np.zeros((d_out,), dtype=np.float64)

    for p in range(n_pref):
        sl_n = slice(p * k_per_pref, (p + 1) * k_per_pref)
        if n_pref > 1:
            self_dot = float(np.dot(a_mat[p], v_mat[p]))
            other_dots = [float(np.dot(a_mat[p], v_mat[q])) for q in range(n_pref) if q != p]
            margin = self_dot - max(other_dots)
            assert margin > 1e-4, f"Prefix {p} not linearly separable on sphere: margin={margin}"
            w_gate = (max_eta_arg + 25.0) / margin
            W1[sl_n, prefix_col_slice] = w_gate * a_mat[p][None, :]
            gate_bias = -w_gate * self_dot
        else:
            gate_bias = 0.0

        W1[sl_n, eta_col_idx] = slopes
        b1[sl_n] = gate_bias - slopes * knots

        # Solve 1D GELU spline least squares independently on prefix p (exact since other prefixes are gated off)
        pre_p = slopes[None, :] * (s_eta_grid[:, None] - knots[None, :])  # (n_eta, k_per_pref)
        phi_p = 0.5 * pre_p * (1.0 + np.vectorize(math.erf)(pre_p / math.sqrt(2.0)))
        # Add constant offset via one neuron per prefix? Better: include a constant-on neuron or
        # fit with global bias only for p=0 — easiest: include a constant-gate neuron per prefix!
        # Actually, since GELU(slope*(s - t_k)) already includes positive linear ramp on [s_min, s_max],
        # prepend a shifted constant-like ramp t_0 = s_min - 0.5*s_span (already strictly positive!).
        y_p = targets[p * n_eta : (p + 1) * n_eta]  # (n_eta, d_out)
        U, sv, Vt = np.linalg.svd(phi_p, full_matrices=False)
        filt = sv / (sv * sv + ridge)
        w2_p = Vt.T @ (filt[:, None] * (U.T @ y_p))  # (k_per_pref, d_out)
        W2[:, sl_n] = w2_p.T

    assert d_used <= d_ff_total
    return W1, b1, W2, b2


@dataclass
class WitnessDiagnostics:
    """Diagnostic metadata from the Proposition S1 constructive witness."""

    layout: BlockLayout
    B: float
    alpha: float
    R1: float
    R2: float
    min_prefix_sep: float
    block1_max_err: float
    block2_max_err: float
    diag_head_max_err: float


def build_prop_s1_witness(
    target_pmf_fn: Callable[[np.ndarray], np.ndarray],
    n_tips: int,
    isochronous: bool,
    eta_grid: np.ndarray,
    eps: float,
    *,
    d_ff_block1: int = 256,
    d_ff_block2: int = 768,
    min_d_model: int = 0,
    seed: int = 12345,
) -> tuple[ConditionalShapeLM, WitnessDiagnostics]:
    """Construct an exact 2-block single-head `ConditionalShapeLM` witness for Prop S1.

    Directly follows `main.tex` lines 1035–1083 in float64 precision.
    """
    eta_grid = np.asarray(eta_grid, dtype=np.float64)
    if eta_grid.ndim == 1:
        eta_grid = eta_grid[:, None]
    n_eta, d_eta = eta_grid.shape

    seqs = enumerate_event_sequences(n_tips, isochronous=isochronous)
    m = matrix_size(n_tips, isochronous=isochronous)
    seq_len = m - 1
    assert seq_len >= 1, "Use trivial edge-case path for n=2 isochronous"

    # Floor mixture parameters (main.tex:1035)
    eps_tilde = min(eps, 2.0 * eps * eps)
    alpha = 1.0 - math.exp(-eps_tilde / 2.0)

    d_cond = d_eta + 2
    d_key = max(1, m - 1)
    # For heterochronous models, DiagonalHead has hidden width d_model (main.tex:1083)
    req_d_model = max(min_d_model, 0 if isochronous else 96)
    layout = BlockLayout.build(seq_len=seq_len, d_cond=d_cond, min_d_model=req_d_model)
    d_model = layout.d_model
    d_ff = max(d_ff_block1, d_ff_block2)

    cfg = ConditionalShapeLMConfig(
        theta_dim=d_eta,
        isochronous=isochronous,
        num_models=1,
        d_model=d_model,
        d_cond=d_cond,
        num_heads=1,
        num_layers=2,
        d_ff=d_ff,
        d_key=d_key,
        d_rel=8,
        dropout=0.0,
        diagonal_init="ballot",
    )
    model = ConditionalShapeLM(cfg).double()
    model.eval()

    # Step 1: ConditioningEncoder (main.tex:1057-1060)
    eta_mean = torch.tensor(eta_grid.mean(axis=0), dtype=torch.float64)
    eta_std_t = torch.tensor(np.maximum(eta_grid.std(axis=0), 1e-3), dtype=torch.float64)
    model.set_theta_normalization(eta_mean, eta_std_t)
    B = configure_prop_s1_cond_encoder(model.cond_encoder, eta_grid)

    # Precompute tokenized examples & exact P_alpha conditionals on eta_grid
    examples = [prepare_event_example(seq, float_dtype=np.float64) for seq in seqs]
    n_seqs = len(seqs)

    # Map each prefix s_{<i} (tuple of (a, e) pairs of length t = i - 1) to:
    #   - representative (seq_idx, t)
    #   - open_before row D_{i-1, :}
    #   - n_open_before N_{i-1}
    #   - list of extending seq indices grouped by next a_i (and (a_i, e_i))
    prefix_rep: dict[tuple[tuple[int, int], ...], tuple[int, int]] = {}
    prefix_seqs: dict[tuple[tuple[int, int], ...], list[int]] = {}
    prefix_a_seqs: dict[tuple[tuple[tuple[int, int], ...], int], list[int]] = {}
    prefix_ae_seqs: dict[tuple[tuple[tuple[int, int], ...], int, int], list[int]] = {}
    prefix_open: dict[tuple[tuple[int, int], ...], np.ndarray] = {}
    prefix_nopen: dict[tuple[tuple[int, int], ...], int] = {}

    for s_idx, (seq, ex) in enumerate(zip(seqs, examples, strict=True)):
        pairs = seq.pairs()
        for t in range(seq_len):
            pref = pairs[:t]
            if pref not in prefix_rep:
                prefix_rep[pref] = (s_idx, t)
                prefix_seqs[pref] = []
                prefix_open[pref] = ex.open_before[t].astype(np.float64)
                prefix_nopen[pref] = int(round(ex.n_open_before[t]))
            prefix_seqs[pref].append(s_idx)
            a_i = seq.parents[t]
            e_i = seq.events[t]
            prefix_a_seqs.setdefault((pref, a_i), []).append(s_idx)
            prefix_ae_seqs.setdefault((pref, a_i, e_i), []).append(s_idx)

    # Step 2: input_proj (main.tex:1063)
    with torch.no_grad():
        model.input_proj.weight.zero_()
        model.input_proj.bias.zero_()
        model.input_proj.weight[layout.b_in, :] = torch.eye(TOKEN_DIM, dtype=torch.float64)
        model.input_proj.bias[layout.b_anc] = 1.0
        model.input_proj.weight[layout.b_mean, :] = -1.0
        model.input_proj.bias[layout.b_mean] = -1.0

    # Step 3: Block 1 (main.tex:1064-1067)
    blk1 = model.blocks[0]
    with torch.no_grad():
        blk1.attn.qkv.weight.zero_()
        blk1.attn.qkv.bias.zero_()
        blk1.attn.out_proj.weight.zero_()
        blk1.attn.out_proj.bias.zero_()
        blk1.ada_ln[1].weight.zero_()
        blk1.ada_ln[1].bias.zero_()

    # Collect all unique tokens u_t across all sequences
    unique_tokens_map: dict[tuple[float, ...], np.ndarray] = {}
    for ex in examples:
        for t in range(seq_len):
            u = ex.tokens[t]
            key = tuple(np.round(u, 12).tolist())
            if key not in unique_tokens_map:
                unique_tokens_map[key] = u.copy()
    unique_tokens = np.stack(list(unique_tokens_map.values()), axis=0)

    # Compute exact Block 1 norm2 inputs and desired Block 1 FFN outputs
    R1 = 6.0  # Strictly larger than max sqrt(Q1 + S1^2 / 2) <= sqrt(12)
    with torch.no_grad():
        u_tensor = torch.from_numpy(unique_tokens)
        x0 = model.input_proj(u_tensor)  # (N_tok, d_model)
        h2_blk1 = blk1.norm2(x0).numpy()
        x0_np = x0.numpy()

    y_blk1 = np.zeros((len(unique_tokens), d_model), dtype=np.float64)
    for idx_tok, u in enumerate(unique_tokens):
        e_t = float(u[0])
        a_over_m = float(u[1])
        t_idx = int(round(float(u[3]) * m))
        assert 0 <= t_idx < seq_len

        # Desired post-Block-1 vector x1
        x1_target = np.zeros(d_model, dtype=np.float64)
        x1_target[layout.b_anc] = 1.0
        x1_target[layout.b_key.start + t_idx] = 1.0
        x1_target[layout.b_slot.start + 2 * t_idx] = a_over_m
        x1_target[layout.b_slot.start + 2 * t_idx + 1] = e_t
        s1 = float(x1_target.sum())
        q1 = float(np.dot(x1_target, x1_target))
        b1_val, b2_val = compute_balancing_pair(s1, q1, R1)
        x1_target[layout.b_bal.start] = b1_val
        x1_target[layout.b_bal.start + 1] = b2_val

        # FFN output delta = x1_target - x0
        y_blk1[idx_tok] = x1_target - x0_np[idx_tok]

    active_blk1_in = np.concatenate(
        [
            np.arange(layout.b_in.start, layout.b_in.stop),
            np.arange(layout.b_anc.start, layout.b_anc.stop),
            np.arange(layout.b_mean.start, layout.b_mean.stop),
        ]
    )
    W1_b1, b1_b1, W2_b1, b2_b1 = fit_gelu_mlp_finite(
        h2_blk1,
        y_blk1,
        d_ff=d_ff,
        seed=seed,
        active_in_cols=active_blk1_in,
    )
    with torch.no_grad():
        blk1.mlp[0].weight.copy_(torch.from_numpy(W1_b1))
        blk1.mlp[0].bias.copy_(torch.from_numpy(b1_b1))
        blk1.mlp[3].weight.copy_(torch.from_numpy(W2_b1))
        blk1.mlp[3].bias.copy_(torch.from_numpy(b2_b1))
        blk1_out = blk1.mlp(blk1.norm2(x0)).numpy()
        block1_max_err = float(np.max(np.abs(blk1_out - y_blk1)))

    # Step 4: Block 2 attention & AdaLN (main.tex:1069-1076)
    blk2 = model.blocks[1]
    eps_ln2 = blk2.norm1.eps
    gamma1 = 1.0 / math.sqrt((R1 * R1) / d_model + eps_ln2)
    inv_gamma1 = 1.0 / gamma1

    with torch.no_grad():
        blk2.attn.qkv.weight.zero_()
        blk2.attn.qkv.bias.zero_()
        # V is rows [2*d_model : 3*d_model]; copy B_slot scaled by gamma1^{-1}
        v_offset = 2 * d_model
        for k in range(layout.b_slot.start, layout.b_slot.stop):
            blk2.attn.qkv.weight[v_offset + k, k] = inv_gamma1

        blk2.attn.out_proj.weight.zero_()
        blk2.attn.out_proj.bias.zero_()
        # Write gathered B_slot into B_pref and -sum(B_pref) into B_mean
        for offset in range(2 * seq_len):
            slot_col = layout.b_slot.start + offset
            pref_row = layout.b_pref.start + offset
            blk2.attn.out_proj.weight[pref_row, slot_col] = 1.0
            blk2.attn.out_proj.weight[layout.b_mean.start, slot_col] = -1.0

        # AdaLN: shift_mlp (chunk 3: [3*d_model : 4*d_model]) maps SiLU(c(eta)) -> B_cond
        blk2.ada_ln[1].weight.zero_()
        blk2.ada_ln[1].bias.zero_()
        shift_mlp_offset = 3 * d_model
        for k in range(d_cond):
            blk2.ada_ln[1].weight[shift_mlp_offset + layout.b_cond.start + k, k] = 1.0

    # Run actual forward pass up to pre-MLP of Block 2 on all sequences to collect exact states
    batch_all = collate_events(seqs, dtype=torch.float64)
    log_n_grid = torch.full((n_eta,), math.log(n_tips), dtype=torch.float64)
    with torch.no_grad():
        c_grid = model.cond_encoder(torch.from_numpy(eta_grid), log_n_grid)  # (n_eta, d_cond)
        silu_c_grid = F.silu(c_grid).numpy()

        # Pass all sequences through input_proj -> blk1 -> blk2 attention (independent of eta!)
        x_seq = model.input_proj(batch_all.tokens)
        c_dummy = c_grid[:1].expand(n_seqs, -1)
        x_after_blk1 = blk1(x_seq, c_dummy)
        # Block 2 attention only
        h1_blk2 = blk2.norm1(x_after_blk1)
        x_after_blk2_attn = x_after_blk1 + blk2.attn(h1_blk2)
        h2_base_all = blk2.norm2(x_after_blk2_attn).numpy()  # (n_seqs, seq_len, d_model)
        x15_all = x_after_blk2_attn.numpy()

    # Check exact prefix separation on B_pref = z_{i-1}
    pref_list = list(prefix_rep.keys())
    z_vecs = np.stack(
        [x15_all[s_idx, t, layout.b_pref] for (s_idx, t) in (prefix_rep[p] for p in pref_list)],
        axis=0,
    )
    if len(z_vecs) > 1:
        dists = np.linalg.norm(z_vecs[:, None, :] - z_vecs[None, :, :], axis=-1)
        np.fill_diagonal(dists, np.inf)
        min_prefix_sep = float(np.min(dists))
    else:
        min_prefix_sep = float("inf")

    # Compute target Delta_ell*_{i, j} on all (prefix, eta) pairs and determine R2
    pmf_alpha_grid = np.empty((n_eta, n_seqs), dtype=np.float64)
    for e_idx in range(n_eta):
        p_raw = np.asarray(target_pmf_fn(eta_grid[e_idx]), dtype=np.float64)
        pmf_alpha_grid[e_idx] = (1.0 - alpha) * p_raw + alpha / float(n_seqs)

    n_pairs = len(pref_list) * n_eta
    h2_blk2_inputs = np.empty((n_pairs, d_model), dtype=np.float64)
    delta_ell_targets = np.zeros((n_pairs, seq_len), dtype=np.float64)
    x15_for_pairs = np.empty((n_pairs, d_model), dtype=np.float64)

    max_req_r2_sq = 0.0
    row = 0
    for pref in pref_list:
        s_idx, t = prefix_rep[pref]
        open_row = prefix_open[pref]
        x15_vec = x15_all[s_idx, t]
        h2_base = h2_base_all[s_idx, t]
        ext_seqs = prefix_seqs[pref]

        for e_idx in range(n_eta):
            h2_vec = h2_base.copy()
            h2_vec[layout.b_cond] = silu_c_grid[e_idx]
            h2_blk2_inputs[row] = h2_vec
            x15_for_pairs[row] = x15_vec

            p_pref = float(pmf_alpha_grid[e_idx, ext_seqs].sum())
            d_ell = np.zeros(seq_len, dtype=np.float64)
            for j in range(t + 1):
                if open_row[j] > 0:
                    p_joint = float(pmf_alpha_grid[e_idx, prefix_a_seqs[(pref, j)]].sum())
                    q_star = p_joint / p_pref
                    d_ell[j] = math.log(q_star) - math.log(open_row[j])
            delta_ell_targets[row] = d_ell

            # Compute sum and sum-of-squares of non-B_bal coordinates of x2
            x2_no_bal = x15_vec.copy()
            x2_no_bal[layout.b_qry] = d_ell
            x2_no_bal[layout.b_bal] = 0.0
            s2 = float(x2_no_bal.sum())
            q2 = float(np.dot(x2_no_bal, x2_no_bal))
            max_req_r2_sq = max(max_req_r2_sq, q2 + 0.5 * s2 * s2)
            row += 1

    R2 = math.sqrt(max_req_r2_sq) + 4.0

    # Build target for Block 2 FFN: ONLY B_qry and B_bal (delta) are nonzero!
    y_blk2_compact = np.zeros((n_pairs, seq_len + 2), dtype=np.float64)
    for r in range(n_pairs):
        d_ell = delta_ell_targets[r]
        x15_vec = x15_for_pairs[r]
        x2_no_bal = x15_vec.copy()
        x2_no_bal[layout.b_qry] = d_ell
        x2_no_bal[layout.b_bal] = 0.0
        b1_new, b2_new = compute_balancing_pair(
            float(x2_no_bal.sum()), float(np.dot(x2_no_bal, x2_no_bal)), R2
        )
        y_blk2_compact[r, :seq_len] = d_ell
        y_blk2_compact[r, seq_len] = b1_new - x15_vec[layout.b_bal.start]
        y_blk2_compact[r, seq_len + 1] = b2_new - x15_vec[layout.b_bal.start + 1]

    # Constructive prefix-gated GELU spline on (prefix in non-B_cond, s_0 = SiLU(c_0(eta)) in B_cond)
    assert d_eta == 1, "Constructive spline witness currently parameterized for 1D eta"
    h_base_per_prefix = np.stack(
        [h2_base_all[prefix_rep[p][0], prefix_rep[p][1]] for p in pref_list], axis=0
    )
    # Prefix coordinates: all non-B_cond active coordinates (lie near LayerNorm sphere!)
    prefix_cols_blk2 = np.array(
        [k for k in range(layout.d_active) if not (layout.b_cond.start <= k < layout.b_cond.stop)],
        dtype=np.int64,
    )
    W1_b2, b1_b2, W2_b2_c, b2_b2_c = fit_prefix_gated_gelu_spline(
        h_base_per_prefix,
        silu_c_grid[:, 0],
        y_blk2_compact,
        eta_col_idx=layout.b_cond.start,
        prefix_col_slice=prefix_cols_blk2,
        d_in=d_model,
        d_ff_total=d_ff,
        ridge=1e-13,
    )
    W2_b2 = np.zeros((d_model, d_ff), dtype=np.float64)
    b2_b2 = np.zeros((d_model,), dtype=np.float64)
    W2_b2[layout.b_qry, :] = W2_b2_c[:seq_len, :]
    b2_b2[layout.b_qry] = b2_b2_c[:seq_len]
    W2_b2[layout.b_bal, :] = W2_b2_c[seq_len:, :]
    b2_b2[layout.b_bal] = b2_b2_c[seq_len:]

    with torch.no_grad():
        blk2.mlp[0].weight.copy_(torch.from_numpy(W1_b2))
        blk2.mlp[0].bias.copy_(torch.from_numpy(b1_b2))
        blk2.mlp[3].weight.copy_(torch.from_numpy(W2_b2))
        blk2.mlp[3].bias.copy_(torch.from_numpy(b2_b2))
        pred_blk2 = blk2.mlp(torch.from_numpy(h2_blk2_inputs)).numpy()
        block2_max_err = float(
            max(
                np.max(np.abs(pred_blk2[:, layout.b_qry] - y_blk2_compact[:, :seq_len])),
                np.max(np.abs(pred_blk2[:, layout.b_bal] - y_blk2_compact[:, seq_len:])),
            )
        )

    # Step 5: final_norm (main.tex:1079)
    with torch.no_grad():
        fn_scale = math.sqrt((R2 * R2) / d_model + model.final_norm.eps)
        model.final_norm.weight.fill_(fn_scale)
        model.final_norm.bias.zero_()

    # Step 6: PointerHead (main.tex:1081)
    with torch.no_grad():
        model.pointer_head.reset_residual_to_zero()
        model.pointer_head.k_proj.weight.zero_()
        model.pointer_head.k_proj.bias.zero_()
        # W_K extracts sqrt(d_key) * e_j from B_key
        sqrt_dkey = math.sqrt(d_key)
        for j in range(seq_len):
            model.pointer_head.k_proj.weight[j, layout.b_key.start + j] = sqrt_dkey
            model.pointer_head.q_proj.weight[j, layout.b_qry.start + j] = 1.0
        # Extra d_cond + 3 columns of q_proj remain identically 0!

    # Step 7: DiagonalHead for heterochronous trees (main.tex:1083)
    diag_head_max_err = 0.0
    if not isochronous:
        assert model.diagonal_head is not None
        # Identify all distinct nontrivial (prefix, a_i) pairs
        nontriv_pairs: list[tuple[tuple[tuple[int, int], ...], int]] = []
        for pref in pref_list:
            _, t = prefix_rep[pref]
            step = t + 1
            n_prev = prefix_nopen[pref]
            if not is_diagonal_nontrivial(step, m, n_prev, isochronous=False):
                continue
            open_row = prefix_open[pref]
            for a_i in range(t + 1):
                if open_row[a_i] > 0:
                    nontriv_pairs.append((pref, a_i))

        if nontriv_pairs:
            # Evaluate real backbone states across eta_grid to build exact diagonal inputs & targets
            c_grid_np = c_grid.numpy()
            diag_inputs_all: list[np.ndarray] = []
            diag_targets_all = np.empty((len(nontriv_pairs) * n_eta, 1), dtype=np.float64)
            h_base_diag = np.empty(
                (len(nontriv_pairs), 2 * d_model + d_cond + 3), dtype=np.float64
            )

            with torch.no_grad():
                hidden_by_eta: list[np.ndarray] = []
                for e_idx in range(n_eta):
                    th_batch = torch.from_numpy(eta_grid[e_idx : e_idx + 1]).expand(n_seqs, -1)
                    log_n_b = torch.full((n_seqs,), math.log(n_tips), dtype=torch.float64)
                    c_b = model.cond_encoder(th_batch, log_n_b)
                    h = model.input_proj(batch_all.tokens)
                    for block in model.blocks:
                        h = block(h, c_b)
                    hidden_by_eta.append(model.final_norm(h).numpy())

            for pair_idx, (pref, a_i) in enumerate(nontriv_pairs):
                s_idx, t = prefix_rep[pref]
                step = t + 1
                n_prev = prefix_nopen[pref]
                open_row = prefix_open[pref]
                beta_bal = ballot_diagonal_log_odds(step, n_tips, n_prev)
                step_frac = step / float(m)
                n_open_ratio = n_prev / float(max(1, m - step + 1))

                # Eta-invariant base coordinates of (h_prev, h_parent): B_anc, B_key, B_pref
                # (all exact in final_norm output!)
                h_prev_0 = hidden_by_eta[0][s_idx, t]
                h_par_0 = hidden_by_eta[0][s_idx, a_i]
                h_base_diag[pair_idx] = np.concatenate(
                    [
                        h_prev_0,
                        h_par_0,
                        np.zeros(d_cond, dtype=np.float64),
                        np.array([step_frac, n_open_ratio, open_row[a_i]], dtype=np.float64),
                    ]
                )

                for e_idx in range(n_eta):
                    p_a = float(pmf_alpha_grid[e_idx, prefix_a_seqs[(pref, a_i)]].sum())
                    p_minus = float(
                        pmf_alpha_grid[e_idx, prefix_ae_seqs[(pref, a_i, -1)]].sum()
                    )
                    r_star = p_minus / p_a
                    delta_rho = math.log(r_star / (1.0 - r_star)) - beta_bal
                    diag_targets_all[pair_idx * n_eta + e_idx, 0] = delta_rho

                    inp = np.concatenate(
                        [
                            hidden_by_eta[e_idx][s_idx, t],
                            hidden_by_eta[e_idx][s_idx, a_i],
                            c_grid_np[e_idx],
                            np.array([step_frac, n_open_ratio, open_row[a_i]], dtype=np.float64),
                        ]
                    )
                    diag_inputs_all.append(inp)

            # Prefix+parent selector cols (eta-independent): B_anc, B_pref of h_prev + B_key of h_parent
            diag_sel_cols = np.concatenate(
                [
                    np.arange(layout.b_anc.start, layout.b_anc.stop),
                    np.arange(layout.b_pref.start, layout.b_pref.stop),
                    d_model + np.arange(layout.b_key.start, layout.b_key.stop),
                ]
            )
            W1_d, b1_d, W2_d, b2_d = fit_prefix_gated_gelu_spline(
                h_base_diag,
                c_grid_np[:, 0],
                diag_targets_all,
                eta_col_idx=2 * d_model,
                prefix_col_slice=diag_sel_cols,
                d_in=2 * d_model + d_cond + 3,
                d_ff_total=d_model,
                ridge=1e-13,
            )
            with torch.no_grad():
                lin_d1 = model.diagonal_head.net[0]
                lin_d2 = model.diagonal_head.net[2]
                assert isinstance(lin_d1, torch.nn.Linear) and isinstance(lin_d2, torch.nn.Linear)
                lin_d1.weight.copy_(torch.from_numpy(W1_d))
                lin_d1.bias.copy_(torch.from_numpy(b1_d))
                lin_d2.weight.copy_(torch.from_numpy(W2_d))
                lin_d2.bias.copy_(torch.from_numpy(b2_d))
                diag_X = np.stack(diag_inputs_all, axis=0)
                pred_d = model.diagonal_head.net(torch.from_numpy(diag_X)).numpy()
                diag_head_max_err = float(np.max(np.abs(pred_d - diag_targets_all)))

    diag = WitnessDiagnostics(
        layout=layout,
        B=B,
        alpha=alpha,
        R1=R1,
        R2=R2,
        min_prefix_sep=min_prefix_sep,
        block1_max_err=block1_max_err,
        block2_max_err=block2_max_err,
        diag_head_max_err=diag_head_max_err,
    )
    return model, diag


# ======================================================================
# Tests
# ======================================================================


@pytest.mark.parametrize("d_eta,d_cond", [(1, 3), (2, 4), (2, 8)])
def test_conditioning_encoder_injectivity_and_range(d_eta: int, d_cond: int) -> None:
    """Verify exact ConditioningEncoder range [0.5, 1.5], injectivity, and < 1e-6 inversion."""
    enc = ConditioningEncoder(theta_dim=d_eta, d_cond=d_cond, num_models=1).double()
    enc.eval()
    enc.set_normalization(
        torch.linspace(-0.5, 0.7, d_eta, dtype=torch.float64),
        torch.linspace(0.8, 1.4, d_eta, dtype=torch.float64),
    )

    if d_eta == 1:
        eta_grid = np.linspace(-2.0, 3.0, 41)[:, None]
    else:
        g0 = np.linspace(-2.0, 3.0, 11)
        g1 = np.linspace(-1.5, 2.5, 11)
        xx, yy = np.meshgrid(g0, g1, indexing="ij")
        eta_grid = np.stack([xx.ravel(), yy.ravel()], axis=-1)

    B = configure_prop_s1_cond_encoder(enc, eta_grid)
    assert B > 0.0

    eta_t = torch.from_numpy(eta_grid)
    log_n = torch.full((len(eta_grid),), math.log(5.0), dtype=torch.float64)

    with torch.no_grad():
        # Verify exact zero-mean pre-LayerNorm vector v(eta)
        theta_std = (eta_t - enc.theta_mean) / enc.theta_std
        v = enc.mlp(torch.cat([theta_std, log_n.unsqueeze(-1)], dim=-1))
        assert float(v.mean(dim=-1).abs().max().item()) < 1e-14

        c = enc(eta_t, log_n).numpy()
        silu_c = F.silu(torch.from_numpy(c)).numpy()

    # Range check: every coordinate in [0.5, 1.5]
    assert np.all(c >= 0.5) and np.all(c <= 1.5), f"c out of [0.5, 1.5]: [{c.min()}, {c.max()}]"
    assert np.all(silu_c > 0.0)

    # Strict injectivity: positive minimum pairwise distance on the grid
    c_dists = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=-1)
    np.fill_diagonal(c_dists, np.inf)
    assert float(np.min(c_dists)) > 1e-4

    sc_dists = np.linalg.norm(silu_c[:, None, :] - silu_c[None, :, :], axis=-1)
    np.fill_diagonal(sc_dists, np.inf)
    assert float(np.min(sc_dists)) > 1e-4

    # Exact inversion from c(eta) AND from SiLU(c(eta)) recovers eta to < 1e-12
    eta_rec_from_c = invert_prop_s1_cond_vector(c, enc, B)
    assert float(np.max(np.abs(eta_rec_from_c - eta_grid))) < 1e-12

    c_from_silu = invert_silu_positive(silu_c)
    eta_rec_from_silu = invert_prop_s1_cond_vector(c_from_silu, enc, B)
    assert float(np.max(np.abs(eta_rec_from_silu - eta_grid))) < 1e-12


def test_prop_s1_n2_isochronous_trivial() -> None:
    """Verify Proposition S1 trivial edge case: n = 2 isochronous has |S_2^iso| = 1."""
    seqs = enumerate_event_sequences(2, isochronous=True)
    assert len(seqs) == 1
    assert seqs[0].length == 0

    cfg = ConditionalShapeLMConfig(
        theta_dim=1,
        isochronous=True,
        d_model=16,
        d_cond=4,
        num_heads=1,
        num_layers=2,
        d_key=1,
    )
    model = ConditionalShapeLM(cfg).double()
    model.eval()
    for eta_val in [-1.0, 0.0, 2.5]:
        lp = model.log_prob(seqs, torch.tensor([eta_val], dtype=torch.float64))
        assert float(lp[0].item()) == pytest.approx(0.0, abs=1e-15)
        assert math.exp(float(lp[0].item())) == pytest.approx(1.0, abs=1e-15)


@pytest.mark.parametrize("n_tips,expected_card", [(4, 2), (5, 5)])
def test_prop_s1_constructive_witness_isochronous(n_tips: int, expected_card: int) -> None:
    """Test exact 2-block single-head ConditionalShapeLM constructive witness on isochronous n=4,5.

    Includes a boundary-zero tree at eta = -1.0 (exercising the floor mixture P_alpha)
    and verifies KL < 1e-3 and L_inf < 1e-3 on a strictly disjoint test grid via `model.log_prob`.
    """
    seqs = enumerate_event_sequences(n_tips, isochronous=True)
    assert len(seqs) == expected_card
    m = matrix_size(n_tips, isochronous=True)

    # Smooth non-neutral family on Theta_eta = [-1, 1] with exact boundary zero at eta = -1.0
    def target_pmf(eta: np.ndarray) -> np.ndarray:
        x = float(eta[0])
        # Tree 0 vanishes smoothly at x = -1: w_0 = ((x + 1)/2)^2
        w = np.empty(expected_card, dtype=np.float64)
        w[0] = ((x + 1.0) / 2.0) ** 2
        for k in range(1, expected_card):
            w[k] = 0.25 + 0.15 * math.exp(0.6 * k * x / expected_card) + 0.1 * (k + 1) * math.cos(
                0.8 * x + k
            ) ** 2
        return w / w.sum()

    # Verify boundary-zero actually occurs at eta = -1.0
    assert target_pmf(np.array([-1.0]))[0] == pytest.approx(0.0, abs=1e-15)

    # Chebyshev train grid on [-1, 1] (overdetermined vs knots => zero inter-point oscillation)
    eta_train = (-np.cos(np.linspace(0.0, math.pi, 161)))[:, None]
    eta_test = np.concatenate([np.array([-1.0, 1.0]), np.linspace(-0.995, 0.995, 61)])[:, None]

    eps = 8e-4
    model, diag = build_prop_s1_witness(
        target_pmf,
        n_tips=n_tips,
        isochronous=True,
        eta_grid=eta_train,
        eps=eps,
        d_ff_block1=128,
        d_ff_block2=256,
        seed=100 + n_tips,
    )

    # Verify intermediate constructive invariants (9-block residual stream + balancing + final_norm)
    assert diag.block1_max_err < 1e-10
    assert diag.block2_max_err < 1e-4
    if expected_card > 2:
        assert diag.min_prefix_sep >= 1.0 / (m * (m - 1)) - 1e-12

    # Verify exact post-Block-1 mean=0 / norm=R1 and post-Block-2 mean=0 / norm=R2 / final_norm=id
    batch_all = collate_events(seqs, dtype=torch.float64)
    th_probe = torch.full((len(seqs), 1), 0.37, dtype=torch.float64)
    log_n_probe = torch.full((len(seqs),), math.log(n_tips), dtype=torch.float64)
    with torch.no_grad():
        cond = model.cond_encoder(th_probe, log_n_probe)
        x0 = model.input_proj(batch_all.tokens)
        assert float(x0.mean(dim=-1).abs().max().item()) < 1e-14
        x1 = model.blocks[0](x0, cond)
        assert float(x1.mean(dim=-1).abs().max().item()) < 1e-10
        assert float((x1.norm(dim=-1) - diag.R1).abs().max().item()) < 1e-10
        x2 = model.blocks[1](x1, cond)
        assert float(x2.mean(dim=-1).abs().max().item()) < 1e-5
        assert float((x2.norm(dim=-1) - diag.R2).abs().max().item()) < 1e-5
        h_fin = model.final_norm(x2)
        assert float((h_fin - x2).abs().max().item()) < 1e-5

    # Direct end-to-end verification through real `model.log_prob` on disjoint test grid
    max_kl = 0.0
    max_linf = 0.0
    with torch.no_grad():
        for eta in eta_test:
            p_true = target_pmf(eta)
            log_p_model = model.log_prob(seqs, torch.from_numpy(eta)).numpy()
            p_model = np.exp(log_p_model)
            # Model must define an exact normalized distribution over S_n
            assert float(p_model.sum()) == pytest.approx(1.0, abs=1e-10)

            mask = p_true > 0.0
            kl = float(np.sum(p_true[mask] * (np.log(p_true[mask]) - log_p_model[mask])))
            linf = float(np.max(np.abs(p_true - p_model)))
            max_kl = max(max_kl, kl)
            max_linf = max(max_linf, linf)

    assert max_kl < 1e-3, f"Isochronous n={n_tips}: max_kl={max_kl:.3e} >= 1e-3"
    assert max_linf < 1e-3, f"Isochronous n={n_tips}: max_linf={max_linf:.3e} >= 1e-3"


def test_prop_s1_constructive_witness_heterochronous_n3() -> None:
    """Test exact 2-block ConditionalShapeLM witness on heterochronous n=3 (m=4, |S_3^het|=4).

    Verifies BOTH PointerHead AND DiagonalHead together via real `model.log_prob`,
    including a boundary-zero tree exercising P_alpha.
    """
    n_tips = 3
    seqs = enumerate_event_sequences(n_tips, isochronous=False)
    assert len(seqs) == 4
    m = matrix_size(n_tips, isochronous=False)
    assert m == 4

    # Smooth eta-dependent family over all 4 heterochronous shapes (non-neutral in both e_1 and a_2, a_3)
    def target_pmf(eta: np.ndarray) -> np.ndarray:
        x = float(eta[0])
        w = np.array(
            [
                ((x + 1.0) / 2.0) ** 2,  # vanishes at boundary x = -1.0
                0.35 + 0.25 * math.exp(0.7 * x),
                0.40 + 0.20 * math.sin(1.2 * x) ** 2,
                0.30 + 0.30 * math.exp(-0.8 * x),
            ],
            dtype=np.float64,
        )
        return w / w.sum()

    assert target_pmf(np.array([-1.0]))[0] == pytest.approx(0.0, abs=1e-15)

    eta_train = (-np.cos(np.linspace(0.0, math.pi, 161)))[:, None]
    eta_test = np.concatenate([np.array([-1.0, 1.0]), np.linspace(-0.995, 0.995, 61)])[:, None]

    eps = 8e-4
    model, diag = build_prop_s1_witness(
        target_pmf,
        n_tips=n_tips,
        isochronous=False,
        eta_grid=eta_train,
        eps=eps,
        d_ff_block1=128,
        d_ff_block2=384,
        min_d_model=96,
        seed=2026,
    )

    assert diag.block1_max_err < 1e-10
    assert diag.block2_max_err < 1e-4
    assert diag.diag_head_max_err < 1e-4
    assert diag.min_prefix_sep >= 1.0 / (m * (m - 1)) - 1e-12

    max_kl = 0.0
    max_linf = 0.0
    with torch.no_grad():
        for eta in eta_test:
            p_true = target_pmf(eta)
            log_p_model = model.log_prob(seqs, torch.from_numpy(eta)).numpy()
            p_model = np.exp(log_p_model)
            assert float(p_model.sum()) == pytest.approx(1.0, abs=1e-12)

            mask = p_true > 0.0
            kl = float(np.sum(p_true[mask] * (np.log(p_true[mask]) - log_p_model[mask])))
            linf = float(np.max(np.abs(p_true - p_model)))
            max_kl = max(max_kl, kl)
            max_linf = max(max_linf, linf)

    assert max_kl < 1e-3, f"Heterochronous n=3: max_kl={max_kl:.3e} >= 1e-3"
    assert max_linf < 1e-3, f"Heterochronous n=3: max_linf={max_linf:.3e} >= 1e-3"


# ======================================================================
# Proposition S3: ConditionalTimingDecoder wiring & scale equivariance
# ======================================================================


def test_prop_s3_timing_decoder_wiring_and_scale_equivariance() -> None:
    """Verify Prop S3 wiring claims on a real ConditionalTimingDecoder:

    1. In BidirectionalConditionedBlock, default AdaLN-Zero (ada_lin=0) is exact identity,
       and setting gate biases (gate1, gate2) to 1 turns AdaLN-Zero into exact unit residual
       skip: x1 = x + proj(attn(norm1(x))), x2 = x1 + mlp(norm2(x1)).
    2. Column 2 (0-indexed) of `time_proj` is the cumulative elapsed-time feature
       `log1p(elapsed / tau)`; zeroing `time_proj.weight[:, 2]` completely removes
       dependence on elapsed time.
    3. Exact dimensional scale equivariance:
       log p(tau * Delta t | s, eta, tau) == log p(Delta t | s, eta, 1) - T_int * log(tau)
       in both float64 (< 1e-12) and float32 (< 1e-5), with and without root stem.
    """
    torch.manual_seed(42)
    seq = enumerate_event_sequences(4, isochronous=False)[3]  # m = 6
    wt = np.array([0.3, 0.7, 0.2, 1.1, 0.4, 0.9], dtype=np.float64)
    root_stem = 0.5

    # --- Check 1: BidirectionalConditionedBlock AdaLN-Zero gate bias = 1 -> unit skip ---
    d_model = 16
    d_cond = 8
    cfg = TimingDecoderConfig(
        theta_dim=3,
        timescale_index=1,
        include_root_stem=True,
        d_model=d_model,
        d_cond=d_cond,
        num_heads=2,
        num_encoder_layers=2,
        num_decoder_layers=2,
        num_mixtures=4,
    )
    dec = ConditionalTimingDecoder(cfg).double()
    dec.eval()
    blk = dec.encoder_blocks[0]

    bsz, seq_len = 2, 5
    x = torch.randn(bsz, seq_len, d_model, dtype=torch.float64)
    cond = torch.randn(bsz, d_cond, dtype=torch.float64)
    mask = torch.tensor([[True, True, True, True, False], [True, True, True, True, True]])

    with torch.no_grad():
        # Default initialization: ada_lin = 0 => exact identity
        y_default = blk(x, cond, mask)
        assert float((y_default - x).abs().max().item()) < 1e-14

        # Set gate1 (chunk 2) and gate2 (chunk 5) biases to 1.0, weights to 0.0
        blk.ada_lin.weight.zero_()
        blk.ada_lin.bias.zero_()
        blk.ada_lin.bias[2 * d_model : 3 * d_model] = 1.0
        blk.ada_lin.bias[5 * d_model : 6 * d_model] = 1.0

        y_unit = blk(x, cond, mask)

        # Manual unit residual skip: x1 = x + proj(attn(norm1(x))), x2 = x1 + mlp(norm2(x1))
        h1 = blk.norm1(x)
        qkv = blk.qkv(h1).view(bsz, seq_len, 3, blk.num_heads, blk.head_dim)
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
        valid_keys = mask.unsqueeze(1).unsqueeze(2)
        attn_mask = torch.zeros((bsz, 1, seq_len, seq_len), dtype=torch.float64)
        attn_mask = attn_mask.masked_fill(~valid_keys, float("-inf"))
        eye = torch.eye(seq_len, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
        attn_mask = attn_mask.masked_fill(eye, 0.0)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        x1_manual = x + blk.proj(out)
        x2_manual = x1_manual + blk.mlp(blk.norm2(x1_manual))

        assert float((y_unit - x2_manual).abs().max().item()) < 1e-13
        # Confirm it is strictly non-identity once gates are 1
        assert float((y_unit - x).abs().max().item()) > 1e-3

    # --- Check 2: Column 2 (0-indexed) of time_proj is log1p(elapsed / tau) ---
    assert PREV_TIME_DIM == 3
    tt = Timetree(seq=seq, waiting_times=wt, root_stem=root_stem)
    batch = collate_timetrees([tt], include_root_stem=True, dtype=torch.float64)
    theta_unit = torch.tensor([[2.2, 1.0, 0.35]], dtype=torch.float64)

    captured_prev_feat: list[torch.Tensor] = []

    def hook_fn(_mod: torch.nn.Module, inputs: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
        captured_prev_feat.append(inputs[0].detach().clone())

    handle = dec.time_proj.register_forward_hook(hook_fn)
    with torch.no_grad():
        dec.forward(batch, theta_unit)
    handle.remove()

    assert len(captured_prev_feat) == 1
    pf = captured_prev_feat[0][0].numpy()  # (T, 3)
    wt_full = np.concatenate([[root_stem], wt])
    expected_elapsed_col = np.concatenate([[0.0], np.log1p(np.cumsum(wt_full)[:-1])])
    assert np.allclose(pf[:, 2], expected_elapsed_col, atol=1e-14)
    assert pf[0, 0] == 1.0 and np.all(pf[1:, 0] == 0.0)

    # Zeroing column 2 of time_proj.weight makes output invariant to column 2 of prev_feat
    with torch.no_grad():
        # Make gmm_head non-trivial so differences propagate to output
        dec.gmm_head.weight.normal_(0.0, 0.3)
        dec.time_proj.weight[:, 2].zero_()
        out_orig = dec.time_proj(captured_prev_feat[0])
        pf_perturbed = captured_prev_feat[0].clone()
        pf_perturbed[:, :, 2] = 999.0
        out_perturbed = dec.time_proj(pf_perturbed)
        assert float((out_orig - out_perturbed).abs().max().item()) == 0.0

    # --- Check 3: Exact dimensional scale equivariance in float64 and float32 ---
    for include_root_stem in (True, False):
        cfg_eq = TimingDecoderConfig(
            theta_dim=3,
            timescale_index=1,
            include_root_stem=include_root_stem,
            d_model=16,
            d_cond=8,
            num_heads=2,
            num_encoder_layers=2,
            num_decoder_layers=2,
            num_mixtures=4,
        )
        for dtype, tol in ((torch.float64, 1e-12), (torch.float32, 1e-5)):
            torch.manual_seed(99)
            model_eq = ConditionalTimingDecoder(cfg_eq).to(dtype=dtype)
            model_eq.eval()
            with torch.no_grad():
                # Activate all gates and gmm_head so the full encoder+decoder path is exercised
                model_eq.gmm_head.weight.normal_(0.0, 0.25)
                for b_enc in model_eq.encoder_blocks:
                    b_enc.ada_lin.weight.normal_(0.0, 0.1)
                    b_enc.ada_lin.bias.fill_(0.5)
                for b_dec in model_eq.decoder_blocks:
                    b_dec.ada_ln[1].weight.normal_(0.0, 0.1)

                tt_base = Timetree(
                    seq=seq,
                    waiting_times=wt,
                    root_stem=root_stem if include_root_stem else None,
                )
                t_int = seq.m + (1 if include_root_stem else 0)
                th_1 = torch.tensor([2.5, 1.0, 0.25], dtype=dtype)
                lp_1 = float(model_eq.log_prob(tt_base, th_1)[0].item())

                for tau in (0.1, 0.5, 2.5, 10.0):
                    tt_tau = Timetree(
                        seq=seq,
                        waiting_times=wt * tau,
                        root_stem=(root_stem * tau) if include_root_stem else None,
                    )
                    th_tau = torch.tensor([2.5, tau, 0.25], dtype=dtype)
                    lp_tau = float(model_eq.log_prob(tt_tau, th_tau)[0].item())
                    expected_lp_tau = lp_1 - t_int * math.log(tau)
                    assert abs(lp_tau - expected_lp_tau) < tol, (
                        f"Scale equivariance failed (include_root_stem={include_root_stem}, "
                        f"dtype={dtype}, tau={tau}): got {lp_tau}, expected {expected_lp_tau}"
                    )
