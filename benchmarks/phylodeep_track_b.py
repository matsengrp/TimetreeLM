"""Track B: Shape-First full-timetree TimetreeLM vs. PhyloDeep & BEAST2 (n in [200, 500]).

Extends Track A's ranked-shape ConditionalShapeLM with the causal
ConditionalTimingDecoder (Eq. 9 of sbi_direction.tex) and benchmarks head-to-head
against PhyloDeep (CNN-CBLV, FFNN-SS) and BEAST2 across:
  B0. Analytical BD density parity on Fig_3's 100 BD trees (n in [200, 500]),
      verifying Table 1's +log(n!) labeled-vs-unlabeled offset at full scale.
  B1. Published Fig_3 300-tree benchmark: 3-way model selection AND ALL parameters
      including absolute timescales (R_0, infectious_period, incubation_period,
      inc_ratio, X_SS, f_SS), compared directly to Track A, CNN-CBLV, FFNN-SS, BEAST2.
  B2. Multi-tree pooling (K in {1, 5, 20}) on the exact same 1,200 replicate trees
      as Track A, comparing exact joint timetree log-likelihood pooling against
      PhyloDeep averaged point estimates across all parameters including timescales.
  B3. Nested Shape-vs-Timing Fisher information decomposition I_total = I_shape + I_timing
      across BD, BDEI, and BDSS parameters.

Usage:
    .venv/bin/python -m benchmarks.phylodeep_track_b
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
from scipy.stats import qmc

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks.phylodeep_bridge import (
    load_fig3_benchmark,
    load_supp_table5_model_selection,
    run_live_phylodeep_batch,
)
from benchmarks.phylodeep_track_a import (
    confusion_and_accuracy,
    load_pickle_compat,
    regression_metrics,
)
from benchmarks.viral_adaptive_inference import (
    DEFAULT_STAGE_COUNTS,
    NeuralViralGroupEvaluator,
    refine_viral_group_posterior,
)
from timetreelm.conditional import EnsembleConditionalShapeLM
from timetreelm.phylodynamics import (
    PHYLODEEP_FRACTION_SS_BOUNDS,
    PHYLODEEP_INCUBATION_RATIO_BOUNDS,
    PHYLODEEP_INFECTIOUS_PERIOD_BOUNDS,
    PHYLODEEP_LARGE_TIPS,
    PHYLODEEP_R0_BOUNDS,
    PHYLODEEP_SAMPLING_PROBA_BOUNDS,
    PHYLODEEP_X_TRANSMISSION_BOUNDS,
    bd_labeled_timetree_log_density,
    bd_unlabeled_timetree_log_density,
    simulate_bd,
    simulate_bdei,
    simulate_bdss,
)
from timetreelm.sbi import load_conditional_checkpoint
from timetreelm.timetree import (
    Timetree,
    collate_timetrees,
    newick_to_timetree,
    prepare_timetree_example,
    simulated_to_timetree,
)
from timetreelm.timetree_model import (
    ConditionalTimingDecoder,
    EnsembleTimingDecoder,
    TimetreeLM,
    TimingDecoderConfig,
    load_timing_checkpoint,
    nested_fisher_decomposition,
    save_timing_checkpoint,
    train_timing_decoder,
)
from timetreelm.tokenizer import collate_events, prepare_event_example
from timetreelm.training import TrainConfig, resolve_device

MODEL_NAMES = ("BD", "BDEI", "BDSS")

# Full timetree parameter specs: index 1 is ALWAYS infectious_period (timescale_index = 1),
# last index is ALWAYS known sampling_proba.
TIMETREE_SPECS: dict[str, dict[str, Any]] = {
    "BD": {
        "theta_dim": 3,
        "timescale_index": 1,
        "shape_param_indices": (0, 2),
        "dimless_free_indices": (0,),
        "dimless_free_bounds": (PHYLODEEP_R0_BOUNDS,),
        "dimless_names": ("R_0",),
        "all_free_names": ("R_0", "infectious_period"),
        "dimless_qmc": 64,
        "tau_grid": 16,
    },
    "BDEI": {
        "theta_dim": 4,
        "timescale_index": 1,
        "shape_param_indices": (0, 2, 3),
        "dimless_free_indices": (0, 2),
        "dimless_free_bounds": (PHYLODEEP_R0_BOUNDS, PHYLODEEP_INCUBATION_RATIO_BOUNDS),
        "dimless_names": ("R_0", "inc_ratio"),
        "all_free_names": ("R_0", "infectious_period", "inc_ratio"),
        "dimless_qmc": 256,
        "tau_grid": 16,
    },
    "BDSS": {
        "theta_dim": 5,
        "timescale_index": 1,
        "shape_param_indices": (0, 2, 3, 4),
        "dimless_free_indices": (0, 2, 3),
        "dimless_free_bounds": (
            PHYLODEEP_R0_BOUNDS,
            PHYLODEEP_X_TRANSMISSION_BOUNDS,
            PHYLODEEP_FRACTION_SS_BOUNDS,
        ),
        "dimless_names": ("R_0", "x_transmission", "fraction_ss"),
        "all_free_names": ("R_0", "infectious_period", "x_transmission", "fraction_ss"),
        "dimless_qmc": 512,
        "tau_grid": 16,
    },
}


# ======================================================================
# Parallel timetree simulation (unit timescale tau=1.0 -> exact equivariance!)
# ======================================================================


def _sim_timetree_chunk(
    args: tuple[str, int, int, int, int],
) -> tuple[list[Timetree], np.ndarray]:
    model_name, count, seed, min_tips, max_tips = args
    rng = np.random.default_rng(seed)
    tts: list[Timetree] = []
    thetas: list[list[float]] = []

    while len(tts) < count:
        n_tips = int(rng.integers(min_tips, max_tips + 1))
        r0 = float(rng.uniform(*PHYLODEEP_R0_BOUNDS))
        # Exact dimensional equivariance in ConditionalTimingDecoder means tau=1.0
        # generalizes identically to all infectious_period > 0.
        inf_p = 1.0
        p = float(rng.uniform(*PHYLODEEP_SAMPLING_PROBA_BOUNDS))
        try:
            if model_name == "BD":
                sim = simulate_bd(r0, inf_p, p, n_tips, rng=rng)
                th = [r0, inf_p, p]
            elif model_name == "BDEI":
                inc_r = float(rng.uniform(*PHYLODEEP_INCUBATION_RATIO_BOUNDS))
                sim = simulate_bdei(r0, inf_p, inc_r, p, n_tips, rng=rng)
                th = [r0, inf_p, inc_r, p]
            elif model_name == "BDSS":
                x_ss = float(rng.uniform(*PHYLODEEP_X_TRANSMISSION_BOUNDS))
                f_ss = float(rng.uniform(*PHYLODEEP_FRACTION_SS_BOUNDS))
                sim = simulate_bdss(r0, inf_p, x_ss, f_ss, p, n_tips, rng=rng)
                th = [r0, inf_p, x_ss, f_ss, p]
            else:
                raise ValueError(f"Unknown model {model_name}")
        except RuntimeError:
            continue
        tts.append(simulated_to_timetree(sim, include_root_stem=True))
        thetas.append(th)

    return tts, np.asarray(thetas, dtype=np.float32)


def simulate_timetree_split(
    model_name: str,
    n_train: int,
    n_val: int,
    *,
    seed: int,
    n_workers: int,
) -> dict[str, Any]:
    total = n_train + n_val
    min_tips, max_tips = PHYLODEEP_LARGE_TIPS
    chunks = [total // n_workers] * n_workers
    for i in range(total % n_workers):
        chunks[i] += 1
    tasks = [
        (model_name, c, seed + 1009 * idx, min_tips, max_tips)
        for idx, c in enumerate(chunks)
        if c > 0
    ]
    all_tts: list[Timetree] = []
    all_th: list[np.ndarray] = []
    if n_workers <= 1:
        for t in tasks:
            tts, th = _sim_timetree_chunk(t)
            all_tts.extend(tts)
            all_th.append(th)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for tts, th in pool.map(_sim_timetree_chunk, tasks):
                all_tts.extend(tts)
                all_th.append(th)
    th_arr = np.concatenate(all_th, axis=0)
    return {
        "train_tts": all_tts[:n_train],
        "train_thetas": th_arr[:n_train],
        "val_tts": all_tts[n_train:],
        "val_thetas": th_arr[n_train:],
    }


def verify_timetree_cache_matches_track_a(
    timetree_datasets: dict[str, Any],
    track_a_datasets: dict[str, Any],
    models: tuple[str, ...] = MODEL_NAMES,
) -> dict[str, dict[str, int]]:
    """Assert bit-for-bit equality of (tt.seq, theta[shape_param_indices]) vs Track A cache."""
    verified: dict[str, dict[str, int]] = {}
    for m in models:
        if m not in timetree_datasets:
            raise AssertionError(f"Model {m} missing from timetree dataset cache")
        if m not in track_a_datasets:
            raise AssertionError(f"Model {m} missing from Track A dataset cache")
        spec = TIMETREE_SPECS[m]
        shape_idx = list(spec["shape_param_indices"])
        tau_idx = int(spec["timescale_index"])
        tt_ds = timetree_datasets[m]
        ta_ds = track_a_datasets[m]

        split_counts: dict[str, int] = {}
        for split in ("train", "val"):
            tts = tt_ds[f"{split}_tts"]
            tt_th = np.asarray(tt_ds[f"{split}_thetas"], dtype=np.float32)
            if f"{split}_seqs" in ta_ds:
                ta_seqs = ta_ds[f"{split}_seqs"]
            else:
                ta_seqs = [tt.seq for tt in ta_ds[f"{split}_tts"]]
            ta_th = np.asarray(ta_ds[f"{split}_thetas"], dtype=np.float32)
            if ta_th.shape[1] == len(shape_idx) + 1:
                ta_th = ta_th[:, shape_idx]

            if len(tts) != len(ta_seqs):
                raise AssertionError(
                    f"[{m} {split}] length mismatch: {len(tts)} timetrees vs {len(ta_seqs)} Track A seqs"
                )
            if not np.all(tt_th[:, tau_idx] == 1.0):
                raise AssertionError(
                    f"[{m} {split}] expected unit timescale 1.0 at index {tau_idx}"
                )
            tt_shape_th = tt_th[:, shape_idx]
            if not np.array_equal(tt_shape_th, ta_th):
                diff_rows = np.where(np.any(tt_shape_th != ta_th, axis=1))[0]
                first = int(diff_rows[0]) if len(diff_rows) > 0 else -1
                raise AssertionError(
                    f"[{m} {split}] theta mismatch on {len(diff_rows)}/{len(tts)} rows "
                    f"(first idx={first}: timetree={tt_shape_th[first]} vs track_a={ta_th[first]})"
                )
            for i, (tt, seq) in enumerate(zip(tts, ta_seqs, strict=True)):
                if tt.seq != seq:
                    raise AssertionError(
                        f"[{m} {split}] EventSequence mismatch at idx={i}"
                    )
            split_counts[f"n_{split}"] = len(tts)
        verified[m] = split_counts
    return verified


def _timing_ckpt_paths(ckpt_dir: Path, model_name: str, n_ensemble: int) -> list[Path]:
    if n_ensemble == 1:
        return [ckpt_dir / f"{model_name}_timing.pt"]
    return [ckpt_dir / f"{model_name}_timing_ens{k}.pt" for k in range(n_ensemble)]


def _load_shape_model_or_ensemble(
    track_a_dir: Path,
    model_name: str,
    n_ensemble: int,
    device: torch.device,
):
    ckpt_dir = track_a_dir / "checkpoints"
    if n_ensemble == 1:
        p = ckpt_dir / f"{model_name}_shape.pt"
        if not p.exists():
            raise FileNotFoundError(
                f"Track A shape checkpoint missing at {p}; run Track A first."
            )
        m, _ = load_conditional_checkpoint(p, device=device)
        return m.eval()
    members = []
    for k in range(n_ensemble):
        p = ckpt_dir / f"{model_name}_shape_ens{k}.pt"
        if not p.exists():
            raise FileNotFoundError(
                f"Track A shape ensemble checkpoint missing at {p}; run Track A with --n-ensemble {n_ensemble}."
            )
        m, _ = load_conditional_checkpoint(p, device=device)
        members.append(m.eval())
    return EnsembleConditionalShapeLM(members).eval()


def get_or_train_timetree_models(
    out_dir: Path,
    track_a_dir: Path,
    *,
    n_train: int,
    n_val: int,
    epochs: int,
    batch_size: int,
    d_model: int,
    enc_layers: int = 2,
    dec_layers: int = 2,
    n_ensemble: int = 1,
    train_timing_only: bool = False,
    only_models: tuple[str, ...] | None = None,
    shared_data_cache: Path | None = None,
    data_seed: int | None = None,
    data_model_stride: int = 100_000,
    verify_track_a_cache: Path | None = None,
    prepare_data_only: bool = False,
    n_workers: int,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, TimetreeLM], dict[str, Any]]:
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    eff_data_seed = seed if data_seed is None else data_seed
    data_cache = (
        Path(shared_data_cache)
        if shared_data_cache is not None
        else out_dir / f"timetree_data_{n_train}_{n_val}_s{eff_data_seed}.pkl"
    )
    target_models = MODEL_NAMES if only_models is None else tuple(only_models)

    need_train = [
        m
        for m in target_models
        if any(not p.exists() for p in _timing_ckpt_paths(ckpt_dir, m, n_ensemble))
    ]
    datasets: dict[str, Any] = {}
    if prepare_data_only or need_train:
        if data_cache.exists():
            print(f"[Data] Loading cached timetree training sets from {data_cache}")
            datasets = load_pickle_compat(data_cache)
        else:
            t0 = time.perf_counter()
            print(
                f"[Data] Simulating {n_train} train + {n_val} val timetrees/model "
                f"(n in [200, 500], data_seed={eff_data_seed}, stride={data_model_stride}) "
                f"with {n_workers} workers..."
            )
            for idx, m in enumerate(MODEL_NAMES):
                tm = time.perf_counter()
                datasets[m] = simulate_timetree_split(
                    m,
                    n_train,
                    n_val,
                    seed=eff_data_seed + data_model_stride * idx,
                    n_workers=n_workers,
                )
                print(
                    f"  {m:4s}: simulated {n_train + n_val} timetrees in {time.perf_counter() - tm:.1f}s"
                )
            data_cache.parent.mkdir(parents=True, exist_ok=True)
            with open(data_cache, "wb") as f:
                pickle.dump(datasets, f)
            print(
                f"[Data] Cached to {data_cache} (total {time.perf_counter() - t0:.1f}s)"
            )
        if verify_track_a_cache is not None:
            print(
                f"[Data] Verifying bit-for-bit parity against Track A cache {verify_track_a_cache}..."
            )
            track_a_datasets = load_pickle_compat(verify_track_a_cache)
            counts = verify_timetree_cache_matches_track_a(
                datasets, track_a_datasets, models=MODEL_NAMES
            )
            print(f"[Data] Bit-for-bit Track A parity PASSED: {counts}")

    if prepare_data_only:
        return {}, {}

    joint_models: dict[str, TimetreeLM] = {}
    train_meta: dict[str, Any] = {}

    for idx, m in enumerate(MODEL_NAMES):
        if m not in target_models:
            continue
        spec = TIMETREE_SPECS[m]
        shape_model = (
            None
            if (train_timing_only or only_models is not None)
            else _load_shape_model_or_ensemble(
                track_a_dir, m, n_ensemble, device=device
            )
        )

        timing_paths = _timing_ckpt_paths(ckpt_dir, m, n_ensemble)
        t_members: list[ConditionalTimingDecoder] = []
        t_metas: list[dict[str, Any]] = []
        for ens_idx, timing_ckpt in enumerate(timing_paths):
            if timing_ckpt.exists():
                print(f"[Model] Loading existing timing checkpoint {timing_ckpt}")
                timing_model, extra = load_timing_checkpoint(timing_ckpt, device=device)
            else:
                tcfg_model = TimingDecoderConfig(
                    theta_dim=spec["theta_dim"],
                    timescale_index=spec["timescale_index"],
                    include_root_stem=True,
                    d_model=d_model,
                    d_cond=d_model,
                    num_heads=4,
                    num_encoder_layers=enc_layers,
                    num_decoder_layers=dec_layers,
                    num_mixtures=8,
                    dropout=0.05,
                )
                timing_model = ConditionalTimingDecoder(tcfg_model)
                print(
                    f"[Train Timing] {m:4s} [ens {ens_idx + 1}/{n_ensemble}] "
                    f"(theta_dim={spec['theta_dim']}, "
                    f"params={timing_model.num_parameters():,}, epochs={epochs}, batch={batch_size})..."
                )
                tcfg = TrainConfig(
                    epochs=epochs,
                    batch_size=batch_size,
                    lr=2e-3,
                    weight_decay=1e-4,
                    grad_clip=1.0,
                    scheduler="cosine",
                    restore_best=True,
                    seed=seed + 1000 * ens_idx + idx,
                    device=str(device),
                    amp=True,
                    bucket_by_length=True,
                )
                ds = datasets[m]
                res = train_timing_decoder(
                    timing_model,
                    ds["train_tts"],
                    ds["train_thetas"],
                    val_timetrees=ds["val_tts"],
                    val_thetas=ds["val_thetas"],
                    config=tcfg,
                    loss_mode="per_event",
                )
                extra = {
                    "n_train": n_train,
                    "n_val": n_val,
                    "epochs": epochs,
                    "ens_idx": ens_idx,
                    "best_val_nll": res.best_val_nll,
                    "final_train_nll": res.train_nll_history[-1],
                    "elapsed_seconds": res.elapsed_seconds,
                    "train_nll_history": res.train_nll_history,
                    "val_nll_history": res.val_nll_history,
                }
                save_timing_checkpoint(timing_ckpt, timing_model, extra=extra)
                print(
                    f"  {m:4s} [ens {ens_idx + 1}/{n_ensemble}] timing done in {res.elapsed_seconds:.1f}s | "
                    f"train NLL={res.train_nll_history[-1]:.2f} | best val NLL={res.best_val_nll:.2f}"
                )
            t_members.append(timing_model.eval())
            t_metas.append(extra)

        timing_combined = (
            t_members[0] if n_ensemble == 1 else EnsembleTimingDecoder(t_members).eval()
        )
        if shape_model is not None:
            joint_models[m] = TimetreeLM(
                shape_model,
                timing_combined,
                shape_param_indices=spec["shape_param_indices"],
            )
        train_meta[m] = (
            t_metas[0]
            if n_ensemble == 1
            else {
                "n_ensemble": n_ensemble,
                "members": t_metas,
                "mean_best_val_nll": float(
                    np.mean([mm["best_val_nll"] for mm in t_metas])
                ),
            }
        )

    return joint_models, train_meta


# ======================================================================
# Fast Factored Sobol (dimless) x Gauss-Legendre (infectious_period) Inference
# ======================================================================


def build_factored_grid(
    model_name: str,
    *,
    seed: int = 0,
    tau_grid_override: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (dimless_pts (S_d, d_dimless), tau_nodes (G,), log_weights (S_d * G,), full_free_pts (S_d * G, d_free)).

    Integrates uniformly over the exact PhyloDeep prior box:
    - dimless free params via scrambled Sobol sequence (equal weights 1/S_d)
    - infectious_period tau in [1, 10] via Gauss-Legendre quadrature (normalized weights sum to 1).
    """
    spec = TIMETREE_SPECS[model_name]
    s_d = int(spec["dimless_qmc"])
    g_tau = int(spec["tau_grid"] if tau_grid_override is None else tau_grid_override)
    bounds = spec["dimless_free_bounds"]
    d_dimless = len(bounds)

    sampler = qmc.Sobol(d=d_dimless, scramble=True, seed=seed)
    m_pow = int(np.ceil(np.log2(max(2, s_d))))
    unit = sampler.random_base2(m=m_pow)[:s_d]
    low = np.array([b[0] for b in bounds], dtype=np.float64)
    high = np.array([b[1] for b in bounds], dtype=np.float64)
    dimless_pts = qmc.scale(unit, low, high)  # (S_d, d_dimless)

    gl_x, gl_w = np.polynomial.legendre.leggauss(g_tau)
    t_lo, t_hi = PHYLODEEP_INFECTIOUS_PERIOD_BOUNDS
    tau_nodes = 0.5 * (t_hi - t_lo) * gl_x + 0.5 * (t_hi + t_lo)  # (G,)
    tau_weights = 0.5 * gl_w  # sums to 1.0 on [t_lo, t_hi] under Uniform(t_lo, t_hi)

    # Cartesian product order: (s_idx, g_idx) -> index s_idx * G + g_idx.
    # Full free parameter ordering matches TIMETREE_SPECS[model_name]["all_free_names"]:
    # [R_0, infectious_period, (other dimless...)].
    n_joint = s_d * g_tau
    full_free = np.empty((n_joint, 1 + d_dimless), dtype=np.float64)
    full_free[:, 0] = np.repeat(dimless_pts[:, 0], g_tau)  # R_0
    full_free[:, 1] = np.tile(tau_nodes, s_d)  # infectious_period
    if d_dimless > 1:
        full_free[:, 2:] = np.repeat(dimless_pts[:, 1:], g_tau, axis=0)

    joint_weights = np.tile(tau_weights, s_d) / float(s_d)
    log_weights = np.log(joint_weights)
    return dimless_pts, tau_nodes, log_weights, full_free


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cdf = np.cumsum(w)
    cdf /= cdf[-1]
    return float(np.interp(q, cdf, v))


def summarize_weighted_posterior(
    pts: np.ndarray,
    log_liks: np.ndarray,
    log_prior_weights: np.ndarray,
) -> dict[str, Any]:
    log_w = log_liks + log_prior_weights
    max_lw = float(np.max(log_w))
    w_unnorm = np.exp(log_w - max_lw)
    sum_w = float(np.sum(w_unnorm))
    log_evidence = max_lw + math.log(sum_w)
    w = w_unnorm / sum_w

    mean = (w[:, None] * pts).sum(axis=0)
    d = pts.shape[1]
    ci_05 = np.array([_weighted_quantile(pts[:, j], w, 0.05) for j in range(d)])
    ci_95 = np.array([_weighted_quantile(pts[:, j], w, 0.95) for j in range(d)])
    return {
        "log_evidence": log_evidence,
        "mean": mean,
        "ci_05": ci_05,
        "ci_95": ci_95,
        "weights": w,
    }


@torch.no_grad()
def evaluate_factored_timetree_ll(
    joint_model: TimetreeLM,
    model_name: str,
    timetrees: list[Timetree],
    sampling_probas: np.ndarray,
    *,
    seed: int = 0,
    shape_batch_size: int = 64,
    timing_batch_size: int = 128,
    tau_grid_override: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate (K, S_d*G) joint log-likelihoods using factored shape x timing evaluation.

    Shape model runs ONLY S_d times per tree (independent of infectious_period), then
    broadcasts across all G Gauss-Legendre timescale nodes; timing decoder runs across
    all S_d * G points (fast, no L x L tensor).

    Returns:
        (full_free_pts (S_j, d_free), log_weights (S_j,), shape_ll (K, S_j), timing_ll (K, S_j))
    """
    spec = TIMETREE_SPECS[model_name]
    dimless_pts, tau_nodes, log_weights, full_free = build_factored_grid(
        model_name, seed=seed, tau_grid_override=tau_grid_override
    )
    s_d = dimless_pts.shape[0]
    g_tau = tau_nodes.shape[0]
    s_joint = s_d * g_tau
    k_trees = len(timetrees)

    shape_m = joint_model.shape_model
    time_m = joint_model.timing_model
    dev = time_m.current_device()
    dtype = time_m.current_dtype()
    shape_m.eval()
    time_m.eval()
    use_amp = dev.type == "cuda"
    ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if use_amp
        else contextlib.nullcontext()
    )

    shape_ll_dimless = np.empty((k_trees, s_d), dtype=np.float64)
    timing_ll_joint = np.empty((k_trees, s_joint), dtype=np.float64)

    for k_idx, tt in enumerate(timetrees):
        p_val = float(sampling_probas[k_idx])

        # 1. Shape log-likelihood on S_d dimensionless points.
        s_ex = prepare_event_example(tt.seq, depth_norm=shape_m.config.depth_norm)
        th_shape = np.empty((s_d, shape_m.config.theta_dim), dtype=np.float64)
        th_shape[:, :-1] = dimless_pts
        th_shape[:, -1] = p_val
        for start in range(0, s_d, shape_batch_size):
            end = min(start + shape_batch_size, s_d)
            chunk = end - start
            s_batch = collate_events([s_ex] * chunk, dtype=dtype).to(dev)
            th_t = torch.tensor(th_shape[start:end], device=dev, dtype=dtype)
            with ctx:
                lp = shape_m(s_batch, th_t).float()
            shape_ll_dimless[k_idx, start:end] = lp.cpu().numpy()

        # 2. Timing log-likelihood on S_d * G joint points.
        t_ex = prepare_timetree_example(
            tt,
            include_root_stem=time_m.config.include_root_stem,
            depth_norm=time_m.config.depth_norm,
        )
        th_full = np.empty((s_joint, spec["theta_dim"]), dtype=np.float64)
        th_full[:, :-1] = full_free
        th_full[:, -1] = p_val
        for start in range(0, s_joint, timing_batch_size):
            end = min(start + timing_batch_size, s_joint)
            chunk = end - start
            t_batch = collate_timetrees([t_ex] * chunk, dtype=dtype).to(dev)
            th_t = torch.tensor(th_full[start:end], device=dev, dtype=dtype)
            with ctx:
                lp = time_m(t_batch, th_t).float()
            timing_ll_joint[k_idx, start:end] = lp.cpu().numpy()

    shape_ll_joint = np.repeat(shape_ll_dimless, g_tau, axis=1)
    return full_free, log_weights, shape_ll_joint, timing_ll_joint


# ======================================================================
# Experiment B0: Analytical BD Density Parity on Fig_3 (n in [200, 500])
# ======================================================================


def run_experiment_b0_bd_parity(
    bd_joint: TimetreeLM,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    print(
        "\n=== Experiment B0: Large-Tree Analytical BD Density Parity (Fig_3, n in [200, 500]) ==="
    )
    fig3 = load_fig3_benchmark()
    tgt = fig3["BD"]["target"]
    tts = [
        newick_to_timetree(nwk, include_root_stem=True) for nwk in fig3["BD"]["newicks"]
    ]

    exact_unlab = np.zeros(len(tts), dtype=np.float64)
    exact_lab_plus_fac = np.zeros(len(tts), dtype=np.float64)
    surr_total = np.zeros(len(tts), dtype=np.float64)
    surr_shape = np.zeros(len(tts), dtype=np.float64)
    surr_timing = np.zeros(len(tts), dtype=np.float64)
    n_events = np.zeros(len(tts), dtype=np.float64)

    with torch.no_grad():
        for i, tt in enumerate(tts):
            r0 = float(tgt["R_nought"].iloc[i])
            inf_p = float(tgt["infectious_period"].iloc[i])
            p = float(tgt["sampling_proba"].iloc[i])
            gamma = 1.0 / inf_p
            lam = r0 * gamma
            ev_t = tt.event_times(from_origin=True)
            lp_u = bd_unlabeled_timetree_log_density(
                ev_t, tt.seq.events, lam=lam, gamma=gamma, sampling_proba=p
            )
            lp_l = bd_labeled_timetree_log_density(
                ev_t, tt.seq.events, lam=lam, gamma=gamma, sampling_proba=p
            )
            th = torch.tensor([r0, inf_p, p], dtype=torch.float32)
            lp_s = float(bd_joint.shape_log_prob(tt, th)[0].item())
            lp_t = float(bd_joint.timing_log_prob(tt, th)[0].item())

            exact_unlab[i] = lp_u
            exact_lab_plus_fac[i] = lp_l + math.lgamma(tt.n_tips + 1)
            surr_shape[i] = lp_s
            surr_timing[i] = lp_t
            surr_total[i] = lp_s + lp_t
            n_events[i] = float(2 * tt.n_tips - 1)

    max_aut_err = float(np.max(np.abs(exact_unlab - exact_lab_plus_fac)))
    mean_exact_nll = float(-np.mean(exact_unlab))
    mean_surr_nll = float(-np.mean(surr_total))
    gap_nats_per_event = float(np.mean(np.abs(surr_total - exact_unlab) / n_events))
    signed_gap_per_event = float(np.mean((exact_unlab - surr_total) / n_events))
    corr = float(np.corrcoef(exact_unlab, surr_total)[0, 1])

    print(
        f"  Exact unlabeled BD NLL={mean_exact_nll:.2f} | "
        f"Shape-First NLE NLL={mean_surr_nll:.2f} "
        f"(shape={-surr_shape.mean():.2f}, timing={-surr_timing.mean():.2f})"
    )
    print(
        f"  Mean |gap|/event = {gap_nats_per_event:.4f} nats/event "
        f"(signed KL gap = {signed_gap_per_event:.4f} nats/event) | "
        f"Pearson r = {corr:.5f} | max |unlab - (lab+log n!)| = {max_aut_err:.2e}"
    )

    summary = {
        "n_trees": len(tts),
        "mean_n_events": float(n_events.mean()),
        "mean_exact_unlabeled_nll": mean_exact_nll,
        "mean_surrogate_nll": mean_surr_nll,
        "mean_shape_nll": float(-surr_shape.mean()),
        "mean_timing_nll": float(-surr_timing.mean()),
        "mean_abs_gap_nats_per_event": gap_nats_per_event,
        "mean_signed_kl_nats_per_event": signed_gap_per_event,
        "pearson_r": corr,
        "max_automorphism_offset_error": max_aut_err,
    }
    cache = {"exact_unlab": exact_unlab, "surr_total": surr_total, "n_events": n_events}
    return summary, cache


# ======================================================================
# Experiment B1: Published Fig_3 300-tree Full-Timetree Benchmark
# ======================================================================


def run_experiment_b1_fig3(
    joint_models: dict[str, TimetreeLM],
    track_a_summary_path: Path,
    *,
    use_adaptive_fp32: bool = True,
    tau_coarse: int = 24,
    tau_grid: int = 24,
) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n=== Experiment B1: Published Fig_3 300-tree Full-Timetree Benchmark ===")
    fig3 = load_fig3_benchmark()
    st5 = load_supp_table5_model_selection()
    track_a_res = (
        json.loads(track_a_summary_path.read_text())["A1_fig3"]
        if track_a_summary_path.exists()
        else None
    )

    all_tts: list[Timetree] = []
    all_sp: list[float] = []
    true_labels: list[str] = []
    for m in MODEL_NAMES:
        for nwk in fig3[m]["newicks"]:
            all_tts.append(newick_to_timetree(nwk, include_root_stem=True))
        all_sp.extend(fig3[m]["target"]["sampling_proba"].to_numpy().tolist())
        true_labels.extend([m] * 100)
    sp_arr = np.asarray(all_sp, dtype=np.float64)

    t0 = time.perf_counter()
    log_ev = np.zeros((300, 3), dtype=np.float64)
    posteriors: dict[str, dict[str, np.ndarray]] = {}
    for m_idx, m_name in enumerate(MODEL_NAMES):
        d_free = len(TIMETREE_SPECS[m_name]["all_free_names"])
        means = np.zeros((300, d_free), dtype=np.float64)
        ci05 = np.zeros((300, d_free), dtype=np.float64)
        ci95 = np.zeros((300, d_free), dtype=np.float64)
        # For BDEI, also compute exact posterior mean/CI of derived incubation_period = inc_ratio * inf_p!
        inc_p_mean = np.zeros(300, dtype=np.float64)
        inc_p_ci05 = np.zeros(300, dtype=np.float64)
        inc_p_ci95 = np.zeros(300, dtype=np.float64)
        if use_adaptive_fp32:
            stage_counts = DEFAULT_STAGE_COUNTS["single"][m_name]
            for i, tt in enumerate(all_tts):
                ev = NeuralViralGroupEvaluator(
                    joint_models[m_name],
                    [tt],
                    np.array([sp_arr[i]], dtype=np.float64),
                    amp=False,
                )
                s = refine_viral_group_posterior(
                    m_name,
                    ev.evaluate_adaptive_tau,
                    stage_counts=stage_counts,
                    stage_tau_schedule=((24, 12), (16, 12), (min(tau_coarse, 16), min(tau_grid, 16))),
                    seed=42 + 1000 * m_idx + i,
                )
                log_ev[i, m_idx] = s["log_evidence"]
                means[i] = s["mean"]
                ci05[i] = s["ci_05"]
                ci95[i] = s["ci_95"]
                if m_name == "BDEI":
                    inc_p_mean[i] = s["incubation_period"]["mean"]
                    inc_p_ci05[i] = s["incubation_period"]["ci_05"]
                    inc_p_ci95[i] = s["incubation_period"]["ci_95"]
        else:
            pts, log_w, s_ll, t_ll = evaluate_factored_timetree_ll(
                joint_models[m_name], m_name, all_tts, sp_arr, seed=42 + m_idx
            )
            tot_ll = s_ll + t_ll
            for i in range(300):
                s = summarize_weighted_posterior(pts, tot_ll[i], log_w)
                log_ev[i, m_idx] = s["log_evidence"]
                means[i] = s["mean"]
                ci05[i] = s["ci_05"]
                ci95[i] = s["ci_95"]
                if m_name == "BDEI":
                    inc_vals = pts[:, 1] * pts[:, 2]
                    w = s["weights"]
                    inc_p_mean[i] = float(np.sum(w * inc_vals))
                    inc_p_ci05[i] = _weighted_quantile(inc_vals, w, 0.05)
                    inc_p_ci95[i] = _weighted_quantile(inc_vals, w, 0.95)
        posteriors[m_name] = {
            "mean": means,
            "ci_05": ci05,
            "ci_95": ci95,
            "inc_p_mean": inc_p_mean,
            "inc_p_ci05": inc_p_ci05,
            "inc_p_ci95": inc_p_ci95,
        }
    dt = time.perf_counter() - t0

    pred_labels = [MODEL_NAMES[int(i)] for i in np.argmax(log_ev, axis=1)]
    full_ms = confusion_and_accuracy(true_labels, pred_labels)

    phylodeep_ms: dict[str, Any] = {}
    for method, df in st5.items():
        probs = df[["BDEI", "BD", "BDSS"]].to_numpy()
        p_lbl = [["BDEI", "BD", "BDSS"][int(i)] for i in probs.argmax(axis=1)]
        t_lbl = [str(x).strip() for x in df.iloc[:, 0].tolist()]
        phylodeep_ms[method] = confusion_and_accuracy(t_lbl, p_lbl)

    print(
        f"  [Model Selection, 300 trees, {dt:.1f}s] "
        f"Shape-First Timetree: {full_ms['accuracy'] * 100:.1f}% "
        f"(BD={full_ms['per_class_accuracy']['BD'] * 100:.0f}%, "
        f"BDEI={full_ms['per_class_accuracy']['BDEI'] * 100:.0f}%, "
        f"BDSS={full_ms['per_class_accuracy']['BDSS'] * 100:.0f}%)"
    )
    for method in ("CNN_CBLV", "FFNN_SS"):
        ms = phylodeep_ms[method]
        print(
            f"  [Published {method:8s} (full timetree)]: {ms['accuracy'] * 100:.1f}% "
            f"(BD={ms['per_class_accuracy']['BD'] * 100:.0f}%, "
            f"BDEI={ms['per_class_accuracy']['BDEI'] * 100:.0f}%, "
            f"BDSS={ms['per_class_accuracy']['BDSS'] * 100:.0f}%)"
        )

    slices = {"BD": slice(0, 100), "BDEI": slice(100, 200), "BDSS": slice(200, 300)}
    param_results: dict[str, dict[str, Any]] = {}

    for m in MODEL_NAMES:
        sl = slices[m]
        tgt = fig3[m]["target"]
        post = posteriors[m]
        param_results[m] = {}

        if m == "BD":
            items = [
                (
                    "R_0",
                    tgt["R_nought"].to_numpy(),
                    post["mean"][sl, 0],
                    post["ci_05"][sl, 0],
                    post["ci_95"][sl, 0],
                    {
                        "BEAST2": fig3[m]["BEAST2"]["R_naught"].to_numpy(),
                        "CNN_CBLV": fig3[m]["CNN_CBLV"]["R_nought"].to_numpy(),
                        "FFNN_SS": fig3[m]["FFNN_SS"]["R_nought"].to_numpy(),
                    },
                ),
                (
                    "infectious_period",
                    tgt["infectious_period"].to_numpy(),
                    post["mean"][sl, 1],
                    post["ci_05"][sl, 1],
                    post["ci_95"][sl, 1],
                    {
                        "BEAST2": fig3[m]["BEAST2"]["infectious_period"].to_numpy(),
                        "CNN_CBLV": fig3[m]["CNN_CBLV"]["infectious_period"].to_numpy(),
                        "FFNN_SS": fig3[m]["FFNN_SS"]["infectious_period"].to_numpy(),
                    },
                ),
            ]
        elif m == "BDEI":
            items = [
                (
                    "R_0",
                    tgt["R_nought"].to_numpy(),
                    post["mean"][sl, 0],
                    post["ci_05"][sl, 0],
                    post["ci_95"][sl, 0],
                    {
                        "BEAST2": fig3[m]["BEAST2"]["R0"].to_numpy(),
                        "CNN_CBLV": fig3[m]["CNN_CBLV"]["R_naught"].to_numpy(),
                        "FFNN_SS": fig3[m]["FFNN_SS"]["R_naught"].to_numpy(),
                    },
                ),
                (
                    "infectious_period",
                    tgt["infectious_time"].to_numpy(),
                    post["mean"][sl, 1],
                    post["ci_05"][sl, 1],
                    post["ci_95"][sl, 1],
                    {
                        "BEAST2": fig3[m]["BEAST2"]["infectious_period"].to_numpy(),
                        "CNN_CBLV": fig3[m]["CNN_CBLV"]["infectious_period"].to_numpy(),
                        "FFNN_SS": fig3[m]["FFNN_SS"]["infectious_period"].to_numpy(),
                    },
                ),
                (
                    "incubation_period",
                    tgt["incubation_time"].to_numpy(),
                    post["inc_p_mean"][sl],
                    post["inc_p_ci05"][sl],
                    post["inc_p_ci95"][sl],
                    {
                        "BEAST2": fig3[m]["BEAST2"]["incubation_period"].to_numpy(),
                        "CNN_CBLV": fig3[m]["CNN_CBLV"]["incubation_period"].to_numpy(),
                        "FFNN_SS": fig3[m]["FFNN_SS"]["incubation_period"].to_numpy(),
                    },
                ),
                (
                    "inc_ratio",
                    tgt["incubation_time"].to_numpy()
                    / tgt["infectious_time"].to_numpy(),
                    post["mean"][sl, 2],
                    post["ci_05"][sl, 2],
                    post["ci_95"][sl, 2],
                    {
                        "BEAST2": (
                            fig3[m]["BEAST2"]["incubation_period"].to_numpy()
                            / fig3[m]["BEAST2"]["infectious_period"].to_numpy()
                        ),
                        "CNN_CBLV": (
                            fig3[m]["CNN_CBLV"]["incubation_period"].to_numpy()
                            / fig3[m]["CNN_CBLV"]["infectious_period"].to_numpy()
                        ),
                        "FFNN_SS": (
                            fig3[m]["FFNN_SS"]["incubation_period"].to_numpy()
                            / fig3[m]["FFNN_SS"]["infectious_period"].to_numpy()
                        ),
                    },
                ),
            ]
        else:  # BDSS
            items = [
                (
                    "R_0",
                    tgt["R_nought"].to_numpy(),
                    post["mean"][sl, 0],
                    post["ci_05"][sl, 0],
                    post["ci_95"][sl, 0],
                    {
                        "BEAST2": fig3[m]["BEAST2"]["R_naught"].to_numpy(),
                        "CNN_CBLV": fig3[m]["CNN_CBLV"]["R_nought"].to_numpy(),
                        "FFNN_SS": fig3[m]["FFNN_SS"]["R_nought"].to_numpy(),
                    },
                ),
                (
                    "infectious_period",
                    tgt["infectious_period"].to_numpy(),
                    post["mean"][sl, 1],
                    post["ci_05"][sl, 1],
                    post["ci_95"][sl, 1],
                    {
                        "BEAST2": fig3[m]["BEAST2"]["infectious_period"].to_numpy(),
                        "CNN_CBLV": fig3[m]["CNN_CBLV"]["infectious_period"].to_numpy(),
                        "FFNN_SS": fig3[m]["FFNN_SS"]["infectious_period"].to_numpy(),
                    },
                ),
                (
                    "x_transmission",
                    tgt["x_transmission"].to_numpy(),
                    post["mean"][sl, 2],
                    post["ci_05"][sl, 2],
                    post["ci_95"][sl, 2],
                    {
                        "BEAST2": fig3[m]["BEAST2"]["x_transmission"].to_numpy(),
                        "CNN_CBLV": fig3[m]["CNN_CBLV"]["x_transmission"].to_numpy(),
                        "FFNN_SS": fig3[m]["FFNN_SS"]["x_transmission"].to_numpy(),
                    },
                ),
                (
                    "fraction_ss",
                    tgt["fraction_1"].to_numpy(),
                    post["mean"][sl, 3],
                    post["ci_05"][sl, 3],
                    post["ci_95"][sl, 3],
                    {
                        "BEAST2": fig3[m]["BEAST2"]["fraction_formula"].to_numpy(),
                        "CNN_CBLV": fig3[m]["CNN_CBLV"]["fraction_1"].to_numpy(),
                        "FFNN_SS": fig3[m]["FFNN_SS"]["Fraction_1"].to_numpy(),
                    },
                ),
            ]

        for pname, yt, yp, cl, ch, baselines in items:
            entry: dict[str, Any] = {
                "ShapeFirst_timetree": regression_metrics(yt, yp, cl, ch)
            }
            if (
                track_a_res is not None
                and m in track_a_res["parameter_recovery"]
                and pname in track_a_res["parameter_recovery"][m]
            ):
                entry["TrackA_shape_only"] = track_a_res["parameter_recovery"][m][
                    pname
                ]["FARMRATS_SBI_shape"]
            for bname, bvals in baselines.items():
                entry[bname] = regression_metrics(yt, bvals)
            param_results[m][pname] = entry
            sh_str = (
                f"Shape={entry['TrackA_shape_only']['mre']:.3f} | "
                if "TrackA_shape_only" in entry
                else "Shape=  N/A | "
            )
            sf = entry["ShapeFirst_timetree"]
            print(
                f"  [{m:4s} {pname:17s}] MRE: "
                f"Timetree={sf['mre']:.3f} (r={sf['r']:.3f}, CI90={sf['ci90_coverage'] * 100:.0f}%) | "
                f"{sh_str}"
                f"CNN={entry['CNN_CBLV']['mre']:.3f} | "
                f"FFNN={entry['FFNN_SS']['mre']:.3f} | "
                f"BEAST2={entry['BEAST2']['mre']:.3f}"
            )

    summary = {
        "model_selection": {
            "ShapeFirst_timetree": full_ms,
            "TrackA_shape_only": (
                track_a_res["model_selection"]["FARMRATS_SBI_shape"]
                if track_a_res is not None
                else None
            ),
            "published_CNN_CBLV": phylodeep_ms["CNN_CBLV"],
            "published_FFNN_SS": phylodeep_ms["FFNN_SS"],
        },
        "parameter_recovery": param_results,
    }
    return summary, {"full_ms": full_ms, "param_results": param_results}


# ======================================================================
# Experiment B2: Multi-Tree Pooling (K in {1, 5, 20}) on exact Track A groups
# ======================================================================


def run_experiment_b2_multi_k(
    joint_models: dict[str, TimetreeLM],
    track_a_dir: Path,
    *,
    k_values: tuple[int, ...] = (1, 5, 20),
    n_groups_per_model: int = 20,
    seed: int = 2803,
    use_adaptive_fp32: bool = True,
    tau_coarse: int = 24,
    tau_grid: int = 24,
) -> dict[str, Any]:
    k_max = max(k_values)
    cache_path = (
        track_a_dir / f"multi_k_data_g{n_groups_per_model}_k{k_max}_s{seed}.pkl"
    )
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Multi-K dataset cache missing at {cache_path}; run Track A first."
        )
    print(f"\n=== Experiment B2: Full-Timetree Multi-K Pooling ({cache_path.name}) ===")
    groups = load_pickle_compat(cache_path)

    all_nwks = [nwk for g in groups for nwk in g["newicks"]]
    all_tts = [newick_to_timetree(nwk, include_root_stem=True) for nwk in all_nwks]
    all_sp = np.array(
        [g["params"]["sampling_proba"] for g in groups for _ in range(k_max)],
        dtype=np.float64,
    )
    n_groups = len(groups)

    pd_cache_path = track_a_dir / "multi_k_phylodeep_live.pkl"
    if pd_cache_path.exists():
        print(f"  Loading cached PhyloDeep predictions from {pd_cache_path}")
        pd_live = load_pickle_compat(pd_cache_path)
    else:
        print(f"  Running live PhyloDeep on {len(all_nwks)} replicate trees...")
        t0 = time.perf_counter()
        pd_live = run_live_phylodeep_batch(all_nwks, all_sp)
        with open(pd_cache_path, "wb") as f:
            pickle.dump(pd_live, f)
        print(f"  Live PhyloDeep finished in {time.perf_counter() - t0:.1f}s")

    grid_pts: dict[str, np.ndarray] = {}
    grid_lw: dict[str, np.ndarray] = {}
    tot_ll_by_model: dict[str, np.ndarray] = {}
    if not use_adaptive_fp32:
        print(
            f"  Evaluating legacy fixed-grid timetree likelihoods on {len(all_tts)} trees..."
        )
        t0 = time.perf_counter()
        for m_idx, m_name in enumerate(MODEL_NAMES):
            pts, log_w, s_ll, t_ll = evaluate_factored_timetree_ll(
                joint_models[m_name],
                m_name,
                all_tts,
                all_sp,
                seed=303 + m_idx,
                tau_grid_override=16,
            )
            grid_pts[m_name] = pts
            grid_lw[m_name] = log_w
            tot_ll_by_model[m_name] = (s_ll + t_ll).reshape(n_groups, k_max, -1)
        print(f"  Factored timetree QMC finished in {time.perf_counter() - t0:.1f}s")

    pd_probs = {
        rep: np.asarray(
            pd_live["model_selection"][rep]["probs"], dtype=np.float64
        ).reshape(n_groups, k_max, 3)
        for rep in ("CNN_FULL_TREE", "FFNN_SUMSTATS")
    }

    results: dict[str, Any] = {}
    for k in k_values:
        k_key = f"K={k}"
        true_lbls = [g["model"] for g in groups]

        adaptive_posts: dict[str, list[dict[str, Any]]] = {}
        sf_ev = np.zeros((n_groups, 3), dtype=np.float64)
        for m_idx, m_name in enumerate(MODEL_NAMES):
            if use_adaptive_fp32:
                stage_counts = DEFAULT_STAGE_COUNTS["single" if k == 1 else "pooled"][
                    m_name
                ]
                posts_m: list[dict[str, Any]] = []
                for g_idx, grp in enumerate(groups):
                    tts_k = all_tts[g_idx * k_max : g_idx * k_max + k]
                    rho = float(grp["params"]["sampling_proba"])
                    ev = NeuralViralGroupEvaluator(
                        joint_models[m_name],
                        tts_k,
                        np.full(k, rho, dtype=np.float64),
                        amp=False,
                    )
                    s = refine_viral_group_posterior(
                        m_name,
                        ev.evaluate_adaptive_tau,
                        stage_counts=stage_counts,
                        stage_tau_schedule=((24, 12), (16, 12), (min(tau_coarse, 16), min(tau_grid, 16))),
                        seed=303 + 10000 * m_idx + 100 * k + g_idx,
                    )
                    posts_m.append(s)
                    sf_ev[g_idx, m_idx] = s["log_evidence"]
                adaptive_posts[m_name] = posts_m
            else:
                for g_idx in range(n_groups):
                    pooled = tot_ll_by_model[m_name][g_idx, :k].sum(axis=0)
                    sf_ev[g_idx, m_idx] = summarize_weighted_posterior(
                        grid_pts[m_name], pooled, grid_lw[m_name]
                    )["log_evidence"]
        sf_pred = [MODEL_NAMES[int(i)] for i in np.argmax(sf_ev, axis=1)]
        ms_entry = {"ShapeFirst_timetree": confusion_and_accuracy(true_lbls, sf_pred)}
        for rep, label in (("CNN_FULL_TREE", "CNN_CBLV"), ("FFNN_SUMSTATS", "FFNN_SS")):
            avg_p = pd_probs[rep][:, :k, :].mean(axis=1)
            pred_p = [["BDEI", "BD", "BDSS"][int(i)] for i in np.argmax(avg_p, axis=1)]
            ms_entry[label] = confusion_and_accuracy(true_lbls, pred_p)

        param_entry: dict[str, Any] = {}
        for m_name in MODEL_NAMES:
            g_indices = [i for i, g in enumerate(groups) if g["model"] == m_name]
            spec = TIMETREE_SPECS[m_name]
            d_free = len(spec["all_free_names"])
            sf_mean = np.zeros((len(g_indices), d_free), dtype=np.float64)
            sf_ci05 = np.zeros((len(g_indices), d_free), dtype=np.float64)
            sf_ci95 = np.zeros((len(g_indices), d_free), dtype=np.float64)
            inc_m = np.zeros(len(g_indices), dtype=np.float64)
            inc_05 = np.zeros(len(g_indices), dtype=np.float64)
            inc_95 = np.zeros(len(g_indices), dtype=np.float64)

            for loc_i, g_idx in enumerate(g_indices):
                if use_adaptive_fp32:
                    s = adaptive_posts[m_name][g_idx]
                    sf_mean[loc_i] = s["mean"]
                    sf_ci05[loc_i] = s["ci_05"]
                    sf_ci95[loc_i] = s["ci_95"]
                    if m_name == "BDEI":
                        inc_m[loc_i] = s["incubation_period"]["mean"]
                        inc_05[loc_i] = s["incubation_period"]["ci_05"]
                        inc_95[loc_i] = s["incubation_period"]["ci_95"]
                else:
                    pts = grid_pts[m_name]
                    lw = grid_lw[m_name]
                    pooled = tot_ll_by_model[m_name][g_idx, :k].sum(axis=0)
                    s = summarize_weighted_posterior(pts, pooled, lw)
                    sf_mean[loc_i] = s["mean"]
                    sf_ci05[loc_i] = s["ci_05"]
                    sf_ci95[loc_i] = s["ci_95"]
                    if m_name == "BDEI":
                        inc_vals = pts[:, 1] * pts[:, 2]
                        w = s["weights"]
                        inc_m[loc_i] = float(np.sum(w * inc_vals))
                        inc_05[loc_i] = _weighted_quantile(inc_vals, w, 0.05)
                        inc_95[loc_i] = _weighted_quantile(inc_vals, w, 0.95)

            param_entry[m_name] = {}
            eval_list = [
                (pname, sf_mean[:, j], sf_ci05[:, j], sf_ci95[:, j])
                for j, pname in enumerate(spec["all_free_names"])
            ]
            if m_name == "BDEI":
                eval_list.append(("incubation_period", inc_m, inc_05, inc_95))

            for pname, ym, cl, ch in eval_list:
                yt = np.array([groups[g_idx]["params"][pname] for g_idx in g_indices])
                p_res: dict[str, Any] = {
                    "ShapeFirst_timetree": regression_metrics(yt, ym, cl, ch)
                }
                for rep, label in (
                    ("CNN_FULL_TREE", "CNN_CBLV"),
                    ("FFNN_SUMSTATS", "FFNN_SS"),
                ):
                    rows_all = pd_live["params"][rep][m_name]
                    vals_group = []
                    for g_idx in g_indices:
                        base_i = g_idx * k_max
                        chunk = rows_all[base_i : base_i + k]
                        if pname == "R_0":
                            v = np.mean([r["R_naught"] for r in chunk])
                        elif pname == "infectious_period":
                            v = np.mean([r["Infectious_period"] for r in chunk])
                        elif pname == "incubation_period":
                            v = np.mean([r["Incubation_period"] for r in chunk])
                        elif pname == "inc_ratio":
                            v = np.mean(
                                [
                                    r["Incubation_period"] / r["Infectious_period"]
                                    for r in chunk
                                ]
                            )
                        elif pname == "x_transmission":
                            v = np.mean([r["X_transmission"] for r in chunk])
                        elif pname == "fraction_ss":
                            v = np.mean(
                                [
                                    r["Superspreading_individuals_fraction"]
                                    for r in chunk
                                ]
                            )
                        else:
                            raise ValueError(pname)
                        vals_group.append(v)
                    p_res[label] = regression_metrics(yt, np.asarray(vals_group))
                param_entry[m_name][pname] = p_res

        results[k_key] = {
            "model_selection": ms_entry,
            "parameter_recovery": param_entry,
        }
        print(
            f"  [{k_key:4s}] Model Acc: "
            f"Timetree={ms_entry['ShapeFirst_timetree']['accuracy'] * 100:.1f}% | "
            f"CNN={ms_entry['CNN_CBLV']['accuracy'] * 100:.1f}% | "
            f"FFNN={ms_entry['FFNN_SS']['accuracy'] * 100:.1f}% || "
            f"BD 1/gamma MRE: TT={param_entry['BD']['infectious_period']['ShapeFirst_timetree']['mre']:.3f} | "
            f"CNN={param_entry['BD']['infectious_period']['CNN_CBLV']['mre']:.3f} || "
            f"BDEI 1/eps MRE: TT={param_entry['BDEI']['incubation_period']['ShapeFirst_timetree']['mre']:.3f} | "
            f"CNN={param_entry['BDEI']['incubation_period']['CNN_CBLV']['mre']:.3f}"
        )

    return results


# ======================================================================
# Experiment B3: Nested Shape-vs-Timing Fisher Decomposition
# ======================================================================


def run_experiment_b3_nested_fisher(
    joint_models: dict[str, TimetreeLM],
    *,
    n_trees: int = 40,
    seed: int = 999,
) -> dict[str, Any]:
    print(
        f"\n=== Experiment B3: Nested Shape-vs-Timing Fisher Decomposition ({n_trees} trees/model) ==="
    )
    rng = np.random.default_rng(seed)
    # Representative interior operating points in PhyloDeep LARGE regime (n in [200, 500]).
    op_points = {
        "BD": {
            "theta": np.array([2.5, 4.0, 0.5], dtype=np.float64),
            "names": ("R_0", "infectious_period", "sampling_proba"),
            "sim": lambda n: simulate_bd(2.5, 4.0, 0.5, n, rng=rng),
        },
        "BDEI": {
            "theta": np.array([2.5, 4.0, 2.0, 0.5], dtype=np.float64),
            "names": ("R_0", "infectious_period", "inc_ratio", "sampling_proba"),
            "sim": lambda n: simulate_bdei(2.5, 4.0, 2.0, 0.5, n, rng=rng),
        },
        "BDSS": {
            "theta": np.array([2.5, 4.0, 6.5, 0.12, 0.5], dtype=np.float64),
            "names": (
                "R_0",
                "infectious_period",
                "x_transmission",
                "fraction_ss",
                "sampling_proba",
            ),
            "sim": lambda n: simulate_bdss(2.5, 4.0, 6.5, 0.12, 0.5, n, rng=rng),
        },
    }

    out: dict[str, Any] = {}
    for m_name in MODEL_NAMES:
        op = op_points[m_name]
        tts = [
            simulated_to_timetree(
                op["sim"](int(rng.integers(250, 451))), include_root_stem=True
            )
            for _ in range(n_trees)
        ]
        nf = nested_fisher_decomposition(joint_models[m_name], tts, op["theta"])
        names = op["names"]
        entry = {
            "theta_true": op["theta"].tolist(),
            "param_names": list(names),
            "diag_fisher_shape": np.diag(nf.fisher_shape).tolist(),
            "diag_fisher_timing": np.diag(nf.fisher_timing).tolist(),
            "diag_fisher_total": np.diag(nf.fisher_total).tolist(),
            "shape_fraction": nf.shape_fraction_diag.tolist(),
            "timing_fraction": (1.0 - nf.shape_fraction_diag).tolist(),
        }
        out[m_name] = entry
        print(f"  [{m_name:4s}] Nested Fisher Information (Shape % vs Timing %):")
        for j, pname in enumerate(
            names[:-1]
        ):  # omit known nuisance sampling_proba in printout
            sf = 100.0 * nf.shape_fraction_diag[j]
            tf = 100.0 - sf
            print(
                f"    {pname:18s}: Shape={nf.fisher_shape[j, j]:8.2f} ({sf:5.1f}%) | "
                f"Timing={nf.fisher_timing[j, j]:8.2f} ({tf:5.1f}%) | "
                f"Total={nf.fisher_total[j, j]:8.2f}"
            )
    return out


# ======================================================================
# Plotting
# ======================================================================


def make_track_b_plots(
    plots_dir: Path,
    b0_cache: dict[str, np.ndarray],
    b0_summary: dict[str, Any],
    b1_res: dict[str, Any],
    b2_res: dict[str, Any],
    b3_res: dict[str, Any],
) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Analytical BD density parity on Fig_3 (n in [200, 500])
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ex = b0_cache["exact_unlab"]
    su = b0_cache["surr_total"]
    ax.scatter(ex, su, s=28, alpha=0.75, color="#1b9e77", edgecolor="white", lw=0.4)
    lo = min(float(ex.min()), float(su.min()))
    hi = max(float(ex.max()), float(su.max()))
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.4, label="Exact parity ($y=x$)")
    ax.set_xlabel(
        "Exact Analytical Unlabeled BD $\\log p(\\mathbf{s}, \\Delta\\mathbf{t} \\mid n, \\theta)$"
    )
    ax.set_ylabel(
        "Shape-First Neural $\\log p_\\phi(\\mathbf{s}, \\Delta\\mathbf{t} \\mid n, \\theta)$"
    )
    ax.set_title(
        f"BD Timetree Density Parity (Fig_3, $n\\in[200,500]$)\n"
        f"$r={b0_summary['pearson_r']:.4f}$, gap={b0_summary['mean_abs_gap_nats_per_event']:.4f} nats/event"
    )
    ax.grid(alpha=0.3)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(plots_dir / "track_b_bd_parity.png", dpi=180)
    plt.close(fig)

    # 2. Fig_3 MRE comparison across ALL parameters
    pr = b1_res["parameter_recovery"]
    bars = [
        ("BD", "R_0", "BD\n$R_0$"),
        ("BD", "infectious_period", "BD\n$1/\\gamma$"),
        ("BDEI", "R_0", "BDEI\n$R_0$"),
        ("BDEI", "infectious_period", "BDEI\n$1/\\gamma$"),
        ("BDEI", "incubation_period", "BDEI\n$1/\\varepsilon$"),
        ("BDSS", "R_0", "BDSS\n$R_0$"),
        ("BDSS", "infectious_period", "BDSS\n$1/\\gamma$"),
        ("BDSS", "x_transmission", "BDSS\n$X_{\\mathrm{SS}}$"),
        ("BDSS", "fraction_ss", "BDSS\n$f_{\\mathrm{SS}}$"),
    ]
    x = np.arange(len(bars))
    w = 0.2
    fig, ax = plt.subplots(figsize=(13.5, 4.8))
    for offset, key, lbl, color in [
        (-1.5 * w, "ShapeFirst_timetree", "TimetreeLM Shape-First (timetree)", "#1b9e77"),
        (-0.5 * w, "CNN_CBLV", "PhyloDeep CNN-CBLV", "#d95f02"),
        (0.5 * w, "FFNN_SS", "PhyloDeep FFNN-SS", "#7570b3"),
        (1.5 * w, "BEAST2", "BEAST2 (converged)", "#666666"),
    ]:
        vals = [min(0.65, pr[m][p][key]["mre"]) for m, p, _ in bars]
        ax.bar(x + offset, vals, width=w, label=lbl, color=color, alpha=0.9)
    ax.set_xticks(x, [b[2] for b in bars])
    ax.set_ylabel("Mean Relative Error (capped at 0.65 for display)")
    ax.set_title(
        "Fig_3 Full-Timetree Parameter Recovery ($n \\in [200, 500]$, 100 trees/model)"
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=True, ncol=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(plots_dir / "track_b_fig3_comparison.png", dpi=180)
    plt.close(fig)

    # 3. Nested Shape-vs-Timing Fisher decomposition
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    y_labels: list[str] = []
    sh_pcts: list[float] = []
    tm_pcts: list[float] = []
    pretty = {
        "R_0": "$R_0$",
        "infectious_period": "$1/\\gamma$",
        "inc_ratio": "$\\gamma/\\varepsilon$",
        "x_transmission": "$X_{\\mathrm{SS}}$",
        "fraction_ss": "$f_{\\mathrm{SS}}$",
    }
    for m_name in MODEL_NAMES:
        d = b3_res[m_name]
        for j, pname in enumerate(d["param_names"][:-1]):
            y_labels.append(f"{m_name}: {pretty.get(pname, pname)}")
            sh_pcts.append(100.0 * d["shape_fraction"][j])
            tm_pcts.append(100.0 * d["timing_fraction"][j])
    y = np.arange(len(y_labels))
    ax.barh(
        y,
        sh_pcts,
        color="#1b9e77",
        alpha=0.85,
        label="Ranked Shape $\\mathcal{I}_{\\mathrm{shape}}$",
    )
    ax.barh(
        y,
        tm_pcts,
        left=sh_pcts,
        color="#386cb0",
        alpha=0.85,
        label="Waiting Times $\\mathcal{I}_{\\mathrm{timing}}$",
    )
    for idx, (sp, tp) in enumerate(zip(sh_pcts, tm_pcts, strict=True)):
        if sp >= 8.0:
            ax.text(
                sp / 2.0,
                idx,
                f"{sp:.0f}%",
                va="center",
                ha="center",
                color="white",
                fontweight="bold",
                fontsize=9,
            )
        if tp >= 8.0:
            ax.text(
                sp + tp / 2.0,
                idx,
                f"{tp:.0f}%",
                va="center",
                ha="center",
                color="white",
                fontweight="bold",
                fontsize=9,
            )
    ax.set_yticks(y, y_labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of Total Empirical Fisher Information (%)")
    ax.set_title(
        "Nested Shape-vs.-Timing Fisher Information Decomposition ($\\mathcal{I}_{\\mathrm{total}} = \\mathcal{I}_{\\mathrm{shape}} + \\mathcal{I}_{\\mathrm{timing}}$)"
    )
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(plots_dir / "track_b_fisher_decomposition.png", dpi=180)
    plt.close(fig)

    # 4. Multi-K full-timetree pooling plot
    ks = [1, 5, 20]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    panels = [
        ("BD", "infectious_period", "BD Infectious Period $1/\\gamma$"),
        ("BDEI", "incubation_period", "BDEI Incubation Period $1/\\varepsilon$"),
        ("BDSS", "x_transmission", "BDSS Superspreading $X_{\\mathrm{SS}}$"),
    ]
    for ax, (m_name, pname, title) in zip(axes, panels, strict=True):
        for key, lbl, color, marker in [
            (
                "ShapeFirst_timetree",
                "TimetreeLM Shape-First (exact pooling)",
                "#1b9e77",
                "o",
            ),
            ("CNN_CBLV", "PhyloDeep CNN-CBLV (avg)", "#d95f02", "s"),
            ("FFNN_SS", "PhyloDeep FFNN-SS (avg)", "#7570b3", "^"),
        ]:
            vals = [
                b2_res[f"K={k}"]["parameter_recovery"][m_name][pname][key]["mre"]
                for k in ks
            ]
            ax.plot(ks, vals, marker=marker, lw=2.2, ms=7, color=color, label=lbl)
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.set_xlabel("Pooled Outbreak Trees $K$")
        ax.set_ylabel("Mean Relative Error")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend(frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(plots_dir / "track_b_multi_k.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Track B Shape-First full-timetree benchmark."
    )
    parser.add_argument("--out-dir", type=str, default="results/phylodeep_track_b")
    parser.add_argument("--track-a-dir", type=str, default="results/phylodeep_track_a")
    parser.add_argument("--n-train", type=int, default=6000)
    parser.add_argument("--n-val", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--enc-layers", type=int, default=2)
    parser.add_argument("--dec-layers", type=int, default=2)
    parser.add_argument("--n-ensemble", type=int, default=1)
    parser.add_argument("--train-timing-only", action="store_true")
    parser.add_argument(
        "--train-only-models",
        type=str,
        nargs="+",
        default=None,
        help="Train/cache timing ensembles for only the specified subset of models and exit before eval.",
    )
    parser.add_argument(
        "--shared-data-cache",
        type=str,
        default=None,
        help="Optional path to a shared full-Timetree dataset pickle shared with Track A.",
    )
    parser.add_argument(
        "--data-seed",
        type=int,
        default=None,
        help="Simulation seed decoupled from --seed (defaults to --seed; keeps TrainConfig.seed and B3 on --seed).",
    )
    parser.add_argument(
        "--data-model-stride",
        type=int,
        default=100_000,
        help="Per-model simulation seed offset (default 100_000 to match Track A).",
    )
    parser.add_argument(
        "--verify-track-a-cache",
        type=str,
        default=None,
        help="Optional path to a Track A train_data/timetree_data pickle; asserts bit-for-bit parity before training.",
    )
    parser.add_argument(
        "--prepare-data-only",
        action="store_true",
        help="Simulate/load (and optionally verify) the timetree dataset cache, then exit before training.",
    )
    parser.add_argument(
        "--skip-b1-b2",
        "--eval-fast-only",
        dest="skip_b1_b2",
        action="store_true",
        help="Train/load Track B and run only B0_bd_parity + B3_nested_fisher, writing track_b_summary.json.",
    )
    parser.add_argument("--n-workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument(
        "--legacy-fixed-grid",
        action="store_true",
        help="Use the legacy bf16 fixed Sobol x 16-node linear tau grid instead of fp32 adaptive box refinement.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    track_a_dir = Path(args.track_a_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(None)
    print(f"[Track B] Using device: {device}")

    t_start = time.perf_counter()
    joint_models, train_meta = get_or_train_timetree_models(
        out_dir,
        track_a_dir,
        n_train=args.n_train,
        n_val=args.n_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        d_model=args.d_model,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
        n_ensemble=args.n_ensemble,
        train_timing_only=args.train_timing_only,
        only_models=tuple(args.train_only_models) if args.train_only_models else None,
        shared_data_cache=Path(args.shared_data_cache)
        if args.shared_data_cache
        else None,
        data_seed=args.data_seed,
        data_model_stride=args.data_model_stride,
        verify_track_a_cache=Path(args.verify_track_a_cache)
        if args.verify_track_a_cache
        else None,
        prepare_data_only=args.prepare_data_only,
        n_workers=args.n_workers,
        seed=args.seed,
        device=device,
    )
    if args.prepare_data_only:
        print(
            f"[Track B] --prepare-data-only finished in {time.perf_counter() - t_start:.1f}s."
        )
        return
    if args.train_timing_only or args.train_only_models:
        tag = (
            f"--train-only-models {args.train_only_models}"
            if args.train_only_models
            else "--train-timing-only"
        )
        print(f"[Track B] {tag} finished in {time.perf_counter() - t_start:.1f}s.")
        return

    use_adaptive = not args.legacy_fixed_grid
    b0_res, b0_cache = run_experiment_b0_bd_parity(joint_models["BD"])
    if args.skip_b1_b2:
        b3_res = run_experiment_b3_nested_fisher(
            joint_models, n_trees=40, seed=args.seed + 99
        )
        full_summary = {
            "config": vars(args),
            "training": train_meta,
            "B0_bd_parity": b0_res,
            "B3_nested_fisher": b3_res,
            "total_elapsed_seconds": time.perf_counter() - t_start,
        }
        summary_path = out_dir / "track_b_summary.json"
        summary_path.write_text(json.dumps(full_summary, indent=2))
        print(
            f"\n[Track B] Fast eval (B0 + B3) complete in {full_summary['total_elapsed_seconds']:.1f}s -> {summary_path}"
        )
        return

    b1_res, _ = run_experiment_b1_fig3(
        joint_models,
        track_a_dir / "track_a_summary.json",
        use_adaptive_fp32=use_adaptive,
    )
    b2_res = run_experiment_b2_multi_k(
        joint_models, track_a_dir, use_adaptive_fp32=use_adaptive
    )
    b3_res = run_experiment_b3_nested_fisher(
        joint_models, n_trees=40, seed=args.seed + 99
    )

    make_track_b_plots(out_dir / "plots", b0_cache, b0_res, b1_res, b2_res, b3_res)

    full_summary = {
        "config": vars(args),
        "training": train_meta,
        "B0_bd_parity": b0_res,
        "B1_fig3": b1_res,
        "B2_multi_k": b2_res,
        "B3_nested_fisher": b3_res,
        "total_elapsed_seconds": time.perf_counter() - t_start,
    }
    summary_path = out_dir / "track_b_summary.json"
    summary_path.write_text(json.dumps(full_summary, indent=2))
    print(
        f"\n[Track B] Complete in {full_summary['total_elapsed_seconds']:.1f}s -> {summary_path}"
    )


if __name__ == "__main__":
    main()
