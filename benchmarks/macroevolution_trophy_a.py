"""Trophy A: Isochronous Macroevolutionary Shape-First NLE (de-la-Pena2026-dz + Maliet2018-bm).

Applies FARMRATS-SBI (isochronous ConditionalFarmratsPointer + ConditionalTimingDecoder)
across four canonical macroevolutionary diversification models (n in [50, 700]):
  - CRBD (Constant-Rate Birth-Death; exact lineage-exchangeable null control, I_shape == 0)
  - DD   (Diversity-Dependent Diversification; exchangeable slowdown control, I_shape == 0)
  - Protracted (Protracted Birth-Death Speciation with Extinction; intractable full law)
  - ClaDS (ClaDS2 Heritable Lineage-Specific Rates, Maliet et al. 2019; strong shape signal)

Experiments:
  M1. Gate G1 controls (CRBD shape-control KL == 0), 4-way model selection (Full-Timetree
      vs. Ranked-Shape-Only), and parameter recovery with 90% CI coverage.
  M2. Fossil-calibration clock-warp stress test (power warps alpha in {0.5, 1.0, 2.0}):
      clock-free ranked-shape fallback remains bit-for-bit invariant while full-timetree
      waiting times warp under dating distortion.
  M3. Empirical resolution of de-la-Pena2026-dz (eucalypts 674, conifers 489, cetaceans 87):
      exact Bayes factors (Timetree & Shape-Only), posterior predictive Colless adequacy
      resolving de-la-Pena2026-dz's p. 185 failure, and per-event KL localization.
  M4. Empirical multi-clade pooling across all 42 Jetz bird clades (n in [54, 316],
      Maliet et al. 2018/2019): clade-by-clade validation against published ClaDS2 MCMC
      MAPs AND exact 42-clade pooled avian diversification posterior (Timetree & Shape-Only).
  M5. Nested Shape-vs.-Timing Fisher information decomposition I_total = I_shape + I_timing.

Usage:
    .venv/bin/python -m benchmarks.macroevolution_trophy_a
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import pickle
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import rdata
import torch
from scipy.stats import qmc

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks.phylodeep_track_a import regression_metrics
from timetreelm.conditional import (
    ConditionalFarmratsPointer,
    ConditionalPointerConfig,
    EnsembleConditionalPointer,
)
from timetreelm.events import neutral_joint_log_prob
from timetreelm.macroevolution import (
    colless_index,
    newick_to_isochronous_timetree,
    pybus_harvey_gamma,
    r_phylo_to_tree,
    sackin_index,
    simulate_clads,
    simulate_crbd,
    simulate_dd,
    simulate_protracted,
    tree_to_isochronous_timetree,
    warp_isochronous_timetree,
)
from timetreelm.phylodynamics import power_clock_warp
from timetreelm.sbi import (
    load_conditional_checkpoint,
    per_event_kl_divergence,
    save_conditional_checkpoint,
    train_conditional_pointer,
)
from timetreelm.timetree import (
    Timetree,
    collate_timetrees,
    prepare_timetree_example,
)
from timetreelm.timetree_model import (
    ConditionalTimingDecoder,
    EnsembleTimingDecoder,
    ShapeFirstTimetreeModel,
    TimingDecoderConfig,
    load_timing_checkpoint,
    nested_fisher_decomposition,
    save_timing_checkpoint,
    train_timing_decoder,
)
from timetreelm.tokenizer import collate_events, prepare_event_example
from timetreelm.training import TrainConfig, resolve_device

MACRO_MODELS = ("CRBD", "DD", "Protracted", "ClaDS")
MIN_TIPS = 50
MAX_TIPS = 700

# Model parameter boxes (last index of full theta is ALWAYS timescale tau = 1 / lam0).
# Exchangeable models (CRBD, DD) use exact analytical Yule shape log-prob (neutral_joint_log_prob),
# while non-exchangeable models (Protracted, ClaDS) learn ConditionalFarmratsPointer(isochronous=True).
MACRO_SPECS: dict[str, dict[str, Any]] = {
    "CRBD": {
        "exchangeable_shape": True,
        "theta_dim": 2,
        "timescale_index": 1,
        "shape_dim": 1,
        "dimless_names": ("turnover",),
        "dimless_bounds": ((0.0, 0.85),),
        "dimless_qmc": 32,
    },
    "DD": {
        "exchangeable_shape": True,
        "theta_dim": 3,
        "timescale_index": 2,
        "shape_dim": 2,
        "dimless_names": ("turnover", "sat_frac"),
        "dimless_bounds": ((0.0, 0.50), (0.30, 0.98)),
        "dimless_qmc": 64,
    },
    "Protracted": {
        "exchangeable_shape": False,
        "theta_dim": 3,
        "timescale_index": 2,
        "shape_dim": 2,
        "dimless_names": ("turnover", "comp_ratio"),
        "dimless_bounds": ((0.0, 0.70), (0.15, 2.50)),
        "dimless_qmc": 96,
    },
    "ClaDS": {
        "exchangeable_shape": False,
        "theta_dim": 4,
        "timescale_index": 3,
        "shape_dim": 3,
        "dimless_names": ("sigma", "alpha_clads", "turnover"),
        "dimless_bounds": ((0.05, 0.90), (0.40, 1.15), (0.0, 0.75)),
        "dimless_qmc": 192,
    },
}

DEEP_BD_EMPIRICAL_DIR = Path.home() / "local" / "src" / "deep_birth_death" / "empirical"
CLADS_BIRDS_ZIP = (
    Path.home()
    / "local"
    / "src"
    / "ClaDS"
    / "birds_MCC_results"
    / "birds_MCC_results.zip"
)


# ======================================================================
# Parallel simulation workers
# ======================================================================


def _sample_n_tips(rng: np.random.Generator) -> int:
    # Log-uniform over [50, 700] gives balanced coverage of small bird clades (54-150),
    # cetaceans (87), medium bird clades (150-316), conifers (489), and eucalypts (674).
    u = float(rng.uniform(math.log(MIN_TIPS), math.log(MAX_TIPS + 1)))
    return int(np.clip(int(math.exp(u)), MIN_TIPS, MAX_TIPS))


def _sim_macro_chunk(
    args: tuple[str, int, int],
) -> tuple[list[Timetree], np.ndarray]:
    model_name, count, seed = args
    rng = np.random.default_rng(seed)
    tts: list[Timetree] = []
    thetas: list[list[float]] = []

    while len(tts) < count:
        n_tips = _sample_n_tips(rng)
        # Unit initial rate lam0 = 1.0 (tau = 1.0) -> exact equivariance across all timescales!
        try:
            if model_name == "CRBD":
                eps = float(rng.uniform(0.0, 0.85))
                tt = simulate_crbd(1.0, eps, n_tips, rng=rng)
                th = [eps, 1.0]
            elif model_name == "DD":
                eps = float(rng.uniform(0.0, 0.50))
                sat = float(rng.uniform(0.30, 0.98))
                tt = simulate_dd(1.0, eps, sat, n_tips, rng=rng)
                th = [eps, sat, 1.0]
            elif model_name == "Protracted":
                eps = float(rng.uniform(0.0, 0.70))
                comp = float(rng.uniform(0.15, 2.50))
                tt = simulate_protracted(1.0, eps, comp, n_tips, rng=rng)
                th = [eps, comp, 1.0]
            elif model_name == "ClaDS":
                sigma = float(rng.uniform(0.05, 0.90))
                alpha = float(rng.uniform(0.40, 1.15))
                eps = float(rng.uniform(0.0, 0.75))
                tt = simulate_clads(1.0, sigma, alpha, eps, n_tips, rng=rng)
                th = [sigma, alpha, eps, 1.0]
            else:
                raise ValueError(f"Unknown model {model_name}")
        except RuntimeError:
            continue
        tts.append(tt)
        thetas.append(th)

    return tts, np.asarray(thetas, dtype=np.float32)


def simulate_macro_split(
    model_name: str,
    n_train: int,
    n_val: int,
    n_test: int,
    *,
    seed: int,
    n_workers: int,
) -> dict[str, Any]:
    total = n_train + n_val + n_test
    chunks = [total // n_workers] * n_workers
    for i in range(total % n_workers):
        chunks[i] += 1
    tasks = [(model_name, c, seed + 1009 * i) for i, c in enumerate(chunks) if c > 0]
    all_tts: list[Timetree] = []
    all_th: list[np.ndarray] = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for tts, th in pool.map(_sim_macro_chunk, tasks):
            all_tts.extend(tts)
            all_th.append(th)
    th_arr = np.concatenate(all_th, axis=0)
    return {
        "train_tts": all_tts[:n_train],
        "train_thetas": th_arr[:n_train],
        "val_tts": all_tts[n_train : n_train + n_val],
        "val_thetas": th_arr[n_train : n_train + n_val],
        "test_tts": all_tts[n_train + n_val :],
        "test_thetas": th_arr[n_train + n_val :],
    }


def get_or_simulate_datasets(
    out_dir: Path,
    *,
    n_train: int,
    n_val: int,
    n_test: int,
    n_workers: int,
    seed: int,
) -> dict[str, dict[str, Any]]:
    cache_path = out_dir / f"macro_data_{n_train}_{n_val}_{n_test}_s{seed}.pkl"
    if cache_path.exists():
        print(f"[Data] Loading cached macroevolution datasets from {cache_path}")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    t0 = time.perf_counter()
    print(
        f"[Data] Simulating {n_train}+{n_val}+{n_test} trees/model "
        f"(isochronous, n in [{MIN_TIPS}, {MAX_TIPS}]) with {n_workers} workers..."
    )
    datasets: dict[str, dict[str, Any]] = {}
    for idx, m in enumerate(MACRO_MODELS):
        tm = time.perf_counter()
        datasets[m] = simulate_macro_split(
            m, n_train, n_val, n_test, seed=seed + 100_000 * idx, n_workers=n_workers
        )
        print(
            f"  {m:10s}: simulated {n_train + n_val + n_test} trees in {time.perf_counter() - tm:.1f}s"
        )
    with open(cache_path, "wb") as f:
        pickle.dump(datasets, f)
    print(f"[Data] Cached to {cache_path} (total {time.perf_counter() - t0:.1f}s)")
    return datasets


# ======================================================================
# Train / Load Isochronous Shape-First Models
# ======================================================================


def _macro_ckpt_paths(ckpt_dir: Path, stem: str, n_ensemble: int) -> list[Path]:
    if n_ensemble == 1:
        return [ckpt_dir / f"{stem}.pt"]
    return [ckpt_dir / f"{stem}_ens{k}.pt" for k in range(n_ensemble)]


def get_or_train_macro_models(
    out_dir: Path,
    datasets: dict[str, dict[str, Any]],
    *,
    shape_epochs: int,
    timing_epochs: int,
    batch_size: int,
    timing_batch_size: int = 32,
    d_model: int,
    num_layers: int = 3,
    enc_layers: int = 2,
    dec_layers: int = 2,
    n_ensemble: int = 1,
    seed: int,
    device: torch.device,
) -> tuple[
    dict[str, ConditionalFarmratsPointer | EnsembleConditionalPointer | None],
    dict[str, ConditionalTimingDecoder | EnsembleTimingDecoder],
    ConditionalFarmratsPointer,
    dict[str, Any],
]:
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    shape_models: dict[
        str, ConditionalFarmratsPointer | EnsembleConditionalPointer | None
    ] = {}
    timing_models: dict[str, ConditionalTimingDecoder | EnsembleTimingDecoder] = {}
    meta: dict[str, Any] = {}

    for idx, m in enumerate(MACRO_MODELS):
        spec = MACRO_SPECS[m]
        ds = datasets[m]
        meta[m] = {}

        # 1. Shape model (only needed for non-exchangeable Protracted & ClaDS;
        #    exchangeable CRBD/DD use exact analytical neutral_joint_log_prob).
        if spec["exchangeable_shape"]:
            shape_models[m] = None
        else:
            s_paths = _macro_ckpt_paths(ckpt_dir, f"{m}_iso_shape", n_ensemble)
            s_members: list[ConditionalFarmratsPointer] = []
            s_metas: list[dict[str, Any]] = []
            for ens_idx, s_ckpt in enumerate(s_paths):
                if s_ckpt.exists():
                    print(f"[Shape] Loading {s_ckpt}")
                    sm, s_extra = load_conditional_checkpoint(s_ckpt, device=device)
                else:
                    cfg = ConditionalPointerConfig(
                        theta_dim=spec["shape_dim"],
                        isochronous=True,
                        d_model=d_model,
                        d_cond=d_model,
                        num_heads=4,
                        num_layers=num_layers,
                        d_rel=32,
                        dropout=0.05,
                    )
                    sm = ConditionalFarmratsPointer(cfg)
                    print(
                        f"[Train Shape] {m:10s} [ens {ens_idx + 1}/{n_ensemble}] "
                        f"(iso, dim={spec['shape_dim']}, "
                        f"params={sm.num_parameters():,}, epochs={shape_epochs})..."
                    )
                    res = train_conditional_pointer(
                        sm,
                        [t.seq for t in ds["train_tts"]],
                        ds["train_thetas"][:, :-1],
                        val_seqs=[t.seq for t in ds["val_tts"]],
                        val_thetas=ds["val_thetas"][:, :-1],
                        config=TrainConfig(
                            epochs=shape_epochs,
                            batch_size=batch_size,
                            lr=5e-4 if d_model >= 128 else 1e-3,
                            weight_decay=1e-4,
                            grad_clip=0.5,
                            scheduler="cosine",
                            restore_best=True,
                            seed=seed + 1000 * ens_idx + idx,
                            device=str(device),
                            amp=True,
                            bucket_by_length=True,
                        ),
                    )
                    s_extra = {
                        "ens_idx": ens_idx,
                        "best_val_nll": res.best_val_nll,
                        "final_train_nll": res.train_nll_history[-1],
                        "elapsed_seconds": res.elapsed_seconds,
                    }
                    save_conditional_checkpoint(s_ckpt, sm, extra=s_extra)
                    print(
                        f"  {m:10s} [ens {ens_idx + 1}/{n_ensemble}] shape done in {res.elapsed_seconds:.1f}s | "
                        f"best val NLL={res.best_val_nll:.2f}"
                    )
                s_members.append(sm.eval())
                s_metas.append(s_extra)
            shape_models[m] = (
                s_members[0]
                if n_ensemble == 1
                else EnsembleConditionalPointer(s_members).eval()
            )
            meta[m]["shape"] = (
                s_metas[0]
                if n_ensemble == 1
                else {
                    "n_ensemble": n_ensemble,
                    "members": s_metas,
                    "mean_best_val_nll": float(
                        np.mean([mm["best_val_nll"] for mm in s_metas])
                    ),
                }
            )

        # 2. Timing decoder (all 4 models, exact dimensional equivariance via timescale_index).
        t_paths = _macro_ckpt_paths(ckpt_dir, f"{m}_iso_timing", n_ensemble)
        t_members: list[ConditionalTimingDecoder] = []
        t_metas: list[dict[str, Any]] = []
        for ens_idx, t_ckpt in enumerate(t_paths):
            if t_ckpt.exists():
                print(f"[Timing] Loading {t_ckpt}")
                tm, t_extra = load_timing_checkpoint(t_ckpt, device=device)
            else:
                tcfg_m = TimingDecoderConfig(
                    theta_dim=spec["theta_dim"],
                    timescale_index=spec["timescale_index"],
                    include_root_stem=False,
                    d_model=d_model,
                    d_cond=d_model,
                    num_heads=4,
                    num_encoder_layers=enc_layers,
                    num_decoder_layers=dec_layers,
                    num_mixtures=8,
                    dropout=0.05,
                )
                tm = ConditionalTimingDecoder(tcfg_m)
                print(
                    f"[Train Timing] {m:10s} [ens {ens_idx + 1}/{n_ensemble}] "
                    f"(iso, dim={spec['theta_dim']}, "
                    f"params={tm.num_parameters():,}, epochs={timing_epochs})..."
                )
                res_t = train_timing_decoder(
                    tm,
                    ds["train_tts"],
                    ds["train_thetas"],
                    val_timetrees=ds["val_tts"],
                    val_thetas=ds["val_thetas"],
                    config=TrainConfig(
                        epochs=timing_epochs,
                        batch_size=timing_batch_size,
                        lr=2e-3,
                        weight_decay=1e-4,
                        grad_clip=1.0,
                        scheduler="cosine",
                        restore_best=True,
                        seed=seed + 1000 * ens_idx + 50 + idx,
                        device=str(device),
                        amp=True,
                        bucket_by_length=True,
                    ),
                    loss_mode="per_event",
                )
                t_extra = {
                    "ens_idx": ens_idx,
                    "best_val_nll": res_t.best_val_nll,
                    "final_train_nll": res_t.train_nll_history[-1],
                    "elapsed_seconds": res_t.elapsed_seconds,
                }
                save_timing_checkpoint(t_ckpt, tm, extra=t_extra)
                print(
                    f"  {m:10s} [ens {ens_idx + 1}/{n_ensemble}] timing done in {res_t.elapsed_seconds:.1f}s | "
                    f"best val NLL={res_t.best_val_nll:.2f}"
                )
            t_members.append(tm.eval())
            t_metas.append(t_extra)
        timing_models[m] = (
            t_members[0] if n_ensemble == 1 else EnsembleTimingDecoder(t_members).eval()
        )
        meta[m]["timing"] = (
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

    # 3. Gate G1 Control: train a ConditionalFarmratsPointer on CRBD to verify KL(CRBD || Yule) ~= 0!
    ctrl_ckpt = ckpt_dir / "CRBD_shape_control.pt"
    if ctrl_ckpt.exists():
        crbd_shape_ctrl, ctrl_extra = load_conditional_checkpoint(
            ctrl_ckpt, device=device
        )
    else:
        ctrl_cfg = ConditionalPointerConfig(
            theta_dim=1,
            isochronous=True,
            d_model=d_model,
            d_cond=d_model,
            num_heads=4,
            num_layers=3,
            d_rel=32,
            dropout=0.05,
        )
        crbd_shape_ctrl = ConditionalFarmratsPointer(ctrl_cfg)
        print("[Train Control] CRBD isochronous shape control (Gate G1)...")
        res_c = train_conditional_pointer(
            crbd_shape_ctrl,
            [t.seq for t in datasets["CRBD"]["train_tts"]],
            datasets["CRBD"]["train_thetas"][:, :-1],
            val_seqs=[t.seq for t in datasets["CRBD"]["val_tts"]],
            val_thetas=datasets["CRBD"]["val_thetas"][:, :-1],
            config=TrainConfig(
                epochs=8,
                batch_size=batch_size,
                lr=1e-3,
                weight_decay=1e-4,
                grad_clip=0.5,
                scheduler="cosine",
                restore_best=True,
                seed=seed + 99,
                device=str(device),
                amp=True,
                bucket_by_length=True,
            ),
        )
        ctrl_extra = {
            "best_val_nll": res_c.best_val_nll,
            "elapsed_seconds": res_c.elapsed_seconds,
        }
        save_conditional_checkpoint(ctrl_ckpt, crbd_shape_ctrl, extra=ctrl_extra)
        print(f"  CRBD shape control done in {res_c.elapsed_seconds:.1f}s")
    meta["CRBD_shape_control"] = ctrl_extra
    return shape_models, timing_models, crbd_shape_ctrl.eval(), meta


# ======================================================================
# Scale-Invariant Factored Sobol (dimless) x Gauss-Legendre (log tau) Inference
# ======================================================================


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cdf = np.cumsum(w)
    cdf /= cdf[-1]
    return float(np.interp(q, cdf, v))


def summarize_weighted(
    pts: np.ndarray, log_liks: np.ndarray, log_prior_w: np.ndarray
) -> dict[str, Any]:
    lw = log_liks + log_prior_w
    m = float(np.max(lw))
    w_un = np.exp(lw - m)
    s_w = float(np.sum(w_un))
    log_ev = m + math.log(s_w)
    w = w_un / s_w
    mean = (w[:, None] * pts).sum(axis=0)
    d = pts.shape[1]
    ci05 = np.array([_weighted_quantile(pts[:, j], w, 0.05) for j in range(d)])
    ci95 = np.array([_weighted_quantile(pts[:, j], w, 0.95) for j in range(d)])
    return {
        "log_evidence": log_ev,
        "mean": mean,
        "ci_05": ci05,
        "ci_95": ci95,
        "weights": w,
        "map": pts[int(np.argmax(log_liks))].copy(),
    }


def _dimless_sobol_grid(model_name: str, seed: int = 0) -> np.ndarray:
    spec = MACRO_SPECS[model_name]
    bounds = spec["dimless_bounds"]
    s_d = int(spec["dimless_qmc"])
    d = len(bounds)
    sampler = qmc.Sobol(d=d, scramble=True, seed=seed)
    m_pow = int(np.ceil(np.log2(max(2, s_d))))
    unit = sampler.random_base2(m=m_pow)[:s_d]
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    return qmc.scale(unit, lo, hi)


@torch.no_grad()
def evaluate_macro_model_on_trees(
    model_name: str,
    shape_model: ConditionalFarmratsPointer | None,
    timing_model: ConditionalTimingDecoder,
    timetrees: list[Timetree],
    *,
    tau_grid: int = 20,
    tau_log_halfwidth: float = math.log(20.0),
    seed: int = 0,
    shape_batch_size: int = 64,
    timing_batch_size: int = 128,
    dimless_pts: np.ndarray | None = None,
    amp: bool = True,
    tau_adaptive: bool = False,
    tau_coarse: int = 24,
    tau_drop: float = 20.0,
) -> dict[str, Any]:
    """Evaluate per-tree shape-only AND scale-invariant full-timetree likelihoods.

    Uses a scale-invariant Jeffreys prior on log(tau) centered on each tree's Yule
    timescale tau_hat = H / log(n / 2), with identical log-width 2*tau_log_halfwidth
    across all 4 models so Bayes factors are exact and unit-invariant.

    dimless_pts, when given, replaces the model's default Sobol grid; seed is then
    unused.

    The default integrates log tau with tau_grid Gauss-Legendre nodes over the whole
    prior width. The peak in log tau has width about 1/sqrt(n), so for large trees
    the nodes are too far apart (on a Yule likelihood, -10 to +1.4 nats per tree at
    n = 674 with 24 nodes). With tau_adaptive, each dimensionless point is first
    scored at tau_coarse evenly spaced log tau values; the window spans every one
    within tau_drop nats of the best, padded by one spacing, and holds tau_grid
    Gauss-Legendre nodes weighted by the window's share of the prior width. On a
    Yule likelihood with 24 + 24 nodes the error is below 2e-5 nats for n <= 674.
    """
    if dimless_pts is None:
        dimless_pts = _dimless_sobol_grid(model_name, seed=seed)
    s_d, d_dim = dimless_pts.shape
    hw = tau_log_halfwidth
    gl_x, gl_w = np.polynomial.legendre.leggauss(tau_grid)
    if not tau_adaptive:
        # Same nodes for every point; normalized weights for Uniform(log tau) on [-hw, hw].
        offsets = np.broadcast_to(hw * gl_x, (s_d, tau_grid))
        log_w_tau = np.broadcast_to(np.log(0.5 * gl_w), (s_d, tau_grid))
    log_w_dimless = np.full(s_d, -math.log(s_d), dtype=np.float64)

    dev = timing_model.current_device()
    dtype = timing_model.current_dtype()
    use_amp = amp and dev.type == "cuda"
    ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if use_amp
        else contextlib.nullcontext()
    )

    k_trees = len(timetrees)
    shape_ll = np.empty((k_trees, s_d), dtype=np.float64)
    # Marginalized over each tree's own timescale tau_k: log p(Delta t_k | s_k, theta_dimless)
    timing_marg_ll = np.empty((k_trees, s_d), dtype=np.float64)
    lam0_post_mean = np.empty(k_trees, dtype=np.float64)
    lam0_post_ci05 = np.empty(k_trees, dtype=np.float64)
    lam0_post_ci95 = np.empty(k_trees, dtype=np.float64)

    for k_idx, tt in enumerate(timetrees):
        # 1. Shape log-likelihood on S_d dimensionless points.
        if shape_model is None:
            lp_yule = neutral_joint_log_prob(tt.seq)
            shape_ll[k_idx, :] = lp_yule
        else:
            s_ex = prepare_event_example(
                tt.seq, depth_norm=shape_model.config.depth_norm
            )
            for start in range(0, s_d, shape_batch_size):
                end = min(start + shape_batch_size, s_d)
                chunk = end - start
                s_batch = collate_events([s_ex] * chunk, dtype=dtype).to(dev)
                th_t = torch.tensor(dimless_pts[start:end], device=dev, dtype=dtype)
                with ctx:
                    lp = shape_model(s_batch, th_t).float()
                shape_ll[k_idx, start:end] = lp.cpu().numpy()

        # 2. Timing log-likelihood over S_d x G_tau with tree-centered Jeffreys grid on log(tau).
        crown_h = float(np.sum(tt.waiting_times))
        tau_hat = crown_h / max(math.log(tt.n_tips / 2.0), 0.1)
        t_ex = prepare_timetree_example(
            tt, include_root_stem=False, depth_norm=timing_model.config.depth_norm
        )

        def timing_ll(offs: np.ndarray, t_ex=t_ex, tau_hat=tau_hat) -> np.ndarray:
            """Timing log-likelihood at log(tau / tau_hat) = offs[p, g] for point p."""
            g = offs.shape[1]
            th = np.empty((s_d * g, d_dim + 1), dtype=np.float64)
            th[:, :d_dim] = np.repeat(dimless_pts, g, axis=0)
            th[:, d_dim] = tau_hat * np.exp(offs.reshape(-1))
            out = np.empty(s_d * g, dtype=np.float64)
            for start in range(0, s_d * g, timing_batch_size):
                end = min(start + timing_batch_size, s_d * g)
                t_batch = collate_timetrees([t_ex] * (end - start), dtype=dtype).to(dev)
                th_t = torch.tensor(th[start:end], device=dev, dtype=dtype)
                with ctx:
                    out[start:end] = timing_model(t_batch, th_t).float().cpu().numpy()
            return out.reshape(s_d, g)

        if tau_adaptive:
            h = 2.0 * hw / tau_coarse
            coarse = -hw + h * (np.arange(tau_coarse) + 0.5)
            c_ll = timing_ll(np.broadcast_to(coarse, (s_d, tau_coarse)))
            kept = c_ll >= c_ll.max(axis=1, keepdims=True) - tau_drop
            a = np.maximum(np.where(kept, coarse, np.inf).min(axis=1) - h, -hw)
            b = np.minimum(np.where(kept, coarse, -np.inf).max(axis=1) + h, hw)
            half = 0.5 * (b - a)[:, None]
            offsets = 0.5 * (a + b)[:, None] + half * gl_x[None, :]
            log_w_tau = np.log(half * gl_w[None, :] / (2.0 * hw))
        t_ll_mat = timing_ll(offsets)
        # Integrate out tau_k with Jeffreys weights for each dimensionless point:
        lw_mat = t_ll_mat + log_w_tau
        max_row = np.max(lw_mat, axis=1, keepdims=True)
        timing_marg_ll[k_idx] = max_row[:, 0] + np.log(
            np.sum(np.exp(lw_mat - max_row), axis=1)
        )

        # Posterior over lam0 = 1 / tau for this tree (marginalizing dimless_pts):
        joint_lw = (
            shape_ll[k_idx, :, None] + t_ll_mat + log_w_dimless[:, None] + log_w_tau
        ).reshape(-1)
        m_j = float(np.max(joint_lw))
        w_j = np.exp(joint_lw - m_j)
        w_j /= float(np.sum(w_j))
        lam0_vals = (1.0 / (tau_hat * np.exp(offsets))).reshape(-1)
        lam0_post_mean[k_idx] = float(np.sum(w_j * lam0_vals))
        lam0_post_ci05[k_idx] = _weighted_quantile(lam0_vals, w_j, 0.05)
        lam0_post_ci95[k_idx] = _weighted_quantile(lam0_vals, w_j, 0.95)

    return {
        "dimless_pts": dimless_pts,
        "log_w_dimless": log_w_dimless,
        "shape_ll": shape_ll,  # (K, S_d)
        "timing_marg_ll": timing_marg_ll,  # (K, S_d)
        "total_marg_ll": shape_ll + timing_marg_ll,  # (K, S_d)
        "lam0_mean": lam0_post_mean,
        "lam0_ci05": lam0_post_ci05,
        "lam0_ci95": lam0_post_ci95,
    }


# ======================================================================
# Experiment M1 & M2: Synthetic Controls, 4-Way Model Selection, Clock Warps
# ======================================================================


def run_experiment_m1_m2(
    shape_models: dict[str, ConditionalFarmratsPointer | None],
    timing_models: dict[str, ConditionalTimingDecoder],
    crbd_shape_ctrl: ConditionalFarmratsPointer,
    datasets: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    print("\n=== Experiment M1: Gate G1 Control, 4-Way Model Selection & Recovery ===")

    # 1. Gate G1 Control: KL(CRBD_trained_shape || exact Yule) on held-out CRBD trees.
    crbd_test_tts = datasets["CRBD"]["test_tts"]
    crbd_test_th = datasets["CRBD"]["test_thetas"][:, :-1]
    yule_zero = ConditionalFarmratsPointer(crbd_shape_ctrl.config).to(
        crbd_shape_ctrl.current_device()
    )
    yule_zero.eval()
    kl_crbd = per_event_kl_divergence(
        crbd_shape_ctrl,
        crbd_test_th[:50],
        yule_zero,
        crbd_test_th[:50],
        [t.seq for t in crbd_test_tts[:50]],
        n_bins=10,
    )
    print(
        f"  [Gate G1 Control] KL(CRBD_shape || Yule) = {kl_crbd.mean_tree_kl_total:.4f} nats/tree "
        f"(~{kl_crbd.mean_tree_kl_total / 250.0:.6f} nats/event; theoretical exact = 0)"
    )

    # 2. 4-Way Model Selection & Parameter Recovery on held-out test sets (100 trees/model).
    all_tts: list[Timetree] = []
    true_labels: list[str] = []
    n_per = len(datasets["CRBD"]["test_tts"])
    for m in MACRO_MODELS:
        all_tts.extend(datasets[m]["test_tts"])
        true_labels.extend([m] * n_per)

    ev_full = np.zeros((len(all_tts), len(MACRO_MODELS)), dtype=np.float64)
    ev_shape = np.zeros((len(all_tts), len(MACRO_MODELS)), dtype=np.float64)
    evals: dict[str, dict[str, Any]] = {}
    for m_idx, m in enumerate(MACRO_MODELS):
        ev = evaluate_macro_model_on_trees(
            m, shape_models[m], timing_models[m], all_tts, seed=42 + m_idx
        )
        evals[m] = ev
        for i in range(len(all_tts)):
            ev_full[i, m_idx] = summarize_weighted(
                ev["dimless_pts"], ev["total_marg_ll"][i], ev["log_w_dimless"]
            )["log_evidence"]
            ev_shape[i, m_idx] = summarize_weighted(
                ev["dimless_pts"], ev["shape_ll"][i], ev["log_w_dimless"]
            )["log_evidence"]

    def _cm_acc(ev_mat: np.ndarray) -> dict[str, Any]:
        cm = np.zeros((4, 4), dtype=int)
        idx_map = {m: i for i, m in enumerate(MACRO_MODELS)}
        preds = [MACRO_MODELS[int(i)] for i in np.argmax(ev_mat, axis=1)]
        for t, p in zip(true_labels, preds, strict=True):
            cm[idx_map[t], idx_map[p]] += 1
        acc = float(np.trace(cm) / cm.sum())
        per_c = {
            m: float(cm[i, i] / max(1, cm[i].sum())) for i, m in enumerate(MACRO_MODELS)
        }
        return {
            "accuracy": acc,
            "per_class_accuracy": per_c,
            "confusion_matrix": cm.tolist(),
        }

    ms_full = _cm_acc(ev_full)
    # For shape-only, also report 3-way (Homogeneous {CRBD,DD} vs. Protracted vs. ClaDS) accuracy!
    hom_ev = np.maximum(ev_shape[:, 0], ev_shape[:, 1])  # identical (exact Yule)
    ev_shape_3way = np.stack([hom_ev, ev_shape[:, 2], ev_shape[:, 3]], axis=1)
    true_3way = ["Homog" if t in ("CRBD", "DD") else t for t in true_labels]
    pred_3way = [
        ["Homog", "Protracted", "ClaDS"][int(i)]
        for i in np.argmax(ev_shape_3way, axis=1)
    ]
    acc_shape_3way = float(
        np.mean([t == p for t, p in zip(true_3way, pred_3way, strict=True)])
    )
    clads_det_shape = float(
        np.mean(
            [
                p == "ClaDS"
                for t, p in zip(true_3way, pred_3way, strict=True)
                if t == "ClaDS"
            ]
        )
    )

    print(
        f"  [4-Way Model Selection, {len(all_tts)} trees] Full Timetree: {ms_full['accuracy'] * 100:.1f}% "
        f"(CRBD={ms_full['per_class_accuracy']['CRBD'] * 100:.0f}%, "
        f"DD={ms_full['per_class_accuracy']['DD'] * 100:.0f}%, "
        f"Prot={ms_full['per_class_accuracy']['Protracted'] * 100:.0f}%, "
        f"ClaDS={ms_full['per_class_accuracy']['ClaDS'] * 100:.0f}%)"
    )
    print(
        f"  [Ranked-Shape-Only 3-Way (Homog/Prot/ClaDS)] Acc={acc_shape_3way * 100:.1f}% "
        f"(ClaDS recall={clads_det_shape * 100:.1f}%)"
    )

    # Parameter recovery per true model class.
    recovery: dict[str, dict[str, Any]] = {}
    for m_idx, m in enumerate(MACRO_MODELS):
        sl = slice(m_idx * n_per, (m_idx + 1) * n_per)
        ev = evals[m]
        yt_all = datasets[m]["test_thetas"]
        pts = ev["dimless_pts"]
        lw = ev["log_w_dimless"]
        d_dim = pts.shape[1]

        means_f = np.zeros((n_per, d_dim))
        ci05_f = np.zeros((n_per, d_dim))
        ci95_f = np.zeros((n_per, d_dim))
        means_s = np.zeros((n_per, d_dim))
        ci05_s = np.zeros((n_per, d_dim))
        ci95_s = np.zeros((n_per, d_dim))
        for i in range(n_per):
            sf = summarize_weighted(pts, ev["total_marg_ll"][sl][i], lw)
            means_f[i], ci05_f[i], ci95_f[i] = sf["mean"], sf["ci_05"], sf["ci_95"]
            ss = summarize_weighted(pts, ev["shape_ll"][sl][i], lw)
            means_s[i], ci05_s[i], ci95_s[i] = ss["mean"], ss["ci_05"], ss["ci_95"]

        recovery[m] = {}
        for j, pname in enumerate(MACRO_SPECS[m]["dimless_names"]):
            yt = yt_all[:, j]
            rf = regression_metrics(yt, means_f[:, j], ci05_f[:, j], ci95_f[:, j])
            rs = regression_metrics(yt, means_s[:, j], ci05_s[:, j], ci95_s[:, j])
            recovery[m][pname] = {"full_timetree": rf, "shape_only": rs}
            print(
                f"  [{m:10s} {pname:12s}] Full: RMSE={rf['rmse']:.3f}, r={rf['r']:.3f}, "
                f"CI90={rf['ci90_coverage'] * 100:.0f}% | "
                f"Shape: RMSE={rs['rmse']:.3f}, r={rs['r']:.3f}"
            )
        # Also evaluate lam0 (true = 1.0 on unit-rate test set)
        r_lam = regression_metrics(
            np.ones(n_per),
            ev["lam0_mean"][sl],
            ev["lam0_ci05"][sl],
            ev["lam0_ci95"][sl],
        )
        recovery[m]["lam0"] = {"full_timetree": r_lam}

    # 3. Experiment M2: Fossil-calibration clock-warp stress test on 50 ClaDS test trees.
    print(
        "\n=== Experiment M2: Fossil-Calibration Clock-Warp Stress Test (50 ClaDS trees) ==="
    )
    clads_sub = datasets["ClaDS"]["test_tts"][:50]
    clads_th_sub = datasets["ClaDS"]["test_thetas"][:50]
    warp_results: dict[str, Any] = {}
    for wname, wfn in [
        ("identity", None),
        ("power_0.5", power_clock_warp(0.5)),
        ("power_2.0", power_clock_warp(2.0)),
    ]:
        w_tts = (
            clads_sub
            if wfn is None
            else [warp_isochronous_timetree(t, wfn) for t in clads_sub]
        )
        ev_w_full = np.zeros((50, 4))
        ev_w_shape = np.zeros((50, 4))
        sig_f = np.zeros(50)
        sig_s = np.zeros(50)
        for m_idx, m in enumerate(MACRO_MODELS):
            ev = evaluate_macro_model_on_trees(
                m, shape_models[m], timing_models[m], w_tts, seed=88 + m_idx
            )
            for i in range(50):
                sf = summarize_weighted(
                    ev["dimless_pts"], ev["total_marg_ll"][i], ev["log_w_dimless"]
                )
                ss = summarize_weighted(
                    ev["dimless_pts"], ev["shape_ll"][i], ev["log_w_dimless"]
                )
                ev_w_full[i, m_idx] = sf["log_evidence"]
                ev_w_shape[i, m_idx] = ss["log_evidence"]
                if m == "ClaDS":
                    sig_f[i] = sf["mean"][0]
                    sig_s[i] = ss["mean"][0]
        full_clads_recall = float(np.mean(np.argmax(ev_w_full, axis=1) == 3))
        shape_clads_recall = float(np.mean(np.argmax(ev_w_shape, axis=1) == 3))
        m_sf = regression_metrics(clads_th_sub[:, 0], sig_f)
        m_ss = regression_metrics(clads_th_sub[:, 0], sig_s)
        warp_results[wname] = {
            "full_clads_recall": full_clads_recall,
            "shape_clads_recall": shape_clads_recall,
            "full_sigma_r": m_sf["r"],
            "full_sigma_rmse": m_sf["rmse"],
            "shape_sigma_r": m_ss["r"],
            "shape_sigma_rmse": m_ss["rmse"],
        }
        print(
            f"  [{wname:10s}] ClaDS recall: Full={full_clads_recall * 100:.0f}% | "
            f"Shape={shape_clads_recall * 100:.0f}% || "
            f"sigma r: Full={m_sf['r']:.3f} (RMSE={m_sf['rmse']:.3f}) | "
            f"Shape={m_ss['r']:.3f} (RMSE={m_ss['rmse']:.3f})"
        )

    return {
        "gate_g1_crbd_kl_nats_per_tree": kl_crbd.mean_tree_kl_total,
        "model_selection_full_4way": ms_full,
        "model_selection_shape_3way_acc": acc_shape_3way,
        "clads_shape_recall": clads_det_shape,
        "parameter_recovery": recovery,
        "M2_clock_warp": warp_results,
    }


# ======================================================================
# Experiment M3: Empirical Clades of de-la-Pena2026-dz (Eucalypts, Conifers, Cetaceans)
# ======================================================================


def run_experiment_m3_de_la_pena(
    shape_models: dict[str, ConditionalFarmratsPointer | None],
    timing_models: dict[str, ConditionalTimingDecoder],
) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n=== Experiment M3: Resolving de-la-Pena2026-dz Empirical Clades ===")
    clade_names = ("cetaceans", "conifers", "eucalypts")
    tts: list[Timetree] = []
    for cname in clade_names:
        nwk = (DEEP_BD_EMPIRICAL_DIR / f"{cname}.nwk").read_text().strip()
        tts.append(newick_to_isochronous_timetree(nwk, rng=np.random.default_rng(0)))

    # Evaluate all 4 models on the 3 empirical trees (24 tau nodes for high accuracy).
    evals: dict[str, dict[str, Any]] = {}
    for m_idx, m in enumerate(MACRO_MODELS):
        evals[m] = evaluate_macro_model_on_trees(
            m, shape_models[m], timing_models[m], tts, tau_grid=24, seed=77 + m_idx
        )

    rng = np.random.default_rng(2026)
    results: dict[str, Any] = {}
    ppc_plot_data: dict[str, Any] = {}

    for i, cname in enumerate(clade_names):
        tt = tts[i]
        emp_colless = colless_index(tt.seq, normalized=True)
        emp_sackin = sackin_index(tt.seq, normalized=True)
        emp_gamma = pybus_harvey_gamma(tt)

        ev_full_map: dict[str, float] = {}
        ev_shape_map: dict[str, float] = {}
        for m in MACRO_MODELS:
            ev = evals[m]
            ev_full_map[m] = summarize_weighted(
                ev["dimless_pts"], ev["total_marg_ll"][i], ev["log_w_dimless"]
            )["log_evidence"]
            ev_shape_map[m] = summarize_weighted(
                ev["dimless_pts"], ev["shape_ll"][i], ev["log_w_dimless"]
            )["log_evidence"]

        best_full = max(ev_full_map, key=lambda k: ev_full_map[k])
        best_shape = max(("CRBD", "Protracted", "ClaDS"), key=lambda k: ev_shape_map[k])
        bf_clads_vs_hom_full = ev_full_map["ClaDS"] - max(
            ev_full_map["CRBD"], ev_full_map["DD"]
        )
        bf_clads_vs_hom_shape = ev_shape_map["ClaDS"] - ev_shape_map["CRBD"]

        # ClaDS full-timetree and shape-only posteriors:
        ev_c = evals["ClaDS"]
        post_c_full = summarize_weighted(
            ev_c["dimless_pts"], ev_c["total_marg_ll"][i], ev_c["log_w_dimless"]
        )
        post_c_shape = summarize_weighted(
            ev_c["dimless_pts"], ev_c["shape_ll"][i], ev_c["log_w_dimless"]
        )

        # Posterior predictive Colless check: 60 simulated trees from homogeneous CRBD vs ClaDS posterior!
        ppc_hom = [
            colless_index(simulate_crbd(1.0, 0.2, tt.n_tips, rng=rng).seq)
            for _ in range(60)
        ]
        ppc_clads = []
        sig_hat, alp_hat, eps_hat = [float(x) for x in post_c_full["mean"]]
        for _ in range(60):
            try:
                sim_c = simulate_clads(
                    1.0, sig_hat, alp_hat, min(0.7, eps_hat), tt.n_tips, rng=rng
                )
                ppc_clads.append(colless_index(sim_c.seq))
            except RuntimeError:
                continue
        hom_q025, hom_q975 = (
            float(np.quantile(ppc_hom, 0.025)),
            float(np.quantile(ppc_hom, 0.975)),
        )
        cl_q025, cl_q975 = (
            float(np.quantile(ppc_clads, 0.025)),
            float(np.quantile(ppc_clads, 0.975)),
        )
        hom_pass = hom_q025 <= emp_colless <= hom_q975
        clads_pass = cl_q025 <= emp_colless <= cl_q975

        # Per-event KL localization: KL(ClaDS || Yule) along normalized depth i/m!
        yule_zero = ConditionalFarmratsPointer(shape_models["ClaDS"].config).to(  # type: ignore[union-attr]
            shape_models["ClaDS"].current_device()  # type: ignore[union-attr]
        )
        yule_zero.eval()
        kl_loc = per_event_kl_divergence(
            shape_models["ClaDS"],  # type: ignore[arg-type]
            post_c_full["mean"],
            yule_zero,
            post_c_full["mean"],
            [tt.seq],
            n_bins=15,
        )

        results[cname] = {
            "n_tips": tt.n_tips,
            "crown_height": float(np.sum(tt.waiting_times)),
            "empirical_colless": emp_colless,
            "empirical_sackin": emp_sackin,
            "empirical_gamma": emp_gamma,
            "log_evidence_full": ev_full_map,
            "log_evidence_shape": ev_shape_map,
            "best_model_full": best_full,
            "best_model_shape": best_shape,
            "log_bf_clads_vs_best_homog_full": bf_clads_vs_hom_full,
            "log_bf_clads_vs_homog_shape": bf_clads_vs_hom_shape,
            "clads_posterior_full": {
                "sigma": [
                    float(post_c_full["mean"][0]),
                    float(post_c_full["ci_05"][0]),
                    float(post_c_full["ci_95"][0]),
                ],
                "alpha": [
                    float(post_c_full["mean"][1]),
                    float(post_c_full["ci_05"][1]),
                    float(post_c_full["ci_95"][1]),
                ],
                "turnover": [
                    float(post_c_full["mean"][2]),
                    float(post_c_full["ci_05"][2]),
                    float(post_c_full["ci_95"][2]),
                ],
                "lam0": [
                    float(ev_c["lam0_mean"][i]),
                    float(ev_c["lam0_ci05"][i]),
                    float(ev_c["lam0_ci95"][i]),
                ],
            },
            "clads_posterior_shape": {
                "sigma": [
                    float(post_c_shape["mean"][0]),
                    float(post_c_shape["ci_05"][0]),
                    float(post_c_shape["ci_95"][0]),
                ],
                "alpha": [
                    float(post_c_shape["mean"][1]),
                    float(post_c_shape["ci_05"][1]),
                    float(post_c_shape["ci_95"][1]),
                ],
                "turnover": [
                    float(post_c_shape["mean"][2]),
                    float(post_c_shape["ci_05"][2]),
                    float(post_c_shape["ci_95"][2]),
                ],
            },
            "colless_ppc": {
                "homog_95_interval": [hom_q025, hom_q975],
                "homog_passes": hom_pass,
                "clads_95_interval": [cl_q025, cl_q975],
                "clads_passes": clads_pass,
            },
            "kl_clads_vs_yule_nats": kl_loc.mean_tree_kl_total,
            "kl_bins": kl_loc.bin_centers.tolist(),
            "kl_by_bin": kl_loc.kl_offdiag_by_bin.tolist(),
        }
        ppc_plot_data[cname] = {
            "emp": emp_colless,
            "hom": np.asarray(ppc_hom),
            "clads": np.asarray(ppc_clads),
            "kl_bins": kl_loc.bin_centers,
            "kl_by_bin": kl_loc.kl_offdiag_by_bin,
        }
        print(
            f"  [{cname:9s} n={tt.n_tips:3d}] Best: Full={best_full} (logBF ClaDS/Hom={bf_clads_vs_hom_full:+.1f}) | "
            f"Shape={best_shape} (logBF={bf_clads_vs_hom_shape:+.1f})"
        )
        print(
            f"    ClaDS Full:  sigma={sig_hat:.2f} [{post_c_full['ci_05'][0]:.2f},{post_c_full['ci_95'][0]:.2f}], "
            f"alpha={alp_hat:.2f}, eps={eps_hat:.2f} | "
            f"Shape-only: sigma={post_c_shape['mean'][0]:.2f}, alpha={post_c_shape['mean'][1]:.2f}"
        )
        print(
            f"    Colless PPC: emp={emp_colless:.4f} | Homog 95%=[{hom_q025:.4f},{hom_q975:.4f}] (pass={hom_pass}) | "
            f"ClaDS 95%=[{cl_q025:.4f},{cl_q975:.4f}] (pass={clads_pass})"
        )

    return results, ppc_plot_data


# ======================================================================
# Experiment M4: Multi-Clade Pooling Across All 42 Jetz Bird Families (Maliet 2018/2019)
# ======================================================================


def run_experiment_m4_birds(
    shape_models: dict[str, ConditionalFarmratsPointer | None],
    timing_models: dict[str, ConditionalTimingDecoder],
) -> tuple[dict[str, Any], dict[str, Any]]:
    print(
        "\n=== Experiment M4: Multi-Clade Pooling Across 42 Jetz Bird Clades (Maliet 2018/2019) ==="
    )
    clade_names: list[str] = []
    tts: list[Timetree] = []
    maliet_maps: list[list[float]] = []  # [sigma, alpha, eps, lam0]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with zipfile.ZipFile(CLADS_BIRDS_ZIP) as zf:
            for fname in sorted(n for n in zf.namelist() if n.endswith(".Rdata")):
                conv = rdata.conversion.convert(rdata.parser.parse_data(zf.read(fname)))
                tr = conv["tree"]
                maps = conv["MAPS"]
                root = r_phylo_to_tree(
                    tr["edge"], tr["edge.length"], list(tr["tip.label"])
                )
                tt = tree_to_isochronous_timetree(root, rng=np.random.default_rng(0))
                clade_names.append(fname[:-6])
                tts.append(tt)
                maliet_maps.append(
                    [float(maps[0]), float(maps[1]), float(maps[2]), float(maps[3])]
                )

    maliet_arr = np.asarray(maliet_maps, dtype=np.float64)  # (42, 4)
    n_clades = len(tts)

    evals: dict[str, dict[str, Any]] = {}
    for m_idx, m in enumerate(MACRO_MODELS):
        evals[m] = evaluate_macro_model_on_trees(
            m, shape_models[m], timing_models[m], tts, tau_grid=20, seed=123 + m_idx
        )

    # 1. Per-clade model selection & ClaDS2 comparison against published Maliet MCMC MAPs!
    ev_c = evals["ClaDS"]
    pts_c = ev_c["dimless_pts"]
    lw_c = ev_c["log_w_dimless"]

    per_clade_full = np.zeros((n_clades, 4))  # sigma, alpha, eps, lam0
    per_clade_shape = np.zeros((n_clades, 3))
    best_full_counts = {m: 0 for m in MACRO_MODELS}
    best_shape_counts = {"CRBD": 0, "Protracted": 0, "ClaDS": 0}
    per_clade_rows: list[dict[str, Any]] = []

    for i in range(n_clades):
        ev_f = {
            m: summarize_weighted(
                evals[m]["dimless_pts"],
                evals[m]["total_marg_ll"][i],
                evals[m]["log_w_dimless"],
            )["log_evidence"]
            for m in MACRO_MODELS
        }
        ev_s = {
            m: summarize_weighted(
                evals[m]["dimless_pts"],
                evals[m]["shape_ll"][i],
                evals[m]["log_w_dimless"],
            )["log_evidence"]
            for m in ("CRBD", "Protracted", "ClaDS")
        }
        bf = max(ev_f, key=lambda k: ev_f[k])
        bs = max(ev_s, key=lambda k: ev_s[k])
        best_full_counts[bf] += 1
        best_shape_counts[bs] += 1

        pf = summarize_weighted(pts_c, ev_c["total_marg_ll"][i], lw_c)
        ps = summarize_weighted(pts_c, ev_c["shape_ll"][i], lw_c)
        per_clade_full[i, :3] = pf["mean"]
        per_clade_full[i, 3] = ev_c["lam0_mean"][i]
        per_clade_shape[i] = ps["mean"]

        per_clade_rows.append(
            {
                "clade": clade_names[i],
                "n_tips": tts[i].n_tips,
                "best_full": bf,
                "best_shape": bs,
                "maliet_clads2_map": maliet_arr[i].tolist(),
                "farmrats_full_mean": per_clade_full[i].tolist(),
                "farmrats_shape_mean": per_clade_shape[i].tolist(),
            }
        )

    # 2. Exact 42-clade pooled Bayes factors & global avian diversification posterior!
    pooled_ev_full: dict[str, float] = {}
    pooled_ev_shape: dict[str, float] = {}
    for m in MACRO_MODELS:
        ev = evals[m]
        pooled_ev_full[m] = summarize_weighted(
            ev["dimless_pts"], ev["total_marg_ll"].sum(axis=0), ev["log_w_dimless"]
        )["log_evidence"]
        pooled_ev_shape[m] = summarize_weighted(
            ev["dimless_pts"], ev["shape_ll"].sum(axis=0), ev["log_w_dimless"]
        )["log_evidence"]

    pooled_clads_full = summarize_weighted(
        pts_c, ev_c["total_marg_ll"].sum(axis=0), lw_c
    )
    pooled_clads_shape = summarize_weighted(pts_c, ev_c["shape_ll"].sum(axis=0), lw_c)

    # Correlation with published Maliet ClaDS2 MCMC MAPs across all 42 bird clades:
    r_sigma = float(np.corrcoef(maliet_arr[:, 0], per_clade_full[:, 0])[0, 1])
    r_alpha = float(np.corrcoef(maliet_arr[:, 1], per_clade_full[:, 1])[0, 1])
    r_lam0 = float(
        np.corrcoef(np.log(maliet_arr[:, 3]), np.log(per_clade_full[:, 3]))[0, 1]
    )
    r_sigma_shape = float(np.corrcoef(maliet_arr[:, 0], per_clade_shape[:, 0])[0, 1])

    print(
        f"  [Per-clade best model, 42 clades] Full: {best_full_counts} | Shape-only: {best_shape_counts}"
    )
    print(
        f"  [42-clade correlation vs. Maliet ClaDS2 MCMC MAPs] "
        f"sigma r={r_sigma:.3f} (shape-only r={r_sigma_shape:.3f}), "
        f"alpha r={r_alpha:.3f}, log(lam0) r={r_lam0:.3f}"
    )
    print(
        "  [Exact 42-Clade Pooled Log-Evidence] Full: "
        + ", ".join(f"{m}={pooled_ev_full[m]:.1f}" for m in MACRO_MODELS)
    )
    print(
        "  [Exact 42-Clade Pooled Log-Evidence] Shape-only: "
        + ", ".join(
            f"{m}={pooled_ev_shape[m]:.1f}" for m in ("CRBD", "Protracted", "ClaDS")
        )
    )
    print(
        f"  [42-Clade Pooled ClaDS Posterior] "
        f"Full: sigma={pooled_clads_full['mean'][0]:.3f} [{pooled_clads_full['ci_05'][0]:.3f},{pooled_clads_full['ci_95'][0]:.3f}], "
        f"alpha={pooled_clads_full['mean'][1]:.3f} [{pooled_clads_full['ci_05'][1]:.3f},{pooled_clads_full['ci_95'][1]:.3f}], "
        f"eps={pooled_clads_full['mean'][2]:.3f}"
    )
    print(
        f"  [42-Clade Pooled ClaDS Posterior] "
        f"Shape-only: sigma={pooled_clads_shape['mean'][0]:.3f} [{pooled_clads_shape['ci_05'][0]:.3f},{pooled_clads_shape['ci_95'][0]:.3f}], "
        f"alpha={pooled_clads_shape['mean'][1]:.3f} [{pooled_clads_shape['ci_05'][1]:.3f},{pooled_clads_shape['ci_95'][1]:.3f}]"
    )
    print(
        f"  [Maliet 42-Clade Median MCMC MAP] "
        f"sigma={np.median(maliet_arr[:, 0]):.3f}, alpha={np.median(maliet_arr[:, 1]):.3f}, eps={np.median(maliet_arr[:, 2]):.3f}"
    )

    summary = {
        "n_clades": n_clades,
        "per_clade_best_full_counts": best_full_counts,
        "per_clade_best_shape_counts": best_shape_counts,
        "correlation_vs_maliet_mcmc": {
            "sigma_full_r": r_sigma,
            "sigma_shape_only_r": r_sigma_shape,
            "alpha_full_r": r_alpha,
            "log_lam0_full_r": r_lam0,
        },
        "pooled_log_evidence_full": pooled_ev_full,
        "pooled_log_evidence_shape": pooled_ev_shape,
        "pooled_clads_full": {
            "mean": pooled_clads_full["mean"].tolist(),
            "ci_05": pooled_clads_full["ci_05"].tolist(),
            "ci_95": pooled_clads_full["ci_95"].tolist(),
        },
        "pooled_clads_shape": {
            "mean": pooled_clads_shape["mean"].tolist(),
            "ci_05": pooled_clads_shape["ci_05"].tolist(),
            "ci_95": pooled_clads_shape["ci_95"].tolist(),
        },
        "maliet_median_map": np.median(maliet_arr, axis=0).tolist(),
        "per_clade": per_clade_rows,
    }
    plot_cache = {
        "maliet": maliet_arr,
        "farmrats_full": per_clade_full,
        "farmrats_shape": per_clade_shape,
        "clade_names": clade_names,
    }
    return summary, plot_cache


# ======================================================================
# Experiment M5: Nested Shape-vs.-Timing Fisher Decomposition
# ======================================================================


def run_experiment_m5_fisher(
    shape_models: dict[str, ConditionalFarmratsPointer | None],
    timing_models: dict[str, ConditionalTimingDecoder],
    *,
    n_trees: int = 40,
    seed: int = 404,
) -> dict[str, Any]:
    print(
        f"\n=== Experiment M5: Nested Shape-vs.-Timing Fisher Decomposition ({n_trees} trees/model) ==="
    )
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {}

    for m_name, theta_true, names, sim_fn in [
        (
            "Protracted",
            np.array([0.25, 0.50, 1.0], dtype=np.float64),
            ("turnover", "comp_ratio", "tau"),
            lambda n: simulate_protracted(1.0, 0.25, 0.50, n, rng=rng),
        ),
        (
            "ClaDS",
            np.array([0.55, 0.70, 0.15, 1.0], dtype=np.float64),
            ("sigma", "alpha_clads", "turnover", "tau"),
            lambda n: simulate_clads(1.0, 0.55, 0.70, 0.15, n, rng=rng),
        ),
    ]:
        sm = shape_models[m_name]
        assert sm is not None
        joint = ShapeFirstTimetreeModel(
            sm,
            timing_models[m_name],
            shape_param_indices=tuple(range(len(names) - 1)),
        )
        tts = [sim_fn(int(rng.integers(150, 351))) for _ in range(n_trees)]
        nf = nested_fisher_decomposition(joint, tts, theta_true)
        out[m_name] = {
            "param_names": list(names),
            "diag_fisher_shape": np.diag(nf.fisher_shape).tolist(),
            "diag_fisher_timing": np.diag(nf.fisher_timing).tolist(),
            "shape_fraction": nf.shape_fraction_diag.tolist(),
            "timing_fraction": (1.0 - nf.shape_fraction_diag).tolist(),
        }
        print(f"  [{m_name:10s}] Nested Fisher Information (Shape % vs Timing %):")
        for j, pname in enumerate(names):
            sf = 100.0 * nf.shape_fraction_diag[j]
            print(
                f"    {pname:12s}: Shape={nf.fisher_shape[j, j]:8.2f} ({sf:5.1f}%) | "
                f"Timing={nf.fisher_timing[j, j]:8.2f} ({100.0 - sf:5.1f}%)"
            )
    return out


# ======================================================================
# Plotting
# ======================================================================


def make_trophy_a_plots(
    plots_dir: Path,
    m1_res: dict[str, Any],
    m3_ppc: dict[str, Any],
    m4_cache: dict[str, Any],
    m4_summary: dict[str, Any],
    m5_res: dict[str, Any],
) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. de-la-Pena2026-dz Colless PPC resolution + per-event KL localization
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2))
    for col, (cname, title) in enumerate(
        [
            ("cetaceans", "Cetaceans (n=87)"),
            ("conifers", "Conifers (n=489)"),
            ("eucalypts", "Eucalypts (n=674)"),
        ]
    ):
        d = m3_ppc[cname]
        ax_top = axes[0, col]
        ax_top.hist(
            d["hom"],
            bins=15,
            alpha=0.55,
            color="#7570b3",
            density=True,
            label="Homogeneous (CRBD)",
        )
        ax_top.hist(
            d["clads"],
            bins=15,
            alpha=0.55,
            color="#1b9e77",
            density=True,
            label="ClaDS posterior",
        )
        ax_top.axvline(
            d["emp"],
            color="#d95f02",
            lw=2.5,
            ls="--",
            label=f"Empirical ({d['emp']:.3f})",
        )
        ax_top.set_title(f"{title}\nColless Balance Adequacy")
        ax_top.set_xlabel("Normalized Colless Index")
        ax_top.set_ylabel("Density")
        ax_top.grid(alpha=0.3)
        if col == 0:
            ax_top.legend(frameon=True, fontsize=8)

        ax_bot = axes[1, col]
        ax_bot.fill_between(
            d["kl_bins"], 0, d["kl_by_bin"], color="#e7298a", alpha=0.45
        )
        ax_bot.plot(d["kl_bins"], d["kl_by_bin"], color="#980043", lw=2.0)
        ax_bot.set_title(f"{title}\nPer-Event KL(ClaDS $\\|$ Yule)")
        ax_bot.set_xlabel("Normalized Speciation Depth $i / (n - 1)$")
        ax_bot.set_ylabel("KL per Event (nats)")
        ax_bot.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "trophy_a_de_la_pena_resolution.png", dpi=180)
    plt.close(fig)

    # 2. 42 Jetz Bird Clades: FARMRATS-SBI vs Published Maliet ClaDS2 MCMC MAPs
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    mal = m4_cache["maliet"]
    ff = m4_cache["farmrats_full"]
    fs = m4_cache["farmrats_shape"]

    axes[0].scatter(
        mal[:, 0], ff[:, 0], s=32, color="#1b9e77", alpha=0.8, label="Full Timetree"
    )
    axes[0].scatter(
        mal[:, 0],
        fs[:, 0],
        s=26,
        color="#d95f02",
        marker="^",
        alpha=0.65,
        label="Shape-Only",
    )
    axes[0].plot([0, 0.9], [0, 0.9], "k--", lw=1.2)
    axes[0].set_xlabel("Maliet et al. ClaDS2 MCMC MAP $\\sigma$")
    axes[0].set_ylabel("FARMRATS-SBI Posterior Mean $\\sigma$")
    axes[0].set_title(
        f"42 Jetz Bird Clades: Rate Variance $\\sigma$\n"
        f"(Full $r={m4_summary['correlation_vs_maliet_mcmc']['sigma_full_r']:.2f}$, "
        f"Shape $r={m4_summary['correlation_vs_maliet_mcmc']['sigma_shape_only_r']:.2f}$)"
    )
    axes[0].legend(frameon=True, fontsize=8.5)
    axes[0].grid(alpha=0.3)

    axes[1].scatter(mal[:, 1], ff[:, 1], s=32, color="#1b9e77", alpha=0.8)
    axes[1].plot([0.4, 1.05], [0.4, 1.05], "k--", lw=1.2)
    axes[1].set_xlabel("Maliet et al. ClaDS2 MCMC MAP $\\alpha$")
    axes[1].set_ylabel("FARMRATS-SBI Posterior Mean $\\alpha$")
    axes[1].set_title(
        f"42 Jetz Bird Clades: Shift Trend $\\alpha$\n"
        f"($r={m4_summary['correlation_vs_maliet_mcmc']['alpha_full_r']:.2f}$)"
    )
    axes[1].grid(alpha=0.3)

    axes[2].scatter(
        np.log10(mal[:, 3]), np.log10(ff[:, 3]), s=32, color="#386cb0", alpha=0.8
    )
    lo = min(float(np.log10(mal[:, 3]).min()), float(np.log10(ff[:, 3]).min()))
    hi = max(float(np.log10(mal[:, 3]).max()), float(np.log10(ff[:, 3]).max()))
    axes[2].plot([lo, hi], [lo, hi], "k--", lw=1.2)
    axes[2].set_xlabel("Maliet et al. $\\log_{10}(\\lambda_0)$")
    axes[2].set_ylabel("FARMRATS-SBI $\\log_{10}(\\lambda_0)$")
    axes[2].set_title(
        f"42 Jetz Bird Clades: Initial Rate $\\lambda_0$\n"
        f"($r={m4_summary['correlation_vs_maliet_mcmc']['log_lam0_full_r']:.2f}$)"
    )
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "trophy_a_birds_42_clades.png", dpi=180)
    plt.close(fig)

    # 3. 4-Way confusion + Clock-Warp + Nested Fisher Decomposition
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2))
    cm = np.asarray(m1_res["model_selection_full_4way"]["confusion_matrix"])
    im = axes[0].imshow(cm, cmap="Blues")
    for i in range(4):
        for j in range(4):
            axes[0].text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() * 0.55 else "black",
                fontweight="bold",
            )
    axes[0].set_xticks(range(4), MACRO_MODELS, rotation=20)
    axes[0].set_yticks(range(4), MACRO_MODELS)
    axes[0].set_title(
        f"4-Way Model Selection\n(Acc={100 * m1_res['model_selection_full_4way']['accuracy']:.1f}%)"
    )
    plt.colorbar(im, ax=axes[0], fraction=0.046)

    wkeys = ["identity", "power_0.5", "power_2.0"]
    wlbls = [
        "Identity\n($\\alpha=1$)",
        "Ancient expand\n($\\alpha=0.5$)",
        "Ancient compress\n($\\alpha=2.0$)",
    ]
    x = np.arange(3)
    axes[1].plot(
        x,
        [100 * m1_res["M2_clock_warp"][w]["shape_clads_recall"] for w in wkeys],
        "o-",
        lw=2.2,
        ms=7,
        color="#1b9e77",
        label="Ranked Shape (invariant)",
    )
    axes[1].plot(
        x,
        [100 * m1_res["M2_clock_warp"][w]["full_clads_recall"] for w in wkeys],
        "s-",
        lw=2.2,
        ms=7,
        color="#d95f02",
        label="Full Timetree",
    )
    axes[1].set_xticks(x, wlbls)
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("ClaDS Recall (%)")
    axes[1].set_title("Fossil-Calibration Clock-Warp Test")
    axes[1].legend(frameon=True, fontsize=8.5)
    axes[1].grid(alpha=0.3)

    # Nested Fisher bar chart
    ylabels, sh_p, tm_p = [], [], []
    for m_name in ("Protracted", "ClaDS"):
        d = m5_res[m_name]
        for j, pname in enumerate(d["param_names"]):
            ylabels.append(f"{m_name}: {pname}")
            sh_p.append(100.0 * d["shape_fraction"][j])
            tm_p.append(100.0 * d["timing_fraction"][j])
    yy = np.arange(len(ylabels))
    axes[2].barh(yy, sh_p, color="#1b9e77", alpha=0.85, label="Shape")
    axes[2].barh(yy, tm_p, left=sh_p, color="#386cb0", alpha=0.85, label="Timing")
    axes[2].set_yticks(yy, ylabels)
    axes[2].invert_yaxis()
    axes[2].set_xlim(0, 100)
    axes[2].set_xlabel("Share of Fisher Info (%)")
    axes[2].set_title("Nested Shape-vs.-Timing Fisher")
    axes[2].legend(frameon=True, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(plots_dir / "trophy_a_summary.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Trophy A Macroevolution Shape-First NLE."
    )
    parser.add_argument(
        "--out-dir", type=str, default="results/macroevolution_trophy_a"
    )
    parser.add_argument("--n-train", type=int, default=6000)
    parser.add_argument("--n-val", type=int, default=500)
    parser.add_argument("--n-test", type=int, default=100)
    parser.add_argument("--shape-epochs", type=int, default=15)
    parser.add_argument("--timing-epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--timing-batch-size", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--enc-layers", type=int, default=2)
    parser.add_argument("--dec-layers", type=int, default=2)
    parser.add_argument("--n-ensemble", type=int, default=1)
    parser.add_argument("--n-workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--seed", type=int, default=2028)
    parser.add_argument("--simulate-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    datasets = get_or_simulate_datasets(
        out_dir,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
        n_workers=args.n_workers,
        seed=args.seed,
    )
    if args.simulate_only:
        print("[Trophy A] --simulate-only finished cleanly.")
        return

    device = resolve_device(None)
    print(f"[Trophy A] Using device: {device}")
    shape_models, timing_models, crbd_shape_ctrl, train_meta = (
        get_or_train_macro_models(
            out_dir,
            datasets,
            shape_epochs=args.shape_epochs,
            timing_epochs=args.timing_epochs,
            batch_size=args.batch_size,
            timing_batch_size=args.timing_batch_size,
            d_model=args.d_model,
            num_layers=args.num_layers,
            enc_layers=args.enc_layers,
            dec_layers=args.dec_layers,
            n_ensemble=args.n_ensemble,
            seed=args.seed,
            device=device,
        )
    )

    m1_res = run_experiment_m1_m2(
        shape_models, timing_models, crbd_shape_ctrl, datasets
    )
    m3_res, m3_ppc = run_experiment_m3_de_la_pena(shape_models, timing_models)
    m4_res, m4_cache = run_experiment_m4_birds(shape_models, timing_models)
    m5_res = run_experiment_m5_fisher(
        shape_models, timing_models, n_trees=40, seed=args.seed + 404
    )

    make_trophy_a_plots(out_dir / "plots", m1_res, m3_ppc, m4_cache, m4_res, m5_res)

    full_summary = {
        "config": vars(args),
        "training": train_meta,
        "M1_M2_synthetic": m1_res,
        "M3_de_la_pena_empirical": m3_res,
        "M4_birds_42_clades": m4_res,
        "M5_nested_fisher": m5_res,
        "total_elapsed_seconds": time.perf_counter() - t_start,
    }
    summary_path = out_dir / "trophy_a_summary.json"
    summary_path.write_text(json.dumps(full_summary, indent=2))
    print(
        f"\n[Trophy A] Complete in {full_summary['total_elapsed_seconds']:.1f}s -> {summary_path}"
    )


if __name__ == "__main__":
    main()
