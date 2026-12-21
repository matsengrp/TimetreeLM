"""Track A: Ranked-shape TimetreeLM vs. PhyloDeep benchmark (n in [200, 500]).

Benchmarks pure ranked-tree-shape ConditionalShapeLM (zero branch-length
information) head-to-head against PhyloDeep (CNN-CBLV, FFNN-SS) and BEAST2 across:
  A1. Published Fig_3 300-tree benchmark: 3-way model selection (BD / BDEI / BDSS)
      and dimensionless parameter recovery (R_0, inc_ratio, X_SS, f_SS) with known p.
  A2. Global monotone clock-warp stress test (power warps alpha in {0.5, 1.0, 2.0}
      and piecewise 4x rate shift): bit-for-bit invariance vs. PhyloDeep degradation.
  A3. Multi-tree pooling (K in {1, 5, 20}): exact Bayesian log-likelihood pooling
      sum_k log P_phi(s_k | n_k, M, theta) vs. averaged PhyloDeep point estimates.
  A4. Additive per-event KL localization (BDSS vs. BD, BDEI vs. BD) decomposed into
      off-diagonal lineage-selection KL vs. diagonal branching-vs-sampling KL.

Usage:
    .venv/bin/python -m benchmarks.phylodeep_track_a
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks.phylodeep_bridge import (
    load_fig3_benchmark,
    load_supp_table5_model_selection,
    run_live_phylodeep_batch,
)
from timetreelm.conditional import (
    ConditionalShapeLM,
    ConditionalShapeLMConfig,
    EnsembleConditionalShapeLM,
)
from timetreelm.events import EventSequence
from timetreelm.phylodynamics import (
    PHYLODEEP_FRACTION_SS_BOUNDS,
    PHYLODEEP_INCUBATION_RATIO_BOUNDS,
    PHYLODEEP_INFECTIOUS_PERIOD_BOUNDS,
    PHYLODEEP_LARGE_TIPS,
    PHYLODEEP_R0_BOUNDS,
    PHYLODEEP_SAMPLING_PROBA_BOUNDS,
    PHYLODEEP_X_TRANSMISSION_BOUNDS,
    piecewise_clock_warp,
    power_clock_warp,
    simulate_bd,
    simulate_bdei,
    simulate_bdss,
    warp_newick,
)
from timetreelm.sbi import (
    evaluate_qmc_log_likelihood_matrix,
    load_conditional_checkpoint,
    per_event_kl_divergence,
    save_conditional_checkpoint,
    summarize_qmc_posterior,
    train_conditional_shape_lm,
)
from timetreelm.timetree import Timetree, simulated_to_timetree
from timetreelm.training import TrainConfig, resolve_device
from timetreelm.tree import newick_to_events

MODEL_NAMES = ("BD", "BDEI", "BDSS")

# Indices mapping full timetree theta (with infectious_period=1.0 at index 1)
# onto Track A's dimensionless shape theta.
SHAPE_PARAM_INDICES: dict[str, tuple[int, ...]] = {
    "BD": (0, 2),
    "BDEI": (0, 2, 3),
    "BDSS": (0, 2, 3, 4),
}


class _LegacyFarmrats2Unpickler(pickle.Unpickler):
    """Remap pre-rename ``farmrats2.*`` module paths onto ``timetreelm.*``."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "farmrats2" or module.startswith("farmrats2."):
            module = "timetreelm" + module[len("farmrats2") :]
        return super().find_class(module, name)


def load_pickle_compat(path: Path | str) -> Any:
    """Load a pickle written either before or after the farmrats2 -> timetreelm rename."""
    with open(path, "rb") as f:
        return _LegacyFarmrats2Unpickler(f).load()

# Model specifications for Track A (dimensionless parameters + known sampling_proba last).
MODEL_SPECS: dict[str, dict[str, Any]] = {
    "BD": {
        "theta_dim": 2,
        "param_names": ("R_0",),
        "free_indices": (0,),
        "free_bounds": (PHYLODEEP_R0_BOUNDS,),
        "qmc_samples": 128,
    },
    "BDEI": {
        "theta_dim": 3,
        "param_names": ("R_0", "inc_ratio"),
        "free_indices": (0, 1),
        "free_bounds": (PHYLODEEP_R0_BOUNDS, PHYLODEEP_INCUBATION_RATIO_BOUNDS),
        "qmc_samples": 256,
    },
    "BDSS": {
        "theta_dim": 4,
        "param_names": ("R_0", "x_transmission", "fraction_ss"),
        "free_indices": (0, 1, 2),
        "free_bounds": (
            PHYLODEEP_R0_BOUNDS,
            PHYLODEEP_X_TRANSMISSION_BOUNDS,
            PHYLODEEP_FRACTION_SS_BOUNDS,
        ),
        "qmc_samples": 512,
    },
}


# ======================================================================
# Parallel simulation workers (module-level for multiprocessing pickling)
# ======================================================================


def _sim_chunk_worker(
    args: tuple[str, int, int, int, int],
) -> tuple[list[Timetree], np.ndarray]:
    model_name, count, seed, min_tips, max_tips = args
    rng = np.random.default_rng(seed)
    tts: list[Timetree] = []
    thetas: list[list[float]] = []

    while len(tts) < count:
        n_tips = int(rng.integers(min_tips, max_tips + 1))
        r0 = float(rng.uniform(*PHYLODEEP_R0_BOUNDS))
        inf_p = 1.0
        p = float(rng.uniform(*PHYLODEEP_SAMPLING_PROBA_BOUNDS))
        try:
            if model_name == "BD":
                tr = simulate_bd(r0, inf_p, p, n_tips, rng=rng)
                th = [r0, inf_p, p]
            elif model_name == "BDEI":
                inc_r = float(rng.uniform(*PHYLODEEP_INCUBATION_RATIO_BOUNDS))
                tr = simulate_bdei(r0, inf_p, inc_r, p, n_tips, rng=rng)
                th = [r0, inf_p, inc_r, p]
            elif model_name == "BDSS":
                x_ss = float(rng.uniform(*PHYLODEEP_X_TRANSMISSION_BOUNDS))
                f_ss = float(rng.uniform(*PHYLODEEP_FRACTION_SS_BOUNDS))
                tr = simulate_bdss(r0, inf_p, x_ss, f_ss, p, n_tips, rng=rng)
                th = [r0, inf_p, x_ss, f_ss, p]
            else:
                raise ValueError(f"Unknown model {model_name}")
        except RuntimeError:
            continue
        tts.append(simulated_to_timetree(tr, include_root_stem=True))
        thetas.append(th)

    return tts, np.asarray(thetas, dtype=np.float32)


def simulate_training_split(
    model_name: str,
    n_train: int,
    n_val: int,
    *,
    seed: int,
    n_workers: int,
) -> dict[str, Any]:
    """Simulate full unit-timescale Timetrees for shared Track A / Track B caching."""
    total = n_train + n_val
    min_tips, max_tips = PHYLODEEP_LARGE_TIPS
    chunk_sizes = [total // n_workers] * n_workers
    for i in range(total % n_workers):
        chunk_sizes[i] += 1
    tasks = [
        (model_name, c, seed + 1009 * idx, min_tips, max_tips)
        for idx, c in enumerate(chunk_sizes)
        if c > 0
    ]
    all_tts: list[Timetree] = []
    all_th: list[np.ndarray] = []
    if n_workers <= 1:
        for t in tasks:
            tts, th = _sim_chunk_worker(t)
            all_tts.extend(tts)
            all_th.append(th)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for tts, th in pool.map(_sim_chunk_worker, tasks):
                all_tts.extend(tts)
                all_th.append(th)

    thetas_arr = np.concatenate(all_th, axis=0)
    return {
        "train_tts": all_tts[:n_train],
        "train_thetas": thetas_arr[:n_train],
        "val_tts": all_tts[n_train:],
        "val_thetas": thetas_arr[n_train:],
    }


def extract_shape_dataset(ds: dict[str, Any], model_name: str) -> dict[str, Any]:
    """Extract (train_seqs, train_thetas, val_seqs, val_thetas) from a shared or legacy cache."""
    if "train_tts" in ds:
        shape_idx = list(SHAPE_PARAM_INDICES[model_name])
        train_th = np.asarray(ds["train_thetas"], dtype=np.float32)
        val_th = np.asarray(ds["val_thetas"], dtype=np.float32)
        if train_th.shape[1] == len(shape_idx) + 1:
            train_th = train_th[:, shape_idx]
            val_th = val_th[:, shape_idx]
        return {
            "train_seqs": [tt.seq for tt in ds["train_tts"]],
            "train_thetas": train_th,
            "val_seqs": [tt.seq for tt in ds["val_tts"]],
            "val_thetas": val_th,
        }
    return ds


def _sim_multi_k_group_worker(
    args: tuple[str, int, int, int, int, int],
) -> list[dict[str, Any]]:
    model_name, n_groups, k_trees, seed, min_tips, max_tips = args
    rng = np.random.default_rng(seed)
    groups: list[dict[str, Any]] = []
    while len(groups) < n_groups:
        # Draw one shared epidemiological parameter vector from PhyloDeep's prior box
        # (slightly bounded away from R0=1.0 so all K replicates converge rapidly).
        r0 = float(rng.uniform(1.15, PHYLODEEP_R0_BOUNDS[1]))
        inf_p = float(rng.uniform(*PHYLODEEP_INFECTIOUS_PERIOD_BOUNDS))
        p = float(rng.uniform(0.05, PHYLODEEP_SAMPLING_PROBA_BOUNDS[1]))
        params: dict[str, float] = {
            "R_0": r0,
            "infectious_period": inf_p,
            "sampling_proba": p,
        }
        if model_name == "BDEI":
            params["inc_ratio"] = float(rng.uniform(*PHYLODEEP_INCUBATION_RATIO_BOUNDS))
            params["incubation_period"] = params["inc_ratio"] * inf_p
        elif model_name == "BDSS":
            params["x_transmission"] = float(
                rng.uniform(*PHYLODEEP_X_TRANSMISSION_BOUNDS)
            )
            params["fraction_ss"] = float(rng.uniform(*PHYLODEEP_FRACTION_SS_BOUNDS))

        seqs: list[EventSequence] = []
        newicks: list[str] = []
        failed = False
        for _ in range(k_trees):
            n_tips = int(rng.integers(min_tips, max_tips + 1))
            try:
                if model_name == "BD":
                    tr = simulate_bd(r0, inf_p, p, n_tips, rng=rng)
                elif model_name == "BDEI":
                    tr = simulate_bdei(
                        r0, inf_p, params["inc_ratio"], p, n_tips, rng=rng
                    )
                else:
                    tr = simulate_bdss(
                        r0,
                        inf_p,
                        params["x_transmission"],
                        params["fraction_ss"],
                        p,
                        n_tips,
                        rng=rng,
                    )
            except RuntimeError:
                failed = True
                break
            seqs.append(tr.seq)
            newicks.append(tr.to_newick())
        if not failed:
            groups.append(
                {
                    "model": model_name,
                    "params": params,
                    "seqs": seqs,
                    "newicks": newicks,
                }
            )
    return groups


# ======================================================================
# Metric helpers
# ======================================================================


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    ci_low: np.ndarray | None = None,
    ci_high: np.ndarray | None = None,
) -> dict[str, float]:
    yt_all = np.asarray(y_true, dtype=np.float64)
    yp_all = np.asarray(y_pred, dtype=np.float64)
    valid = np.isfinite(yt_all) & np.isfinite(yp_all)
    yt = yt_all[valid]
    yp = yp_all[valid]
    mre = float(np.mean(np.abs(yp - yt) / np.maximum(np.abs(yt), 1e-12)))
    mae = float(np.mean(np.abs(yp - yt)))
    rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
    bias = float(np.mean(yp - yt))
    ss_res = float(np.sum((yp - yt) ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    r = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yp) > 1e-12 else 0.0
    out: dict[str, float] = {
        "mre": mre,
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "r": r,
        "r2": r2,
        "n_valid": float(int(valid.sum())),
    }
    if ci_low is not None and ci_high is not None:
        cl = np.asarray(ci_low, dtype=np.float64)[valid]
        ch = np.asarray(ci_high, dtype=np.float64)[valid]
        out["ci90_coverage"] = float(np.mean((yt >= cl) & (yt <= ch)))
    return out


def confusion_and_accuracy(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    labels = list(MODEL_NAMES)
    idx_map = {m: i for i, m in enumerate(labels)}
    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(y_true, y_pred, strict=True):
        cm[idx_map[t], idx_map[p]] += 1
    acc = float(np.trace(cm) / max(1, cm.sum()))
    per_class = {m: float(cm[i, i] / max(1, cm[i].sum())) for i, m in enumerate(labels)}
    return {
        "accuracy": acc,
        "per_class_accuracy": per_class,
        "confusion_matrix": cm.tolist(),
    }


# ======================================================================
# Training or loading the 3 Track A conditional pointer models
# ======================================================================


def _shape_ckpt_paths(ckpt_dir: Path, model_name: str, n_ensemble: int) -> list[Path]:
    if n_ensemble == 1:
        return [ckpt_dir / f"{model_name}_shape.pt"]
    return [ckpt_dir / f"{model_name}_shape_ens{k}.pt" for k in range(n_ensemble)]


def get_or_train_models(
    out_dir: Path,
    *,
    n_train: int,
    n_val: int,
    epochs: int,
    batch_size: int,
    d_model: int,
    num_layers: int,
    n_ensemble: int = 1,
    only_models: tuple[str, ...] | None = None,
    shared_data_cache: Path | None = None,
    data_seed: int | None = None,
    data_model_stride: int = 100_000,
    n_workers: int,
    seed: int,
    device: torch.device,
) -> tuple[
    dict[str, ConditionalShapeLM | EnsembleConditionalShapeLM], dict[str, Any]
]:
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    eff_data_seed = seed if data_seed is None else data_seed
    if shared_data_cache is not None:
        data_cache = Path(shared_data_cache)
    else:
        legacy_cache = out_dir / f"train_data_{n_train}_{n_val}_s{eff_data_seed}.pkl"
        data_cache = (
            legacy_cache
            if legacy_cache.exists()
            else out_dir / f"timetree_data_{n_train}_{n_val}_s{eff_data_seed}.pkl"
        )

    models: dict[str, ConditionalShapeLM | EnsembleConditionalShapeLM] = {}
    train_meta: dict[str, Any] = {}
    target_models = MODEL_NAMES if only_models is None else tuple(only_models)

    need_train = [
        m
        for m in target_models
        if any(not p.exists() for p in _shape_ckpt_paths(ckpt_dir, m, n_ensemble))
    ]
    datasets: dict[str, Any] = {}
    if need_train:
        if data_cache.exists():
            print(f"[Data] Loading cached simulated training sets from {data_cache}")
            datasets = load_pickle_compat(data_cache)
        else:
            t0 = time.perf_counter()
            print(
                f"[Data] Simulating {n_train} train + {n_val} val full timetrees/model "
                f"(n in [200, 500], data_seed={eff_data_seed}, stride={data_model_stride}) "
                f"with {n_workers} workers..."
            )
            for idx, m in enumerate(MODEL_NAMES):
                tm = time.perf_counter()
                datasets[m] = simulate_training_split(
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
                f"[Data] Cached full Timetree dataset to {data_cache} (total {time.perf_counter() - t0:.1f}s)"
            )

    for idx, m in enumerate(MODEL_NAMES):
        if m not in target_models:
            continue
        spec = MODEL_SPECS[m]
        ckpt_paths = _shape_ckpt_paths(ckpt_dir, m, n_ensemble)
        members: list[ConditionalShapeLM] = []
        member_metas: list[dict[str, Any]] = []

        for ens_idx, ckpt_path in enumerate(ckpt_paths):
            if ckpt_path.exists():
                print(f"[Model] Loading existing checkpoint {ckpt_path}")
                model, extra = load_conditional_checkpoint(ckpt_path, device=device)
                members.append(model.eval())
                member_metas.append(extra)
                continue

            cfg = ConditionalShapeLMConfig(
                theta_dim=spec["theta_dim"],
                isochronous=False,
                d_model=d_model,
                d_cond=d_model,
                num_heads=4,
                num_layers=num_layers,
                d_rel=32,
                dropout=0.05,
            )
            model = ConditionalShapeLM(cfg)
            print(
                f"[Train] {m:4s} [ens {ens_idx + 1}/{n_ensemble}] "
                f"(theta_dim={spec['theta_dim']}, params={model.num_parameters():,}, "
                f"epochs={epochs}, batch={batch_size}, bf16=True, bucketed=True)..."
            )
            tcfg = TrainConfig(
                epochs=epochs,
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
            )
            ds = extract_shape_dataset(datasets[m], m)
            res = train_conditional_shape_lm(
                model,
                ds["train_seqs"],
                ds["train_thetas"],
                val_seqs=ds["val_seqs"],
                val_thetas=ds["val_thetas"],
                config=tcfg,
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
            save_conditional_checkpoint(ckpt_path, model, extra=extra)
            members.append(model.eval())
            member_metas.append(extra)
            print(
                f"  {m:4s} [ens {ens_idx + 1}/{n_ensemble}] done in {res.elapsed_seconds:.1f}s | "
                f"train NLL={res.train_nll_history[-1]:.3f} | best val NLL={res.best_val_nll:.3f}"
            )

        if n_ensemble == 1:
            models[m] = members[0]
            train_meta[m] = member_metas[0]
        else:
            models[m] = EnsembleConditionalShapeLM(members).eval()
            train_meta[m] = {
                "n_ensemble": n_ensemble,
                "members": member_metas,
                "mean_best_val_nll": float(
                    np.mean([mm["best_val_nll"] for mm in member_metas])
                ),
            }

    return models, train_meta


# ======================================================================
# Experiment A1: Published Fig_3 300-tree benchmark
# ======================================================================


def evaluate_models_on_trees(
    models: dict[str, ConditionalShapeLM],
    seqs: list[EventSequence],
    sampling_probas: np.ndarray,
    *,
    qmc_batch_size: int = 64,
    seed: int = 0,
) -> tuple[np.ndarray, dict[str, dict[str, np.ndarray]]]:
    """Compute exact QMC log-evidences (N, 3) and per-model posteriors on N trees."""
    n_trees = len(seqs)
    log_ev = np.zeros((n_trees, len(MODEL_NAMES)), dtype=np.float64)
    posteriors: dict[str, dict[str, np.ndarray]] = {}

    for m_idx, m_name in enumerate(MODEL_NAMES):
        spec = MODEL_SPECS[m_name]
        th_dim = spec["theta_dim"]
        d_free = len(spec["free_indices"])
        fixed = np.zeros((n_trees, th_dim), dtype=np.float64)
        fixed[:, -1] = sampling_probas  # known sampling_proba in last coordinate

        pts, ll_mat = evaluate_qmc_log_likelihood_matrix(
            models[m_name],
            seqs,
            free_indices=spec["free_indices"],
            free_bounds=spec["free_bounds"],
            fixed_values_per_tree=fixed,
            n_samples=spec["qmc_samples"],
            batch_size=qmc_batch_size,
            seed=seed + m_idx,
            amp=True,
        )
        means = np.zeros((n_trees, d_free), dtype=np.float64)
        maps = np.zeros((n_trees, d_free), dtype=np.float64)
        ci05 = np.zeros((n_trees, d_free), dtype=np.float64)
        ci95 = np.zeros((n_trees, d_free), dtype=np.float64)
        for i in range(n_trees):
            s = summarize_qmc_posterior(pts, ll_mat[i])
            log_ev[i, m_idx] = s.log_evidence
            means[i] = s.posterior_mean
            maps[i] = s.posterior_map
            ci05[i] = s.ci_05
            ci95[i] = s.ci_95
        posteriors[m_name] = {
            "mean": means,
            "map": maps,
            "ci_05": ci05,
            "ci_95": ci95,
        }

    return log_ev, posteriors


def run_experiment_a1_fig3(
    models: dict[str, ConditionalShapeLM],
) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n=== Experiment A1: Published Fig_3 300-tree Benchmark ===")
    fig3 = load_fig3_benchmark()
    st5 = load_supp_table5_model_selection()

    all_seqs: list[EventSequence] = []
    all_sp: list[float] = []
    true_labels: list[str] = []
    for m in MODEL_NAMES:
        for nwk in fig3[m]["newicks"]:
            all_seqs.append(newick_to_events(nwk))
        all_sp.extend(fig3[m]["target"]["sampling_proba"].to_numpy().tolist())
        true_labels.extend([m] * 100)

    t0 = time.perf_counter()
    log_ev, posteriors = evaluate_models_on_trees(
        models, all_seqs, np.asarray(all_sp, dtype=np.float64), seed=42
    )
    dt = time.perf_counter() - t0
    pred_idx = np.argmax(log_ev, axis=1)
    pred_labels = [MODEL_NAMES[i] for i in pred_idx]
    shape_ms = confusion_and_accuracy(true_labels, pred_labels)

    # Published PhyloDeep Supp_Table_5 300-tree model selection baselines.
    phylodeep_ms: dict[str, Any] = {}
    for method, df in st5.items():
        probs = df[["BDEI", "BD", "BDSS"]].to_numpy()
        p_lbl = [["BDEI", "BD", "BDSS"][int(i)] for i in probs.argmax(axis=1)]
        t_lbl = [str(x).strip() for x in df.iloc[:, 0].tolist()]
        phylodeep_ms[method] = confusion_and_accuracy(t_lbl, p_lbl)

    print(
        f"  [Model Selection, 300 trees, {dt:.1f}s] "
        f"TimetreeLM (shape-only): {shape_ms['accuracy'] * 100:.1f}% "
        f"(BD={shape_ms['per_class_accuracy']['BD'] * 100:.0f}%, "
        f"BDEI={shape_ms['per_class_accuracy']['BDEI'] * 100:.0f}%, "
        f"BDSS={shape_ms['per_class_accuracy']['BDSS'] * 100:.0f}%)"
    )
    for method in ("CNN_CBLV", "FFNN_SS"):
        ms = phylodeep_ms[method]
        print(
            f"  [Published {method:8s} (full timetree)]: {ms['accuracy'] * 100:.1f}% "
            f"(BD={ms['per_class_accuracy']['BD'] * 100:.0f}%, "
            f"BDEI={ms['per_class_accuracy']['BDEI'] * 100:.0f}%, "
            f"BDSS={ms['per_class_accuracy']['BDSS'] * 100:.0f}%)"
        )

    # Parameter recovery per model (slices 0..99=BD, 100..199=BDEI, 200..299=BDSS).
    param_results: dict[str, dict[str, dict[str, float]]] = {}
    plot_cache: dict[str, Any] = {
        "shape_ms": shape_ms,
        "phylodeep_ms": phylodeep_ms,
        "scatter": {},
    }

    slices = {"BD": slice(0, 100), "BDEI": slice(100, 200), "BDSS": slice(200, 300)}
    for m in MODEL_NAMES:
        sl = slices[m]
        tgt = fig3[m]["target"]
        post = posteriors[m]
        param_results[m] = {}

        if m == "BD":
            targets_map = {"R_0": tgt["R_nought"].to_numpy()}
            baselines_cols = {
                "BEAST2": {"R_0": fig3[m]["BEAST2"]["R_naught"].to_numpy()},
                "CNN_CBLV": {"R_0": fig3[m]["CNN_CBLV"]["R_nought"].to_numpy()},
                "FFNN_SS": {"R_0": fig3[m]["FFNN_SS"]["R_nought"].to_numpy()},
            }
        elif m == "BDEI":
            targets_map = {
                "R_0": tgt["R_nought"].to_numpy(),
                "inc_ratio": (
                    tgt["incubation_time"].to_numpy()
                    / tgt["infectious_time"].to_numpy()
                ),
            }
            baselines_cols = {
                "BEAST2": {
                    "R_0": fig3[m]["BEAST2"]["R0"].to_numpy(),
                    "inc_ratio": (
                        fig3[m]["BEAST2"]["incubation_period"].to_numpy()
                        / fig3[m]["BEAST2"]["infectious_period"].to_numpy()
                    ),
                },
                "CNN_CBLV": {
                    "R_0": fig3[m]["CNN_CBLV"]["R_naught"].to_numpy(),
                    "inc_ratio": (
                        fig3[m]["CNN_CBLV"]["incubation_period"].to_numpy()
                        / fig3[m]["CNN_CBLV"]["infectious_period"].to_numpy()
                    ),
                },
                "FFNN_SS": {
                    "R_0": fig3[m]["FFNN_SS"]["R_naught"].to_numpy(),
                    "inc_ratio": (
                        fig3[m]["FFNN_SS"]["incubation_period"].to_numpy()
                        / fig3[m]["FFNN_SS"]["infectious_period"].to_numpy()
                    ),
                },
            }
        else:  # BDSS
            targets_map = {
                "R_0": tgt["R_nought"].to_numpy(),
                "x_transmission": tgt["x_transmission"].to_numpy(),
                "fraction_ss": tgt["fraction_1"].to_numpy(),
            }
            baselines_cols = {
                "BEAST2": {
                    "R_0": fig3[m]["BEAST2"]["R_naught"].to_numpy(),
                    "x_transmission": fig3[m]["BEAST2"]["x_transmission"].to_numpy(),
                    "fraction_ss": fig3[m]["BEAST2"]["fraction_formula"].to_numpy(),
                },
                "CNN_CBLV": {
                    "R_0": fig3[m]["CNN_CBLV"]["R_nought"].to_numpy(),
                    "x_transmission": fig3[m]["CNN_CBLV"]["x_transmission"].to_numpy(),
                    "fraction_ss": fig3[m]["CNN_CBLV"]["fraction_1"].to_numpy(),
                },
                "FFNN_SS": {
                    "R_0": fig3[m]["FFNN_SS"]["R_nought"].to_numpy(),
                    "x_transmission": fig3[m]["FFNN_SS"]["x_transmission"].to_numpy(),
                    "fraction_ss": fig3[m]["FFNN_SS"]["Fraction_1"].to_numpy(),
                },
            }

        for p_idx, pname in enumerate(MODEL_SPECS[m]["param_names"]):
            yt = targets_map[pname]
            yp_mean = post["mean"][sl, p_idx]
            ci_l = post["ci_05"][sl, p_idx]
            ci_h = post["ci_95"][sl, p_idx]
            entry: dict[str, Any] = {
                "FARMRATS_SBI_shape": regression_metrics(yt, yp_mean, ci_l, ci_h)
            }
            for bname, bmap in baselines_cols.items():
                entry[bname] = regression_metrics(yt, bmap[pname])
            param_results[m][pname] = entry
            plot_cache["scatter"][f"{m}:{pname}"] = {
                "true": yt,
                "shape": yp_mean,
                "cnn": baselines_cols["CNN_CBLV"][pname],
                "beast": baselines_cols["BEAST2"][pname],
            }
            print(
                f"  [{m:4s} {pname:14s}] MRE: "
                f"Shape={entry['FARMRATS_SBI_shape']['mre']:.3f} "
                f"(r={entry['FARMRATS_SBI_shape']['r']:.3f}, CI90={entry['FARMRATS_SBI_shape']['ci90_coverage'] * 100:.0f}%) | "
                f"CNN={entry['CNN_CBLV']['mre']:.3f} | "
                f"FFNN={entry['FFNN_SS']['mre']:.3f} | "
                f"BEAST2={entry['BEAST2']['mre']:.3f}"
            )

    summary = {
        "model_selection": {
            "FARMRATS_SBI_shape": shape_ms,
            "published_CNN_CBLV": phylodeep_ms["CNN_CBLV"],
            "published_FFNN_SS": phylodeep_ms["FFNN_SS"],
        },
        "parameter_recovery": param_results,
    }
    return summary, plot_cache


# ======================================================================
# Experiment A2: Global Monotone Clock-Warp Stress Test
# ======================================================================


def run_experiment_a2_clock_warp(
    models: dict[str, ConditionalShapeLM | EnsembleConditionalShapeLM],
    *,
    n_per_model: int = 50,
    cached_warp_baselines: dict[str, Any] | None = None,
) -> dict[str, Any]:
    print(
        f"\n=== Experiment A2: Global Monotone Clock-Warp Stress Test ({n_per_model}/model) ==="
    )
    fig3 = load_fig3_benchmark()

    base_nwks: list[str] = []
    base_sp: list[float] = []
    true_labels: list[str] = []
    true_r0: list[float] = []
    true_bdss_x: list[float] = []
    true_bdss_f: list[float] = []

    for m in MODEL_NAMES:
        base_nwks.extend(fig3[m]["newicks"][:n_per_model])
        tgt = fig3[m]["target"].iloc[:n_per_model]
        base_sp.extend(tgt["sampling_proba"].to_numpy().tolist())
        true_labels.extend([m] * n_per_model)
        true_r0.extend(tgt["R_nought"].to_numpy().tolist())
        if m == "BDSS":
            true_bdss_x = tgt["x_transmission"].to_numpy().tolist()
            true_bdss_f = tgt["fraction_1"].to_numpy().tolist()

    sp_arr = np.asarray(base_sp, dtype=np.float64)
    r0_arr = np.asarray(true_r0, dtype=np.float64)
    bdss_sl = slice(2 * n_per_model, 3 * n_per_model)

    warps: list[tuple[str, Any]] = [
        ("identity", None),
        ("power_0.5", power_clock_warp(0.5)),
        ("power_2.0", power_clock_warp(2.0)),
        ("piecewise_4x", piecewise_clock_warp(0.5, 4.0)),
    ]

    results: dict[str, Any] = {}
    ref_seqs: list[EventSequence] | None = None
    ref_shape_ev: np.ndarray | None = None
    ref_shape_post: dict[str, dict[str, np.ndarray]] | None = None

    for wname, wfn in warps:
        warped_nwks = (
            base_nwks if wfn is None else [warp_newick(nwk, wfn) for nwk in base_nwks]
        )
        warped_seqs = [
            newick_to_events(nwk, rng=np.random.default_rng(idx))
            for idx, nwk in enumerate(warped_nwks)
        ]

        # Verify exact bit-for-bit EventSequence invariance!
        if ref_seqs is None:
            ref_seqs = warped_seqs
            ref_shape_ev, ref_shape_post = evaluate_models_on_trees(
                models, warped_seqs, sp_arr, seed=101
            )
            max_ev_diff = 0.0
        else:
            assert warped_seqs == ref_seqs, (
                f"EventSequence changed under monotone warp {wname}!"
            )
            ev_check, _ = evaluate_models_on_trees(
                models, warped_seqs, sp_arr, seed=101
            )
            max_ev_diff = float(np.max(np.abs(ev_check - ref_shape_ev)))

        assert ref_shape_ev is not None and ref_shape_post is not None
        shape_pred = [MODEL_NAMES[i] for i in np.argmax(ref_shape_ev, axis=1)]
        shape_acc = confusion_and_accuracy(true_labels, shape_pred)["accuracy"]
        # R_0 MRE using true model class for each slice
        shape_r0_pred = np.concatenate(
            [
                ref_shape_post["BD"]["mean"][:n_per_model, 0],
                ref_shape_post["BDEI"]["mean"][n_per_model : 2 * n_per_model, 0],
                ref_shape_post["BDSS"]["mean"][bdss_sl, 0],
            ]
        )
        shape_r0_mre = regression_metrics(r0_arr, shape_r0_pred)["mre"]
        shape_x_mre = regression_metrics(
            np.asarray(true_bdss_x), ref_shape_post["BDSS"]["mean"][bdss_sl, 1]
        )["mre"]
        shape_f_mre = regression_metrics(
            np.asarray(true_bdss_f), ref_shape_post["BDSS"]["mean"][bdss_sl, 2]
        )["mre"]

        # Reuse cached deterministic PhyloDeep CNN/FFNN warp metrics if provided,
        # otherwise invoke live PhyloDeep in its isolated venv.
        entry: dict[str, Any] = {
            "max_shape_log_ev_diff": max_ev_diff,
            "FARMRATS_SBI_shape": {
                "model_acc": shape_acc,
                "r0_mre": shape_r0_mre,
                "bdss_x_mre": shape_x_mre,
                "bdss_f_mre": shape_f_mre,
            },
        }
        if cached_warp_baselines is not None and wname in cached_warp_baselines:
            entry["CNN_CBLV"] = cached_warp_baselines[wname]["CNN_CBLV"]
            entry["FFNN_SS"] = cached_warp_baselines[wname]["FFNN_SS"]
        else:
            live = run_live_phylodeep_batch(warped_nwks, sp_arr)
            for rep, label in (
                ("CNN_FULL_TREE", "CNN_CBLV"),
                ("FFNN_SUMSTATS", "FFNN_SS"),
            ):
                probs = np.asarray(
                    live["model_selection"][rep]["probs"], dtype=np.float64
                )
                p_lbl = [["BDEI", "BD", "BDSS"][int(i)] for i in probs.argmax(axis=1)]
                m_acc = confusion_and_accuracy(true_labels, p_lbl)["accuracy"]
                p_r0 = np.concatenate(
                    [
                        np.array(
                            [
                                r["R_naught"]
                                for r in live["params"][rep]["BD"][:n_per_model]
                            ]
                        ),
                        np.array(
                            [
                                r["R_naught"]
                                for r in live["params"][rep]["BDEI"][
                                    n_per_model : 2 * n_per_model
                                ]
                            ]
                        ),
                        np.array(
                            [
                                r["R_naught"]
                                for r in live["params"][rep]["BDSS"][bdss_sl]
                            ]
                        ),
                    ]
                )
                p_x = np.array(
                    [r["X_transmission"] for r in live["params"][rep]["BDSS"][bdss_sl]]
                )
                p_f = np.array(
                    [
                        r["Superspreading_individuals_fraction"]
                        for r in live["params"][rep]["BDSS"][bdss_sl]
                    ]
                )
                entry[label] = {
                    "model_acc": m_acc,
                    "r0_mre": regression_metrics(r0_arr, p_r0)["mre"],
                    "bdss_x_mre": regression_metrics(np.asarray(true_bdss_x), p_x)[
                        "mre"
                    ],
                    "bdss_f_mre": regression_metrics(np.asarray(true_bdss_f), p_f)[
                        "mre"
                    ],
                }
        results[wname] = entry
        print(
            f"  [{wname:12s}] Model Acc: "
            f"Shape={entry['FARMRATS_SBI_shape']['model_acc'] * 100:.1f}% (diff={max_ev_diff:.1e}) | "
            f"CNN={entry['CNN_CBLV']['model_acc'] * 100:.1f}% | "
            f"FFNN={entry['FFNN_SS']['model_acc'] * 100:.1f}% || "
            f"R0 MRE: Shape={entry['FARMRATS_SBI_shape']['r0_mre']:.3f} | "
            f"CNN={entry['CNN_CBLV']['r0_mre']:.3f} | "
            f"FFNN={entry['FFNN_SS']['r0_mre']:.3f}"
        )

    return results


# ======================================================================
# Experiment A3: Multi-Tree Pooling (K in {1, 5, 20})
# ======================================================================


def run_experiment_a3_multi_k(
    models: dict[str, ConditionalShapeLM],
    out_dir: Path,
    *,
    n_groups_per_model: int = 20,
    k_values: tuple[int, ...] = (1, 5, 20),
    n_workers: int = 8,
    seed: int = 777,
) -> dict[str, Any]:
    k_max = max(k_values)
    print(
        f"\n=== Experiment A3: Multi-Tree Pooling "
        f"({n_groups_per_model} groups/model x K_max={k_max}) ==="
    )
    cache_path = out_dir / f"multi_k_data_g{n_groups_per_model}_k{k_max}_s{seed}.pkl"
    if cache_path.exists():
        groups = load_pickle_compat(cache_path)
    else:
        min_tips, max_tips = PHYLODEEP_LARGE_TIPS
        groups = []
        tasks = [
            (m, n_groups_per_model, k_max, seed + 1000 * i, min_tips, max_tips)
            for i, m in enumerate(MODEL_NAMES)
        ]
        with ProcessPoolExecutor(max_workers=min(3, n_workers)) as pool:
            for g_list in pool.map(_sim_multi_k_group_worker, tasks):
                groups.extend(g_list)
        with open(cache_path, "wb") as f:
            pickle.dump(groups, f)

    # Flatten all trees for one batched live PhyloDeep run + one batched QMC matrix pass.
    all_nwks = [nwk for g in groups for nwk in g["newicks"]]
    all_seqs = [seq for g in groups for seq in g["seqs"]]
    all_sp = np.array(
        [g["params"]["sampling_proba"] for g in groups for _ in range(k_max)],
        dtype=np.float64,
    )
    n_total = len(all_seqs)
    n_groups = len(groups)

    pd_cache_path = out_dir / "multi_k_phylodeep_live.pkl"
    if pd_cache_path.exists():
        print(f"  Loading cached PhyloDeep predictions from {pd_cache_path}")
        pd_live = load_pickle_compat(pd_cache_path)
    else:
        print(f"  Running live PhyloDeep on {n_total} replicate trees...")
        t0 = time.perf_counter()
        pd_live = run_live_phylodeep_batch(all_nwks, all_sp)
        with open(pd_cache_path, "wb") as f:
            pickle.dump(pd_live, f)
        print(f"  Live PhyloDeep finished in {time.perf_counter() - t0:.1f}s")

    print(f"  Computing QMC log-likelihood matrices on {n_total} replicate trees...")
    t0 = time.perf_counter()
    qmc_pts: dict[str, np.ndarray] = {}
    qmc_ll: dict[str, np.ndarray] = {}
    for m_idx, m_name in enumerate(MODEL_NAMES):
        spec = MODEL_SPECS[m_name]
        fixed = np.zeros((n_total, spec["theta_dim"]), dtype=np.float64)
        fixed[:, -1] = all_sp
        pts, ll_mat = evaluate_qmc_log_likelihood_matrix(
            models[m_name],
            all_seqs,
            free_indices=spec["free_indices"],
            free_bounds=spec["free_bounds"],
            fixed_values_per_tree=fixed,
            n_samples=spec["qmc_samples"],
            batch_size=64,
            seed=202 + m_idx,
            amp=True,
        )
        qmc_pts[m_name] = pts
        qmc_ll[m_name] = ll_mat.reshape(n_groups, k_max, -1)
    print(f"  QMC matrices finished in {time.perf_counter() - t0:.1f}s")

    # Reshape PhyloDeep outputs to (n_groups, k_max, ...).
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

        # 1. Model selection: exact pooled Bayes factors vs. averaged PhyloDeep probs.
        shape_ev = np.zeros((n_groups, 3), dtype=np.float64)
        for m_idx, m_name in enumerate(MODEL_NAMES):
            for g_idx in range(n_groups):
                pooled_ll = qmc_ll[m_name][g_idx, :k].sum(axis=0)
                shape_ev[g_idx, m_idx] = summarize_qmc_posterior(
                    qmc_pts[m_name], pooled_ll
                ).log_evidence
        shape_pred = [MODEL_NAMES[i] for i in np.argmax(shape_ev, axis=1)]
        ms_entry = {"FARMRATS_SBI_shape": confusion_and_accuracy(true_lbls, shape_pred)}
        for rep, label in (("CNN_FULL_TREE", "CNN_CBLV"), ("FFNN_SUMSTATS", "FFNN_SS")):
            avg_p = pd_probs[rep][:, :k, :].mean(axis=1)
            pred_p = [["BDEI", "BD", "BDSS"][int(i)] for i in np.argmax(avg_p, axis=1)]
            ms_entry[label] = confusion_and_accuracy(true_lbls, pred_p)

        # 2. Parameter recovery per true model class.
        param_entry: dict[str, Any] = {}
        for m_name in MODEL_NAMES:
            g_indices = [i for i, g in enumerate(groups) if g["model"] == m_name]
            spec = MODEL_SPECS[m_name]
            d_free = len(spec["free_indices"])
            shape_mean = np.zeros((len(g_indices), d_free), dtype=np.float64)
            shape_ci05 = np.zeros((len(g_indices), d_free), dtype=np.float64)
            shape_ci95 = np.zeros((len(g_indices), d_free), dtype=np.float64)
            for loc_i, g_idx in enumerate(g_indices):
                pooled_ll = qmc_ll[m_name][g_idx, :k].sum(axis=0)
                s = summarize_qmc_posterior(qmc_pts[m_name], pooled_ll)
                shape_mean[loc_i] = s.posterior_mean
                shape_ci05[loc_i] = s.ci_05
                shape_ci95[loc_i] = s.ci_95

            param_entry[m_name] = {}
            for p_idx, pname in enumerate(spec["param_names"]):
                yt = np.array([groups[g_idx]["params"][pname] for g_idx in g_indices])
                p_res: dict[str, Any] = {
                    "FARMRATS_SBI_shape": regression_metrics(
                        yt,
                        shape_mean[:, p_idx],
                        shape_ci05[:, p_idx],
                        shape_ci95[:, p_idx],
                    )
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
            f"Shape={ms_entry['FARMRATS_SBI_shape']['accuracy'] * 100:.1f}% | "
            f"CNN={ms_entry['CNN_CBLV']['accuracy'] * 100:.1f}% | "
            f"FFNN={ms_entry['FFNN_SS']['accuracy'] * 100:.1f}% || "
            f"BDSS X_SS MRE: Shape={param_entry['BDSS']['x_transmission']['FARMRATS_SBI_shape']['mre']:.3f} "
            f"(CI90={param_entry['BDSS']['x_transmission']['FARMRATS_SBI_shape']['ci90_coverage'] * 100:.0f}%) | "
            f"CNN={param_entry['BDSS']['x_transmission']['CNN_CBLV']['mre']:.3f}"
        )

    return results


# ======================================================================
# Experiment A4: Additive Per-Event KL Localization
# ======================================================================


def run_experiment_a4_kl_localization(
    models: dict[str, ConditionalShapeLM],
    *,
    n_trees_per_model: int = 50,
    n_bins: int = 20,
) -> dict[str, Any]:
    print(
        f"\n=== Experiment A4: Additive Per-Event KL Localization ({n_trees_per_model} trees) ==="
    )
    fig3 = load_fig3_benchmark()
    out: dict[str, Any] = {}

    for alt in ("BDSS", "BDEI"):
        seqs = [
            newick_to_events(nwk) for nwk in fig3[alt]["newicks"][:n_trees_per_model]
        ]
        tgt = fig3[alt]["target"].iloc[:n_trees_per_model]
        r0 = tgt["R_nought"].to_numpy()
        p = tgt["sampling_proba"].to_numpy()
        th_bd = np.stack([r0, p], axis=1)
        if alt == "BDSS":
            th_alt = np.stack(
                [r0, tgt["x_transmission"].to_numpy(), tgt["fraction_1"].to_numpy(), p],
                axis=1,
            )
        else:
            inc_r = (
                tgt["incubation_time"].to_numpy() / tgt["infectious_time"].to_numpy()
            )
            th_alt = np.stack([r0, inc_r, p], axis=1)

        kl = per_event_kl_divergence(
            models[alt], th_alt, models["BD"], th_bd, seqs, n_bins=n_bins
        )
        out[f"{alt}_vs_BD"] = {
            "bin_centers": kl.bin_centers.tolist(),
            "kl_offdiag_by_bin": kl.kl_offdiag_by_bin.tolist(),
            "kl_diag_by_bin": kl.kl_diag_by_bin.tolist(),
            "kl_total_by_bin": kl.kl_total_by_bin.tolist(),
            "mean_tree_kl_offdiag": kl.mean_tree_kl_offdiag,
            "mean_tree_kl_diag": kl.mean_tree_kl_diag,
            "mean_tree_kl_total": kl.mean_tree_kl_total,
            "offdiag_fraction": (
                kl.mean_tree_kl_offdiag / max(kl.mean_tree_kl_total, 1e-12)
            ),
        }
        print(
            f"  KL({alt:4s} || BD): total={kl.mean_tree_kl_total:.2f} nats/tree "
            f"(off-diag={kl.mean_tree_kl_offdiag:.2f} [{100 * out[f'{alt}_vs_BD']['offdiag_fraction']:.1f}%], "
            f"diag={kl.mean_tree_kl_diag:.2f})"
        )

    # Control: BD vs. zero-init Neutral baseline (verify BD signal lives mostly on diagonal).
    bd_seqs = [
        newick_to_events(nwk) for nwk in fig3["BD"]["newicks"][:n_trees_per_model]
    ]
    bd_tgt = fig3["BD"]["target"].iloc[:n_trees_per_model]
    th_bd_ctrl = np.stack(
        [bd_tgt["R_nought"].to_numpy(), bd_tgt["sampling_proba"].to_numpy()], axis=1
    )
    neutral_ctrl = ConditionalShapeLM(models["BD"].config).to(
        models["BD"].current_device()
    )
    neutral_ctrl.eval()
    kl_ctrl = per_event_kl_divergence(
        models["BD"], th_bd_ctrl, neutral_ctrl, th_bd_ctrl, bd_seqs, n_bins=n_bins
    )
    out["BD_vs_Neutral"] = {
        "bin_centers": kl_ctrl.bin_centers.tolist(),
        "kl_offdiag_by_bin": kl_ctrl.kl_offdiag_by_bin.tolist(),
        "kl_diag_by_bin": kl_ctrl.kl_diag_by_bin.tolist(),
        "kl_total_by_bin": kl_ctrl.kl_total_by_bin.tolist(),
        "mean_tree_kl_offdiag": kl_ctrl.mean_tree_kl_offdiag,
        "mean_tree_kl_diag": kl_ctrl.mean_tree_kl_diag,
        "mean_tree_kl_total": kl_ctrl.mean_tree_kl_total,
        "offdiag_fraction": (
            kl_ctrl.mean_tree_kl_offdiag / max(kl_ctrl.mean_tree_kl_total, 1e-12)
        ),
    }
    print(
        f"  KL(BD   || Neut): total={kl_ctrl.mean_tree_kl_total:.2f} nats/tree "
        f"(off-diag={kl_ctrl.mean_tree_kl_offdiag:.2f} [{100 * out['BD_vs_Neutral']['offdiag_fraction']:.1f}%], "
        f"diag={kl_ctrl.mean_tree_kl_diag:.2f})"
    )
    return out


# ======================================================================
# Plotting
# ======================================================================


def make_track_a_plots(
    plots_dir: Path,
    a1_plot_cache: dict[str, Any],
    a2_res: dict[str, Any],
    a3_res: dict[str, Any],
    a4_res: dict[str, Any],
) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Clock-warp invariance plot
    warp_keys = ["identity", "power_0.5", "power_2.0", "piecewise_4x"]
    warp_labels = [
        "Identity\n($\\alpha=1$)",
        "Early expand\n($\\alpha=0.5$)",
        "Late expand\n($\\alpha=2.0$)",
        "4x rate shift\n(piecewise)",
    ]
    x = np.arange(len(warp_keys))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for method, lbl, color, marker in [
        ("FARMRATS_SBI_shape", "TimetreeLM (ranked shape)", "#1b9e77", "o"),
        ("CNN_CBLV", "PhyloDeep CNN-CBLV", "#d95f02", "s"),
        ("FFNN_SS", "PhyloDeep FFNN-SS", "#7570b3", "^"),
    ]:
        accs = [100.0 * a2_res[w][method]["model_acc"] for w in warp_keys]
        mres = [a2_res[w][method]["r0_mre"] for w in warp_keys]
        axes[0].plot(x, accs, marker=marker, lw=2.2, ms=7, color=color, label=lbl)
        axes[1].plot(x, mres, marker=marker, lw=2.2, ms=7, color=color, label=lbl)
    axes[0].set_xticks(x, warp_labels)
    axes[0].set_ylabel("3-way Model Selection Accuracy (%)")
    axes[0].set_ylim(0, 105)
    axes[0].set_title("Model Selection Under Monotone Clock Warps")
    axes[0].grid(alpha=0.3)
    axes[0].legend(frameon=True, fontsize=9)

    axes[1].set_xticks(x, warp_labels)
    axes[1].set_ylabel("Mean Relative Error on $R_0$ (lower is better)")
    axes[1].set_title("$R_0$ Parameter Recovery Under Clock Warps")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "track_a_clock_warp.png", dpi=180)
    plt.close(fig)

    # 2. Multi-K pooling plot
    ks = [1, 5, 20]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for method, lbl, color, marker in [
        ("FARMRATS_SBI_shape", "TimetreeLM (exact pooling)", "#1b9e77", "o"),
        ("CNN_CBLV", "PhyloDeep CNN-CBLV (avg)", "#d95f02", "s"),
        ("FFNN_SS", "PhyloDeep FFNN-SS (avg)", "#7570b3", "^"),
    ]:
        accs = [
            100.0 * a3_res[f"K={k}"]["model_selection"][method]["accuracy"] for k in ks
        ]
        r0_mre = [
            a3_res[f"K={k}"]["parameter_recovery"]["BDSS"]["R_0"][method]["mre"]
            for k in ks
        ]
        x_mre = [
            a3_res[f"K={k}"]["parameter_recovery"]["BDSS"]["x_transmission"][method][
                "mre"
            ]
            for k in ks
        ]
        axes[0].plot(ks, accs, marker=marker, lw=2.2, ms=7, color=color, label=lbl)
        axes[1].plot(ks, r0_mre, marker=marker, lw=2.2, ms=7, color=color, label=lbl)
        axes[2].plot(ks, x_mre, marker=marker, lw=2.2, ms=7, color=color, label=lbl)
    for ax in axes:
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.set_xlabel("Number of Pooled Outbreak Trees $K$")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("3-way Model Selection Accuracy (%)")
    axes[0].set_title("Multi-Tree Model Selection")
    axes[0].legend(frameon=True, fontsize=8.5)
    axes[1].set_ylabel("BDSS $R_0$ MRE")
    axes[1].set_title("BDSS $R_0$ Pooling")
    axes[2].set_ylabel("BDSS $X_{\\mathrm{SS}}$ MRE")
    axes[2].set_title("BDSS Superspreading $X_{\\mathrm{SS}}$ Pooling")
    fig.tight_layout()
    fig.savefig(plots_dir / "track_a_multi_k.png", dpi=180)
    plt.close(fig)

    # 3. Additive Per-Event KL Localization plot
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), sharey=False)
    for ax, (key, title) in zip(
        axes,
        [
            ("BDSS_vs_BD", "KL(BDSS $\\|$ BD)"),
            ("BDEI_vs_BD", "KL(BDEI $\\|$ BD)"),
            ("BD_vs_Neutral", "Control: KL(BD $\\|$ Neutral)"),
        ],
        strict=True,
    ):
        d = a4_res[key]
        z = np.asarray(d["bin_centers"])
        kl_off = np.asarray(d["kl_offdiag_by_bin"])
        kl_diag = np.asarray(d["kl_diag_by_bin"])
        ax.fill_between(
            z, 0, kl_off, color="#e7298a", alpha=0.45, label="Off-diag (lineage choice)"
        )
        ax.fill_between(
            z,
            kl_off,
            kl_off + kl_diag,
            color="#1f78b4",
            alpha=0.45,
            label="Diag (branch vs sample)",
        )
        ax.plot(z, kl_off + kl_diag, color="black", lw=1.6, label="Total per-event KL")
        ax.set_title(
            f"{title}\n(total={d['mean_tree_kl_total']:.1f} nats, off={100 * d['offdiag_fraction']:.0f}%)"
        )
        ax.set_xlabel("Normalized event depth $i / m$")
        ax.set_ylabel("Mean KL per event (nats)")
        ax.grid(alpha=0.3)
    axes[0].legend(frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(plots_dir / "track_a_kl_localization.png", dpi=180)
    plt.close(fig)

    # 4. Fig_3 confusion matrix & key dimensionless scatter plots
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0))
    cm = np.asarray(a1_plot_cache["shape_ms"]["confusion_matrix"])
    im = axes[0].imshow(cm, cmap="Blues", vmin=0, vmax=100)
    for i in range(3):
        for j in range(3):
            axes[0].text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > 55 else "black",
                fontweight="bold",
            )
    axes[0].set_xticks(range(3), MODEL_NAMES)
    axes[0].set_yticks(range(3), MODEL_NAMES)
    axes[0].set_xlabel("Predicted (shape-only)")
    axes[0].set_ylabel("True Model")
    axes[0].set_title(
        f"Fig_3 Shape-Only Confusion\n(Acc={100 * a1_plot_cache['shape_ms']['accuracy']:.1f}%)"
    )
    plt.colorbar(im, ax=axes[0], fraction=0.046)

    for ax, key, title in [
        (axes[1], "BDSS:R_0", "BDSS $R_0$ (Fig_3, $n\\in[200,500]$)"),
        (
            axes[2],
            "BDSS:x_transmission",
            "BDSS $X_{\\mathrm{SS}}$ (Fig_3, $n\\in[200,500]$)",
        ),
    ]:
        sc = a1_plot_cache["scatter"][key]
        yt = sc["true"]
        ax.scatter(
            yt,
            sc["cnn"],
            s=18,
            alpha=0.55,
            color="#d95f02",
            label="PhyloDeep CNN (timetree)",
        )
        ax.scatter(
            yt,
            sc["shape"],
            s=18,
            alpha=0.65,
            color="#1b9e77",
            label="TimetreeLM (shape-only)",
        )
        lo, hi = float(yt.min()), float(yt.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.2)
        ax.set_xlabel("True value")
        ax.set_ylabel("Estimated value")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(plots_dir / "track_a_fig3_recovery.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Track A ranked-shape PhyloDeep benchmark."
    )
    parser.add_argument("--out-dir", type=str, default="results/phylodeep_track_a")
    parser.add_argument("--n-train", type=int, default=6000)
    parser.add_argument("--n-val", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--n-ensemble", type=int, default=1)
    parser.add_argument("--n-workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--warp-per-model", type=int, default=50)
    parser.add_argument("--multi-k-groups", type=int, default=20)
    parser.add_argument("--baseline-summary", type=str, default=None)
    parser.add_argument(
        "--train-only-models",
        type=str,
        nargs="+",
        default=None,
        help="Train/cache only the specified subset of models and exit before A1-A4 eval.",
    )
    parser.add_argument(
        "--shared-data-cache",
        type=str,
        default=None,
        help="Optional path to a shared full-Timetree dataset pickle reused with Track B.",
    )
    parser.add_argument(
        "--data-seed",
        type=int,
        default=None,
        help="Optional simulation seed decoupled from --seed (defaults to --seed).",
    )
    parser.add_argument(
        "--data-model-stride",
        type=int,
        default=100_000,
        help="Per-model simulation seed offset (default 100_000).",
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(None)
    print(f"[Track A] Using device: {device}")

    t_start = time.perf_counter()
    models, train_meta = get_or_train_models(
        out_dir,
        n_train=args.n_train,
        n_val=args.n_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        d_model=args.d_model,
        num_layers=args.num_layers,
        n_ensemble=args.n_ensemble,
        only_models=tuple(args.train_only_models) if args.train_only_models else None,
        shared_data_cache=Path(args.shared_data_cache)
        if args.shared_data_cache
        else None,
        data_seed=args.data_seed,
        data_model_stride=args.data_model_stride,
        n_workers=args.n_workers,
        seed=args.seed,
        device=device,
    )
    if args.train_only_models:
        print(
            f"[Track A] --train-only-models {args.train_only_models} finished in "
            f"{time.perf_counter() - t_start:.1f}s."
        )
        return

    cached_warp = None
    if args.baseline_summary is not None and Path(args.baseline_summary).exists():
        cached_warp = json.loads(Path(args.baseline_summary).read_text()).get(
            "A2_clock_warp"
        )

    a1_res, a1_plot_cache = run_experiment_a1_fig3(models)
    a2_res = run_experiment_a2_clock_warp(
        models,
        n_per_model=args.warp_per_model,
        cached_warp_baselines=cached_warp,
    )
    a3_res = run_experiment_a3_multi_k(
        models,
        out_dir,
        n_groups_per_model=args.multi_k_groups,
        k_values=(1, 5, 20),
        n_workers=args.n_workers,
        seed=args.seed + 777,
    )
    a4_res = run_experiment_a4_kl_localization(models, n_trees_per_model=50, n_bins=20)

    make_track_a_plots(out_dir / "plots", a1_plot_cache, a2_res, a3_res, a4_res)

    full_summary = {
        "config": vars(args),
        "training": train_meta,
        "A1_fig3": a1_res,
        "A2_clock_warp": a2_res,
        "A3_multi_k": a3_res,
        "A4_kl_localization": a4_res,
        "total_elapsed_seconds": time.perf_counter() - t_start,
    }
    summary_path = out_dir / "track_a_summary.json"
    summary_path.write_text(json.dumps(full_summary, indent=2))
    print(
        f"\n[Track A] Complete in {full_summary['total_elapsed_seconds']:.1f}s -> {summary_path}"
    )


if __name__ == "__main__":
    main()
