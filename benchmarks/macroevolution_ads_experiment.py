"""Likelihood-Free Non-Markovian Showcase: Age-Dependent Speciation (ADS, Hagen et al. 2015).

Trains a 5-member TimetreeLM ensemble for asymmetric Weibull Age-Dependent Speciation
(Hagen, Hartmann, Steel & Stadler, Syst. Biol. 2015) — a non-Markovian Bellman-Harris
process with NO tractable tree likelihood or data-augmentation MCMC — and reuses the
existing 30k-tree 5-member CRBD, DD, Protracted, and ClaDS ensembles from
`macroevolution_trophy_a_sable` to run a complete 5-model comparison:

  1. ADS parameter recovery (Weibull shape phi_s and turnover eps) + 90% CI coverage
     under full unlabeled timetrees and clock-free ranked shapes.
  2. Nested shape-vs.-timing Fisher decomposition for ADS + clock-warp stress test.
  3. 5-way synthetic model selection (CRBD, DD, Protracted, ClaDS, ADS; 1,000 trees),
     specifically testing heritable-rate (ClaDS) vs. non-heritable age-dependent (ADS)
     distinguishability.
  4. Empirical 5-model Bayes factors, ADS posteriors, and Colless PPCs on cetaceans,
     conifers, eucalypts (de-la-Pena2026-dz), and all 42 Jetz bird clades (Maliet 2019).

Usage:
    .venv/bin/python -m benchmarks.macroevolution_ads_experiment \
        --base-dir results/macroevolution_trophy_a_sable \
        --out-dir results/macroevolution_ads_sable
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import rdata
import torch

from benchmarks.macroevolution_trophy_a import (
    CLADS_BIRDS_ZIP,
    DEEP_BD_EMPIRICAL_DIR,
    MACRO_MODELS,
    MACRO_SPECS,
    _macro_ckpt_paths,
    _sample_n_tips,
    evaluate_macro_model_on_trees,
    r_phylo_to_tree,
    summarize_weighted,
)
from benchmarks.phylodeep_track_a import regression_metrics
from timetreelm.conditional import (
    ConditionalFarmratsPointer,
    ConditionalPointerConfig,
    EnsembleConditionalPointer,
)
from timetreelm.macroevolution import (
    colless_index,
    newick_to_isochronous_timetree,
    simulate_ads,
    simulate_clads,
    simulate_crbd,
    tree_to_isochronous_timetree,
    warp_isochronous_timetree,
)
from timetreelm.phylodynamics import power_clock_warp
from timetreelm.sbi import (
    load_conditional_checkpoint,
    save_conditional_checkpoint,
    train_conditional_pointer,
)
from timetreelm.timetree import Timetree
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
from timetreelm.training import TrainConfig, resolve_device

ADS_SPEC: dict[str, Any] = {
    "exchangeable_shape": False,
    "theta_dim": 3,
    "timescale_index": 2,
    "shape_dim": 2,
    "dimless_names": ("phi_s", "turnover"),
    "dimless_bounds": ((0.25, 1.35), (0.0, 0.75)),
    "dimless_qmc": 128,
}

# Register ADS in MACRO_SPECS so evaluate_macro_model_on_trees works seamlessly.
MACRO_SPECS["ADS"] = ADS_SPEC
ALL_5_MODELS = (*MACRO_MODELS, "ADS")


def _sim_ads_chunk(args: tuple[int, int]) -> tuple[list[Timetree], np.ndarray]:
    n_samples, seed = args
    rng = np.random.default_rng(seed)
    bounds = ADS_SPEC["dimless_bounds"]
    tts: list[Timetree] = []
    thetas = np.zeros((n_samples, 3), dtype=np.float32)  # (phi_s, turnover, tau=1.0)
    i = 0
    while i < n_samples:
        n_tips = _sample_n_tips(rng)
        phi_s = float(rng.uniform(*bounds[0]))
        turnover = float(rng.uniform(*bounds[1]))
        try:
            tt = simulate_ads(1.0, phi_s, turnover, n_tips, rng=rng)
        except RuntimeError:
            continue
        tts.append(tt)
        thetas[i] = (phi_s, turnover, 1.0)
        i += 1
    return tts, thetas


def simulate_ads_dataset(
    n_train: int,
    n_val: int,
    n_test: int,
    *,
    n_workers: int,
    seed: int,
) -> dict[str, Any]:
    total = n_train + n_val + n_test
    t0 = time.perf_counter()
    if n_workers <= 1:
        tts, thetas = _sim_ads_chunk((total, seed))
    else:
        chunks = [total // n_workers] * n_workers
        for r in range(total % n_workers):
            chunks[r] += 1
        tasks = [(c, seed + 1009 * idx) for idx, c in enumerate(chunks) if c > 0]
        tts_all: list[Timetree] = []
        th_all: list[np.ndarray] = []
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for c_tts, c_th in ex.map(_sim_ads_chunk, tasks):
                tts_all.extend(c_tts)
                th_all.append(c_th)
        tts = tts_all
        thetas = np.concatenate(th_all, axis=0)

    dt = time.perf_counter() - t0
    print(f"[Simulate ADS] {total} trees (n in [50, 700]) in {dt:.1f}s ({total / dt:.1f} trees/s)")
    return {
        "train_tts": tts[:n_train],
        "train_thetas": thetas[:n_train],
        "val_tts": tts[n_train : n_train + n_val],
        "val_thetas": thetas[n_train : n_train + n_val],
        "test_tts": tts[n_train + n_val :],
        "test_thetas": thetas[n_train + n_val :],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="5-model macroevolution showcase adding likelihood-free ADS")
    parser.add_argument("--base-dir", type=Path, default=Path("results/macroevolution_trophy_a_sable"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/macroevolution_ads_sable"))
    parser.add_argument("--n-train", type=int, default=30000)
    parser.add_argument("--n-val", type=int, default=1000)
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--shape-epochs", type=int, default=14)
    parser.add_argument("--timing-epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--enc-layers", type=int, default=3)
    parser.add_argument("--dec-layers", type=int, default=3)
    parser.add_argument("--n-ensemble", type=int, default=5)
    parser.add_argument("--n-workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2029)
    parser.add_argument("--only-empirical", action="store_true", help="Skip E1/E2 and run E3/E4 only")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(None)
    print(f"Device: {device}")

    # 1. Simulate or load ADS dataset
    ads_cache = args.out_dir / f"ads_data_{args.n_train}_{args.n_val}_{args.n_test}_s{args.seed}.pkl"
    if ads_cache.exists():
        print(f"Loading cached ADS dataset from {ads_cache}")
        with ads_cache.open("rb") as f:
            ads_ds = pickle.load(f)
    else:
        ads_ds = simulate_ads_dataset(
            args.n_train, args.n_val, args.n_test, n_workers=args.n_workers, seed=args.seed
        )
        with ads_cache.open("wb") as f:
            pickle.dump(ads_ds, f)

    # 2. Train or load 5-member ADS shape & timing ensembles
    s_paths = _macro_ckpt_paths(ckpt_dir, "ADS_iso_shape", args.n_ensemble)
    s_members: list[ConditionalFarmratsPointer] = []
    s_metas: list[dict[str, Any]] = []
    for ens_idx, s_ckpt in enumerate(s_paths):
        if s_ckpt.exists():
            print(f"[Shape] Loading {s_ckpt}")
            sm, s_extra = load_conditional_checkpoint(s_ckpt, device=device)
        else:
            cfg = ConditionalPointerConfig(
                theta_dim=2,
                isochronous=True,
                d_model=args.d_model,
                d_cond=args.d_model,
                num_heads=4,
                num_layers=args.num_layers,
                d_rel=32,
                dropout=0.05,
            )
            sm = ConditionalFarmratsPointer(cfg)
            print(
                f"[Train Shape] ADS [ens {ens_idx + 1}/{args.n_ensemble}] "
                f"(params={sm.num_parameters():,}, epochs={args.shape_epochs})..."
            )
            res = train_conditional_pointer(
                sm,
                [t.seq for t in ads_ds["train_tts"]],
                ads_ds["train_thetas"][:, :2],
                val_seqs=[t.seq for t in ads_ds["val_tts"]],
                val_thetas=ads_ds["val_thetas"][:, :2],
                config=TrainConfig(
                    epochs=args.shape_epochs,
                    batch_size=args.batch_size,
                    lr=5e-4 if args.d_model >= 128 else 1e-3,
                    weight_decay=1e-4,
                    grad_clip=0.5,
                    scheduler="cosine",
                    restore_best=True,
                    seed=args.seed + 1000 * ens_idx,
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
            print(f"  -> ADS shape [ens {ens_idx + 1}] best_val_nll={res.best_val_nll:.3f} ({res.elapsed_seconds:.1f}s)")
        s_members.append(sm.eval())
        s_metas.append(s_extra)
    ads_shape = EnsembleConditionalPointer(s_members).eval()

    t_paths = _macro_ckpt_paths(ckpt_dir, "ADS_iso_timing", args.n_ensemble)
    t_members: list[ConditionalTimingDecoder] = []
    t_metas: list[dict[str, Any]] = []
    for ens_idx, t_ckpt in enumerate(t_paths):
        if t_ckpt.exists():
            print(f"[Timing] Loading {t_ckpt}")
            tm, t_extra = load_timing_checkpoint(t_ckpt, device=device)
        else:
            tcfg = TimingDecoderConfig(
                theta_dim=3,
                timescale_index=2,
                include_root_stem=False,
                d_model=args.d_model,
                d_cond=args.d_model,
                num_heads=4,
                num_encoder_layers=args.enc_layers,
                num_decoder_layers=args.dec_layers,
                num_mixtures=8,
                dropout=0.05,
            )
            tm = ConditionalTimingDecoder(tcfg)
            print(
                f"[Train Timing] ADS [ens {ens_idx + 1}/{args.n_ensemble}] "
                f"(params={tm.num_parameters():,}, epochs={args.timing_epochs})..."
            )
            tres = train_timing_decoder(
                tm,
                ads_ds["train_tts"],
                ads_ds["train_thetas"],
                val_timetrees=ads_ds["val_tts"],
                val_thetas=ads_ds["val_thetas"],
                config=TrainConfig(
                    epochs=args.timing_epochs,
                    batch_size=args.batch_size,
                    lr=2e-3,
                    weight_decay=1e-4,
                    grad_clip=1.0,
                    scheduler="cosine",
                    restore_best=True,
                    seed=args.seed + 1000 * ens_idx + 50,
                    device=str(device),
                    amp=True,
                    bucket_by_length=True,
                ),
            )
            t_extra = {
                "ens_idx": ens_idx,
                "best_val_nll": tres.best_val_nll,
                "final_train_nll": tres.train_nll_history[-1],
                "elapsed_seconds": tres.elapsed_seconds,
            }
            save_timing_checkpoint(t_ckpt, tm, extra=t_extra)
            print(f"  -> ADS timing [ens {ens_idx + 1}] best_val_nll={tres.best_val_nll:.3f} ({tres.elapsed_seconds:.1f}s)")
        t_members.append(tm.eval())
        t_metas.append(t_extra)
    ads_timing = EnsembleTimingDecoder(t_members).eval()

    # 3. Load existing 4 models from base-dir
    base_ckpt_dir = args.base_dir / "checkpoints"
    shape_models: dict[str, Any] = {"ADS": ads_shape}
    timing_models: dict[str, Any] = {"ADS": ads_timing}
    for m in MACRO_MODELS:
        if MACRO_SPECS[m]["exchangeable_shape"]:
            shape_models[m] = None
        else:
            sp = _macro_ckpt_paths(base_ckpt_dir, f"{m}_iso_shape", args.n_ensemble)
            shape_models[m] = EnsembleConditionalPointer(
                [load_conditional_checkpoint(p, device=device)[0] for p in sp]
            )
        tp = _macro_ckpt_paths(base_ckpt_dir, f"{m}_iso_timing", args.n_ensemble)
        timing_models[m] = EnsembleTimingDecoder(
            [load_timing_checkpoint(p, device=device)[0] for p in tp]
        )

    # Load existing 4-model test set from base-dir
    base_pkls = sorted(args.base_dir.glob("macro_data_*.pkl"))
    if not base_pkls:
        raise FileNotFoundError(f"No macro_data_*.pkl found in {args.base_dir}")
    print(f"Loading base 4-model test trees from {base_pkls[-1]}")
    with base_pkls[-1].open("rb") as f:
        base_datasets = pickle.load(f)

    all_datasets = dict(base_datasets)
    all_datasets["ADS"] = ads_ds

    e1_summary: dict[str, Any] = {}
    e2_summary: dict[str, Any] = {}
    out_json = args.out_dir / "ads_5model_summary.json"
    if args.only_empirical and out_json.exists():
        prev = json.loads(out_json.read_text())
        e1_summary = prev.get("E1_5way_synthetic", {})
        e2_summary = prev.get("E2_ads_diagnostics", {})
    if not args.only_empirical:
        # ------------------------------------------------------------------
        # E1: 5-way synthetic model selection (1,000 trees) & ADS recovery
        # ------------------------------------------------------------------
        print("\n=== E1: 5-Way Synthetic Model Selection (CRBD, DD, Protracted, ClaDS, ADS) ===")
        all_test_tts: list[Timetree] = []
        all_true_idx: list[int] = []
        n_per = args.n_test
        for m_idx, m in enumerate(ALL_5_MODELS):
            all_test_tts.extend(all_datasets[m]["test_tts"][:n_per])
            all_true_idx.extend([m_idx] * n_per)
        y_true = np.asarray(all_true_idx, dtype=np.int64)

        ev_full_mat = np.zeros((len(all_test_tts), len(ALL_5_MODELS)), dtype=np.float64)
        ev_shape_mat = np.zeros((len(all_test_tts), len(ALL_5_MODELS)), dtype=np.float64)
        evals_synth: dict[str, dict[str, Any]] = {}
        for m_idx, m in enumerate(ALL_5_MODELS):
            ev = evaluate_macro_model_on_trees(
                m, shape_models[m], timing_models[m], all_test_tts, tau_grid=20, seed=10 + m_idx
            )
            evals_synth[m] = ev
            pts = ev["dimless_pts"]
            lw = ev["log_w_dimless"]
            for i in range(len(all_test_tts)):
                ev_full_mat[i, m_idx] = summarize_weighted(pts, ev["total_marg_ll"][i], lw)["log_evidence"]
                ev_shape_mat[i, m_idx] = summarize_weighted(pts, ev["shape_ll"][i], lw)["log_evidence"]

        pred_full = np.argmax(ev_full_mat, axis=1)
        acc_5way = float(np.mean(pred_full == y_true))
        conf_5way = np.zeros((5, 5), dtype=int)
        for yt, yp in zip(y_true, pred_full, strict=True):
            conf_5way[int(yt), int(yp)] += 1
        per_class_5way = {
            m: float(conf_5way[i, i] / max(1, conf_5way[i].sum()))
            for i, m in enumerate(ALL_5_MODELS)
        }
        print(f"  5-way Full-Timetree Accuracy: {acc_5way * 100:.1f}%")
        print("  Per-class:", {k: f"{v * 100:.1f}%" for k, v in per_class_5way.items()})
        print("  Confusion matrix (rows=true, cols=pred; order=CRBD,DD,Prot,ClaDS,ADS):")
        print(conf_5way)

        clads_idx, ads_idx = ALL_5_MODELS.index("ClaDS"), ALL_5_MODELS.index("ADS")
        h2h_mask = (y_true == clads_idx) | (y_true == ads_idx)
        h2h_true = (y_true[h2h_mask] == ads_idx).astype(int)
        h2h_pred_full = (ev_full_mat[h2h_mask, ads_idx] > ev_full_mat[h2h_mask, clads_idx]).astype(int)
        h2h_pred_shape = (ev_shape_mat[h2h_mask, ads_idx] > ev_shape_mat[h2h_mask, clads_idx]).astype(int)
        h2h_full_acc = float(np.mean(h2h_pred_full == h2h_true))
        h2h_shape_acc = float(np.mean(h2h_pred_shape == h2h_true))
        print(f"  Head-to-head ClaDS vs. ADS (400 trees): Full={h2h_full_acc * 100:.1f}% | Shape-only={h2h_shape_acc * 100:.1f}%")

        ev_ads = evals_synth["ADS"]
        sl_ads = slice(ads_idx * n_per, (ads_idx + 1) * n_per)
        pts_a = ev_ads["dimless_pts"]
        lw_a = ev_ads["log_w_dimless"]
        yt_ads = all_datasets["ADS"]["test_thetas"][:n_per]

        means_f, ci05_f, ci95_f = np.zeros((n_per, 2)), np.zeros((n_per, 2)), np.zeros((n_per, 2))
        means_s, ci05_s, ci95_s = np.zeros((n_per, 2)), np.zeros((n_per, 2)), np.zeros((n_per, 2))
        for i in range(n_per):
            pf = summarize_weighted(pts_a, ev_ads["total_marg_ll"][sl_ads][i], lw_a)
            ps = summarize_weighted(pts_a, ev_ads["shape_ll"][sl_ads][i], lw_a)
            means_f[i], ci05_f[i], ci95_f[i] = pf["mean"], pf["ci_05"], pf["ci_95"]
            means_s[i], ci05_s[i], ci95_s[i] = ps["mean"], ps["ci_05"], ps["ci_95"]

        ads_recovery = {}
        for j, pname in enumerate(("phi_s", "turnover")):
            rf = regression_metrics(yt_ads[:, j], means_f[:, j], ci05_f[:, j], ci95_f[:, j])
            rs = regression_metrics(yt_ads[:, j], means_s[:, j], ci05_s[:, j], ci95_s[:, j])
            ads_recovery[pname] = {"full_timetree": rf, "shape_only": rs}
            print(
                f"  [ADS {pname:8s}] Full: r={rf['r']:.3f}, RMSE={rf['rmse']:.3f}, CI90={rf['ci90_coverage']*100:.0f}% | "
                f"Shape: r={rs['r']:.3f}, RMSE={rs['rmse']:.3f}, CI90={rs['ci90_coverage']*100:.0f}%"
            )

        e1_summary = {
            "models": list(ALL_5_MODELS),
            "accuracy_5way_full": acc_5way,
            "per_class_5way_full": per_class_5way,
            "confusion_matrix_5way_full": conf_5way.tolist(),
            "clads_vs_ads_head2head_full_acc": h2h_full_acc,
            "clads_vs_ads_head2head_shape_acc": h2h_shape_acc,
            "ads_parameter_recovery": ads_recovery,
        }

        # ------------------------------------------------------------------
        # E2: ADS Nested Shape-vs.-Timing Fisher + Clock-Warp Stress Test
        # ------------------------------------------------------------------
        print("\n=== E2: ADS Nested Fisher & Clock-Warp Stress Test ===")
        joint_ads = ShapeFirstTimetreeModel(ads_shape, ads_timing, shape_param_indices=(0, 1))
        rng_f = np.random.default_rng(404)
        ads_fisher_tts = [simulate_ads(1.0, 0.45, 0.25, int(rng_f.integers(150, 351)), rng=rng_f) for _ in range(40)]
        f_ads = nested_fisher_decomposition(
            joint_ads,
            ads_fisher_tts,
            np.array([0.45, 0.25, 1.0], dtype=np.float64),
        )
        ads_param_names = ("phi_s", "turnover", "tau")
        print(
            "  ADS Nested Fisher shape fractions: "
            + ", ".join(f"{n}={v*100:.1f}%" for n, v in zip(ads_param_names, f_ads.shape_fraction_diag, strict=True))
        )

        ads_sub = ads_ds["test_tts"][:50]
        ads_th_sub = ads_ds["test_thetas"][:50]
        warp_ads: dict[str, Any] = {}
        for wname, wfn in [("identity", None), ("power_0.5", power_clock_warp(0.5)), ("power_2.0", power_clock_warp(2.0))]:
            w_tts = ads_sub if wfn is None else [warp_isochronous_timetree(t, wfn) for t in ads_sub]
            ev_w = evaluate_macro_model_on_trees("ADS", ads_shape, ads_timing, w_tts, tau_grid=20, seed=77)
            pf_phi = [summarize_weighted(ev_w["dimless_pts"], ev_w["total_marg_ll"][i], ev_w["log_w_dimless"])["mean"][0] for i in range(50)]
            ps_phi = [summarize_weighted(ev_w["dimless_pts"], ev_w["shape_ll"][i], ev_w["log_w_dimless"])["mean"][0] for i in range(50)]
            rf_w = regression_metrics(ads_th_sub[:, 0], np.asarray(pf_phi))
            rs_w = regression_metrics(ads_th_sub[:, 0], np.asarray(ps_phi))
            warp_ads[wname] = {
                "full_phi_r": rf_w["r"], "full_phi_rmse": rf_w["rmse"],
                "shape_phi_r": rs_w["r"], "shape_phi_rmse": rs_w["rmse"],
            }
            print(f"  [ADS warp {wname:9s}] Full phi_s r={rf_w['r']:.3f} (RMSE={rf_w['rmse']:.3f}) | Shape phi_s r={rs_w['r']:.3f}")

        e2_summary = {
            "nested_fisher": {
                "param_names": list(ads_param_names),
                "diag_fisher_shape": np.diag(f_ads.fisher_shape).tolist(),
                "diag_fisher_timing": np.diag(f_ads.fisher_timing).tolist(),
                "shape_fraction": f_ads.shape_fraction_diag.tolist(),
                "timing_fraction": (1.0 - f_ads.shape_fraction_diag).tolist(),
            },
            "clock_warp": warp_ads,
        }

    # ------------------------------------------------------------------
    # E3: Empirical Cetaceans, Conifers, Eucalypts (5 models!)
    # ------------------------------------------------------------------
    print("\n=== E3: Empirical Cetaceans, Conifers, Eucalypts (5-Model Bayes Factors & Colless PPC) ===")
    emp_specs = [
        ("cetaceans", DEEP_BD_EMPIRICAL_DIR / "cetaceans.nwk"),
        ("conifers", DEEP_BD_EMPIRICAL_DIR / "conifers.nwk"),
        ("eucalypts", DEEP_BD_EMPIRICAL_DIR / "eucalypts.nwk"),
    ]
    emp_names, emp_tts = [], []
    for cname, path in emp_specs:
        emp_names.append(cname)
        emp_tts.append(newick_to_isochronous_timetree(path.read_text(), rng=np.random.default_rng(0)))

    # Use seed=77 + idx to match macroevolution_trophy_a.py M3 identically on the 4 shared models.
    emp_evals = {
        m: evaluate_macro_model_on_trees(m, shape_models[m], timing_models[m], emp_tts, tau_grid=24, seed=77 + idx)
        for idx, m in enumerate(ALL_5_MODELS)
    }
    emp_results: dict[str, Any] = {}
    rng_ppc = np.random.default_rng(2029)
    n_ppc = 200
    for i, cname in enumerate(emp_names):
        tt = emp_tts[i]
        ev_f = {
            m: summarize_weighted(emp_evals[m]["dimless_pts"], emp_evals[m]["total_marg_ll"][i], emp_evals[m]["log_w_dimless"])["log_evidence"]
            for m in ALL_5_MODELS
        }
        ev_s = {
            m: summarize_weighted(emp_evals[m]["dimless_pts"], emp_evals[m]["shape_ll"][i], emp_evals[m]["log_w_dimless"])["log_evidence"]
            for m in ALL_5_MODELS
        }
        p_crbd_f = summarize_weighted(emp_evals["CRBD"]["dimless_pts"], emp_evals["CRBD"]["total_marg_ll"][i], emp_evals["CRBD"]["log_w_dimless"])
        p_clads_f = summarize_weighted(emp_evals["ClaDS"]["dimless_pts"], emp_evals["ClaDS"]["total_marg_ll"][i], emp_evals["ClaDS"]["log_w_dimless"])
        p_ads_f = summarize_weighted(emp_evals["ADS"]["dimless_pts"], emp_evals["ADS"]["total_marg_ll"][i], emp_evals["ADS"]["log_w_dimless"])
        p_ads_s = summarize_weighted(emp_evals["ADS"]["dimless_pts"], emp_evals["ADS"]["shape_ll"][i], emp_evals["ADS"]["log_w_dimless"])

        # True posterior predictive Colless checks (n_ppc = 200 posterior parameter draws per model)
        emp_col = colless_index(tt.seq)
        ppc_hom, ppc_clads, ppc_ads = [], [], []
        w_crbd, pts_crbd = p_crbd_f["weights"], emp_evals["CRBD"]["dimless_pts"]
        w_clads, pts_clads = p_clads_f["weights"], emp_evals["ClaDS"]["dimless_pts"]
        w_ads, pts_a_emp = p_ads_f["weights"], emp_evals["ADS"]["dimless_pts"]
        for _ in range(n_ppc):
            k_h = int(rng_ppc.choice(len(w_crbd), p=w_crbd))
            ppc_hom.append(colless_index(simulate_crbd(1.0, float(pts_crbd[k_h, 0]), tt.n_tips, rng=rng_ppc).seq))
        for _ in range(n_ppc):
            k_c = int(rng_ppc.choice(len(w_clads), p=w_clads))
            sig_d, alp_d, eps_d = float(pts_clads[k_c, 0]), float(pts_clads[k_c, 1]), float(pts_clads[k_c, 2])
            try:
                ppc_clads.append(colless_index(simulate_clads(1.0, sig_d, alp_d, eps_d, tt.n_tips, rng=rng_ppc).seq))
            except RuntimeError:
                pass
        for _ in range(n_ppc):
            k_a = int(rng_ppc.choice(len(w_ads), p=w_ads))
            phi_d, eps_d = float(pts_a_emp[k_a, 0]), float(pts_a_emp[k_a, 1])
            try:
                ppc_ads.append(colless_index(simulate_ads(1.0, phi_d, eps_d, tt.n_tips, rng=rng_ppc).seq))
            except RuntimeError:
                pass
        hom_q025, hom_q975 = float(np.quantile(ppc_hom, 0.025)), float(np.quantile(ppc_hom, 0.975))
        cl_q025, cl_q975 = float(np.quantile(ppc_clads, 0.025)), float(np.quantile(ppc_clads, 0.975))
        ads_q025, ads_q975 = float(np.quantile(ppc_ads, 0.025)), float(np.quantile(ppc_ads, 0.975))
        hom_pass = bool(hom_q025 <= emp_col <= hom_q975)
        clads_pass = bool(cl_q025 <= emp_col <= cl_q975)
        ads_pass = bool(ads_q025 <= emp_col <= ads_q975)

        best_f = max(ev_f, key=lambda k: ev_f[k])
        best_s = max(ev_s, key=lambda k: ev_s[k])
        emp_results[cname] = {
            "n_tips": tt.n_tips,
            "empirical_colless": emp_col,
            "log_evidence_full": ev_f,
            "log_evidence_shape": ev_s,
            "best_full": best_f,
            "best_shape": best_s,
            "log_bf_clads_vs_best_homog_full": ev_f["ClaDS"] - max(ev_f["CRBD"], ev_f["DD"]),
            "log_bf_clads_vs_homog_shape": ev_s["ClaDS"] - ev_s["CRBD"],
            "log_bf_clads_vs_ads_full": ev_f["ClaDS"] - ev_f["ADS"],
            "log_bf_clads_vs_ads_shape": ev_s["ClaDS"] - ev_s["ADS"],
            "log_bf_ads_vs_best_homog_full": ev_f["ADS"] - max(ev_f["CRBD"], ev_f["DD"]),
            "log_bf_ads_vs_homog_shape": ev_s["ADS"] - ev_s["CRBD"],
            "ads_posterior_full": {
                "phi_s": [float(p_ads_f["mean"][0]), float(p_ads_f["ci_05"][0]), float(p_ads_f["ci_95"][0])],
                "turnover": [float(p_ads_f["mean"][1]), float(p_ads_f["ci_05"][1]), float(p_ads_f["ci_95"][1])],
            },
            "ads_posterior_shape": {
                "phi_s": [float(p_ads_s["mean"][0]), float(p_ads_s["ci_05"][0]), float(p_ads_s["ci_95"][0])],
                "turnover": [float(p_ads_s["mean"][1]), float(p_ads_s["ci_05"][1]), float(p_ads_s["ci_95"][1])],
            },
            "colless_ppc_200draws": {
                "n_draws": n_ppc,
                "homog_95_interval": [hom_q025, hom_q975],
                "homog_passes": hom_pass,
                "clads_95_interval": [cl_q025, cl_q975],
                "clads_passes": clads_pass,
                "ads_95_interval": [ads_q025, ads_q975],
                "ads_passes": ads_pass,
            },
            "ads_colless_ppc": {"interval_95": [ads_q025, ads_q975], "passes": ads_pass},
        }
        print(
            f"  [{cname:9s} n={tt.n_tips:3d}] Best: Full={best_f} (ClaDS-Hom={ev_f['ClaDS']-max(ev_f['CRBD'],ev_f['DD']):+.1f}, "
            f"ClaDS-ADS={ev_f['ClaDS']-ev_f['ADS']:+.1f}, ADS-Hom={ev_f['ADS']-max(ev_f['CRBD'],ev_f['DD']):+.1f}) | "
            f"Shape={best_s} (ClaDS-Hom={ev_s['ClaDS']-ev_s['CRBD']:+.1f}, ClaDS-ADS={ev_s['ClaDS']-ev_s['ADS']:+.1f}, ADS-Hom={ev_s['ADS']-ev_s['CRBD']:+.1f})"
        )
        print(
            f"    Colless PPC (200 posterior draws): emp={emp_col:.4f} | Hom=[{hom_q025:.3f},{hom_q975:.3f}] ({hom_pass}) | "
            f"ClaDS=[{cl_q025:.3f},{cl_q975:.3f}] ({clads_pass}) | ADS=[{ads_q025:.3f},{ads_q975:.3f}] ({ads_pass})"
        )

    # ------------------------------------------------------------------
    # E4: 42 Jetz Bird Clades (5-Model Exact Pooled Bayes Factors + Speed!)
    # ------------------------------------------------------------------
    print("\n=== E4: 42 Jetz Bird Clades (5-Model Comparison + Wall-Clock Timing) ===")
    bird_names, bird_tts, maliet_maps = [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with zipfile.ZipFile(CLADS_BIRDS_ZIP) as zf:
            for fname in sorted(n for n in zf.namelist() if n.endswith(".Rdata")):
                conv = rdata.conversion.convert(rdata.parser.parse_data(zf.read(fname)))
                tr = conv["tree"]
                maps = conv["MAPS"]
                root = r_phylo_to_tree(tr["edge"], tr["edge.length"], list(tr["tip.label"]))
                bird_tts.append(tree_to_isochronous_timetree(root, rng=np.random.default_rng(0)))
                bird_names.append(fname[:-6])
                maliet_maps.append([float(maps[0]), float(maps[1]), float(maps[2]), float(maps[3])])
    maliet_arr = np.asarray(maliet_maps, dtype=np.float64)

    bird_evals: dict[str, dict[str, Any]] = {}
    per_model_seconds: dict[str, float] = {}
    for idx, m in enumerate(ALL_5_MODELS):
        if device.type == "cuda":
            torch.cuda.synchronize()
        tm0 = time.perf_counter()
        bird_evals[m] = evaluate_macro_model_on_trees(m, shape_models[m], timing_models[m], bird_tts, tau_grid=20, seed=123 + idx)
        if device.type == "cuda":
            torch.cuda.synchronize()
        per_model_seconds[m] = time.perf_counter() - tm0
    t_5models_birds = float(sum(per_model_seconds.values()))
    t_clads_birds = float(per_model_seconds["ClaDS"])

    # Dense 1024-QMC MAP-to-MAP diagnostic against published Maliet ClaDS2 MAPs on the 40 in-prior clades
    old_qmc = MACRO_SPECS["ClaDS"]["dimless_qmc"]
    MACRO_SPECS["ClaDS"]["dimless_qmc"] = 1024
    ev_dense_c = evaluate_macro_model_on_trees("ClaDS", shape_models["ClaDS"], timing_models["ClaDS"], bird_tts, tau_grid=20, seed=999)
    MACRO_SPECS["ClaDS"]["dimless_qmc"] = old_qmc
    map_dense = ev_dense_c["dimless_pts"][np.argmax(ev_dense_c["total_marg_ll"], axis=1)]
    in_box = (maliet_arr[:, 0] <= 0.90) & (maliet_arr[:, 1] >= 0.40)
    slope_sig_in_box = float(np.polyfit(maliet_arr[in_box, 0], map_dense[in_box, 0], 1)[0])
    slope_alp_in_box = float(np.polyfit(maliet_arr[in_box, 1], map_dense[in_box, 1], 1)[0])
    print(f"  ClaDS-only timing: {t_clads_birds:.2f}s | 1024-QMC MAP slopes ({int(in_box.sum())}/42 in-prior): sigma={slope_sig_in_box:.3f}, alpha={slope_alp_in_box:.3f}")

    best_f_counts = {m: 0 for m in ALL_5_MODELS}
    best_s_counts = {m: 0 for m in ("CRBD", "Protracted", "ClaDS", "ADS")}
    for i in range(len(bird_tts)):
        ev_f = {
            m: summarize_weighted(bird_evals[m]["dimless_pts"], bird_evals[m]["total_marg_ll"][i], bird_evals[m]["log_w_dimless"])["log_evidence"]
            for m in ALL_5_MODELS
        }
        ev_s = {
            m: summarize_weighted(bird_evals[m]["dimless_pts"], bird_evals[m]["shape_ll"][i], bird_evals[m]["log_w_dimless"])["log_evidence"]
            for m in ("CRBD", "Protracted", "ClaDS", "ADS")
        }
        best_f_counts[max(ev_f, key=lambda k: ev_f[k])] += 1
        best_s_counts[max(ev_s, key=lambda k: ev_s[k])] += 1

    pooled_f = {
        m: summarize_weighted(bird_evals[m]["dimless_pts"], bird_evals[m]["total_marg_ll"].sum(axis=0), bird_evals[m]["log_w_dimless"])["log_evidence"]
        for m in ALL_5_MODELS
    }
    pooled_s = {
        m: summarize_weighted(bird_evals[m]["dimless_pts"], bird_evals[m]["shape_ll"].sum(axis=0), bird_evals[m]["log_w_dimless"])["log_evidence"]
        for m in ("CRBD", "Protracted", "ClaDS", "ADS")
    }
    pooled_ads_f = summarize_weighted(
        bird_evals["ADS"]["dimless_pts"], bird_evals["ADS"]["total_marg_ll"].sum(axis=0), bird_evals["ADS"]["log_w_dimless"]
    )
    pooled_ads_s = summarize_weighted(
        bird_evals["ADS"]["dimless_pts"], bird_evals["ADS"]["shape_ll"].sum(axis=0), bird_evals["ADS"]["log_w_dimless"]
    )

    print(f"  All 5 models on 42 bird clades: {t_5models_birds:.2f}s total ({t_5models_birds / 42 * 1000:.1f} ms/clade)")
    print(f"  Per-clade winner (Full):  {best_f_counts}")
    print(f"  Per-clade winner (Shape): {best_s_counts}")
    print("  Pooled log-evidence (Full):  " + ", ".join(f"{m}={pooled_f[m]:.1f}" for m in ALL_5_MODELS))
    print("  Pooled log-evidence (Shape): " + ", ".join(f"{m}={pooled_s[m]:.1f}" for m in ("CRBD", "Protracted", "ClaDS", "ADS")))
    print(
        f"  Pooled ADS posterior (Full): phi_s={pooled_ads_f['mean'][0]:.3f} [{pooled_ads_f['ci_05'][0]:.3f},{pooled_ads_f['ci_95'][0]:.3f}], "
        f"eps={pooled_ads_f['mean'][1]:.3f}"
    )
    print(
        f"  Pooled ADS posterior (Shape): phi_s={pooled_ads_s['mean'][0]:.3f} [{pooled_ads_s['ci_05'][0]:.3f},{pooled_ads_s['ci_95'][0]:.3f}]"
    )

    summary = {
        "config": {
            "base_dir": str(args.base_dir),
            "out_dir": str(args.out_dir),
            "n_train": args.n_train,
            "n_val": args.n_val,
            "n_test": args.n_test,
            "n_ensemble": args.n_ensemble,
            "d_model": args.d_model,
            "ads_bounds": ADS_SPEC["dimless_bounds"],
            "ads_qmc": ADS_SPEC["dimless_qmc"],
        },
        "training_ads": {"shape": s_metas, "timing": t_metas},
        "E1_5way_synthetic": e1_summary,
        "E2_ads_diagnostics": e2_summary,
        "E3_empirical_de_la_pena": emp_results,
        "E4_birds_42_clades": {
            "wall_clock_seconds_clads_only": t_clads_birds,
            "wall_clock_seconds_per_model": per_model_seconds,
            "wall_clock_seconds_5models": t_5models_birds,
            "clads_1024qmc_in_box_map_slopes": {
                "n_in_box": int(in_box.sum()),
                "sigma_slope": slope_sig_in_box,
                "alpha_slope": slope_alp_in_box,
            },
            "per_clade_best_full": best_f_counts,
            "per_clade_best_shape": best_s_counts,
            "pooled_log_evidence_full": pooled_f,
            "pooled_log_evidence_shape": pooled_s,
            "pooled_ads_full": {
                "phi_s": [float(pooled_ads_f["mean"][0]), float(pooled_ads_f["ci_05"][0]), float(pooled_ads_f["ci_95"][0])],
                "turnover": [float(pooled_ads_f["mean"][1]), float(pooled_ads_f["ci_05"][1]), float(pooled_ads_f["ci_95"][1])],
            },
            "pooled_ads_shape": {
                "phi_s": [float(pooled_ads_s["mean"][0]), float(pooled_ads_s["ci_05"][0]), float(pooled_ads_s["ci_95"][0])],
                "turnover": [float(pooled_ads_s["mean"][1]), float(pooled_ads_s["ci_05"][1]), float(pooled_ads_s["ci_95"][1])],
            },
        },
    }
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    main()
