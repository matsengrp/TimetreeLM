"""Refined fp32 pooled adaptive-tau + Sobol box-refinement runner for Track B (#2).

Supports one-model-per-job execution with incremental JSON checkpointing so long GPU
runs never lose progress on timeout, plus a --task merge mode that assembles the
complete B1 (Table 1) and B2 (K=1, 5, 20 pooling) summary and before/after table,
and a --task seed_check mode for the two-seed BDEI/BDSS verification criterion.

Usage:
    python -m benchmarks.refine_viral_track_b --task b1 --model BD --cache-dir results/track_b_refined
    python -m benchmarks.refine_viral_track_b --task b2 --model BD --cache-dir results/track_b_refined
    python -m benchmarks.refine_viral_track_b --task seed_check --model BDEI --cache-dir results/track_b_refined
    python -m benchmarks.refine_viral_track_b --task merge --cache-dir results/track_b_refined \
        --old-summary results/phylodeep_track_b_sable/track_b_summary.json \
        --out-summary results/track_b_refined/track_b_summary.json
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from benchmarks.phylodeep_bridge import (
    load_fig3_benchmark,
    load_supp_table5_model_selection,
)
from benchmarks.phylodeep_track_a import confusion_and_accuracy, regression_metrics
from benchmarks.phylodeep_track_b import (
    MODEL_NAMES,
    TIMETREE_SPECS,
    _load_shape_model_or_ensemble,
    _timing_ckpt_paths,
)
from benchmarks.viral_adaptive_inference import (
    DEFAULT_STAGE_COUNTS,
    NeuralViralGroupEvaluator,
    refine_viral_group_posterior,
)
from timetreelm.timetree import Timetree, newick_to_timetree
from timetreelm.timetree_model import (
    EnsembleTimingDecoder,
    ShapeFirstTimetreeModel,
    load_timing_checkpoint,
)
from timetreelm.training import resolve_device


def load_viral_joint_model(
    model_name: str,
    track_a_dir: Path,
    track_b_dir: Path,
    *,
    n_ensemble: int = 5,
    device: torch.device,
) -> ShapeFirstTimetreeModel:
    spec = TIMETREE_SPECS[model_name]
    shape_m = _load_shape_model_or_ensemble(
        track_a_dir, model_name, n_ensemble=n_ensemble, device=device
    )
    t_paths = _timing_ckpt_paths(track_b_dir / "checkpoints", model_name, n_ensemble)
    t_members = [load_timing_checkpoint(p, device=device)[0].eval() for p in t_paths]
    timing_m = (
        t_members[0] if n_ensemble == 1 else EnsembleTimingDecoder(t_members).eval()
    )
    return ShapeFirstTimetreeModel(
        shape_m.to(device=device, dtype=torch.float32).eval(),
        timing_m.to(device=device, dtype=torch.float32).eval(),
        shape_param_indices=spec["shape_param_indices"],
    )


def _load_fig3_trees() -> tuple[dict[str, Any], list[Timetree], np.ndarray, list[str]]:
    fig3 = load_fig3_benchmark()
    all_tts: list[Timetree] = []
    all_sp: list[float] = []
    true_labels: list[str] = []
    for m in MODEL_NAMES:
        for nwk in fig3[m]["newicks"]:
            all_tts.append(newick_to_timetree(nwk, include_root_stem=True))
        all_sp.extend(fig3[m]["target"]["sampling_proba"].to_numpy().tolist())
        true_labels.extend([m] * 100)
    return fig3, all_tts, np.asarray(all_sp, dtype=np.float64), true_labels


def run_b1_model(
    model_name: str,
    joint_model: ShapeFirstTimetreeModel,
    cache_dir: Path,
    *,
    tau_coarse: int = 24,
    tau_grid: int = 24,
    log_drop: float = 15.0,
    seed_base: int = 42,
    save_every: int = 10,
) -> dict[str, Any]:
    """Evaluate one model across all 300 Fig_3 trees with incremental JSON checkpointing."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"b1_{model_name}.json"
    _, all_tts, sp_arr, _ = _load_fig3_trees()
    stage_counts = DEFAULT_STAGE_COUNTS["single"][model_name]
    m_idx = MODEL_NAMES.index(model_name)

    if out_path.exists():
        data = json.loads(out_path.read_text())
        records: dict[str, Any] = data.get("trees", {})
        print(f"[B1 {model_name}] Resuming from {len(records)}/300 cached trees", flush=True)
    else:
        records = {}

    t0 = time.perf_counter()
    done_now = 0
    for i, tt in enumerate(all_tts):
        key = str(i)
        if key in records:
            continue
        ev = NeuralViralGroupEvaluator(
            joint_model, [tt], np.array([sp_arr[i]], dtype=np.float64), amp=False
        )
        res = refine_viral_group_posterior(
            model_name,
            ev.evaluate_adaptive_tau,
            stage_counts=stage_counts,
            stage_tau_schedule=((24, 12), (16, 12), (tau_coarse, tau_grid)),
            log_drop=log_drop,
            seed=seed_base + 1000 * m_idx + i,
        )
        records[key] = res
        done_now += 1
        if done_now % save_every == 0 or i == len(all_tts) - 1:
            elapsed = time.perf_counter() - t0
            ess_vals = [r["ess"] for r in records.values()]
            wm_vals = [r["wall_mass"] for r in records.values()]
            out_obj = {
                "model": model_name,
                "task": "b1",
                "stage_counts": list(stage_counts),
                "tau_coarse": tau_coarse,
                "tau_grid": tau_grid,
                "log_drop": log_drop,
                "n_completed": len(records),
                "min_ess": float(min(ess_vals)),
                "median_ess": float(np.median(ess_vals)),
                "max_wall_mass": float(max(wm_vals)),
                "trees": records,
            }
            out_path.write_text(json.dumps(out_obj, indent=2))
            rate = elapsed / max(1, done_now)
            rem = rate * (len(all_tts) - len(records))
            print(
                f"  [B1 {model_name}] {len(records):3d}/300 | {rate:.2f}s/tree "
                f"(rem ~{rem/60:.1f}m) | minESS={min(ess_vals):.1f} "
                f"medESS={np.median(ess_vals):.1f} maxWM={max(wm_vals):.4f}",
                flush=True,
            )

    return json.loads(out_path.read_text())


def run_b2_model(
    model_name: str,
    joint_model: ShapeFirstTimetreeModel,
    track_a_dir: Path,
    cache_dir: Path,
    *,
    k_values: tuple[int, ...] = (1, 5, 20),
    group_start: int = 0,
    group_end: int | None = None,
    shard_tag: str = "",
    n_groups_per_model: int = 20,
    data_seed: int = 2803,
    tau_coarse: int = 16,
    tau_grid: int = 16,
    log_drop: float = 15.0,
    seed_base: int = 303,
    save_every: int = 2,
) -> dict[str, Any]:
    """Evaluate one model across multi-K groups incrementally (supports K/group sharding)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{shard_tag}" if shard_tag else ""
    out_path = cache_dir / f"b2_{model_name}{suffix}.json"
    pkl_path = track_a_dir / f"multi_k_data_g{n_groups_per_model}_k20_s{data_seed}.pkl"
    with open(pkl_path, "rb") as f:
        groups = pickle.load(f)
    g_lo = max(0, int(group_start))
    g_hi = len(groups) if group_end is None else min(len(groups), int(group_end))
    target_indices = list(range(g_lo, g_hi))

    m_idx = MODEL_NAMES.index(model_name)
    if out_path.exists():
        data = json.loads(out_path.read_text())
        by_k: dict[str, dict[str, Any]] = data.get("by_K", {})
        print(
            f"[B2 {model_name}{suffix}] Resuming cache: "
            + ", ".join(f"{kk}:{len(vv)}/{len(target_indices)}" for kk, vv in by_k.items()),
            flush=True,
        )
    else:
        by_k = {f"K={k}": {} for k in k_values}

    t0 = time.perf_counter()
    for k in k_values:
        k_key = f"K={k}"
        by_k.setdefault(k_key, {})
        stage_counts = DEFAULT_STAGE_COUNTS["single" if k == 1 else "pooled"][model_name]
        done_now = 0
        t_k = time.perf_counter()
        for pos, g_idx in enumerate(target_indices):
            grp = groups[g_idx]
            g_key = str(g_idx)
            if g_key in by_k[k_key]:
                continue
            tts_k = [
                newick_to_timetree(nwk, include_root_stem=True)
                for nwk in grp["newicks"][:k]
            ]
            rho = float(grp["params"]["sampling_proba"])
            sp_k = np.full(k, rho, dtype=np.float64)
            ev = NeuralViralGroupEvaluator(joint_model, tts_k, sp_k, amp=False)
            res = refine_viral_group_posterior(
                model_name,
                ev.evaluate_adaptive_tau,
                stage_counts=stage_counts,
                stage_tau_schedule=((24, 12), (16, 12), (tau_coarse, tau_grid)),
                log_drop=log_drop,
                seed=seed_base + 10000 * m_idx + 100 * k + g_idx,
            )
            by_k[k_key][g_key] = res
            done_now += 1
            if done_now % save_every == 0 or pos == len(target_indices) - 1:
                ess_v = [r["ess"] for r in by_k[k_key].values()]
                wm_v = [r["wall_mass"] for r in by_k[k_key].values()]
                out_obj = {
                    "model": model_name,
                    "task": "b2",
                    "shard_tag": shard_tag,
                    "group_range": [g_lo, g_hi],
                    "k_values": list(k_values),
                    "tau_coarse": tau_coarse,
                    "tau_grid": tau_grid,
                    "log_drop": log_drop,
                    "elapsed_s": float(time.perf_counter() - t0),
                    "by_K": by_k,
                }
                out_path.write_text(json.dumps(out_obj, indent=2))
                rate = (time.perf_counter() - t_k) / max(1, done_now)
                done_in_slice = sum(1 for i in target_indices if str(i) in by_k[k_key])
                rem = rate * (len(target_indices) - done_in_slice)
                print(
                    f"  [B2 {model_name}{suffix} {k_key:4s}] {done_in_slice:2d}/{len(target_indices)} | "
                    f"{rate:.1f}s/grp (rem ~{rem/60:.1f}m) | "
                    f"minESS={min(ess_v):.1f} medESS={np.median(ess_v):.1f} maxWM={max(wm_v):.4f}",
                    flush=True,
                )

    return json.loads(out_path.read_text())


def run_seed_check_model(
    model_name: str,
    joint_model: ShapeFirstTimetreeModel,
    track_a_dir: Path,
    cache_dir: Path,
    *,
    k_values: tuple[int, ...] = (1, 5, 20),
    n_check_groups: int = 3,
    tau_coarse: int = 24,
    tau_grid: int = 24,
    log_drop: float = 15.0,
) -> dict[str, Any]:
    """Two-seed network check required by #2 for BDEI and BDSS at K=1, 5, 20."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"seed_check_{model_name}.json"
    pkl_path = track_a_dir / "multi_k_data_g20_k20_s2803.pkl"
    with open(pkl_path, "rb") as f:
        groups = pickle.load(f)
    m_groups = [(i, g) for i, g in enumerate(groups) if g["model"] == model_name][:n_check_groups]

    report: dict[str, Any] = {"model": model_name, "checks": {}}
    for k in k_values:
        k_key = f"K={k}"
        stage_counts = DEFAULT_STAGE_COUNTS["single" if k == 1 else "pooled"][model_name]
        rows = []
        for g_idx, grp in m_groups:
            tts_k = [
                newick_to_timetree(nwk, include_root_stem=True)
                for nwk in grp["newicks"][:k]
            ]
            rho = float(grp["params"]["sampling_proba"])
            ev = NeuralViralGroupEvaluator(
                joint_model, tts_k, np.full(k, rho, dtype=np.float64), amp=False
            )
            sched = ((24, 12), (16, 12), (tau_coarse, tau_grid))
            r1 = refine_viral_group_posterior(
                model_name,
                ev.evaluate_adaptive_tau,
                stage_counts=stage_counts,
                stage_tau_schedule=sched,
                log_drop=log_drop,
                seed=7001 + 100 * k + g_idx,
            )
            r2 = refine_viral_group_posterior(
                model_name,
                ev.evaluate_adaptive_tau,
                stage_counts=stage_counts,
                stage_tau_schedule=sched,
                log_drop=log_drop,
                seed=9001 + 100 * k + g_idx,
            )
            dlogz = abs(r1["log_evidence"] - r2["log_evidence"])
            widths = np.maximum(
                np.array(r1["ci_95"]) - np.array(r1["ci_05"]), 1e-6
            )
            d_lo = np.max(np.abs(np.array(r1["ci_05"]) - np.array(r2["ci_05"])) / widths)
            d_hi = np.max(np.abs(np.array(r1["ci_95"]) - np.array(r2["ci_95"])) / widths)
            row = {
                "group_idx": g_idx,
                "dlogZ": float(dlogz),
                "max_ci_rel_diff": float(max(d_lo, d_hi)),
                "ess_seed1": float(r1["ess"]),
                "ess_seed2": float(r2["ess"]),
                "wall_mass_seed1": float(r1["wall_mass"]),
                "wall_mass_seed2": float(r2["wall_mass"]),
                "pass": bool(
                    dlogz <= 0.1
                    and max(d_lo, d_hi) <= 0.05
                    and min(r1["ess"], r2["ess"]) >= 100.0
                ),
            }
            rows.append(row)
            report["checks"][k_key] = rows
            out_path.write_text(json.dumps(report, indent=2))
            print(
                f"  [SeedCheck {model_name} {k_key:4s} g={g_idx:2d}] "
                f"|dlogZ|={dlogz:.4f} max_ci_diff={max(d_lo, d_hi)*100:.2f}% "
                f"ESS=({r1['ess']:.1f}, {r2['ess']:.1f}) pass={row['pass']}",
                flush=True,
            )
    return report


def merge_and_summarize(
    cache_dir: Path,
    track_a_dir: Path,
    *,
    old_summary_path: Path | None,
    out_summary_path: Path,
) -> dict[str, Any]:
    """Assemble per-model B1 and B2 caches into full track_b_summary.json + before/after table."""
    fig3, _, _, true_labels_b1 = _load_fig3_trees()
    st5 = load_supp_table5_model_selection()
    track_a_path = track_a_dir / "track_a_summary.json"
    track_a_res = (
        json.loads(track_a_path.read_text())["A1_fig3"]
        if track_a_path.exists()
        else None
    )

    # --- Merge B1 ---
    b1_caches = {m: json.loads((cache_dir / f"b1_{m}.json").read_text()) for m in MODEL_NAMES}
    log_ev_b1 = np.zeros((300, 3), dtype=np.float64)
    post_b1: dict[str, dict[str, np.ndarray]] = {}
    b1_diagnostics: dict[str, dict[str, float]] = {}

    for m_idx, m in enumerate(MODEL_NAMES):
        trees = b1_caches[m]["trees"]
        d_free = len(TIMETREE_SPECS[m]["all_free_names"])
        means = np.zeros((300, d_free))
        ci05 = np.zeros((300, d_free))
        ci95 = np.zeros((300, d_free))
        inc_m = np.zeros(300)
        inc_05 = np.zeros(300)
        inc_95 = np.zeros(300)
        ess_list, wm_list = [], []
        for i in range(300):
            r = trees[str(i)]
            log_ev_b1[i, m_idx] = r["log_evidence"]
            means[i] = r["mean"]
            ci05[i] = r["ci_05"]
            ci95[i] = r["ci_95"]
            ess_list.append(r["ess"])
            wm_list.append(r["wall_mass"])
            if m == "BDEI":
                inc_m[i] = r["incubation_period"]["mean"]
                inc_05[i] = r["incubation_period"]["ci_05"]
                inc_95[i] = r["incubation_period"]["ci_95"]
        post_b1[m] = {
            "mean": means,
            "ci_05": ci05,
            "ci_95": ci95,
            "inc_p_mean": inc_m,
            "inc_p_ci05": inc_05,
            "inc_p_ci95": inc_95,
        }
        b1_diagnostics[m] = {
            "min_ess": float(min(ess_list)),
            "median_ess": float(np.median(ess_list)),
            "max_wall_mass": float(max(wm_list)),
        }

    pred_b1 = [MODEL_NAMES[int(i)] for i in np.argmax(log_ev_b1, axis=1)]
    full_ms_b1 = confusion_and_accuracy(true_labels_b1, pred_b1)
    phylodeep_ms: dict[str, Any] = {}
    for method, df in st5.items():
        probs = df[["BDEI", "BD", "BDSS"]].to_numpy()
        p_lbl = [["BDEI", "BD", "BDSS"][int(i)] for i in probs.argmax(axis=1)]
        t_lbl = [str(x).strip() for x in df.iloc[:, 0].tolist()]
        phylodeep_ms[method] = confusion_and_accuracy(t_lbl, p_lbl)

    slices = {"BD": slice(0, 100), "BDEI": slice(100, 200), "BDSS": slice(200, 300)}
    param_b1: dict[str, dict[str, Any]] = {}
    for m in MODEL_NAMES:
        sl = slices[m]
        tgt = fig3[m]["target"]
        post = post_b1[m]
        param_b1[m] = {}
        if m == "BD":
            items = [
                ("R_0", tgt["R_nought"].to_numpy(), post["mean"][sl, 0], post["ci_05"][sl, 0], post["ci_95"][sl, 0],
                 {"BEAST2": fig3[m]["BEAST2"]["R_naught"].to_numpy(), "CNN_CBLV": fig3[m]["CNN_CBLV"]["R_nought"].to_numpy(), "FFNN_SS": fig3[m]["FFNN_SS"]["R_nought"].to_numpy()}),
                ("infectious_period", tgt["infectious_period"].to_numpy(), post["mean"][sl, 1], post["ci_05"][sl, 1], post["ci_95"][sl, 1],
                 {"BEAST2": fig3[m]["BEAST2"]["infectious_period"].to_numpy(), "CNN_CBLV": fig3[m]["CNN_CBLV"]["infectious_period"].to_numpy(), "FFNN_SS": fig3[m]["FFNN_SS"]["infectious_period"].to_numpy()}),
            ]
        elif m == "BDEI":
            items = [
                ("R_0", tgt["R_nought"].to_numpy(), post["mean"][sl, 0], post["ci_05"][sl, 0], post["ci_95"][sl, 0],
                 {"BEAST2": fig3[m]["BEAST2"]["R0"].to_numpy(), "CNN_CBLV": fig3[m]["CNN_CBLV"]["R_naught"].to_numpy(), "FFNN_SS": fig3[m]["FFNN_SS"]["R_naught"].to_numpy()}),
                ("infectious_period", tgt["infectious_time"].to_numpy(), post["mean"][sl, 1], post["ci_05"][sl, 1], post["ci_95"][sl, 1],
                 {"BEAST2": fig3[m]["BEAST2"]["infectious_period"].to_numpy(), "CNN_CBLV": fig3[m]["CNN_CBLV"]["infectious_period"].to_numpy(), "FFNN_SS": fig3[m]["FFNN_SS"]["infectious_period"].to_numpy()}),
                ("incubation_period", tgt["incubation_time"].to_numpy(), post["inc_p_mean"][sl], post["inc_p_ci05"][sl], post["inc_p_ci95"][sl],
                 {"BEAST2": fig3[m]["BEAST2"]["incubation_period"].to_numpy(), "CNN_CBLV": fig3[m]["CNN_CBLV"]["incubation_period"].to_numpy(), "FFNN_SS": fig3[m]["FFNN_SS"]["incubation_period"].to_numpy()}),
                ("inc_ratio", tgt["incubation_time"].to_numpy() / tgt["infectious_time"].to_numpy(), post["mean"][sl, 2], post["ci_05"][sl, 2], post["ci_95"][sl, 2],
                 {"BEAST2": fig3[m]["BEAST2"]["incubation_period"].to_numpy() / fig3[m]["BEAST2"]["infectious_period"].to_numpy(),
                  "CNN_CBLV": fig3[m]["CNN_CBLV"]["incubation_period"].to_numpy() / fig3[m]["CNN_CBLV"]["infectious_period"].to_numpy(),
                  "FFNN_SS": fig3[m]["FFNN_SS"]["incubation_period"].to_numpy() / fig3[m]["FFNN_SS"]["infectious_period"].to_numpy()}),
            ]
        else:
            items = [
                ("R_0", tgt["R_nought"].to_numpy(), post["mean"][sl, 0], post["ci_05"][sl, 0], post["ci_95"][sl, 0],
                 {"BEAST2": fig3[m]["BEAST2"]["R_naught"].to_numpy(), "CNN_CBLV": fig3[m]["CNN_CBLV"]["R_nought"].to_numpy(), "FFNN_SS": fig3[m]["FFNN_SS"]["R_nought"].to_numpy()}),
                ("infectious_period", tgt["infectious_period"].to_numpy(), post["mean"][sl, 1], post["ci_05"][sl, 1], post["ci_95"][sl, 1],
                 {"BEAST2": fig3[m]["BEAST2"]["infectious_period"].to_numpy(), "CNN_CBLV": fig3[m]["CNN_CBLV"]["infectious_period"].to_numpy(), "FFNN_SS": fig3[m]["FFNN_SS"]["infectious_period"].to_numpy()}),
                ("x_transmission", tgt["x_transmission"].to_numpy(), post["mean"][sl, 2], post["ci_05"][sl, 2], post["ci_95"][sl, 2],
                 {"BEAST2": fig3[m]["BEAST2"]["x_transmission"].to_numpy(), "CNN_CBLV": fig3[m]["CNN_CBLV"]["x_transmission"].to_numpy(), "FFNN_SS": fig3[m]["FFNN_SS"]["x_transmission"].to_numpy()}),
                ("fraction_ss", tgt["fraction_1"].to_numpy(), post["mean"][sl, 3], post["ci_05"][sl, 3], post["ci_95"][sl, 3],
                 {"BEAST2": fig3[m]["BEAST2"]["fraction_formula"].to_numpy(), "CNN_CBLV": fig3[m]["CNN_CBLV"]["fraction_1"].to_numpy(), "FFNN_SS": fig3[m]["FFNN_SS"]["Fraction_1"].to_numpy()}),
            ]
        for pname, yt, yp, cl, ch, baselines in items:
            entry: dict[str, Any] = {"ShapeFirst_timetree": regression_metrics(yt, yp, cl, ch)}
            if track_a_res is not None and m in track_a_res["parameter_recovery"] and pname in track_a_res["parameter_recovery"][m]:
                entry["TrackA_shape_only"] = track_a_res["parameter_recovery"][m][pname]["FARMRATS_SBI_shape"]
            for bname, bvals in baselines.items():
                entry[bname] = regression_metrics(yt, bvals)
            param_b1[m][pname] = entry

    b1_summary = {
        "model_selection": {
            "ShapeFirst_timetree": full_ms_b1,
            "TrackA_shape_only": (
                track_a_res["model_selection"]["FARMRATS_SBI_shape"]
                if track_a_res is not None
                else None
            ),
            "published_CNN_CBLV": phylodeep_ms["CNN_CBLV"],
            "published_FFNN_SS": phylodeep_ms["FFNN_SS"],
        },
        "parameter_recovery": param_b1,
        "integrator_diagnostics": b1_diagnostics,
    }

    # --- Merge B2 (combines base b2_{m}.json and any b2_{m}_*.json shards) ---
    b2_caches: dict[str, dict[str, Any]] = {}
    for m in MODEL_NAMES:
        merged_by_k: dict[str, dict[str, Any]] = {"K=1": {}, "K=5": {}, "K=20": {}}
        base_p = cache_dir / f"b2_{m}.json"
        shard_paths = ([base_p] if base_p.exists() else []) + sorted(
            cache_dir.glob(f"b2_{m}_*.json")
        )
        if not shard_paths:
            raise FileNotFoundError(f"No b2_{m}*.json found in {cache_dir}")
        for sp in shard_paths:
            d_sh = json.loads(sp.read_text())
            for kk, vv in d_sh.get("by_K", {}).items():
                merged_by_k.setdefault(kk, {}).update(vv)
        b2_caches[m] = {"by_K": merged_by_k}
    with open(track_a_dir / "multi_k_data_g20_k20_s2803.pkl", "rb") as f:
        groups = pickle.load(f)
    with open(track_a_dir / "multi_k_phylodeep_live.pkl", "rb") as f:
        pd_live = pickle.load(f)
    n_groups = len(groups)
    k_max = 20
    pd_probs = {
        rep: np.asarray(pd_live["model_selection"][rep]["probs"], dtype=np.float64).reshape(
            n_groups, k_max, 3
        )
        for rep in ("CNN_FULL_TREE", "FFNN_SUMSTATS")
    }

    b2_summary: dict[str, Any] = {}
    for k in (1, 5, 20):
        k_key = f"K={k}"
        true_lbls = [g["model"] for g in groups]
        sf_ev = np.zeros((n_groups, 3), dtype=np.float64)
        for m_idx, m in enumerate(MODEL_NAMES):
            for g_idx in range(n_groups):
                sf_ev[g_idx, m_idx] = b2_caches[m]["by_K"][k_key][str(g_idx)]["log_evidence"]
        sf_pred = [MODEL_NAMES[int(i)] for i in np.argmax(sf_ev, axis=1)]
        ms_entry = {"ShapeFirst_timetree": confusion_and_accuracy(true_lbls, sf_pred)}
        for rep, label in (("CNN_FULL_TREE", "CNN_CBLV"), ("FFNN_SUMSTATS", "FFNN_SS")):
            avg_p = pd_probs[rep][:, :k, :].mean(axis=1)
            pred_p = [["BDEI", "BD", "BDSS"][int(i)] for i in np.argmax(avg_p, axis=1)]
            ms_entry[label] = confusion_and_accuracy(true_lbls, pred_p)

        param_entry: dict[str, Any] = {}
        diag_entry: dict[str, Any] = {}
        for m in MODEL_NAMES:
            g_indices = [i for i, g in enumerate(groups) if g["model"] == m]
            spec = TIMETREE_SPECS[m]
            d_free = len(spec["all_free_names"])
            sf_mean = np.zeros((len(g_indices), d_free))
            sf_ci05 = np.zeros((len(g_indices), d_free))
            sf_ci95 = np.zeros((len(g_indices), d_free))
            inc_m = np.zeros(len(g_indices))
            inc_05 = np.zeros(len(g_indices))
            inc_95 = np.zeros(len(g_indices))
            ess_all = [b2_caches[m]["by_K"][k_key][str(gi)]["ess"] for gi in range(n_groups)]
            wm_all = [b2_caches[m]["by_K"][k_key][str(gi)]["wall_mass"] for gi in range(n_groups)]
            diag_entry[m] = {
                "min_ess": float(min(ess_all)),
                "median_ess": float(np.median(ess_all)),
                "max_wall_mass": float(max(wm_all)),
            }
            for loc_i, g_idx in enumerate(g_indices):
                r = b2_caches[m]["by_K"][k_key][str(g_idx)]
                sf_mean[loc_i] = r["mean"]
                sf_ci05[loc_i] = r["ci_05"]
                sf_ci95[loc_i] = r["ci_95"]
                if m == "BDEI":
                    inc_m[loc_i] = r["incubation_period"]["mean"]
                    inc_05[loc_i] = r["incubation_period"]["ci_05"]
                    inc_95[loc_i] = r["incubation_period"]["ci_95"]

            param_entry[m] = {}
            eval_list = [
                (pname, sf_mean[:, j], sf_ci05[:, j], sf_ci95[:, j])
                for j, pname in enumerate(spec["all_free_names"])
            ]
            if m == "BDEI":
                eval_list.append(("incubation_period", inc_m, inc_05, inc_95))

            for pname, ym, cl, ch in eval_list:
                yt = np.array([groups[g_idx]["params"][pname] for g_idx in g_indices])
                p_res: dict[str, Any] = {
                    "ShapeFirst_timetree": regression_metrics(yt, ym, cl, ch)
                }
                for rep, label in (("CNN_FULL_TREE", "CNN_CBLV"), ("FFNN_SUMSTATS", "FFNN_SS")):
                    rows_all = pd_live["params"][rep][m]
                    vals_group = []
                    for g_idx in g_indices:
                        base_i = g_idx * k_max
                        chunk = rows_all[base_i : base_i + k]
                        if pname == "R_0":
                            v = np.mean([rr["R_naught"] for rr in chunk])
                        elif pname == "infectious_period":
                            v = np.mean([rr["Infectious_period"] for rr in chunk])
                        elif pname == "incubation_period":
                            v = np.mean([rr["Incubation_period"] for rr in chunk])
                        elif pname == "inc_ratio":
                            v = np.mean([rr["Incubation_period"] / rr["Infectious_period"] for rr in chunk])
                        elif pname == "x_transmission":
                            v = np.mean([rr["X_transmission"] for rr in chunk])
                        elif pname == "fraction_ss":
                            v = np.mean([rr["Superspreading_individuals_fraction"] for rr in chunk])
                        else:
                            raise ValueError(pname)
                        vals_group.append(v)
                    p_res[label] = regression_metrics(yt, np.asarray(vals_group))
                param_entry[m][pname] = p_res

        b2_summary[k_key] = {
            "model_selection": ms_entry,
            "parameter_recovery": param_entry,
            "integrator_diagnostics": diag_entry,
        }

    # Combine with preserved B0 / B3 / training from old_summary if provided.
    merged: dict[str, Any] = {}
    if old_summary_path is not None and old_summary_path.exists():
        old = json.loads(old_summary_path.read_text())
        for k_keep in ("config", "training", "B0_bd_parity", "B3_nested_fisher"):
            if k_keep in old:
                merged[k_keep] = old[k_keep]
    merged["integrator"] = {
        "method": "pooled_adaptive_log_tau_and_fp32_sobol_box_refinement",
        "precision": "float32",
        "tau_coarse": b1_caches["BD"]["tau_coarse"],
        "tau_grid": b1_caches["BD"]["tau_grid"],
        "log_drop": b1_caches["BD"]["log_drop"],
    }
    merged["B1_fig3"] = b1_summary
    merged["B2_multi_k"] = b2_summary
    out_summary_path.parent.mkdir(parents=True, exist_ok=True)
    out_summary_path.write_text(json.dumps(merged, indent=2))
    print(f"\nMerged Track B summary written -> {out_summary_path}")
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Refined fp32 Track B runner (#2).")
    parser.add_argument(
        "--task",
        required=True,
        choices=["b1", "b2", "seed_check", "merge"],
    )
    parser.add_argument("--model", choices=MODEL_NAMES, default="BD")
    parser.add_argument("--track-a-dir", type=Path, default=Path("results/phylodeep_track_a_sable"))
    parser.add_argument("--track-b-dir", type=Path, default=Path("results/phylodeep_track_b_sable"))
    parser.add_argument("--cache-dir", type=Path, default=Path("results/track_b_refined"))
    parser.add_argument("--old-summary", type=Path, default=None)
    parser.add_argument("--out-summary", type=Path, default=Path("results/track_b_refined/track_b_summary.json"))
    parser.add_argument("--n-ensemble", type=int, default=5)
    parser.add_argument("--k-values", type=int, nargs="+", default=[1, 5, 20])
    parser.add_argument("--group-start", type=int, default=0)
    parser.add_argument("--group-end", type=int, default=None)
    parser.add_argument("--shard-tag", type=str, default="")
    parser.add_argument("--tau-coarse", type=int, default=16)
    parser.add_argument("--tau-grid", type=int, default=16)
    parser.add_argument("--log-drop", type=float, default=15.0)
    args = parser.parse_args()

    if args.task == "merge":
        merge_and_summarize(
            args.cache_dir,
            args.track_a_dir,
            old_summary_path=args.old_summary,
            out_summary_path=args.out_summary,
        )
        return

    device = resolve_device(None)
    print(f"[Track B Refined] task={args.task} model={args.model} device={device}", flush=True)
    joint_m = load_viral_joint_model(
        args.model,
        args.track_a_dir,
        args.track_b_dir,
        n_ensemble=args.n_ensemble,
        device=device,
    )
    if args.task == "b1":
        run_b1_model(
            args.model,
            joint_m,
            args.cache_dir,
            tau_coarse=args.tau_coarse,
            tau_grid=args.tau_grid,
            log_drop=args.log_drop,
        )
    elif args.task == "b2":
        run_b2_model(
            args.model,
            joint_m,
            args.track_a_dir,
            args.cache_dir,
            k_values=tuple(args.k_values),
            group_start=args.group_start,
            group_end=args.group_end,
            shard_tag=args.shard_tag,
            tau_coarse=args.tau_coarse,
            tau_grid=args.tau_grid,
            log_drop=args.log_drop,
        )
    elif args.task == "seed_check":
        run_seed_check_model(
            args.model,
            joint_m,
            args.track_a_dir,
            args.cache_dir,
            tau_coarse=args.tau_coarse,
            tau_grid=args.tau_grid,
            log_drop=args.log_drop,
        )


if __name__ == "__main__":
    main()
