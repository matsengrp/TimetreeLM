"""Refine the dimensionless posterior grid for pooled and large-tree posteriors.

Audit item 15 (farmrats2-tex MS-AUDIT-2026-12-14.md): with 42 pooled bird clades, or
one large tree, the default 32-192 point Sobol grids put almost all posterior weight
on one point (ESS near 1), so the reported means and 90% CIs are grid artifacts.

This script reuses the frozen 5-member ensembles from the trophy-A and ADS runs. For
each target it reports the original grid (seeds as in those runs) in bf16 and in
fp32, then a dense fp32 Sobol grid over the full prior box, then up to --max-stages
Sobol grids on boxes around the posterior mass, stopping early once the ESS is at
least --target-ess. Each box covers every point within --log-drop nats of the best
point, so its width does not shrink much and uniform points in it reach an ESS of
about n_local * (sqrt(pi / (2 * log_drop)))**d: about 330, 107 and 35 for
d = 1, 2, 3 at the defaults. Models with d >= 2 therefore run every stage; the
stages then act as replicate estimates of the same posterior. A box of volume V inside the
prior box of volume V0 adds log(V / V0) to the log evidence, which is exact when the
likelihood outside the box is negligible; the script checks that by requiring the
box to cover every point within --log-drop nats of the best point of the stage before.

Run from the farmrats2 repo root:
    python -m benchmarks.refine_pooled_posteriors --out results/refined_posteriors.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import rdata
from scipy.stats import qmc

from benchmarks.macroevolution_ads_experiment import ALL_5_MODELS
from benchmarks.macroevolution_trophy_a import (
    CLADS_BIRDS_ZIP,
    DEEP_BD_EMPIRICAL_DIR,
    MACRO_SPECS,
    _dimless_sobol_grid,
    _macro_ckpt_paths,
    evaluate_macro_model_on_trees,
    r_phylo_to_tree,
    summarize_weighted,
)
from farmrats2.conditional import EnsembleConditionalPointer
from farmrats2.macroevolution import (
    newick_to_isochronous_timetree,
    tree_to_isochronous_timetree,
)
from farmrats2.sbi import load_conditional_checkpoint
from farmrats2.timetree_model import EnsembleTimingDecoder, load_timing_checkpoint
from farmrats2.training import resolve_device

SHAPE_MODELS = ("CRBD", "Protracted", "ClaDS", "ADS")


def load_models(
    base_dir: Path, ads_dir: Path, n_ensemble: int, device
) -> tuple[dict, dict]:
    shape_models: dict[str, Any] = {}
    timing_models: dict[str, Any] = {}
    for m in ALL_5_MODELS:
        ckpt_dir = (ads_dir if m == "ADS" else base_dir) / "checkpoints"
        if MACRO_SPECS[m]["exchangeable_shape"]:
            shape_models[m] = None
        else:
            sp = _macro_ckpt_paths(ckpt_dir, f"{m}_iso_shape", n_ensemble)
            shape_models[m] = EnsembleConditionalPointer(
                [load_conditional_checkpoint(p, device=device)[0] for p in sp]
            ).eval()
        tp = _macro_ckpt_paths(ckpt_dir, f"{m}_iso_timing", n_ensemble)
        timing_models[m] = EnsembleTimingDecoder(
            [load_timing_checkpoint(p, device=device)[0] for p in tp]
        ).eval()
    return shape_models, timing_models


def load_birds() -> tuple[list[str], list]:
    names, tts = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with zipfile.ZipFile(CLADS_BIRDS_ZIP) as zf:
            for fname in sorted(n for n in zf.namelist() if n.endswith(".Rdata")):
                conv = rdata.conversion.convert(rdata.parser.parse_data(zf.read(fname)))
                tr = conv["tree"]
                root = r_phylo_to_tree(
                    tr["edge"], tr["edge.length"], list(tr["tip.label"])
                )
                tts.append(
                    tree_to_isochronous_timetree(root, rng=np.random.default_rng(0))
                )
                names.append(fname[:-6])
    return names, tts


def load_empirical() -> tuple[list[str], list]:
    names = ["cetaceans", "conifers", "eucalypts"]
    tts = [
        newick_to_isochronous_timetree(
            (DEEP_BD_EMPIRICAL_DIR / f"{c}.nwk").read_text(),
            rng=np.random.default_rng(0),
        )
        for c in names
    ]
    return names, tts


def sobol_in_box(lo: np.ndarray, hi: np.ndarray, n: int, seed: int) -> np.ndarray:
    sampler = qmc.Sobol(d=len(lo), scramble=True, seed=seed)
    unit = sampler.random_base2(m=int(math.ceil(math.log2(n))))[:n]
    return qmc.scale(unit, lo, hi)


def summarize(pts: np.ndarray, ll: np.ndarray, log_vol_frac: float) -> dict[str, Any]:
    """Posterior summary on uniform points in a box that is log_vol_frac of the prior box."""
    lw = np.full(len(pts), -math.log(len(pts)))
    s = summarize_weighted(pts, ll, lw)
    w = s["weights"]
    return {
        "n_points": int(len(pts)),
        "ess": float(1.0 / np.sum(w**2)),
        "log_evidence": float(s["log_evidence"] + log_vol_frac),
        "mean": s["mean"].tolist(),
        "ci_05": s["ci_05"].tolist(),
        "ci_95": s["ci_95"].tolist(),
        "map": pts[int(np.argmax(ll))].tolist(),
    }


def box_around_mass(
    pts: np.ndarray, ll: np.ndarray, lo0: np.ndarray, hi0: np.ndarray, log_drop: float
) -> tuple[np.ndarray, np.ndarray]:
    """Box over all points within log_drop nats of the best, padded by one grid spacing."""
    keep = ll >= ll.max() - log_drop
    d = pts.shape[1]
    span = pts.max(axis=0) - pts.min(axis=0)
    spacing = span / len(pts) ** (1.0 / d)
    lo = np.maximum(pts[keep].min(axis=0) - spacing, lo0)
    hi = np.minimum(pts[keep].max(axis=0) + spacing, hi0)
    return lo, hi


def evaluate(
    models, m: str, tts: list, pts: np.ndarray, tau_grid: int, amp: bool = False
) -> dict[str, np.ndarray]:
    """Per-tree log-likelihoods at pts, in fp32 unless amp is set.

    bf16 autocast shifts the log evidence of the 674-tip eucalypt tree by about 2 nats
    for CRBD and ADS (refined stages, bf16 against fp32); it does not limit the ESS.
    """
    shape_models, timing_models = models
    ev = evaluate_macro_model_on_trees(
        m,
        shape_models[m],
        timing_models[m],
        tts,
        tau_grid=tau_grid,
        dimless_pts=pts,
        amp=amp,
    )
    return {"full": ev["total_marg_ll"], "shape": ev["shape_ll"]}


def refine_target(
    models,
    m: str,
    tts: list,
    kind: str,
    original: tuple[np.ndarray, np.ndarray],
    original32: tuple[np.ndarray, np.ndarray],
    dense: tuple[np.ndarray, np.ndarray],
    *,
    tau_grid: int,
    n_local: int,
    target_ess: float,
    log_drop: float,
    max_stages: int,
    seed: int,
) -> dict[str, Any]:
    """Refine one posterior: kind is 'full' or 'shape'; the likelihood is summed over tts."""
    bounds = MACRO_SPECS[m]["dimless_bounds"]
    lo0 = np.array([b[0] for b in bounds], dtype=np.float64)
    hi0 = np.array([b[1] for b in bounds], dtype=np.float64)
    log_v0 = float(np.sum(np.log(hi0 - lo0)))

    stages = [
        {"stage": "original", **summarize(*original, 0.0)},
        {"stage": "original_fp32", **summarize(*original32, 0.0)},
        {"stage": "dense", **summarize(*dense, 0.0)},
    ]
    # Points and summed log-likelihoods of each fp32 stage, to save the best one.
    arrays = [original32, dense]
    pts, ll = dense
    for k in range(max_stages):
        if stages[-1]["ess"] >= target_ess:
            break
        lo, hi = box_around_mass(pts, ll, lo0, hi0, log_drop)
        log_frac = float(np.sum(np.log(hi - lo))) - log_v0
        pts = sobol_in_box(lo, hi, n_local, seed=seed + k)
        ll = evaluate(models, m, tts, pts, tau_grid)[kind].sum(axis=0)
        stages.append(
            {
                "stage": f"local{k + 1}",
                "box_lo": lo.tolist(),
                "box_hi": hi.tolist(),
                **summarize(pts, ll, log_frac),
            }
        )
        arrays.append((pts, ll))
    best = max(range(1, len(stages)), key=lambda i: stages[i]["ess"])
    return {
        "model": m,
        "kind": kind,
        "names": list(MACRO_SPECS[m].get("dimless_names", [])),
        "stages": stages,
        "best_stage": stages[best]["stage"],
        "_best_arrays": arrays[best - 1],
    }


def run_tree_set(
    models,
    label: str,
    tts: list,
    *,
    tau_grid: int,
    seed_base: int,
    pooled_idx: list[list[int]],
    pooled_labels: list[str],
    args,
) -> dict[str, Any]:
    """Refine every model for each group of trees in pooled_idx (one group = one target)."""
    out: dict[str, Any] = {}
    for m_idx, m in enumerate(ALL_5_MODELS):
        if args.models and m not in args.models:
            continue
        t0 = time.perf_counter()
        orig_pts = _dimless_sobol_grid(m, seed=seed_base + m_idx)
        # bf16 as in the published runs, so this stage reproduces them.
        orig = evaluate(models, m, tts, orig_pts, tau_grid, amp=True)
        orig32 = evaluate(models, m, tts, orig_pts, tau_grid)
        d = len(MACRO_SPECS[m]["dimless_bounds"])
        n_dense = args.n_dense_1d if d == 1 else args.n_dense
        dense_pts = _dimless_sobol_grid_n(m, n_dense, seed=args.seed)
        dense = evaluate(models, m, tts, dense_pts, tau_grid)
        kinds = ("full", "shape") if m in SHAPE_MODELS else ("full",)
        for g_label, idx in zip(pooled_labels, pooled_idx, strict=True):
            sub = [tts[i] for i in idx]
            for kind in kinds:
                key = f"{g_label}/{m}/{kind}"
                out[key] = refine_target(
                    models,
                    m,
                    sub,
                    kind,
                    (orig_pts, orig[kind][idx].sum(axis=0)),
                    (orig_pts, orig32[kind][idx].sum(axis=0)),
                    (dense_pts, dense[kind][idx].sum(axis=0)),
                    tau_grid=tau_grid,
                    n_local=args.n_local,
                    target_ess=args.target_ess,
                    log_drop=args.log_drop,
                    max_stages=args.max_stages,
                    seed=args.seed + 17,
                )
                st = out[key]["stages"]
                print(
                    f"[{label}] {key}: "
                    + " | ".join(
                        f"{s['stage']} ESS={s['ess']:.1f} logZ={s['log_evidence']:.2f} "
                        f"mean={np.round(s['mean'], 4).tolist()}"
                        for s in st
                    ),
                    flush=True,
                )
        print(f"[{label}] {m} done in {time.perf_counter() - t0:.0f}s", flush=True)
    return out


def _dimless_sobol_grid_n(m: str, n: int, seed: int) -> np.ndarray:
    bounds = MACRO_SPECS[m]["dimless_bounds"]
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    return sobol_in_box(lo, hi, n, seed=seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--base-dir", type=Path, default=Path("results/macroevolution_trophy_a_sable")
    )
    parser.add_argument(
        "--ads-dir", type=Path, default=Path("results/macroevolution_ads_sable")
    )
    parser.add_argument("--n-ensemble", type=int, default=5)
    parser.add_argument("--n-dense", type=int, default=4096)
    parser.add_argument("--n-dense-1d", type=int, default=1024)
    parser.add_argument("--n-local", type=int, default=1024)
    parser.add_argument("--target-ess", type=float, default=200.0)
    parser.add_argument("--log-drop", type=float, default=15.0)
    parser.add_argument("--max-stages", type=int, default=4)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--only", choices=["birds", "empirical"], default=None)
    parser.add_argument("--models", nargs="*", choices=ALL_5_MODELS, default=None)
    parser.add_argument(
        "--per-clade",
        action="store_true",
        help="Refine each bird clade on its own instead of pooling",
    )
    parser.add_argument(
        "--save-points",
        type=Path,
        default=None,
        help="npz of each target's best-ESS stage: <key>/pts and <key>/ll (summed log-likelihood)",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    device = resolve_device(None)
    models = load_models(args.base_dir, args.ads_dir, args.n_ensemble, device)
    result: dict[str, Any] = {"config": {k: str(v) for k, v in vars(args).items()}}

    if args.only in (None, "birds"):
        bird_names, bird_tts = load_birds()
        if args.per_clade:
            idx, labels = [[i] for i in range(len(bird_tts))], bird_names
        else:
            idx, labels = [list(range(len(bird_tts)))], ["pooled42"]
        # Seeds 123 + model index and tau_grid=20 match the published bird runs.
        result["birds"] = run_tree_set(
            models,
            "birds",
            bird_tts,
            tau_grid=20,
            seed_base=123,
            pooled_idx=idx,
            pooled_labels=labels,
            args=args,
        )
    if args.only in (None, "empirical"):
        names, emp_tts = load_empirical()
        # Seeds 77 + model index and tau_grid=24 match the published empirical runs.
        result["empirical"] = run_tree_set(
            models,
            "empirical",
            emp_tts,
            tau_grid=24,
            seed_base=77,
            pooled_idx=[[i] for i in range(len(emp_tts))],
            pooled_labels=names,
            args=args,
        )

    arrays = {}
    for group in ("birds", "empirical"):
        for key, v in result.get(group, {}).items():
            pts, ll = v.pop("_best_arrays")
            arrays[f"{key}/pts"], arrays[f"{key}/ll"] = pts, ll
    if args.save_points is not None:
        np.savez(args.save_points, **arrays)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
