"""Refine the dimensionless posterior grid for pooled and large-tree posteriors.

Audit item 15 (timetreelm-tex MS-AUDIT-2026-12-14.md): with 42 pooled bird clades, or
one large tree, the default 32-192 point Sobol grids put almost all posterior weight
on one point (ESS near 1), so the reported means and 90% CIs are grid artifacts.

This script reuses the frozen 5-member ensembles from the trophy-A and ADS runs. For
each target it reports four stages:

- original: the published grid, seeds and tau quadrature, in bf16, which reproduces
  the published numbers;
- dense: a dense Sobol grid over the full prior box;
- local: a Sobol grid on the box around the dense stage's posterior mass;
- final: a larger Sobol grid on the box around the local stage's posterior mass.

The final stage is the reported one. Every stage after the original is scored in fp32
with the adaptive log-tau quadrature of evaluate_macro_model_on_trees; the published
20-24 fixed nodes are too far apart for large trees. Each box covers every point
within --log-drop nats of the best point of the stage before, padded by one grid
spacing. A box of volume V inside the prior box of volume V0 adds log(V / V0) to the
log evidence, which is exact when the likelihood outside the box is negligible. Each
stage records wall_mass, the posterior mass within one grid spacing of a box wall that
is not a prior wall; a large value means the box cut off posterior mass.

For a Gaussian posterior the box spans about +-sqrt(2 * log_drop) standard deviations,
so N uniform points in it reach an ESS of about N * (pi / (2 * log_drop))**(d / 2):
about 1300, 430 and 140 for d = 1, 2, 3 with the default 4096 final points.

Birds are refined both per clade and pooled over the 42 clades; both slice the same
per-tree evaluations of the dense stage.

Run from the timetreelm repo root:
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
from timetreelm.conditional import EnsembleConditionalShapeLM
from timetreelm.macroevolution import (
    newick_to_isochronous_timetree,
    tree_to_isochronous_timetree,
)
from timetreelm.sbi import load_conditional_checkpoint
from timetreelm.timetree_model import EnsembleTimingDecoder, load_timing_checkpoint
from timetreelm.training import resolve_device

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
            shape_models[m] = EnsembleConditionalShapeLM(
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
    models,
    m: str,
    tts: list,
    pts: np.ndarray,
    tau_grid: int,
    amp: bool = False,
    tau_adaptive: bool = True,
) -> dict[str, np.ndarray]:
    """Per-tree log-likelihoods at pts, in fp32 with adaptive log-tau nodes by default.

    bf16 autocast shifts the log evidence of the 674-tip eucalypt tree by about 2 nats
    for CRBD and ADS (refined stages, bf16 against fp32).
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
        tau_adaptive=tau_adaptive,
    )
    return {"full": ev["total_marg_ll"], "shape": ev["shape_ll"]}


def wall_mass(
    pts: np.ndarray, ll: np.ndarray, lo: np.ndarray, hi: np.ndarray, m: str
) -> float:
    """Posterior mass within one grid spacing of a box wall that is not a prior wall."""
    lo0, hi0 = prior_box(m)
    w = np.exp(ll - ll.max())
    w /= w.sum()
    h = (hi - lo) / len(pts) ** (1.0 / pts.shape[1])
    near = np.zeros(len(pts), dtype=bool)
    for j in range(pts.shape[1]):
        if lo[j] > lo0[j] + 1e-12:
            near |= pts[:, j] < lo[j] + h[j]
        if hi[j] < hi0[j] - 1e-12:
            near |= pts[:, j] > hi[j] - h[j]
    return float(w[near].sum())


def prior_box(m: str) -> tuple[np.ndarray, np.ndarray]:
    bounds = MACRO_SPECS[m]["dimless_bounds"]
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    return lo, hi


def refine_target(
    models,
    m: str,
    tts: list,
    kind: str,
    original: tuple[np.ndarray, np.ndarray],
    dense: tuple[np.ndarray, np.ndarray],
    *,
    tau_grid: int,
    n_local: int,
    n_final: int,
    log_drop: float,
    seed: int,
) -> tuple[dict[str, Any], tuple[np.ndarray, np.ndarray]]:
    """Refine one posterior: kind is 'full' or 'shape'; the likelihood is summed over tts.

    Returns the summary and the final stage's points and summed log-likelihoods.
    """
    lo0, hi0 = prior_box(m)
    log_v0 = float(np.sum(np.log(hi0 - lo0)))
    stages = [
        {"stage": "original", **summarize(*original, 0.0)},
        {"stage": "dense", **summarize(*dense, 0.0), "wall_mass": 0.0},
    ]
    pts, ll = dense
    for k, (name, n) in enumerate((("local", n_local), ("final", n_final))):
        lo, hi = box_around_mass(pts, ll, lo0, hi0, log_drop)
        log_frac = float(np.sum(np.log(hi - lo))) - log_v0
        pts = sobol_in_box(lo, hi, n, seed=seed + k)
        ll = evaluate(models, m, tts, pts, tau_grid)[kind].sum(axis=0)
        stages.append(
            {
                "stage": name,
                "box_lo": lo.tolist(),
                "box_hi": hi.tolist(),
                **summarize(pts, ll, log_frac),
                "wall_mass": wall_mass(pts, ll, lo, hi, m),
            }
        )
    summary = {
        "model": m,
        "kind": kind,
        "names": list(MACRO_SPECS[m].get("dimless_names", [])),
        "stages": stages,
        "best_stage": "final",
    }
    return summary, (pts, ll)


def run_tree_set(
    models,
    label: str,
    tts: list,
    *,
    tau_grid: int,
    seed_base: int,
    groups: dict[str, list[int]],
    model_names: list[str],
    n_dense: int,
    n_dense_1d: int,
    n_local: int,
    n_final: int,
    log_drop: float,
    seed: int,
) -> tuple[dict[str, Any], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Refine every model for each group of trees (one group = one target)."""
    out: dict[str, Any] = {}
    arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for m_idx, m in enumerate(ALL_5_MODELS):
        if m not in model_names:
            continue
        t0 = time.perf_counter()
        orig_pts = _dimless_sobol_grid(m, seed=seed_base + m_idx)
        # bf16 and fixed tau nodes as in the published runs, so this stage reproduces them.
        orig = evaluate(
            models, m, tts, orig_pts, tau_grid, amp=True, tau_adaptive=False
        )
        d = len(MACRO_SPECS[m]["dimless_bounds"])
        dense_pts = _dimless_sobol_grid_n(
            m, n_dense_1d if d == 1 else n_dense, seed=seed
        )
        dense = evaluate(models, m, tts, dense_pts, tau_grid)
        kinds = ("full", "shape") if m in SHAPE_MODELS else ("full",)
        for g_label, idx in groups.items():
            sub = [tts[i] for i in idx]
            for kind in kinds:
                key = f"{g_label}/{m}/{kind}"
                out[key], arrays[key] = refine_target(
                    models,
                    m,
                    sub,
                    kind,
                    (orig_pts, orig[kind][idx].sum(axis=0)),
                    (dense_pts, dense[kind][idx].sum(axis=0)),
                    tau_grid=tau_grid,
                    n_local=n_local,
                    n_final=n_final,
                    log_drop=log_drop,
                    seed=seed + 17,
                )
                print(
                    f"[{label}] {key}: "
                    + " | ".join(
                        f"{s['stage']} ESS={s['ess']:.1f} logZ={s['log_evidence']:.2f} "
                        f"mean={np.round(s['mean'], 4).tolist()}"
                        + (f" wall={s['wall_mass']:.3f}" if "wall_mass" in s else "")
                        for s in out[key]["stages"]
                    ),
                    flush=True,
                )
        print(f"[{label}] {m} done in {time.perf_counter() - t0:.0f}s", flush=True)
    return out, arrays


def _dimless_sobol_grid_n(m: str, n: int, seed: int) -> np.ndarray:
    return sobol_in_box(*prior_box(m), n, seed=seed)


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
    parser.add_argument("--n-final", type=int, default=4096)
    parser.add_argument("--log-drop", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--only", choices=["birds", "empirical"], default=None)
    parser.add_argument(
        "--models", nargs="*", choices=ALL_5_MODELS, default=ALL_5_MODELS
    )
    parser.add_argument(
        "--save-points",
        type=Path,
        default=None,
        help="npz of each target's final stage: <key>/pts and <key>/ll (summed log-likelihood)",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    device = resolve_device(None)
    models = load_models(args.base_dir, args.ads_dir, args.n_ensemble, device)
    result: dict[str, Any] = {"config": {k: str(v) for k, v in vars(args).items()}}
    arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    common = dict(
        model_names=args.models,
        n_dense=args.n_dense,
        n_dense_1d=args.n_dense_1d,
        n_local=args.n_local,
        n_final=args.n_final,
        log_drop=args.log_drop,
        seed=args.seed,
    )

    if args.only in (None, "birds"):
        bird_names, bird_tts = load_birds()
        groups = {c: [i] for i, c in enumerate(bird_names)}
        groups["pooled42"] = list(range(len(bird_tts)))
        # Seeds 123 + model index and tau_grid=20 match the published bird runs.
        result["birds"], a = run_tree_set(
            models,
            "birds",
            bird_tts,
            tau_grid=20,
            seed_base=123,
            groups=groups,
            **common,
        )
        arrays.update(a)
    if args.only in (None, "empirical"):
        names, emp_tts = load_empirical()
        # Seeds 77 + model index and tau_grid=24 match the published empirical runs.
        result["empirical"], a = run_tree_set(
            models,
            "empirical",
            emp_tts,
            tau_grid=24,
            seed_base=77,
            groups={c: [i] for i, c in enumerate(names)},
            **common,
        )
        arrays.update(a)

    if args.save_points is not None:
        flat = {}
        for key, (pts, ll) in arrays.items():
            flat[f"{key}/pts"], flat[f"{key}/ll"] = pts, ll
        np.savez(args.save_points, **flat)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
