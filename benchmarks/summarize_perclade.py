"""Summarize per-clade refined bird posteriors against published ClaDS2 MCMC MAPs.

Reads the refine_pooled_posteriors.py --per-clade outputs and reports, from each target's
best-ESS fp32 stage: per-clade ClaDS posterior means, Pearson r against the Maliet ClaDS2
MAPs, MAP-to-MAP slopes on the in-prior clades, and per-clade model-selection counts.

    python -m benchmarks.summarize_perclade --refined a.json b.json --out perclade_summary.json
"""

from __future__ import annotations

import argparse
import json
import warnings
import zipfile
from pathlib import Path

import numpy as np
import rdata

from benchmarks.macroevolution_trophy_a import CLADS_BIRDS_ZIP, MACRO_SPECS

FULL_MODELS = ("CRBD", "DD", "Protracted", "ClaDS", "ADS")
SHAPE_MODELS = ("CRBD", "Protracted", "ClaDS", "ADS")


def load_maliet_maps() -> dict[str, list[float]]:
    """Published ClaDS2 MAPs (sigma, alpha, turnover, lambda0) per clade."""
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with zipfile.ZipFile(CLADS_BIRDS_ZIP) as zf:
            for fname in sorted(n for n in zf.namelist() if n.endswith(".Rdata")):
                maps = rdata.conversion.convert(
                    rdata.parser.parse_data(zf.read(fname))
                )["MAPS"]
                out[fname[:-6]] = [float(maps[k]) for k in range(4)]
    return out


def r(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation."""
    return float(np.corrcoef(x, y)[0, 1])


def best_stage(target: dict) -> dict:
    return next(s for s in target["stages"] if s["stage"] == target["best_stage"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refined", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    refined: dict = {}
    for p in args.refined:
        part = json.loads(p.read_text())["birds"]
        if refined.keys() & part.keys():
            raise ValueError(
                f"{p} repeats targets: {sorted(refined.keys() & part.keys())[:3]}"
            )
        refined.update(part)
    maliet = load_maliet_maps()
    clades = sorted(maliet)

    rows = []
    for c in clades:
        full = {m: best_stage(refined[f"{c}/{m}/full"]) for m in FULL_MODELS}
        # DD's ranked shape is exchangeable, identical to CRBD's, so it has no shape target.
        shape = {m: best_stage(refined[f"{c}/{m}/shape"]) for m in SHAPE_MODELS}
        rows.append(
            {
                "clade": c,
                "maliet_clads2_map": maliet[c],
                "clads_full_mean": full["ClaDS"]["mean"],
                "clads_full_map": full["ClaDS"]["map"],
                "clads_full_ess": full["ClaDS"]["ess"],
                "clads_shape_mean": shape["ClaDS"]["mean"],
                "clads_shape_ess": shape["ClaDS"]["ess"],
                "clads_full_original_mean": refined[f"{c}/ClaDS/full"]["stages"][0][
                    "mean"
                ],
                "clads_full_original_ess": refined[f"{c}/ClaDS/full"]["stages"][0][
                    "ess"
                ],
                "log_evidence_full": {m: full[m]["log_evidence"] for m in FULL_MODELS},
                "log_evidence_shape": {
                    m: shape[m]["log_evidence"] for m in SHAPE_MODELS
                },
                "best_full": max(FULL_MODELS, key=lambda m: full[m]["log_evidence"]),
                "best_shape": max(SHAPE_MODELS, key=lambda m: shape[m]["log_evidence"]),
            }
        )

    mal = np.array([r["maliet_clads2_map"] for r in rows])
    fm = np.array([r["clads_full_mean"] for r in rows])
    sm = np.array([r["clads_shape_mean"] for r in rows])
    fmap = np.array([r["clads_full_map"] for r in rows])
    # Clades whose published (sigma, alpha, turnover) MAP lies inside the ClaDS prior box.
    bounds = np.array(MACRO_SPECS["ClaDS"]["dimless_bounds"])
    in_box = np.all((mal[:, :3] >= bounds[:, 0]) & (mal[:, :3] <= bounds[:, 1]), axis=1)
    summary = {
        "n_clades": len(rows),
        "correlation_vs_maliet_mcmc": {
            "sigma_full_r": r(mal[:, 0], fm[:, 0]),
            "sigma_shape_only_r": r(mal[:, 0], sm[:, 0]),
            "alpha_full_r": r(mal[:, 1], fm[:, 1]),
        },
        # From the published default grid: reproduces trophy_a_summary.json.
        "correlation_vs_maliet_mcmc_original_grid": {
            "sigma_full_r": r(
                mal[:, 0], np.array([x["clads_full_original_mean"] for x in rows])[:, 0]
            ),
            "alpha_full_r": r(
                mal[:, 1], np.array([x["clads_full_original_mean"] for x in rows])[:, 1]
            ),
        },
        "map_slopes_in_box": {
            "n_in_box": int(in_box.sum()),
            "sigma_slope": float(np.polyfit(mal[in_box, 0], fmap[in_box, 0], 1)[0]),
            "alpha_slope": float(np.polyfit(mal[in_box, 1], fmap[in_box, 1], 1)[0]),
        },
        "per_clade_best_full_counts": {
            m: sum(x["best_full"] == m for x in rows) for m in FULL_MODELS
        },
        "per_clade_best_shape_counts": {
            m: sum(x["best_shape"] == m for x in rows) for m in SHAPE_MODELS
        },
        "clads_full_ess": {
            "original_median": float(
                np.median([x["clads_full_original_ess"] for x in rows])
            ),
            "refined_min": float(min(x["clads_full_ess"] for x in rows)),
            "refined_median": float(np.median([x["clads_full_ess"] for x in rows])),
        },
        "per_clade": rows,
    }
    args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_clade"}, indent=2))


if __name__ == "__main__":
    main()
