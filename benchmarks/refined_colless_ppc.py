"""Colless posterior predictive checks on the three focal clades from refined posteriors.

Audit item 15 (farmrats2-tex MS-AUDIT-2026-12-14.md): the published checks drew parameters
from posteriors that sat on one grid point. This script draws them from the best-ESS
fp32 stage saved by refine_pooled_posteriors.py --save-points, with the same simulators,
200 draws per model and seed as macroevolution_ads_experiment.py.

    python -m benchmarks.refined_colless_ppc --points refined_points.npz --out ppc.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.refine_pooled_posteriors import load_empirical
from farmrats2.macroevolution import (
    colless_index,
    simulate_ads,
    simulate_clads,
    simulate_crbd,
)


def posterior_weights(ll: np.ndarray) -> np.ndarray:
    w = np.exp(ll - ll.max())
    return w / w.sum()


def draw_colless(
    sim, pts: np.ndarray, w: np.ndarray, n_tips: int, n_draws: int, rng
) -> list[float]:
    out = []
    for _ in range(n_draws):
        k = int(rng.choice(len(w), p=w))
        try:
            out.append(colless_index(sim(pts[k], n_tips, rng).seq))
        except RuntimeError:
            pass
    return out


SIMS = {
    "CRBD": lambda p, n, rng: simulate_crbd(1.0, float(p[0]), n, rng=rng),
    "ClaDS": lambda p, n, rng: simulate_clads(
        1.0, float(p[0]), float(p[1]), float(p[2]), n, rng=rng
    ),
    "ADS": lambda p, n, rng: simulate_ads(1.0, float(p[0]), float(p[1]), n, rng=rng),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--points", type=Path, required=True)
    parser.add_argument("--n-draws", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2029)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    arrs = np.load(args.points)
    names, tts = load_empirical()
    rng = np.random.default_rng(args.seed)
    result = {}
    for cname, tt in zip(names, tts, strict=True):
        emp = colless_index(tt.seq)
        row = {"n_tips": tt.n_tips, "empirical_colless": emp}
        for m, sim in SIMS.items():
            pts = arrs[f"{cname}/{m}/full/pts"]
            w = posterior_weights(arrs[f"{cname}/{m}/full/ll"])
            draws = draw_colless(sim, pts, w, tt.n_tips, args.n_draws, rng)
            if not draws:
                raise RuntimeError(f"every {m} simulation failed for {cname}")
            lo, hi = float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))
            row[m] = {
                "n_draws": len(draws),
                # Draws whose simulation failed (RuntimeError) are dropped, not redrawn.
                "n_failed": args.n_draws - len(draws),
                "ess": float(1.0 / np.sum(w**2)),
                "interval_95": [lo, hi],
                "passes": bool(lo <= emp <= hi),
            }
            print(
                f"{cname} {m}: emp={emp:.4f} [{lo:.3f}, {hi:.3f}] pass={lo <= emp <= hi} "
                f"(ESS {row[m]['ess']:.0f}, {len(draws)} draws)",
                flush=True,
            )
        result[cname] = row
    args.out.write_text(json.dumps(result, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
