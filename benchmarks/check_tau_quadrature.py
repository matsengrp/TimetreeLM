"""Check the Gauss-Legendre tau quadrature of the macroevolution posteriors.

evaluate_macro_model_on_trees integrates each tree's log tau over +-log 20 with
20 (birds) or 24 (empirical) Gauss-Legendre nodes. The likelihood peak in log tau
has width about 1/sqrt(n), so for large trees the nodes are far apart compared to
the peak. This script draws Sobol points in the box of each refined posterior's best
stage and scores them with the published node count and with 200 nodes (exact to < 1e-4 nats on a Yule
likelihood at n = 674) and reports how the log evidence, posterior mean and 90%
interval move. The box-volume term is the same for both, so it cancels from the
log-evidence difference.

It also reports whether the posterior mass touches a wall of the local box that is
not a wall of the prior box.

Run from the farmrats2 repo root:
    python -m benchmarks.check_tau_quadrature --empirical-json E.json \
        --birds-json A.json B.json --out tau_check.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from benchmarks.macroevolution_ads_experiment import ALL_5_MODELS
from benchmarks.macroevolution_trophy_a import MACRO_SPECS
from benchmarks.refine_pooled_posteriors import (
    evaluate,
    load_birds,
    load_empirical,
    load_models,
    sobol_in_box,
    summarize,
)
from farmrats2.training import resolve_device


def best_box(target: dict, m: str) -> tuple[np.ndarray, np.ndarray]:
    """Box of the target's best stage; the prior box for a full-prior stage."""
    st = next(s for s in target["stages"] if s["stage"] == target["best_stage"])
    if "box_lo" in st:
        return np.array(st["box_lo"]), np.array(st["box_hi"])
    bounds = MACRO_SPECS[m]["dimless_bounds"]
    return np.array([b[0] for b in bounds]), np.array([b[1] for b in bounds])


def best_stage_of(targets: dict, key: str) -> dict:
    t = targets[key]
    if "best_stage" not in t:  # Older outputs: the fp32 stage with the largest ESS.
        t["best_stage"] = max(t["stages"][1:], key=lambda s: s["ess"])["stage"]
    return t


def wall_mass(pts, ll, lo, hi, m) -> float:
    """Posterior mass within one grid spacing of a box wall that is not a prior wall."""
    bounds = MACRO_SPECS[m]["dimless_bounds"]
    lo0 = np.array([b[0] for b in bounds])
    hi0 = np.array([b[1] for b in bounds])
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


def compare(models, m, tt, pts, tau_grid, tau_ref, lo, hi) -> dict:
    ll = evaluate(models, m, [tt], pts, tau_grid)["full"][0]
    ll_ref = evaluate(models, m, [tt], pts, tau_ref)["full"][0]
    s, r = summarize(pts, ll, 0.0), summarize(pts, ll_ref, 0.0)
    return {
        "n_tips": tt.n_tips,
        "n_points": len(pts),
        "tau_grid": tau_grid,
        "d_log_evidence": r["log_evidence"] - s["log_evidence"],
        "max_abs_d_ll": float(np.max(np.abs(ll_ref - ll))),
        "ess": [s["ess"], r["ess"]],
        "mean": [s["mean"], r["mean"]],
        "ci_05": [s["ci_05"], r["ci_05"]],
        "ci_95": [s["ci_95"], r["ci_95"]],
        "wall_mass_ref": wall_mass(pts, ll_ref, lo, hi, m),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--base-dir", type=Path, default=Path("results/macroevolution_trophy_a_sable")
    )
    p.add_argument(
        "--ads-dir", type=Path, default=Path("results/macroevolution_ads_sable")
    )
    p.add_argument("--n-ensemble", type=int, default=5)
    p.add_argument("--empirical-json", type=Path)
    p.add_argument("--empirical-clades", nargs="+", default=["conifers", "eucalypts"])
    p.add_argument("--birds-json", type=Path, nargs="*", default=[])
    p.add_argument(
        "--birds-clades", nargs="+", default=["TitTyranRest", "CC5CC6c", "Trochilidae"]
    )
    p.add_argument("--n-points", type=int, default=512)
    p.add_argument("--tau-ref", type=int, default=200)
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    device = resolve_device(None)
    models = load_models(args.base_dir, args.ads_dir, args.n_ensemble, device)
    out: dict = {}

    def report(key, r):
        out[key] = r
        print(
            f"{key}: n={r['n_tips']} dlogZ={r['d_log_evidence']:+.3f} "
            f"max|dll|={r['max_abs_d_ll']:.3f} ESS={r['ess'][0]:.1f}->{r['ess'][1]:.1f} "
            f"mean={np.round(r['mean'][0], 4).tolist()}->{np.round(r['mean'][1], 4).tolist()} "
            f"wall={r['wall_mass_ref']:.3f}",
            flush=True,
        )
        args.out.write_text(json.dumps(out, indent=2))

    if args.empirical_json:
        targets = json.loads(args.empirical_json.read_text())["empirical"]
        names, tts = load_empirical()
        for c in args.empirical_clades:
            tt = tts[names.index(c)]
            for m in ALL_5_MODELS:
                t0 = time.perf_counter()
                key = f"{c}/{m}/full"
                lo, hi = best_box(best_stage_of(targets, key), m)
                pts = sobol_in_box(lo, hi, args.n_points, seed=args.seed)
                report(key, compare(models, m, tt, pts, 24, args.tau_ref, lo, hi))
                print(f"  {time.perf_counter() - t0:.0f}s", flush=True)

    if args.birds_json:
        targets: dict = {}
        for f in args.birds_json:
            targets.update(json.loads(f.read_text())["birds"])
        names, tts = load_birds()
        for c in args.birds_clades:
            tt = tts[names.index(c)]
            for m in ALL_5_MODELS:
                t0 = time.perf_counter()
                key = f"{c}/{m}/full"
                lo, hi = best_box(best_stage_of(targets, key), m)
                pts = sobol_in_box(lo, hi, args.n_points, seed=args.seed)
                report(key, compare(models, m, tt, pts, 20, args.tau_ref, lo, hi))
                print(f"  {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
