"""Box refinement in benchmarks/refine_pooled_posteriors.py on a known Gaussian likelihood."""

import math

import numpy as np
import pytest

import benchmarks.refine_pooled_posteriors as refine
from benchmarks.macroevolution_trophy_a import MACRO_SPECS


@pytest.mark.parametrize(
    "m, mu",
    [("ClaDS", np.array([0.4, 0.7, 0.3])), ("DD", None), ("CRBD", None)],
)
def test_refined_evidence_and_mean_match_gaussian(monkeypatch, m, mu):
    bounds = MACRO_SPECS[m]["dimless_bounds"]
    lo0 = np.array([b[0] for b in bounds])
    hi0 = np.array([b[1] for b in bounds])
    if mu is None:
        mu = 0.4 * lo0 + 0.6 * hi0
    sd = 0.005

    def log_lik(pts):
        return -0.5 * np.sum(((pts - mu) / sd) ** 2, axis=1)

    def fake_evaluate(models, m, tts, pts, tau_grid, amp=False):
        return {"full": log_lik(pts)[None, :]}

    monkeypatch.setattr(refine, "evaluate", fake_evaluate)
    orig = refine._dimless_sobol_grid_n(m, 64, seed=1)
    dense = refine._dimless_sobol_grid_n(m, 4096, seed=2)
    out = refine.refine_target(
        None,
        m,
        [0],
        "full",
        (orig, log_lik(orig)),
        (orig, log_lik(orig)),
        (dense, log_lik(dense)),
        tau_grid=20,
        n_local=1024,
        target_ess=200,
        log_drop=15,
        max_stages=4,
        seed=3,
    )
    d = len(mu)
    true_log_z = 0.5 * d * math.log(2 * math.pi * sd**2) - float(
        np.sum(np.log(hi0 - lo0))
    )
    best = next(s for s in out["stages"] if s["stage"] == out["best_stage"])
    assert best["log_evidence"] == pytest.approx(true_log_z, abs=0.3)
    np.testing.assert_allclose(best["mean"], mu, atol=sd)
    # The saved arrays are the best stage's own points and log-likelihoods.
    pts, ll = out["_best_arrays"]
    np.testing.assert_array_equal(ll, log_lik(pts))
    assert refine.summarize(pts, ll, 0.0)["ess"] == pytest.approx(best["ess"])
