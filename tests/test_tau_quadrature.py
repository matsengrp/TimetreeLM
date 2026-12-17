"""The log-tau quadrature of evaluate_macro_model_on_trees on an exact Yule likelihood."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks.macroevolution_trophy_a import evaluate_macro_model_on_trees
from timetreelm.macroevolution import simulate_crbd


class YuleTiming(torch.nn.Module):
    """Yule waiting-time log-density of one tree at rate lambda = c / tau, theta = (c, tau)."""

    config = SimpleNamespace(depth_norm="log2")

    def __init__(self, waiting_times: np.ndarray):
        super().__init__()
        self.dt = torch.tensor(waiting_times, dtype=torch.float64)
        self.k = torch.arange(2, len(waiting_times) + 2, dtype=torch.float64)

    def current_device(self):
        return torch.device("cpu")

    def current_dtype(self):
        return torch.float32

    def forward(self, batch, theta):
        lam = theta[:, 0].double() / theta[:, 1].double()
        rates = self.k[None, :] * lam[:, None]
        return (torch.log(rates) - rates * self.dt[None, :]).sum(dim=1)


def exact_marginal(tt, c: float, hw: float = math.log(20.0)) -> float:
    """Integral of the Yule likelihood over Uniform(log tau) on the tree-centered window."""
    tau_hat = float(np.sum(tt.waiting_times)) / math.log(tt.n_tips / 2.0)
    u = np.linspace(-hw, hw, 400_001)
    lam = c / (tau_hat * np.exp(u))
    k = np.arange(2, tt.n_tips + 1, dtype=np.float64)
    ll = (
        np.sum(np.log(k))
        + (tt.n_tips - 1) * np.log(lam)
        - lam * np.dot(k, tt.waiting_times)
    )
    m = ll.max()
    return m + math.log(np.exp(ll - m).sum() * (u[1] - u[0]) / (2 * hw))


@pytest.mark.parametrize("n_tips", [40, 500])
def test_adaptive_tau_quadrature_matches_exact_integral(n_tips):
    tt = simulate_crbd(1.0, 0.0, n_tips, rng=np.random.default_rng(n_tips))
    cs = np.array([0.6, 0.83, 1.0, 1.21, 1.7])
    exact = np.array([exact_marginal(tt, c) for c in cs])
    model = YuleTiming(tt.waiting_times)

    def marginal(**kw):
        ev = evaluate_macro_model_on_trees(
            "CRBD", None, model, [tt], dimless_pts=cs[:, None], amp=False, **kw
        )
        return ev["timing_marg_ll"][0]

    np.testing.assert_allclose(
        marginal(tau_grid=24, tau_adaptive=True), exact, atol=1e-3
    )
    # The published 24-node rule misses the peak at n = 500 by up to several nats.
    fixed_err = np.max(np.abs(marginal(tau_grid=24) - exact))
    if n_tips == 500:
        assert fixed_err > 0.5
    else:
        assert fixed_err < 0.1
