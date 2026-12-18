"""Tests for ConditionalShapeLM, parametric simulators, and SBI inference."""

from __future__ import annotations

import math
import warnings
from collections import Counter

import numpy as np
import pytest
import torch

from timetreelm.conditional import ConditionalShapeLM, ConditionalShapeLMConfig
from timetreelm.events import (
    enumerate_event_sequences,
    neutral_joint_log_prob,
    sample_neutral,
)
from timetreelm.sbi import (
    bartlett_score_check,
    estimate_mle,
    multi_tree_log_likelihood_grid,
    posterior_from_log_likelihood_grid,
)
from timetreelm.shim import events_to_f_matrix
from timetreelm.simulators import (
    aldous_beta_log_prob,
    aldous_beta_sample,
    dc_log_prob,
    dc_sample,
    parametric_pointer_log_prob,
    parametric_pointer_sample,
)


def _randomize_conditional_weights(
    model: ConditionalShapeLM, seed: int = 42
) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if any(k in name for k in ("q_proj", "rel_out", "diagonal_head", "ada_ln")):
                param.copy_(
                    torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.4
                )


@pytest.mark.parametrize("n_tips", [2, 3, 4, 5, 6, 7])
def test_aldous_beta_zero_equals_exact_kingman_yule(n_tips: int) -> None:
    for seq in enumerate_event_sequences(n_tips, isochronous=True):
        assert math.isclose(
            aldous_beta_log_prob(seq, 0.0),
            neutral_joint_log_prob(seq),
            rel_tol=1e-12,
            abs_tol=1e-12,
        )


@pytest.mark.parametrize("beta", [-1.5, -1.0, 0.0, 1.5, 5.0])
@pytest.mark.parametrize("n_tips", [2, 3, 4, 5, 6])
def test_aldous_beta_normalized(beta: float, n_tips: int) -> None:
    seqs = enumerate_event_sequences(n_tips, isochronous=True)
    total = sum(math.exp(aldous_beta_log_prob(s, beta)) for s in seqs)
    assert math.isclose(total, 1.0, rel_tol=1e-11, abs_tol=1e-11)


def test_aldous_beta_sampler_matches_exact_pmf() -> None:
    rng = np.random.default_rng(123)
    beta = -1.2
    n_samples = 6000
    counts = Counter(aldous_beta_sample(5, beta, rng=rng) for _ in range(n_samples))
    for seq in enumerate_event_sequences(5, isochronous=True):
        emp = counts[seq] / n_samples
        exact = math.exp(aldous_beta_log_prob(seq, beta))
        assert abs(emp - exact) < 0.02


@pytest.mark.parametrize("params", [(0.0, 0.0), (0.5, 0.0), (0.0, 2.0), (0.6, 3.0)])
@pytest.mark.parametrize("n_tips", [2, 3, 4, 5])
def test_dc_log_prob_normalized_and_matches_reference(
    params: tuple[float, float], n_tips: int
) -> None:
    discount, premium = params
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            from farmrats import f_matrix as ref_fm
        except ImportError:
            ref_fm = None

    seqs = enumerate_event_sequences(n_tips, isochronous=False)
    total = 0.0
    for seq in seqs:
        p_ours = math.exp(dc_log_prob(seq, discount, premium))
        if ref_fm is not None:
            p_ref = ref_fm.heterochronous_f_matrix_discriminatory_coalescent_probability(
                events_to_f_matrix(seq, dtype=torch.float32), discount, premium
            )
            assert math.isclose(p_ours, p_ref, rel_tol=1e-12, abs_tol=1e-12)
        total += p_ours
    assert math.isclose(total, 1.0, rel_tol=1e-11, abs_tol=1e-11)


def test_dc_sampler_matches_exact_pmf() -> None:
    rng = np.random.default_rng(321)
    d, p = 0.6, 2.5
    n_samples = 6000
    counts = Counter(dc_sample(4, d, p, rng=rng) for _ in range(n_samples))
    for seq in enumerate_event_sequences(4, isochronous=False):
        emp = counts[seq] / n_samples
        exact = math.exp(dc_log_prob(seq, d, p))
        assert abs(emp - exact) < 0.02


@pytest.mark.parametrize("n_tips", [2, 3, 4, 5])
def test_parametric_pointer_normalized_and_sampler_matches_pmf(n_tips: int) -> None:
    theta = (0.4, -1.5, 0.8, -0.7)
    seqs = enumerate_event_sequences(n_tips, isochronous=False)
    total = sum(math.exp(parametric_pointer_log_prob(s, theta)) for s in seqs)
    assert math.isclose(total, 1.0, rel_tol=1e-11, abs_tol=1e-11)

    if n_tips == 4:
        rng = np.random.default_rng(77)
        n_samples = 6000
        counts = Counter(
            parametric_pointer_sample(4, theta, rng=rng) for _ in range(n_samples)
        )
        for seq in seqs:
            emp = counts[seq] / n_samples
            exact = math.exp(parametric_pointer_log_prob(seq, theta))
            assert abs(emp - exact) < 0.02


@pytest.mark.parametrize("isochronous", [True, False])
def test_conditional_pointer_zero_init_neutrality_and_kv_sampling(
    isochronous: bool,
) -> None:
    torch.manual_seed(0)
    model = ConditionalShapeLM(
        ConditionalShapeLMConfig(
            theta_dim=2,
            isochronous=isochronous,
            d_model=24,
            d_cond=16,
            num_heads=4,
            num_layers=2,
            diagonal_init="ballot",
        )
    ).double()
    model.eval()

    rng = np.random.default_rng(10)
    theta = torch.tensor([1.7, -0.9], dtype=torch.float64)
    for n in [2, 4, 15]:
        seq = sample_neutral(n, isochronous=isochronous, rng=rng)
        with torch.no_grad():
            lp = float(model.log_prob(seq, theta).item())
        assert math.isclose(
            lp, neutral_joint_log_prob(seq), rel_tol=1e-12, abs_tol=1e-12
        )

    # Randomize weights and verify exact normalization, theta differentiability, and KV cache.
    _randomize_conditional_weights(model, seed=11)
    n_check = 5 if isochronous else 4
    seqs_all = enumerate_event_sequences(n_check, isochronous=isochronous)
    with torch.no_grad():
        total = float(model.log_prob(seqs_all, theta).exp().sum().item())
    assert math.isclose(total, 1.0, rel_tol=1e-11, abs_tol=1e-11)

    # Differentiability wrt theta (both gradient and Bartlett Hessian)
    th_req = theta.clone().detach().requires_grad_(True)
    lp_val = model.log_prob(seqs_all[:3], th_req).sum()
    grad = torch.autograd.grad(lp_val, th_req)[0]
    assert float(grad.abs().max().item()) > 0.0

    # Exact KV-cached conditional sampling
    gen = torch.Generator().manual_seed(99)
    sampled, samp_lps = model.sample(n_tips=10, theta=theta, n_samples=5, generator=gen)
    with torch.no_grad():
        par_lps = model.log_prob(sampled, theta)
    assert torch.allclose(samp_lps, par_lps, atol=1e-11, rtol=1e-11)

    # Smoke check for grid posterior, MLE, and Bartlett score diagnostics
    grid = np.array([[0.0, 0.0], [1.0, -0.5], [2.0, -1.0]], dtype=np.float32)
    lls = multi_tree_log_likelihood_grid(model, sampled, grid)
    weights, post_mean, _ = posterior_from_log_likelihood_grid(grid, lls)
    assert math.isclose(float(weights.sum()), 1.0, rel_tol=1e-12)
    assert post_mean.shape == (2,)

    mle, _ = estimate_mle(
        model, sampled, bounds=[(-2.0, 2.0), (-2.0, 2.0)], n_restarts=1, steps=10
    )
    assert mle.shape == (2,)

    bart = bartlett_score_check(model, sampled, theta_true=np.array([1.7, -0.9]))
    assert bart.mean_score.shape == (2,)
    assert bart.neg_hessian_mean.shape == (2, 2)
