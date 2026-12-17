#!/usr/bin/env python3
"""FARMRATS-SBI Stage 0 validation: simulation, NLE training, and parameter recovery.

Trains ConditionalFarmratsPointer (AdaLN-Zero) on simulated (tree, theta) pairs from
three parametric ranked tree-shape models and evaluates:
1. Surrogate NLL parity against exact analytical likelihoods
2. Multi-K parameter recovery (K in {1, 10, 50}): RMSE, Pearson r, R^2, and 90% CI coverage
3. Multi-K Simulation-Based Calibration (SBC) rank uniformity (KS test)
4. Held-out Bartlett score and Hessian calibration (sbi_direction.tex Eq. 11)

Models:
- aldous: Isochronous ranked Aldous beta-splitting (beta in [-1.5, 4.0], n in [15, 40])
- dc: Heterochronous Discriminatory Coalescent (d in [0, 0.9], p in [0, 5.0], n in [10, 25])
- ptr4d: Heterochronous 4D parametric pointer model (theta in [-1.5, 1.5]^4, n in [10, 25])
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from timetreelm.conditional import ConditionalFarmratsPointer, ConditionalPointerConfig
from timetreelm.sbi import (
    ConditionalEventDataset,
    bartlett_score_check,
    estimate_mle,
    evaluate_conditional_nll,
    multi_tree_log_likelihood_grid,
    posterior_from_log_likelihood_grid,
    train_conditional_pointer,
)
from timetreelm.simulators import (
    aldous_beta_log_prob,
    aldous_beta_sample,
    dc_log_prob,
    dc_sample,
    parametric_pointer_log_prob,
    parametric_pointer_sample,
)
from timetreelm.training import TrainConfig


def _r2_rmse(true: np.ndarray, est: np.ndarray) -> tuple[float, float, float]:
    rmse = float(np.sqrt(np.mean((est - true) ** 2)))
    ss_res = float(np.sum((est - true) ** 2))
    ss_tot = float(np.sum((true - np.mean(true)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    r = float(np.corrcoef(true, est)[0, 1]) if true.size > 1 else float("nan")
    return round(rmse, 4), round(r, 4), round(r2, 4)


def run_aldous_recovery(
    *,
    device: torch.device,
    n_train: int = 12000,
    n_val: int = 2000,
    epochs: int = 40,
    plot_dir: Path | None = None,
) -> dict:
    """Isochronous Ranked Aldous beta-splitting recovery (1D, n in [15, 40])."""
    print(
        "\n=== SBI Benchmark 1: Isochronous Ranked Aldous Beta-Splitting (beta in [-1.5, 4.0]) ==="
    )
    rng = np.random.default_rng(101)
    lo, hi = -1.5, 4.0

    def sim_pairs(count: int):
        betas = rng.uniform(lo, hi, size=(count, 1)).astype(np.float32)
        ns = rng.integers(15, 41, size=count)
        seqs = [
            aldous_beta_sample(int(n), float(b[0]), rng=rng)
            for n, b in zip(ns, betas, strict=True)
        ]
        return seqs, betas

    train_seqs, train_th = sim_pairs(n_train)
    val_seqs, val_th = sim_pairs(n_val)

    exact_val_nll = float(
        np.mean(
            [
                -aldous_beta_log_prob(s, float(b[0]))
                for s, b in zip(val_seqs, val_th, strict=True)
            ]
        )
    )

    model = ConditionalFarmratsPointer(
        ConditionalPointerConfig(
            theta_dim=1,
            isochronous=True,
            d_model=64,
            d_cond=64,
            num_heads=4,
            num_layers=3,
            dropout=0.0,
        )
    )
    train_res = train_conditional_pointer(
        model,
        train_seqs,
        train_th,
        val_seqs=val_seqs,
        val_thetas=val_th,
        config=TrainConfig(
            epochs=epochs,
            batch_size=128,
            lr=3e-3,
            weight_decay=1e-4,
            seed=0,
            device=str(device),
        ),
    )
    val_ds = ConditionalEventDataset(val_seqs, val_th)
    surr_val_nll = evaluate_conditional_nll(model, val_ds, device=device)
    print(
        f"  Val NLL: exact={exact_val_nll:.4f}, surrogate={surr_val_nll:.4f} "
        f"(gap={surr_val_nll - exact_val_nll:+.4f}) in {train_res.elapsed_seconds:.1f}s"
    )

    # Multi-K posterior recovery + SBC on a dense 1D grid
    grid = np.linspace(lo, hi, 111, dtype=np.float32)[:, None]
    recovery: dict[str, dict] = {}
    plot_data: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for k_trees in [1, 10, 50]:
        n_reps = 40
        true_vals = rng.uniform(lo + 0.1, hi - 0.1, size=n_reps)
        surr_means = np.zeros(n_reps)
        exact_means = np.zeros(n_reps)
        in_ci90 = np.zeros(n_reps, dtype=bool)
        sbc_u = np.zeros(n_reps)

        for r_idx, b_true in enumerate(true_vals):
            ns = rng.integers(20, 41, size=k_trees)
            obs = [aldous_beta_sample(int(n), float(b_true), rng=rng) for n in ns]

            surr_ll = multi_tree_log_likelihood_grid(model, obs, grid)
            w_surr, m_surr, _ = posterior_from_log_likelihood_grid(grid, surr_ll)
            surr_means[r_idx] = float(m_surr[0])

            # Exact posterior mean on the same grid
            exact_ll = np.array(
                [sum(aldous_beta_log_prob(s, float(g[0])) for s in obs) for g in grid],
                dtype=np.float64,
            )
            _, m_exact, _ = posterior_from_log_likelihood_grid(grid, exact_ll)
            exact_means[r_idx] = float(m_exact[0])

            cdf = np.cumsum(w_surr)
            q05 = float(np.interp(0.05, cdf, grid[:, 0]))
            q95 = float(np.interp(0.95, cdf, grid[:, 0]))
            in_ci90[r_idx] = q05 <= b_true <= q95
            sbc_u[r_idx] = float(np.interp(b_true, grid[:, 0], cdf))

        rmse_s, r_s, r2_s = _r2_rmse(true_vals, surr_means)
        rmse_e, r_e, r2_e = _r2_rmse(true_vals, exact_means)
        ks_stat, ks_p = stats.kstest(sbc_u, "uniform")
        recovery[f"K={k_trees}"] = {
            "surrogate_rmse": rmse_s,
            "surrogate_r": r_s,
            "surrogate_r2": r2_s,
            "exact_rmse": rmse_e,
            "exact_r2": r2_e,
            "ci90_coverage": round(float(in_ci90.mean()), 3),
            "sbc_ks_stat": round(float(ks_stat), 4),
            "sbc_ks_pval": round(float(ks_p), 4),
        }
        plot_data[k_trees] = (true_vals, surr_means, exact_means)
        print(f"  K={k_trees:2d}: {recovery[f'K={k_trees}']}")

    # Bartlett score calibration check at beta = 0.0 (200 held-out trees, n=30)
    bart_seqs = [aldous_beta_sample(30, 0.0, rng=rng) for _ in range(200)]
    bart = bartlett_score_check(model, bart_seqs, np.array([0.0]))
    bart_summary = {
        "mean_score": round(float(bart.mean_score[0]), 4),
        "score_z": round(float(bart.score_z[0]), 3),
        "score_var": round(float(bart.score_cov[0, 0]), 4),
        "neg_hessian": round(float(bart.neg_hessian_mean[0, 0]), 4),
    }
    print(f"  Bartlett (beta=0, n=30, N=200): {bart_summary}")

    if plot_dir is not None:
        plot_dir.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
        for ax, k_trees in zip(axes, [1, 10, 50], strict=True):
            tv, sm, em = plot_data[k_trees]
            ax.scatter(tv, sm, s=26, alpha=0.8, label="FARMRATS-SBI")
            ax.scatter(tv, em, s=16, alpha=0.5, marker="x", label="Exact posterior")
            ax.plot([lo, hi], [lo, hi], "k--", lw=1)
            ax.set_title(f"Aldous $\\beta$-splitting ($K={k_trees}$)")
            ax.set_xlabel("True $\\beta$")
            ax.set_ylabel("Posterior mean $\\hat{\\beta}$")
            ax.legend(fontsize=8)
        fig.savefig(plot_dir / "aldous_recovery.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    return {
        "model": "aldous_beta",
        "exact_val_nll": round(exact_val_nll, 4),
        "surrogate_val_nll": round(surr_val_nll, 4),
        "train_time_s": round(train_res.elapsed_seconds, 2),
        "recovery": recovery,
        "bartlett": bart_summary,
    }


def run_dc_recovery(
    *,
    device: torch.device,
    n_train: int = 12000,
    n_val: int = 2000,
    epochs: int = 45,
    plot_dir: Path | None = None,
) -> dict:
    """Heterochronous Discriminatory Coalescent (d, p) recovery (2D, n in [10, 25])."""
    print(
        "\n=== SBI Benchmark 2: Heterochronous Discriminatory Coalescent (d in [0, 0.9], p in [0, 5]) ==="
    )
    rng = np.random.default_rng(202)
    d_lo, d_hi = 0.0, 0.9
    p_lo, p_hi = 0.0, 5.0

    def sim_pairs(count: int):
        ds = rng.uniform(d_lo, d_hi, size=count)
        ps = rng.uniform(p_lo, p_hi, size=count)
        thetas = np.stack([ds, ps], axis=1).astype(np.float32)
        ns = rng.integers(10, 26, size=count)
        seqs = [
            dc_sample(int(n), float(d), float(p), rng=rng)
            for n, d, p in zip(ns, ds, ps, strict=True)
        ]
        return seqs, thetas

    train_seqs, train_th = sim_pairs(n_train)
    val_seqs, val_th = sim_pairs(n_val)

    exact_val_nll = float(
        np.mean(
            [
                -dc_log_prob(s, float(th[0]), float(th[1]))
                for s, th in zip(val_seqs, val_th, strict=True)
            ]
        )
    )

    model = ConditionalFarmratsPointer(
        ConditionalPointerConfig(
            theta_dim=2,
            isochronous=False,
            d_model=64,
            d_cond=64,
            num_heads=4,
            num_layers=3,
            dropout=0.0,
        )
    )
    train_res = train_conditional_pointer(
        model,
        train_seqs,
        train_th,
        val_seqs=val_seqs,
        val_thetas=val_th,
        config=TrainConfig(
            epochs=epochs,
            batch_size=128,
            lr=3e-3,
            weight_decay=1e-4,
            seed=0,
            device=str(device),
        ),
    )
    val_ds = ConditionalEventDataset(val_seqs, val_th)
    surr_val_nll = evaluate_conditional_nll(model, val_ds, device=device)
    print(
        f"  Val NLL: exact={exact_val_nll:.4f}, surrogate={surr_val_nll:.4f} "
        f"(gap={surr_val_nll - exact_val_nll:+.4f}) in {train_res.elapsed_seconds:.1f}s"
    )

    # 2D grid for exact Bayesian posterior over (d, p)
    dg = np.linspace(d_lo + 0.01, d_hi - 0.01, 19, dtype=np.float32)
    pg = np.linspace(p_lo + 0.05, p_hi - 0.05, 21, dtype=np.float32)
    dd, pp = np.meshgrid(dg, pg, indexing="ij")
    grid_2d = np.stack([dd.ravel(), pp.ravel()], axis=1)

    recovery: dict[str, dict] = {}
    plot_k50: tuple[np.ndarray, np.ndarray] | None = None

    for k_trees in [1, 10, 50]:
        n_reps = 30
        true_d = rng.uniform(0.05, 0.85, size=n_reps)
        true_p = rng.uniform(0.2, 4.8, size=n_reps)
        true_dp = np.stack([true_d, true_p], axis=1)
        est_dp = np.zeros_like(true_dp)
        ci90_d = np.zeros(n_reps, dtype=bool)
        ci90_p = np.zeros(n_reps, dtype=bool)

        for r_idx in range(n_reps):
            ns = rng.integers(15, 26, size=k_trees)
            obs = [
                dc_sample(int(n), float(true_d[r_idx]), float(true_p[r_idx]), rng=rng)
                for n in ns
            ]
            ll = multi_tree_log_likelihood_grid(model, obs, grid_2d)
            w, mean_dp, _ = posterior_from_log_likelihood_grid(grid_2d, ll)
            est_dp[r_idx] = mean_dp

            w_2d = w.reshape(len(dg), len(pg))
            cdf_d = np.cumsum(w_2d.sum(axis=1))
            cdf_p = np.cumsum(w_2d.sum(axis=0))
            ci90_d[r_idx] = (
                float(np.interp(0.05, cdf_d, dg))
                <= true_d[r_idx]
                <= float(np.interp(0.95, cdf_d, dg))
            )
            ci90_p[r_idx] = (
                float(np.interp(0.05, cdf_p, pg))
                <= true_p[r_idx]
                <= float(np.interp(0.95, cdf_p, pg))
            )

        rmse_d, r_d, r2_d = _r2_rmse(true_d, est_dp[:, 0])
        rmse_p, r_p, r2_p = _r2_rmse(true_p, est_dp[:, 1])
        recovery[f"K={k_trees}"] = {
            "d_rmse": rmse_d,
            "d_r": r_d,
            "d_r2": r2_d,
            "d_ci90": round(float(ci90_d.mean()), 3),
            "p_rmse": rmse_p,
            "p_r": r_p,
            "p_r2": r2_p,
            "p_ci90": round(float(ci90_p.mean()), 3),
        }
        if k_trees == 50:
            plot_k50 = (true_dp, est_dp)
        print(f"  K={k_trees:2d}: {recovery[f'K={k_trees}']}")

    bart_seqs = [dc_sample(20, 0.5, 2.0, rng=rng) for _ in range(150)]
    bart = bartlett_score_check(model, bart_seqs, np.array([0.5, 2.0]))
    bart_summary = {
        "mean_score": [round(float(x), 4) for x in bart.mean_score],
        "score_z": [round(float(x), 3) for x in bart.score_z],
        "score_cov_diag": [round(float(x), 4) for x in np.diag(bart.score_cov)],
        "neg_hess_diag": [round(float(x), 4) for x in np.diag(bart.neg_hessian_mean)],
    }
    print(f"  Bartlett (d=0.5, p=2.0, n=20, N=150): {bart_summary}")

    if plot_dir is not None and plot_k50 is not None:
        plot_dir.mkdir(parents=True, exist_ok=True)
        tdp, edp = plot_k50
        fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8), constrained_layout=True)
        axes[0].scatter(tdp[:, 0], edp[:, 0], s=30, alpha=0.85)
        axes[0].plot([d_lo, d_hi], [d_lo, d_hi], "k--", lw=1)
        axes[0].set_title("Discriminatory Coalescent: discount $d$ ($K=50$)")
        axes[0].set_xlabel("True $d$")
        axes[0].set_ylabel("Posterior mean $\\hat{d}$")

        axes[1].scatter(tdp[:, 1], edp[:, 1], s=30, alpha=0.85, color="C1")
        axes[1].plot([p_lo, p_hi], [p_lo, p_hi], "k--", lw=1)
        axes[1].set_title("Discriminatory Coalescent: premium $p$ ($K=50$)")
        axes[1].set_xlabel("True $p$")
        axes[1].set_ylabel("Posterior mean $\\hat{p}$")
        fig.savefig(plot_dir / "dc_recovery.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    return {
        "model": "discriminatory_coalescent",
        "exact_val_nll": round(exact_val_nll, 4),
        "surrogate_val_nll": round(surr_val_nll, 4),
        "train_time_s": round(train_res.elapsed_seconds, 2),
        "recovery": recovery,
        "bartlett": bart_summary,
    }


def run_ptr4d_recovery(
    *,
    device: torch.device,
    n_train: int = 16000,
    n_val: int = 2000,
    epochs: int = 50,
    plot_dir: Path | None = None,
) -> dict:
    """4D Parametric Pointer recovery (sbi_direction.tex Stage 0, theta in [-1.5, 1.5]^4)."""
    print(
        "\n=== SBI Benchmark 3: 4D Parametric Pointer Model (theta in [-1.5, 1.5]^4) ==="
    )
    rng = np.random.default_rng(303)
    lo, hi = -1.5, 1.5

    def sim_pairs(count: int):
        thetas = rng.uniform(lo, hi, size=(count, 4)).astype(np.float32)
        ns = rng.integers(10, 26, size=count)
        seqs = [
            parametric_pointer_sample(int(n), th, rng=rng)
            for n, th in zip(ns, thetas, strict=True)
        ]
        return seqs, thetas

    train_seqs, train_th = sim_pairs(n_train)
    val_seqs, val_th = sim_pairs(n_val)

    exact_val_nll = float(
        np.mean(
            [
                -parametric_pointer_log_prob(s, th)
                for s, th in zip(val_seqs, val_th, strict=True)
            ]
        )
    )

    model = ConditionalFarmratsPointer(
        ConditionalPointerConfig(
            theta_dim=4,
            isochronous=False,
            d_model=64,
            d_cond=64,
            num_heads=4,
            num_layers=3,
            dropout=0.0,
        )
    )
    train_res = train_conditional_pointer(
        model,
        train_seqs,
        train_th,
        val_seqs=val_seqs,
        val_thetas=val_th,
        config=TrainConfig(
            epochs=epochs,
            batch_size=128,
            lr=3e-3,
            weight_decay=1e-4,
            seed=0,
            device=str(device),
        ),
    )
    val_ds = ConditionalEventDataset(val_seqs, val_th)
    surr_val_nll = evaluate_conditional_nll(model, val_ds, device=device)
    print(
        f"  Val NLL: exact={exact_val_nll:.4f}, surrogate={surr_val_nll:.4f} "
        f"(gap={surr_val_nll - exact_val_nll:+.4f}) in {train_res.elapsed_seconds:.1f}s"
    )

    bounds = [(lo, hi)] * 4
    recovery: dict[str, dict] = {}
    plot_k50: tuple[np.ndarray, np.ndarray] | None = None

    for k_trees in [10, 50]:
        n_reps = 25
        true_th = rng.uniform(-1.2, 1.2, size=(n_reps, 4))
        est_th = np.zeros_like(true_th)
        for r_idx in range(n_reps):
            ns = rng.integers(15, 26, size=k_trees)
            obs = [
                parametric_pointer_sample(int(n), true_th[r_idx], rng=rng) for n in ns
            ]
            mle, _ = estimate_mle(
                model, obs, bounds=bounds, n_restarts=2, steps=80, lr=0.08, seed=r_idx
            )
            est_th[r_idx] = mle

        per_dim = {}
        for j in range(4):
            rmse, r, r2 = _r2_rmse(true_th[:, j], est_th[:, j])
            per_dim[f"theta_{j}"] = {"rmse": rmse, "r": r, "r2": r2}
        recovery[f"K={k_trees}"] = per_dim
        if k_trees == 50:
            plot_k50 = (true_th, est_th)
        print(f"  K={k_trees:2d}: {per_dim}")

    th_test = np.array([0.3, -0.8, 0.5, -0.4])
    bart_seqs = [parametric_pointer_sample(20, th_test, rng=rng) for _ in range(150)]
    bart = bartlett_score_check(model, bart_seqs, th_test)
    bart_summary = {
        "mean_score": [round(float(x), 4) for x in bart.mean_score],
        "score_z": [round(float(x), 3) for x in bart.score_z],
        "score_cov_diag": [round(float(x), 4) for x in np.diag(bart.score_cov)],
        "neg_hess_diag": [round(float(x), 4) for x in np.diag(bart.neg_hessian_mean)],
    }
    print(f"  Bartlett (n=20, N=150): {bart_summary}")

    if plot_dir is not None and plot_k50 is not None:
        plot_dir.mkdir(parents=True, exist_ok=True)
        tt, et = plot_k50
        fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), constrained_layout=True)
        labels = [
            r"$\theta_0$ (diag base)",
            r"$\theta_1$ (dist)",
            r"$\theta_2$ ($D=2$)",
            r"$\theta_3$ (diag slope)",
        ]
        for j, ax in enumerate(axes):
            ax.scatter(tt[:, j], et[:, j], s=28, alpha=0.85)
            ax.plot([-1.3, 1.3], [-1.3, 1.3], "k--", lw=1)
            ax.set_title(f"{labels[j]} ($K=50$)")
            ax.set_xlabel("True")
            ax.set_ylabel("Surrogate MLE")
        fig.savefig(plot_dir / "ptr4d_recovery.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    return {
        "model": "parametric_pointer_4d",
        "exact_val_nll": round(exact_val_nll, 4),
        "surrogate_val_nll": round(surr_val_nll, 4),
        "train_time_s": round(train_res.elapsed_seconds, 2),
        "recovery": recovery,
        "bartlett": bart_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FARMRATS-SBI Stage 0 recovery benchmarks"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out", type=Path, default=Path("results/sbi/recovery.json"))
    parser.add_argument("--plots", type=Path, default=Path("results/sbi/plots"))
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        choices=["aldous", "dc", "ptr4d"],
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    selected = set(args.only) if args.only else {"aldous", "dc", "ptr4d"}
    results: list[dict] = []

    if "aldous" in selected:
        results.append(run_aldous_recovery(device=device, plot_dir=args.plots))
    if "dc" in selected:
        results.append(run_dc_recovery(device=device, plot_dir=args.plots))
    if "ptr4d" in selected:
        results.append(run_ptr4d_recovery(device=device, plot_dir=args.plots))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved SBI recovery results to {args.out}")


if __name__ == "__main__":
    main()
