#!/usr/bin/env python3
"""Verification Check 3: Empirical NLL parity against lexicographic cell-level transformers.

Runs matched train/test evaluations across the three manuscript benchmark families:
1. Beta-Bernoulli (heterochronous, n in [3, 10], alpha=1, beta=1 and alpha=10, beta=1)
2. Grape-bunch (heterochronous, grape_count=30, shoulder_count=5)
3. Empirical human B-cell trees (Wyatt/Jaffe and Tang, n in [3, 50])

For every benchmark, trains both:
- Reference lexicographic cell-level transformers from ../farmrats
  (xf_shared_shared_vt and xf_binary_vt with Traversal.LEXICOGRAPHIC)
- Event-level FARMRATS-Pointer from farmrats2
on the exact same train/test split, reports held-out NLL and wall-clock training time,
and saves diagnostic heatmaps.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

with warnings.catch_warnings():
    warnings.simplefilter("ignore", SyntaxWarning)
    from farmrats import f_matrix as ref_fm
    from farmrats.factory import create_model
    from farmrats.grapes import sample_grape_bunch_f_mats, tip_count_pmf
    from farmrats.model_types import ModelType, Traversal
    from farmrats.variable_tips_model import VariableTipsMatrixDataset

from farmrats2.diagnostics import (
    DiagnosticGrids,
    compute_diagnostic_grids,
    plot_dataset_comparison_heatmaps,
    plot_diagnostic_heatmaps,
)
from farmrats2.events import EventSequence
from farmrats2.model import FarmratsPointer, PointerConfig
from farmrats2.shim import events_to_f_matrix, f_matrix_to_events, pad_f_matrix
from farmrats2.training import TrainConfig, evaluate_nll, train_pointer_model
from farmrats2.tree import newick_to_events


def _beta_exact_nll(
    f_mats: list[torch.Tensor],
    p_mat: torch.Tensor,
) -> float:
    """Compute exact mean NLL under the ground-truth Beta-Bernoulli probability matrix."""
    max_n = max((m.shape[0] + 2) // 2 for m in f_mats)
    helper = create_model(
        ModelType.CONSTANT_PROB_VT,
        n_tips=max_n,
        isochronous=False,
        traversal=Traversal.LEXICOGRAPHIC,
    )
    padded = torch.stack([pad_f_matrix(m.float(), helper.m_size) for m in f_mats])
    deps = helper.get_dependency_values(padded)
    possible = helper.determine_possible_values(deps)
    actual = padded[:, helper.i_indices, helper.j_indices]
    p_low = p_mat[helper.i_indices, helper.j_indices].unsqueeze(0).to(torch.float64)
    nontriv = possible[:, :, 0] != possible[:, :, 1]
    is_low = (actual == possible[:, :, 0]) & nontriv
    is_high = (actual == possible[:, :, 1]) & nontriv
    lp = torch.where(is_low, torch.log(p_low.clamp_min(1e-30)), torch.zeros_like(p_low))
    lp = lp + torch.where(
        is_high, torch.log((1.0 - p_low).clamp_min(1e-30)), torch.zeros_like(p_low)
    )
    return float((-lp.sum(dim=-1)).mean().item())


def _train_ref_cell_model(
    model_type: ModelType,
    model_kwargs: dict,
    train_f_mats: list[torch.Tensor],
    test_f_mats: list[torch.Tensor],
    *,
    max_n: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int = 0,
) -> dict:
    """Train a reference lexicographic variable-tips cell model on the same split."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = create_model(
        model_type,
        n_tips=max_n,
        isochronous=False,
        traversal=Traversal.LEXICOGRAPHIC,
        **model_kwargs,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    train_padded = torch.stack(
        [pad_f_matrix(m.float(), model.m_size) for m in train_f_mats]
    )
    test_padded = torch.stack(
        [pad_f_matrix(m.float(), model.m_size) for m in test_f_mats]
    )

    train_ds = VariableTipsMatrixDataset(
        [m for m in train_padded], torch.ones(len(train_padded)) / len(train_padded)
    )
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        for batch_mats, _ in loader:
            batch_mats = batch_mats.to(device)
            opt.zero_grad(set_to_none=True)
            loss = -model(batch_mats).mean()
            loss.backward()
            opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    model.eval()
    eval_bs = min(256, max(16, batch_size))
    with torch.no_grad():
        train_total = 0.0
        for i in range(0, len(train_padded), eval_bs):
            train_total += float(
                (-model(train_padded[i : i + eval_bs].to(device))).sum().item()
            )
        test_total = 0.0
        for i in range(0, len(test_padded), eval_bs):
            test_total += float(
                (-model(test_padded[i : i + eval_bs].to(device))).sum().item()
            )

    return {
        "model": f"{model_type.value}_lex",
        "n_params": n_params,
        "train_nll": round(train_total / len(train_padded), 4),
        "test_nll": round(test_total / len(test_padded), 4),
        "time_s": round(elapsed, 2),
    }


def _train_pointer(
    name: str,
    cfg: PointerConfig,
    train_seqs: list[EventSequence],
    test_seqs: list[EventSequence],
    *,
    train_cfg: TrainConfig,
) -> tuple[dict, FarmratsPointer]:
    model = FarmratsPointer(cfg)
    init_test_nll = evaluate_nll(model, test_seqs, device=train_cfg.device)
    # No validation set: the final-epoch model is scored on the test set, as for the
    # cell-level baselines, so the test set never selects a checkpoint.
    res = train_pointer_model(model, train_seqs, val_data=None, config=train_cfg)
    train_nll = evaluate_nll(model, train_seqs, device=train_cfg.device)
    test_nll = evaluate_nll(model, test_seqs, device=train_cfg.device)
    summary = {
        "model": name,
        "n_params": model.num_parameters(),
        "init_test_nll": round(init_test_nll, 4),
        "train_nll": round(train_nll, 4),
        "test_nll": round(test_nll, 4),
        "time_s": round(res.elapsed_seconds, 2),
    }
    return summary, model


def run_beta_benchmark(
    alpha: float,
    beta: float,
    *,
    device: torch.device,
    samples_per_tip: int = 1000,
    test_per_tip: int = 250,
    epochs: int = 60,
    run_ref: bool = True,
) -> dict:
    """Beta-Bernoulli heterochronous benchmark on n in [3, 10]."""
    print(
        f"\n=== Benchmark: Beta-Bernoulli (alpha={alpha}, beta={beta}, n in [3, 10]) ==="
    )
    rng = np.random.default_rng(int(alpha * 100 + beta))
    max_n = 10
    max_m = 2 * max_n - 2
    p_mat = torch.tensor(
        rng.beta(alpha, beta, size=(max_m, max_m)), dtype=torch.float32
    )

    train_f_mats: list[torch.Tensor] = []
    test_f_mats: list[torch.Tensor] = []
    for n in range(3, max_n + 1):
        for _ in range(samples_per_tip):
            f_mat = ref_fm.sample_heterochronous_f_matrix_from_probability_matrix(
                n, p_mat, seed=int(rng.integers(0, 2**31 - 1))
            )
            train_f_mats.append(f_mat)
        for _ in range(test_per_tip):
            f_mat = ref_fm.sample_heterochronous_f_matrix_from_probability_matrix(
                n, p_mat, seed=int(rng.integers(0, 2**31 - 1))
            )
            test_f_mats.append(f_mat)

    train_seqs = [f_matrix_to_events(m, isochronous=False) for m in train_f_mats]
    test_seqs = [f_matrix_to_events(m, isochronous=False) for m in test_f_mats]

    gt_test_nll = _beta_exact_nll(test_f_mats, p_mat)
    print(f"  Ground truth exact test NLL: {gt_test_nll:.4f}")

    rows: list[dict] = [{"model": "ground_truth", "test_nll": round(gt_test_nll, 4)}]

    # Reference cell-level lexicographic transformers
    ref_specs = [
        (
            ModelType.XF_SHARED_SHARED_VT,
            {"d_model": 32, "num_heads": 4, "num_layers": 2, "dropout": 0.0},
        ),
        (
            ModelType.XF_BINARY_VT,
            {"d_model": 32, "num_heads": 4, "num_layers": 2, "dropout": 0.0},
        ),
    ]
    for mt, kwargs in ref_specs if run_ref else []:
        r = _train_ref_cell_model(
            mt,
            kwargs,
            train_f_mats,
            test_f_mats,
            max_n=max_n,
            epochs=epochs,
            batch_size=256,
            lr=5e-3,
            device=device,
            seed=0,
        )
        rows.append(r)
        print(f"  {r}")

    # FARMRATS-Pointer
    ptr_res, _ = _train_pointer(
        "farmrats_pointer_d64_L3",
        PointerConfig(isochronous=False, d_model=64, num_heads=4, num_layers=3),
        train_seqs,
        test_seqs,
        train_cfg=TrainConfig(
            epochs=epochs,
            batch_size=256,
            lr=3e-3,
            weight_decay=1e-4,
            seed=0,
            device=str(device),
        ),
    )
    rows.append(ptr_res)
    print(f"  {ptr_res}")
    return {
        "name": f"beta_a{alpha}_b{beta}",
        "n_train": len(train_seqs),
        "n_test": len(test_seqs),
        "results": rows,
    }


def run_grape_benchmark(
    *,
    device: torch.device,
    n_train: int = 8000,
    n_test: int = 2000,
    epochs: int = 120,
    run_ref: bool = True,
    heatmap_dir: Path | None = None,
) -> dict:
    """Grape-bunch benchmark (grape_count=30, shoulder_count=5)."""
    print("\n=== Benchmark: Grape-Bunch (grapes=30, shoulders=5) ===")
    f_mats, probs = sample_grape_bunch_f_mats(30, 5, n_train + n_test, seed=42)
    train_f_mats = list(f_mats[:n_train])
    test_f_mats = list(f_mats[n_train:])
    test_probs = probs[n_train:]

    train_seqs = [f_matrix_to_events(m, isochronous=False) for m in train_f_mats]
    test_seqs = [f_matrix_to_events(m, isochronous=False) for m in test_f_mats]
    max_n = max(s.n_tips for s in train_seqs + test_seqs)

    # Exact conditional ground truth: log P(F | n) = log P(F) - log P(n)
    pmf = tip_count_pmf(30, 5)
    log_p_n = torch.tensor(
        [pmf[s.n_tips] for s in test_seqs], dtype=torch.float64
    ).log()
    gt_cond_nll = float((-(test_probs.to(torch.float64).log() - log_p_n)).mean().item())
    print(
        f"  max_n={max_n}, Ground truth exact conditional test NLL: {gt_cond_nll:.4f}"
    )

    rows: list[dict] = [
        {"model": "ground_truth_cond", "test_nll": round(gt_cond_nll, 4)}
    ]

    if run_ref:
        for mt, kwargs in [
            (
                ModelType.XF_SHARED_SHARED_VT,
                {"d_model": 16, "num_heads": 4, "num_layers": 2, "dropout": 0.0},
            ),
            (
                ModelType.XF_BINARY_VT,
                {"d_model": 16, "num_heads": 4, "num_layers": 2, "dropout": 0.0},
            ),
        ]:
            r = _train_ref_cell_model(
                mt,
                kwargs,
                train_f_mats,
                test_f_mats,
                max_n=max_n,
                epochs=epochs,
                batch_size=64,
                lr=5e-3,
                device=device,
                seed=0,
            )
            rows.append(r)
            print(f"  {r}")

    ptr_res, ptr_model = _train_pointer(
        "farmrats_pointer_d64_L3",
        PointerConfig(isochronous=False, d_model=64, num_heads=4, num_layers=3),
        train_seqs,
        test_seqs,
        train_cfg=TrainConfig(
            epochs=epochs,
            batch_size=128,
            lr=3e-3,
            weight_decay=1e-4,
            seed=0,
            device=str(device),
        ),
    )
    rows.append(ptr_res)
    print(f"  {ptr_res}")

    if heatmap_dir is not None:
        grids = compute_diagnostic_grids(ptr_model, test_seqs[:500])
        plot_diagnostic_heatmaps(
            grids,
            title_prefix="Grape-bunch — ",
            save_path=heatmap_dir / "grape_bunch_diagnostics.png",
        )

    return {
        "name": "grape_bunch_30_5",
        "max_n": max_n,
        "n_train": n_train,
        "n_test": n_test,
        "results": rows,
    }


def run_bcell_benchmark(
    label: str,
    csv_path: Path,
    *,
    device: torch.device,
    min_tips: int = 3,
    max_tips: int = 50,
    epochs: int = 60,
    run_ref: bool = True,
    ref_epochs: int = 20,
    heatmap_dir: Path | None = None,
) -> dict:
    """Empirical human B-cell tree benchmark (Wyatt/Jaffe or Tang, n in [3, 50])."""
    print(
        f"\n=== Benchmark: {label} ({csv_path.name}, n in [{min_tips}, {max_tips}]) ==="
    )
    df = pd.read_csv(csv_path)
    rng = np.random.default_rng(12345)

    # Parse directly to EventSequences using pure-Python newick_to_events (no F-matrix detour!)
    seqs: list[EventSequence] = []
    for nwk in df["newick"]:
        seq = newick_to_events(nwk, clip_root_name="naive", rng=rng)
        if min_tips <= seq.n_tips <= max_tips:
            seqs.append(seq)

    # Deterministic 80/20 split
    perm = rng.permutation(len(seqs))
    split = int(0.8 * len(seqs))
    train_seqs = [seqs[int(i)] for i in perm[:split]]
    test_seqs = [seqs[int(i)] for i in perm[split:]]
    actual_max_n = max(s.n_tips for s in seqs)
    print(
        f"  Loaded {len(seqs)} trees (train={len(train_seqs)}, test={len(test_seqs)}, max_n={actual_max_n})"
    )

    rows: list[dict] = []

    if run_ref:
        train_f_mats = [events_to_f_matrix(s, dtype=torch.float32) for s in train_seqs]
        test_f_mats = [events_to_f_matrix(s, dtype=torch.float32) for s in test_seqs]
        for mt, kwargs in [
            (
                ModelType.XF_SHARED_SHARED_VT,
                {"d_model": 16, "num_heads": 4, "num_layers": 2, "dropout": 0.0},
            ),
            (
                ModelType.XF_BINARY_VT,
                {"d_model": 16, "num_heads": 4, "num_layers": 2, "dropout": 0.0},
            ),
        ]:
            r = _train_ref_cell_model(
                mt,
                kwargs,
                train_f_mats,
                test_f_mats,
                max_n=actual_max_n,
                epochs=ref_epochs,
                batch_size=32,
                lr=5e-3,
                device=device,
                seed=0,
            )
            rows.append(r)
            print(f"  {r}")

    ptr_res, ptr_model = _train_pointer(
        "farmrats_pointer_d64_L3",
        PointerConfig(
            isochronous=False, d_model=64, num_heads=4, num_layers=3, dropout=0.05
        ),
        train_seqs,
        test_seqs,
        train_cfg=TrainConfig(
            epochs=epochs,
            batch_size=128,
            lr=3e-3,
            weight_decay=1e-4,
            seed=0,
            device=str(device),
        ),
    )
    rows.append(ptr_res)
    print(f"  {ptr_res}")

    grids: DiagnosticGrids | None = None
    if heatmap_dir is not None:
        grids = compute_diagnostic_grids(ptr_model, test_seqs)
        plot_diagnostic_heatmaps(
            grids,
            title_prefix=f"{label} — ",
            min_count=5,
            max_rank=min(50, 2 * actual_max_n - 2),
            save_path=heatmap_dir / f"{label.lower()}_diagnostics.png",
        )

    return (
        {
            "name": label,
            "n_train": len(train_seqs),
            "n_test": len(test_seqs),
            "max_n": actual_max_n,
            "results": rows,
        },
        grids,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Empirical NLL parity benchmarks (Check 3)"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out", type=Path, default=Path("results/nll_parity.json"))
    parser.add_argument("--heatmaps", type=Path, default=Path("results/heatmaps"))
    parser.add_argument(
        "--skip-ref-bcell",
        action="store_true",
        help="Skip training slow cell-level models on n<=50 B-cell datasets",
    )
    parser.add_argument(
        "--skip-ref-beta",
        action="store_true",
        help="Skip training cell-level models on Beta-Bernoulli",
    )
    parser.add_argument(
        "--skip-ref-grapes",
        action="store_true",
        help="Skip training slow cell-level models on grape-bunch",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        choices=["beta", "grapes", "jaffe", "tang"],
        help="Run only selected benchmarks",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    selected = set(args.only) if args.only else {"beta", "grapes", "jaffe", "tang"}
    all_results: list[dict] = []

    if "beta" in selected:
        for a, b in ((1.0, 1.0), (10.0, 1.0)):
            all_results.append(
                run_beta_benchmark(a, b, device=device, run_ref=not args.skip_ref_beta)
            )

    if "grapes" in selected:
        all_results.append(
            run_grape_benchmark(
                device=device,
                run_ref=not args.skip_ref_grapes,
                heatmap_dir=args.heatmaps,
            )
        )

    data_dir = Path("/fh/fast/matsen_e/shared/farmrats/data")
    jaffe_grids: DiagnosticGrids | None = None
    tang_grids: DiagnosticGrids | None = None
    if "jaffe" in selected:
        wyatt_csv = (
            data_dir
            / "wyatt-10x-1p5m_fs-all-UnmutInv_paired-merged_trees_2024-11-22.csv"
        )
        if wyatt_csv.exists():
            res_j, jaffe_grids = run_bcell_benchmark(
                "Wyatt_Jaffe",
                wyatt_csv,
                device=device,
                run_ref=not args.skip_ref_bcell,
                heatmap_dir=args.heatmaps,
            )
            all_results.append(res_j)
    if "tang" in selected:
        tang_csv = data_dir / "tang-deepshm-prod-UnmutInv_igh_trees_2024-08-08.csv"
        if tang_csv.exists():
            res_t, tang_grids = run_bcell_benchmark(
                "Tang",
                tang_csv,
                device=device,
                run_ref=not args.skip_ref_bcell,
                heatmap_dir=args.heatmaps,
            )
            all_results.append(res_t)

    if jaffe_grids is not None and tang_grids is not None and args.heatmaps is not None:
        comp_dir = args.heatmaps / "jaffe_vs_tang"
        plot_dataset_comparison_heatmaps(
            jaffe_grids,
            tang_grids,
            label_left="Jaffe",
            label_right="Tang",
            min_count=10,
            max_rank=50,
            save_dir=comp_dir,
        )
        print(f"Saved Jaffe vs Tang comparison heatmaps to {comp_dir}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
