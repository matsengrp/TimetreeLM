#!/usr/bin/env python3
"""Verification Check 4: O(n^2) scaling benchmark for FARMRATS-Pointer.

Measures forward+backward peak GPU memory, training step latency, and KV-cached
sampling runtime across n in {10, 50, 200, 500} (both heterochronous and isochronous),
and compares against the cell-level lexicographic transformer where it fits in memory.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from timetreelm.events import sample_neutral
from timetreelm.model import FarmratsPointer, PointerConfig
from timetreelm.tokenizer import collate_events


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_pointer(
    n_tips: int,
    *,
    isochronous: bool,
    device: torch.device,
    d_model: int = 64,
    num_heads: int = 4,
    num_layers: int = 3,
    batch_size: int = 8,
    n_iters: int = 10,
    sample_batch: int = 4,
) -> dict:
    """Measure memory, forward/train step time, and KV-cached sampling time."""
    model = FarmratsPointer(
        PointerConfig(
            isochronous=isochronous,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
        )
    ).to(device)
    n_params = model.num_parameters()

    rng = np.random.default_rng(100 + n_tips)
    seqs = [
        sample_neutral(n_tips, isochronous=isochronous, rng=rng)
        for _ in range(batch_size)
    ]
    batch = collate_events(seqs).to(device)

    # Warmup forward + backward
    model.train()
    for _ in range(2):
        loss = -model(batch).mean()
        loss.backward()
        model.zero_grad(set_to_none=True)
    _sync(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Timed forward+backward (training step)
    t0 = time.perf_counter()
    for _ in range(n_iters):
        loss = -model(batch).mean()
        loss.backward()
        model.zero_grad(set_to_none=True)
    _sync(device)
    train_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else 0.0
    )

    # Timed forward-only (eval)
    model.eval()
    with torch.no_grad():
        _ = model(batch)
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = model(batch)
        _sync(device)
    fwd_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

    # Timed KV-cached sampling
    n_sample_runs = 3 if n_tips >= 200 else 5
    with torch.no_grad():
        model.sample(n_tips, n_samples=sample_batch)
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(n_sample_runs):
            model.sample(n_tips, n_samples=sample_batch)
        _sync(device)
    sample_ms_total = (time.perf_counter() - t0) * 1000.0 / n_sample_runs
    sample_ms_per_tree = sample_ms_total / sample_batch

    return {
        "n_tips": n_tips,
        "seq_len": batch.max_len,
        "isochronous": isochronous,
        "n_params": n_params,
        "batch_size": batch_size,
        "fwd_ms": round(fwd_ms, 3),
        "train_step_ms": round(train_ms, 3),
        "trees_per_sec_train": round(batch_size / (train_ms / 1000.0), 1),
        "peak_mem_mb": round(peak_mem_mb, 2),
        "kv_sample_ms_per_tree": round(sample_ms_per_tree, 3),
    }


def benchmark_cell_reference(
    n_tips: int,
    *,
    device: torch.device,
    d_model: int = 32,
    num_heads: int = 4,
    num_layers: int = 2,
    batch_size: int = 8,
    n_iters: int = 5,
) -> dict:
    """Measure the reference cell-level lexicographic transformer; record OOM on CUDA."""
    seq_len_cell = (n_tips - 2) * (2 * n_tips - 1)
    # Only a CUDA allocation failure is caught below; on CPU a large n would
    # exhaust host memory instead, so keep the old size limit there.
    if device.type != "cuda" and n_tips > 60:
        return {
            "n_tips": n_tips,
            "cell_seq_len": seq_len_cell,
            "status": "skipped on CPU (O(n^4) attention)",
        }

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            from farmrats.factory import create_model
            from farmrats.model_types import ModelType, Traversal
        from timetreelm.shim import events_to_f_matrix
    except ImportError:
        return {
            "n_tips": n_tips,
            "cell_seq_len": seq_len_cell,
            "status": "skipped (farmrats reference package not installed)",
        }

    model = create_model(
        ModelType.XF_SHARED_SHARED_VT,
        n_tips=n_tips,
        isochronous=False,
        traversal=Traversal.LEXICOGRAPHIC,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        dropout=0.0,
    ).to(device)

    rng = np.random.default_rng(200 + n_tips)
    seqs = [
        sample_neutral(n_tips, isochronous=False, rng=rng) for _ in range(batch_size)
    ]
    f_mats = torch.stack([events_to_f_matrix(s, dtype=torch.float32) for s in seqs]).to(
        device
    )

    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        for _ in range(2):
            loss = -model(f_mats).mean()
            loss.backward()
            model.zero_grad(set_to_none=True)
        _sync(device)

        t0 = time.perf_counter()
        for _ in range(n_iters):
            loss = -model(f_mats).mean()
            loss.backward()
            model.zero_grad(set_to_none=True)
        _sync(device)
    except torch.OutOfMemoryError:
        peak = torch.cuda.max_memory_allocated(device) / (1024**2)
        del model, f_mats
        torch.cuda.empty_cache()
        return {
            "n_tips": n_tips,
            "cell_seq_len": seq_len_cell,
            "peak_mem_mb_before_oom": round(peak, 2),
            "status": "out of memory",
        }
    train_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else 0.0
    )

    return {
        "n_tips": n_tips,
        "cell_seq_len": seq_len_cell,
        "n_params": sum(p.numel() for p in model.parameters()),
        "train_step_ms": round(train_ms, 3),
        "peak_mem_mb": round(peak_mem_mb, 2),
        "status": "ok",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FARMRATS-Pointer O(n^2) scaling benchmark"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--ns",
        type=int,
        nargs="+",
        default=[10, 50, 200, 500],
        help="Leaf counts to benchmark",
    )
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--skip-cell", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    ns = list(args.ns)

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print(f"Device: {device} ({gpu_name})")
    print(
        f"\n=== FARMRATS2 (heterochronous, d_model={args.d_model}, {args.num_layers} layers, 4 heads, batch={args.batch_size}) ==="
    )
    header = f"{'n':>5} {'L=2n-3':>7} {'Fwd(ms)':>9} {'Train(ms)':>10} {'Trees/s':>9} {'PeakMB':>9} {'Sample(ms/tree)':>16}"
    print(header)
    print("-" * len(header))

    het_results = []
    for n in ns:
        n_iters = 5 if n >= 1000 else 10
        sample_batch = 2 if n >= 1000 else 4
        res = benchmark_pointer(
            n,
            isochronous=False,
            device=device,
            d_model=args.d_model,
            num_layers=args.num_layers,
            batch_size=args.batch_size,
            n_iters=n_iters,
            sample_batch=sample_batch,
        )
        het_results.append(res)
        print(
            f"{res['n_tips']:>5} {res['seq_len']:>7} {res['fwd_ms']:>9.2f} "
            f"{res['train_step_ms']:>10.2f} {res['trees_per_sec_train']:>9.1f} "
            f"{res['peak_mem_mb']:>9.1f} {res['kv_sample_ms_per_tree']:>16.2f}"
        )

    # Empirical scaling exponent between n=50 (or first >=50) and largest n
    large_rows = [r for r in het_results if r["n_tips"] >= 50]
    if len(large_rows) >= 2:
        r_lo, r_hi = large_rows[0], large_rows[-1]
        log_ratio = math.log(r_hi["n_tips"] / r_lo["n_tips"])
        mem_exp = (
            math.log(r_hi["peak_mem_mb"] / max(r_lo["peak_mem_mb"], 1e-6)) / log_ratio
            if r_lo["peak_mem_mb"] > 0
            else float("nan")
        )
        time_exp = math.log(r_hi["train_step_ms"] / r_lo["train_step_ms"]) / log_ratio
        samp_exp = (
            math.log(r_hi["kv_sample_ms_per_tree"] / r_lo["kv_sample_ms_per_tree"])
            / log_ratio
        )
        print(
            f"\nScaling exponents (n={r_lo['n_tips']} -> {r_hi['n_tips']}): "
            f"peak_mem ~ n^{mem_exp:.2f}, train_step ~ n^{time_exp:.2f}, kv_sample ~ n^{samp_exp:.2f}"
        )

    cell_results = []
    if not args.skip_cell:
        print(
            "\n=== Reference Cell-Level Lexicographic Transformer (d_model=32, 2 layers, batch=8) ==="
        )
        for n in ns:
            res = benchmark_cell_reference(n, device=device)
            cell_results.append(res)
            print(" ", res)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "gpu_name": gpu_name,
                    "d_model": args.d_model,
                    "num_layers": args.num_layers,
                    "batch_size": args.batch_size,
                    "pointer_het": het_results,
                    "cell_ref_het": cell_results,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
