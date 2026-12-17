"""Diagnostic lower-triangular heatmaps for FARMRATS-Pointer (Section 4.3).

Computes all three diagnostic grids on the same (i, j) lower-triangular layout:
1. Direct parent-attachment probabilities q_phi(a_i = j | s_{<i}) off the diagonal
   and r_phi(e_i = -1 | s_{<i}, a_i) on the diagonal.
2. Neutral log-ratio log(q_phi(a_i = j | s_{<i}) / q^neut(a_i = j | s_{<i})) averaged
   over active pairs (D_{i-1,j} >= 1) — identically zero for all neutral processes.
3. Hazard-recovered cell-level probabilities p_{phi,i,j} and log P_phi(F_{i,j}|F_{<(i,j)})
   on non-trivial cells N(F), reproducing cell-level F-matrix heatmaps via Eq. (13).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from timetreelm.events import EventSequence
from timetreelm.hazards import q_to_cell_hazards
from timetreelm.model import FarmratsPointer
from timetreelm.tokenizer import collate_events


@dataclass
class DiagnosticGrids:
    """Aggregated lower-triangular diagnostic arrays of shape (max_m, max_m)."""

    mean_q_and_r: np.ndarray
    mean_neutral_log_ratio: np.ndarray
    mean_cell_p_lower: np.ndarray
    mean_cell_log_prob: np.ndarray
    active_counts: np.ndarray
    nontrivial_counts: np.ndarray


@torch.no_grad()
def compute_diagnostic_grids(
    model: FarmratsPointer,
    sequences: list[EventSequence],
    *,
    batch_size: int = 128,
    max_m: int | None = None,
) -> DiagnosticGrids:
    """Compute aggregated event-level and hazard-recovered cell-level diagnostics."""
    if not sequences:
        raise ValueError("sequences must be non-empty")
    if any(seq.isochronous != model.isochronous for seq in sequences):
        raise ValueError("All sequences must match model.isochronous")

    m_dim = max(seq.m for seq in sequences) if max_m is None else max_m
    if m_dim < max(seq.m for seq in sequences):
        raise ValueError(f"max_m={m_dim} is smaller than maximum sequence m in dataset")

    sum_q_r = np.zeros((m_dim, m_dim), dtype=np.float64)
    sum_log_ratio = np.zeros((m_dim, m_dim), dtype=np.float64)
    active_counts = np.zeros((m_dim, m_dim), dtype=np.int64)

    sum_cell_p = np.zeros((m_dim, m_dim), dtype=np.float64)
    sum_cell_lp = np.zeros((m_dim, m_dim), dtype=np.float64)
    nontriv_counts = np.zeros((m_dim, m_dim), dtype=np.int64)

    was_training = model.training
    model.eval()
    device = model.current_device()

    for start in range(0, len(sequences), batch_size):
        chunk = sequences[start : start + batch_size]
        batch = collate_events(chunk, depth_norm=model.config.depth_norm).to(device)
        if batch.max_len == 0:
            continue

        ptr_logits, diag_logits = model.forward_distributions(batch)
        L = batch.max_len

        safe_logits = torch.where(
            batch.step_mask.unsqueeze(-1), ptr_logits, torch.zeros_like(ptr_logits)
        )
        q_probs = F.softmax(safe_logits.to(torch.float64), dim=-1)  # (B, L, L)
        active = (batch.open_before > 0) & batch.step_mask.unsqueeze(-1)  # (B, L, L)

        # Neutral q^neut = D_{i-1,j} / F_{i-1,i-1}
        d_f64 = batch.open_before.to(torch.float64)
        n_open_f64 = batch.n_open_before.to(torch.float64).unsqueeze(-1)
        q_neut = torch.where(
            active, d_f64 / n_open_f64.clamp_min(1.0), torch.ones_like(d_f64)
        )
        safe_q = torch.where(active, q_probs.clamp_min(1e-30), torch.ones_like(q_probs))
        log_ratio = torch.where(
            active, torch.log(safe_q) - torch.log(q_neut), torch.zeros_like(q_probs)
        )

        # Accumulate off-diagonal q and neutral log-ratio at row i = t + 1, col j.
        q_masked = torch.where(active, q_probs, torch.zeros_like(q_probs))
        sum_q_r[1 : L + 1, :L] += q_masked.sum(dim=0).cpu().numpy()
        sum_log_ratio[1 : L + 1, :L] += log_ratio.sum(dim=0).cpu().numpy()
        active_counts[1 : L + 1, :L] += active.sum(dim=0).cpu().numpy()

        # Vectorized hazard recovery for off-diagonal non-trivial cells N_{off,i}(F):
        # j in A_i, j <= a_i, j < max(A_i).
        hazards = q_to_cell_hazards(q_probs, active)  # (B, L, L)
        active_int = active.to(torch.long)
        suffix_active = active_int.flip(dims=[-1]).cumsum(dim=-1).flip(dims=[-1])
        is_not_last_active = active & (suffix_active > 1)
        j_grid = torch.arange(L, device=device).view(1, 1, L)
        a_grid = batch.target_parents.unsqueeze(-1)  # (B, L, 1)
        off_nontriv = is_not_last_active & (j_grid <= a_grid)

        chosen_cell_p = torch.where(j_grid == a_grid, hazards, 1.0 - hazards)
        cell_lp = torch.where(
            off_nontriv,
            torch.log(chosen_cell_p.clamp_min(1e-30)),
            torch.zeros_like(hazards),
        )
        sum_cell_p[1 : L + 1, :L] += (
            torch.where(off_nontriv, hazards, torch.zeros_like(hazards))
            .sum(dim=0)
            .cpu()
            .numpy()
        )
        sum_cell_lp[1 : L + 1, :L] += cell_lp.sum(dim=0).cpu().numpy()
        nontriv_counts[1 : L + 1, :L] += off_nontriv.sum(dim=0).cpu().numpy()

        # Diagonal entries (heterochronous only)
        if not model.isochronous and diag_logits is not None:
            r_minus = torch.sigmoid(diag_logits.to(torch.float64))  # (B, L)
            d_mask = batch.diag_nontrivial  # (B, L)
            chosen_r = torch.where(batch.target_events == -1, r_minus, 1.0 - r_minus)
            diag_lp = torch.where(
                d_mask,
                torch.log(chosen_r.clamp_min(1e-30)),
                torch.zeros_like(r_minus),
            )
            r_sum = (
                torch.where(d_mask, r_minus, torch.zeros_like(r_minus))
                .sum(dim=0)
                .cpu()
                .numpy()
            )
            lp_sum = diag_lp.sum(dim=0).cpu().numpy()
            cnt = d_mask.sum(dim=0).cpu().numpy()
            diag_idx = np.arange(1, L + 1)
            sum_q_r[diag_idx, diag_idx] += r_sum
            active_counts[diag_idx, diag_idx] += cnt
            sum_cell_p[diag_idx, diag_idx] += r_sum
            sum_cell_lp[diag_idx, diag_idx] += lp_sum
            nontriv_counts[diag_idx, diag_idx] += cnt

    if was_training:
        model.train()

    def _safe_mean(numer: np.ndarray, denom: np.ndarray) -> np.ndarray:
        out = np.full_like(numer, np.nan, dtype=np.float64)
        valid = denom > 0
        out[valid] = numer[valid] / denom[valid]
        return out

    # Off-diagonal neutral log-ratio only (diagonal is NaN by definition).
    off_active_counts = active_counts.copy()
    np.fill_diagonal(off_active_counts, 0)

    return DiagnosticGrids(
        mean_q_and_r=_safe_mean(sum_q_r, active_counts),
        mean_neutral_log_ratio=_safe_mean(sum_log_ratio, off_active_counts),
        mean_cell_p_lower=_safe_mean(sum_cell_p, nontriv_counts),
        mean_cell_log_prob=_safe_mean(sum_cell_lp, nontriv_counts),
        active_counts=active_counts,
        nontrivial_counts=nontriv_counts,
    )


def _mask_low_count(grid: np.ndarray, counts: np.ndarray, min_count: int) -> np.ndarray:
    """Mask entries with fewer than min_count observations as NaN."""
    out = np.array(grid, dtype=np.float64, copy=True)
    out[counts < min_count] = np.nan
    return out


def plot_diagnostic_heatmaps(
    grids: DiagnosticGrids,
    *,
    title_prefix: str = "",
    min_count: int = 1,
    max_rank: int | None = None,
    save_path: str | Path | None = None,
):
    """Plot all four lower-triangular diagnostic heatmaps for a single dataset.

    Panels:
    1. Direct pointer probability q_phi(a_i = j | s_{<i}) & diagonal r_phi(e_i = -1)
    2. Neutral-deviation log-ratio log(q_phi / q^neut) (white = 0 at neutrality)
    3. Hazard-recovered cell conditional probability p_{phi,i,j} (main.tex Fig. cond_prob)
    4. Hazard-recovered cell log-likelihood log P_phi(F_{i,j} | F_{<(i,j)}) (main.tex Fig. likelihood)
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    s = slice(None, max_rank)
    q_r = _mask_low_count(
        grids.mean_q_and_r[s, s], grids.active_counts[s, s], min_count
    )
    off_counts = grids.active_counts[s, s].copy()
    np.fill_diagonal(off_counts, 0)
    log_rat = _mask_low_count(grids.mean_neutral_log_ratio[s, s], off_counts, min_count)
    cell_p = _mask_low_count(
        grids.mean_cell_p_lower[s, s], grids.nontrivial_counts[s, s], min_count
    )
    cell_lp = _mask_low_count(
        grids.mean_cell_log_prob[s, s], grids.nontrivial_counts[s, s], min_count
    )

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)

    cmap_prob = plt.get_cmap("viridis").with_extremes(bad="white")
    cmap_div = plt.get_cmap("RdBu_r").with_extremes(bad="white")
    cmap_cell = plt.get_cmap("magma").with_extremes(bad="white")
    cmap_ll = plt.get_cmap("cividis").with_extremes(bad="white")

    # Panel 1: Direct q_phi / r_phi
    im0 = axes[0, 0].imshow(q_r, origin="upper", vmin=0.0, vmax=1.0, cmap=cmap_prob)
    axes[0, 0].set_title(f"{title_prefix}Direct $q_\\phi(a_i=j)$ & $r_\\phi(e_i=-1)$")
    axes[0, 0].set_xlabel("Parent rank $j$")
    axes[0, 0].set_ylabel("Event step $i$")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)

    # Panel 2: Neutral-deviation log-ratio (centered at 0 = white)
    finite_lr = log_rat[np.isfinite(log_rat)]
    vmax_lr = float(np.percentile(np.abs(finite_lr), 99)) if finite_lr.size > 0 else 1.0
    vmax_lr = max(vmax_lr, 1e-3)
    im1 = axes[0, 1].imshow(
        log_rat,
        origin="upper",
        norm=TwoSlopeNorm(vmin=-vmax_lr, vcenter=0.0, vmax=vmax_lr),
        cmap=cmap_div,
    )
    axes[0, 1].set_title(
        f"{title_prefix}Neutral deviation $\\log(q_\\phi / q^{{\\mathrm{{neut}}}})$"
    )
    axes[0, 1].set_xlabel("Parent rank $j$")
    axes[0, 1].set_ylabel("Event step $i$")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

    # Panel 3: Hazard-recovered cell p_{phi,i,j}
    im2 = axes[1, 0].imshow(cell_p, origin="upper", vmin=0.0, vmax=1.0, cmap=cmap_cell)
    axes[1, 0].set_title(
        f"{title_prefix}Cell hazard $p_{{\\phi,i,j}} = P(F_{{i,j}}=L \\mid F_{{<(i,j)}})$"
    )
    axes[1, 0].set_xlabel("Column $j$")
    axes[1, 0].set_ylabel("Row $i$")
    fig.colorbar(im2, ax=axes[1, 0], fraction=0.046, pad=0.04)

    # Panel 4: Hazard-recovered cell log-likelihood
    finite_ll = cell_lp[np.isfinite(cell_lp)]
    vmin_ll = float(np.percentile(finite_ll, 2)) if finite_ll.size > 0 else -1.5
    im3 = axes[1, 1].imshow(
        cell_lp, origin="upper", vmin=vmin_ll, vmax=0.0, cmap=cmap_ll
    )
    axes[1, 1].set_title(
        f"{title_prefix}Cell log-likelihood $\\log P_\\phi(F_{{i,j}} \\mid F_{{<(i,j)}})$"
    )
    axes[1, 1].set_xlabel("Column $j$")
    axes[1, 1].set_ylabel("Row $i$")
    fig.colorbar(im3, ax=axes[1, 1], fraction=0.046, pad=0.04)

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")

    return fig, axes


def plot_dataset_comparison_heatmaps(
    grids_left: DiagnosticGrids,
    grids_right: DiagnosticGrids,
    *,
    label_left: str = "Jaffe",
    label_right: str = "Tang",
    min_count: int = 5,
    max_rank: int | None = None,
    save_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Render side-by-side comparison heatmaps matching main.tex + pointer diagnostics.

    Produces four paired figures (left vs right on shared color scales):
    - direct_pointer.{png,pdf}: q_phi(a_i = j | s_{<i}) and r_phi(e_i = -1 | s_{<i}, a_i)
    - neutral_deviation.{png,pdf}: log(q_phi / q^neut) centered at 0 (white)
    - cell_cond_prob.{png,pdf}: hazard-recovered p_{phi,i,j} (matching main.tex)
    - cell_log_likelihood.{png,pdf}: hazard-recovered log P_phi(F_{i,j}|F_{<(i,j)})
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    s = slice(None, max_rank)

    def _prep(
        g: DiagnosticGrids,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q_r = _mask_low_count(g.mean_q_and_r[s, s], g.active_counts[s, s], min_count)
        off_c = g.active_counts[s, s].copy()
        np.fill_diagonal(off_c, 0)
        lr = _mask_low_count(g.mean_neutral_log_ratio[s, s], off_c, min_count)
        cp = _mask_low_count(
            g.mean_cell_p_lower[s, s], g.nontrivial_counts[s, s], min_count
        )
        cl = _mask_low_count(
            g.mean_cell_log_prob[s, s], g.nontrivial_counts[s, s], min_count
        )
        return q_r, lr, cp, cl

    q_l, lr_l, cp_l, cl_l = _prep(grids_left)
    q_r, lr_r, cp_r, cl_r = _prep(grids_right)

    finite_lr = np.concatenate([lr_l[np.isfinite(lr_l)], lr_r[np.isfinite(lr_r)]])
    vmax_lr = float(np.percentile(np.abs(finite_lr), 99)) if finite_lr.size > 0 else 1.0
    vmax_lr = max(vmax_lr, 1e-3)

    finite_cl = np.concatenate([cl_l[np.isfinite(cl_l)], cl_r[np.isfinite(cl_r)]])
    vmin_cl = float(np.percentile(finite_cl, 2)) if finite_cl.size > 0 else -1.5

    specs = [
        (
            "direct_pointer",
            q_l,
            q_r,
            "Direct $q_\\phi(a_i=j \\mid s_{<i})$ & $r_\\phi(e_i=-1 \\mid s_{<i}, a_i)$",
            "viridis",
            {"vmin": 0.0, "vmax": 1.0},
            "Parent rank $j$",
            "Event step $i$",
        ),
        (
            "neutral_deviation",
            lr_l,
            lr_r,
            "Neutral deviation $\\log(q_\\phi / q^{\\mathrm{neut}})$",
            "RdBu_r",
            {"norm": TwoSlopeNorm(vmin=-vmax_lr, vcenter=0.0, vmax=vmax_lr)},
            "Parent rank $j$",
            "Event step $i$",
        ),
        (
            "cell_cond_prob",
            cp_l,
            cp_r,
            "Cell conditional probability $p_{\\phi,i,j} = P(F_{i,j}=L_F \\mid F_{<(i,j)})$",
            "magma",
            {"vmin": 0.0, "vmax": 1.0},
            "Column $j$",
            "Row $i$",
        ),
        (
            "cell_log_likelihood",
            cl_l,
            cl_r,
            "Cell log-likelihood $\\log P_\\phi(F_{i,j} \\mid F_{<(i,j)})$",
            "cividis",
            {"vmin": vmin_cl, "vmax": 0.0},
            "Column $j$",
            "Row $i$",
        ),
    ]

    saved: dict[str, Path] = {}
    for key, arr_l, arr_r, suptitle, cmap_name, im_kwargs, xlabel, ylabel in specs:
        cmap = plt.get_cmap(cmap_name).with_extremes(bad="white")
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), constrained_layout=True)
        for ax, arr, lbl in [
            (axes[0], arr_l, label_left),
            (axes[1], arr_r, label_right),
        ]:
            im = ax.imshow(arr, origin="upper", cmap=cmap, **im_kwargs)
            ax.set_title(lbl)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
        fig.suptitle(suptitle)
        fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
        if save_dir is not None:
            out_dir = Path(save_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            png_path = out_dir / f"{key}.png"
            pdf_path = out_dir / f"{key}.pdf"
            fig.savefig(png_path, dpi=150, bbox_inches="tight")
            fig.savefig(pdf_path, bbox_inches="tight")
            saved[key] = png_path
        plt.close(fig)

    return saved
