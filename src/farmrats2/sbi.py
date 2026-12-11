"""Simulation-Based Inference (NLE) training, recovery, multi-K pooling, and calibration.

Implements Step 1-2 inference and Stage 0 diagnostics from sbi_direction.tex:
- Amortized conditional NLE training on simulated (seq, theta) pairs
- Exact multi-tree log-likelihood aggregation ell_phi(theta; D) = sum_k log P_phi(s_k | n_k, theta)
- Gradient-based surrogate MLE (multi-start Adam / L-BFGS)
- Exact 1D and 2D grid Bayesian posterior quadrature (mean, MAP, credible intervals)
- Bartlett score calibration check (Eq. 11 of sbi_direction.tex)
- Multi-K Simulation-Based Calibration (SBC) rank uniformity diagnostics
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from farmrats2.conditional import ConditionalFarmratsPointer
from farmrats2.events import EventSequence
from farmrats2.tokenizer import (
    DepthNorm,
    EventBatch,
    TokenizedEventExample,
    collate_events,
    prepare_event_example,
)
from farmrats2.training import TrainConfig, TrainResult, resolve_device


class ConditionalEventDataset(Dataset[tuple[TokenizedEventExample, np.ndarray, int]]):
    """Dataset of pre-tokenized (EventSequence, theta, model_id) training pairs."""

    def __init__(
        self,
        sequences: list[EventSequence],
        thetas: np.ndarray,
        model_ids: np.ndarray | None = None,
        *,
        depth_norm: DepthNorm = "log2",
    ) -> None:
        if len(sequences) == 0:
            raise ValueError("ConditionalEventDataset requires at least one sequence")
        theta_arr = np.asarray(thetas, dtype=np.float32)
        if theta_arr.ndim == 1:
            theta_arr = theta_arr[:, None]
        if theta_arr.shape[0] != len(sequences):
            raise ValueError(
                f"len(sequences)={len(sequences)} != len(thetas)={theta_arr.shape[0]}"
            )
        self.examples = [
            prepare_event_example(seq, depth_norm=depth_norm) for seq in sequences
        ]
        self.thetas = theta_arr
        self.model_ids = (
            np.zeros(len(sequences), dtype=np.int64)
            if model_ids is None
            else np.asarray(model_ids, dtype=np.int64)
        )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> tuple[TokenizedEventExample, np.ndarray, int]:
        return self.examples[idx], self.thetas[idx], int(self.model_ids[idx])


def collate_conditional_events(
    items: list[tuple[TokenizedEventExample, np.ndarray, int]],
) -> tuple[EventBatch, torch.Tensor, torch.Tensor]:
    examples = [it[0] for it in items]
    thetas = torch.from_numpy(np.stack([it[1] for it in items], axis=0))
    model_ids = torch.tensor([it[2] for it in items], dtype=torch.long)
    return collate_events(examples), thetas, model_ids


@torch.no_grad()
def evaluate_conditional_nll(
    model: ConditionalFarmratsPointer,
    dataset: ConditionalEventDataset,
    *,
    batch_size: int = 256,
    device: str | torch.device | None = None,
) -> float:
    dev = model.current_device() if device is None else torch.device(device)
    if model.current_device() != dev:
        model.to(dev)
    was_training = model.training
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_conditional_events,
    )
    total_nll = 0.0
    total_count = 0
    for batch, theta, mid in loader:
        batch = batch.to(dev)
        theta = theta.to(dev)
        mid = mid.to(dev) if model.config.num_models > 1 else None
        total_nll += float((-model(batch, theta, model_id=mid)).sum().item())
        total_count += batch.batch_size
    if was_training:
        model.train()
    return total_nll / total_count


def train_conditional_pointer(
    model: ConditionalFarmratsPointer,
    train_seqs: list[EventSequence],
    train_thetas: np.ndarray,
    *,
    val_seqs: list[EventSequence] | None = None,
    val_thetas: np.ndarray | None = None,
    train_model_ids: np.ndarray | None = None,
    val_model_ids: np.ndarray | None = None,
    config: TrainConfig | None = None,
) -> TrainResult:
    """Train ConditionalFarmratsPointer by amortized conditional maximum likelihood."""
    cfg = TrainConfig() if config is None else config
    if cfg.seed is not None:
        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)

    dev = resolve_device(cfg.device)
    model.to(dev)

    train_ds = ConditionalEventDataset(
        train_seqs, train_thetas, train_model_ids, depth_norm=model.config.depth_norm
    )
    # Standardize theta internally from the training proposal distribution.
    mean = torch.from_numpy(train_ds.thetas.mean(axis=0))
    std = torch.from_numpy(train_ds.thetas.std(axis=0)).clamp_min(1e-6)
    model.set_theta_normalization(mean, std)

    val_ds: ConditionalEventDataset | None = None
    if val_seqs is not None and val_thetas is not None:
        val_ds = ConditionalEventDataset(
            val_seqs, val_thetas, val_model_ids, depth_norm=model.config.depth_norm
        )

    gen = torch.Generator()
    if cfg.seed is not None:
        gen.manual_seed(cfg.seed)

    loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collate_conditional_events,
        generator=gen,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))
        if cfg.scheduler == "cosine"
        else None
    )

    train_hist: list[float] = []
    val_hist: list[float] = []
    best_val: float | None = None
    best_state: dict[str, torch.Tensor] | None = None

    t0 = time.perf_counter()
    for _ in range(cfg.epochs):
        model.train()
        ep_loss = 0.0
        n_seen = 0
        for batch, theta, mid in loader:
            batch = batch.to(dev)
            theta = theta.to(dev)
            mid_in = mid.to(dev) if model.config.num_models > 1 else None
            optimizer.zero_grad(set_to_none=True)
            loss = -model(batch, theta, model_id=mid_in).mean()
            loss.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            ep_loss += float(loss.item()) * batch.batch_size
            n_seen += batch.batch_size
        if scheduler is not None:
            scheduler.step()
        train_hist.append(ep_loss / n_seen)

        if val_ds is not None:
            val_nll = evaluate_conditional_nll(
                model, val_ds, batch_size=max(256, cfg.batch_size), device=dev
            )
            val_hist.append(val_nll)
            if best_val is None or val_nll < best_val:
                best_val = val_nll
                if cfg.restore_best:
                    best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)

    return TrainResult(
        train_nll_history=train_hist,
        val_nll_history=val_hist,
        best_val_nll=best_val,
        elapsed_seconds=time.perf_counter() - t0,
    )


@torch.no_grad()
def multi_tree_log_likelihood_grid(
    model: ConditionalFarmratsPointer,
    observed_seqs: list[EventSequence],
    theta_grid: np.ndarray,
    *,
    model_id: int = 0,
    tree_chunk: int = 128,
) -> np.ndarray:
    """Evaluate sum_{k=1}^K log P_phi(s_k | n_k, M, theta) for every theta in theta_grid.

    Args:
        model: Trained ConditionalFarmratsPointer (frozen in eval mode).
        observed_seqs: K independent observed ranked tree shapes.
        theta_grid: Array of shape (G, theta_dim) of candidate parameter vectors.

    Returns:
        float64 array of shape (G,) containing aggregated log-likelihoods.
    """
    grid_arr = np.asarray(theta_grid, dtype=np.float32)
    if grid_arr.ndim == 1:
        grid_arr = grid_arr[:, None]
    n_grid = grid_arr.shape[0]
    device = model.current_device()
    dtype = model.current_dtype()
    model.eval()

    total_ll = np.zeros(n_grid, dtype=np.float64)
    grid_t = torch.from_numpy(grid_arr).to(device=device, dtype=dtype)
    mid_t = (
        torch.full((1,), model_id, device=device, dtype=torch.long)
        if model.config.num_models > 1
        else None
    )

    # Pre-collate chunks of trees once, then evaluate each grid point cleanly.
    for start in range(0, len(observed_seqs), tree_chunk):
        batch = collate_events(
            observed_seqs[start : start + tree_chunk],
            depth_norm=model.config.depth_norm,
            dtype=dtype,
        ).to(device)
        k_chunk = batch.batch_size
        mid_batch = mid_t.expand(k_chunk) if mid_t is not None else None
        for g in range(n_grid):
            th = grid_t[g : g + 1].expand(k_chunk, -1)
            ll = model(batch, th, model_id=mid_batch).sum()
            total_ll[g] += float(ll.item())

    return total_ll


def posterior_from_log_likelihood_grid(
    theta_grid: np.ndarray,
    log_lik: np.ndarray,
    log_prior: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute normalized discrete posterior weights, posterior mean, and MAP on a grid."""
    log_post = np.asarray(log_lik, dtype=np.float64)
    if log_prior is not None:
        log_post = log_post + np.asarray(log_prior, dtype=np.float64)
    log_post = log_post - np.max(log_post)
    weights = np.exp(log_post)
    weights /= weights.sum()

    grid = np.asarray(theta_grid, dtype=np.float64)
    if grid.ndim == 1:
        grid = grid[:, None]
    post_mean = (weights[:, None] * grid).sum(axis=0)
    post_map = grid[int(np.argmax(log_post))]
    return weights, post_mean, post_map


def estimate_mle(
    model: ConditionalFarmratsPointer,
    observed_seqs: list[EventSequence],
    bounds: list[tuple[float, float]],
    *,
    n_restarts: int = 3,
    steps: int = 80,
    lr: float = 0.08,
    model_id: int = 0,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """Find surrogate MLE argmax_theta sum_k log P_phi(s_k | n_k, theta) via autodiff."""
    device = model.current_device()
    dtype = model.current_dtype()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    batch = collate_events(
        observed_seqs, depth_norm=model.config.depth_norm, dtype=dtype
    ).to(device)
    k_trees = batch.batch_size
    mid_batch = (
        torch.full((k_trees,), model_id, device=device, dtype=torch.long)
        if model.config.num_models > 1
        else None
    )

    low = torch.tensor([b[0] for b in bounds], device=device, dtype=dtype)
    high = torch.tensor([b[1] for b in bounds], device=device, dtype=dtype)
    rng = np.random.default_rng(seed)

    best_theta: np.ndarray | None = None
    best_ll = -float("inf")

    for r in range(n_restarts):
        if r == 0:
            init_u = torch.zeros(len(bounds), device=device, dtype=dtype)
        else:
            init_u = torch.tensor(
                rng.uniform(-1.5, 1.5, size=len(bounds)), device=device, dtype=dtype
            )
        u = init_u.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([u], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            theta = low + (high - low) * torch.sigmoid(u)
            ll = model(
                batch, theta.unsqueeze(0).expand(k_trees, -1), model_id=mid_batch
            ).sum()
            (-ll).backward()
            opt.step()

        with torch.no_grad():
            theta_final = low + (high - low) * torch.sigmoid(u)
            ll_val = float(
                model(
                    batch,
                    theta_final.unsqueeze(0).expand(k_trees, -1),
                    model_id=mid_batch,
                )
                .sum()
                .item()
            )
        if ll_val > best_ll:
            best_ll = ll_val
            best_theta = theta_final.detach().cpu().numpy().astype(np.float64)

    for p in model.parameters():
        p.requires_grad_(True)
    assert best_theta is not None
    return best_theta, best_ll


@dataclass
class BartlettDiagnostics:
    """Held-out Bartlett score calibration metrics (sbi_direction.tex Eq. 11)."""

    mean_score: np.ndarray  # E_p[s_phi] (should be near 0)
    score_se: np.ndarray  # standard error of mean_score
    score_z: np.ndarray  # mean_score / score_se (approx N(0, 1) if unbiased)
    score_cov: np.ndarray  # Cov_p(s_phi)
    neg_hessian_mean: (
        np.ndarray
    )  # -E_p[nabla^2 log P_phi] (matches score_cov if calibrated)


def bartlett_score_check(
    model: ConditionalFarmratsPointer,
    sim_seqs: list[EventSequence],
    theta_true: np.ndarray,
    *,
    model_id: int = 0,
) -> BartlettDiagnostics:
    """Compute held-out Bartlett first- and second-order score calibration at theta_true."""
    device = model.current_device()
    dtype = model.current_dtype()
    model.eval()

    theta_np = np.asarray(theta_true, dtype=np.float64).reshape(-1)
    d = theta_np.shape[0]
    scores = np.zeros((len(sim_seqs), d), dtype=np.float64)
    neg_hessians = np.zeros((len(sim_seqs), d, d), dtype=np.float64)

    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        for idx, seq in enumerate(sim_seqs):
            batch = collate_events(
                [seq], depth_norm=model.config.depth_norm, dtype=dtype
            ).to(device)
            mid = (
                torch.tensor([model_id], device=device, dtype=torch.long)
                if model.config.num_models > 1
                else None
            )
            th = torch.tensor(theta_np, device=device, dtype=dtype, requires_grad=True)
            lp = model(batch, th.unsqueeze(0), model_id=mid)[0]
            g = torch.autograd.grad(lp, th, create_graph=True)[0]
            scores[idx] = g.detach().cpu().numpy()

            hess_rows = []
            for j in range(d):
                h_j = torch.autograd.grad(g[j], th, retain_graph=(j < d - 1))[0]
                hess_rows.append(h_j.detach().cpu().numpy())
            neg_hessians[idx] = -np.stack(hess_rows, axis=0)

    mean_score = scores.mean(axis=0)
    score_cov = np.cov(scores, rowvar=False, ddof=1)
    if score_cov.ndim == 0:
        score_cov = score_cov.reshape(1, 1)
    score_se = np.sqrt(np.diag(score_cov) / len(sim_seqs))
    score_z = mean_score / np.maximum(score_se, 1e-12)
    neg_hess_mean = neg_hessians.mean(axis=0)

    return BartlettDiagnostics(
        mean_score=mean_score,
        score_se=score_se,
        score_z=score_z,
        score_cov=score_cov,
        neg_hessian_mean=neg_hess_mean,
    )
