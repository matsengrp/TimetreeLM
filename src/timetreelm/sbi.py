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

import contextlib
import copy
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.stats import qmc
from torch.utils.data import DataLoader, Dataset, Sampler

from timetreelm.conditional import ConditionalFarmratsPointer, ConditionalPointerConfig
from timetreelm.events import EventSequence
from timetreelm.tokenizer import (
    DepthNorm,
    EventBatch,
    TokenizedEventExample,
    collate_events,
    prepare_event_example,
)
from timetreelm.training import TrainConfig, TrainResult, resolve_device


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


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Group examples of similar sequence length into mini-batches to minimize padding."""

    def __init__(
        self,
        lengths: list[int],
        batch_size: int,
        *,
        seed: int | None = None,
    ) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self._rng = np.random.default_rng(seed)

    def __iter__(self):
        # Small random jitter around true lengths so batch compositions vary across epochs.
        jitter = self._rng.uniform(-16.0, 16.0, size=len(self.lengths))
        order = np.argsort(np.asarray(self.lengths, dtype=np.float64) + jitter)
        batches = [
            order[i : i + self.batch_size].tolist()
            for i in range(0, len(order), self.batch_size)
        ]
        perm = self._rng.permutation(len(batches))
        for idx in perm:
            yield batches[int(idx)]

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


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
    amp: bool = False,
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
    use_amp = amp and dev.type == "cuda"
    ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if use_amp
        else contextlib.nullcontext()
    )
    total_nll = 0.0
    total_count = 0
    for batch, theta, mid in loader:
        batch = batch.to(dev)
        theta = theta.to(dev)
        mid = mid.to(dev) if model.config.num_models > 1 else None
        with ctx:
            nll_sum = (-model(batch, theta, model_id=mid)).float().sum().item()
        total_nll += float(nll_sum)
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

    dl_workers = 6 if (dev.type == "cuda" and len(train_ds) >= 2000) else 0
    dl_kwargs: dict[str, object] = (
        {"num_workers": dl_workers, "persistent_workers": True, "prefetch_factor": 2}
        if dl_workers > 0
        else {}
    )
    if cfg.bucket_by_length:
        lengths = [len(ex.parents) for ex in train_ds.examples]
        batch_sampler = LengthBucketBatchSampler(lengths, cfg.batch_size, seed=cfg.seed)
        loader = DataLoader(
            train_ds,
            batch_sampler=batch_sampler,
            collate_fn=collate_conditional_events,
            **dl_kwargs,
        )
    else:
        loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            collate_fn=collate_conditional_events,
            generator=gen,
            **dl_kwargs,
        )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    steps_per_epoch = max(1, len(loader))
    total_steps = max(1, cfg.epochs * steps_per_epoch)
    warmup_steps = min(steps_per_epoch, max(1, total_steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if cfg.scheduler != "cosine":
            return 1.0
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + float(np.cos(np.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    train_hist: list[float] = []
    val_hist: list[float] = []
    best_val: float | None = None
    best_state: dict[str, torch.Tensor] | None = None

    use_amp = cfg.amp and dev.type == "cuda"
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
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
            ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if use_amp
                else contextlib.nullcontext()
            )
            with ctx:
                lp = model(batch, theta, model_id=mid_in).float()
                denom = batch.lengths.clamp_min(1).to(dtype=lp.dtype)
                loss = (-lp / denom).mean()
            loss.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            ep_loss += float((-lp).sum().item())
            n_seen += batch.batch_size
        train_hist.append(ep_loss / n_seen)

        if val_ds is not None:
            val_nll = evaluate_conditional_nll(
                model,
                val_ds,
                batch_size=max(64, cfg.batch_size),
                device=dev,
                amp=cfg.amp,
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


def save_conditional_checkpoint(
    path: str | Path,
    model: ConditionalFarmratsPointer,
    extra: dict[str, object] | None = None,
) -> None:
    """Save a ConditionalFarmratsPointer checkpoint with config and normalization buffers."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "config": asdict(model.config),
        "state_dict": model.state_dict(),
    }
    if extra is not None:
        payload["extra"] = extra
    torch.save(payload, p)


def load_conditional_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device | None = None,
) -> tuple[ConditionalFarmratsPointer, dict[str, object]]:
    """Load a ConditionalFarmratsPointer checkpoint saved by save_conditional_checkpoint."""
    dev = resolve_device(device)
    payload = torch.load(Path(path), map_location=dev, weights_only=False)
    cfg = ConditionalPointerConfig(**payload["config"])
    model = ConditionalFarmratsPointer(cfg).to(dev)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload.get("extra", {})


@dataclass
class QMCEvidenceResult:
    """Quasi-Monte Carlo Bayesian evidence and posterior summary over a prior box."""

    log_evidence: float
    posterior_mean: np.ndarray
    posterior_map: np.ndarray
    posterior_std: np.ndarray
    ci_05: np.ndarray
    ci_95: np.ndarray
    theta_free_points: np.ndarray
    log_likelihoods: np.ndarray
    posterior_weights: np.ndarray


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cdf = np.cumsum(w)
    cdf /= cdf[-1]
    return float(np.interp(q, cdf, v))


@torch.no_grad()
def evaluate_qmc_log_likelihood_matrix(
    model: ConditionalFarmratsPointer,
    sequences: list[EventSequence],
    free_indices: tuple[int, ...],
    free_bounds: tuple[tuple[float, float], ...],
    *,
    fixed_values_per_tree: np.ndarray | None = None,
    n_samples: int = 256,
    model_id: int = 0,
    batch_size: int = 64,
    seed: int = 0,
    amp: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate (K, S) log-likelihood matrix of K trees at S Sobol points over free params.

    Args:
        model: Trained ConditionalFarmratsPointer of dimension theta_dim.
        sequences: K EventSequence trees.
        free_indices: Indices into the theta vector that are integrated over.
        free_bounds: (low, high) uniform prior bounds for each free index.
        fixed_values_per_tree: Optional array of shape (K, theta_dim) providing known
            per-tree nuisance coordinates (e.g., sampling_proba); free_indices are overwritten
            with the Sobol points.
        n_samples: Number of Sobol points S (rounded up to power of 2 internally if needed,
            or exact S via random_base2 / sobol).
        model_id: Model index when model.config.num_models > 1.
        batch_size: Number of (tree, theta) evaluations per GPU forward pass.
        seed: Sobol scrambling seed.
        amp: Whether to use bfloat16 autocast on CUDA.

    Returns:
        (theta_free_points of shape (S, d_free), log_liks of shape (K, S)).
    """
    d_free = len(free_indices)
    if d_free == 0 or len(free_bounds) != d_free:
        raise ValueError(
            "free_indices and free_bounds must have the same positive length"
        )

    sampler = qmc.Sobol(d=d_free, scramble=True, seed=seed)
    m_pow = int(np.ceil(np.log2(max(2, n_samples))))
    unit = sampler.random_base2(m=m_pow)[:n_samples]
    low = np.array([b[0] for b in free_bounds], dtype=np.float64)
    high = np.array([b[1] for b in free_bounds], dtype=np.float64)
    free_pts = qmc.scale(unit, low, high)  # (S, d_free)

    dev = model.current_device()
    dtype = model.current_dtype()
    was_training = model.training
    model.eval()
    use_amp = amp and dev.type == "cuda"
    ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if use_amp
        else contextlib.nullcontext()
    )

    k_trees = len(sequences)
    theta_dim = model.config.theta_dim
    fixed_arr = (
        np.zeros((k_trees, theta_dim), dtype=np.float64)
        if fixed_values_per_tree is None
        else np.asarray(fixed_values_per_tree, dtype=np.float64)
    )
    if fixed_arr.shape != (k_trees, theta_dim):
        raise ValueError(
            f"Expected fixed_values_per_tree shape ({k_trees}, {theta_dim}), got {fixed_arr.shape}"
        )

    log_liks = np.empty((k_trees, n_samples), dtype=np.float64)
    for k_idx, seq in enumerate(sequences):
        example = prepare_event_example(seq, depth_norm=model.config.depth_norm)
        full_theta = np.broadcast_to(
            fixed_arr[k_idx : k_idx + 1], (n_samples, theta_dim)
        ).copy()
        for col_i, th_i in enumerate(free_indices):
            full_theta[:, th_i] = free_pts[:, col_i]

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            chunk = end - start
            batch = collate_events([example] * chunk, dtype=dtype).to(dev)
            th_t = torch.tensor(full_theta[start:end], device=dev, dtype=dtype)
            mid_t = (
                torch.full((chunk,), model_id, device=dev, dtype=torch.long)
                if model.config.num_models > 1
                else None
            )
            with ctx:
                lp = model(batch, th_t, model_id=mid_t).float()
            log_liks[k_idx, start:end] = lp.cpu().numpy()

    if was_training:
        model.train()
    return free_pts, log_liks


def summarize_qmc_posterior(
    theta_free_points: np.ndarray,
    total_log_likelihoods: np.ndarray,
) -> QMCEvidenceResult:
    """Compute exact uniform-prior Bayesian evidence and posterior summaries from QMC log-liks."""
    ll = np.asarray(total_log_likelihoods, dtype=np.float64).reshape(-1)
    pts = np.asarray(theta_free_points, dtype=np.float64)
    n_pts = ll.shape[0]
    if pts.shape[0] != n_pts:
        raise ValueError(f"Point count {pts.shape[0]} != log-lik count {n_pts}")

    max_ll = float(np.max(ll))
    shifted = np.exp(ll - max_ll)
    sum_shifted = float(np.sum(shifted))
    log_evidence = max_ll + float(np.log(sum_shifted / n_pts))
    weights = shifted / sum_shifted

    mean = (weights[:, None] * pts).sum(axis=0)
    var = (weights[:, None] * ((pts - mean[None, :]) ** 2)).sum(axis=0)
    std = np.sqrt(np.maximum(var, 0.0))
    map_idx = int(np.argmax(ll))
    post_map = pts[map_idx].copy()

    d_free = pts.shape[1]
    ci_05 = np.array(
        [_weighted_quantile(pts[:, j], weights, 0.05) for j in range(d_free)],
        dtype=np.float64,
    )
    ci_95 = np.array(
        [_weighted_quantile(pts[:, j], weights, 0.95) for j in range(d_free)],
        dtype=np.float64,
    )
    return QMCEvidenceResult(
        log_evidence=log_evidence,
        posterior_mean=mean,
        posterior_map=post_map,
        posterior_std=std,
        ci_05=ci_05,
        ci_95=ci_95,
        theta_free_points=pts,
        log_likelihoods=ll,
        posterior_weights=weights,
    )


def qmc_log_evidence_and_posterior(
    model: ConditionalFarmratsPointer,
    sequences: list[EventSequence],
    free_indices: tuple[int, ...],
    free_bounds: tuple[tuple[float, float], ...],
    *,
    fixed_values_per_tree: np.ndarray | None = None,
    n_samples: int = 256,
    model_id: int = 0,
    batch_size: int = 64,
    seed: int = 0,
    amp: bool = True,
) -> QMCEvidenceResult:
    """Compute exact pooled QMC Bayesian evidence and posterior for K trees sharing free params."""
    pts, ll_mat = evaluate_qmc_log_likelihood_matrix(
        model,
        sequences,
        free_indices,
        free_bounds,
        fixed_values_per_tree=fixed_values_per_tree,
        n_samples=n_samples,
        model_id=model_id,
        batch_size=batch_size,
        seed=seed,
        amp=amp,
    )
    return summarize_qmc_posterior(pts, ll_mat.sum(axis=0))


@dataclass
class PerEventKLResult:
    """Additive per-event KL divergence between two conditional pointer models (Eq. 5-8)."""

    bin_centers: np.ndarray  # normalized event depth i / m in (0, 1)
    kl_offdiag_by_bin: (
        np.ndarray
    )  # mean parent-attachment KL per event in each depth bin
    kl_diag_by_bin: (
        np.ndarray
    )  # mean branching-vs-sampling KL per event in each depth bin
    kl_total_by_bin: np.ndarray
    mean_tree_kl_offdiag: float  # average sum_i KL_offdiag over trees
    mean_tree_kl_diag: float  # average sum_i KL_diag over trees
    mean_tree_kl_total: float
    counts_by_bin: np.ndarray


@torch.no_grad()
def per_event_kl_divergence(
    model_p: ConditionalFarmratsPointer,
    thetas_p: np.ndarray,
    model_q: ConditionalFarmratsPointer,
    thetas_q: np.ndarray,
    sequences: list[EventSequence],
    *,
    n_bins: int = 20,
    model_id_p: int = 0,
    model_id_q: int = 0,
) -> PerEventKLResult:
    """Compute exact additive per-event KL(P || Q) localized by normalized event depth i/m.

    Uses the exact chain-rule decomposition of KL divergence for autoregressive pointer models:
        KL(P || Q) = E_P[ sum_i KL(q_P(. | s_{<i}) || q_Q(. | s_{<i}))
                        + sum_i KL(r_P(. | s_{<i}, a_i) || r_Q(. | s_{<i}, a_i)) ].
    """
    th_p = np.asarray(thetas_p, dtype=np.float64)
    th_q = np.asarray(thetas_q, dtype=np.float64)
    if th_p.ndim == 1:
        th_p = np.broadcast_to(th_p[None, :], (len(sequences), th_p.shape[0]))
    if th_q.ndim == 1:
        th_q = np.broadcast_to(th_q[None, :], (len(sequences), th_q.shape[0]))

    eps = 1e-12
    off_sums = np.zeros(n_bins, dtype=np.float64)
    diag_sums = np.zeros(n_bins, dtype=np.float64)
    counts = np.zeros(n_bins, dtype=np.int64)
    tree_off = np.zeros(len(sequences), dtype=np.float64)
    tree_diag = np.zeros(len(sequences), dtype=np.float64)

    for idx, seq in enumerate(sequences):
        cond_p = model_p.event_conditionals(seq, th_p[idx], model_id=model_id_p)
        cond_q = model_q.event_conditionals(seq, th_q[idx], model_id=model_id_q)
        m = seq.m
        n_steps = m - 1

        # Off-diagonal KL at every step i = 1..m-1 over active support.
        qp = np.clip(cond_p.parent_probs, eps, 1.0)
        qq = np.clip(cond_q.parent_probs, eps, 1.0)
        active = cond_p.active_mask
        kl_off = np.where(active, qp * (np.log(qp) - np.log(qq)), 0.0).sum(axis=1)

        # Diagonal KL on non-trivial diagonal steps.
        kl_diag = np.zeros(n_steps, dtype=np.float64)
        if not seq.isochronous:
            rp = np.clip(cond_p.diag_prob_minus, eps, 1.0 - eps)
            rq = np.clip(cond_q.diag_prob_minus, eps, 1.0 - eps)
            nt = cond_p.diag_nontrivial
            kl_d_raw = rp * np.log(rp / rq) + (1.0 - rp) * np.log(
                (1.0 - rp) / (1.0 - rq)
            )
            kl_diag = np.where(nt, kl_d_raw, 0.0)

        tree_off[idx] = float(kl_off.sum())
        tree_diag[idx] = float(kl_diag.sum())

        # Bin by normalized event depth i / m in (0, 1).
        depths = np.arange(1, m, dtype=np.float64) / float(m)
        bin_idx = np.clip((depths * n_bins).astype(np.int64), 0, n_bins - 1)
        np.add.at(off_sums, bin_idx, kl_off)
        np.add.at(diag_sums, bin_idx, kl_diag)
        np.add.at(counts, bin_idx, 1)

    safe_counts = np.maximum(counts, 1)
    kl_off_bin = off_sums / safe_counts
    kl_diag_bin = diag_sums / safe_counts
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return PerEventKLResult(
        bin_centers=centers,
        kl_offdiag_by_bin=kl_off_bin,
        kl_diag_by_bin=kl_diag_bin,
        kl_total_by_bin=kl_off_bin + kl_diag_bin,
        mean_tree_kl_offdiag=float(tree_off.mean()),
        mean_tree_kl_diag=float(tree_diag.mean()),
        mean_tree_kl_total=float((tree_off + tree_diag).mean()),
        counts_by_bin=counts,
    )
