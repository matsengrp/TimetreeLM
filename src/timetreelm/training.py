"""Training, evaluation, and checkpointing utilities for FarmratsPointer."""

from __future__ import annotations

import copy
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
from torch.utils.data import DataLoader

from timetreelm.events import EventSequence
from timetreelm.model import FarmratsPointer, PointerConfig
from timetreelm.tokenizer import EventDataset, collate_events


@dataclass
class TrainConfig:
    """Hyperparameters for training FarmratsPointer by maximum likelihood."""

    epochs: int = 50
    batch_size: int = 128
    lr: float = 3e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    scheduler: Literal["cosine", "none"] = "cosine"
    restore_best: bool = True
    seed: int | None = None
    device: str | None = None
    amp: bool = False
    bucket_by_length: bool = False


@dataclass
class TrainResult:
    """Summary of a training run."""

    train_nll_history: list[float]
    val_nll_history: list[float]
    best_val_nll: float | None
    elapsed_seconds: float


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def evaluate_nll(
    model: FarmratsPointer,
    data: list[EventSequence] | EventDataset,
    *,
    batch_size: int = 256,
    device: str | torch.device | None = None,
) -> float:
    """Compute exact mean negative log-likelihood over a collection of trees."""
    dev = model.current_device() if device is None else torch.device(device)
    if model.current_device() != dev:
        model.to(dev)
    dataset = (
        data
        if isinstance(data, EventDataset)
        else EventDataset(data, depth_norm=model.config.depth_norm)
    )
    was_training = model.training
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_events,
    )
    total_nll = 0.0
    total_count = 0
    for batch in loader:
        batch = batch.to(dev)
        log_probs = model(batch)
        total_nll += float((-log_probs).sum().item())
        total_count += batch.batch_size
    if was_training:
        model.train()
    return total_nll / total_count


@torch.no_grad()
def evaluate_nll_by_tips(
    model: FarmratsPointer,
    sequences: list[EventSequence],
    *,
    batch_size: int = 256,
    device: str | torch.device | None = None,
) -> dict[int, float]:
    """Compute mean NLL grouped by leaf count n."""
    by_n: dict[int, list[EventSequence]] = defaultdict(list)
    for seq in sequences:
        by_n[seq.n_tips].append(seq)
    return {
        n: evaluate_nll(model, seqs, batch_size=batch_size, device=device)
        for n, seqs in sorted(by_n.items())
    }


def train_pointer_model(
    model: FarmratsPointer,
    train_data: list[EventSequence] | EventDataset,
    val_data: list[EventSequence] | EventDataset | None = None,
    config: TrainConfig | None = None,
) -> TrainResult:
    """Train a FarmratsPointer model by minimizing negative log-likelihood."""
    cfg = TrainConfig() if config is None else config
    if cfg.seed is not None:
        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)

    dev = resolve_device(cfg.device)
    model.to(dev)

    train_ds = (
        train_data
        if isinstance(train_data, EventDataset)
        else EventDataset(train_data, depth_norm=model.config.depth_norm)
    )
    val_ds: EventDataset | None = None
    if val_data is not None:
        val_ds = (
            val_data
            if isinstance(val_data, EventDataset)
            else EventDataset(val_data, depth_norm=model.config.depth_norm)
        )

    gen = torch.Generator()
    if cfg.seed is not None:
        gen.manual_seed(cfg.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collate_events,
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

    train_history: list[float] = []
    val_history: list[float] = []
    best_val: float | None = None
    best_state: dict[str, torch.Tensor] | None = None

    t0 = time.perf_counter()
    for _epoch in range(cfg.epochs):
        model.train()
        epoch_loss = 0.0
        n_seen = 0
        for batch in train_loader:
            batch = batch.to(dev)
            optimizer.zero_grad(set_to_none=True)
            nll = -model(batch).mean()
            nll.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            epoch_loss += float(nll.item()) * batch.batch_size
            n_seen += batch.batch_size

        if scheduler is not None:
            scheduler.step()

        train_history.append(epoch_loss / n_seen)

        if val_ds is not None:
            val_nll = evaluate_nll(
                model, val_ds, batch_size=max(256, cfg.batch_size), device=dev
            )
            val_history.append(val_nll)
            if best_val is None or val_nll < best_val:
                best_val = val_nll
                if cfg.restore_best:
                    best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)

    elapsed = time.perf_counter() - t0
    return TrainResult(
        train_nll_history=train_history,
        val_nll_history=val_history,
        best_val_nll=best_val,
        elapsed_seconds=elapsed,
    )


def save_checkpoint(
    path: str | Path,
    model: FarmratsPointer,
    metadata: dict | None = None,
) -> Path:
    """Save a self-describing FarmratsPointer checkpoint."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": asdict(model.config),
        "state_dict": model.state_dict(),
        "metadata": metadata or {},
    }
    torch.save(payload, out_path)
    return out_path


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[FarmratsPointer, dict]:
    """Load a FarmratsPointer checkpoint saved by save_checkpoint."""
    payload = torch.load(path, map_location=device, weights_only=True)
    config = PointerConfig(**payload["config"])
    model = FarmratsPointer(config)
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload.get("metadata", {})
