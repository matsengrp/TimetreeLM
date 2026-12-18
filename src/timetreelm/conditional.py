"""Conditional ShapeLM for Simulation-Based Inference (Neural Likelihood Estimation).

Implements the AdaLN-Zero / FiLM conditioned autoregressive neural likelihood
P_phi(s | n, M, theta) described in sbi_direction.tex:
- Conditioning vector c = LayerNorm(MLP(standardized(theta), e_M, log n))
- Zero-initialized residual AdaLN modulation in every causal Transformer block
- Conditioned PointerHead and DiagonalHead preserving exact neutral zero-initialization
  for every (theta, M) while retaining non-zero step-1 gradients into the conditioning path
- Fully differentiable with respect to theta for gradient-based MLE, HMC, and Fisher checks
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from timetreelm.events import EventSequence, matrix_size
from timetreelm.model import (
    CausalSelfAttention,
    DiagonalInit,
    _ballot_log_odds_tensor,
)
from timetreelm.tokenizer import (
    TOKEN_DIM,
    DepthNorm,
    EventBatch,
    collate_events,
)


@dataclass(frozen=True)
class ConditionalEventProbs:
    """Per-step parent and diagonal conditionals for a single EventSequence."""

    parent_probs: np.ndarray  # (L, L) float64; masked to 0 outside active support
    active_mask: np.ndarray  # (L, L) bool; True where D_{i-1, j} > 0 and j < i
    diag_prob_minus: np.ndarray  # (L,) float64; r_phi(e_i = -1 | s_{<i}, a_i)
    diag_nontrivial: np.ndarray  # (L,) bool; True on non-trivial diagonal steps


@dataclass
class ConditionalShapeLMConfig:
    """Configuration for ConditionalShapeLM."""

    theta_dim: int
    isochronous: bool = False
    num_models: int = 1
    d_model: int = 64
    d_cond: int = 64
    num_heads: int = 4
    num_layers: int = 3
    d_ff: int | None = None
    d_key: int | None = None
    d_rel: int = 32
    dropout: float = 0.0
    diagonal_init: DiagonalInit = "ballot"
    depth_norm: DepthNorm = "log2"

    def __post_init__(self) -> None:
        if self.theta_dim <= 0:
            raise ValueError(f"theta_dim must be positive, got {self.theta_dim}")
        if self.num_models <= 0:
            raise ValueError(f"num_models must be positive, got {self.num_models}")
        if self.d_model <= 0 or self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} must be positive and divisible by num_heads={self.num_heads}"
            )
        if self.d_cond <= 0:
            raise ValueError(f"d_cond must be positive, got {self.d_cond}")

    @property
    def resolved_d_ff(self) -> int:
        return 4 * self.d_model if self.d_ff is None else self.d_ff

    @property
    def resolved_d_key(self) -> int:
        return self.d_model if self.d_key is None else self.d_key


class ConditioningEncoder(nn.Module):
    """Map (theta, model_id, log n) to a normalized conditioning vector c in R^{d_cond}."""

    def __init__(
        self,
        theta_dim: int,
        d_cond: int,
        num_models: int = 1,
    ) -> None:
        super().__init__()
        self.theta_dim = theta_dim
        self.num_models = num_models
        self.d_cond = d_cond

        self.register_buffer("theta_mean", torch.zeros(theta_dim))
        self.register_buffer("theta_std", torch.ones(theta_dim))

        self.model_embed_dim = 16 if num_models > 1 else 0
        if num_models > 1:
            self.model_emb = nn.Embedding(num_models, self.model_embed_dim)
            nn.init.normal_(self.model_emb.weight, mean=0.0, std=0.02)
        else:
            self.model_emb = None

        in_dim = theta_dim + self.model_embed_dim + 1  # +1 for log n
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, d_cond),
            nn.SiLU(),
            nn.Linear(d_cond, d_cond),
        )
        self.norm = nn.LayerNorm(d_cond)

    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        if mean.shape != (self.theta_dim,) or std.shape != (self.theta_dim,):
            raise ValueError(
                f"Expected mean/std shape ({self.theta_dim},), got {mean.shape} / {std.shape}"
            )
        self.theta_mean.copy_(mean.to(self.theta_mean.device, self.theta_mean.dtype))
        self.theta_std.copy_(
            std.clamp_min(1e-6).to(self.theta_std.device, self.theta_std.dtype)
        )

    def forward(
        self,
        theta: torch.Tensor,
        log_n: torch.Tensor,
        model_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return conditioning vector c of shape (B, d_cond)."""
        if theta.ndim != 2 or theta.shape[-1] != self.theta_dim:
            raise ValueError(
                f"Expected theta shape (B, {self.theta_dim}), got {tuple(theta.shape)}"
            )
        theta_std = (theta - self.theta_mean) / self.theta_std
        parts = [theta_std]
        if self.model_emb is not None:
            if model_id is None:
                model_id = torch.zeros(
                    theta.shape[0], dtype=torch.long, device=theta.device
                )
            parts.append(self.model_emb(model_id))
        parts.append(log_n.unsqueeze(-1))
        return self.norm(self.mlp(torch.cat(parts, dim=-1)))


class ConditionalTransformerBlock(nn.Module):
    """Pre-norm causal Transformer block modulated via zero-initialized AdaLN / FiLM."""

    def __init__(
        self,
        d_model: int,
        d_cond: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn = CausalSelfAttention(d_model, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        # AdaLN modulation: (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
        self.ada_ln = nn.Sequential(nn.SiLU(), nn.Linear(d_cond, 6 * d_model))
        nn.init.zeros_(self.ada_ln[-1].weight)
        nn.init.zeros_(self.ada_ln[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        *,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        cache_pos: int | None = None,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.ada_ln(cond).unsqueeze(1).chunk(6, dim=-1)
        )
        h1 = self.norm1(x) * (1.0 + scale_msa) + shift_msa
        x = x + (1.0 + gate_msa) * self.attn(h1, kv_cache=kv_cache, cache_pos=cache_pos)
        h2 = self.norm2(x) * (1.0 + scale_mlp) + shift_mlp
        x = x + (1.0 + gate_mlp) * self.mlp(h2)
        return x


class ConditionalPointerHead(nn.Module):
    """Conditioned strictly causal pointer head with exact neutral zero-initialization."""

    def __init__(
        self,
        d_model: int,
        d_cond: int,
        d_key: int,
        d_rel: int = 32,
        gamma_ptr: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_key = d_key
        self.scale = gamma_ptr / math.sqrt(d_key)

        self.q_proj = nn.Linear(d_model + d_cond + 3, d_key)
        self.k_proj = nn.Linear(d_model, d_key)
        self.rel_in = nn.Linear(2 + d_cond, d_rel)
        self.rel_out = nn.Linear(d_rel, 1)
        self.reset_residual_to_zero()

    def reset_residual_to_zero(self) -> None:
        nn.init.zeros_(self.q_proj.weight)
        nn.init.zeros_(self.q_proj.bias)
        nn.init.zeros_(self.rel_out.weight)
        nn.init.zeros_(self.rel_out.bias)

    def _relative_bias_full(
        self,
        open_before: torch.Tensor,
        m_sizes: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = open_before.shape
        device = open_before.device
        dtype = open_before.dtype

        deltas = torch.arange(1, seq_len + 1, device=device, dtype=dtype)
        rel_dist = deltas.unsqueeze(0) / m_sizes.to(dtype=dtype).unsqueeze(1)  # (B, L)

        cond_exp = cond.unsqueeze(1).unsqueeze(2).expand(bsz, seq_len, 2, -1)
        d1 = torch.ones_like(rel_dist)
        d2 = torch.full_like(rel_dist, 2.0)
        pair_feats = torch.stack(
            [torch.stack([rel_dist, d1], dim=-1), torch.stack([rel_dist, d2], dim=-1)],
            dim=2,
        )  # (B, L, 2, 2)
        inp = torch.cat([pair_feats, cond_exp], dim=-1)  # (B, L, 2, 2 + d_cond)
        table = self.rel_out(F.gelu(self.rel_in(inp))).squeeze(-1)  # (B, L, 2)

        t_idx = torch.arange(seq_len, device=device).unsqueeze(1)
        j_idx = torch.arange(seq_len, device=device).unsqueeze(0)
        delta_idx = (t_idx - j_idx).clamp_min(0)
        bias_d1 = table[:, :, 0][:, delta_idx]
        bias_d2 = table[:, :, 1][:, delta_idx]
        return torch.where(open_before > 1.5, bias_d2, bias_d1)

    def forward(
        self,
        hidden: torch.Tensor,
        cond: torch.Tensor,
        open_before: torch.Tensor,
        n_open_before: torch.Tensor,
        n_tips: torch.Tensor,
        m_sizes: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden.shape
        device = hidden.device
        dtype = hidden.dtype

        steps = torch.arange(1, seq_len + 1, device=device, dtype=dtype)
        step_frac = steps.unsqueeze(0) / m_sizes.to(dtype=dtype).unsqueeze(1)
        n_open_frac = n_open_before.to(dtype=dtype) / n_tips.to(dtype=dtype).unsqueeze(
            1
        )
        log_n = torch.log(n_tips.to(dtype=dtype)).unsqueeze(1).expand(bsz, seq_len)
        cond_seq = cond.unsqueeze(1).expand(bsz, seq_len, -1)

        q_in = torch.cat(
            [
                hidden,
                cond_seq,
                step_frac.unsqueeze(-1),
                n_open_frac.unsqueeze(-1),
                log_n.unsqueeze(-1),
            ],
            dim=-1,
        )
        q = self.q_proj(q_in)
        k = self.k_proj(hidden)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        rel_bias = self._relative_bias_full(open_before.to(dtype=dtype), m_sizes, cond)

        active = open_before > 0
        log_d = torch.log(open_before.to(dtype=dtype).clamp_min(1.0))
        logits = log_d + attn_scores + rel_bias
        return logits.masked_fill(~active, float("-inf"))

    def step_logits(
        self,
        h_prev: torch.Tensor,
        cond: torch.Tensor,
        k_prefix: torch.Tensor,
        open_counts: torch.Tensor,
        n_open: torch.Tensor,
        step: int,
        n_tips: int,
        m: int,
    ) -> torch.Tensor:
        bsz = h_prev.shape[0]
        device = h_prev.device
        dtype = h_prev.dtype

        step_frac = torch.full((bsz, 1), step / float(m), device=device, dtype=dtype)
        n_open_frac = (n_open.to(dtype=dtype) / float(n_tips)).unsqueeze(-1)
        log_n = torch.full((bsz, 1), math.log(n_tips), device=device, dtype=dtype)

        q_i = self.q_proj(
            torch.cat([h_prev, cond, step_frac, n_open_frac, log_n], dim=-1)
        )
        scores = torch.einsum("bd,bid->bi", q_i, k_prefix) * self.scale

        deltas = torch.arange(step, 0, -1, device=device, dtype=dtype).unsqueeze(
            0
        ).expand(bsz, step) / float(m)
        cond_exp = cond.unsqueeze(1).expand(bsz, step, -1)
        in_d1 = torch.cat(
            [
                deltas.unsqueeze(-1),
                torch.ones((bsz, step, 1), device=device, dtype=dtype),
                cond_exp,
            ],
            dim=-1,
        )
        in_d2 = torch.cat(
            [
                deltas.unsqueeze(-1),
                torch.full((bsz, step, 1), 2.0, device=device, dtype=dtype),
                cond_exp,
            ],
            dim=-1,
        )
        b1 = self.rel_out(F.gelu(self.rel_in(in_d1))).squeeze(-1)
        b2 = self.rel_out(F.gelu(self.rel_in(in_d2))).squeeze(-1)
        rel_bias = torch.where(open_counts > 1.5, b2, b1)

        active = open_counts > 0
        log_d = torch.log(open_counts.to(dtype=dtype).clamp_min(1.0))
        logits = log_d + scores + rel_bias
        return logits.masked_fill(~active, float("-inf"))


class ConditionalDiagonalHead(nn.Module):
    """Conditioned heterochronous diagonal head with zero-initialized residual."""

    def __init__(self, d_model: int, d_cond: int, d_hidden: int | None = None) -> None:
        super().__init__()
        hidden_dim = d_model if d_hidden is None else d_hidden
        self.net = nn.Sequential(
            nn.Linear(2 * d_model + d_cond + 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        hidden: torch.Tensor,
        cond: torch.Tensor,
        target_parents: torch.Tensor,
        open_before: torch.Tensor,
        n_open_before: torch.Tensor,
        m_sizes: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, d_model = hidden.shape
        device = hidden.device
        dtype = hidden.dtype

        gather_idx = target_parents.unsqueeze(-1).expand(bsz, seq_len, d_model)
        h_parent = torch.gather(hidden, dim=1, index=gather_idx)
        d_parent = torch.gather(
            open_before.to(dtype=dtype), dim=2, index=target_parents.unsqueeze(-1)
        ).squeeze(-1)

        steps = torch.arange(1, seq_len + 1, device=device, dtype=dtype).unsqueeze(0)
        m_f = m_sizes.to(dtype=dtype).unsqueeze(1)
        step_frac = steps / m_f
        remaining = (m_f - steps + 1.0).clamp_min(1.0)
        n_open_ratio = n_open_before.to(dtype=dtype) / remaining
        cond_seq = cond.unsqueeze(1).expand(bsz, seq_len, -1)

        inp = torch.cat(
            [
                hidden,
                h_parent,
                cond_seq,
                step_frac.unsqueeze(-1),
                n_open_ratio.unsqueeze(-1),
                d_parent.unsqueeze(-1),
            ],
            dim=-1,
        )
        return self.net(inp).squeeze(-1)

    def step_logit(
        self,
        h_prev: torch.Tensor,
        h_parent: torch.Tensor,
        cond: torch.Tensor,
        d_parent: torch.Tensor,
        n_open: torch.Tensor,
        step: int,
        m: int,
    ) -> torch.Tensor:
        bsz = h_prev.shape[0]
        device = h_prev.device
        dtype = h_prev.dtype
        step_frac = torch.full((bsz, 1), step / float(m), device=device, dtype=dtype)
        n_open_ratio = (n_open.to(dtype=dtype) / float(m - step + 1)).unsqueeze(-1)
        inp = torch.cat(
            [
                h_prev,
                h_parent,
                cond,
                step_frac,
                n_open_ratio,
                d_parent.to(dtype=dtype).unsqueeze(-1),
            ],
            dim=-1,
        )
        return self.net(inp).squeeze(-1)


class ConditionalShapeLM(nn.Module):
    """Conditional neural likelihood P_phi(s | n, M, theta) for SBI on ranked tree shapes."""

    def __init__(self, config: ConditionalShapeLMConfig) -> None:
        super().__init__()
        self.config = config
        self.isochronous = config.isochronous

        self.cond_encoder = ConditioningEncoder(
            theta_dim=config.theta_dim,
            d_cond=config.d_cond,
            num_models=config.num_models,
        )
        self.input_proj = nn.Linear(TOKEN_DIM, config.d_model)
        self.blocks = nn.ModuleList(
            [
                ConditionalTransformerBlock(
                    d_model=config.d_model,
                    d_cond=config.d_cond,
                    num_heads=config.num_heads,
                    d_ff=config.resolved_d_ff,
                    dropout=config.dropout,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(config.d_model)
        self.pointer_head = ConditionalPointerHead(
            d_model=config.d_model,
            d_cond=config.d_cond,
            d_key=config.resolved_d_key,
            d_rel=config.d_rel,
        )
        self.diagonal_head: ConditionalDiagonalHead | None = (
            None
            if config.isochronous
            else ConditionalDiagonalHead(config.d_model, config.d_cond)
        )

    def current_device(self) -> torch.device:
        return next(self.parameters()).device

    def current_dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def set_theta_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.cond_encoder.set_normalization(mean, std)

    def forward_distributions(
        self,
        batch: EventBatch,
        theta: torch.Tensor,
        model_id: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if batch.isochronous != self.isochronous:
            raise ValueError(
                f"Model isochronous={self.isochronous} != batch isochronous={batch.isochronous}"
            )
        dtype = self.current_dtype()
        if batch.max_len == 0:
            empty_ptr = batch.tokens.new_zeros((batch.batch_size, 0, 0), dtype=dtype)
            empty_diag = (
                None
                if self.isochronous
                else batch.tokens.new_zeros((batch.batch_size, 0), dtype=dtype)
            )
            return empty_ptr, empty_diag

        log_n = torch.log(batch.n_tips.to(dtype=dtype))
        cond = self.cond_encoder(theta.to(dtype=dtype), log_n, model_id=model_id)

        h = self.input_proj(batch.tokens.to(dtype=dtype))
        for block in self.blocks:
            h = block(h, cond)
        hidden = self.final_norm(h)

        ptr_logits = self.pointer_head(
            hidden=hidden,
            cond=cond,
            open_before=batch.open_before,
            n_open_before=batch.n_open_before,
            n_tips=batch.n_tips,
            m_sizes=batch.m_sizes,
        )

        diag_logits: torch.Tensor | None = None
        if not self.isochronous:
            assert self.diagonal_head is not None
            residual = self.diagonal_head(
                hidden=hidden,
                cond=cond,
                target_parents=batch.target_parents,
                open_before=batch.open_before,
                n_open_before=batch.n_open_before,
                m_sizes=batch.m_sizes,
            )
            if self.config.diagonal_init == "ballot":
                diag_logits = batch.ballot_log_odds.to(dtype=dtype) + residual
            else:
                diag_logits = residual

        return ptr_logits, diag_logits

    def forward(
        self,
        batch: EventBatch,
        theta: torch.Tensor,
        model_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return per-tree conditional log-likelihood log P_phi(s | n, M, theta) of shape (B,)."""
        if batch.max_len == 0:
            return batch.tokens.new_zeros(
                (batch.batch_size,), dtype=self.current_dtype()
            )

        ptr_logits, diag_logits = self.forward_distributions(
            batch, theta, model_id=model_id
        )
        # Keep log_softmax / softplus in at least float32 for numerical stability under bf16 AMP.
        out_dtype = (
            torch.float32
            if ptr_logits.dtype in (torch.bfloat16, torch.float16)
            else ptr_logits.dtype
        )
        ptr_logits = ptr_logits.to(dtype=out_dtype)
        safe_logits = torch.where(
            batch.step_mask.unsqueeze(-1), ptr_logits, torch.zeros_like(ptr_logits)
        )
        ptr_log_probs = F.log_softmax(safe_logits, dim=-1)
        chosen_ptr_lp = torch.gather(
            ptr_log_probs, dim=-1, index=batch.target_parents.unsqueeze(-1)
        ).squeeze(-1)
        chosen_ptr_lp = torch.where(
            batch.step_mask, chosen_ptr_lp, torch.zeros_like(chosen_ptr_lp)
        )
        total_lp = chosen_ptr_lp.sum(dim=-1)

        if not self.isochronous:
            assert diag_logits is not None
            diag_logits = diag_logits.to(dtype=out_dtype)
            log_r_minus = -F.softplus(-diag_logits)
            log_r_plus = -F.softplus(diag_logits)
            chosen_diag_lp = torch.where(
                batch.target_events == -1, log_r_minus, log_r_plus
            )
            chosen_diag_lp = torch.where(
                batch.diag_nontrivial, chosen_diag_lp, torch.zeros_like(chosen_diag_lp)
            )
            total_lp = total_lp + chosen_diag_lp.sum(dim=-1)

        return total_lp

    def log_prob(
        self,
        seqs: EventSequence | list[EventSequence],
        theta: torch.Tensor,
        model_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate log P_phi(s | n, M, theta). Broadcasts 1D theta across all sequences."""
        seq_list = [seqs] if isinstance(seqs, EventSequence) else seqs
        device = self.current_device()
        dtype = self.current_dtype()
        batch = collate_events(
            seq_list, depth_norm=self.config.depth_norm, dtype=dtype
        ).to(device)
        theta_t = theta.to(device=device, dtype=dtype)
        if theta_t.ndim == 1:
            theta_t = theta_t.unsqueeze(0).expand(batch.batch_size, -1)
        if model_id is not None:
            model_id = model_id.to(device=device)
            if model_id.ndim == 0:
                model_id = model_id.expand(batch.batch_size)
        return self.forward(batch, theta_t, model_id=model_id)

    @torch.no_grad()
    def event_conditionals(
        self,
        seq: EventSequence,
        theta: np.ndarray | torch.Tensor,
        *,
        model_id: int = 0,
    ) -> ConditionalEventProbs:
        """Return vectorized per-step parent and diagonal conditionals for one sequence."""
        if seq.isochronous != self.isochronous:
            raise ValueError(
                f"Model isochronous={self.isochronous} != seq isochronous={seq.isochronous}"
            )
        device = self.current_device()
        dtype = self.current_dtype()
        batch = collate_events(
            [seq], depth_norm=self.config.depth_norm, dtype=dtype
        ).to(device)
        th_t = (
            theta.to(device=device, dtype=dtype)
            if isinstance(theta, torch.Tensor)
            else torch.tensor(
                np.asarray(theta, dtype=np.float64), device=device, dtype=dtype
            )
        )
        if th_t.ndim == 1:
            th_t = th_t.unsqueeze(0)
        mid_t = (
            torch.tensor([model_id], device=device, dtype=torch.long)
            if self.config.num_models > 1
            else None
        )
        ptr_logits, diag_logits = self.forward_distributions(
            batch, th_t, model_id=mid_t
        )
        parent_probs = F.softmax(ptr_logits[0].to(torch.float64), dim=-1).cpu().numpy()
        active_mask = (batch.open_before[0] > 0).cpu().numpy()
        if not self.isochronous:
            assert diag_logits is not None
            diag_prob_minus = (
                torch.sigmoid(diag_logits[0].to(torch.float64)).cpu().numpy()
            )
            diag_nontrivial = batch.diag_nontrivial[0].cpu().numpy()
        else:
            diag_prob_minus = np.zeros(seq.length, dtype=np.float64)
            diag_nontrivial = np.zeros(seq.length, dtype=bool)
        return ConditionalEventProbs(
            parent_probs=parent_probs,
            active_mask=active_mask,
            diag_prob_minus=diag_prob_minus,
            diag_nontrivial=diag_nontrivial,
        )

    @torch.no_grad()
    def sample(
        self,
        n_tips: int,
        theta: torch.Tensor,
        n_samples: int = 1,
        *,
        model_id: int = 0,
        generator: torch.Generator | None = None,
    ) -> tuple[list[EventSequence], torch.Tensor]:
        """KV-cached O(n^2) autoregressive sampling conditioned on theta."""
        if n_tips < 2:
            raise ValueError(f"n_tips must be >= 2, got {n_tips}")
        device = self.current_device()
        dtype = self.current_dtype()
        m = matrix_size(n_tips, self.isochronous)
        seq_len = m - 1

        if seq_len == 0:
            seqs = [
                EventSequence(parents=(), events=(), n_tips=n_tips, isochronous=True)
                for _ in range(n_samples)
            ]
            return seqs, torch.zeros(n_samples, device=device, dtype=dtype)

        theta_t = theta.to(device=device, dtype=dtype)
        if theta_t.ndim == 1:
            theta_t = theta_t.unsqueeze(0).expand(n_samples, -1)
        elif theta_t.shape[0] != n_samples:
            raise ValueError(
                f"Expected theta batch {n_samples} or 1D, got {tuple(theta_t.shape)}"
            )
        log_n_vec = torch.full(
            (n_samples,), math.log(n_tips), device=device, dtype=dtype
        )
        mid_vec = (
            torch.full((n_samples,), model_id, device=device, dtype=torch.long)
            if self.config.num_models > 1
            else None
        )
        cond = self.cond_encoder(theta_t, log_n_vec, model_id=mid_vec)

        head_dim = self.config.d_model // self.config.num_heads
        kv_caches = [
            (
                torch.empty(
                    (n_samples, self.config.num_heads, seq_len, head_dim),
                    device=device,
                    dtype=dtype,
                ),
                torch.empty(
                    (n_samples, self.config.num_heads, seq_len, head_dim),
                    device=device,
                    dtype=dtype,
                ),
            )
            for _ in range(self.config.num_layers)
        ]
        ptr_keys = torch.empty(
            (n_samples, seq_len, self.config.resolved_d_key), device=device, dtype=dtype
        )
        h_all = torch.empty(
            (n_samples, seq_len, self.config.d_model), device=device, dtype=dtype
        )

        open_counts = torch.zeros((n_samples, m), device=device, dtype=torch.long)
        open_counts[:, 0] = 2
        n_open = torch.full((n_samples,), 2, device=device, dtype=torch.long)
        depths = torch.zeros((n_samples, m), device=device, dtype=torch.long)
        parents_out = torch.zeros((n_samples, seq_len), device=device, dtype=torch.long)
        events_out = torch.ones((n_samples, seq_len), device=device, dtype=torch.long)
        total_lp = torch.zeros(n_samples, device=device, dtype=dtype)

        log_n = math.log(n_tips)
        log2_n = math.log2(n_tips)
        batch_arange = torch.arange(n_samples, device=device)

        u_t = torch.zeros((n_samples, 1, TOKEN_DIM), device=device, dtype=dtype)
        u_t[:, 0, 0] = 1.0
        u_t[:, 0, 4] = 2.0 / float(n_tips)
        u_t[:, 0, 6] = log_n

        for t in range(seq_len):
            step = t + 1
            h = self.input_proj(u_t)
            for layer_idx, block in enumerate(self.blocks):
                h = block(h, cond, kv_cache=kv_caches[layer_idx], cache_pos=t)
            h = self.final_norm(h).squeeze(1)
            h_all[:, t, :] = h
            ptr_keys[:, t, :] = self.pointer_head.k_proj(h)

            logits = self.pointer_head.step_logits(
                h_prev=h,
                cond=cond,
                k_prefix=ptr_keys[:, :step, :],
                open_counts=open_counts[:, :step].to(dtype),
                n_open=n_open,
                step=step,
                n_tips=n_tips,
                m=m,
            )
            log_probs_a = F.log_softmax(logits, dim=-1)
            a_step = torch.multinomial(
                log_probs_a.exp(), num_samples=1, generator=generator
            ).squeeze(-1)
            total_lp = total_lp + log_probs_a[batch_arange, a_step]
            parents_out[:, t] = a_step

            if self.isochronous:
                e_step = torch.ones(n_samples, device=device, dtype=torch.long)
            else:
                assert self.diagonal_head is not None
                can_down = n_open >= 2
                can_up = (n_open + 1) <= (m - step)
                nontrivial = can_down & can_up
                e_step = torch.where(
                    can_down, -torch.ones_like(n_open), torch.ones_like(n_open)
                )
                if bool(nontrivial.any().item()):
                    h_parent = h_all[batch_arange, a_step]
                    d_parent = open_counts[batch_arange, a_step]
                    diag_logit = self.diagonal_head.step_logit(
                        h_prev=h,
                        h_parent=h_parent,
                        cond=cond,
                        d_parent=d_parent,
                        n_open=n_open,
                        step=step,
                        m=m,
                    )
                    if self.config.diagonal_init == "ballot":
                        ballot = _ballot_log_odds_tensor(
                            step, n_tips, n_open, nontrivial, dtype=dtype
                        ).to(device=device)
                        diag_logit = diag_logit + ballot
                    p_minus = torch.sigmoid(diag_logit)
                    u_rand = torch.rand(
                        (n_samples,), device=device, dtype=dtype, generator=generator
                    )
                    sampled_e = torch.where(
                        u_rand < p_minus,
                        -torch.ones_like(n_open),
                        torch.ones_like(n_open),
                    )
                    e_step = torch.where(nontrivial, sampled_e, e_step)
                    chosen_r_lp = torch.where(
                        e_step == -1,
                        -F.softplus(-diag_logit),
                        -F.softplus(diag_logit),
                    )
                    total_lp = total_lp + torch.where(
                        nontrivial, chosen_r_lp, torch.zeros_like(chosen_r_lp)
                    )
                events_out[:, t] = e_step

            open_counts[batch_arange, a_step] -= 1
            open_counts[:, step] = 1 + e_step
            n_open = n_open + e_step
            depth_step = depths[batch_arange, a_step] + 1
            depths[:, step] = depth_step

            if step < seq_len:
                u_t = torch.zeros((n_samples, 1, TOKEN_DIM), device=device, dtype=dtype)
                u_t[:, 0, 0] = e_step.to(dtype)
                u_t[:, 0, 1] = a_step.to(dtype) / float(m)
                u_t[:, 0, 2] = (step - a_step).to(dtype) / float(m)
                u_t[:, 0, 3] = float(step) / float(m)
                u_t[:, 0, 4] = n_open.to(dtype) / float(n_tips)
                if self.config.depth_norm == "log2":
                    u_t[:, 0, 5] = depth_step.to(dtype) / log2_n
                elif self.config.depth_norm == "m":
                    u_t[:, 0, 5] = depth_step.to(dtype) / float(m)
                else:
                    u_t[:, 0, 5] = torch.log1p(depth_step.to(dtype))
                u_t[:, 0, 6] = log_n

        sequences = [
            EventSequence(
                parents=tuple(p_row),
                events=tuple(e_row),
                n_tips=n_tips,
                isochronous=self.isochronous,
            )
            for p_row, e_row in zip(
                parents_out.cpu().tolist(), events_out.cpu().tolist(), strict=True
            )
        ]
        return sequences, total_lp


class EnsembleConditionalShapeLM(nn.Module):
    """Per-step mixture ensemble of ConditionalShapeLM models.

    Defines a strictly normalized autoregressive distribution over ranked tree shapes:
        q_ens(a_i | s_{<i}, theta) = (1 / M) sum_r q_{phi_r}(a_i | s_{<i}, theta),
        r_ens(e_i | s_{<i}, a_i, theta) = (1 / M) sum_r r_{phi_r}(e_i | s_{<i}, a_i, theta).
    By convexity of -log, per-step mixing strictly lowers expected NLL at every step
    relative to the average individual member while preserving exact normalization.
    """

    def __init__(self, members: list[ConditionalShapeLM]) -> None:
        super().__init__()
        if len(members) == 0:
            raise ValueError("EnsembleConditionalShapeLM requires at least one member")
        ref = members[0].config
        for m in members[1:]:
            if m.config.isochronous != ref.isochronous:
                raise ValueError("All ensemble members must share isochronous flag")
            if m.config.theta_dim != ref.theta_dim:
                raise ValueError("All ensemble members must share theta_dim")
        self.members = nn.ModuleList(members)
        self.config = ref
        self.isochronous = ref.isochronous

    def current_device(self) -> torch.device:
        return self.members[0].current_device()

    def current_dtype(self) -> torch.dtype:
        return self.members[0].current_dtype()

    def num_parameters(self) -> int:
        return sum(m.num_parameters() for m in self.members)

    def forward_distributions(
        self,
        batch: EventBatch,
        theta: torch.Tensor,
        model_id: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return exact per-step mixture (ptr_log_probs, diag_logits) in float32+."""
        n_m = len(self.members)
        if n_m == 1:
            return self.members[0].forward_distributions(
                batch, theta, model_id=model_id
            )

        log_m = math.log(n_m)
        ptr_lps: list[torch.Tensor] = []
        diag_lm: list[torch.Tensor] = []
        diag_lp: list[torch.Tensor] = []

        active = batch.open_before > 0
        for member in self.members:
            p_logits, d_logits = member.forward_distributions(
                batch, theta, model_id=model_id
            )
            out_dtype = (
                torch.float32
                if p_logits.dtype in (torch.bfloat16, torch.float16)
                else p_logits.dtype
            )
            p_logits = p_logits.to(dtype=out_dtype)
            safe_logits = torch.where(
                batch.step_mask.unsqueeze(-1), p_logits, torch.zeros_like(p_logits)
            )
            lp = F.log_softmax(safe_logits, dim=-1)
            lp = lp.masked_fill(~active, float("-inf"))
            ptr_lps.append(lp)

            if not self.isochronous:
                assert d_logits is not None
                dl = d_logits.to(dtype=out_dtype)
                diag_lm.append(-F.softplus(-dl))
                diag_lp.append(-F.softplus(dl))

        ens_ptr_lp = torch.logsumexp(torch.stack(ptr_lps, dim=0), dim=0) - log_m
        ens_ptr_lp = ens_ptr_lp.masked_fill(~active, float("-inf"))

        ens_diag_logits: torch.Tensor | None = None
        if not self.isochronous:
            log_r_minus = torch.logsumexp(torch.stack(diag_lm, dim=0), dim=0) - log_m
            log_r_plus = torch.logsumexp(torch.stack(diag_lp, dim=0), dim=0) - log_m
            ens_diag_logits = log_r_minus - log_r_plus

        return ens_ptr_lp, ens_diag_logits

    def forward(
        self,
        batch: EventBatch,
        theta: torch.Tensor,
        model_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return per-tree mixture log-likelihood log P_ens(s | n, M, theta)."""
        if batch.max_len == 0:
            return batch.tokens.new_zeros(
                (batch.batch_size,), dtype=self.current_dtype()
            )

        ptr_logits, diag_logits = self.forward_distributions(
            batch, theta, model_id=model_id
        )
        out_dtype = (
            torch.float32
            if ptr_logits.dtype in (torch.bfloat16, torch.float16)
            else ptr_logits.dtype
        )
        ptr_logits = ptr_logits.to(dtype=out_dtype)
        safe_logits = torch.where(
            batch.step_mask.unsqueeze(-1), ptr_logits, torch.zeros_like(ptr_logits)
        )
        ptr_log_probs = F.log_softmax(safe_logits, dim=-1)
        chosen_ptr_lp = torch.gather(
            ptr_log_probs, dim=-1, index=batch.target_parents.unsqueeze(-1)
        ).squeeze(-1)
        chosen_ptr_lp = torch.where(
            batch.step_mask, chosen_ptr_lp, torch.zeros_like(chosen_ptr_lp)
        )
        total_lp = chosen_ptr_lp.sum(dim=-1)

        if not self.isochronous:
            assert diag_logits is not None
            diag_logits = diag_logits.to(dtype=out_dtype)
            log_r_minus = -F.softplus(-diag_logits)
            log_r_plus = -F.softplus(diag_logits)
            chosen_diag_lp = torch.where(
                batch.target_events == -1, log_r_minus, log_r_plus
            )
            chosen_diag_lp = torch.where(
                batch.diag_nontrivial,
                chosen_diag_lp,
                torch.zeros_like(chosen_diag_lp),
            )
            total_lp = total_lp + chosen_diag_lp.sum(dim=-1)

        return total_lp

    def log_prob(
        self,
        sequences: EventSequence | list[EventSequence],
        theta: torch.Tensor,
        model_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        seqs = [sequences] if isinstance(sequences, EventSequence) else sequences
        device = self.current_device()
        dtype = self.current_dtype()
        batch = collate_events(seqs, depth_norm=self.config.depth_norm, dtype=dtype).to(
            device
        )
        th_t = theta.to(device=device, dtype=dtype)
        if th_t.ndim == 1:
            th_t = th_t.unsqueeze(0).expand(batch.batch_size, -1)
        if model_id is not None:
            model_id = model_id.to(device=device)
            if model_id.ndim == 0:
                model_id = model_id.expand(batch.batch_size)
        return self.forward(batch, th_t, model_id=model_id)

    @torch.no_grad()
    def event_conditionals(
        self,
        seq: EventSequence,
        theta: np.ndarray | torch.Tensor,
        *,
        model_id: int = 0,
    ) -> ConditionalEventProbs:
        """Return vectorized per-step mixture parent and diagonal conditionals."""
        if seq.isochronous != self.isochronous:
            raise ValueError(
                f"Model isochronous={self.isochronous} != seq isochronous={seq.isochronous}"
            )
        device = self.current_device()
        dtype = self.current_dtype()
        batch = collate_events(
            [seq], depth_norm=self.config.depth_norm, dtype=dtype
        ).to(device)
        th_t = (
            theta.to(device=device, dtype=dtype)
            if isinstance(theta, torch.Tensor)
            else torch.tensor(
                np.asarray(theta, dtype=np.float64), device=device, dtype=dtype
            )
        )
        if th_t.ndim == 1:
            th_t = th_t.unsqueeze(0)
        mid_t = (
            torch.tensor([model_id], device=device, dtype=torch.long)
            if self.config.num_models > 1
            else None
        )
        ptr_logits, diag_logits = self.forward_distributions(
            batch, th_t, model_id=mid_t
        )
        parent_probs = F.softmax(ptr_logits[0].to(torch.float64), dim=-1).cpu().numpy()
        active_mask = (batch.open_before[0] > 0).cpu().numpy()
        if not self.isochronous:
            assert diag_logits is not None
            diag_prob_minus = (
                torch.sigmoid(diag_logits[0].to(torch.float64)).cpu().numpy()
            )
            diag_nontrivial = batch.diag_nontrivial[0].cpu().numpy()
        else:
            diag_prob_minus = np.zeros(seq.length, dtype=np.float64)
            diag_nontrivial = np.zeros(seq.length, dtype=bool)
        return ConditionalEventProbs(
            parent_probs=parent_probs,
            active_mask=active_mask,
            diag_prob_minus=diag_prob_minus,
            diag_nontrivial=diag_nontrivial,
        )


# Backwards-compatible aliases for legacy FARMRATS-Pointer names.
ConditionalPointerConfig = ConditionalShapeLMConfig
ConditionalFarmratsPointer = ConditionalShapeLM
EnsembleConditionalPointer = EnsembleConditionalShapeLM
