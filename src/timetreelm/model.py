"""The TimetreeLM causal pointer-transformer architecture for ranked tree shapes.

Implements:
- Pre-norm causal Transformer backbone with pre-allocated KV-cache support for O(n^2)
  autoregressive sampling.
- Strictly causal PointerHead with neutral log D_{i-1,j} offset, zero-initialized query
  projection W_Q = 0, and memory-efficient O(B * L) Toeplitz relative bias b_rel.
- Strictly causal DiagonalHead for heterochronous trees with optional closed-form
  ballot-number log-odds baseline (uniform Dyck-path zero-initialization).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from timetreelm.events import EventSequence, matrix_size
from timetreelm.tokenizer import (
    TOKEN_DIM,
    DepthNorm,
    EventBatch,
    collate_events,
)

DiagonalInit = Literal["uniform", "ballot"]


@dataclass
class ShapeLMConfig:
    """Configuration for ShapeLM."""

    isochronous: bool = False
    d_model: int = 64
    num_heads: int = 4
    num_layers: int = 3
    d_ff: int | None = None
    d_key: int | None = None
    d_rel: int = 32
    dropout: float = 0.0
    diagonal_init: DiagonalInit = "ballot"
    depth_norm: DepthNorm = "log2"

    def __post_init__(self) -> None:
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.num_heads <= 0 or self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} must be divisible by num_heads={self.num_heads}"
            )
        if self.num_layers < 0:
            raise ValueError(f"num_layers must be >= 0, got {self.num_layers}")
        if self.diagonal_init not in ("uniform", "ballot"):
            raise ValueError(
                f"diagonal_init must be 'uniform' or 'ballot', got {self.diagonal_init!r}"
            )
        if self.depth_norm not in ("log2", "m", "log1p"):
            raise ValueError(
                f"depth_norm must be 'log2', 'm', or 'log1p', got {self.depth_norm!r}"
            )

    @property
    def resolved_d_ff(self) -> int:
        return 4 * self.d_model if self.d_ff is None else self.d_ff

    @property
    def resolved_d_key(self) -> int:
        return self.d_model if self.d_key is None else self.d_key


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with optional pre-allocated KV cache."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        x: torch.Tensor,
        *,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        cache_pos: int | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        # Transpose to (B, H, T, D_h)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        drop_p = self.dropout if self.training else 0.0

        if kv_cache is not None:
            if cache_pos is None or seq_len != 1:
                raise ValueError(
                    "KV-cached attention expects single-step input (seq_len=1) and cache_pos"
                )
            k_buf, v_buf = kv_cache
            k_buf[:, :, cache_pos : cache_pos + 1, :] = k
            v_buf[:, :, cache_pos : cache_pos + 1, :] = v
            k_ctx = k_buf[:, :, : cache_pos + 1, :]
            v_ctx = v_buf[:, :, : cache_pos + 1, :]
            attn_out = F.scaled_dot_product_attention(
                q, k_ctx, v_ctx, dropout_p=0.0, is_causal=False
            )
        else:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=drop_p, is_causal=True
            )

        out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_proj(out)


class CausalTransformerBlock(nn.Module):
    """Pre-norm causal Transformer block (clean extension point for FiLM / AdaLN-Zero)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        cache_pos: int | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), kv_cache=kv_cache, cache_pos=cache_pos)
        x = x + self.mlp(self.norm2(x))
        return x


class PointerHead(nn.Module):
    """Strictly causal pointer head with neutral zero-initialization (Eq. 18).

    Computes unnormalized logits for j in A_i:
        l_{i,j} = log D_{i-1,j} + (q_i^T k_j) / sqrt(d_key) + b_rel((i - j)/m, D_{i-1,j})
    and -inf for j not in A_i.
    """

    def __init__(
        self,
        d_model: int,
        d_key: int,
        d_rel: int = 32,
        gamma_ptr: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_key = d_key
        self.gamma_ptr = gamma_ptr
        self.scale = gamma_ptr / math.sqrt(d_key)

        self.q_proj = nn.Linear(d_model + 3, d_key)
        self.k_proj = nn.Linear(d_model, d_key)
        self.rel_mlp = nn.Sequential(
            nn.Linear(2, d_rel),
            nn.GELU(),
            nn.Linear(d_rel, 1),
        )
        self.reset_residual_to_zero()

    def reset_residual_to_zero(self) -> None:
        """Zero-initialize W_Q and final layer of b_rel for exact Corollary 1 neutrality."""
        nn.init.zeros_(self.q_proj.weight)
        nn.init.zeros_(self.q_proj.bias)
        final_rel = self.rel_mlp[-1]
        assert isinstance(final_rel, nn.Linear)
        nn.init.zeros_(final_rel.weight)
        nn.init.zeros_(final_rel.bias)

    def _relative_bias_full(
        self,
        open_before: torch.Tensor,
        m_sizes: torch.Tensor,
    ) -> torch.Tensor:
        """Compute b_rel((i - j)/m, D_{i-1,j}) in O(B * L * d_rel) memory & compute.

        Because active open-lineage counts satisfy D_{i-1,j} in {1, 2} and
        i - j = t - j + 1 in {1, ..., L}, we evaluate rel_mlp on the (B, L, 2) table
        of (delta/m, d) pairs and gather into the (B, L, L) lower triangle.
        """
        bsz, seq_len, _ = open_before.shape
        device = open_before.device
        dtype = open_before.dtype

        deltas = torch.arange(1, seq_len + 1, device=device, dtype=dtype)  # (L,)
        rel_dist = deltas.unsqueeze(0) / m_sizes.to(dtype=dtype).unsqueeze(1)  # (B, L)

        # Evaluate b_rel for D=1 and D=2: shape (B, L, 2, 2) -> (B, L, 2)
        d1 = torch.ones_like(rel_dist)
        d2 = torch.full_like(rel_dist, 2.0)
        inp = torch.stack(
            [torch.stack([rel_dist, d1], dim=-1), torch.stack([rel_dist, d2], dim=-1)],
            dim=2,
        )
        table = self.rel_mlp(inp).squeeze(-1)  # (B, L, 2)

        # Index table at delta - 1 = t - j (clamped to >= 0 for upper triangle, masked later)
        t_idx = torch.arange(seq_len, device=device).unsqueeze(1)
        j_idx = torch.arange(seq_len, device=device).unsqueeze(0)
        delta_idx = (t_idx - j_idx).clamp_min(0)  # (L, L)

        bias_d1 = table[:, :, 0][:, delta_idx]  # (B, L, L)
        bias_d2 = table[:, :, 1][:, delta_idx]  # (B, L, L)
        return torch.where(open_before > 1.5, bias_d2, bias_d1)

    def forward(
        self,
        hidden: torch.Tensor,
        open_before: torch.Tensor,
        n_open_before: torch.Tensor,
        n_tips: torch.Tensor,
        m_sizes: torch.Tensor,
    ) -> torch.Tensor:
        """Return masked pointer logits of shape (B, L, L)."""
        bsz, seq_len, _ = hidden.shape
        device = hidden.device
        dtype = hidden.dtype

        steps = torch.arange(1, seq_len + 1, device=device, dtype=dtype)  # (L,)
        step_frac = steps.unsqueeze(0) / m_sizes.to(dtype=dtype).unsqueeze(1)  # (B, L)
        n_open_frac = n_open_before.to(dtype=dtype) / n_tips.to(dtype=dtype).unsqueeze(
            1
        )
        log_n = torch.log(n_tips.to(dtype=dtype)).unsqueeze(1).expand(bsz, seq_len)

        q_in = torch.cat(
            [
                hidden,
                step_frac.unsqueeze(-1),
                n_open_frac.unsqueeze(-1),
                log_n.unsqueeze(-1),
            ],
            dim=-1,
        )
        q = self.q_proj(q_in)  # (B, L, d_key)
        k = self.k_proj(hidden)  # (B, L, d_key)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, L, L)
        rel_bias = self._relative_bias_full(open_before.to(dtype=dtype), m_sizes)

        active = open_before > 0
        log_d = torch.log(open_before.to(dtype=dtype).clamp_min(1.0))
        logits = log_d + attn_scores + rel_bias
        return logits.masked_fill(~active, float("-inf"))

    def step_logits(
        self,
        h_prev: torch.Tensor,
        k_prefix: torch.Tensor,
        open_counts: torch.Tensor,
        n_open: torch.Tensor,
        step: int,
        n_tips: int,
        m: int,
    ) -> torch.Tensor:
        """Compute pointer logits at a single sampling step i = step in O(i) time.

        Args:
            h_prev: (B, d_model) hidden state h_{i-1}.
            k_prefix: (B, i, d_key) cached pointer keys k_0..k_{i-1}.
            open_counts: (B, i) open-lineage counts D_{i-1, 0..i-1}.
            n_open: (B,) total open lineages F_{i-1, i-1}.
            step: 1-indexed event step i.
            n_tips: Leaf count n.
            m: Matrix size m.

        Returns:
            (B, i) pointer logits masked with -inf where open_counts == 0.
        """
        bsz = h_prev.shape[0]
        device = h_prev.device
        dtype = h_prev.dtype

        step_frac = torch.full((bsz, 1), step / m, device=device, dtype=dtype)
        n_open_frac = (n_open.to(dtype=dtype) / float(n_tips)).unsqueeze(-1)
        log_n = torch.full((bsz, 1), math.log(n_tips), device=device, dtype=dtype)

        q_i = self.q_proj(torch.cat([h_prev, step_frac, n_open_frac, log_n], dim=-1))
        scores = torch.einsum("bd,bid->bi", q_i, k_prefix) * self.scale

        deltas = torch.arange(step, 0, -1, device=device, dtype=dtype) / float(
            m
        )  # (i,)
        rel_d1 = torch.stack([deltas, torch.ones_like(deltas)], dim=-1)  # (i, 2)
        rel_d2 = torch.stack([deltas, torch.full_like(deltas, 2.0)], dim=-1)  # (i, 2)
        b1 = self.rel_mlp(rel_d1).squeeze(-1).unsqueeze(0)  # (1, i)
        b2 = self.rel_mlp(rel_d2).squeeze(-1).unsqueeze(0)  # (1, i)
        rel_bias = torch.where(open_counts > 1.5, b2, b1)

        active = open_counts > 0
        log_d = torch.log(open_counts.to(dtype=dtype).clamp_min(1.0))
        logits = log_d + scores + rel_bias
        return logits.masked_fill(~active, float("-inf"))


class DiagonalHead(nn.Module):
    """Strictly causal heterochronous diagonal head r_phi(e_i = -1 | s_{<i}, a_i).

    Reads [h_{i-1}, h_{a_i}, i/m, F_{i-1,i-1}/(m - i + 1), D_{i-1,a_i}].
    Final linear layer is zero-initialized so initialization matches either uniform (1/2)
    or exact ballot-number Dyck-path probabilities.
    """

    def __init__(self, d_model: int, d_hidden: int | None = None) -> None:
        super().__init__()
        hidden_dim = d_model if d_hidden is None else d_hidden
        self.net = nn.Sequential(
            nn.Linear(2 * d_model + 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.reset_residual_to_zero()

    def reset_residual_to_zero(self) -> None:
        final_layer = self.net[-1]
        assert isinstance(final_layer, nn.Linear)
        nn.init.zeros_(final_layer.weight)
        nn.init.zeros_(final_layer.bias)

    def forward(
        self,
        hidden: torch.Tensor,
        target_parents: torch.Tensor,
        open_before: torch.Tensor,
        n_open_before: torch.Tensor,
        m_sizes: torch.Tensor,
    ) -> torch.Tensor:
        """Return residual logits of shape (B, L) for e_i = -1."""
        bsz, seq_len, d_model = hidden.shape
        device = hidden.device
        dtype = hidden.dtype

        gather_idx = target_parents.unsqueeze(-1).expand(bsz, seq_len, d_model)
        h_parent = torch.gather(hidden, dim=1, index=gather_idx)  # (B, L, d_model)

        d_parent = torch.gather(
            open_before.to(dtype=dtype), dim=2, index=target_parents.unsqueeze(-1)
        ).squeeze(-1)  # (B, L)

        steps = torch.arange(1, seq_len + 1, device=device, dtype=dtype).unsqueeze(0)
        m_f = m_sizes.to(dtype=dtype).unsqueeze(1)
        step_frac = steps / m_f
        remaining = (m_f - steps + 1.0).clamp_min(1.0)
        n_open_ratio = n_open_before.to(dtype=dtype) / remaining

        inp = torch.cat(
            [
                hidden,
                h_parent,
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
        d_parent: torch.Tensor,
        n_open: torch.Tensor,
        step: int,
        m: int,
    ) -> torch.Tensor:
        """Return residual logit of shape (B,) for e_step = -1 at a single sampling step."""
        bsz = h_prev.shape[0]
        device = h_prev.device
        dtype = h_prev.dtype
        step_frac = torch.full((bsz, 1), step / float(m), device=device, dtype=dtype)
        n_open_ratio = (n_open.to(dtype=dtype) / float(m - step + 1)).unsqueeze(-1)
        inp = torch.cat(
            [
                h_prev,
                h_parent,
                step_frac,
                n_open_ratio,
                d_parent.to(dtype=dtype).unsqueeze(-1),
            ],
            dim=-1,
        )
        return self.net(inp).squeeze(-1)


def _ballot_log_odds_tensor(
    step: int,
    n_tips: int,
    n_open: torch.Tensor,
    nontrivial_mask: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Vectorized ballot log-odds for a single sampling step across a batch."""
    out = torch.zeros_like(n_open, dtype=dtype)
    if not bool(nontrivial_mask.any().item()):
        return out
    nf = n_open[nontrivial_mask].to(torch.float64)
    x = 0.5 * (step + nf - 1.0)
    y = 0.5 * (step - nf + 1.0)
    ratio = ((nf - 1.0) / (nf + 1.0)) * ((n_tips - y) / (n_tips - 1.0 - x))
    out[nontrivial_mask] = torch.log(ratio).to(dtype)
    return out


class ShapeLM(nn.Module):
    """Event-level causal pointer transformer for ranked tree shapes."""

    def __init__(self, config: ShapeLMConfig | None = None, **kwargs) -> None:
        super().__init__()
        if config is None:
            config = ShapeLMConfig(**kwargs)
        elif kwargs:
            raise ValueError(
                "Pass either a ShapeLMConfig or keyword arguments, not both"
            )
        self.config = config
        self.isochronous = config.isochronous

        self.input_proj = nn.Linear(TOKEN_DIM, config.d_model)
        self.blocks = nn.ModuleList(
            [
                CausalTransformerBlock(
                    d_model=config.d_model,
                    num_heads=config.num_heads,
                    d_ff=config.resolved_d_ff,
                    dropout=config.dropout,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(config.d_model)
        self.pointer_head = PointerHead(
            d_model=config.d_model,
            d_key=config.resolved_d_key,
            d_rel=config.d_rel,
        )
        self.diagonal_head: DiagonalHead | None = (
            None if config.isochronous else DiagonalHead(config.d_model)
        )

    def current_device(self) -> torch.device:
        return next(self.parameters()).device

    def current_dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode(self, tokens: torch.Tensor) -> torch.Tensor:
        """Encode (B, L, 7) token features into causal hidden states (B, L, d_model)."""
        h = self.input_proj(tokens.to(dtype=self.input_proj.weight.dtype))
        for block in self.blocks:
            h = block(h)
        return self.final_norm(h)

    def forward_distributions(
        self, batch: EventBatch
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute raw pointer logits (B, L, L) and optional diagonal logits (B, L)."""
        if batch.isochronous != self.isochronous:
            raise ValueError(
                f"Model isochronous={self.isochronous} does not match "
                f"batch isochronous={batch.isochronous}"
            )
        if batch.max_len == 0:
            empty_ptr = batch.tokens.new_zeros((batch.batch_size, 0, 0))
            empty_diag = (
                None
                if self.isochronous
                else batch.tokens.new_zeros((batch.batch_size, 0))
            )
            return empty_ptr, empty_diag

        hidden = self.encode(batch.tokens)
        ptr_logits = self.pointer_head(
            hidden=hidden,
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
                target_parents=batch.target_parents,
                open_before=batch.open_before,
                n_open_before=batch.n_open_before,
                m_sizes=batch.m_sizes,
            )
            if self.config.diagonal_init == "ballot":
                diag_logits = batch.ballot_log_odds.to(residual.dtype) + residual
            else:
                diag_logits = residual

        return ptr_logits, diag_logits

    def forward(self, batch: EventBatch) -> torch.Tensor:
        """Return exact event-level log-probability log P_phi(s) of shape (B,)."""
        if batch.max_len == 0:
            return batch.tokens.new_zeros((batch.batch_size,))

        ptr_logits, diag_logits = self.forward_distributions(batch)

        # Avoid NaN gradients on padded rows where all entries of ptr_logits are -inf.
        safe_logits = torch.where(
            batch.step_mask.unsqueeze(-1),
            ptr_logits,
            torch.zeros_like(ptr_logits),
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

    def log_prob(self, seqs: EventSequence | list[EventSequence]) -> torch.Tensor:
        """Convenience wrapper returning log P_phi(s) for one or more EventSequences."""
        seq_list = [seqs] if isinstance(seqs, EventSequence) else seqs
        batch = collate_events(
            seq_list, depth_norm=self.config.depth_norm, dtype=self.current_dtype()
        ).to(self.current_device())
        return self.forward(batch)

    @torch.no_grad()
    def event_conditionals(
        self, seq: EventSequence
    ) -> tuple[list[torch.Tensor], list[torch.Tensor | None]]:
        """Extract exact (q_list, r_minus_list) for a single EventSequence on CPU float64."""
        if seq.isochronous != self.isochronous:
            raise ValueError(
                f"Model isochronous={self.isochronous} != seq isochronous={seq.isochronous}"
            )
        batch = collate_events(
            [seq], depth_norm=self.config.depth_norm, dtype=self.current_dtype()
        ).to(self.current_device())
        ptr_logits, diag_logits = self.forward_distributions(batch)

        q_list: list[torch.Tensor] = []
        r_minus_list: list[torch.Tensor | None] = []
        for t in range(seq.length):
            step = t + 1
            q_i = F.softmax(ptr_logits[0, t, :step].to(torch.float64), dim=-1).cpu()
            q_list.append(q_i)
            if not self.isochronous and bool(batch.diag_nontrivial[0, t].item()):
                assert diag_logits is not None
                r_minus = torch.sigmoid(diag_logits[0, t].to(torch.float64)).cpu()
                r_minus_list.append(r_minus)
            else:
                r_minus_list.append(None)
        return q_list, r_minus_list

    @torch.no_grad()
    def sample(
        self,
        n_tips: int,
        n_samples: int = 1,
        *,
        generator: torch.Generator | None = None,
        temperature: float = 1.0,
    ) -> tuple[list[EventSequence], torch.Tensor]:
        """Autoregressively sample ranked tree shapes in O(n^2) using KV caching.

        Args:
            n_tips: Target leaf count n >= 2.
            n_samples: Number of independent samples B.
            generator: Optional PyTorch random generator (must match model device or CPU).
            temperature: Sampling temperature > 0 (log_probs are always exact at T=1
                unless temperature != 1, in which case they reflect the sampling dist).

        Returns:
            sequences: List of B valid EventSequences.
            log_probs: Tensor of shape (B,) containing exact log P(s) of each sample.
        """
        if n_tips < 2:
            raise ValueError(f"n_tips must be >= 2, got {n_tips}")
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}")
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")

        device = self.current_device()
        dtype = next(self.parameters()).dtype
        m = matrix_size(n_tips, self.isochronous)
        seq_len = m - 1

        if seq_len == 0:
            seqs = [
                EventSequence(parents=(), events=(), n_tips=n_tips, isochronous=True)
                for _ in range(n_samples)
            ]
            return seqs, torch.zeros(n_samples, device=device, dtype=dtype)

        # Pre-allocate per-layer KV caches: O(num_layers * B * L * d_model).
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

        # Pre-allocate cached pointer keys and hidden states (for diagonal head h_{a_i}).
        ptr_keys = torch.empty(
            (n_samples, seq_len, self.config.resolved_d_key), device=device, dtype=dtype
        )
        h_all = torch.empty(
            (n_samples, seq_len, self.config.d_model), device=device, dtype=dtype
        )

        # Running event state on device.
        open_counts = torch.zeros((n_samples, m), device=device, dtype=torch.long)
        open_counts[:, 0] = 2
        n_open = torch.full((n_samples,), 2, device=device, dtype=torch.long)
        depths = torch.zeros((n_samples, m), device=device, dtype=torch.long)

        parents_out = torch.zeros((n_samples, seq_len), device=device, dtype=torch.long)
        events_out = torch.ones((n_samples, seq_len), device=device, dtype=torch.long)
        total_log_probs = torch.zeros(n_samples, device=device, dtype=dtype)

        log_n = math.log(n_tips)
        log2_n = math.log2(n_tips)
        batch_arange = torch.arange(n_samples, device=device)

        # Current input token buffer u_t: starts at root sentinel u_0.
        u_t = torch.zeros((n_samples, 1, TOKEN_DIM), device=device, dtype=dtype)
        u_t[:, 0, 0] = 1.0
        u_t[:, 0, 4] = 2.0 / float(n_tips)
        u_t[:, 0, 6] = log_n

        for t in range(seq_len):
            step = t + 1

            # 1. Single-step causal Transformer forward with KV cache.
            h = self.input_proj(u_t)
            for layer_idx, block in enumerate(self.blocks):
                h = block(h, kv_cache=kv_caches[layer_idx], cache_pos=t)
            h = self.final_norm(h).squeeze(1)  # (B, d_model)
            h_all[:, t, :] = h
            ptr_keys[:, t, :] = self.pointer_head.k_proj(h)

            # 2. Sample parent a_step in O(step).
            logits = self.pointer_head.step_logits(
                h_prev=h,
                k_prefix=ptr_keys[:, :step, :],
                open_counts=open_counts[:, :step].to(dtype),
                n_open=n_open,
                step=step,
                n_tips=n_tips,
                m=m,
            )
            if temperature != 1.0:
                logits = logits / temperature
            log_probs_a = F.log_softmax(logits, dim=-1)
            probs_a = log_probs_a.exp()
            a_step = torch.multinomial(
                probs_a, num_samples=1, generator=generator
            ).squeeze(-1)
            total_log_probs = total_log_probs + log_probs_a[batch_arange, a_step]
            parents_out[:, t] = a_step

            # 3. Sample diagonal increment e_step (forced if isochronous or boundary).
            if self.isochronous:
                e_step = torch.ones(n_samples, device=device, dtype=torch.long)
            else:
                assert self.diagonal_head is not None
                can_down = n_open >= 2
                can_up = (n_open + 1) <= (m - step)
                nontrivial = can_down & can_up
                # Default forced value: -1 if can_down else +1
                e_step = torch.where(
                    can_down, -torch.ones_like(n_open), torch.ones_like(n_open)
                )

                if bool(nontrivial.any().item()):
                    h_parent = h_all[batch_arange, a_step]
                    d_parent = open_counts[batch_arange, a_step]
                    diag_logit = self.diagonal_head.step_logit(
                        h_prev=h,
                        h_parent=h_parent,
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
                    if temperature != 1.0:
                        diag_logit = diag_logit / temperature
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

                    log_r_minus = -F.softplus(-diag_logit)
                    log_r_plus = -F.softplus(diag_logit)
                    chosen_r_lp = torch.where(e_step == -1, log_r_minus, log_r_plus)
                    total_log_probs = total_log_probs + torch.where(
                        nontrivial, chosen_r_lp, torch.zeros_like(chosen_r_lp)
                    )
                events_out[:, t] = e_step

            # 4. Update running open-lineage state D_{step, .}, N_{step}, depth(step).
            open_counts[batch_arange, a_step] -= 1
            open_counts[:, step] = 1 + e_step
            n_open = n_open + e_step
            depth_step = depths[batch_arange, a_step] + 1
            depths[:, step] = depth_step

            # 5. Prepare next input token u_{step} if another step remains.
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

        parents_cpu = parents_out.cpu().tolist()
        events_cpu = events_out.cpu().tolist()
        sequences = [
            EventSequence(
                parents=tuple(p_row),
                events=tuple(e_row),
                n_tips=n_tips,
                isochronous=self.isochronous,
            )
            for p_row, e_row in zip(parents_cpu, events_cpu, strict=True)
        ]
        return sequences, total_log_probs


# Backwards-compatible aliases for legacy FARMRATS-Pointer names.
PointerConfig = ShapeLMConfig
FarmratsPointer = ShapeLM
