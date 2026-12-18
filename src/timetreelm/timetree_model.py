"""Shape-First full-timetree NLE model (Section 5 of sbi_direction.tex).

Implements the exact Shape-First factorization (Eq. 9 of sbi_direction.tex):
    p_phi(s, Delta t | n, M, theta)
        = P_{phi_F}(s | n, M, theta) * prod_{i=1}^{T} p_{phi_t}(Delta t_i | Delta t_{<i}, s, n, M, theta)

where:
- P_{phi_F} is a ConditionalShapeLM over ranked tree shape s.
- p_{phi_t} is a ConditionalTimingDecoder combining:
    1. A bidirectional AdaLN-conditioned Transformer encoder over all T shape intervals of s
       (so downstream branching structure informs earlier waiting times).
    2. A strictly causal AdaLN-conditioned Transformer decoder over shifted previous
       waiting-time features Delta t_{<i}.
    3. A conditional Gaussian mixture density over normalized log-waiting times
       u_tilde_i = log(N_{i-1} * Delta t_i / tau) with exact Jacobian -log(Delta t_i).

When `timescale_index` is specified (e.g., infectious_period = 1/gamma in BD/BDEI/BDSS),
the timing decoder enforces exact dimensional equivariance:
    p_{phi_t}(Delta t | s, theta_dimless, tau) = tau^{-T} p_{phi_t}(Delta t / tau | s, theta_dimless, 1),
so training on unit timescale generalizes exactly to arbitrary positive timescales tau > 0.
"""

from __future__ import annotations

import contextlib
import copy
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import qmc
from torch.utils.data import DataLoader, Dataset

from timetreelm.conditional import (
    ConditionalShapeLM,
    ConditionalTransformerBlock,
    ConditioningEncoder,
    EnsembleConditionalShapeLM,
)
from timetreelm.events import EventSequence
from timetreelm.sbi import LengthBucketBatchSampler
from timetreelm.timetree import (
    TIMING_SHAPE_DIM,
    Timetree,
    TimetreeBatch,
    TokenizedTimetreeExample,
    collate_timetrees,
    prepare_timetree_example,
)
from timetreelm.tokenizer import DepthNorm, collate_events, prepare_event_example
from timetreelm.training import TrainConfig, TrainResult, resolve_device

# Previous-interval causal timing features: [is_first, prev_u_tilde, log1p(elapsed/tau)]
PREV_TIME_DIM = 3
_LOG_TWO_PI = math.log(2.0 * math.pi)


@dataclass
class TimingDecoderConfig:
    """Configuration for ConditionalTimingDecoder."""

    theta_dim: int
    timescale_index: int | None = None
    include_root_stem: bool = True
    num_models: int = 1
    d_model: int = 64
    d_cond: int = 64
    num_heads: int = 4
    num_encoder_layers: int = 2
    num_decoder_layers: int = 2
    d_ff: int | None = None
    num_mixtures: int = 8
    dropout: float = 0.0
    depth_norm: DepthNorm = "log2"
    min_sigma: float = 1e-3

    def __post_init__(self) -> None:
        if self.theta_dim <= 0:
            raise ValueError(f"theta_dim must be positive, got {self.theta_dim}")
        if self.timescale_index is not None and not (
            0 <= self.timescale_index < self.theta_dim
        ):
            raise ValueError(
                f"timescale_index={self.timescale_index} out of range for theta_dim={self.theta_dim}"
            )
        if self.d_model <= 0 or self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} must be positive and divisible by num_heads={self.num_heads}"
            )
        if self.num_mixtures < 1:
            raise ValueError(f"num_mixtures must be >= 1, got {self.num_mixtures}")

    @property
    def cond_theta_dim(self) -> int:
        if self.timescale_index is None:
            return self.theta_dim
        return max(1, self.theta_dim - 1)

    @property
    def resolved_d_ff(self) -> int:
        return 4 * self.d_model if self.d_ff is None else self.d_ff


class BidirectionalConditionedBlock(nn.Module):
    """Pre-norm bidirectional Transformer block with AdaLN-Zero conditioning."""

    def __init__(
        self,
        d_model: int,
        d_cond: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.ada_lin = nn.Linear(d_cond, 6 * d_model)
        nn.init.zeros_(self.ada_lin.weight)
        nn.init.zeros_(self.ada_lin.bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Bidirectional attention over valid positions (key_padding_mask=True means valid)."""
        bsz, seq_len, d_model = x.shape
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada_lin(cond).chunk(
            6, dim=-1
        )
        h = self.norm1(x) * (1.0 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Additive float mask for SDPA: 0 on valid keys, -inf on padded keys.
        # Keep self-key unmasked on padded rows to avoid NaN softmax rows.
        valid_keys = key_padding_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, T)
        attn_mask = torch.zeros(
            (bsz, 1, seq_len, seq_len), device=x.device, dtype=q.dtype
        )
        attn_mask = attn_mask.masked_fill(~valid_keys, float("-inf"))
        eye = (
            torch.eye(seq_len, device=x.device, dtype=torch.bool)
            .unsqueeze(0)
            .unsqueeze(0)
        )
        attn_mask = attn_mask.masked_fill(eye, 0.0)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        x = x + gate1.unsqueeze(1) * self.proj(out)

        h2 = self.norm2(x) * (1.0 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)
        x = x + gate2.unsqueeze(1) * self.mlp(h2)
        return x


class ConditionalTimingDecoder(nn.Module):
    """Causal waiting-time density p_{phi_t}(Delta t | s, n, M, theta)."""

    def __init__(self, config: TimingDecoderConfig) -> None:
        super().__init__()
        self.config = config
        self.cond_encoder = ConditioningEncoder(
            theta_dim=config.cond_theta_dim,
            d_cond=config.d_cond,
            num_models=config.num_models,
        )
        self.shape_proj = nn.Linear(TIMING_SHAPE_DIM, config.d_model)
        self.encoder_blocks = nn.ModuleList(
            [
                BidirectionalConditionedBlock(
                    d_model=config.d_model,
                    d_cond=config.d_cond,
                    num_heads=config.num_heads,
                    d_ff=config.resolved_d_ff,
                    dropout=config.dropout,
                )
                for _ in range(config.num_encoder_layers)
            ]
        )
        self.encoder_norm = nn.LayerNorm(config.d_model)

        self.time_proj = nn.Linear(PREV_TIME_DIM, config.d_model)
        self.decoder_blocks = nn.ModuleList(
            [
                ConditionalTransformerBlock(
                    d_model=config.d_model,
                    d_cond=config.d_cond,
                    num_heads=config.num_heads,
                    d_ff=config.resolved_d_ff,
                    dropout=config.dropout,
                )
                for _ in range(config.num_decoder_layers)
            ]
        )
        self.decoder_norm = nn.LayerNorm(config.d_model)

        # Conditional Gaussian mixture head: K_mix * (logit_pi, mu, raw_sigma).
        self.gmm_head = nn.Linear(config.d_model, 3 * config.num_mixtures)
        self._init_gmm_head()

    def _init_gmm_head(self) -> None:
        # Spread initial mixture centers across typical log(N * Delta t) range [-3, 1].
        nn.init.zeros_(self.gmm_head.weight)
        with torch.no_grad():
            self.gmm_head.bias.zero_()
            k = self.config.num_mixtures
            centers = torch.linspace(-2.5, 0.5, k)
            self.gmm_head.bias[k : 2 * k].copy_(centers)
            # softplus(0.54) ~= 1.0 initial scale
            self.gmm_head.bias[2 * k :].fill_(0.54)

    def current_device(self) -> torch.device:
        return next(self.parameters()).device

    def current_dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _extract_cond_theta_and_tau(
        self, theta: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Split theta into conditioning coordinates and optional positive timescale tau."""
        idx = self.config.timescale_index
        if idx is None:
            return theta, None
        tau = theta[:, idx]
        if self.config.theta_dim == 1:
            cond_th = torch.zeros(
                (theta.shape[0], 1), device=theta.device, dtype=theta.dtype
            )
        else:
            keep = [j for j in range(self.config.theta_dim) if j != idx]
            cond_th = theta[:, keep]
        return cond_th, tau

    def set_theta_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """Set conditioning normalization from full theta (automatically slices out timescale_index)."""
        idx = self.config.timescale_index
        if idx is None:
            self.cond_encoder.set_normalization(mean, std)
        elif self.config.theta_dim == 1:
            self.cond_encoder.set_normalization(
                torch.zeros(1, dtype=mean.dtype), torch.ones(1, dtype=std.dtype)
            )
        else:
            keep = [j for j in range(self.config.theta_dim) if j != idx]
            self.cond_encoder.set_normalization(mean[keep], std[keep])

    def encode_shape(
        self,
        batch: TimetreeBatch,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        """Bidirectionally encode all T shape intervals conditioned on (theta, M, log n)."""
        h = self.shape_proj(batch.shape_tokens.to(dtype=cond.dtype))
        for block in self.encoder_blocks:
            h = block(h, cond, batch.step_mask)
        return self.encoder_norm(h)

    def encode_condition_and_shape(
        self,
        batch: TimetreeBatch,
        theta: torch.Tensor,
        model_id: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute timescale-independent (cond, h_shape) once for reuse across tau grids."""
        dtype = self.current_dtype()
        th = theta.to(dtype=dtype)
        cond_th, _ = self._extract_cond_theta_and_tau(th)
        log_n = torch.log(batch.n_tips.to(dtype=dtype))
        cond = self.cond_encoder(cond_th, log_n, model_id=model_id)
        h_shape = self.encode_shape(batch, cond)
        return cond, h_shape

    def _decode_mixture_params(
        self,
        batch: TimetreeBatch,
        cond: torch.Tensor,
        h_shape: torch.Tensor,
        tau: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run causal timing decoder given precomputed (cond, h_shape) and timescale tau."""
        dtype = h_shape.dtype
        wt = batch.waiting_times.to(dtype=dtype)
        n_open = batch.n_open_before.to(dtype=dtype)
        if tau is not None:
            tau_d = tau.to(device=wt.device, dtype=dtype)
            wt_scaled = wt / tau_d.unsqueeze(1)
        else:
            wt_scaled = wt
        u_tilde = torch.log(n_open * wt_scaled)

        # Strictly causal shifted previous-interval features (step 0 sees no waiting times).
        bsz, max_t = wt.shape
        prev_feat = torch.zeros(
            (bsz, max_t, PREV_TIME_DIM), device=wt.device, dtype=dtype
        )
        prev_feat[:, 0, 0] = 1.0  # start-of-sequence flag
        if max_t > 1:
            elapsed = torch.cumsum(
                torch.where(batch.step_mask, wt_scaled, torch.zeros_like(wt_scaled)),
                dim=1,
            )
            prev_feat[:, 1:, 1] = u_tilde[:, :-1].clamp(-20.0, 20.0)
            prev_feat[:, 1:, 2] = torch.log1p(elapsed[:, :-1].clamp_min(0.0))

        z = h_shape + self.time_proj(prev_feat)
        for block in self.decoder_blocks:
            z = block(z, cond)
        z = self.decoder_norm(z)

        raw = self.gmm_head(z)
        out_dtype = (
            torch.float32 if raw.dtype in (torch.bfloat16, torch.float16) else raw.dtype
        )
        raw = raw.to(dtype=out_dtype)
        pi_logits, mu, raw_sigma = raw.chunk(3, dim=-1)
        log_pi = F.log_softmax(pi_logits, dim=-1)
        sigma = F.softplus(raw_sigma) + self.config.min_sigma

        # Recompute target u_tilde in out_dtype for exact log-density & Jacobian.
        wt_f = batch.waiting_times.to(dtype=out_dtype)
        n_open_f = batch.n_open_before.to(dtype=out_dtype)
        if tau is not None:
            u_target = torch.log(n_open_f * wt_f) - torch.log(
                tau.to(device=wt.device, dtype=out_dtype)
            ).unsqueeze(1)
        else:
            u_target = torch.log(n_open_f * wt_f)
        return log_pi, mu, sigma, u_target

    def forward_mixture_params(
        self,
        batch: TimetreeBatch,
        theta: torch.Tensor,
        model_id: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (log_pi, mu, sigma, u_tilde_target) in at least float32."""
        dtype = self.current_dtype()
        th = theta.to(dtype=dtype)
        _, tau = self._extract_cond_theta_and_tau(th)
        cond, h_shape = self.encode_condition_and_shape(batch, th, model_id=model_id)
        return self._decode_mixture_params(batch, cond, h_shape, tau)

    def _mixture_step_log_probs(
        self,
        batch: TimetreeBatch,
        log_pi: torch.Tensor,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        u_target: torch.Tensor,
    ) -> torch.Tensor:
        out_dtype = log_pi.dtype
        diff = (u_target.unsqueeze(-1) - mu) / sigma
        comp_lp = log_pi - 0.5 * _LOG_TWO_PI - torch.log(sigma) - 0.5 * (diff * diff)
        u_lp = torch.logsumexp(comp_lp, dim=-1)  # (B, T)
        # Exact Jacobian: d(u_tilde_i) / d(Delta t_i) = 1 / Delta t_i.
        step_lp = u_lp - torch.log(batch.waiting_times.to(dtype=out_dtype))
        return torch.where(batch.step_mask, step_lp, torch.zeros_like(step_lp))

    def step_log_probs_from_encoded(
        self,
        batch: TimetreeBatch,
        cond: torch.Tensor,
        h_shape: torch.Tensor,
        tau: torch.Tensor | None,
    ) -> torch.Tensor:
        """Per-step timing log-densities using precomputed (cond, h_shape)."""
        log_pi, mu, sigma, u_target = self._decode_mixture_params(
            batch, cond, h_shape, tau
        )
        return self._mixture_step_log_probs(batch, log_pi, mu, sigma, u_target)

    def forward_from_encoded(
        self,
        batch: TimetreeBatch,
        cond: torch.Tensor,
        h_shape: torch.Tensor,
        tau: torch.Tensor | None,
    ) -> torch.Tensor:
        return self.step_log_probs_from_encoded(batch, cond, h_shape, tau).sum(dim=-1)

    def step_log_probs(
        self,
        batch: TimetreeBatch,
        theta: torch.Tensor,
        model_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return per-step timing log-densities of shape (B, T), zeroed outside step_mask."""
        log_pi, mu, sigma, u_target = self.forward_mixture_params(
            batch, theta, model_id=model_id
        )
        return self._mixture_step_log_probs(batch, log_pi, mu, sigma, u_target)

    def forward(
        self,
        batch: TimetreeBatch,
        theta: torch.Tensor,
        model_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return per-timetree timing log-density log p_{phi_t}(Delta t | s, n, M, theta)."""
        return self.step_log_probs(batch, theta, model_id=model_id).sum(dim=-1)

    def log_prob(
        self,
        timetrees: Timetree | list[Timetree],
        theta: torch.Tensor,
        model_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tt_list = [timetrees] if isinstance(timetrees, Timetree) else timetrees
        device = self.current_device()
        dtype = self.current_dtype()
        batch = collate_timetrees(
            tt_list,
            include_root_stem=self.config.include_root_stem,
            depth_norm=self.config.depth_norm,
            dtype=dtype,
        ).to(device)
        th_t = theta.to(device=device, dtype=dtype)
        if th_t.ndim == 1:
            th_t = th_t.unsqueeze(0).expand(batch.batch_size, -1)
        if model_id is not None:
            model_id = model_id.to(device=device)
            if model_id.ndim == 0:
                model_id = model_id.expand(batch.batch_size)
        return self.forward(batch, th_t, model_id=model_id)

    @torch.no_grad()
    def sample_waiting_times(
        self,
        seq: EventSequence,
        theta: torch.Tensor,
        *,
        model_id: int = 0,
        generator: torch.Generator | None = None,
    ) -> Timetree:
        """Autoregressively sample waiting times Delta t | (s, n, M, theta)."""
        device = self.current_device()
        dtype = self.current_dtype()
        inc_stem = self.config.include_root_stem
        # Build dummy Timetree with unit waiting times to obtain exact shape_tokens & n_open.
        dummy = Timetree(
            seq=seq,
            waiting_times=np.ones(seq.m, dtype=np.float64),
            root_stem=1.0 if inc_stem else None,
        )
        batch = collate_timetrees(
            [dummy],
            include_root_stem=inc_stem,
            depth_norm=self.config.depth_norm,
            dtype=dtype,
        ).to(device)

        th = theta.to(device=device, dtype=dtype)
        if th.ndim == 1:
            th = th.unsqueeze(0)
        mid = (
            torch.tensor([model_id], device=device, dtype=torch.long)
            if self.config.num_models > 1
            else None
        )
        cond_th, tau = self._extract_cond_theta_and_tau(th)
        tau_val = float(tau[0].item()) if tau is not None else 1.0
        log_n = torch.log(batch.n_tips.to(dtype=dtype))
        cond = self.cond_encoder(cond_th, log_n, model_id=mid)
        h_shape = self.encode_shape(batch, cond)  # (1, T, d_model)

        t_len = batch.max_len
        n_open_np = batch.n_open_before[0].cpu().numpy()
        prev_feat = torch.zeros((1, t_len, PREV_TIME_DIM), device=device, dtype=dtype)
        prev_feat[0, 0, 0] = 1.0

        sampled_wt = np.empty(t_len, dtype=np.float64)
        elapsed_scaled = 0.0

        for step in range(t_len):
            z = h_shape[:, : step + 1, :] + self.time_proj(prev_feat[:, : step + 1, :])
            for block in self.decoder_blocks:
                z = block(z, cond)
            z_last = self.decoder_norm(z)[:, -1, :]
            raw = self.gmm_head(z_last).to(torch.float64)
            pi_logits, mu, raw_sigma = raw.chunk(3, dim=-1)
            probs = F.softmax(pi_logits, dim=-1)
            comp = int(
                torch.multinomial(probs, num_samples=1, generator=generator).item()
            )
            m_c = float(mu[0, comp].item())
            s_c = float((F.softplus(raw_sigma[0, comp]) + self.config.min_sigma).item())
            eps = float(torch.randn((), device=device, generator=generator).item())
            u_i = m_c + s_c * eps
            dt_scaled = math.exp(u_i) / float(n_open_np[step])
            sampled_wt[step] = max(dt_scaled * tau_val, 1e-12)
            elapsed_scaled += dt_scaled
            if step + 1 < t_len:
                prev_feat[0, step + 1, 1] = max(-20.0, min(20.0, u_i))
                prev_feat[0, step + 1, 2] = math.log1p(max(0.0, elapsed_scaled))

        if inc_stem:
            return Timetree(
                seq=seq,
                waiting_times=sampled_wt[1:],
                root_stem=float(sampled_wt[0]),
            )
        return Timetree(seq=seq, waiting_times=sampled_wt, root_stem=None)


class EnsembleTimingDecoder(nn.Module):
    """Per-step mixture ensemble of ConditionalTimingDecoder models.

    Defines a strictly normalized, dimensionally equivariant timing density:
        p_ens(Delta t_i | s, Delta t_{<i}, theta) = (1 / M) sum_r p_{psi_r}(Delta t_i | ...).
    """

    def __init__(self, members: list[ConditionalTimingDecoder]) -> None:
        super().__init__()
        if len(members) == 0:
            raise ValueError("EnsembleTimingDecoder requires at least one member")
        ref = members[0].config
        for m in members[1:]:
            if m.config.theta_dim != ref.theta_dim:
                raise ValueError("All timing ensemble members must share theta_dim")
            if m.config.include_root_stem != ref.include_root_stem:
                raise ValueError(
                    "All timing ensemble members must share include_root_stem"
                )
        self.members = nn.ModuleList(members)
        self.config = ref

    def current_device(self) -> torch.device:
        return self.members[0].current_device()

    def current_dtype(self) -> torch.dtype:
        return self.members[0].current_dtype()

    def num_parameters(self) -> int:
        return sum(m.num_parameters() for m in self.members)

    def encode_condition_and_shape(
        self,
        batch: TimetreeBatch,
        theta: torch.Tensor,
        model_id: torch.Tensor | None = None,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Precompute timescale-independent (cond, h_shape) per ensemble member."""
        return [
            m.encode_condition_and_shape(batch, theta, model_id=model_id)
            for m in self.members
        ]

    def step_log_probs_from_encoded(
        self,
        batch: TimetreeBatch,
        encoded: list[tuple[torch.Tensor, torch.Tensor]],
        tau: torch.Tensor | None,
    ) -> torch.Tensor:
        if len(self.members) == 1:
            c0, h0 = encoded[0]
            return self.members[0].step_log_probs_from_encoded(batch, c0, h0, tau)
        log_m = math.log(len(self.members))
        stacked = torch.stack(
            [
                m.step_log_probs_from_encoded(batch, c, h, tau)
                for m, (c, h) in zip(self.members, encoded, strict=True)
            ],
            dim=0,
        )
        ens_step = torch.logsumexp(stacked, dim=0) - log_m
        return torch.where(batch.step_mask, ens_step, torch.zeros_like(ens_step))

    def forward_from_encoded(
        self,
        batch: TimetreeBatch,
        encoded: list[tuple[torch.Tensor, torch.Tensor]],
        tau: torch.Tensor | None,
    ) -> torch.Tensor:
        return self.step_log_probs_from_encoded(batch, encoded, tau).sum(dim=-1)

    def step_log_probs(
        self,
        batch: TimetreeBatch,
        theta: torch.Tensor,
        model_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if len(self.members) == 1:
            return self.members[0].step_log_probs(batch, theta, model_id=model_id)
        log_m = math.log(len(self.members))
        stacked = torch.stack(
            [m.step_log_probs(batch, theta, model_id=model_id) for m in self.members],
            dim=0,
        )
        ens_step = torch.logsumexp(stacked, dim=0) - log_m
        return torch.where(batch.step_mask, ens_step, torch.zeros_like(ens_step))

    def forward(
        self,
        batch: TimetreeBatch,
        theta: torch.Tensor,
        model_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.step_log_probs(batch, theta, model_id=model_id).sum(dim=-1)

    def log_prob(
        self,
        timetrees: Timetree | list[Timetree],
        theta: torch.Tensor,
        model_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tt_list = [timetrees] if isinstance(timetrees, Timetree) else timetrees
        device = self.current_device()
        dtype = self.current_dtype()
        batch = collate_timetrees(
            tt_list,
            include_root_stem=self.config.include_root_stem,
            depth_norm=self.config.depth_norm,
            dtype=dtype,
        ).to(device)
        th_t = theta.to(device=device, dtype=dtype)
        if th_t.ndim == 1:
            th_t = th_t.unsqueeze(0).expand(batch.batch_size, -1)
        if model_id is not None:
            model_id = model_id.to(device=device)
            if model_id.ndim == 0:
                model_id = model_id.expand(batch.batch_size)
        return self.forward(batch, th_t, model_id=model_id)


    @torch.no_grad()
    def sample_waiting_times(
        self,
        seq: EventSequence,
        theta: torch.Tensor,
        *,
        model_id: int = 0,
        generator: torch.Generator | None = None,
    ) -> Timetree:
        """Autoregressively sample waiting times from the exact per-step mixture."""
        if len(self.members) == 1:
            return self.members[0].sample_waiting_times(
                seq, theta, model_id=model_id, generator=generator
            )

        device = self.current_device()
        dtype = self.current_dtype()
        inc_stem = self.config.include_root_stem
        dummy = Timetree(
            seq=seq,
            waiting_times=np.ones(seq.m, dtype=np.float64),
            root_stem=1.0 if inc_stem else None,
        )
        batch = collate_timetrees(
            [dummy],
            include_root_stem=inc_stem,
            depth_norm=self.config.depth_norm,
            dtype=dtype,
        ).to(device)

        th = theta.to(device=device, dtype=dtype)
        if th.ndim == 1:
            th = th.unsqueeze(0)
        mid = (
            torch.tensor([model_id], device=device, dtype=torch.long)
            if self.config.num_models > 1
            else None
        )
        _, tau = self.members[0]._extract_cond_theta_and_tau(th)
        tau_val = float(tau[0].item()) if tau is not None else 1.0
        encoded = self.encode_condition_and_shape(batch, th, model_id=mid)

        t_len = batch.max_len
        n_open_np = batch.n_open_before[0].cpu().numpy()
        prev_feat = torch.zeros((1, t_len, PREV_TIME_DIM), device=device, dtype=dtype)
        prev_feat[0, 0, 0] = 1.0

        sampled_wt = np.empty(t_len, dtype=np.float64)
        elapsed_scaled = 0.0
        n_members = len(self.members)

        for step in range(t_len):
            m_idx = int(
                torch.randint(
                    0, n_members, (1,), device=device, generator=generator
                ).item()
            )
            member = self.members[m_idx]
            cond, h_shape = encoded[m_idx]
            z = h_shape[:, : step + 1, :] + member.time_proj(prev_feat[:, : step + 1, :])
            for block in member.decoder_blocks:
                z = block(z, cond)
            z_last = member.decoder_norm(z)[:, -1, :]
            raw = member.gmm_head(z_last).to(torch.float64)
            pi_logits, mu, raw_sigma = raw.chunk(3, dim=-1)
            probs = F.softmax(pi_logits, dim=-1)
            comp = int(
                torch.multinomial(probs, num_samples=1, generator=generator).item()
            )
            m_c = float(mu[0, comp].item())
            s_c = float((F.softplus(raw_sigma[0, comp]) + member.config.min_sigma).item())
            eps = float(torch.randn((), device=device, generator=generator).item())
            u_i = m_c + s_c * eps
            dt_scaled = math.exp(u_i) / float(n_open_np[step])
            sampled_wt[step] = max(dt_scaled * tau_val, 1e-12)
            elapsed_scaled += dt_scaled
            if step + 1 < t_len:
                prev_feat[0, step + 1, 1] = max(-20.0, min(20.0, u_i))
                prev_feat[0, step + 1, 2] = math.log1p(max(0.0, elapsed_scaled))

        if inc_stem:
            return Timetree(
                seq=seq,
                waiting_times=sampled_wt[1:],
                root_stem=float(sampled_wt[0]),
            )
        return Timetree(seq=seq, waiting_times=sampled_wt, root_stem=None)


class TimetreeLM(nn.Module):
    """Joint shape-time TimetreeLM model: p_phi(s | eta) * p_psi(Delta t | s, eta, tau)."""

    def __init__(
        self,
        shape_model: ConditionalShapeLM | EnsembleConditionalShapeLM,
        timing_model: ConditionalTimingDecoder | EnsembleTimingDecoder,
        *,
        shape_param_indices: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        self.shape_model = shape_model
        self.timing_model = timing_model
        if shape_param_indices is None:
            if shape_model.config.theta_dim != timing_model.config.theta_dim:
                raise ValueError(
                    "Provide shape_param_indices when shape_model.theta_dim != timing_model.theta_dim"
                )
            self.shape_param_indices = tuple(range(timing_model.config.theta_dim))
        else:
            if len(shape_param_indices) != shape_model.config.theta_dim:
                raise ValueError(
                    f"len(shape_param_indices)={len(shape_param_indices)} != "
                    f"shape_model.theta_dim={shape_model.config.theta_dim}"
                )
            self.shape_param_indices = tuple(shape_param_indices)

    def _slice_shape_theta(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.ndim == 1:
            return theta[list(self.shape_param_indices)]
        return theta[:, list(self.shape_param_indices)]

    def shape_log_prob(
        self,
        timetrees: Timetree | list[Timetree],
        theta: torch.Tensor,
        model_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tt_list = [timetrees] if isinstance(timetrees, Timetree) else timetrees
        seqs = [tt.seq for tt in tt_list]
        return self.shape_model.log_prob(
            seqs, self._slice_shape_theta(theta), model_id=model_id
        )

    def timing_log_prob(
        self,
        timetrees: Timetree | list[Timetree],
        theta: torch.Tensor,
        model_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.timing_model.log_prob(timetrees, theta, model_id=model_id)

    def log_prob(
        self,
        timetrees: Timetree | list[Timetree],
        theta: torch.Tensor,
        model_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.shape_log_prob(
            timetrees, theta, model_id=model_id
        ) + self.timing_log_prob(timetrees, theta, model_id=model_id)

    @torch.no_grad()
    def sample(
        self,
        n_tips: int,
        theta: torch.Tensor,
        n_samples: int = 1,
        *,
        model_id: int = 0,
        generator: torch.Generator | None = None,
    ) -> tuple[list[Timetree], torch.Tensor]:
        """Autoregressively sample full timetrees T = (s, Delta t) | (n, M, theta).

        Draws ranked tree shapes s from ``self.shape_model`` and then draws
        shape-conditioned waiting times Delta t | s from ``self.timing_model``.
        Returns ``(timetrees, log_probs)`` where ``log_probs`` matches ``self.log_prob``.
        """
        if not isinstance(self.shape_model, ConditionalShapeLM):
            if len(self.shape_model.members) == 1:
                shape_sampler = self.shape_model.members[0]
            else:
                raise NotImplementedError(
                    "Joint sampling is currently supported for single ConditionalShapeLM "
                    "shape components (or 1-member ensembles)."
                )
        else:
            shape_sampler = self.shape_model

        device = self.timing_model.current_device()
        dtype = self.timing_model.current_dtype()
        th = theta.to(device=device, dtype=dtype)
        if th.ndim == 1:
            th_batch = th.unsqueeze(0).expand(n_samples, -1)
        elif th.shape[0] == n_samples:
            th_batch = th
        else:
            raise ValueError(
                f"Expected 1D theta or batch of {n_samples}, got {tuple(th.shape)}"
            )

        th_shape = self._slice_shape_theta(th_batch)
        seqs, _ = shape_sampler.sample(
            n_tips=n_tips,
            theta=th_shape,
            n_samples=n_samples,
            model_id=model_id,
            generator=generator,
        )
        timetrees = [
            self.timing_model.sample_waiting_times(
                seq, th_batch[i], model_id=model_id, generator=generator
            )
            for i, seq in enumerate(seqs)
        ]
        mid_t = (
            torch.full((n_samples,), model_id, device=device, dtype=torch.long)
            if (
                self.shape_model.config.num_models > 1
                or self.timing_model.config.num_models > 1
            )
            else None
        )
        log_probs = self.log_prob(timetrees, th_batch, model_id=mid_t)
        return timetrees, log_probs


# Backwards-compatible alias for the original joint model name.
ShapeFirstTimetreeModel = TimetreeLM


# ======================================================================
# Training, checkpointing, QMC inference, and nested Fisher decomposition
# ======================================================================


class ConditionalTimetreeDataset(
    Dataset[tuple[TokenizedTimetreeExample, np.ndarray, int]]
):
    """Dataset of pre-tokenized (Timetree, theta, model_id) training pairs."""

    def __init__(
        self,
        timetrees: list[Timetree],
        thetas: np.ndarray,
        model_ids: np.ndarray | None = None,
        *,
        include_root_stem: bool = True,
        depth_norm: DepthNorm = "log2",
    ) -> None:
        if len(timetrees) == 0:
            raise ValueError(
                "ConditionalTimetreeDataset requires at least one timetree"
            )
        theta_arr = np.asarray(thetas, dtype=np.float32)
        if theta_arr.ndim == 1:
            theta_arr = theta_arr[:, None]
        if theta_arr.shape[0] != len(timetrees):
            raise ValueError(
                f"len(timetrees)={len(timetrees)} != len(thetas)={theta_arr.shape[0]}"
            )
        self.examples = [
            prepare_timetree_example(
                tt, include_root_stem=include_root_stem, depth_norm=depth_norm
            )
            for tt in timetrees
        ]
        self.thetas = theta_arr
        self.model_ids = (
            np.zeros(len(timetrees), dtype=np.int64)
            if model_ids is None
            else np.asarray(model_ids, dtype=np.int64)
        )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> tuple[TokenizedTimetreeExample, np.ndarray, int]:
        return self.examples[idx], self.thetas[idx], int(self.model_ids[idx])


def collate_conditional_timetrees(
    items: list[tuple[TokenizedTimetreeExample, np.ndarray, int]],
) -> tuple[TimetreeBatch, torch.Tensor, torch.Tensor]:
    examples = [it[0] for it in items]
    thetas = torch.from_numpy(np.stack([it[1] for it in items], axis=0))
    model_ids = torch.tensor([it[2] for it in items], dtype=torch.long)
    return collate_timetrees(examples), thetas, model_ids


@torch.no_grad()
def evaluate_timing_nll(
    model: ConditionalTimingDecoder,
    dataset: ConditionalTimetreeDataset,
    *,
    batch_size: int = 64,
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
        collate_fn=collate_conditional_timetrees,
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
        mid_in = mid.to(dev) if model.config.num_models > 1 else None
        with ctx:
            nll_sum = (-model(batch, theta, model_id=mid_in)).float().sum().item()
        total_nll += float(nll_sum)
        total_count += batch.batch_size
    if was_training:
        model.train()
    return total_nll / total_count


def train_timing_decoder(
    model: ConditionalTimingDecoder,
    train_timetrees: list[Timetree],
    train_thetas: np.ndarray,
    *,
    val_timetrees: list[Timetree] | None = None,
    val_thetas: np.ndarray | None = None,
    train_model_ids: np.ndarray | None = None,
    val_model_ids: np.ndarray | None = None,
    config: TrainConfig | None = None,
    loss_mode: Literal["per_event", "per_tree"] = "per_event",
) -> TrainResult:
    """Train ConditionalTimingDecoder by amortized conditional maximum likelihood."""
    cfg = TrainConfig() if config is None else config
    if cfg.seed is not None:
        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)

    dev = resolve_device(cfg.device)
    model.to(dev)

    train_ds = ConditionalTimetreeDataset(
        train_timetrees,
        train_thetas,
        train_model_ids,
        include_root_stem=model.config.include_root_stem,
        depth_norm=model.config.depth_norm,
    )
    mean = torch.from_numpy(train_ds.thetas.mean(axis=0))
    std = torch.from_numpy(train_ds.thetas.std(axis=0)).clamp_min(1e-6)
    model.set_theta_normalization(mean, std)

    val_ds: ConditionalTimetreeDataset | None = None
    if val_timetrees is not None and val_thetas is not None:
        val_ds = ConditionalTimetreeDataset(
            val_timetrees,
            val_thetas,
            val_model_ids,
            include_root_stem=model.config.include_root_stem,
            depth_norm=model.config.depth_norm,
        )

    gen = torch.Generator()
    if cfg.seed is not None:
        gen.manual_seed(cfg.seed)

    if cfg.bucket_by_length:
        lengths = [len(ex.waiting_times) for ex in train_ds.examples]
        batch_sampler = LengthBucketBatchSampler(lengths, cfg.batch_size, seed=cfg.seed)
        loader = DataLoader(
            train_ds,
            batch_sampler=batch_sampler,
            collate_fn=collate_conditional_timetrees,
        )
    else:
        loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            collate_fn=collate_conditional_timetrees,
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
    use_amp = cfg.amp and dev.type == "cuda"

    t0 = time.perf_counter()
    for _ in range(cfg.epochs):
        model.train()
        ep_nll = 0.0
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
                if loss_mode == "per_event":
                    loss = (-lp / batch.lengths.to(lp.dtype)).mean()
                else:
                    loss = (-lp).mean()
            loss.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            ep_nll += float((-lp).sum().item())
            n_seen += batch.batch_size
        if scheduler is not None:
            scheduler.step()
        train_hist.append(ep_nll / n_seen)

        if val_ds is not None:
            val_nll = evaluate_timing_nll(
                model,
                val_ds,
                batch_size=max(64, cfg.batch_size),
                device=dev,
                amp=cfg.amp,
            )
            val_hist.append(val_nll)
            if best_val is None or val_nll < best_val:
                best_val = val_nll
                best_state = copy.deepcopy(model.state_dict())

    if cfg.restore_best and best_state is not None:
        model.load_state_dict(best_state)
    elapsed = time.perf_counter() - t0
    return TrainResult(
        train_nll_history=train_hist,
        val_nll_history=val_hist,
        best_val_nll=best_val,
        elapsed_seconds=elapsed,
    )


def save_timing_checkpoint(
    path: str | Path,
    model: ConditionalTimingDecoder,
    extra: dict[str, object] | None = None,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "config": asdict(model.config),
        "state_dict": model.state_dict(),
    }
    if extra is not None:
        payload["extra"] = extra
    torch.save(payload, p)


def load_timing_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device | None = None,
) -> tuple[ConditionalTimingDecoder, dict[str, object]]:
    dev = resolve_device(device)
    payload = torch.load(Path(path), map_location=dev, weights_only=False)
    cfg = TimingDecoderConfig(**payload["config"])
    model = ConditionalTimingDecoder(cfg).to(dev)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload.get("extra", {})


@torch.no_grad()
def evaluate_timetree_qmc_matrices(
    joint_model: TimetreeLM,
    timetrees: list[Timetree],
    free_indices: tuple[int, ...],
    free_bounds: tuple[tuple[float, float], ...],
    *,
    fixed_values_per_tree: np.ndarray | None = None,
    n_samples: int = 256,
    model_id: int = 0,
    batch_size: int = 64,
    seed: int = 0,
    amp: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate (K, S) shape and timing log-likelihood matrices at S Sobol points.

    Returns:
        (theta_free_points (S, d_free), shape_ll (K, S), timing_ll (K, S)).
        The full timetree log-likelihood matrix is shape_ll + timing_ll.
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
    free_pts = qmc.scale(unit, low, high)

    shape_m = joint_model.shape_model
    time_m = joint_model.timing_model
    dev = time_m.current_device()
    dtype = time_m.current_dtype()
    shape_m.eval()
    time_m.eval()
    use_amp = amp and dev.type == "cuda"
    ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if use_amp
        else contextlib.nullcontext()
    )

    k_trees = len(timetrees)
    theta_dim = time_m.config.theta_dim
    fixed_arr = (
        np.zeros((k_trees, theta_dim), dtype=np.float64)
        if fixed_values_per_tree is None
        else np.asarray(fixed_values_per_tree, dtype=np.float64)
    )

    shape_ll = np.empty((k_trees, n_samples), dtype=np.float64)
    timing_ll = np.empty((k_trees, n_samples), dtype=np.float64)

    for k_idx, tt in enumerate(timetrees):
        s_ex = prepare_event_example(tt.seq, depth_norm=shape_m.config.depth_norm)
        t_ex = prepare_timetree_example(
            tt,
            include_root_stem=time_m.config.include_root_stem,
            depth_norm=time_m.config.depth_norm,
        )
        full_theta = np.broadcast_to(
            fixed_arr[k_idx : k_idx + 1], (n_samples, theta_dim)
        ).copy()
        for col_i, th_i in enumerate(free_indices):
            full_theta[:, th_i] = free_pts[:, col_i]

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            chunk = end - start
            th_t = torch.tensor(full_theta[start:end], device=dev, dtype=dtype)
            th_shape = joint_model._slice_shape_theta(th_t)

            s_batch = collate_events([s_ex] * chunk, dtype=dtype).to(dev)
            t_batch = collate_timetrees([t_ex] * chunk, dtype=dtype).to(dev)
            mid_s = (
                torch.full((chunk,), model_id, device=dev, dtype=torch.long)
                if shape_m.config.num_models > 1
                else None
            )
            mid_t = (
                torch.full((chunk,), model_id, device=dev, dtype=torch.long)
                if time_m.config.num_models > 1
                else None
            )
            with ctx:
                s_lp = shape_m(s_batch, th_shape, model_id=mid_s).float()
                t_lp = time_m(t_batch, th_t, model_id=mid_t).float()
            shape_ll[k_idx, start:end] = s_lp.cpu().numpy()
            timing_ll[k_idx, start:end] = t_lp.cpu().numpy()

    return free_pts, shape_ll, timing_ll


@dataclass
class NestedFisherDecomposition:
    """Nested shape-vs-timing empirical Fisher decomposition (Eq. 9 of sbi_direction.tex)."""

    fisher_shape: np.ndarray  # (d, d) Cov/outer-product of nabla_theta log P_shape
    fisher_timing: np.ndarray  # (d, d) Cov/outer-product of nabla_theta log p_timing
    fisher_total: np.ndarray  # (d, d) Cov/outer-product of nabla_theta log p_total
    cross_cov: np.ndarray  # (d, d) E[s_shape s_timing^T] (near 0 if well-calibrated)
    shape_fraction_diag: np.ndarray  # (d,) diag(I_shape) / diag(I_shape + I_timing)


def nested_fisher_decomposition(
    joint_model: TimetreeLM,
    timetrees: list[Timetree],
    theta_true: np.ndarray,
    *,
    model_id: int = 0,
) -> NestedFisherDecomposition:
    """Compute nested empirical Fisher decomposition I_total = I_shape + I_timing at theta_true."""
    device = joint_model.timing_model.current_device()
    dtype = joint_model.timing_model.current_dtype()
    joint_model.eval()

    th_np = np.asarray(theta_true, dtype=np.float64).reshape(-1)
    d = th_np.shape[0]
    n_trees = len(timetrees)
    s_scores = np.zeros((n_trees, d), dtype=np.float64)
    t_scores = np.zeros((n_trees, d), dtype=np.float64)

    for idx, tt in enumerate(timetrees):
        th = torch.tensor(th_np, device=device, dtype=dtype, requires_grad=True)
        mid = (
            torch.tensor([model_id], device=device, dtype=torch.long)
            if (
                joint_model.shape_model.config.num_models > 1
                or joint_model.timing_model.config.num_models > 1
            )
            else None
        )
        lp_s = joint_model.shape_log_prob(tt, th, model_id=mid)[0]
        g_s = torch.autograd.grad(lp_s, th, allow_unused=True)[0]
        if g_s is not None:
            s_scores[idx] = g_s.detach().cpu().numpy()

        th2 = torch.tensor(th_np, device=device, dtype=dtype, requires_grad=True)
        lp_t = joint_model.timing_log_prob(tt, th2, model_id=mid)[0]
        g_t = torch.autograd.grad(lp_t, th2, allow_unused=True)[0]
        if g_t is not None:
            t_scores[idx] = g_t.detach().cpu().numpy()

    tot_scores = s_scores + t_scores
    i_shape = (s_scores.T @ s_scores) / n_trees
    i_timing = (t_scores.T @ t_scores) / n_trees
    i_total = (tot_scores.T @ tot_scores) / n_trees
    cross = (s_scores.T @ t_scores) / n_trees
    denom = np.maximum(np.diag(i_shape) + np.diag(i_timing), 1e-12)
    shape_frac = np.diag(i_shape) / denom
    return NestedFisherDecomposition(
        fisher_shape=i_shape,
        fisher_timing=i_timing,
        fisher_total=i_total,
        cross_cov=cross,
        shape_fraction_diag=shape_frac,
    )
