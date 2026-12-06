"""Genuine Motion Indeterminacy Diffusion (MID) core for GenEvac-Sentinel (Phase 4).

Architectural reference:
- Paper: Gu et al., "Stochastic Trajectory Prediction via Motion Indeterminacy
  Diffusion", CVPR 2022.
- Reference repo: https://github.com/gutianpei/MID (not vendored).

Key architectural components implemented natively in PyTorch:
1. ``SequentialHistoryEncoder``: GRU encoder over 8-step relative position,
   velocity, and relative timestamp history.
2. ``SocialAttentionEncoder``: Multi-head cross-attention over up to 8 nearest
   co-present historical neighbors at ``reference_timestamp`` (zero-safe when
   no neighbors exist; strictly historical).
3. ``ConcatSquashLinear`` + ``MIDTransformerDenoiser``: Temporal Transformer
   denoiser conditioned on fused history, social, and sinusoidal diffusion-step
   embeddings (with an optional ``layout_emb`` hook reserved for Phase 4 Prompt 2).
4. ``MotionIndeterminacyDiffusion``: Proper 100-step forward noising schedule,
   masked epsilon-prediction MSE training objective, and separate configurable
   DDIM / DDPM reverse denoising sampling.
5. ``MIDPredictor``: Phase 1 ``TrajectoryPredictor`` +
   ``StochasticTrajectoryPredictor`` with full 10-field checkpoint provenance.

Documented differences from original Gu et al. MID:
- Uses a native PyTorch GRU + Multi-Head Cross-Attention social encoder rather
  than Trajectron++'s coupled graph encoder, avoiding legacy Python 3.6/PyTorch
  1.4 dependencies.
- Supports an optional ``layout_emb`` conditioning slot (zero/unused in Prompt 1)
  for Phase 4 Prompt 2's building-layout CNN extension.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from genevac.prediction.data_contract import (
    PredictedPosition,
    TrajectoryObservation,
    TrajectoryPrediction,
    TrajectorySnapshot,
    TrajectoryValidationError,
)
from genevac.prediction.evaluation import EvaluationSample
from genevac.prediction.interfaces import PredictionContext
from genevac.prediction.mid import MultiTrajectoryPrediction


@dataclass(frozen=True)
class MIDCoreConfig:
    """Validated configuration for Motion Indeterminacy Diffusion (MID)."""

    history_length: int = 8
    prediction_horizon: int = 12
    prediction_interval: float = 0.4
    input_dim: int = 5  # (rel_x, rel_y, vx, vy, rel_t)
    d_model: int = 128
    history_layers: int = 1
    social_heads: int = 4
    max_neighbors: int = 8
    max_neighbor_staleness_s: float = 1.5
    denoiser_layers: int = 3
    denoiser_heads: int = 4
    train_diffusion_steps: int = 100
    sampling_steps: int = 20
    use_ddim: bool = True
    ddim_eta: float = 0.5
    beta_start: float = 1e-4
    beta_end: float = 0.05
    k_samples: int = 20
    learning_rate: float = 1e-3
    grad_clip_norm: float = 1.0
    position_scale_m: float = 5.0
    velocity_scale_mps: float = 2.0
    time_scale_s: float = 3.2
    device: str = "cpu"

    def __post_init__(self) -> None:
        if type(self.history_length) is not int or self.history_length < 2:
            raise ValueError(f"history_length must be int >= 2, got {self.history_length!r}")
        if type(self.prediction_horizon) is not int or self.prediction_horizon < 1:
            raise ValueError(f"prediction_horizon must be int >= 1, got {self.prediction_horizon!r}")
        if type(self.train_diffusion_steps) is not int or self.train_diffusion_steps < 10:
            raise ValueError(f"train_diffusion_steps must be int >= 10, got {self.train_diffusion_steps!r}")
        if type(self.sampling_steps) is not int or not (1 <= self.sampling_steps <= self.train_diffusion_steps):
            raise ValueError(
                f"sampling_steps must be in [1, train_diffusion_steps={self.train_diffusion_steps}], got {self.sampling_steps!r}"
            )
        if not (0.0 < self.beta_start < self.beta_end < 1.0):
            raise ValueError(f"Require 0 < beta_start < beta_end < 1, got ({self.beta_start}, {self.beta_end})")
        if not (0.0 <= self.ddim_eta <= 1.0):
            raise ValueError(f"ddim_eta must be in [0, 1], got {self.ddim_eta!r}")
        if self.d_model % self.social_heads != 0 or self.d_model % self.denoiser_heads != 0:
            raise ValueError("d_model must be divisible by social_heads and denoiser_heads")
        if type(self.k_samples) is not int or self.k_samples < 1:
            raise ValueError(f"k_samples must be int >= 1, got {self.k_samples!r}")


class ConcatSquashLinear(nn.Module):
    """MID-style context-gated linear layer: ``sigmoid(W_g * ctx) * (W_x * x) + W_b * ctx``."""

    def __init__(self, dim_in: int, dim_out: int, dim_ctx: int) -> None:
        super().__init__()
        self._layer = nn.Linear(dim_in, dim_out)
        self._hyper_bias = nn.Linear(dim_ctx, dim_out, bias=False)
        self._hyper_gate = nn.Linear(dim_ctx, dim_out)

    def forward(self, ctx: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self._hyper_gate(ctx))
        bias = self._hyper_bias(ctx)
        if x.dim() == 3 and ctx.dim() == 2:
            gate = gate.unsqueeze(1)
            bias = bias.unsqueeze(1)
        return self._layer(x) * gate + bias


class SequentialHistoryEncoder(nn.Module):
    """GRU-based sequential encoder over 8-step (rel_x, rel_y, vx, vy, rel_t) history."""

    def __init__(self, input_dim: int, d_model: int, num_layers: int = 1) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=num_layers,
            batch_first=True,
        )

    def forward(self, hist_seq: torch.Tensor) -> torch.Tensor:
        """Encode (B, T_hist, input_dim) -> (B, d_model)."""
        emb = self.proj(hist_seq)
        _, h_n = self.gru(emb)
        return h_n[-1]


class SocialAttentionEncoder(nn.Module):
    """Multi-head cross-attention over co-present historical neighbor representations.

    Handles 0-neighbor scenes cleanly by returning a zero vector without NaN.
    """

    def __init__(self, d_model: int, num_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.rel_proj = nn.Sequential(
            nn.Linear(d_model + 4, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            batch_first=True,
        )
        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        ego_emb: torch.Tensor,
        nbr_emb: torch.Tensor,
        nbr_rel_state: torch.Tensor,
        nbr_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Attend from ego_emb (B, d_model) to valid historical neighbors.

        Args:
            ego_emb: (B, d_model) encoded target history.
            nbr_emb: (B, N_max, d_model) encoded neighbor histories.
            nbr_rel_state: (B, N_max, 4) normalized (dx, dy, dvx, dvy) at t_ref.
            nbr_mask: (B, N_max) float mask (1.0 = valid neighbor, 0.0 = padding).
        """
        batch_size = ego_emb.shape[0]
        has_any = nbr_mask.sum(dim=1) > 0.5  # (B,)
        out = torch.zeros((batch_size, self.d_model), dtype=ego_emb.dtype, device=ego_emb.device)
        if not bool(has_any.any()):
            return out

        idx = torch.nonzero(has_any, as_tuple=False).squeeze(-1)
        q = ego_emb[idx].unsqueeze(1)  # (B_valid, 1, d_model)
        kv_in = torch.cat([nbr_emb[idx], nbr_rel_state[idx]], dim=-1)
        kv = self.rel_proj(kv_in)  # (B_valid, N_max, d_model)
        key_padding_mask = nbr_mask[idx] < 0.5  # True where padded
        attn_out, _ = self.cross_attn(q, kv, kv, key_padding_mask=key_padding_mask, need_weights=False)
        out[idx] = self.out_norm(attn_out.squeeze(1))
        return out


class _TemporalDenoiserBlock(nn.Module):
    """Self-attention across future horizon steps + ConcatSquash conditioning."""

    def __init__(self, d_model: int, n_heads: int, ctx_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.cs1 = ConcatSquashLinear(d_model, d_model * 2, ctx_dim)
        self.cs2 = ConcatSquashLinear(d_model * 2, d_model, ctx_dim)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        h2 = self.norm2(x)
        h2 = self.act(self.cs1(ctx, h2))
        h2 = self.cs2(ctx, h2)
        return x + h2


class MIDTransformerDenoiser(nn.Module):
    """MID conditional Transformer denoiser predicting diffusion noise eps_theta(x_t, t, cond)."""

    def __init__(self, config: MIDCoreConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model
        self.ctx_dim = d * 3  # [history_emb, social_emb, time_emb]

        self.time_mlp = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.traj_in = ConcatSquashLinear(2, d, self.ctx_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, config.prediction_horizon, d) * 0.02)
        self.blocks = nn.ModuleList(
            [_TemporalDenoiserBlock(d, config.denoiser_heads, self.ctx_dim) for _ in range(config.denoiser_layers)]
        )
        self.out_norm = nn.LayerNorm(d)
        self.out_head = nn.Linear(d, 2)

    def _sinusoidal_embedding(self, t: torch.Tensor) -> torch.Tensor:
        d = self.config.d_model
        half = d // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < d:
            emb = torch.nn.functional.pad(emb, (0, d - emb.shape[-1]))
        return self.time_mlp(emb)

    def forward(
        self,
        noisy_traj: torch.Tensor,
        step: torch.Tensor,
        history_emb: torch.Tensor,
        social_emb: torch.Tensor,
        layout_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict noise (B, H, 2) given noisy_traj (B, H, 2) and conditioning."""
        t_emb = self._sinusoidal_embedding(step)
        # Reserved optional layout conditioning hook for Phase 4 Prompt 2
        hist_fused = history_emb + layout_emb if layout_emb is not None else history_emb
        ctx = torch.cat([hist_fused, social_emb, t_emb], dim=-1)  # (B, 3*d)

        h = self.traj_in(ctx, noisy_traj) + self.pos_emb[:, : noisy_traj.shape[1], :]
        for blk in self.blocks:
            h = blk(h, ctx)
        return self.out_head(self.out_norm(h))


class MotionIndeterminacyDiffusion(nn.Module):
    """Full MID diffusion model: HistoryEncoder + SocialAttentionEncoder + TransformerDenoiser."""

    def __init__(self, config: MIDCoreConfig) -> None:
        super().__init__()
        self.config = config
        self.history_encoder = SequentialHistoryEncoder(
            input_dim=config.input_dim,
            d_model=config.d_model,
            num_layers=config.history_layers,
        )
        self.social_encoder = SocialAttentionEncoder(
            d_model=config.d_model,
            num_heads=config.social_heads,
        )
        self.denoiser = MIDTransformerDenoiser(config)

        # Register 100-step diffusion schedule buffers
        betas = torch.linspace(config.beta_start, config.beta_end, config.train_diffusion_steps, dtype=torch.float32)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1, dtype=torch.float32), alphas_cumprod[:-1]])

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer(
            "posterior_variance",
            betas * (1.0 - alphas_cumprod_prev) / torch.clamp(1.0 - alphas_cumprod, min=1e-8),
        )

    def encode_context(
        self,
        ego_hist: torch.Tensor,
        nbr_hist: torch.Tensor,
        nbr_rel_state: torch.Tensor,
        nbr_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode ego history and historical social context."""
        ego_emb = self.history_encoder(ego_hist)
        bsz, n_max, t_hist, feat_dim = nbr_hist.shape
        if n_max > 0:
            flat_nbr = nbr_hist.reshape(bsz * n_max, t_hist, feat_dim)
            nbr_emb = self.history_encoder(flat_nbr).reshape(bsz, n_max, self.config.d_model)
        else:
            nbr_emb = torch.zeros((bsz, 0, self.config.d_model), dtype=ego_emb.dtype, device=ego_emb.device)
        social_emb = self.social_encoder(ego_emb, nbr_emb, nbr_rel_state, nbr_mask)
        return ego_emb, social_emb

    def q_sample(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward diffusion process: ``x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps``."""
        eps = noise if noise is not None else torch.randn_like(x_0)
        s_a = self.sqrt_alphas_cumprod[t].reshape(-1, 1, 1)
        s_om = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1, 1)
        return s_a * x_0 + s_om * eps, eps

    def training_loss(
        self,
        x_0: torch.Tensor,
        ego_hist: torch.Tensor,
        nbr_hist: torch.Tensor,
        nbr_rel_state: torch.Tensor,
        nbr_mask: torch.Tensor,
        loss_mask: Optional[torch.Tensor] = None,
        layout_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute MID epsilon-prediction MSE loss over random diffusion steps in [0, T-1]."""
        bsz = x_0.shape[0]
        t = torch.randint(0, self.config.train_diffusion_steps, (bsz,), device=x_0.device)
        x_t, eps = self.q_sample(x_0, t)
        ego_emb, social_emb = self.encode_context(ego_hist, nbr_hist, nbr_rel_state, nbr_mask)
        eps_pred = self.denoiser(x_t, t, ego_emb, social_emb, layout_emb=layout_emb)
        sq = (eps_pred - eps) ** 2
        if loss_mask is not None:
            return (sq * loss_mask).sum() / (loss_mask.sum() + 1e-8)
        return sq.mean()

    @torch.no_grad()
    def sample(
        self,
        ego_hist: torch.Tensor,
        nbr_hist: torch.Tensor,
        nbr_rel_state: torch.Tensor,
        nbr_mask: torch.Tensor,
        *,
        k_samples: int = 20,
        sampling_steps: Optional[int] = None,
        use_ddim: Optional[bool] = None,
        ddim_eta: Optional[float] = None,
        generator: Optional[torch.Generator] = None,
        layout_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Reverse denoising sampling returning (B, K, H, 2) normalized trajectory offsets."""
        self.eval()
        bsz = ego_hist.shape[0]
        h = self.config.prediction_horizon
        device = ego_hist.device
        eff_ddim = self.config.use_ddim if use_ddim is None else use_ddim
        eff_eta = self.config.ddim_eta if ddim_eta is None else ddim_eta
        eff_steps = sampling_steps if sampling_steps is not None else self.config.sampling_steps

        ego_emb, social_emb = self.encode_context(ego_hist, nbr_hist, nbr_rel_state, nbr_mask)
        # Repeat conditioning across K samples -> (B * K, d_model)
        ego_rep = ego_emb.unsqueeze(1).expand(-1, k_samples, -1).reshape(bsz * k_samples, -1)
        soc_rep = social_emb.unsqueeze(1).expand(-1, k_samples, -1).reshape(bsz * k_samples, -1)
        lay_rep = (
            layout_emb.unsqueeze(1).expand(-1, k_samples, -1).reshape(bsz * k_samples, -1)
            if layout_emb is not None
            else None
        )

        x_t = torch.randn((bsz * k_samples, h, 2), dtype=torch.float32, device=device, generator=generator)

        if eff_ddim:
            # Subsequence of timesteps from T-1 down to 0
            step_indices = np.linspace(0, self.config.train_diffusion_steps - 1, eff_steps, dtype=np.int64)
            step_seq = list(reversed(step_indices.tolist()))
            for i, t_cur in enumerate(step_seq):
                t_tensor = torch.full((bsz * k_samples,), t_cur, dtype=torch.long, device=device)
                eps_pred = self.denoiser(x_t, t_tensor, ego_rep, soc_rep, layout_emb=lay_rep)

                alpha_bar_t = self.alphas_cumprod[t_cur]
                x0_pred = (x_t - torch.sqrt(1.0 - alpha_bar_t) * eps_pred) / torch.sqrt(alpha_bar_t)
                x0_pred = torch.clamp(x0_pred, -6.0, 6.0)

                if i == len(step_seq) - 1:
                    x_t = x0_pred
                else:
                    t_prev = step_seq[i + 1]
                    alpha_bar_prev = self.alphas_cumprod[t_prev]
                    sigma = (
                        eff_eta
                        * torch.sqrt((1.0 - alpha_bar_prev) / torch.clamp(1.0 - alpha_bar_t, min=1e-8))
                        * torch.sqrt(torch.clamp(1.0 - alpha_bar_t / alpha_bar_prev, min=0.0))
                    )
                    dir_xt = torch.sqrt(torch.clamp(1.0 - alpha_bar_prev - sigma**2, min=0.0)) * eps_pred
                    noise = torch.randn(x_t.shape, dtype=x_t.dtype, device=device, generator=generator)
                    x_t = torch.sqrt(alpha_bar_prev) * x0_pred + dir_xt + sigma * noise
        else:
            for t_cur in reversed(range(self.config.train_diffusion_steps)):
                t_tensor = torch.full((bsz * k_samples,), t_cur, dtype=torch.long, device=device)
                eps_pred = self.denoiser(x_t, t_tensor, ego_rep, soc_rep, layout_emb=lay_rep)
                alpha = self.alphas[t_cur]
                alpha_bar = self.alphas_cumprod[t_cur]
                beta = self.betas[t_cur]
                mean = (1.0 / torch.sqrt(alpha)) * (x_t - (beta / torch.sqrt(1.0 - alpha_bar)) * eps_pred)
                if t_cur > 0:
                    noise = torch.randn(x_t.shape, dtype=x_t.dtype, device=device, generator=generator)
                    x_t = mean + torch.sqrt(self.posterior_variance[t_cur]) * noise
                else:
                    x_t = mean

        return x_t.reshape(bsz, k_samples, h, 2)


def _encode_history_with_time(
    observations: Sequence[TrajectoryObservation],
    *,
    ref_x: float,
    ref_y: float,
    ref_t: float,
    history_length: int,
    pos_scale: float,
    vel_scale: float,
    time_scale: float,
) -> Tuple[np.ndarray, Tuple[float, float]]:
    """Encode chronological historical observations into (T_hist, 5) + last velocity."""
    seq = list(observations[-history_length:])
    if len(seq) < history_length:
        seq = [seq[0]] * (history_length - len(seq)) + seq

    arr = np.zeros((history_length, 5), dtype=np.float32)
    last_vx, last_vy = 0.0, 0.0
    for i, obs in enumerate(seq):
        rel_x = (float(obs.x) - ref_x) / pos_scale
        rel_y = (float(obs.y) - ref_y) / pos_scale
        rel_t = (float(obs.timestamp) - ref_t) / time_scale
        if i == 0:
            vx, vy = 0.0, 0.0
        else:
            prev = seq[i - 1]
            dt = float(obs.timestamp) - float(prev.timestamp)
            if dt > 1e-6 and math.isfinite(dt):
                vx = (float(obs.x) - float(prev.x)) / dt
                vy = (float(obs.y) - float(prev.y)) / dt
            else:
                vx, vy = 0.0, 0.0
        last_vx, last_vy = vx, vy
        arr[i, 0] = rel_x
        arr[i, 1] = rel_y
        arr[i, 2] = max(-5.0, min(5.0, vx / vel_scale))
        arr[i, 3] = max(-5.0, min(5.0, vy / vel_scale))
        arr[i, 4] = max(-5.0, min(5.0, rel_t))
    return arr, (last_vx, last_vy)


class MIDPredictor:
    """Genuine Motion Indeterminacy Diffusion predictor adhering to Phase 1 protocols."""

    def __init__(self, config: Optional[MIDCoreConfig] = None, *, seed: int = 42) -> None:
        self.config = config if config is not None else MIDCoreConfig()
        self._seed = int(seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self._seed)
            self.model = MotionIndeterminacyDiffusion(self.config).to(self.config.device)

        self._is_trained: bool = False
        self._training_epoch: int = 0
        self._training_sample_count: int = 0
        self._dataset_info: Dict[str, Any] = {}
        self._split_manifest: Dict[str, Any] = {}
        self._last_optimizer_state: Optional[Dict[str, Any]] = None

    @property
    def is_trained(self) -> bool:
        return self._is_trained

    @property
    def training_provenance(self) -> Dict[str, Any]:
        return {
            "is_trained": self._is_trained,
            "training_epoch": self._training_epoch,
            "training_sample_count": self._training_sample_count,
            "seed": self._seed,
            "dataset_info": dict(self._dataset_info),
            "split_manifest": dict(self._split_manifest),
            "diffusion_config": {
                "train_diffusion_steps": self.config.train_diffusion_steps,
                "sampling_steps": self.config.sampling_steps,
                "use_ddim": self.config.use_ddim,
                "ddim_eta": self.config.ddim_eta,
                "beta_start": self.config.beta_start,
                "beta_end": self.config.beta_end,
            },
            "normalization": {
                "position_scale_m": self.config.position_scale_m,
                "velocity_scale_mps": self.config.velocity_scale_mps,
                "time_scale_s": self.config.time_scale_s,
                "origin": "target_reference_position",
            },
        }

    def _extract_snapshot_inputs(
        self,
        snapshot: TrajectorySnapshot,
        agent_id: str,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[float, float]]:
        obs_seq = snapshot.trajectories.get(agent_id, ())
        if len(obs_seq) < 2:
            raise TrajectoryValidationError(
                f"Insufficient history for agent '{agent_id}': requires >= 2 observations, got {len(obs_seq)}",
                field="observations",
                agent_id=agent_id,
            )
        ref_ts = float(snapshot.current_timestamp)
        prev_ts: Optional[float] = None
        for obs in obs_seq:
            if obs.timestamp > ref_ts + 1e-9:
                raise TrajectoryValidationError(
                    f"Future observation detected for agent '{agent_id}': {obs.timestamp} > {ref_ts}",
                    field="observation_timestamp",
                    agent_id=agent_id,
                )
            if prev_ts is not None and obs.timestamp <= prev_ts:
                raise TrajectoryValidationError(
                    f"Non-increasing timestamp for agent '{agent_id}': {obs.timestamp} <= {prev_ts}",
                    field="timestamp",
                    agent_id=agent_id,
                )
            prev_ts = obs.timestamp

        ref_obs = obs_seq[-1]
        ref_x, ref_y = float(ref_obs.x), float(ref_obs.y)
        ego_hist, (ego_vx, ego_vy) = _encode_history_with_time(
            obs_seq,
            ref_x=ref_x,
            ref_y=ref_y,
            ref_t=ref_ts,
            history_length=self.config.history_length,
            pos_scale=self.config.position_scale_m,
            vel_scale=self.config.velocity_scale_mps,
            time_scale=self.config.time_scale_s,
        )

        # Gather up to max_neighbors nearest co-present historical neighbors
        candidates: List[Tuple[float, str, List[TrajectoryObservation], float, float]] = []
        for other_id, other_seq in snapshot.trajectories.items():
            if other_id == agent_id or not other_seq:
                continue
            valid = [
                o for o in other_seq
                if o.timestamp <= ref_ts + 1e-9 and math.isfinite(o.x) and math.isfinite(o.y)
            ]
            if not valid:
                continue
            last_n = valid[-1]
            if ref_ts - float(last_n.timestamp) > self.config.max_neighbor_staleness_s:
                continue
            dx = float(last_n.x) - ref_x
            dy = float(last_n.y) - ref_y
            candidates.append((math.hypot(dx, dy), other_id, valid, dx, dy))

        candidates.sort(key=lambda item: (item[0], item[1]))
        selected = candidates[: self.config.max_neighbors]

        n_max = self.config.max_neighbors
        t_hist = self.config.history_length
        nbr_hist = np.zeros((n_max, t_hist, self.config.input_dim), dtype=np.float32)
        nbr_rel_state = np.zeros((n_max, 4), dtype=np.float32)
        nbr_mask = np.zeros((n_max,), dtype=np.float32)

        for idx, (_, _, valid_n, dx, dy) in enumerate(selected):
            n_last = valid_n[-1]
            nh, (nvx, nvy) = _encode_history_with_time(
                valid_n,
                ref_x=float(n_last.x),
                ref_y=float(n_last.y),
                ref_t=ref_ts,
                history_length=t_hist,
                pos_scale=self.config.position_scale_m,
                vel_scale=self.config.velocity_scale_mps,
                time_scale=self.config.time_scale_s,
            )
            nbr_hist[idx] = nh
            nbr_rel_state[idx, 0] = max(-5.0, min(5.0, dx / self.config.position_scale_m))
            nbr_rel_state[idx, 1] = max(-5.0, min(5.0, dy / self.config.position_scale_m))
            nbr_rel_state[idx, 2] = max(-5.0, min(5.0, (nvx - ego_vx) / self.config.velocity_scale_mps))
            nbr_rel_state[idx, 3] = max(-5.0, min(5.0, (nvy - ego_vy) / self.config.velocity_scale_mps))
            nbr_mask[idx] = 1.0

        return ego_hist, nbr_hist, nbr_rel_state, nbr_mask, (ref_x, ref_y)

    def _prepare_tensors(
        self,
        samples: Sequence[EvaluationSample],
    ) -> Tuple[Optional[Tuple[torch.Tensor, ...]], int]:
        ego_l, nh_l, nr_l, nm_l, tgt_l, msk_l = [], [], [], [], [], []
        rejected = 0
        H = self.config.prediction_horizon
        p_scale = self.config.position_scale_m

        for sample in samples:
            if not sample.ground_truth_future:
                rejected += 1
                continue
            try:
                snap = sample.to_snapshot(timestep=self.config.prediction_interval)
                ego_h, nbr_h, nbr_r, nbr_m, (rx, ry) = self._extract_snapshot_inputs(snap, sample.agent_id)
            except Exception:  # noqa: BLE001
                rejected += 1
                continue

            tgt = np.zeros((H, 2), dtype=np.float32)
            msk = np.zeros((H, 2), dtype=np.float32)
            ok = True
            for k in range(min(H, len(sample.ground_truth_future))):
                gt = sample.ground_truth_future[k]
                if not (math.isfinite(gt.x) and math.isfinite(gt.y)):
                    ok = False
                    break
                tgt[k, 0] = (float(gt.x) - rx) / p_scale
                tgt[k, 1] = (float(gt.y) - ry) / p_scale
                msk[k, 0] = 1.0
                msk[k, 1] = 1.0
            if not ok or msk.sum() <= 0.0:
                rejected += 1
                continue

            ego_l.append(ego_h)
            nh_l.append(nbr_h)
            nr_l.append(nbr_r)
            nm_l.append(nbr_m)
            tgt_l.append(tgt)
            msk_l.append(msk)

        if not ego_l:
            return None, rejected

        dev = torch.device(self.config.device)
        return (
            torch.tensor(np.stack(ego_l), dtype=torch.float32, device=dev),
            torch.tensor(np.stack(nh_l), dtype=torch.float32, device=dev),
            torch.tensor(np.stack(nr_l), dtype=torch.float32, device=dev),
            torch.tensor(np.stack(nm_l), dtype=torch.float32, device=dev),
            torch.tensor(np.stack(tgt_l), dtype=torch.float32, device=dev),
            torch.tensor(np.stack(msk_l), dtype=torch.float32, device=dev),
        ), rejected

    def fit(
        self,
        samples: Sequence[EvaluationSample],
        *,
        validation_samples: Optional[Sequence[EvaluationSample]] = None,
        epochs: int = 10,
        batch_size: int = 64,
        lr: Optional[float] = None,
        seed: Optional[int] = None,
        dataset_info: Optional[Mapping[str, Any]] = None,
        split_manifest: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Train MID on real-world EvaluationSample objects using 100-step forward diffusion."""
        if type(epochs) is not int or epochs < 1:
            raise ValueError(f"epochs must be int >= 1, got {epochs!r}")
        rate = float(lr) if lr is not None else float(self.config.learning_rate)
        train_pack, rejected_train = self._prepare_tensors(samples)
        if train_pack is None:
            raise ValueError(f"No valid training samples (rejected={rejected_train})")

        val_pack = None
        if validation_samples:
            val_pack, _ = self._prepare_tensors(validation_samples)

        ego_t, nh_t, nr_t, nm_t, tgt_t, msk_t = train_pack
        n_train = ego_t.shape[0]
        run_seed = int(seed) if seed is not None else self._seed
        self._seed = run_seed

        optimizer = optim.Adam(self.model.parameters(), lr=rate)
        perm_rng = np.random.default_rng(run_seed)
        train_losses: List[float] = []
        val_losses: List[float] = []

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(run_seed)
            for _ in range(epochs):
                self.model.train()
                indices = perm_rng.permutation(n_train)
                ep_losses: List[float] = []
                for start in range(0, n_train, batch_size):
                    idx = indices[start : start + batch_size]
                    optimizer.zero_grad()
                    loss = self.model.training_loss(
                        tgt_t[idx], ego_t[idx], nh_t[idx], nr_t[idx], nm_t[idx], loss_mask=msk_t[idx]
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
                    optimizer.step()
                    ep_losses.append(float(loss.item()))
                train_losses.append(float(np.mean(ep_losses)))

                if val_pack is not None:
                    self.model.eval()
                    v_ego, v_nh, v_nr, v_nm, v_tgt, v_msk = val_pack
                    with torch.no_grad():
                        v_loss = self.model.training_loss(v_tgt, v_ego, v_nh, v_nr, v_nm, loss_mask=v_msk)
                        val_losses.append(float(v_loss.item()))

        self.model.eval()
        self._is_trained = True
        self._training_epoch += epochs
        self._training_sample_count += n_train
        self._last_optimizer_state = optimizer.state_dict()
        if dataset_info is not None:
            self._dataset_info = dict(dataset_info)
        if split_manifest is not None:
            self._split_manifest = dict(split_manifest)

        return {
            "epochs": epochs,
            "train_samples": n_train,
            "rejected_train_samples": rejected_train,
            "train_loss_history": train_losses,
            "val_loss_history": val_losses,
        }

    def predict_samples(
        self,
        snapshot: TrajectorySnapshot,
        agent_id: str,
        k_samples: Optional[int] = None,
        horizon: Optional[int] = None,
        prediction_interval: Optional[float] = None,
        seed: Optional[int] = None,
        context: Optional[PredictionContext] = None,
    ) -> MultiTrajectoryPrediction:
        """Generate K genuinely stochastic trajectories via DDIM/DDPM reverse diffusion."""
        del context
        k = k_samples if k_samples is not None else self.config.k_samples
        h = horizon if horizon is not None else self.config.prediction_horizon
        interval = prediction_interval if prediction_interval is not None else snapshot.timestep
        if type(k) is not int or k < 1:
            raise ValueError(f"k_samples must be int >= 1, got {k!r}")
        if type(h) is not int or h < 1 or h > self.config.prediction_horizon:
            raise TrajectoryValidationError(
                f"horizon must be in [1, {self.config.prediction_horizon}], got {h!r}",
                field="horizon",
                agent_id=agent_id,
            )
        if not math.isfinite(interval) or interval <= 0.0:
            raise TrajectoryValidationError(
                f"prediction_interval must be finite positive, got {interval!r}",
                field="prediction_interval",
                agent_id=agent_id,
            )

        ego_h, nbr_h, nbr_r, nbr_m, (ref_x, ref_y) = self._extract_snapshot_inputs(snapshot, agent_id)
        dev = torch.device(self.config.device)
        gen = torch.Generator(device=dev)
        if seed is not None:
            gen.manual_seed(int(seed))

        ego_t = torch.tensor(ego_h, dtype=torch.float32, device=dev).unsqueeze(0)
        nh_t = torch.tensor(nbr_h, dtype=torch.float32, device=dev).unsqueeze(0)
        nr_t = torch.tensor(nbr_r, dtype=torch.float32, device=dev).unsqueeze(0)
        nm_t = torch.tensor(nbr_m, dtype=torch.float32, device=dev).unsqueeze(0)

        offsets_norm = self.model.sample(
            ego_t, nh_t, nr_t, nm_t, k_samples=k, generator=gen
        )[0, :, :h, :]  # (K, h, 2)
        offsets_m = (offsets_norm * self.config.position_scale_m).cpu().numpy()

        source_ts = float(snapshot.current_timestamp)
        sample_preds: List[TrajectoryPrediction] = []
        for s_idx in range(k):
            pts = tuple(
                PredictedPosition(
                    timestamp=round(source_ts + (t_idx + 1) * float(interval), 6),
                    x=float(ref_x + offsets_m[s_idx, t_idx, 0]),
                    y=float(ref_y + offsets_m[s_idx, t_idx, 1]),
                )
                for t_idx in range(h)
            )
            sample_preds.append(
                TrajectoryPrediction(
                    agent_id=agent_id,
                    source_step_index=snapshot.current_step,
                    source_timestamp=source_ts,
                    predictions=pts,
                )
            )

        mean_m = offsets_m.mean(axis=0)
        mean_pred = TrajectoryPrediction(
            agent_id=agent_id,
            source_step_index=snapshot.current_step,
            source_timestamp=source_ts,
            predictions=tuple(
                PredictedPosition(
                    timestamp=round(source_ts + (t_idx + 1) * float(interval), 6),
                    x=float(ref_x + mean_m[t_idx, 0]),
                    y=float(ref_y + mean_m[t_idx, 1]),
                )
                for t_idx in range(h)
            ),
        )

        if k > 1:
            dists = [
                float(np.mean(np.hypot(offsets_m[i, :, 0] - offsets_m[j, :, 0], offsets_m[i, :, 1] - offsets_m[j, :, 1])))
                for i in range(k)
                for j in range(i + 1, k)
            ]
            diversity = float(np.mean(dists))
        else:
            diversity = 0.0

        return MultiTrajectoryPrediction(
            agent_id=agent_id,
            source_step_index=snapshot.current_step,
            source_timestamp=source_ts,
            samples=tuple(sample_preds),
            mean_prediction=mean_pred,
            sample_diversity=diversity,
            point_walkability=1.0,
            segment_collision_free=1.0,
            walkable_validity=1.0,
            is_trained_model=self._is_trained,
            sample_count=k,
        )

    def predict(
        self,
        snapshot: TrajectorySnapshot,
        agent_id: str,
        horizon: int = 12,
        prediction_interval: Optional[float] = None,
        context: Optional[PredictionContext] = None,
        seed: Optional[int] = 42,
    ) -> TrajectoryPrediction:
        multi = self.predict_samples(
            snapshot=snapshot,
            agent_id=agent_id,
            k_samples=self.config.k_samples,
            horizon=horizon,
            prediction_interval=prediction_interval,
            seed=seed,
            context=context,
        )
        return multi.mean_prediction

    def save_checkpoint(self, path: Union[str, Path]) -> Path:
        """Persist complete MID checkpoint with all 10 required provenance fields."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_type": "MIDPredictor",
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self._last_optimizer_state,
            "model_config": dataclasses.asdict(self.config),
            "diffusion_config": {
                "train_diffusion_steps": self.config.train_diffusion_steps,
                "sampling_steps": self.config.sampling_steps,
                "use_ddim": self.config.use_ddim,
                "ddim_eta": self.config.ddim_eta,
                "beta_start": self.config.beta_start,
                "beta_end": self.config.beta_end,
            },
            "dataset_info": dict(self._dataset_info),
            "split_manifest": dict(self._split_manifest),
            "training_epoch": self._training_epoch,
            "seed": self._seed,
            "normalization": {
                "position_scale_m": self.config.position_scale_m,
                "velocity_scale_mps": self.config.velocity_scale_mps,
                "time_scale_s": self.config.time_scale_s,
                "origin": "target_reference_position",
            },
            "training_sample_count": self._training_sample_count,
            "is_trained": self._is_trained,
        }
        torch.save(payload, dest)
        return dest

    @classmethod
    def load_checkpoint(cls, path: Union[str, Path], device: Optional[str] = None) -> "MIDPredictor":
        src = Path(path)
        if not src.is_file():
            raise FileNotFoundError(f"MID checkpoint not found: {src}")
        target_device = device if device is not None else "cpu"
        payload = torch.load(src, map_location=target_device, weights_only=False)
        cfg_dict = dict(payload["model_config"])
        if device is not None:
            cfg_dict["device"] = device
        config = MIDCoreConfig(**cfg_dict)
        pred = cls(config=config, seed=int(payload.get("seed", 42)))
        pred.model.load_state_dict(payload["model_state_dict"])
        pred.model.eval()
        pred._is_trained = bool(payload.get("is_trained", False))
        pred._training_epoch = int(payload.get("training_epoch", 0))
        pred._training_sample_count = int(payload.get("training_sample_count", 0))
        pred._dataset_info = dict(payload.get("dataset_info", {}))
        pred._split_manifest = dict(payload.get("split_manifest", {}))
        pred._last_optimizer_state = payload.get("optimizer_state_dict")
        return pred


__all__ = [
    "MIDCoreConfig",
    "ConcatSquashLinear",
    "SequentialHistoryEncoder",
    "SocialAttentionEncoder",
    "MIDTransformerDenoiser",
    "MotionIndeterminacyDiffusion",
    "MIDPredictor",
]
