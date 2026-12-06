"""Social-LSTM trajectory prediction baseline for GenEvac-Sentinel (Phase 3).

Implements a modular PyTorch Social-LSTM predictor adhering to the Phase 1
``TrajectoryPredictor`` protocol and ``TrajectoryPrediction`` /
``EvaluationSample`` / ``PredictionEvaluator`` contracts:

- ``SocialLSTMConfig``: Validated hyperparameters and normalization scales.
- ``HistoryEncoder``: LSTM encoder over normalized relative position + velocity history.
- ``SocialPoolingLayer``: Spatial grid pooling over up to ``max_neighbors``
  co-present historical neighbor hidden states (zero-safe when no neighbors exist).
- ``TrajectoryDecoder``: Autoregressive LSTM decoder producing relative
  displacements converted back to internal metres.
- ``SocialLSTMNetwork``: Composed encoder + social-pooling + decoder module.
- ``SocialLSTMPredictor``: Training (``fit``), deterministic inference (``predict``),
  and full checkpoint persistence (``save_checkpoint`` / ``load_checkpoint``).

Coordinate & time conventions:
- Internal coordinates in metres, top-left origin (0, 0), +X right, +Y down.
- Relative normalization: coordinates centered at the pedestrian's last observed
  position ``(ref_x, ref_y)`` at ``reference_timestamp``, scaled by
  ``position_scale_m``; velocities scaled by ``velocity_scale_mps``.
- Strictly historical: neither ego history nor social pooling ever reads future
  ground-truth observations.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - optional ML extra
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    optim = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False

from genevac.metrics import calculate_ade, calculate_fde
from genevac.prediction.data_contract import (
    PredictedPosition,
    TrajectoryObservation,
    TrajectoryPrediction,
    TrajectorySnapshot,
    TrajectoryValidationError,
)
from genevac.prediction.evaluation import EvaluationSample
from genevac.prediction.interfaces import PredictionContext


def _require_torch() -> None:
    if not _TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is required for Social-LSTM. Install the optional ML extra: pip install -e '.[ml]'"
        )


@dataclass(frozen=True)
class SocialLSTMConfig:
    """Hyperparameter and normalization configuration for Social-LSTM."""

    history_length: int = 8
    prediction_horizon: int = 12
    prediction_interval: float = 0.4
    input_dim: int = 4  # (rel_x, rel_y, vx, vy)
    embedding_dim: int = 32
    hidden_dim: int = 64
    social_grid_size: int = 4
    social_neighborhood_radius_m: float = 4.0
    max_neighbors: int = 8
    learning_rate: float = 1e-3
    grad_clip_norm: float = 1.0
    position_scale_m: float = 5.0
    velocity_scale_mps: float = 2.0
    max_neighbor_staleness_s: float = 1.5
    device: str = "cpu"

    def __post_init__(self) -> None:
        for name in (
            "history_length",
            "prediction_horizon",
            "input_dim",
            "embedding_dim",
            "hidden_dim",
            "social_grid_size",
            "max_neighbors",
        ):
            val = getattr(self, name)
            if type(val) is not int or val < 1:
                raise ValueError(f"{name} must be an integer >= 1, got {val!r}")
        if self.history_length < 2:
            raise ValueError(f"history_length must be >= 2, got {self.history_length!r}")
        for name in (
            "prediction_interval",
            "social_neighborhood_radius_m",
            "learning_rate",
            "grad_clip_norm",
            "position_scale_m",
            "velocity_scale_mps",
            "max_neighbor_staleness_s",
        ):
            val = getattr(self, name)
            if type(val) not in (float, int) or isinstance(val, bool) or not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be a finite positive float, got {val!r}")


if _TORCH_AVAILABLE:

    class HistoryEncoder(nn.Module):
        """LSTM encoder mapping normalized (rel_x, rel_y, vx, vy) history to (h, c)."""

        def __init__(self, input_dim: int, embedding_dim: int, hidden_dim: int) -> None:
            super().__init__()
            self.input_embed = nn.Sequential(
                nn.Linear(input_dim, embedding_dim),
                nn.ReLU(),
            )
            self.lstm = nn.LSTM(
                input_size=embedding_dim,
                hidden_size=hidden_dim,
                batch_first=True,
            )

        def forward(self, hist_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            """Encode (B, T, input_dim) -> (h, c) each of shape (B, hidden_dim)."""
            emb = self.input_embed(hist_seq)
            _, (h_n, c_n) = self.lstm(emb)
            return h_n[-1], c_n[-1]


    class SocialPoolingLayer(nn.Module):
        """Spatial social-pooling grid aggregating historical neighbor hidden states.

        Neighbors within ``[-R, +R] x [-R, +R]`` around the target pedestrian at
        ``reference_timestamp`` are assigned to a ``G x G`` spatial grid and
        sum-pooled per cell, then projected to ``embedding_dim``. Scenes with no
        neighbors produce a clean zero-pooled grid without error.
        """

        def __init__(
            self,
            hidden_dim: int,
            embedding_dim: int,
            grid_size: int = 4,
            neighborhood_radius_m: float = 4.0,
        ) -> None:
            super().__init__()
            self.hidden_dim = hidden_dim
            self.grid_size = grid_size
            self.neighborhood_radius_m = float(neighborhood_radius_m)
            self.pool_proj = nn.Sequential(
                nn.Linear(grid_size * grid_size * hidden_dim, embedding_dim),
                nn.ReLU(),
            )

        def forward(
            self,
            neighbor_rel_pos: torch.Tensor,
            neighbor_hidden: torch.Tensor,
            neighbor_mask: torch.Tensor,
        ) -> torch.Tensor:
            """Pool neighbor hidden states into a (B, embedding_dim) social tensor.

            Args:
                neighbor_rel_pos: (B, N_max, 2) neighbor (dx, dy) in metres relative to target.
                neighbor_hidden: (B, N_max, hidden_dim) encoded historical neighbor hidden states.
                neighbor_mask: (B, N_max) float mask (1.0 = valid neighbor, 0.0 = padding).
            """
            batch_size, n_max, _ = neighbor_rel_pos.shape
            g = self.grid_size
            r = self.neighborhood_radius_m
            grid = torch.zeros(
                (batch_size, g * g, self.hidden_dim),
                dtype=neighbor_hidden.dtype,
                device=neighbor_hidden.device,
            )

            if n_max > 0:
                dx = neighbor_rel_pos[:, :, 0]
                dy = neighbor_rel_pos[:, :, 1]
                in_bounds = (
                    (neighbor_mask > 0.5)
                    & (dx >= -r)
                    & (dx <= r)
                    & (dy >= -r)
                    & (dy <= r)
                )
                # Map [-r, r] -> cell index [0, g-1]
                cell_x = torch.clamp(((dx + r) / (2.0 * r) * g).long(), 0, g - 1)
                cell_y = torch.clamp(((dy + r) / (2.0 * r) * g).long(), 0, g - 1)
                cell_idx = cell_y * g + cell_x  # (B, N_max)

                masked_h = neighbor_hidden * in_bounds.unsqueeze(-1).to(neighbor_hidden.dtype)
                scatter_idx = cell_idx.unsqueeze(-1).expand(-1, -1, self.hidden_dim)
                grid.scatter_add_(1, scatter_idx, masked_h)

            flat_grid = grid.reshape(batch_size, g * g * self.hidden_dim)
            return self.pool_proj(flat_grid)


    class TrajectoryDecoder(nn.Module):
        """Autoregressive LSTM decoder predicting normalized step displacements."""

        def __init__(self, embedding_dim: int, hidden_dim: int) -> None:
            super().__init__()
            self.step_embed = nn.Sequential(
                nn.Linear(2, embedding_dim),
                nn.ReLU(),
            )
            self.lstm_cell = nn.LSTMCell(embedding_dim * 2, hidden_dim)
            self.output_head = nn.Linear(hidden_dim, 2)

        def forward(
            self,
            h_init: torch.Tensor,
            c_init: torch.Tensor,
            social_ctx: torch.Tensor,
            horizon: int,
            last_step_delta: torch.Tensor,
        ) -> torch.Tensor:
            """Decode (B, horizon, 2) cumulative normalized offsets from reference position."""
            h, c = h_init, c_init
            prev_delta = last_step_delta
            cumulative = torch.zeros_like(last_step_delta)
            outputs: List[torch.Tensor] = []

            for _ in range(horizon):
                step_emb = self.step_embed(prev_delta)
                cell_in = torch.cat([step_emb, social_ctx], dim=-1)
                h, c = self.lstm_cell(cell_in, (h, c))
                pred_delta = self.output_head(h)
                cumulative = cumulative + pred_delta
                outputs.append(cumulative)
                prev_delta = pred_delta

            return torch.stack(outputs, dim=1)


    class SocialLSTMNetwork(nn.Module):
        """Composed Social-LSTM network (HistoryEncoder + SocialPoolingLayer + TrajectoryDecoder)."""

        def __init__(self, config: SocialLSTMConfig) -> None:
            super().__init__()
            self.config = config
            self.history_encoder = HistoryEncoder(
                input_dim=config.input_dim,
                embedding_dim=config.embedding_dim,
                hidden_dim=config.hidden_dim,
            )
            self.social_pooling = SocialPoolingLayer(
                hidden_dim=config.hidden_dim,
                embedding_dim=config.embedding_dim,
                grid_size=config.social_grid_size,
                neighborhood_radius_m=config.social_neighborhood_radius_m,
            )
            self.decoder = TrajectoryDecoder(
                embedding_dim=config.embedding_dim,
                hidden_dim=config.hidden_dim,
            )

        def forward(
            self,
            ego_hist: torch.Tensor,
            nbr_hist: torch.Tensor,
            nbr_rel_pos: torch.Tensor,
            nbr_mask: torch.Tensor,
            horizon: int,
        ) -> torch.Tensor:
            """Forward pass returning (B, horizon, 2) normalized offsets from reference position.

            Args:
                ego_hist: (B, T_hist, 4) normalized target history.
                nbr_hist: (B, N_max, T_hist, 4) normalized historical neighbor histories.
                nbr_rel_pos: (B, N_max, 2) neighbor relative positions (metres) at t_ref.
                nbr_mask: (B, N_max) binary mask (1.0 valid, 0.0 padding).
                horizon: Number of future steps to decode.
            """
            h_ego, c_ego = self.history_encoder(ego_hist)

            batch_size, n_max, t_hist, feat_dim = nbr_hist.shape
            if n_max > 0:
                flat_nbr = nbr_hist.reshape(batch_size * n_max, t_hist, feat_dim)
                h_nbr_flat, _ = self.history_encoder(flat_nbr)
                h_nbr = h_nbr_flat.reshape(batch_size, n_max, self.config.hidden_dim)
            else:
                h_nbr = torch.zeros(
                    (batch_size, 0, self.config.hidden_dim),
                    dtype=ego_hist.dtype,
                    device=ego_hist.device,
                )

            social_ctx = self.social_pooling(nbr_rel_pos, h_nbr, nbr_mask)
            # Initial decoder displacement input: last normalized step displacement of ego
            last_step_delta = ego_hist[:, -1, :2] - ego_hist[:, -2, :2]
            return self.decoder(h_ego, c_ego, social_ctx, horizon=horizon, last_step_delta=last_step_delta)


def _encode_obs_sequence(
    observations: Sequence[TrajectoryObservation],
    *,
    ref_x: float,
    ref_y: float,
    history_length: int,
    pos_scale: float,
    vel_scale: float,
) -> np.ndarray:
    """Convert a chronological historical sequence into (history_length, 4) normalized array."""
    seq = list(observations[-history_length:])
    # Left-pad if fewer than history_length observations are available
    if len(seq) < history_length:
        pad_obs = seq[0]
        seq = [pad_obs] * (history_length - len(seq)) + seq

    arr = np.zeros((history_length, 4), dtype=np.float32)
    for i, obs in enumerate(seq):
        rel_x = (float(obs.x) - ref_x) / pos_scale
        rel_y = (float(obs.y) - ref_y) / pos_scale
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
        arr[i, 0] = rel_x
        arr[i, 1] = rel_y
        arr[i, 2] = max(-5.0, min(5.0, vx / vel_scale))
        arr[i, 3] = max(-5.0, min(5.0, vy / vel_scale))
    return arr


class SocialLSTMPredictor:
    """Learned Social-LSTM predictor adhering to the Phase 1 ``TrajectoryPredictor`` protocol."""

    def __init__(
        self,
        config: Optional[SocialLSTMConfig] = None,
        *,
        seed: int = 42,
    ) -> None:
        _require_torch()
        self.config = config if config is not None else SocialLSTMConfig()
        self._seed: int = int(seed)

        # Deterministic weight initialization without mutating global RNG permanently
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self._seed)
            self.network = SocialLSTMNetwork(self.config).to(self.config.device)

        self._is_trained: bool = False
        self._training_epochs_completed: int = 0
        self._training_sample_count: int = 0
        self._dataset_info: Dict[str, Any] = {}
        self._last_optimizer_state: Optional[Dict[str, Any]] = None

    @property
    def is_trained(self) -> bool:
        """True only after ``fit()`` or loading a trained checkpoint."""
        return self._is_trained

    @property
    def training_provenance(self) -> Dict[str, Any]:
        return {
            "is_trained": self._is_trained,
            "training_epochs_completed": self._training_epochs_completed,
            "training_sample_count": self._training_sample_count,
            "seed": self._seed,
            "dataset_info": dict(self._dataset_info),
            "normalization": {
                "position_scale_m": self.config.position_scale_m,
                "velocity_scale_mps": self.config.velocity_scale_mps,
                "origin": "target_reference_position",
            },
            "device": self.config.device,
        }

    def _extract_inputs_from_snapshot(
        self,
        snapshot: TrajectorySnapshot,
        agent_id: str,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[float, float], float]:
        """Extract strictly historical ego and neighbor tensors from a TrajectorySnapshot."""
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
        ego_hist = _encode_obs_sequence(
            obs_seq,
            ref_x=ref_x,
            ref_y=ref_y,
            history_length=self.config.history_length,
            pos_scale=self.config.position_scale_m,
            vel_scale=self.config.velocity_scale_mps,
        )

        # Select up to max_neighbors nearest co-present historical neighbors
        candidates: List[Tuple[float, str, List[TrajectoryObservation], float, float]] = []
        for other_id, other_seq in snapshot.trajectories.items():
            if other_id == agent_id or not other_seq:
                continue
            valid_nbr = [
                o for o in other_seq
                if o.timestamp <= ref_ts + 1e-9 and math.isfinite(o.x) and math.isfinite(o.y)
            ]
            if not valid_nbr:
                continue
            last_nbr = valid_nbr[-1]
            if ref_ts - float(last_nbr.timestamp) > self.config.max_neighbor_staleness_s:
                continue
            dx = float(last_nbr.x) - ref_x
            dy = float(last_nbr.y) - ref_y
            dist = math.hypot(dx, dy)
            candidates.append((dist, other_id, valid_nbr, dx, dy))

        candidates.sort(key=lambda item: (item[0], item[1]))
        selected = candidates[: self.config.max_neighbors]

        n_max = self.config.max_neighbors
        t_hist = self.config.history_length
        nbr_hist = np.zeros((n_max, t_hist, self.config.input_dim), dtype=np.float32)
        nbr_rel_pos = np.zeros((n_max, 2), dtype=np.float32)
        nbr_mask = np.zeros((n_max,), dtype=np.float32)

        for idx, (_, _, valid_nbr, dx, dy) in enumerate(selected):
            nbr_last = valid_nbr[-1]
            nbr_hist[idx] = _encode_obs_sequence(
                valid_nbr,
                ref_x=float(nbr_last.x),
                ref_y=float(nbr_last.y),
                history_length=t_hist,
                pos_scale=self.config.position_scale_m,
                vel_scale=self.config.velocity_scale_mps,
            )
            nbr_rel_pos[idx, 0] = dx
            nbr_rel_pos[idx, 1] = dy
            nbr_mask[idx] = 1.0

        return ego_hist, nbr_hist, nbr_rel_pos, nbr_mask, (ref_x, ref_y), float(ref_obs.timestamp)

    def _prepare_dataset_tensors(
        self,
        samples: Sequence[EvaluationSample],
    ) -> Tuple[
        Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        int,
        List[str],
    ]:
        """Convert EvaluationSample objects into batched tensors, rejecting invalid samples."""
        ego_list: List[np.ndarray] = []
        nbr_h_list: List[np.ndarray] = []
        nbr_p_list: List[np.ndarray] = []
        nbr_m_list: List[np.ndarray] = []
        target_list: List[np.ndarray] = []
        mask_list: List[np.ndarray] = []
        rejected_reasons: List[str] = []

        H = self.config.prediction_horizon
        pos_scale = self.config.position_scale_m

        for idx, sample in enumerate(samples):
            if not sample.ground_truth_future:
                rejected_reasons.append(f"sample[{idx}] ({sample.agent_id}): empty ground_truth_future")
                continue
            try:
                snap = sample.to_snapshot(timestep=self.config.prediction_interval)
                ego_h, nbr_h, nbr_p, nbr_m, (ref_x, ref_y), _ = self._extract_inputs_from_snapshot(
                    snap, sample.agent_id
                )
            except Exception as exc:  # noqa: BLE001
                rejected_reasons.append(f"sample[{idx}] ({getattr(sample, 'agent_id', '?')}): {exc}")
                continue

            target = np.zeros((H, 2), dtype=np.float32)
            t_mask = np.zeros((H, 2), dtype=np.float32)
            valid_future = True
            for k in range(min(H, len(sample.ground_truth_future))):
                gt = sample.ground_truth_future[k]
                if not (math.isfinite(gt.x) and math.isfinite(gt.y)):
                    valid_future = False
                    break
                target[k, 0] = (float(gt.x) - ref_x) / pos_scale
                target[k, 1] = (float(gt.y) - ref_y) / pos_scale
                t_mask[k, 0] = 1.0
                t_mask[k, 1] = 1.0

            if not valid_future or t_mask.sum() <= 0.0:
                rejected_reasons.append(f"sample[{idx}] ({sample.agent_id}): invalid ground_truth_future")
                continue

            ego_list.append(ego_h)
            nbr_h_list.append(nbr_h)
            nbr_p_list.append(nbr_p)
            nbr_m_list.append(nbr_m)
            target_list.append(target)
            mask_list.append(t_mask)

        if not ego_list:
            return None, len(rejected_reasons), rejected_reasons

        device = torch.device(self.config.device)
        tensors = (
            torch.tensor(np.stack(ego_list), dtype=torch.float32, device=device),
            torch.tensor(np.stack(nbr_h_list), dtype=torch.float32, device=device),
            torch.tensor(np.stack(nbr_p_list), dtype=torch.float32, device=device),
            torch.tensor(np.stack(nbr_m_list), dtype=torch.float32, device=device),
            torch.tensor(np.stack(target_list), dtype=torch.float32, device=device),
            torch.tensor(np.stack(mask_list), dtype=torch.float32, device=device),
        )
        return tensors, len(rejected_reasons), rejected_reasons

    @staticmethod
    def _masked_mse_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        sq = (pred - target) ** 2
        return (sq * mask).sum() / (mask.sum() + 1e-8)

    def fit(
        self,
        samples: Sequence[EvaluationSample],
        *,
        validation_samples: Optional[Sequence[EvaluationSample]] = None,
        epochs: int = 15,
        batch_size: int = 32,
        lr: Optional[float] = None,
        seed: Optional[int] = None,
        dataset_info: Optional[Mapping[str, Any]] = None,
        resume_optimizer: bool = False,
    ) -> Dict[str, Any]:
        """Train Social-LSTM on EvaluationSample objects with masked MSE loss.

        Returns a structured training history dict with per-epoch train/val loss
        and validation ADE/FDE.
        """
        if type(epochs) is not int or epochs < 1:
            raise ValueError(f"epochs must be an integer >= 1, got {epochs!r}")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")
        rate = float(lr) if lr is not None else float(self.config.learning_rate)
        if not math.isfinite(rate) or rate <= 0.0:
            raise ValueError(f"lr must be finite positive, got {rate!r}")

        train_pack, rejected_train, rejected_reasons = self._prepare_dataset_tensors(samples)
        if train_pack is None:
            raise ValueError(f"No valid training samples available (rejected={rejected_train})")

        val_pack = None
        if validation_samples:
            val_pack, _, _ = self._prepare_dataset_tensors(validation_samples)

        ego_t, nbr_h_t, nbr_p_t, nbr_m_t, target_t, mask_t = train_pack
        n_train = ego_t.shape[0]
        run_seed = int(seed) if seed is not None else self._seed
        self._seed = run_seed

        optimizer = optim.Adam(self.network.parameters(), lr=rate)
        if resume_optimizer and self._last_optimizer_state is not None:
            optimizer.load_state_dict(self._last_optimizer_state)

        perm_rng = np.random.default_rng(run_seed)
        train_losses: List[float] = []
        val_losses: List[float] = []
        val_ades: List[float] = []
        val_fdes: List[float] = []
        H = self.config.prediction_horizon

        for _ in range(epochs):
            self.network.train()
            indices = perm_rng.permutation(n_train)
            batch_losses: List[float] = []
            for start in range(0, n_train, batch_size):
                idx = indices[start : start + batch_size]
                optimizer.zero_grad()
                pred = self.network(
                    ego_t[idx], nbr_h_t[idx], nbr_p_t[idx], nbr_m_t[idx], horizon=H
                )
                loss = self._masked_mse_loss(pred, target_t[idx], mask_t[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.network.parameters(), max_norm=self.config.grad_clip_norm
                )
                optimizer.step()
                batch_losses.append(float(loss.item()))
            train_losses.append(float(np.mean(batch_losses)))

            if val_pack is not None:
                self.network.eval()
                v_ego, v_nh, v_np, v_nm, v_tgt, v_msk = val_pack
                with torch.no_grad():
                    v_pred = self.network(v_ego, v_nh, v_np, v_nm, horizon=H)
                    v_loss = self._masked_mse_loss(v_pred, v_tgt, v_msk)
                    val_losses.append(float(v_loss.item()))

                    # Compute metric-space validation ADE/FDE (metres)
                    pred_m = (v_pred * self.config.position_scale_m).cpu().numpy()
                    tgt_m = (v_tgt * self.config.position_scale_m).cpu().numpy()
                    msk_np = v_msk[:, :, 0].cpu().numpy()
                    ep_ades: List[float] = []
                    ep_fdes: List[float] = []
                    for i in range(pred_m.shape[0]):
                        valid_len = int(round(float(msk_np[i].sum())))
                        if valid_len > 0:
                            gt_pts = [(float(tgt_m[i, t, 0]), float(tgt_m[i, t, 1])) for t in range(valid_len)]
                            pr_pts = [(float(pred_m[i, t, 0]), float(pred_m[i, t, 1])) for t in range(valid_len)]
                            ep_ades.append(calculate_ade(gt_pts, pr_pts))
                            ep_fdes.append(calculate_fde(gt_pts, pr_pts))
                    val_ades.append(float(np.mean(ep_ades)) if ep_ades else float("nan"))
                    val_fdes.append(float(np.mean(ep_fdes)) if ep_fdes else float("nan"))

        self.network.eval()
        self._is_trained = True
        self._training_epochs_completed += epochs
        self._training_sample_count += n_train
        self._last_optimizer_state = optimizer.state_dict()
        if dataset_info is not None:
            self._dataset_info = dict(dataset_info)

        return {
            "epochs": epochs,
            "train_samples": n_train,
            "rejected_train_samples": rejected_train,
            "rejected_reasons": rejected_reasons[:10],
            "train_loss_history": train_losses,
            "val_loss_history": val_losses,
            "val_ade_history": val_ades,
            "val_fde_history": val_fdes,
        }

    def predict(
        self,
        snapshot: TrajectorySnapshot,
        agent_id: str,
        horizon: Optional[int] = None,
        prediction_interval: Optional[float] = None,
        context: Optional[PredictionContext] = None,
    ) -> TrajectoryPrediction:
        """Predict a deterministic future trajectory using historical ego + social context."""
        del context  # Standard Social-LSTM is context-free; accepts optional Phase 1 context safely
        eff_horizon = horizon if horizon is not None else self.config.prediction_horizon
        if type(eff_horizon) is not int or eff_horizon < 1:
            raise TrajectoryValidationError(
                f"horizon must be a positive integer, got {eff_horizon!r}",
                field="horizon",
                agent_id=agent_id,
            )

        interval = prediction_interval if prediction_interval is not None else snapshot.timestep
        if (
            type(interval) not in (float, int)
            or isinstance(interval, bool)
            or not math.isfinite(interval)
            or interval <= 0.0
        ):
            raise TrajectoryValidationError(
                f"prediction_interval must be a finite positive number, got {interval!r}",
                field="prediction_interval",
                agent_id=agent_id,
            )

        ego_h, nbr_h, nbr_p, nbr_m, (ref_x, ref_y), _ = self._extract_inputs_from_snapshot(
            snapshot, agent_id
        )
        device = torch.device(self.config.device)

        self.network.eval()
        with torch.no_grad():
            ego_t = torch.tensor(ego_h, dtype=torch.float32, device=device).unsqueeze(0)
            nbr_h_t = torch.tensor(nbr_h, dtype=torch.float32, device=device).unsqueeze(0)
            nbr_p_t = torch.tensor(nbr_p, dtype=torch.float32, device=device).unsqueeze(0)
            nbr_m_t = torch.tensor(nbr_m, dtype=torch.float32, device=device).unsqueeze(0)
            offsets_norm = self.network(ego_t, nbr_h_t, nbr_p_t, nbr_m_t, horizon=eff_horizon)
            offsets_m = (offsets_norm[0] * self.config.position_scale_m).cpu().numpy()

        source_ts = float(snapshot.current_timestamp)
        preds: List[PredictedPosition] = []
        for k in range(eff_horizon):
            t_fut = round(source_ts + (k + 1) * float(interval), 6)
            x_fut = float(ref_x + offsets_m[k, 0])
            y_fut = float(ref_y + offsets_m[k, 1])
            preds.append(PredictedPosition(timestamp=t_fut, x=x_fut, y=y_fut))

        return TrajectoryPrediction(
            agent_id=agent_id,
            source_step_index=snapshot.current_step,
            source_timestamp=source_ts,
            predictions=tuple(preds),
        )

    def save_checkpoint(self, path: Union[str, Path]) -> Path:
        """Persist model weights, config, optimizer state, normalization, and provenance."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_type": "SocialLSTMPredictor",
            "config": dataclasses.asdict(self.config),
            "model_state_dict": self.network.state_dict(),
            "optimizer_state_dict": self._last_optimizer_state,
            "training_epoch": self._training_epochs_completed,
            "training_sample_count": self._training_sample_count,
            "dataset_info": dict(self._dataset_info),
            "seed": self._seed,
            "is_trained": self._is_trained,
            "normalization": {
                "position_scale_m": self.config.position_scale_m,
                "velocity_scale_mps": self.config.velocity_scale_mps,
                "origin": "target_reference_position",
            },
        }
        torch.save(payload, dest)
        return dest

    @classmethod
    def load_checkpoint(
        cls,
        path: Union[str, Path],
        device: Optional[str] = None,
    ) -> "SocialLSTMPredictor":
        """Reload a SocialLSTMPredictor checkpoint with exact weights and provenance."""
        _require_torch()
        src = Path(path)
        if not src.is_file():
            raise FileNotFoundError(f"Social-LSTM checkpoint not found: {src}")
        target_device = device if device is not None else "cpu"
        payload = torch.load(src, map_location=target_device, weights_only=False)
        cfg_dict = dict(payload["config"])
        if device is not None:
            cfg_dict["device"] = device
        config = SocialLSTMConfig(**cfg_dict)
        predictor = cls(config=config, seed=int(payload.get("seed", 42)))
        predictor.network.load_state_dict(payload["model_state_dict"])
        predictor.network.eval()
        predictor._is_trained = bool(payload.get("is_trained", False))
        predictor._training_epochs_completed = int(payload.get("training_epoch", 0))
        predictor._training_sample_count = int(payload.get("training_sample_count", 0))
        predictor._dataset_info = dict(payload.get("dataset_info", {}))
        predictor._last_optimizer_state = payload.get("optimizer_state_dict")
        return predictor


__all__ = [
    "SocialLSTMConfig",
    "HistoryEncoder",
    "SocialPoolingLayer",
    "TrajectoryDecoder",
    "SocialLSTMNetwork",
    "SocialLSTMPredictor",
]
