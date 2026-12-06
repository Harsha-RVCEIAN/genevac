"""Layout-Conditioned MID extension for GenEvac-Sentinel (Phase 4 Prompt 2).

Extends the Phase 4 Prompt 1 core MID architecture (``mid_core.py``) with:
  1. ``SceneLayoutCNN``: Local + global CNN encoder over the 4-channel real-scene
     layout raster (``walkable``, ``obstacles``, ``exits``, ``signed_distance``)
     plus explicit channel-availability masking and neutral fallback when no
     reliable layout information exists.
  2. ``GoalConditioningEncoder``: Encodes genuine annotated target goals in
     target-relative coordinates, with an explicit neutral representation when
     no goal annotation is available (never reads future ground truth).
  3. ``LayoutConditionedMIDNetwork`` & ``LayoutConditionedMIDPredictor``:
     Fuses ``[history_emb, social_emb, layout_emb, goal_emb]`` into the core
     MID diffusion denoiser while preserving the exact Prompt 1 diffusion
     formulation, Stage 1 checkpoint compatibility, and Phase 1–3 contracts.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from genevac.prediction.data_contract import (
    PredictedPosition,
    TrajectoryPrediction,
    TrajectorySnapshot,
    TrajectoryValidationError,
)
from genevac.prediction.evaluation import EvaluationSample
from genevac.prediction.interfaces import PredictionContext
from genevac.prediction.layout_raster import LAYOUT_CHANNEL_NAMES, SceneLayoutRaster
from genevac.prediction.mid import MultiTrajectoryPrediction
from genevac.prediction.mid_core import (
    MIDCoreConfig,
    MIDPredictor,
    MotionIndeterminacyDiffusion,
)


@dataclass(frozen=True)
class MIDLayoutConfig:
    """Configuration for the Phase 4 Prompt 2 Layout-Conditioned MID extension."""

    patch_size: int = 32
    patch_extent_m: float = 16.0
    global_size: int = 16
    layout_channels: int = 4
    cnn_hidden_dim: int = 32
    layout_embed_dim: int = 128
    goal_embed_dim: int = 64
    initial_fusion_gate: float = 0.0  # Zero-init preserves Stage 1 when untrained/unavailable
    stage2_lr: float = 3e-4
    freeze_stage1_backbone: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SceneLayoutCNN(nn.Module):
    """Local + global CNN encoder for the 4-channel real-scene layout raster.

    Accepts:
      - ``local_patch``: ``(B, 4, P, P)`` egocentric raster around target's reference position
      - ``global_map``:  ``(B, 4, G, G)`` downsampled scene-level raster
      - ``channel_avail``: ``(B, 4)`` binary availability mask in ``{0, 1}``

    When ``channel_avail.sum(dim=-1) == 0`` (no reliable layout information for a
    scene), outputs a strictly neutral embedding so unavailable geometry never
    injects spurious CNN activations.
    """

    def __init__(self, config: MIDLayoutConfig) -> None:
        super().__init__()
        self.config = config
        c_in = config.layout_channels
        h = config.cnn_hidden_dim

        self.local_encoder = nn.Sequential(
            nn.Conv2d(c_in, h, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, h),
            nn.SiLU(),
            nn.Conv2d(h, h * 2, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, h * 2),
            nn.SiLU(),
            nn.Conv2d(h * 2, h * 2, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, h * 2),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.global_encoder = nn.Sequential(
            nn.Conv2d(c_in, h, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, h),
            nn.SiLU(),
            nn.Conv2d(h, h, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, h),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.proj = nn.Sequential(
            nn.Linear(h * 2 + h + c_in, config.layout_embed_dim),
            nn.LayerNorm(config.layout_embed_dim),
            nn.SiLU(),
            nn.Linear(config.layout_embed_dim, config.layout_embed_dim),
        )
        self.neutral_embedding = nn.Parameter(torch.zeros(1, config.layout_embed_dim))

    def forward(
        self,
        local_patch: torch.Tensor,
        global_map: torch.Tensor,
        channel_avail: torch.Tensor,
    ) -> torch.Tensor:
        has_layout = (channel_avail.sum(dim=-1, keepdim=True) > 0.0).float()  # (B, 1)
        masked_local = local_patch * channel_avail[:, :, None, None]
        masked_global = global_map * channel_avail[:, :, None, None]

        local_feat = self.local_encoder(masked_local)
        global_feat = self.global_encoder(masked_global)
        fused = self.proj(torch.cat([local_feat, global_feat, channel_avail], dim=-1))

        neutral = self.neutral_embedding.expand(local_patch.shape[0], -1)
        return has_layout * fused + (1.0 - has_layout) * neutral


class GoalConditioningEncoder(nn.Module):
    """Encodes genuine annotated target goals without leaking future trajectories.

    Accepts:
      - ``rel_goal_norm``: ``(B, 2)`` normalized target-relative goal ``(dx, dy) / position_scale_m``
      - ``goal_avail``:    ``(B, 1)`` binary availability flag in ``{0.0, 1.0}``
    """

    def __init__(self, goal_embed_dim: int = 64) -> None:
        super().__init__()
        self.goal_embed_dim = goal_embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(3, goal_embed_dim),
            nn.LayerNorm(goal_embed_dim),
            nn.SiLU(),
            nn.Linear(goal_embed_dim, goal_embed_dim),
        )
        self.neutral_embedding = nn.Parameter(torch.zeros(1, goal_embed_dim))

    def forward(self, rel_goal_norm: torch.Tensor, goal_avail: torch.Tensor) -> torch.Tensor:
        masked_goal = rel_goal_norm * goal_avail
        inp = torch.cat([masked_goal, goal_avail], dim=-1)
        encoded = self.mlp(inp)
        neutral = self.neutral_embedding.expand(rel_goal_norm.shape[0], -1)
        return goal_avail * encoded + (1.0 - goal_avail) * neutral


class LayoutConditionedMIDNetwork(nn.Module):
    """Combines Prompt 1 ``MotionIndeterminacyDiffusion`` with ``SceneLayoutCNN`` and ``GoalConditioningEncoder``.

    Preserves the exact Prompt 1 diffusion schedule and Transformer denoiser,
    conditioning the denoiser via a gated fusion of ``[history_emb, social_emb,
    layout_emb, goal_emb]`` passed into ``MIDTransformerDenoiser(..., layout_emb=env_cond)``.
    """

    def __init__(self, core_config: MIDCoreConfig, layout_config: MIDLayoutConfig) -> None:
        super().__init__()
        self.core_config = core_config
        self.layout_config = layout_config
        self.core = MotionIndeterminacyDiffusion(core_config)
        self.layout_encoder = SceneLayoutCNN(layout_config)
        self.goal_encoder = GoalConditioningEncoder(goal_embed_dim=layout_config.goal_embed_dim)

        d = core_config.d_model
        fusion_in = d + d + layout_config.layout_embed_dim + layout_config.goal_embed_dim
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_in, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.fusion_gate = nn.Parameter(torch.tensor(float(layout_config.initial_fusion_gate), dtype=torch.float32))

    def compute_env_conditioning(
        self,
        history_emb: torch.Tensor,
        social_emb: torch.Tensor,
        local_patch: torch.Tensor,
        global_map: torch.Tensor,
        channel_avail: torch.Tensor,
        rel_goal_norm: torch.Tensor,
        goal_avail: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute ``(env_cond, layout_emb, goal_emb)`` with explicit availability gating."""
        layout_emb = self.layout_encoder(local_patch, global_map, channel_avail)
        goal_emb = self.goal_encoder(rel_goal_norm, goal_avail)
        any_env = ((channel_avail.sum(dim=-1, keepdim=True) + goal_avail) > 0.0).float()
        fused = self.fusion_mlp(torch.cat([history_emb, social_emb, layout_emb, goal_emb], dim=-1))
        env_cond = any_env * self.fusion_gate * fused
        return env_cond, layout_emb, goal_emb

    def compute_training_loss(
        self,
        ego_hist: torch.Tensor,
        nbr_hist: torch.Tensor,
        nbr_rel: torch.Tensor,
        nbr_mask: torch.Tensor,
        target_future: torch.Tensor,
        target_mask: torch.Tensor,
        local_patch: torch.Tensor,
        global_map: torch.Tensor,
        channel_avail: torch.Tensor,
        rel_goal_norm: torch.Tensor,
        goal_avail: torch.Tensor,
    ) -> torch.Tensor:
        """Masked epsilon-prediction MSE loss conditioned on history, social, layout, and goal."""
        h_emb, s_emb = self.core.encode_context(ego_hist, nbr_hist, nbr_rel, nbr_mask)
        env_cond, _, _ = self.compute_env_conditioning(
            h_emb, s_emb, local_patch, global_map, channel_avail, rel_goal_norm, goal_avail
        )
        return self.core.training_loss(
            x_0=target_future,
            ego_hist=ego_hist,
            nbr_hist=nbr_hist,
            nbr_rel_state=nbr_rel,
            nbr_mask=nbr_mask,
            loss_mask=target_mask.unsqueeze(-1).expand(-1, -1, 2),
            layout_emb=env_cond,
        )

    @torch.no_grad()
    def sample_trajectories(
        self,
        ego_hist: torch.Tensor,
        nbr_hist: torch.Tensor,
        nbr_rel: torch.Tensor,
        nbr_mask: torch.Tensor,
        local_patch: torch.Tensor,
        global_map: torch.Tensor,
        channel_avail: torch.Tensor,
        rel_goal_norm: torch.Tensor,
        goal_avail: torch.Tensor,
        num_samples: int,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Reverse diffusion sampling conditioned on history, social, layout, and goal."""
        h_emb, s_emb = self.core.encode_context(ego_hist, nbr_hist, nbr_rel, nbr_mask)
        env_cond, _, _ = self.compute_env_conditioning(
            h_emb, s_emb, local_patch, global_map, channel_avail, rel_goal_norm, goal_avail
        )
        return self.core.sample(
            ego_hist=ego_hist,
            nbr_hist=nbr_hist,
            nbr_rel_state=nbr_rel,
            nbr_mask=nbr_mask,
            k_samples=num_samples,
            generator=generator,
            layout_emb=env_cond,
        )


def _extract_layout_and_goal_from_context(
    context: Optional[PredictionContext],
    ref_xy_m: Tuple[float, float],
    layout_config: MIDLayoutConfig,
    position_scale_m: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract ``(local_patch, global_map, channel_avail, rel_goal_norm, goal_avail)``.

    Strictly uses only static scene layout and genuine goal annotations from
    ``context`` (never future ground truth). Returns neutral zeros when absent.
    """
    p = layout_config.patch_size
    g = layout_config.global_size
    local_patch = np.zeros((4, p, p), dtype=np.float32)
    global_map = np.zeros((4, g, g), dtype=np.float32)
    channel_avail = np.zeros((4,), dtype=np.float32)
    rel_goal_norm = np.zeros((2,), dtype=np.float32)
    goal_avail = np.zeros((1,), dtype=np.float32)

    if context is None:
        return local_patch, global_map, channel_avail, rel_goal_norm, goal_avail

    raster: Optional[SceneLayoutRaster] = None
    if isinstance(context.environment, SceneLayoutRaster):
        raster = context.environment
    elif isinstance(context.metadata.get("scene_layout"), SceneLayoutRaster):
        raster = context.metadata["scene_layout"]

    if raster is not None and raster.has_valid_layout:
        local_patch, channel_avail = raster.extract_egocentric_patch(
            ref_xy_m, patch_size=p, patch_extent_m=layout_config.patch_extent_m
        )
        global_map = raster.global_summary(target_size=g)

    goal_xy: Optional[Tuple[float, float]] = None
    meta_goal = context.metadata.get("goal_xy")
    if meta_goal is not None and len(meta_goal) == 2:
        gx, gy = float(meta_goal[0]), float(meta_goal[1])
        if math.isfinite(gx) and math.isfinite(gy):
            goal_xy = (gx, gy)
    elif context.target_exit_id is not None and context.environment is not None:
        exits = getattr(context.environment, "exits", None) or ()
        for ex in exits:
            if str(getattr(ex, "id", "")) == str(context.target_exit_id):
                pos = getattr(ex, "position", None)
                if pos is not None and len(pos) >= 2:
                    goal_xy = (float(pos[0]), float(pos[1]))
                    break

    if goal_xy is not None:
        rel_goal_norm[0] = (goal_xy[0] - ref_xy_m[0]) / position_scale_m
        rel_goal_norm[1] = (goal_xy[1] - ref_xy_m[1]) / position_scale_m
        goal_avail[0] = 1.0

    return local_patch, global_map, channel_avail, rel_goal_norm, goal_avail


class LayoutConditionedMIDPredictor:
    """Phase 4 Prompt 2 Layout-Conditioned MID predictor.

    Implements both ``StochasticTrajectoryPredictor`` and ``TrajectoryPredictor``
    and accepts optional ``PredictionContext`` carrying a ``SceneLayoutRaster``
    and/or genuine annotated goal coordinates.
    """

    def __init__(
        self,
        core_config: Optional[MIDCoreConfig] = None,
        layout_config: Optional[MIDLayoutConfig] = None,
        seed: int = 42,
    ) -> None:
        self.core_config = core_config or MIDCoreConfig()
        self.layout_config = layout_config or MIDLayoutConfig(layout_embed_dim=self.core_config.d_model)
        self.seed = int(seed)
        self.device = torch.device(self.core_config.device)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.model = LayoutConditionedMIDNetwork(self.core_config, self.layout_config).to(self.device)

        self._feature_extractor = MIDPredictor(config=self.core_config, seed=self.seed)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.layout_config.stage2_lr)

        self._stage1_loaded: bool = False
        self._stage2_trained: bool = False
        self._training_epoch: int = 0
        self._stage2_sample_count: int = 0
        self._stage1_checkpoint_path: Optional[str] = None
        self._dataset_info: Dict[str, Any] = {}
        self._split_manifest: Dict[str, Any] = {}
        self._provenance: Dict[str, Any] = {
            "model": "LayoutConditionedMIDPredictor (Phase 4 Prompt 2)",
            "stage1_loaded": False,
            "stage2_trained": False,
            "seed": self.seed,
            "layout_channels": list(LAYOUT_CHANNEL_NAMES),
        }

    @property
    def model_name(self) -> str:
        return "LayoutConditionedMID"

    @property
    def is_stochastic(self) -> bool:
        return True

    @property
    def provenance(self) -> Dict[str, Any]:
        return dict(self._provenance)

    @classmethod
    def from_stage1_checkpoint(
        cls,
        stage1_checkpoint_path: Union[str, Path],
        layout_config: Optional[MIDLayoutConfig] = None,
        device: Optional[str] = None,
    ) -> "LayoutConditionedMIDPredictor":
        """Initialize from a trained Prompt 1 ``MIDPredictor`` checkpoint without modifying it."""
        path = Path(stage1_checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Stage 1 MID checkpoint not found: {path}")
        payload = torch.load(path, map_location=device or "cpu", weights_only=False)
        core_cfg_dict = dict(payload["model_config"])
        if device is not None:
            core_cfg_dict["device"] = device
        core_cfg = MIDCoreConfig(**core_cfg_dict)
        l_cfg = layout_config or MIDLayoutConfig(layout_embed_dim=core_cfg.d_model)

        pred = cls(core_config=core_cfg, layout_config=l_cfg, seed=int(payload.get("seed", 42)))
        pred.model.core.load_state_dict(payload["model_state_dict"], strict=True)
        pred._stage1_loaded = True
        pred._stage1_checkpoint_path = str(path)
        pred._dataset_info = dict(payload.get("dataset_info", {}))
        pred._split_manifest = dict(payload.get("split_manifest", {}))
        pred._provenance.update(
            {
                "stage1_loaded": True,
                "stage1_checkpoint_path": str(path),
                "stage1_training_epoch": int(payload.get("training_epoch", 0)),
                "stage1_training_sample_count": int(payload.get("training_sample_count", 0)),
                "stage1_dataset_info": dict(payload.get("dataset_info", {})),
            }
        )
        return pred

    def fit_stage2(
        self,
        train_samples: Sequence[EvaluationSample],
        scene_layouts: Mapping[str, SceneLayoutRaster],
        train_scene_ids: Optional[Sequence[str]] = None,
        val_samples: Optional[Sequence[EvaluationSample]] = None,
        val_scene_ids: Optional[Sequence[str]] = None,
        goal_annotations: Optional[Mapping[Tuple[str, str], Tuple[float, float]]] = None,
        epochs: int = 3,
        batch_size: int = 32,
        dataset_info: Optional[Mapping[str, Any]] = None,
        split_manifest: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Stage 2 fine-tuning strictly on real-world samples with verified layout annotations.

        Samples whose scene has no valid layout (``has_valid_layout == False``) are
        explicitly excluded — never trained on fabricated or unavailable geometry.
        If zero valid layout-annotated training samples exist, returns honestly with
        ``stage2_trained=False`` and leaves Stage 1 weights untouched.
        """
        def _prepare(
            samples: Sequence[EvaluationSample],
            sids: Optional[Sequence[str]],
        ) -> Tuple[List[Tuple[Any, ...]], int]:
            prepared: List[Tuple[Any, ...]] = []
            skipped_no_layout = 0
            for idx, s in enumerate(samples):
                sid = str(sids[idx]) if sids is not None else str(s.cohort)
                raster = scene_layouts.get(sid)
                if raster is None or not raster.has_valid_layout:
                    skipped_no_layout += 1
                    continue
                if len(s.ground_truth_future) < 1:
                    continue
                snap = s.to_snapshot(timestep=self.core_config.prediction_interval)
                ego_hist, nbr_hist, nbr_rel, nbr_mask, ref_xy = self._feature_extractor._extract_snapshot_inputs(
                    snap, s.agent_id
                )
                goal_xy = goal_annotations.get((sid, str(s.agent_id))) if goal_annotations is not None else None
                ctx = PredictionContext(
                    environment=raster,
                    metadata={"goal_xy": goal_xy} if goal_xy is not None else {},
                )
                local_p, glob_m, ch_av, rel_g, g_av = _extract_layout_and_goal_from_context(
                    ctx, ref_xy, self.layout_config, self.core_config.position_scale_m
                )
                h_len = self.core_config.prediction_horizon
                fut = np.zeros((h_len, 2), dtype=np.float32)
                fmask = np.zeros((h_len,), dtype=np.float32)
                steps_avail = min(len(s.ground_truth_future), h_len)
                for i in range(steps_avail):
                    obs_f = s.ground_truth_future[i]
                    fut[i, 0] = (float(obs_f.x) - ref_xy[0]) / self.core_config.position_scale_m
                    fut[i, 1] = (float(obs_f.y) - ref_xy[1]) / self.core_config.position_scale_m
                    fmask[i] = 1.0
                prepared.append((ego_hist, nbr_hist, nbr_rel, nbr_mask, fut, fmask, local_p, glob_m, ch_av, rel_g, g_av))
            return prepared, skipped_no_layout

        train_data, skipped_train = _prepare(train_samples, train_scene_ids)
        val_data, skipped_val = _prepare(val_samples or (), val_scene_ids)

        if not train_data:
            return {
                "stage2_trained": False,
                "reason": (
                    "Insufficient real-world layout-annotated training data: "
                    f"0/{len(train_samples)} training samples have genuine scene layout annotations "
                    f"({skipped_train} excluded for unavailable layout)."
                ),
                "train_samples_with_layout": 0,
                "train_samples_skipped_no_layout": skipped_train,
                "val_samples_with_layout": len(val_data),
                "val_samples_skipped_no_layout": skipped_val,
                "train_loss_history": [],
                "val_loss_history": [],
            }

        if self.layout_config.freeze_stage1_backbone:
            for p in self.model.core.parameters():
                p.requires_grad = False

        with torch.no_grad():
            if abs(float(self.model.fusion_gate.item())) < 1e-6:
                self.model.fusion_gate.fill_(0.1)

        rng = np.random.default_rng(self.seed)
        train_loss_history: List[float] = []
        val_loss_history: List[float] = []

        def _collate(batch_items: List[Tuple[Any, ...]]) -> Tuple[torch.Tensor, ...]:
            cols = list(zip(*batch_items))
            return tuple(torch.from_numpy(np.stack(c, axis=0)).to(self.device) for c in cols)

        torch.manual_seed(self.seed)
        for _ in range(epochs):
            self.model.train()
            indices = rng.permutation(len(train_data))
            epoch_losses: List[float] = []
            for start in range(0, len(indices), batch_size):
                b_idx = indices[start : start + batch_size]
                tensors = _collate([train_data[i] for i in b_idx])
                self.optimizer.zero_grad()
                loss = self.model.compute_training_loss(*tensors)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.core_config.grad_clip_norm)
                self.optimizer.step()
                epoch_losses.append(float(loss.item()))
            train_loss_history.append(float(np.mean(epoch_losses)))
            self._training_epoch += 1

            if val_data:
                self.model.eval()
                with torch.no_grad():
                    v_losses: List[float] = []
                    for start in range(0, len(val_data), batch_size):
                        tensors = _collate(val_data[start : start + batch_size])
                        v_losses.append(float(self.model.compute_training_loss(*tensors).item()))
                    val_loss_history.append(float(np.mean(v_losses)))

        self._stage2_trained = True
        self._stage2_sample_count = len(train_data)
        if dataset_info:
            self._dataset_info.update(dict(dataset_info))
        if split_manifest:
            self._split_manifest.update(dict(split_manifest))
        self._provenance.update(
            {
                "stage2_trained": True,
                "stage2_epochs": epochs,
                "stage2_sample_count": len(train_data),
                "stage2_skipped_no_layout": skipped_train,
                "stage2_train_loss_history": train_loss_history,
                "stage2_val_loss_history": val_loss_history,
            }
        )
        return {
            "stage2_trained": True,
            "epochs": epochs,
            "train_samples_with_layout": len(train_data),
            "train_samples_skipped_no_layout": skipped_train,
            "val_samples_with_layout": len(val_data),
            "val_samples_skipped_no_layout": skipped_val,
            "train_loss_history": train_loss_history,
            "val_loss_history": val_loss_history,
        }

    def predict_samples(
        self,
        snapshot: TrajectorySnapshot,
        agent_id: str,
        num_samples: Optional[int] = None,
        horizon: Optional[int] = None,
        prediction_interval: Optional[float] = None,
        seed: Optional[int] = None,
        context: Optional[PredictionContext] = None,
        **kwargs: Any,
    ) -> MultiTrajectoryPrediction:
        """Generate K stochastic trajectories conditioned on history, social, layout, and goal."""
        k = int(num_samples if num_samples is not None else kwargs.get("k_samples", self.core_config.k_samples))
        if k < 1:
            raise TrajectoryValidationError(f"num_samples must be >= 1, got {k}", field="num_samples")

        h_req = int(horizon) if horizon is not None else self.core_config.prediction_horizon
        dt = float(prediction_interval) if prediction_interval is not None else self.core_config.prediction_interval

        ego_hist, nbr_hist, nbr_rel, nbr_mask, ref_xy = self._feature_extractor._extract_snapshot_inputs(
            snapshot, agent_id
        )
        ref_t = float(snapshot.current_timestamp)
        local_p, glob_m, ch_av, rel_g, g_av = _extract_layout_and_goal_from_context(
            context, ref_xy, self.layout_config, self.core_config.position_scale_m
        )

        self.model.eval()
        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(self.seed if seed is None else seed))

        with torch.no_grad():
            samples_norm = self.model.sample_trajectories(
                ego_hist=torch.from_numpy(ego_hist).unsqueeze(0).to(self.device),
                nbr_hist=torch.from_numpy(nbr_hist).unsqueeze(0).to(self.device),
                nbr_rel=torch.from_numpy(nbr_rel).unsqueeze(0).to(self.device),
                nbr_mask=torch.from_numpy(nbr_mask).unsqueeze(0).to(self.device),
                local_patch=torch.from_numpy(local_p).unsqueeze(0).to(self.device),
                global_map=torch.from_numpy(glob_m).unsqueeze(0).to(self.device),
                channel_avail=torch.from_numpy(ch_av).unsqueeze(0).to(self.device),
                rel_goal_norm=torch.from_numpy(rel_g).unsqueeze(0).to(self.device),
                goal_avail=torch.from_numpy(g_av).unsqueeze(0).to(self.device),
                num_samples=k,
                generator=gen,
            )[0].cpu().numpy()  # (K, H, 2)

        offsets_m = samples_norm[:, :h_req, :] * self.core_config.position_scale_m
        trajectories: List[TrajectoryPrediction] = []
        for s_idx in range(k):
            pts = tuple(
                PredictedPosition(
                    timestamp=round(ref_t + (step_i + 1) * dt, 6),
                    x=float(ref_xy[0] + offsets_m[s_idx, min(step_i, offsets_m.shape[1] - 1), 0]),
                    y=float(ref_xy[1] + offsets_m[s_idx, min(step_i, offsets_m.shape[1] - 1), 1]),
                )
                for step_i in range(h_req)
            )
            trajectories.append(
                TrajectoryPrediction(
                    agent_id=agent_id,
                    source_step_index=snapshot.current_step,
                    source_timestamp=ref_t,
                    predictions=pts,
                )
            )

        mean_m = offsets_m.mean(axis=0)
        mean_pred = TrajectoryPrediction(
            agent_id=agent_id,
            source_step_index=snapshot.current_step,
            source_timestamp=ref_t,
            predictions=tuple(
                PredictedPosition(
                    timestamp=round(ref_t + (step_i + 1) * dt, 6),
                    x=float(ref_xy[0] + mean_m[min(step_i, mean_m.shape[0] - 1), 0]),
                    y=float(ref_xy[1] + mean_m[min(step_i, mean_m.shape[0] - 1), 1]),
                )
                for step_i in range(h_req)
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
            source_timestamp=ref_t,
            samples=tuple(trajectories),
            mean_prediction=mean_pred,
            sample_diversity=diversity,
            point_walkability=None,
            segment_collision_free=None,
            walkable_validity=None,
            is_trained_model=bool(self._stage1_loaded or self._stage2_trained),
            sample_count=k,
        )

    def predict(
        self,
        snapshot: TrajectorySnapshot,
        agent_id: str,
        horizon: Optional[int] = None,
        prediction_interval: Optional[float] = None,
        seed: Optional[int] = None,
        context: Optional[PredictionContext] = None,
    ) -> TrajectoryPrediction:
        """Deterministic summary trajectory (mean over K samples)."""
        multi = self.predict_samples(
            snapshot,
            agent_id,
            num_samples=self.core_config.k_samples,
            horizon=horizon,
            prediction_interval=prediction_interval,
            seed=seed,
            context=context,
        )
        return multi.mean_prediction

    def save_checkpoint(self, checkpoint_path: Union[str, Path]) -> Path:
        """Save Stage 2 / layout-conditioned checkpoint with complete provenance."""
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "core_config": asdict(self.core_config),
            "layout_config": self.layout_config.to_dict(),
            "stage1_loaded": self._stage1_loaded,
            "stage1_checkpoint_path": self._stage1_checkpoint_path,
            "stage2_trained": self._stage2_trained,
            "training_epoch": self._training_epoch,
            "stage2_sample_count": self._stage2_sample_count,
            "dataset_info": dict(self._dataset_info),
            "split_manifest": dict(self._split_manifest),
            "seed": self.seed,
            "normalization": {
                "position_scale_m": self.core_config.position_scale_m,
                "velocity_scale_mps": self.core_config.velocity_scale_mps,
                "time_scale_s": self.core_config.time_scale_s,
                "origin": "target_reference_position",
            },
            "provenance": dict(self._provenance),
        }
        torch.save(payload, path)
        return path

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint_path: Union[str, Path],
        device: Optional[str] = None,
    ) -> "LayoutConditionedMIDPredictor":
        """Reload a saved ``LayoutConditionedMIDPredictor`` checkpoint."""
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Layout-conditioned MID checkpoint not found: {path}")
        payload = torch.load(path, map_location=device or "cpu", weights_only=False)
        core_cfg_dict = dict(payload["core_config"])
        if device is not None:
            core_cfg_dict["device"] = device
        core_cfg = MIDCoreConfig(**core_cfg_dict)
        layout_cfg = MIDLayoutConfig(**dict(payload["layout_config"]))

        pred = cls(core_config=core_cfg, layout_config=layout_cfg, seed=int(payload.get("seed", 42)))
        pred.model.load_state_dict(payload["model_state_dict"], strict=True)
        if "optimizer_state_dict" in payload:
            pred.optimizer.load_state_dict(payload["optimizer_state_dict"])
        pred._stage1_loaded = bool(payload.get("stage1_loaded", False))
        pred._stage1_checkpoint_path = payload.get("stage1_checkpoint_path")
        pred._stage2_trained = bool(payload.get("stage2_trained", False))
        pred._training_epoch = int(payload.get("training_epoch", 0))
        pred._stage2_sample_count = int(payload.get("stage2_sample_count", 0))
        pred._dataset_info = dict(payload.get("dataset_info", {}))
        pred._split_manifest = dict(payload.get("split_manifest", {}))
        pred._provenance = dict(payload.get("provenance", {}))
        return pred


__all__ = [
    "GoalConditioningEncoder",
    "LayoutConditionedMIDNetwork",
    "LayoutConditionedMIDPredictor",
    "MIDLayoutConfig",
    "SceneLayoutCNN",
]
