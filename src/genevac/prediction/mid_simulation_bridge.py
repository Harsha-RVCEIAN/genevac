"""Isolated MID-to-Pavan Simulation Bridge for GenEvac-Sentinel (Phase 2).

Connects Pavan's authoritative ``SimulationEngine`` / ``SimulationObservationSnapshot``
stream to an existing trained MID predictor without modifying any MID model code,
MID interfaces, shared data contracts, checkpoints, or simulation physics.

Architecture:
- Reuses ``SimulationTrajectoryAdapter`` and ``TrajectoryHistoryBuffer`` for
  read-only observation ingestion, cadence filtering, cohort tracking, and
  duplicate-snapshot protection.
- Reuses Phase 1's ``convert_building_for_mid`` / ``building_to_environment_map`` /
  ``building_to_scene_layout_raster`` from ``genevac.simulation.mid_layout_adapter``.
- Reuses existing ``TrajectorySnapshot``, ``PredictionContext``, and
  ``invoke_stochastic_predictor`` / ``invoke_predictor`` from ``genevac.prediction``.
- Preserves full ``MultiTrajectoryPrediction`` stochastic samples (never discards
  uncertainty) alongside validated mean coordinates, statuses, and per-agent
  inference latency.
- Strictly observational: never mutates pedestrian state, building geometry, or
  the simulation clock, and never feeds predictions back into simulation physics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from pathlib import Path
import time
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import torch

from genevac.environment.models import Building
from genevac.prediction import TrajectoryHistoryBuffer
from genevac.prediction.adapter import SimulationTrajectoryAdapter, SnapshotAdaptationReport
from genevac.prediction.controller import CollisionAvoidanceSafetyLayer
from genevac.prediction.data_contract import (
    TrajectoryPrediction,
    TrajectorySnapshot,
)
from genevac.prediction.interfaces import (
    PredictionContext,
    StochasticTrajectoryPredictor,
    invoke_predictor,
    invoke_stochastic_predictor,
)
from genevac.prediction.mid import (
    EvacuationMIDPredictor,
    MultiTrajectoryPrediction,
    line_segment_intersects_box,
)
from genevac.prediction.safety import (
    SafeTrajectoryResult,
    SafetyConfig,
    TrajectorySafetyAdapter,
)
from genevac.simulation.mid_layout_adapter import (
    AdaptedMIDLayout,
    MidLayoutCompatibilityError,
    convert_building_for_mid,
)


DEFAULT_MID_CHECKPOINT_PATH = Path("data/processed/real_world/checkpoints/eth_eth_loso_mid.pt")


class BridgePredictionStatus(str, Enum):
    """Explicit prediction outcome state for a single pedestrian at one observation tick."""

    OK = "OK"
    DISABLED = "DISABLED"
    INSUFFICIENT_HISTORY = "INSUFFICIENT_HISTORY"
    INVALID_TARGET_EXIT = "INVALID_TARGET_EXIT"
    INVALID_ENVIRONMENT = "INVALID_ENVIRONMENT"
    TIMING_MISMATCH = "TIMING_MISMATCH"
    INVALID_PREDICTION = "INVALID_PREDICTION"
    PREDICTION_FAILED = "PREDICTION_FAILED"
    NOT_ACTIVE = "NOT_ACTIVE"


class SafetyCorrectionStatus(str, Enum):
    """Explicit safety post-processing outcome for one pedestrian's MID prediction."""

    DISABLED = "DISABLED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    UNCHANGED_SAFE = "UNCHANGED_SAFE"
    CORRECTED_SAFE = "CORRECTED_SAFE"
    INFEASIBLE = "INFEASIBLE"
    UNSUPPORTED_ENVIRONMENT = "UNSUPPORTED_ENVIRONMENT"
    SAFETY_FAILED = "SAFETY_FAILED"


@dataclass(frozen=True)
class MIDCheckpointInfo:
    """Verified metadata inspected directly from a MID checkpoint file."""

    checkpoint_path: str
    predictor_class: str
    is_trained: bool
    horizon: int
    prediction_interval: float
    k_samples: int
    min_history_required: int
    uses_environment_map: bool
    uses_layout_raster: bool
    uses_target_exit: bool
    training_sample_count: int
    training_epochs: int
    raw_config: Mapping[str, Any] = field(default_factory=dict)


def inspect_mid_checkpoint(checkpoint_path: Union[str, Path]) -> MIDCheckpointInfo:
    """Inspect a PyTorch MID checkpoint and deterministically identify its owning predictor class.

    Raises:
        FileNotFoundError: If ``checkpoint_path`` does not exist.
        ValueError: If checkpoint schema does not unambiguously match a supported MID class.
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"MID checkpoint not found: {path}")

    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported checkpoint payload type: {type(payload).__name__}")

    # 1. EvacuationMIDPredictor (src/genevac/prediction/mid.py)
    if "config" in payload and "network_state_dict" in payload:
        cfg = dict(payload["config"])
        prov = dict(payload.get("provenance", {}))
        return MIDCheckpointInfo(
            checkpoint_path=str(path),
            predictor_class="EvacuationMIDPredictor",
            is_trained=bool(prov.get("is_trained", False)),
            horizon=int(cfg["horizon"]),
            prediction_interval=float(cfg["prediction_interval"]),
            k_samples=int(cfg["k_samples"]),
            min_history_required=2,
            uses_environment_map=True,
            uses_layout_raster=False,
            uses_target_exit=True,
            training_sample_count=int(prov.get("training_sample_count", 0)),
            training_epochs=int(prov.get("training_epochs_completed", 0)),
            raw_config=MappingProxyType(cfg),
        )

    # 2. MIDPredictor (src/genevac/prediction/mid_core.py)
    if payload.get("model_type") == "MIDPredictor" and "model_config" in payload and "model_state_dict" in payload:
        cfg = dict(payload["model_config"])
        return MIDCheckpointInfo(
            checkpoint_path=str(path),
            predictor_class="MIDPredictor",
            is_trained=bool(payload.get("is_trained", False)),
            horizon=int(cfg["prediction_horizon"]),
            prediction_interval=float(cfg["prediction_interval"]),
            k_samples=int(cfg["k_samples"]),
            min_history_required=int(cfg.get("history_length", 8)),
            uses_environment_map=False,
            uses_layout_raster=False,
            uses_target_exit=False,
            training_sample_count=int(payload.get("training_sample_count", 0)),
            training_epochs=int(payload.get("training_epoch", 0)),
            raw_config=MappingProxyType(cfg),
        )

    # 3. LayoutConditionedMIDPredictor (src/genevac/prediction/mid_layout.py)
    if "core_config" in payload and "layout_config" in payload and "model_state_dict" in payload:
        core_cfg = dict(payload["core_config"])
        return MIDCheckpointInfo(
            checkpoint_path=str(path),
            predictor_class="LayoutConditionedMIDPredictor",
            is_trained=bool(payload.get("stage2_trained", False) or payload.get("stage1_loaded", False)),
            horizon=int(core_cfg["prediction_horizon"]),
            prediction_interval=float(core_cfg["prediction_interval"]),
            k_samples=int(core_cfg["k_samples"]),
            min_history_required=int(core_cfg.get("history_length", 8)),
            uses_environment_map=True,
            uses_layout_raster=True,
            uses_target_exit=True,
            training_sample_count=int(payload.get("stage2_sample_count", 0)),
            training_epochs=int(payload.get("training_epoch", 0)),
            raw_config=MappingProxyType({"core_config": core_cfg, "layout_config": dict(payload["layout_config"])}),
        )

    raise ValueError(
        f"Unrecognized MID checkpoint schema in '{path}'. Keys found: {sorted(payload.keys())}. "
        "Refusing to guess or silently substitute a predictor."
    )


def load_mid_predictor_from_checkpoint(
    checkpoint_path: Union[str, Path],
    *,
    device: str = "cpu",
) -> Tuple[Any, MIDCheckpointInfo]:
    """Load the exact MID predictor class matching ``checkpoint_path``."""
    info = inspect_mid_checkpoint(checkpoint_path)
    if info.predictor_class == "EvacuationMIDPredictor":
        predictor = EvacuationMIDPredictor.load_checkpoint(checkpoint_path, device=device)
        return predictor, info
    if info.predictor_class == "MIDPredictor":
        from genevac.prediction.mid_core import MIDPredictor

        predictor = MIDPredictor.load_checkpoint(checkpoint_path, device=device)
        return predictor, info
    if info.predictor_class == "LayoutConditionedMIDPredictor":
        from genevac.prediction.mid_layout import LayoutConditionedMIDPredictor

        predictor = LayoutConditionedMIDPredictor.load_checkpoint(checkpoint_path, device=device)
        return predictor, info
    raise ValueError(f"Unsupported predictor_class: {info.predictor_class!r}")


@dataclass(frozen=True)
class MIDBridgeConfig:
    """Validated configuration for the isolated MID simulation bridge."""

    enabled: bool = True
    checkpoint_path: Optional[str] = str(DEFAULT_MID_CHECKPOINT_PATH)
    device: str = "cpu"
    observation_interval: float = 0.4
    prediction_interval: Optional[float] = None  # Defaults to checkpoint/model interval (0.4 s)
    horizon: Optional[int] = None  # Defaults to checkpoint/model horizon (12)
    k_samples: Optional[int] = None  # Defaults to checkpoint/model k_samples (20)
    min_history_required: Optional[int] = None  # Defaults to model's required history (2 for EvacuationMIDPredictor)
    history_window: int = 20
    include_walls_in_env_map: bool = True
    raster_resolution_m: float = 0.25
    default_pedestrian_radius_m: float = 0.3
    enforce_timing_match: bool = True
    timing_tolerance_s: float = 1e-4
    seed: int = 42
    run_id: str = "phase2_mid_run"
    # Phase 4: Optional read-only safety post-processing (off by default to preserve Phase 2/3 behavior)
    safety_enabled: bool = False
    safety_config: SafetyConfig = field(default_factory=SafetyConfig)
    safety_apply_to_samples: bool = True
    safety_environment_mode: str = "environment_map"  # "environment_map" (Phase 1 converted) or "building"

    def __post_init__(self) -> None:
        if not math.isfinite(self.observation_interval) or self.observation_interval <= 0.0:
            raise ValueError(f"observation_interval must be finite positive, got {self.observation_interval!r}")
        if self.prediction_interval is not None and (
            not math.isfinite(self.prediction_interval) or self.prediction_interval <= 0.0
        ):
            raise ValueError(f"prediction_interval must be finite positive, got {self.prediction_interval!r}")
        if self.horizon is not None and (type(self.horizon) is not int or self.horizon < 1):
            raise ValueError(f"horizon must be int >= 1, got {self.horizon!r}")
        if self.k_samples is not None and (type(self.k_samples) is not int or self.k_samples < 1):
            raise ValueError(f"k_samples must be int >= 1, got {self.k_samples!r}")
        if self.min_history_required is not None and (
            type(self.min_history_required) is not int or self.min_history_required < 2
        ):
            raise ValueError(f"min_history_required must be int >= 2, got {self.min_history_required!r}")
        if type(self.history_window) is not int or self.history_window < 2:
            raise ValueError(f"history_window must be int >= 2, got {self.history_window!r}")
        if not math.isfinite(self.default_pedestrian_radius_m) or self.default_pedestrian_radius_m <= 0.0:
            raise ValueError(
                f"default_pedestrian_radius_m must be finite positive, got {self.default_pedestrian_radius_m!r}"
            )
        if self.safety_environment_mode not in ("environment_map", "building"):
            raise ValueError(
                f"safety_environment_mode must be 'environment_map' or 'building', got {self.safety_environment_mode!r}"
            )


@dataclass(frozen=True)
class PedestrianMIDPredictionRecord:
    """Structured, identifiable prediction output for one pedestrian at one observation tick.

    Preserves raw MID predictions (``mean_prediction`` and ``stochastic_prediction``) untouched
    alongside optional safety-corrected outputs (``safe_mean_prediction``,
    ``safe_stochastic_prediction``, ``safety_result``, ``sample_safety_results``).
    """

    pedestrian_id: str
    step_index: int
    observation_timestamp: float
    target_exit_id: Optional[str]
    status: BridgePredictionStatus
    history_length: int
    prediction_interval_s: float
    horizon: int
    predicted_timestamps: Tuple[float, ...] = ()
    predicted_coordinates: Tuple[Tuple[float, float], ...] = ()
    mean_prediction: Optional[TrajectoryPrediction] = None
    stochastic_prediction: Optional[MultiTrajectoryPrediction] = None
    sample_count: int = 0
    inference_latency_ms: float = 0.0
    error_message: str = ""
    # Phase 4 additive safety post-processing outputs (never overwrite raw predictions)
    safety_enabled: bool = False
    safety_status: SafetyCorrectionStatus = SafetyCorrectionStatus.DISABLED
    safe_mean_prediction: Optional[TrajectoryPrediction] = None
    safe_predicted_coordinates: Tuple[Tuple[float, float], ...] = ()
    safe_stochastic_prediction: Optional[MultiTrajectoryPrediction] = None
    safety_result: Optional[SafeTrajectoryResult] = None
    sample_safety_results: Tuple[SafeTrajectoryResult, ...] = ()
    safety_latency_ms: float = 0.0
    safety_error_message: str = ""
    prediction_provenance: Mapping[str, Any] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return self.status == BridgePredictionStatus.OK and self.mean_prediction is not None

    @property
    def has_safe_prediction(self) -> bool:
        return (
            self.safety_enabled
            and self.safe_mean_prediction is not None
            and self.safety_status in (SafetyCorrectionStatus.UNCHANGED_SAFE, SafetyCorrectionStatus.CORRECTED_SAFE)
        )

    def to_dict(self) -> Dict[str, Any]:
        stoch = self.stochastic_prediction
        s_res = self.safety_result
        return {
            "pedestrian_id": self.pedestrian_id,
            "step_index": self.step_index,
            "observation_timestamp": self.observation_timestamp,
            "target_exit_id": self.target_exit_id,
            "status": self.status.value,
            "is_valid": self.is_valid,
            "history_length": self.history_length,
            "prediction_interval_s": self.prediction_interval_s,
            "horizon": self.horizon,
            "sample_count": self.sample_count,
            "predicted_timestamps": list(self.predicted_timestamps),
            "predicted_coordinates": [list(pt) for pt in self.predicted_coordinates],
            "sample_diversity_m": float(stoch.sample_diversity) if stoch is not None else None,
            "point_walkability": float(stoch.point_walkability) if (stoch is not None and stoch.point_walkability is not None) else None,
            "segment_collision_free": float(stoch.segment_collision_free) if (stoch is not None and stoch.segment_collision_free is not None) else None,
            "is_trained_model": bool(stoch.is_trained_model) if stoch is not None else None,
            "inference_latency_ms": round(self.inference_latency_ms, 4),
            "error_message": self.error_message,
            "safety_enabled": self.safety_enabled,
            "safety_status": self.safety_status.value,
            "safe_predicted_coordinates": [list(pt) for pt in self.safe_predicted_coordinates],
            "safe_sample_count": int(self.safe_stochastic_prediction.sample_count) if self.safe_stochastic_prediction is not None else 0,
            "safety_evaluated": bool(s_res.safety_evaluated) if s_res is not None else False,
            "is_raw_safe": s_res.is_raw_safe if s_res is not None else None,
            "is_adjusted_safe": s_res.is_adjusted_safe if s_res is not None else None,
            "safety_interventions_applied": int(s_res.interventions_applied) if s_res is not None else 0,
            "safety_unresolved_violations": int(s_res.unresolved_violations) if s_res is not None else 0,
            "safety_max_correction_m": round(float(s_res.max_correction_m), 4) if s_res is not None else 0.0,
            "safety_mean_correction_m": round(float(s_res.mean_correction_m), 4) if s_res is not None else 0.0,
            "safety_latency_ms": round(self.safety_latency_ms, 4),
            "safety_error_message": self.safety_error_message,
            "prediction_provenance": dict(self.prediction_provenance),
        }


@dataclass(frozen=True)
class BridgeTickResult:
    """Aggregated read-only bridge output for one simulation observation snapshot."""

    snapshot_id: str
    step_index: int
    timestamp: float
    enabled: bool
    is_duplicate_snapshot: bool
    adaptation_report: Optional[SnapshotAdaptationReport]
    predictions: Mapping[str, PedestrianMIDPredictionRecord]
    skipped_pedestrian_statuses: Mapping[str, str] = field(default_factory=dict)
    total_inference_latency_ms: float = 0.0
    total_safety_latency_ms: float = 0.0
    safety_enabled: bool = False
    error_message: str = ""

    @property
    def valid_prediction_count(self) -> int:
        return sum(1 for r in self.predictions.values() if r.is_valid)

    @property
    def invalid_or_failed_count(self) -> int:
        return sum(
            1
            for r in self.predictions.values()
            if r.status
            in (
                BridgePredictionStatus.INVALID_TARGET_EXIT,
                BridgePredictionStatus.INVALID_ENVIRONMENT,
                BridgePredictionStatus.TIMING_MISMATCH,
                BridgePredictionStatus.INVALID_PREDICTION,
                BridgePredictionStatus.PREDICTION_FAILED,
            )
        )


def _validate_trajectory_prediction(
    pred: TrajectoryPrediction,
    *,
    expected_agent_id: str,
    current_timestamp: float,
    expected_horizon: int,
) -> Optional[str]:
    """Validate prediction identity, horizon length, finite coordinates, and strictly future timestamps."""
    if not isinstance(pred, TrajectoryPrediction):
        return f"Expected TrajectoryPrediction, got {type(pred).__name__}"
    if pred.agent_id != expected_agent_id:
        return f"Prediction agent_id mismatch: expected '{expected_agent_id}', got '{pred.agent_id}'"
    if len(pred.predictions) != expected_horizon:
        return f"Prediction horizon mismatch: expected {expected_horizon}, got {len(pred.predictions)}"
    prev_t = float(current_timestamp)
    for idx, pt in enumerate(pred.predictions):
        if not (math.isfinite(pt.x) and math.isfinite(pt.y) and math.isfinite(pt.timestamp)):
            return f"Non-finite value at prediction step {idx}: ({pt.x}, {pt.y}, t={pt.timestamp})"
        if pt.timestamp <= prev_t:
            return f"Non-increasing timestamp at prediction step {idx}: {pt.timestamp} <= {prev_t}"
        prev_t = float(pt.timestamp)
    return None


def _validate_stochastic_prediction(
    multi: MultiTrajectoryPrediction,
    *,
    expected_agent_id: str,
    current_timestamp: float,
    expected_horizon: int,
) -> Optional[str]:
    """Validate mean prediction AND all individual stochastic samples."""
    if not isinstance(multi, MultiTrajectoryPrediction):
        return f"Expected MultiTrajectoryPrediction, got {type(multi).__name__}"
    err = _validate_trajectory_prediction(
        multi.mean_prediction,
        expected_agent_id=expected_agent_id,
        current_timestamp=current_timestamp,
        expected_horizon=expected_horizon,
    )
    if err is not None:
        return f"mean_prediction invalid: {err}"
    if not multi.samples:
        return "MultiTrajectoryPrediction contains zero samples"
    for s_idx, sample in enumerate(multi.samples):
        s_err = _validate_trajectory_prediction(
            sample,
            expected_agent_id=expected_agent_id,
            current_timestamp=current_timestamp,
            expected_horizon=expected_horizon,
        )
        if s_err is not None:
            return f"sample[{s_idx}] invalid: {s_err}"
    return None


def _build_safe_multi_prediction(
    raw_multi: MultiTrajectoryPrediction,
    safe_mean: TrajectoryPrediction,
    safe_samples: Tuple[TrajectoryPrediction, ...],
    env_map: Any,
    ped_radius: float,
    anchor_xy: Tuple[float, float],
) -> MultiTrajectoryPrediction:
    """Construct a MultiTrajectoryPrediction for safety-corrected samples without mutating raw outputs."""
    k = len(safe_samples)
    # Sample diversity: mean pairwise L2 trajectory distance across distinct samples
    if k >= 2:
        pair_dists: List[float] = []
        for i in range(k):
            pts_i = safe_samples[i].predictions
            for j in range(i + 1, k):
                pts_j = safe_samples[j].predictions
                if pts_i and pts_j and len(pts_i) == len(pts_j):
                    d_mean = sum(
                        math.hypot(a.x - b.x, a.y - b.y) for a, b in zip(pts_i, pts_j)
                    ) / len(pts_i)
                    pair_dists.append(d_mean)
        diversity = (sum(pair_dists) / len(pair_dists)) if pair_dists else 0.0
    else:
        diversity = 0.0

    # Walkability & segment collision-free fractions on Phase 1 EnvironmentMap
    total_pts = 0
    walk_pts = 0
    total_segs = 0
    clean_segs = 0
    obstacles = getattr(env_map, "obstacles", ()) if env_map is not None else ()
    is_walkable_fn = getattr(env_map, "is_walkable", None) if env_map is not None else None

    for sample in safe_samples:
        prev = anchor_xy
        for pt in sample.predictions:
            curr = (float(pt.x), float(pt.y))
            total_pts += 1
            if callable(is_walkable_fn) and is_walkable_fn(curr[0], curr[1], radius=ped_radius):
                walk_pts += 1
            total_segs += 1
            hit = any(line_segment_intersects_box(prev, curr, obs.bounds) for obs in obstacles)
            if not hit:
                clean_segs += 1
            prev = curr

    point_walk = (walk_pts / total_pts) if total_pts > 0 else 1.0
    seg_clean = (clean_segs / total_segs) if total_segs > 0 else 1.0

    return MultiTrajectoryPrediction(
        agent_id=raw_multi.agent_id,
        source_step_index=raw_multi.source_step_index,
        source_timestamp=raw_multi.source_timestamp,
        samples=safe_samples,
        mean_prediction=safe_mean,
        sample_diversity=float(diversity),
        point_walkability=float(point_walk),
        segment_collision_free=float(seg_clean),
        walkable_validity=float(point_walk),
        is_trained_model=bool(raw_multi.is_trained_model),
        sample_count=len(safe_samples),
        social_summary=raw_multi.social_summary,
    )


class MIDSimulationBridge:
    """Isolated read-only bridge between Pavan's simulation snapshots and an existing MID predictor."""

    def __init__(
        self,
        config: Optional[MIDBridgeConfig] = None,
        *,
        building: Optional[Building] = None,
        predictor: Optional[Any] = None,
        checkpoint_info: Optional[MIDCheckpointInfo] = None,
        safety_adapter: Optional[TrajectorySafetyAdapter] = None,
    ) -> None:
        self.config = config if config is not None else MIDBridgeConfig()
        self._checkpoint_info: Optional[MIDCheckpointInfo] = checkpoint_info
        self._predictor: Optional[Any] = predictor
        self._init_error: Optional[str] = None
        self._injected_safety_adapter: Optional[TrajectorySafetyAdapter] = safety_adapter
        self._safety_layer: Optional[CollisionAvoidanceSafetyLayer] = None
        self._safety_adapter: Optional[TrajectorySafetyAdapter] = safety_adapter

        if self.config.enabled and self._predictor is None:
            if not self.config.checkpoint_path:
                raise ValueError(
                    "MIDBridgeConfig.checkpoint_path is required when enabled=True and no predictor is injected."
                )
            self._predictor, self._checkpoint_info = load_mid_predictor_from_checkpoint(
                self.config.checkpoint_path,
                device=self.config.device,
            )

        # Resolve effective model parameters from checkpoint/predictor without guessing
        self._effective_horizon: int = self._resolve_horizon()
        self._effective_prediction_interval: float = self._resolve_prediction_interval()
        self._effective_k_samples: int = self._resolve_k_samples()
        self._effective_min_history: int = self._resolve_min_history()

        # Reuse existing TrajectoryHistoryBuffer and SimulationTrajectoryAdapter
        self._buffer = TrajectoryHistoryBuffer(
            window_size=max(self.config.history_window, self._effective_min_history),
            min_history_required=self._effective_min_history,
        )
        self._adapter = SimulationTrajectoryAdapter(
            buffer=self._buffer,
            observation_interval=self.config.observation_interval,
            window_size=max(self.config.history_window, self._effective_min_history),
            min_history_required=self._effective_min_history,
            default_run_id=self.config.run_id,
        )

        # Cached Phase 1 converted layout
        self._building: Optional[Building] = building
        self._layout_cache_key: Optional[Tuple[Any, ...]] = None
        self._adapted_layout: Optional[AdaptedMIDLayout] = None
        self._layout_error: Optional[str] = None
        if building is not None:
            self._ensure_adapted_layout(building)

        if self.config.safety_enabled and self._safety_adapter is None:
            self._ensure_safety_adapter(building)

        self._latest_snapshot: Optional[TrajectorySnapshot] = None
        self._latest_tick_result: Optional[BridgeTickResult] = None
        self._latest_predictions: Dict[str, PedestrianMIDPredictionRecord] = {}
        self._tick_history: List[BridgeTickResult] = []
        self._call_counter: int = 0

    def _resolve_horizon(self) -> int:
        if self.config.horizon is not None:
            return int(self.config.horizon)
        if self._checkpoint_info is not None:
            return int(self._checkpoint_info.horizon)
        if self._predictor is not None:
            p_cfg = getattr(self._predictor, "config", None) or getattr(self._predictor, "core_config", None)
            if p_cfg is not None:
                if hasattr(p_cfg, "horizon"):
                    return int(p_cfg.horizon)
                if hasattr(p_cfg, "prediction_horizon"):
                    return int(p_cfg.prediction_horizon)
        return 12

    def _resolve_prediction_interval(self) -> float:
        if self.config.prediction_interval is not None:
            return float(self.config.prediction_interval)
        if self._checkpoint_info is not None:
            return float(self._checkpoint_info.prediction_interval)
        if self._predictor is not None:
            p_cfg = getattr(self._predictor, "config", None) or getattr(self._predictor, "core_config", None)
            if p_cfg is not None and hasattr(p_cfg, "prediction_interval"):
                return float(p_cfg.prediction_interval)
        return float(self.config.observation_interval)

    def _resolve_k_samples(self) -> int:
        if self.config.k_samples is not None:
            return int(self.config.k_samples)
        if self._checkpoint_info is not None:
            return int(self._checkpoint_info.k_samples)
        if self._predictor is not None:
            p_cfg = getattr(self._predictor, "config", None) or getattr(self._predictor, "core_config", None)
            if p_cfg is not None and hasattr(p_cfg, "k_samples"):
                return int(p_cfg.k_samples)
        return 20

    def _resolve_min_history(self) -> int:
        if self.config.min_history_required is not None:
            return int(self.config.min_history_required)
        if self._checkpoint_info is not None:
            return int(self._checkpoint_info.min_history_required)
        return 2

    @property
    def predictor(self) -> Optional[Any]:
        return self._predictor

    @property
    def checkpoint_info(self) -> Optional[MIDCheckpointInfo]:
        return self._checkpoint_info

    @property
    def adapted_layout(self) -> Optional[AdaptedMIDLayout]:
        return self._adapted_layout

    @property
    def trajectory_adapter(self) -> SimulationTrajectoryAdapter:
        return self._adapter

    @property
    def latest_snapshot(self) -> Optional[TrajectorySnapshot]:
        return self._latest_snapshot

    @property
    def latest_predictions(self) -> Mapping[str, PedestrianMIDPredictionRecord]:
        return MappingProxyType(dict(self._latest_predictions))

    @property
    def latest_tick_result(self) -> Optional[BridgeTickResult]:
        return self._latest_tick_result

    @property
    def tick_history(self) -> Tuple[BridgeTickResult, ...]:
        return tuple(self._tick_history)

    @property
    def effective_horizon(self) -> int:
        return self._effective_horizon

    @property
    def effective_prediction_interval(self) -> float:
        return self._effective_prediction_interval

    @property
    def effective_k_samples(self) -> int:
        return self._effective_k_samples

    @property
    def effective_min_history(self) -> int:
        return self._effective_min_history

    @property
    def safety_adapter(self) -> Optional[TrajectorySafetyAdapter]:
        return self._safety_adapter

    @property
    def safety_layer(self) -> Optional[CollisionAvoidanceSafetyLayer]:
        return self._safety_layer

    def _ensure_safety_adapter(self, building: Optional[Building]) -> TrajectorySafetyAdapter:
        """Return injected or lazily constructed CollisionAvoidanceSafetyLayer + TrajectorySafetyAdapter."""
        if self._injected_safety_adapter is not None:
            self._safety_adapter = self._injected_safety_adapter
            return self._safety_adapter

        target_b = building if building is not None else self._building
        if (
            self._safety_adapter is not None
            and (self._safety_layer is None or self._safety_layer.building is target_b)
        ):
            return self._safety_adapter

        self._safety_layer = (
            CollisionAvoidanceSafetyLayer(
                building=target_b,
                hard_margin_m=self.config.safety_config.hard_margin_m,
            )
            if target_b is not None
            else None
        )
        self._safety_adapter = TrajectorySafetyAdapter(
            safety_layer=self._safety_layer,
            config=self.config.safety_config,
        )
        return self._safety_adapter

    def _build_provenance(self, adapted_layout: Optional[AdaptedMIDLayout]) -> Mapping[str, Any]:
        return MappingProxyType(
            {
                "predictor_class": (
                    self._checkpoint_info.predictor_class
                    if self._checkpoint_info is not None
                    else type(self._predictor).__name__
                ),
                "checkpoint_path": (
                    self._checkpoint_info.checkpoint_path
                    if self._checkpoint_info is not None
                    else self.config.checkpoint_path
                ),
                "is_trained_model": (
                    bool(self._checkpoint_info.is_trained)
                    if self._checkpoint_info is not None
                    else getattr(self._predictor, "is_trained", None)
                ),
                "building_id": adapted_layout.building_id if adapted_layout is not None else None,
                "safety_enabled": bool(self.config.safety_enabled),
                "safety_layer_class": (
                    "TrajectorySafetyAdapter(CollisionAvoidanceSafetyLayer)"
                    if self.config.safety_enabled
                    else None
                ),
                "safety_environment_mode": (
                    self.config.safety_environment_mode if self.config.safety_enabled else None
                ),
                "raw_prediction_preserved": True,
            }
        )

    def reset(self, run_id: Optional[str] = None) -> None:
        """Reset trajectory history and cached prediction outputs for a new run."""
        self._adapter.reset(run_id=run_id)
        if self._safety_layer is not None:
            self._safety_layer.reset()
        self._latest_snapshot = None
        self._latest_tick_result = None
        self._latest_predictions = {}
        self._tick_history.clear()
        self._call_counter = 0

    def _ensure_adapted_layout(self, building: Optional[Building]) -> Tuple[Optional[AdaptedMIDLayout], Optional[str]]:
        """Lazily convert and cache Pavan Building using the Phase 1 mid_layout_adapter."""
        target = building if building is not None else self._building
        if target is None:
            return None, "No Building layout provided to MIDSimulationBridge."

        if not isinstance(target, Building):
            return None, f"Unsupported building type '{type(target).__name__}'; expected genevac.environment.models.Building."

        cache_key = (
            id(target),
            target.id,
            float(target.width),
            float(target.height),
            len(target.walls),
            len(target.obstacles),
            tuple((ex.id, bool(ex.is_open)) for ex in target.exits),
        )
        if cache_key == self._layout_cache_key and (self._adapted_layout is not None or self._layout_error is not None):
            return self._adapted_layout, self._layout_error

        self._building = target
        self._layout_cache_key = cache_key
        try:
            self._adapted_layout = convert_building_for_mid(
                target,
                include_walls=self.config.include_walls_in_env_map,
                resolution_m=self.config.raster_resolution_m,
                allow_closed_exits=False,
            )
            self._layout_error = None
        except (MidLayoutCompatibilityError, TypeError, ValueError) as exc:
            self._adapted_layout = None
            self._layout_error = str(exc)
        return self._adapted_layout, self._layout_error

    def process_snapshot(
        self,
        sim_snapshot: Any,
        *,
        building: Optional[Building] = None,
        registry: Optional[Any] = None,
        run_id: Optional[str] = None,
    ) -> BridgeTickResult:
        """Ingest one read-only Pavan SimulationObservationSnapshot and invoke MID safely.

        Never mutates ``sim_snapshot``, ``building``, or ``registry`` and never raises
        prediction exceptions into the caller's simulation loop.
        """
        snap_id = str(getattr(sim_snapshot, "snapshot_id", f"snap_{getattr(sim_snapshot, 'step_count', 0):06d}"))
        step_index = int(getattr(sim_snapshot, "step_count", getattr(sim_snapshot, "current_step", 0)))
        timestamp = float(getattr(sim_snapshot, "timestamp", 0.0))

        if not self.config.enabled or self._predictor is None:
            res = BridgeTickResult(
                snapshot_id=snap_id,
                step_index=step_index,
                timestamp=timestamp,
                enabled=False,
                is_duplicate_snapshot=False,
                adaptation_report=None,
                predictions=MappingProxyType({}),
                skipped_pedestrian_statuses=MappingProxyType({}),
                total_inference_latency_ms=0.0,
            )
            self._latest_predictions = {}
            self._latest_tick_result = res
            self._tick_history.append(res)
            return res

        # 1. Ingest snapshot through existing SimulationTrajectoryAdapter (read-only + dedup)
        try:
            adapt_report = self._adapter.adapt_snapshot(
                sim_snapshot,
                force=False,
                run_id=run_id,
            )
        except Exception as exc:
            res = BridgeTickResult(
                snapshot_id=snap_id,
                step_index=step_index,
                timestamp=timestamp,
                enabled=True,
                is_duplicate_snapshot=False,
                adaptation_report=None,
                predictions=MappingProxyType({}),
                error_message=f"Snapshot adaptation failed: {exc}",
            )
            self._latest_predictions = {}
            self._latest_tick_result = res
            self._tick_history.append(res)
            return res

        # Keep physics dt (seconds per step_index, required by TrajectorySnapshot invariant
        # step_diff * timestep == delta_timestamp) strictly distinct from observation_interval (0.4 s)
        snap_physics_dt = float(getattr(sim_snapshot, "dt", getattr(sim_snapshot, "timestep", 0.1)))
        snap_obs_interval = float(
            getattr(sim_snapshot, "observation_interval", self.config.observation_interval)
        )

        # Build read-only TrajectorySnapshot preserving exact step_index, timestamp, and physics dt
        traj_snapshot = self._buffer.get_snapshot(
            current_step=step_index,
            current_timestamp=timestamp,
            timestep=snap_physics_dt,
        )
        self._latest_snapshot = traj_snapshot

        # If duplicate snapshot or sub-cadence step, do NOT re-corrupt history or invoke off-cadence
        if adapt_report.is_duplicate or (
            adapt_report.accepted_observations == 0
            and adapt_report.total_candidates == 0
            and "Observation cadence interval not met." in adapt_report.rejection_reasons
        ):
            res = BridgeTickResult(
                snapshot_id=snap_id,
                step_index=step_index,
                timestamp=timestamp,
                enabled=True,
                is_duplicate_snapshot=bool(adapt_report.is_duplicate),
                adaptation_report=adapt_report,
                predictions=MappingProxyType(dict(self._latest_predictions)),
                skipped_pedestrian_statuses=MappingProxyType({}),
                total_inference_latency_ms=0.0,
            )
            self._latest_tick_result = res
            self._tick_history.append(res)
            return res

        # 2. Check timing compatibility between simulation observation_interval and MID prediction_interval
        timing_mismatch_msg: Optional[str] = None
        if self.config.enforce_timing_match and (
            abs(snap_obs_interval - self._effective_prediction_interval) > self.config.timing_tolerance_s
        ):
            timing_mismatch_msg = (
                f"Observation interval ({snap_obs_interval}s) does not match MID model "
                f"prediction_interval ({self._effective_prediction_interval}s) within tolerance "
                f"{self.config.timing_tolerance_s}s."
            )

        # 3. Convert building via Phase 1 mid_layout_adapter
        adapted_layout, layout_error = self._ensure_adapted_layout(building)

        # Optional read-only radius lookup from registry (if supplied)
        ped_radius_map: Dict[str, float] = {}
        if registry is not None:
            for ped_state in registry:
                ped_radius_map[str(ped_state.id)] = float(
                    getattr(ped_state, "radius", self.config.default_pedestrian_radius_m)
                )

        records: Dict[str, PedestrianMIDPredictionRecord] = {}
        skipped: Dict[str, str] = {}
        total_latency_ms = 0.0
        total_safety_latency_ms = 0.0
        safety_enabled = bool(self.config.safety_enabled)
        non_ok_safety_status = (
            SafetyCorrectionStatus.NOT_APPLICABLE if safety_enabled else SafetyCorrectionStatus.DISABLED
        )
        provenance = self._build_provenance(adapted_layout)

        is_stochastic = isinstance(self._predictor, StochasticTrajectoryPredictor) or callable(
            getattr(self._predictor, "predict_samples", None)
        )

        for ped_obs in getattr(sim_snapshot, "pedestrians", ()):
            pid = str(getattr(ped_obs, "pedestrian_id", getattr(ped_obs, "id", ""))).strip()
            if not pid:
                continue

            raw_status = getattr(ped_obs, "status", "active")
            status_val = str(getattr(raw_status, "value", raw_status)).strip().lower()
            if status_val != "active":
                skipped[pid] = status_val
                continue

            target_exit_id = getattr(ped_obs, "target_exit_id", None)
            if target_exit_id is not None:
                target_exit_id = str(target_exit_id).strip() or None

            hist = traj_snapshot.trajectories.get(pid, ())
            hist_len = len(hist)

            if timing_mismatch_msg is not None:
                records[pid] = PedestrianMIDPredictionRecord(
                    pedestrian_id=pid,
                    step_index=step_index,
                    observation_timestamp=timestamp,
                    target_exit_id=target_exit_id,
                    status=BridgePredictionStatus.TIMING_MISMATCH,
                    history_length=hist_len,
                    prediction_interval_s=self._effective_prediction_interval,
                    horizon=self._effective_horizon,
                    error_message=timing_mismatch_msg,
                    safety_enabled=safety_enabled,
                    safety_status=non_ok_safety_status,
                    prediction_provenance=provenance,
                )
                continue

            if hist_len < self._effective_min_history:
                records[pid] = PedestrianMIDPredictionRecord(
                    pedestrian_id=pid,
                    step_index=step_index,
                    observation_timestamp=timestamp,
                    target_exit_id=target_exit_id,
                    status=BridgePredictionStatus.INSUFFICIENT_HISTORY,
                    history_length=hist_len,
                    prediction_interval_s=self._effective_prediction_interval,
                    horizon=self._effective_horizon,
                    error_message=(
                        f"Requires >= {self._effective_min_history} observations for MID inference, "
                        f"currently has {hist_len}."
                    ),
                    safety_enabled=safety_enabled,
                    safety_status=non_ok_safety_status,
                    prediction_provenance=provenance,
                )
                continue

            if adapted_layout is None:
                records[pid] = PedestrianMIDPredictionRecord(
                    pedestrian_id=pid,
                    step_index=step_index,
                    observation_timestamp=timestamp,
                    target_exit_id=target_exit_id,
                    status=BridgePredictionStatus.INVALID_ENVIRONMENT,
                    history_length=hist_len,
                    prediction_interval_s=self._effective_prediction_interval,
                    horizon=self._effective_horizon,
                    error_message=layout_error or "Environment layout unavailable.",
                    safety_enabled=safety_enabled,
                    safety_status=non_ok_safety_status,
                    prediction_provenance=provenance,
                )
                continue

            if target_exit_id is None or target_exit_id not in adapted_layout.exit_ids:
                records[pid] = PedestrianMIDPredictionRecord(
                    pedestrian_id=pid,
                    step_index=step_index,
                    observation_timestamp=timestamp,
                    target_exit_id=target_exit_id,
                    status=BridgePredictionStatus.INVALID_TARGET_EXIT,
                    history_length=hist_len,
                    prediction_interval_s=self._effective_prediction_interval,
                    horizon=self._effective_horizon,
                    error_message=(
                        f"Pedestrian '{pid}' target_exit_id={target_exit_id!r} is missing or not in "
                        f"converted layout exits {list(adapted_layout.exit_ids)}."
                    ),
                    safety_enabled=safety_enabled,
                    safety_status=non_ok_safety_status,
                    prediction_provenance=provenance,
                )
                continue

            # Build existing PredictionContext with Phase 1 EnvironmentMap + SceneLayoutRaster
            ped_radius = ped_radius_map.get(pid, self.config.default_pedestrian_radius_m)
            try:
                context = PredictionContext(
                    environment=adapted_layout.environment_map,
                    target_exit_id=target_exit_id,
                    pedestrian_radius=ped_radius,
                    metadata={
                        "scene_layout": adapted_layout.layout_raster,
                        "building_id": adapted_layout.building_id,
                    },
                )
            except Exception as exc:
                records[pid] = PedestrianMIDPredictionRecord(
                    pedestrian_id=pid,
                    step_index=step_index,
                    observation_timestamp=timestamp,
                    target_exit_id=target_exit_id,
                    status=BridgePredictionStatus.INVALID_TARGET_EXIT,
                    history_length=hist_len,
                    prediction_interval_s=self._effective_prediction_interval,
                    horizon=self._effective_horizon,
                    error_message=f"PredictionContext construction failed: {exc}",
                    safety_enabled=safety_enabled,
                    safety_status=non_ok_safety_status,
                    prediction_provenance=provenance,
                )
                continue

            # Deterministic per-call seed derived from config.seed, step_index, and agent index
            self._call_counter += 1
            call_seed = int(self.config.seed) + step_index * 1009 + self._call_counter

            t0 = time.perf_counter()
            try:
                stoch_pred: Optional[MultiTrajectoryPrediction] = None
                if is_stochastic:
                    stoch_pred = invoke_stochastic_predictor(
                        self._predictor,
                        snapshot=traj_snapshot,
                        agent_id=pid,
                        k_samples=self._effective_k_samples,
                        horizon=self._effective_horizon,
                        prediction_interval=self._effective_prediction_interval,
                        context=context,
                        seed=call_seed,
                    )
                    mean_pred = stoch_pred.mean_prediction
                    val_err = _validate_stochastic_prediction(
                        stoch_pred,
                        expected_agent_id=pid,
                        current_timestamp=timestamp,
                        expected_horizon=self._effective_horizon,
                    )
                    sample_count = int(stoch_pred.sample_count)
                else:
                    mean_pred = invoke_predictor(
                        self._predictor,
                        snapshot=traj_snapshot,
                        agent_id=pid,
                        horizon=self._effective_horizon,
                        prediction_interval=self._effective_prediction_interval,
                        context=context,
                        seed=call_seed,
                    )
                    val_err = _validate_trajectory_prediction(
                        mean_pred,
                        expected_agent_id=pid,
                        current_timestamp=timestamp,
                        expected_horizon=self._effective_horizon,
                    )
                    sample_count = 1
                latency_ms = (time.perf_counter() - t0) * 1000.0
                total_latency_ms += latency_ms
            except Exception as exc:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                total_latency_ms += latency_ms
                records[pid] = PedestrianMIDPredictionRecord(
                    pedestrian_id=pid,
                    step_index=step_index,
                    observation_timestamp=timestamp,
                    target_exit_id=target_exit_id,
                    status=BridgePredictionStatus.PREDICTION_FAILED,
                    history_length=hist_len,
                    prediction_interval_s=self._effective_prediction_interval,
                    horizon=self._effective_horizon,
                    inference_latency_ms=latency_ms,
                    error_message=str(exc),
                    safety_enabled=safety_enabled,
                    safety_status=non_ok_safety_status,
                    prediction_provenance=provenance,
                )
                continue

            if val_err is not None:
                records[pid] = PedestrianMIDPredictionRecord(
                    pedestrian_id=pid,
                    step_index=step_index,
                    observation_timestamp=timestamp,
                    target_exit_id=target_exit_id,
                    status=BridgePredictionStatus.INVALID_PREDICTION,
                    history_length=hist_len,
                    prediction_interval_s=self._effective_prediction_interval,
                    horizon=self._effective_horizon,
                    inference_latency_ms=latency_ms,
                    error_message=val_err,
                    safety_enabled=safety_enabled,
                    safety_status=non_ok_safety_status,
                    prediction_provenance=provenance,
                )
                continue

            pred_coords = tuple((float(p.x), float(p.y)) for p in mean_pred.predictions)
            pred_ts = tuple(float(p.timestamp) for p in mean_pred.predictions)

            # Optional Phase 4 read-only safety post-processing (never overwrites raw predictions)
            safety_status = SafetyCorrectionStatus.DISABLED
            safe_mean_pred: Optional[TrajectoryPrediction] = None
            safe_coords: Tuple[Tuple[float, float], ...] = ()
            safe_stoch_pred: Optional[MultiTrajectoryPrediction] = None
            safety_res: Optional[SafeTrajectoryResult] = None
            sample_safety_res: Tuple[SafeTrajectoryResult, ...] = ()
            safety_latency_ms = 0.0
            safety_err_msg = ""

            if safety_enabled:
                t_safe = time.perf_counter()
                try:
                    safety_adapter = self._ensure_safety_adapter(building)
                    safety_env: Any = (
                        (building if building is not None else self._building)
                        if self.config.safety_environment_mode == "building"
                        else adapted_layout.environment_map
                    )
                    safety_ctx = PredictionContext(
                        environment=safety_env,
                        target_exit_id=target_exit_id,
                        pedestrian_radius=ped_radius,
                        metadata={
                            "scene_layout": adapted_layout.layout_raster,
                            "building_id": adapted_layout.building_id,
                            "safety_environment_mode": self.config.safety_environment_mode,
                        },
                    )
                    safety_res = safety_adapter.apply(mean_pred, traj_snapshot, context=safety_ctx)
                    if not safety_res.safety_evaluated:
                        safety_status = SafetyCorrectionStatus.UNSUPPORTED_ENVIRONMENT
                        safety_err_msg = safety_res.unsupported_reason or "Safety geometry unsupported."
                    else:
                        safe_val_err = _validate_trajectory_prediction(
                            safety_res.safe_prediction,
                            expected_agent_id=pid,
                            current_timestamp=timestamp,
                            expected_horizon=self._effective_horizon,
                        )
                        if safe_val_err is not None:
                            safety_status = SafetyCorrectionStatus.SAFETY_FAILED
                            safety_err_msg = f"Invalid safety-adjusted prediction: {safe_val_err}"
                        else:
                            safe_mean_pred = safety_res.safe_prediction
                            safe_coords = tuple((float(p.x), float(p.y)) for p in safe_mean_pred.predictions)

                            if self.config.safety_apply_to_samples and stoch_pred is not None:
                                sample_safety_res = safety_adapter.apply_to_samples(
                                    stoch_pred, traj_snapshot, context=safety_ctx
                                )
                                safe_samples: List[TrajectoryPrediction] = []
                                for s_idx, s_res in enumerate(sample_safety_res):
                                    s_err = _validate_trajectory_prediction(
                                        s_res.safe_prediction,
                                        expected_agent_id=pid,
                                        current_timestamp=timestamp,
                                        expected_horizon=self._effective_horizon,
                                    )
                                    if s_err is not None:
                                        raise ValueError(f"Invalid safety-adjusted sample[{s_idx}]: {s_err}")
                                    safe_samples.append(s_res.safe_prediction)
                                anchor_xy = (
                                    (float(hist[-1].x), float(hist[-1].y))
                                    if hist
                                    else (float(mean_pred.predictions[0].x), float(mean_pred.predictions[0].y))
                                )
                                safe_stoch_pred = _build_safe_multi_prediction(
                                    raw_multi=stoch_pred,
                                    safe_mean=safe_mean_pred,
                                    safe_samples=tuple(safe_samples),
                                    env_map=adapted_layout.environment_map,
                                    ped_radius=ped_radius,
                                    anchor_xy=anchor_xy,
                                )

                            if (safety_res.is_adjusted_safe is False) or (safety_res.unresolved_violations > 0):
                                safety_status = SafetyCorrectionStatus.INFEASIBLE
                                safety_err_msg = (
                                    f"Infeasible safety correction: {safety_res.unresolved_violations} "
                                    "unresolved violation(s) remain after safety search."
                                )
                            elif safety_res.interventions_applied > 0:
                                safety_status = SafetyCorrectionStatus.CORRECTED_SAFE
                            else:
                                safety_status = SafetyCorrectionStatus.UNCHANGED_SAFE
                except Exception as exc:
                    safety_status = SafetyCorrectionStatus.SAFETY_FAILED
                    safety_err_msg = f"Safety post-processing failed: {exc}"
                    safe_mean_pred = None
                    safe_coords = ()
                    safe_stoch_pred = None
                    safety_res = None
                    sample_safety_res = ()
                safety_latency_ms = (time.perf_counter() - t_safe) * 1000.0
                total_safety_latency_ms += safety_latency_ms

            records[pid] = PedestrianMIDPredictionRecord(
                pedestrian_id=pid,
                step_index=step_index,
                observation_timestamp=timestamp,
                target_exit_id=target_exit_id,
                status=BridgePredictionStatus.OK,
                history_length=hist_len,
                prediction_interval_s=self._effective_prediction_interval,
                horizon=self._effective_horizon,
                predicted_timestamps=pred_ts,
                predicted_coordinates=pred_coords,
                mean_prediction=mean_pred,
                stochastic_prediction=stoch_pred,
                sample_count=sample_count,
                inference_latency_ms=latency_ms,
                safety_enabled=safety_enabled,
                safety_status=safety_status,
                safe_mean_prediction=safe_mean_pred,
                safe_predicted_coordinates=safe_coords,
                safe_stochastic_prediction=safe_stoch_pred,
                safety_result=safety_res,
                sample_safety_results=sample_safety_res,
                safety_latency_ms=safety_latency_ms,
                safety_error_message=safety_err_msg,
                prediction_provenance=provenance,
            )

        res = BridgeTickResult(
            snapshot_id=snap_id,
            step_index=step_index,
            timestamp=timestamp,
            enabled=True,
            is_duplicate_snapshot=False,
            adaptation_report=adapt_report,
            predictions=MappingProxyType(records),
            skipped_pedestrian_statuses=MappingProxyType(skipped),
            total_inference_latency_ms=total_latency_ms,
            total_safety_latency_ms=total_safety_latency_ms,
            safety_enabled=safety_enabled,
        )
        self._latest_predictions = records
        self._latest_tick_result = res
        self._tick_history.append(res)
        return res

    def on_snapshot(
        self,
        sim_snapshot: Any,
        *,
        building: Optional[Building] = None,
        registry: Optional[Any] = None,
    ) -> Mapping[str, PedestrianMIDPredictionRecord]:
        """SimulationEngine ``prediction_service`` hook (read-only, non-throwing)."""
        tick_res = self.process_snapshot(
            sim_snapshot,
            building=building,
            registry=registry,
        )
        return tick_res.predictions


__all__ = [
    "BridgePredictionStatus",
    "BridgeTickResult",
    "DEFAULT_MID_CHECKPOINT_PATH",
    "MIDBridgeConfig",
    "MIDCheckpointInfo",
    "MIDSimulationBridge",
    "PedestrianMIDPredictionRecord",
    "SafetyCorrectionStatus",
    "inspect_mid_checkpoint",
    "load_mid_predictor_from_checkpoint",
]
