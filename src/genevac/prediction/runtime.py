"""Runtime prediction & safety service for SimulationEngine integration (Phase 5 Part D).

Keeps prediction and simulation responsibilities cleanly separated:
- Consumes read-only ``SimulationObservationSnapshot``s emitted by ``SimulationEngine``.
- Never mutates pedestrian state, building state, or the simulation clock.
- Never accesses future states; uses only historical observations up to ``snapshot.timestamp``.
- Resolves current building geometry through ``PredictionContext`` and applies
  ``TrajectorySafetyAdapter`` while preserving both raw and safety-adjusted predictions.
- Handles disabled prediction, missing history, missing geometry, and predictor
  exceptions safely without crashing the simulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional

from genevac.prediction.adapter import SimulationTrajectoryAdapter
from genevac.prediction.baseline import ConstantVelocityPredictor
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
from genevac.prediction.mid import MultiTrajectoryPrediction
from genevac.prediction.safety import (
    SafeTrajectoryResult,
    SafetyConfig,
    TrajectorySafetyAdapter,
)


def resolve_execution_device(requested_device: str = "auto") -> str:
    """Resolve CPU/GPU execution device with graceful CPU fallback."""
    req = str(requested_device or "auto").strip().lower()
    if req == "cpu":
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            if req in ("auto", "cuda", "gpu"):
                return "cuda"
            if req.startswith("cuda:"):
                return req
    except Exception:
        pass
    return "cpu"


@dataclass(frozen=True)
class PredictionRuntimeConfig:
    """Runtime configuration for SimulationEngine prediction & safety integration."""

    enabled: bool = False
    model_name: str = "constant_velocity"
    checkpoint_path: Optional[str] = None
    checkpoint_epoch: Optional[int] = None
    upstream_repo_path: Optional[str] = None
    horizon: int = 12
    prediction_interval: float = 0.4
    k_samples: int = 20
    safety_enabled: bool = True
    safety_config: SafetyConfig = field(default_factory=SafetyConfig)
    device: str = "auto"
    seed: int = 42
    history_window: int = 20
    min_history_required: int = 2


@dataclass(frozen=True)
class AgentPredictionRecord:
    """Immutable per-agent prediction + safety output for a single simulation tick."""

    agent_id: str
    step_index: int
    timestamp: float
    raw_prediction: Optional[TrajectoryPrediction] = None
    safe_prediction: Optional[TrajectoryPrediction] = None
    stochastic_prediction: Optional[MultiTrajectoryPrediction] = None
    safety_result: Optional[SafeTrajectoryResult] = None
    status: str = "OK"  # "OK", "INSUFFICIENT_HISTORY", "FAILED", "DISABLED"
    error_message: str = ""


def _build_predictor_from_config(config: PredictionRuntimeConfig, resolved_device: str) -> Any:
    """Instantiate the configured predictor model."""
    name = config.model_name.strip().lower()
    if name in ("constant_velocity", "cv"):
        return ConstantVelocityPredictor()
    if name in ("social_lstm", "social-lstm"):
        from genevac.prediction.social_lstm import SocialLSTMPredictor

        if config.checkpoint_path:
            return SocialLSTMPredictor.load_checkpoint(config.checkpoint_path, device=resolved_device)
        return SocialLSTMPredictor(seed=config.seed)
    if name in ("mid", "mid_core"):
        from genevac.prediction.mid_core import MIDCoreConfig, MIDPredictor

        if config.checkpoint_path:
            return MIDPredictor.load_checkpoint(config.checkpoint_path, device=resolved_device)
        return MIDPredictor(config=MIDCoreConfig(device=resolved_device), seed=config.seed)
    if name in ("mid_layout", "layout_mid"):
        from genevac.prediction.mid_layout import LayoutConditionedMIDPredictor

        if config.checkpoint_path:
            return LayoutConditionedMIDPredictor.load_checkpoint(config.checkpoint_path, device=resolved_device)
        return LayoutConditionedMIDPredictor(seed=config.seed)
    if name in ("trajectron", "trajectron++", "trajectron_pp"):
        from genevac.prediction.trajectron_adapter import (
            TrajectronAdapterConfig,
            TrajectronPredictor,
        )

        if not config.checkpoint_path:
            raise ValueError(
                "Trajectron++ runtime requires checkpoint_path pointing to a ModelRegistrar checkpoint directory."
            )
        if config.checkpoint_epoch is None:
            raise ValueError(
                "Trajectron++ runtime requires checkpoint_epoch (e.g. checkpoint_epoch=5) to load model_registrar-<epoch>.pt."
            )
        tr_cfg = TrajectronAdapterConfig(
            upstream_repo_path=config.upstream_repo_path,
            checkpoint_dir=config.checkpoint_path,
            checkpoint_epoch=int(config.checkpoint_epoch),
            prediction_horizon=int(config.horizon),
            prediction_interval=float(config.prediction_interval),
            device=resolved_device,
        )
        return TrajectronPredictor.load_checkpoint(
            checkpoint_dir=config.checkpoint_path,
            epoch=int(config.checkpoint_epoch),
            upstream_repo_path=config.upstream_repo_path,
            config=tr_cfg,
        )
    raise ValueError(f"Unsupported prediction runtime model_name: {config.model_name!r}")


class SimulationPredictionService:
    """Read-only runtime bridge connecting SimulationEngine snapshots to predictors and safety."""

    def __init__(
        self,
        config: PredictionRuntimeConfig,
        *,
        predictor: Optional[Any] = None,
        safety_adapter: Optional[TrajectorySafetyAdapter] = None,
    ) -> None:
        from genevac.prediction import TrajectoryHistoryBuffer

        self.config = config
        self.resolved_device = resolve_execution_device(config.device)
        self.predictor = (
            predictor
            if predictor is not None
            else (_build_predictor_from_config(config, self.resolved_device) if config.enabled else None)
        )
        self.safety_adapter = (
            safety_adapter
            if safety_adapter is not None
            else TrajectorySafetyAdapter(config=config.safety_config)
        )
        self._buffer = TrajectoryHistoryBuffer(
            window_size=config.history_window,
            min_history_required=config.min_history_required,
        )
        self._adapter = SimulationTrajectoryAdapter(buffer=self._buffer)
        self._latest_snapshot: Optional[TrajectorySnapshot] = None
        self._latest_predictions: Dict[str, AgentPredictionRecord] = {}

    @property
    def latest_snapshot(self) -> Optional[TrajectorySnapshot]:
        return self._latest_snapshot

    @property
    def latest_predictions(self) -> Mapping[str, AgentPredictionRecord]:
        return dict(self._latest_predictions)

    def on_snapshot(
        self,
        sim_snapshot: Any,
        *,
        building: Optional[Any] = None,
        registry: Optional[Any] = None,
    ) -> Mapping[str, AgentPredictionRecord]:
        """Ingest a read-only SimulationObservationSnapshot and compute safe predictions."""
        if not self.config.enabled or self.predictor is None:
            self._latest_predictions = {}
            return {}

        # 1. Ingest strictly historical observations from the running simulation
        self._adapter.adapt_snapshot(sim_snapshot)
        traj_snapshot = self._buffer.get_snapshot(
            current_step=int(sim_snapshot.step_count),
            current_timestamp=float(sim_snapshot.timestamp),
            timestep=float(getattr(sim_snapshot, "dt", 0.1)),
        )
        self._latest_snapshot = traj_snapshot

        # Lookup per-pedestrian metadata (read-only) for PredictionContext
        ped_lookup: Dict[str, Any] = {}
        if registry is not None:
            for ped in registry:
                ped_lookup[str(ped.id)] = ped

        records: Dict[str, AgentPredictionRecord] = {}
        is_stochastic = isinstance(self.predictor, StochasticTrajectoryPredictor) or callable(
            getattr(self.predictor, "predict_samples", None)
        )

        for ped_snap in getattr(sim_snapshot, "pedestrians", ()):
            aid = str(getattr(ped_snap, "pedestrian_id", getattr(ped_snap, "id", "")))
            status_val = str(getattr(ped_snap, "status", "active")).lower()
            if "evacuated" in status_val:
                continue

            hist = traj_snapshot.trajectories.get(aid, ())
            if len(hist) < self.config.min_history_required:
                records[aid] = AgentPredictionRecord(
                    agent_id=aid,
                    step_index=int(sim_snapshot.step_count),
                    timestamp=float(sim_snapshot.timestamp),
                    status="INSUFFICIENT_HISTORY",
                    error_message=f"Requires >= {self.config.min_history_required} observations, has {len(hist)}.",
                )
                continue

            ped_obj = ped_lookup.get(aid)
            target_exit_id = getattr(ped_obj, "target_exit_id", None) if ped_obj is not None else None
            radius = float(getattr(ped_obj, "radius", self.config.safety_config.default_radius_m)) if ped_obj is not None else self.config.safety_config.default_radius_m

            ctx_exit_id = None
            if building is not None and target_exit_id is not None:
                ex_ids = {str(getattr(ex, "id", "")) for ex in getattr(building, "exits", ())}
                if str(target_exit_id) in ex_ids:
                    ctx_exit_id = str(target_exit_id)

            context = PredictionContext(
                environment=building,
                target_exit_id=ctx_exit_id,
                pedestrian_radius=radius,
            )

            try:
                stoch_pred: Optional[MultiTrajectoryPrediction] = None
                if is_stochastic:
                    stoch_pred = invoke_stochastic_predictor(
                        self.predictor,
                        snapshot=traj_snapshot,
                        agent_id=aid,
                        k_samples=self.config.k_samples,
                        horizon=self.config.horizon,
                        prediction_interval=self.config.prediction_interval,
                        context=context,
                        seed=self.config.seed,
                    )
                    raw_pred = stoch_pred.mean_prediction
                else:
                    raw_pred = invoke_predictor(
                        self.predictor,
                        snapshot=traj_snapshot,
                        agent_id=aid,
                        horizon=self.config.horizon,
                        prediction_interval=self.config.prediction_interval,
                        context=context,
                    )

                if self.config.safety_enabled:
                    safety_res = self.safety_adapter.apply(raw_pred, traj_snapshot, context=context)
                    safe_pred = safety_res.safe_prediction
                else:
                    safety_res = None
                    safe_pred = raw_pred

                records[aid] = AgentPredictionRecord(
                    agent_id=aid,
                    step_index=int(sim_snapshot.step_count),
                    timestamp=float(sim_snapshot.timestamp),
                    raw_prediction=raw_pred,
                    safe_prediction=safe_pred,
                    stochastic_prediction=stoch_pred,
                    safety_result=safety_res,
                    status="OK",
                )
            except Exception as exc:
                records[aid] = AgentPredictionRecord(
                    agent_id=aid,
                    step_index=int(sim_snapshot.step_count),
                    timestamp=float(sim_snapshot.timestamp),
                    status="FAILED",
                    error_message=str(exc),
                )

        self._latest_predictions = records
        return records


__all__ = [
    "AgentPredictionRecord",
    "PredictionRuntimeConfig",
    "SimulationPredictionService",
    "resolve_execution_device",
]
