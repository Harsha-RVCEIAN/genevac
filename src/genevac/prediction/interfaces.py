"""Shared prediction protocols, optional prediction context, and model taxonomy.

Establishes a lightweight, backward-compatible architecture for GenEvac-Sentinel
Module B so deterministic predictors (Constant Velocity, Social-LSTM),
stochastic predictors (MID, Trajectron++, optional Social-GAN), simulation-level
baselines (SFM), and trajectory safety post-processing layers interoperate cleanly
without altering existing immutable data contracts.

Coordinate and timing conventions (inherited from ``data_contract.py``):
- Spatial units: metres, top-left origin (0, 0), +X right, +Y down.
- Temporal units: seconds; all predicted timestamps strictly exceed
  ``snapshot.current_timestamp``.
- Predictions are strictly read-only with respect to simulation state and
  historical buffers.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Dict, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

from genevac.prediction.data_contract import (
    TrajectoryPrediction,
    TrajectorySnapshot,
    TrajectoryValidationError,
)


_FORBIDDEN_CONTEXT_KEYS = frozenset(
    {
        "future",
        "future_positions",
        "future_timestamps",
        "future_observations",
        "ground_truth",
        "ground_truth_future",
    }
)


def _extract_exit_ids(environment: Any) -> Tuple[str, ...]:
    """Return exit IDs exposed by an EnvironmentMap or Building."""
    exits = getattr(environment, "exits", None)
    if not exits:
        return ()
    return tuple(str(getattr(ex, "id", "")) for ex in exits)


@dataclass(frozen=True)
class PredictionContext:
    """Optional read-only environmental/goal context for contextual predictors.

    Kept deliberately separate from ``EvaluationSample`` and
    ``TrajectorySnapshot`` so those immutable public contracts remain unchanged.

    Invariants:
    - Never contains future observations or future-derived labels.
    - If ``target_exit_id`` is provided, ``environment`` must be present and
      contain an exit with that exact ID; silent substitution is prohibited.
    """

    environment: Any = None
    target_exit_id: Optional[str] = None
    pedestrian_radius: float = 0.3
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            type(self.pedestrian_radius) not in (float, int)
            or isinstance(self.pedestrian_radius, bool)
            or not math.isfinite(self.pedestrian_radius)
            or self.pedestrian_radius <= 0.0
        ):
            raise TrajectoryValidationError(
                f"pedestrian_radius must be a finite positive number, got {self.pedestrian_radius!r}",
                field="pedestrian_radius",
            )

        if not isinstance(self.metadata, Mapping):
            raise ValueError(f"metadata must be a mapping, got {type(self.metadata).__name__}")
        frozen_meta: Dict[str, Any] = {}
        for key, value in self.metadata.items():
            key_str = str(key)
            if key_str.lower() in _FORBIDDEN_CONTEXT_KEYS:
                raise ValueError(
                    f"Future-derived key '{key_str}' is prohibited in PredictionContext."
                )
            frozen_meta[key_str] = value
        object.__setattr__(self, "metadata", MappingProxyType(frozen_meta))

        if self.target_exit_id is not None:
            if not isinstance(self.target_exit_id, str) or not self.target_exit_id.strip():
                raise TrajectoryValidationError(
                    f"target_exit_id must be a non-empty string, got {self.target_exit_id!r}",
                    field="target_exit_id",
                )
            if self.environment is None:
                raise TrajectoryValidationError(
                    f"target_exit_id '{self.target_exit_id}' cannot be resolved when environment is None.",
                    field="target_exit_id",
                )
            exit_ids = _extract_exit_ids(self.environment)
            if self.target_exit_id not in exit_ids:
                raise TrajectoryValidationError(
                    f"Invalid target_exit_id '{self.target_exit_id}': not found in environment exits {list(exit_ids)}.",
                    field="target_exit_id",
                )


@runtime_checkable
class PredictionContextResolver(Protocol):
    """Resolves optional PredictionContext for a given evaluation sample."""

    def resolve(self, sample: Any) -> Optional[PredictionContext]:
        """Return a PredictionContext for ``sample`` or None if context-free."""
        ...


class StaticContextResolver:
    """Simple resolver mapping samples to a shared or per-agent PredictionContext."""

    def __init__(
        self,
        default_context: Optional[PredictionContext] = None,
        per_agent_contexts: Optional[Mapping[str, PredictionContext]] = None,
        resolver_fn: Optional[Callable[[Any], Optional[PredictionContext]]] = None,
    ) -> None:
        self.default_context = default_context
        self.per_agent_contexts: Dict[str, PredictionContext] = (
            dict(per_agent_contexts) if per_agent_contexts is not None else {}
        )
        self.resolver_fn = resolver_fn

    def resolve(self, sample: Any) -> Optional[PredictionContext]:
        if self.resolver_fn is not None:
            return self.resolver_fn(sample)
        agent_id = getattr(sample, "agent_id", None)
        if agent_id is not None and agent_id in self.per_agent_contexts:
            return self.per_agent_contexts[agent_id]
        return self.default_context


# ---------------------------------------------------------------------------
# Shared Model Protocols (Clean Taxonomy for Phase 2–4)
# ---------------------------------------------------------------------------


@runtime_checkable
class TrajectoryPredictor(Protocol):
    """Common deterministic trajectory forecasting protocol.

    Satisfied by ConstantVelocityPredictor, future Social-LSTM, and any
    stochastic predictor that also exposes a single-trajectory ``predict()``
    interface (such as EvacuationMIDPredictor).
    """

    def predict(
        self,
        snapshot: TrajectorySnapshot,
        agent_id: str,
        horizon: int = 12,
        prediction_interval: Optional[float] = None,
    ) -> TrajectoryPrediction:
        """Predict a single future trajectory of length ``horizon``."""
        ...


@runtime_checkable
class StochasticTrajectoryPredictor(Protocol):
    """Common stochastic / multimodal trajectory forecasting protocol.

    Satisfied by EvacuationMIDPredictor and future Trajectron++ / Social-GAN
    implementations. Deterministic models (e.g. ConstantVelocityPredictor,
    standard Social-LSTM) do NOT need to implement this protocol.
    """

    def predict_samples(
        self,
        snapshot: TrajectorySnapshot,
        agent_id: str,
        k_samples: Optional[int] = None,
        horizon: Optional[int] = None,
        prediction_interval: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Any:
        """Generate K stochastic trajectory predictions (MultiTrajectoryPrediction)."""
        ...


@runtime_checkable
class SimulationEvacuationBaseline(Protocol):
    """Separate protocol for simulation-level evacuation baselines (e.g. SFM).

    Simulation baselines advance full multi-agent physical state rather than
    forecasting an isolated trajectory from a static snapshot.
    """

    def step(self) -> Any:
        """Advance the simulation baseline by one timestep."""
        ...

    def is_finished(self) -> bool:
        """Return True when the evacuation run has terminated."""
        ...


@runtime_checkable
class TrajectorySafetyWrapper(Protocol):
    """Protocol for prediction-level safety post-processing layers."""

    def apply(
        self,
        prediction: TrajectoryPrediction,
        snapshot: TrajectorySnapshot,
        context: Optional[PredictionContext] = None,
    ) -> Any:
        """Validate and optionally adjust a complete predicted trajectory."""
        ...


# ---------------------------------------------------------------------------
# Signature-Aware Invocation Helpers (No Special-Casing in Evaluators)
# ---------------------------------------------------------------------------


def _accepted_kwargs(fn: Callable[..., Any]) -> Tuple[frozenset[str], bool]:
    """Return (explicit_param_names, accepts_var_kwargs) for ``fn``."""
    sig = inspect.signature(fn)
    names = set()
    has_varkw = False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            has_varkw = True
        elif param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            names.add(param.name)
    return frozenset(names), has_varkw


def invoke_predictor(
    predictor: Any,
    *,
    snapshot: TrajectorySnapshot,
    agent_id: str,
    horizon: int,
    prediction_interval: float,
    context: Optional[PredictionContext] = None,
    seed: Optional[int] = None,
) -> TrajectoryPrediction:
    """Invoke any TrajectoryPredictor cleanly, passing optional context only if supported."""
    params, has_varkw = _accepted_kwargs(predictor.predict)
    kwargs: Dict[str, Any] = {
        "snapshot": snapshot,
        "agent_id": agent_id,
        "horizon": horizon,
        "prediction_interval": prediction_interval,
    }
    if context is not None:
        if "context" in params or has_varkw:
            kwargs["context"] = context
        else:
            if "environment" in params:
                kwargs["environment"] = context.environment
            if "target_exit_id" in params:
                kwargs["target_exit_id"] = context.target_exit_id
    if seed is not None and ("seed" in params or has_varkw):
        kwargs["seed"] = seed

    return predictor.predict(**kwargs)


def invoke_stochastic_predictor(
    predictor: Any,
    *,
    snapshot: TrajectorySnapshot,
    agent_id: str,
    k_samples: int,
    horizon: int,
    prediction_interval: float,
    context: Optional[PredictionContext] = None,
    seed: Optional[int] = None,
) -> Any:
    """Invoke any StochasticTrajectoryPredictor cleanly, passing optional context if supported."""
    if not hasattr(predictor, "predict_samples") or not callable(predictor.predict_samples):
        raise TypeError(
            f"Predictor {type(predictor).__name__} does not implement predict_samples()."
        )
    params, has_varkw = _accepted_kwargs(predictor.predict_samples)
    kwargs: Dict[str, Any] = {
        "snapshot": snapshot,
        "agent_id": agent_id,
    }
    if "k_samples" in params or has_varkw:
        kwargs["k_samples"] = k_samples
    if "horizon" in params or has_varkw:
        kwargs["horizon"] = horizon
    if "prediction_interval" in params or has_varkw:
        kwargs["prediction_interval"] = prediction_interval
    if seed is not None and ("seed" in params or has_varkw):
        kwargs["seed"] = seed
    if context is not None:
        if "context" in params or has_varkw:
            kwargs["context"] = context
        else:
            if "environment" in params:
                kwargs["environment"] = context.environment
            if "target_exit_id" in params:
                kwargs["target_exit_id"] = context.target_exit_id

    return predictor.predict_samples(**kwargs)


__all__ = [
    "PredictionContext",
    "PredictionContextResolver",
    "StaticContextResolver",
    "TrajectoryPredictor",
    "StochasticTrajectoryPredictor",
    "SimulationEvacuationBaseline",
    "TrajectorySafetyWrapper",
    "invoke_predictor",
    "invoke_stochastic_predictor",
]
