"""Prediction evaluation subsystem for GenEvac-Sentinel.

Provides:
- EvaluationSample: Clean container for historical input vs. future ground-truth.
- SampleGenerator: Sliding-window evaluation sample generator ensuring zero future leakage.
- PredictionEvaluator: Core evaluator computing ADE, FDE, horizon-wise errors,
  per-agent metrics, and aggregate mean/median statistics.
- Dataset & Simulation adapters to feed trajectories into evaluation.
"""

from __future__ import annotations

from bisect import bisect_right
import csv
import json
import math
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Sequence

from genevac.metrics import calculate_ade, calculate_fde, calculate_prediction_coverage
from genevac.prediction.baseline import ConstantVelocityPredictor
from genevac.prediction.data_contract import (
    TrajectoryObservation,
    TrajectoryPrediction,
    TrajectorySnapshot,
)
from genevac.prediction.interfaces import (
    PredictionContext,
    PredictionContextResolver,
    TrajectorySafetyWrapper,
    invoke_predictor,
    invoke_stochastic_predictor,
)


def _sanitize_for_json(value: Any) -> Any:
    """Recursively convert non-finite floats (NaN/Inf) to None for strict standard JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_for_json(v) for v in value]
    if isinstance(value, tuple):
        return [_sanitize_for_json(v) for v in value]
    return value


@dataclass(frozen=True)
class EvaluationSample:
    """A single evaluation window for a specific pedestrian.

    Strict Data Isolation Invariant:
    - ``history`` contains only observations strictly on or before ``reference_timestamp``.
    - ``neighbor_trajectories`` contains optional nearby/other agent observations strictly on or before ``reference_timestamp``.
    - ``ground_truth_future`` contains only observations strictly after ``reference_timestamp``.
    The prediction model must ONLY receive ``history`` and historical neighbor observations via a snapshot.
    """
    agent_id: str
    reference_step: int
    reference_timestamp: float
    history: tuple[TrajectoryObservation, ...]
    ground_truth_future: tuple[TrajectoryObservation, ...]
    cohort: str = "active"
    neighbor_trajectories: tuple[tuple[str, tuple[TrajectoryObservation, ...]], ...] = ()

    def __post_init__(self) -> None:
        if not self.history:
            raise ValueError(f"EvaluationSample for agent '{self.agent_id}' has empty history.")
        # Ensure strict temporal separation
        for obs in self.history:
            if obs.timestamp > self.reference_timestamp + 1e-9:
                raise ValueError(
                    f"Data leakage detected! History observation timestamp {obs.timestamp} "
                    f"is after reference timestamp {self.reference_timestamp}."
                )
        for nbr_id, nbr_seq in self.neighbor_trajectories:
            for obs in nbr_seq:
                if obs.timestamp > self.reference_timestamp + 1e-9:
                    raise ValueError(
                        f"Data leakage detected in neighbor '{nbr_id}'! Timestamp {obs.timestamp} "
                        f"is after reference timestamp {self.reference_timestamp}."
                    )
        for obs in self.ground_truth_future:
            if obs.timestamp <= self.reference_timestamp:
                raise ValueError(
                    f"Ground truth observation timestamp {obs.timestamp} "
                    f"is not strictly after reference timestamp {self.reference_timestamp}."
                )

    def to_snapshot(self, timestep: float = 0.1) -> TrajectorySnapshot:
        """Construct an immutable TrajectorySnapshot containing ONLY historical observations."""
        trajectories: dict[str, tuple[TrajectoryObservation, ...]] = {
            self.agent_id: self.history
        }
        for nbr_id, nbr_seq in self.neighbor_trajectories:
            if nbr_id != self.agent_id and nbr_seq:
                trajectories[nbr_id] = nbr_seq
        return TrajectorySnapshot(
            current_step=self.reference_step,
            current_timestamp=self.reference_timestamp,
            timestep=timestep,
            trajectories=MappingProxyType(trajectories),
        )


@dataclass
class TrajectoryEvaluationResult:
    """Evaluation result for a single sample."""
    sample_id: str
    agent_id: str
    cohort: str
    reference_timestamp: float
    history_length: int
    ground_truth_length: int
    predicted_length: int
    matched_points: int
    ade: float
    fde: float
    horizon_errors: list[float]
    status: str = "SUCCESS"  # 'SUCCESS', 'PARTIAL', 'FAILED'
    error_message: str = ""


@dataclass
class AggregateEvaluationReport:
    """Summary metrics across all evaluated trajectory samples."""
    total_samples: int
    evaluated_samples: int
    skipped_samples: int
    successful_samples: int
    partial_samples: int
    failed_samples: int
    mean_ade: float
    median_ade: float
    mean_fde: float
    median_fde: float
    horizon_mean_errors: list[float]
    cohort_metrics: dict[str, dict[str, float]]
    results: list[TrajectoryEvaluationResult] = field(default_factory=list)
    weighted_mean_ade: float = float("nan")
    prediction_coverage: float = float("nan")

    def to_dict(self) -> dict[str, Any]:
        """Convert report to dictionary (excluding verbose individual results by default or including them)."""
        res_list = [asdict(r) for r in self.results]
        return {
            "total_samples": self.total_samples,
            "evaluated_samples": self.evaluated_samples,
            "skipped_samples": self.skipped_samples,
            "successful_samples": self.successful_samples,
            "partial_samples": self.partial_samples,
            "failed_samples": self.failed_samples,
            "mean_ade": self.mean_ade,
            "weighted_mean_ade": self.weighted_mean_ade,
            "median_ade": self.median_ade,
            "mean_fde": self.mean_fde,
            "median_fde": self.median_fde,
            "prediction_coverage": self.prediction_coverage,
            "horizon_mean_errors": self.horizon_mean_errors,
            "cohort_metrics": self.cohort_metrics,
            "results": res_list,
        }

    def save_json(self, path: str | Path) -> None:
        """Save aggregate report to a strict standard JSON file (non-finite floats -> null)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(_sanitize_for_json(self.to_dict()), f, indent=2, allow_nan=False)

    def save_csv(self, path: str | Path) -> None:
        """Save per-trajectory evaluation results to a CSV file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "sample_id",
                "agent_id",
                "cohort",
                "reference_timestamp",
                "history_length",
                "ground_truth_length",
                "predicted_length",
                "matched_points",
                "ade",
                "fde",
                "status",
                "error_message",
            ])
            for r in self.results:
                writer.writerow([
                    r.sample_id,
                    r.agent_id,
                    r.cohort,
                    f"{r.reference_timestamp:.4f}",
                    r.history_length,
                    r.ground_truth_length,
                    r.predicted_length,
                    r.matched_points,
                    f"{r.ade:.6f}" if math.isfinite(r.ade) else "nan",
                    f"{r.fde:.6f}" if math.isfinite(r.fde) else "nan",
                    r.status,
                    r.error_message,
                ])


class SampleGenerator:
    """Generates sliding-window evaluation samples from trajectory sequences.

    Ensures zero future-data leakage: historical observations are partitioned
    strictly from ground truth future positions.
    """

    def __init__(
        self,
        history_length: int = 8,
        prediction_horizon: int = 12,
        stride: int = 1,
        allow_partial_future: bool = False,
        min_future_points: int = 1,
    ) -> None:
        """Initialize SampleGenerator.

        Args:
            history_length: Number of past observations required for predictor input.
            prediction_horizon: Desired number of future observations for scoring.
            stride: Step stride between sliding windows.
            allow_partial_future: If True, evaluates trajectories that end early (e.g. evacuation).
            min_future_points: Minimum future ground-truth points needed if allow_partial_future is True.
        """
        if history_length < 2:
            raise ValueError(f"history_length must be >= 2, got {history_length}")
        if prediction_horizon < 1:
            raise ValueError(f"prediction_horizon must be >= 1, got {prediction_horizon}")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")

        self.history_length = history_length
        self.prediction_horizon = prediction_horizon
        self.stride = stride
        self.allow_partial_future = allow_partial_future
        self.min_future_points = min_future_points

    def generate_samples(
        self,
        trajectories: dict[str, Sequence[TrajectoryObservation]],
        cohort_map: dict[str, str] | None = None,
        include_neighbors: bool = True,
    ) -> list[EvaluationSample]:
        """Generate evaluation samples across all agents in the provided trajectories.

        Args:
            trajectories: Mapping of agent_id -> chronological Sequence[TrajectoryObservation].
            cohort_map: Optional mapping of agent_id -> cohort name (e.g. 'active', 'blocked').
            include_neighbors: When True, includes historical (<= ref_timestamp) observations
                for co-present pedestrians to support social conditioning without future leakage.

        Returns:
            List of EvaluationSample instances.
        """
        samples: list[EvaluationSample] = []
        cohort_map = cohort_map or {}
        ts_index_cache: dict[str, list[float]] = {}
        for aid, seq in trajectories.items():
            ts_list = [float(o.timestamp) for o in seq]
            for i in range(1, len(ts_list)):
                if ts_list[i] <= ts_list[i - 1]:
                    raise ValueError(
                        f"Non-chronological or duplicate timestamps for agent '{aid}': "
                        f"{ts_list[i]} <= {ts_list[i - 1]} at index {i}."
                    )
            ts_index_cache[aid] = ts_list

        for agent_id, obs_seq in trajectories.items():
            if len(obs_seq) < self.history_length + 1:
                continue

            cohort = cohort_map.get(agent_id, "active")
            if cohort == "inactive":
                continue

            n_obs = len(obs_seq)
            # Sliding window over the observation sequence
            for start_idx in range(0, n_obs - self.history_length, self.stride):
                hist_end = start_idx + self.history_length
                history_tuple = tuple(obs_seq[start_idx:hist_end])
                ref_obs = history_tuple[-1]

                fut_end = min(hist_end + self.prediction_horizon, n_obs)
                future_tuple = tuple(obs_seq[hist_end:fut_end])

                if not future_tuple:
                    continue

                if len(future_tuple) < self.prediction_horizon and not self.allow_partial_future:
                    # Incomplete future and partial not allowed -> skip
                    continue

                if len(future_tuple) < self.min_future_points:
                    continue

                nbr_entries: list[tuple[str, tuple[TrajectoryObservation, ...]]] = []
                if include_neighbors and len(trajectories) > 1:
                    ref_ts = float(ref_obs.timestamp)
                    cutoff_ts = ref_ts + 1e-9
                    max_stale_s = max(2.0, self.history_length * 0.5)
                    for other_id, other_seq in trajectories.items():
                        if other_id == agent_id or not other_seq:
                            continue
                        idx_hi = bisect_right(ts_index_cache[other_id], cutoff_ts)
                        if idx_hi < 1:
                            continue
                        last_nbr = other_seq[idx_hi - 1]
                        if ref_ts - float(last_nbr.timestamp) > max_stale_s:
                            continue
                        idx_lo = max(0, idx_hi - self.history_length)
                        nbr_entries.append((other_id, tuple(other_seq[idx_lo:idx_hi])))

                sample = EvaluationSample(
                    agent_id=agent_id,
                    reference_step=ref_obs.step_index,
                    reference_timestamp=ref_obs.timestamp,
                    history=history_tuple,
                    ground_truth_future=future_tuple,
                    cohort=cohort,
                    neighbor_trajectories=tuple(nbr_entries),
                )
                samples.append(sample)

        return samples


@dataclass
class StochasticSampleEvaluationResult:
    """Stochastic evaluation result for a single sample across K predicted trajectories."""

    sample_id: str
    agent_id: str
    cohort: str
    reference_timestamp: float
    k_samples: int
    matched_samples: int
    mean_of_k_ade: float
    mean_of_k_fde: float
    oracle_best_of_k_ade: float
    oracle_best_of_k_fde: float
    mean_trajectory_ade: float
    mean_trajectory_fde: float
    sample_diversity: float
    status: str = "SUCCESS"  # 'SUCCESS', 'PARTIAL', 'FAILED'
    error_message: str = ""


@dataclass
class StochasticEvaluationReport:
    """Aggregate stochastic evaluation metrics across a dataset of samples.

    Clearly separates:
    - Expected (non-oracle) mean-of-K ADE/FDE across the K sampled trajectories.
    - Oracle best-of-K ADE/FDE (explicitly labelled as oracle).
    - Mean-trajectory ADE/FDE (evaluated on ``mean_prediction``, never conflated
      with the K individual sampled trajectories).
    """

    k_samples: int
    seed: int | None
    total_samples: int
    evaluated_samples: int
    skipped_samples: int
    successful_samples: int
    partial_samples: int
    failed_samples: int
    mean_of_k_ade: float
    mean_of_k_fde: float
    oracle_best_of_k_ade: float
    oracle_best_of_k_fde: float
    mean_trajectory_ade: float
    mean_trajectory_fde: float
    mean_sample_diversity: float
    skip_reasons: list[str] = field(default_factory=list)
    results: list[StochasticSampleEvaluationResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluation_mode": "stochastic",
            "k_samples": self.k_samples,
            "seed": self.seed,
            "total_samples": self.total_samples,
            "evaluated_samples": self.evaluated_samples,
            "skipped_samples": self.skipped_samples,
            "successful_samples": self.successful_samples,
            "partial_samples": self.partial_samples,
            "failed_samples": self.failed_samples,
            "mean_of_k_ade": self.mean_of_k_ade,
            "mean_of_k_fde": self.mean_of_k_fde,
            "oracle_best_of_k_ade": self.oracle_best_of_k_ade,
            "oracle_best_of_k_fde": self.oracle_best_of_k_fde,
            "mean_trajectory_ade": self.mean_trajectory_ade,
            "mean_trajectory_fde": self.mean_trajectory_fde,
            "mean_sample_diversity": self.mean_sample_diversity,
            "skip_reasons": list(self.skip_reasons),
            "results": [asdict(r) for r in self.results],
        }


@dataclass
class SafetyComparisonReport:
    """Side-by-side evaluation report separating raw and safety-adjusted accuracy."""

    raw_report: AggregateEvaluationReport
    safe_report: AggregateEvaluationReport
    safety_evaluated_samples: int
    safety_unsupported_samples: int
    raw_safe_samples: int
    adjusted_safe_samples: int
    total_interventions: int
    total_wall_obstacle_violations: int
    total_walkable_violations: int
    total_neighbor_violations: int
    mean_correction_m: float
    max_correction_m: float
    # Phase 5 additive before/after violation breakdown
    raw_wall_violations: int = 0
    adjusted_wall_violations: int = 0
    raw_obstacle_violations: int = 0
    adjusted_obstacle_violations: int = 0
    raw_walkable_violations: int = 0
    adjusted_walkable_violations: int = 0
    raw_neighbor_violations: int = 0
    adjusted_neighbor_violations: int = 0
    unresolved_unsafe_trajectories: int = 0
    unsupported_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_ade": self.raw_report.mean_ade,
            "raw_fde": self.raw_report.mean_fde,
            "adjusted_ade": self.safe_report.mean_ade,
            "adjusted_fde": self.safe_report.mean_fde,
            "evaluated_samples": self.raw_report.evaluated_samples,
            "safety_evaluated_samples": self.safety_evaluated_samples,
            "safety_unsupported_samples": self.safety_unsupported_samples,
            "raw_safe_samples": self.raw_safe_samples,
            "adjusted_safe_samples": self.adjusted_safe_samples,
            "total_interventions": self.total_interventions,
            "raw_wall_violations": self.raw_wall_violations,
            "adjusted_wall_violations": self.adjusted_wall_violations,
            "raw_obstacle_violations": self.raw_obstacle_violations,
            "adjusted_obstacle_violations": self.adjusted_obstacle_violations,
            "raw_walkable_violations": self.raw_walkable_violations,
            "adjusted_walkable_violations": self.adjusted_walkable_violations,
            "raw_neighbor_violations": self.raw_neighbor_violations,
            "adjusted_neighbor_violations": self.adjusted_neighbor_violations,
            "unresolved_unsafe_trajectories": self.unresolved_unsafe_trajectories,
            "mean_correction_m": self.mean_correction_m,
            "max_correction_m": self.max_correction_m,
            "unsupported_reasons": list(self.unsupported_reasons),
        }


class PredictionEvaluator:
    """Evaluates deterministic and stochastic prediction models against ground truth."""

    def __init__(
        self,
        predictor: Any | None = None,
        context_resolver: PredictionContextResolver | None = None,
        safety_adapter: TrajectorySafetyWrapper | None = None,
    ) -> None:
        """Initialize evaluator.

        Args:
            predictor: Any prediction instance supporting .predict(snapshot, agent_id, horizon, prediction_interval)
                (and optionally .predict_samples(...) for stochastic evaluation).
                Defaults to ConstantVelocityPredictor().
            context_resolver: Optional resolver providing per-sample PredictionContext
                (environment, target_exit_id) without modifying EvaluationSample.
            safety_adapter: Optional TrajectorySafetyWrapper for raw vs. safety-adjusted evaluation.
        """
        self.predictor = predictor if predictor is not None else ConstantVelocityPredictor()
        self.context_resolver = context_resolver
        self.safety_adapter = safety_adapter

    @staticmethod
    def _infer_nominal_interval(sample: EvaluationSample, fallback_timestep: float) -> float:
        gt_timestamps = [obs.timestamp for obs in sample.ground_truth_future]
        if len(gt_timestamps) > 1:
            nominal = (gt_timestamps[-1] - gt_timestamps[0]) / (len(gt_timestamps) - 1)
        elif gt_timestamps:
            nominal = gt_timestamps[0] - sample.reference_timestamp
        else:
            nominal = fallback_timestep
        return nominal if (math.isfinite(nominal) and nominal > 0.0) else fallback_timestep

    @staticmethod
    def _align_prediction_with_ground_truth(
        prediction: TrajectoryPrediction,
        sample: EvaluationSample,
        *,
        timestamp_tolerance_s: float = 1e-4,
    ) -> tuple[list[tuple[float, float]], list[tuple[float, float]], list[float]]:
        """Align predicted points to ground-truth observations strictly by timestamp.

        Never falls back to blind array-position zipping when timestamps do not match.
        """
        pred_items = [(float(p.timestamp), float(p.x), float(p.y)) for p in prediction.predictions]
        used_pred_indices: set[int] = set()
        matched_gt: list[tuple[float, float]] = []
        matched_pred: list[tuple[float, float]] = []
        horizon_errors: list[float] = []

        for gt_obs in sample.ground_truth_future:
            gt_t = float(gt_obs.timestamp)
            best_idx = -1
            best_dt = float("inf")
            for p_idx, (pt_t, _, _) in enumerate(pred_items):
                if p_idx in used_pred_indices:
                    continue
                dt = abs(pt_t - gt_t)
                if dt <= timestamp_tolerance_s and dt < best_dt:
                    best_dt = dt
                    best_idx = p_idx
            if best_idx >= 0:
                used_pred_indices.add(best_idx)
                _, px, py = pred_items[best_idx]
                matched_gt.append((float(gt_obs.x), float(gt_obs.y)))
                matched_pred.append((px, py))
                horizon_errors.append(math.hypot(float(gt_obs.x) - px, float(gt_obs.y) - py))

        return matched_gt, matched_pred, horizon_errors

    def _score_prediction(
        self,
        prediction: TrajectoryPrediction,
        sample: EvaluationSample,
        sample_id: str,
    ) -> TrajectoryEvaluationResult:
        if prediction.agent_id != sample.agent_id:
            return TrajectoryEvaluationResult(
                sample_id=sample_id,
                agent_id=sample.agent_id,
                cohort=sample.cohort,
                reference_timestamp=sample.reference_timestamp,
                history_length=len(sample.history),
                ground_truth_length=len(sample.ground_truth_future),
                predicted_length=len(prediction.predictions),
                matched_points=0,
                ade=float("nan"),
                fde=float("nan"),
                horizon_errors=[],
                status="FAILED",
                error_message=(
                    f"Prediction agent_id mismatch: expected '{sample.agent_id}', "
                    f"got '{prediction.agent_id}'."
                ),
            )

        matched_gt, matched_pred, horizon_errors = self._align_prediction_with_ground_truth(
            prediction, sample
        )
        if not matched_gt:
            return TrajectoryEvaluationResult(
                sample_id=sample_id,
                agent_id=sample.agent_id,
                cohort=sample.cohort,
                reference_timestamp=sample.reference_timestamp,
                history_length=len(sample.history),
                ground_truth_length=len(sample.ground_truth_future),
                predicted_length=len(prediction.predictions),
                matched_points=0,
                ade=float("nan"),
                fde=float("nan"),
                horizon_errors=[],
                status="FAILED",
                error_message="Timestamp alignment yielded 0 matching points.",
            )

        ade = calculate_ade(matched_gt, matched_pred)
        fde = calculate_fde(matched_gt, matched_pred)
        is_partial = len(matched_gt) < len(sample.ground_truth_future) or sample.cohort == "evacuated"
        return TrajectoryEvaluationResult(
            sample_id=sample_id,
            agent_id=sample.agent_id,
            cohort=sample.cohort,
            reference_timestamp=sample.reference_timestamp,
            history_length=len(sample.history),
            ground_truth_length=len(sample.ground_truth_future),
            predicted_length=len(prediction.predictions),
            matched_points=len(matched_gt),
            ade=ade,
            fde=fde,
            horizon_errors=horizon_errors,
            status="PARTIAL" if is_partial else "SUCCESS",
            error_message="",
        )

    def _resolve_context(
        self,
        sample: EvaluationSample,
        context: PredictionContext | None = None,
        context_resolver: PredictionContextResolver | None = None,
    ) -> PredictionContext | None:
        if context is not None:
            return context
        resolver = context_resolver if context_resolver is not None else self.context_resolver
        if resolver is not None:
            return resolver.resolve(sample)
        return None

    def evaluate_sample(
        self,
        sample: EvaluationSample,
        timestep: float = 0.1,
        context: PredictionContext | None = None,
    ) -> TrajectoryEvaluationResult:
        """Evaluate the predictor on a single EvaluationSample.

        Matches predictions with ground truth strictly by timestamp (not array index).
        """
        sample_id = f"{sample.agent_id}_t{sample.reference_timestamp:.3f}"
        horizon = len(sample.ground_truth_future)
        snapshot = sample.to_snapshot(timestep=timestep)
        nominal_interval = self._infer_nominal_interval(sample, timestep)

        try:
            resolved_ctx = self._resolve_context(sample, context=context)
            prediction: TrajectoryPrediction = invoke_predictor(
                self.predictor,
                snapshot=snapshot,
                agent_id=sample.agent_id,
                horizon=horizon,
                prediction_interval=nominal_interval,
                context=resolved_ctx,
            )
        except Exception as err:
            return TrajectoryEvaluationResult(
                sample_id=sample_id,
                agent_id=sample.agent_id,
                cohort=sample.cohort,
                reference_timestamp=sample.reference_timestamp,
                history_length=len(sample.history),
                ground_truth_length=len(sample.ground_truth_future),
                predicted_length=0,
                matched_points=0,
                ade=float("nan"),
                fde=float("nan"),
                horizon_errors=[],
                status="FAILED",
                error_message=str(err),
            )

        return self._score_prediction(prediction, sample, sample_id)

    @staticmethod
    def _aggregate_results(
        total_samples: int,
        results: list[TrajectoryEvaluationResult],
    ) -> AggregateEvaluationReport:
        valid_ades: list[float] = []
        valid_fdes: list[float] = []
        weighted_error_sum = 0.0
        total_matched_points = 0
        total_expected_points = 0
        horizon_error_buckets: dict[int, list[float]] = {}
        cohort_buckets: dict[str, dict[str, list[float]]] = {}

        for res in results:
            total_expected_points += max(0, int(res.ground_truth_length))
            if math.isfinite(res.ade) and math.isfinite(res.fde):
                valid_ades.append(res.ade)
                valid_fdes.append(res.fde)
                if res.matched_points > 0:
                    weighted_error_sum += res.ade * res.matched_points
                    total_matched_points += res.matched_points

                for step_idx, err in enumerate(res.horizon_errors):
                    horizon_error_buckets.setdefault(step_idx, []).append(err)

                c_dict = cohort_buckets.setdefault(res.cohort, {"ade": [], "fde": []})
                c_dict["ade"].append(res.ade)
                c_dict["fde"].append(res.fde)

        mean_ade = statistics.fmean(valid_ades) if valid_ades else float("nan")
        weighted_mean_ade = (weighted_error_sum / total_matched_points) if total_matched_points > 0 else float("nan")
        median_ade = statistics.median(valid_ades) if valid_ades else float("nan")
        mean_fde = statistics.fmean(valid_fdes) if valid_fdes else float("nan")
        median_fde = statistics.median(valid_fdes) if valid_fdes else float("nan")
        pred_coverage = calculate_prediction_coverage(total_matched_points, total_expected_points)

        horizon_means: list[float] = []
        for step_idx in sorted(horizon_error_buckets.keys()):
            errs = horizon_error_buckets[step_idx]
            horizon_means.append(statistics.fmean(errs) if errs else float("nan"))

        cohort_metrics: dict[str, dict[str, float]] = {}
        for c_name, c_vals in cohort_buckets.items():
            cohort_metrics[c_name] = {
                "count": len(c_vals["ade"]),
                "mean_ade": statistics.fmean(c_vals["ade"]) if c_vals["ade"] else float("nan"),
                "median_ade": statistics.median(c_vals["ade"]) if c_vals["ade"] else float("nan"),
                "mean_fde": statistics.fmean(c_vals["fde"]) if c_vals["fde"] else float("nan"),
                "median_fde": statistics.median(c_vals["fde"]) if c_vals["fde"] else float("nan"),
            }

        successful = sum(1 for r in results if r.status == "SUCCESS")
        partial = sum(1 for r in results if r.status == "PARTIAL")
        failed = sum(1 for r in results if r.status == "FAILED")

        return AggregateEvaluationReport(
            total_samples=total_samples,
            evaluated_samples=len(valid_ades),
            skipped_samples=max(0, total_samples - len(valid_ades) - failed),
            successful_samples=successful,
            partial_samples=partial,
            failed_samples=failed,
            mean_ade=mean_ade,
            median_ade=median_ade,
            mean_fde=mean_fde,
            median_fde=median_fde,
            horizon_mean_errors=horizon_means,
            cohort_metrics=cohort_metrics,
            results=results,
            weighted_mean_ade=weighted_mean_ade,
            prediction_coverage=pred_coverage,
        )

    def evaluate_samples(
        self,
        samples: Sequence[EvaluationSample],
        timestep: float = 0.1,
        context_resolver: PredictionContextResolver | None = None,
    ) -> AggregateEvaluationReport:
        """Evaluate a collection of EvaluationSample instances and compute aggregate statistics."""
        results: list[TrajectoryEvaluationResult] = []
        for sample in samples:
            try:
                ctx = self._resolve_context(sample, context_resolver=context_resolver)
            except Exception as err:
                sample_id = f"{sample.agent_id}_t{sample.reference_timestamp:.3f}"
                results.append(
                    TrajectoryEvaluationResult(
                        sample_id=sample_id,
                        agent_id=sample.agent_id,
                        cohort=sample.cohort,
                        reference_timestamp=sample.reference_timestamp,
                        history_length=len(sample.history),
                        ground_truth_length=len(sample.ground_truth_future),
                        predicted_length=0,
                        matched_points=0,
                        ade=float("nan"),
                        fde=float("nan"),
                        horizon_errors=[],
                        status="FAILED",
                        error_message=str(err),
                    )
                )
                continue
            results.append(self.evaluate_sample(sample, timestep=timestep, context=ctx))
        return self._aggregate_results(len(samples), results)

    def evaluate_samples_with_safety(
        self,
        samples: Sequence[EvaluationSample],
        timestep: float = 0.1,
        context_resolver: PredictionContextResolver | None = None,
        safety_adapter: TrajectorySafetyWrapper | None = None,
    ) -> SafetyComparisonReport:
        """Evaluate raw predictions alongside safety-adjusted predictions without conflating them."""
        adapter = safety_adapter if safety_adapter is not None else self.safety_adapter
        if adapter is None:
            raise ValueError("safety_adapter must be provided to evaluate_samples_with_safety()")

        raw_results: list[TrajectoryEvaluationResult] = []
        safe_results: list[TrajectoryEvaluationResult] = []
        safety_evaluated = 0
        safety_unsupported = 0
        raw_safe_count = 0
        adjusted_safe_count = 0
        total_interventions = 0
        wall_obs_violations = 0
        walkable_violations = 0
        neighbor_violations = 0
        raw_wall = 0
        adj_wall = 0
        raw_obst = 0
        adj_obst = 0
        raw_walk = 0
        adj_walk = 0
        raw_nbr = 0
        adj_nbr = 0
        unresolved_trajs = 0
        unsupported_reasons: list[str] = []
        correction_mags: list[float] = []

        for sample in samples:
            sample_id = f"{sample.agent_id}_t{sample.reference_timestamp:.3f}"
            horizon = len(sample.ground_truth_future)
            snapshot = sample.to_snapshot(timestep=timestep)
            nominal_interval = self._infer_nominal_interval(sample, timestep)
            try:
                ctx = self._resolve_context(sample, context_resolver=context_resolver)
                raw_pred = invoke_predictor(
                    self.predictor,
                    snapshot=snapshot,
                    agent_id=sample.agent_id,
                    horizon=horizon,
                    prediction_interval=nominal_interval,
                    context=ctx,
                )
            except Exception as err:
                failed = TrajectoryEvaluationResult(
                    sample_id=sample_id,
                    agent_id=sample.agent_id,
                    cohort=sample.cohort,
                    reference_timestamp=sample.reference_timestamp,
                    history_length=len(sample.history),
                    ground_truth_length=len(sample.ground_truth_future),
                    predicted_length=0,
                    matched_points=0,
                    ade=float("nan"),
                    fde=float("nan"),
                    horizon_errors=[],
                    status="FAILED",
                    error_message=str(err),
                )
                raw_results.append(failed)
                safe_results.append(failed)
                continue

            safety_res = adapter.apply(raw_pred, snapshot, context=ctx)
            raw_results.append(self._score_prediction(safety_res.raw_prediction, sample, sample_id))
            safe_results.append(self._score_prediction(safety_res.safe_prediction, sample, sample_id))

            if safety_res.safety_evaluated:
                safety_evaluated += 1
                if safety_res.is_raw_safe:
                    raw_safe_count += 1
                if safety_res.is_adjusted_safe:
                    adjusted_safe_count += 1
                else:
                    unresolved_trajs += 1
                total_interventions += safety_res.interventions_applied
                wall_obs_violations += safety_res.wall_obstacle_violations
                walkable_violations += safety_res.walkable_violations
                neighbor_violations += safety_res.neighbor_violations
                raw_wall += getattr(safety_res, "raw_wall_violations", 0)
                adj_wall += getattr(safety_res, "adjusted_wall_violations", 0)
                raw_obst += getattr(safety_res, "raw_obstacle_violations", 0)
                adj_obst += getattr(safety_res, "adjusted_obstacle_violations", 0)
                raw_walk += getattr(safety_res, "raw_walkable_violations", safety_res.walkable_violations)
                adj_walk += getattr(safety_res, "adjusted_walkable_violations", 0)
                raw_nbr += getattr(safety_res, "raw_neighbor_violations", safety_res.neighbor_violations)
                adj_nbr += getattr(safety_res, "adjusted_neighbor_violations", 0)
                for v in safety_res.violations:
                    correction_mags.append(v.correction_magnitude_m)
            else:
                safety_unsupported += 1
                if safety_res.unsupported_reason and safety_res.unsupported_reason not in unsupported_reasons:
                    unsupported_reasons.append(safety_res.unsupported_reason)

        return SafetyComparisonReport(
            raw_report=self._aggregate_results(len(samples), raw_results),
            safe_report=self._aggregate_results(len(samples), safe_results),
            safety_evaluated_samples=safety_evaluated,
            safety_unsupported_samples=safety_unsupported,
            raw_safe_samples=raw_safe_count,
            adjusted_safe_samples=adjusted_safe_count,
            total_interventions=total_interventions,
            total_wall_obstacle_violations=wall_obs_violations,
            total_walkable_violations=walkable_violations,
            total_neighbor_violations=neighbor_violations,
            mean_correction_m=statistics.fmean(correction_mags) if correction_mags else 0.0,
            max_correction_m=max(correction_mags) if correction_mags else 0.0,
            raw_wall_violations=raw_wall,
            adjusted_wall_violations=adj_wall,
            raw_obstacle_violations=raw_obst,
            adjusted_obstacle_violations=adj_obst,
            raw_walkable_violations=raw_walk,
            adjusted_walkable_violations=adj_walk,
            raw_neighbor_violations=raw_nbr,
            adjusted_neighbor_violations=adj_nbr,
            unresolved_unsafe_trajectories=unresolved_trajs,
            unsupported_reasons=unsupported_reasons,
        )

    @staticmethod
    def _compute_sample_diversity(samples_preds: Sequence[TrajectoryPrediction]) -> float:
        k = len(samples_preds)
        if k <= 1:
            return 0.0
        pairwise: list[float] = []
        for i in range(k):
            pts_i = samples_preds[i].predictions
            for j in range(i + 1, k):
                pts_j = samples_preds[j].predictions
                n = min(len(pts_i), len(pts_j))
                if n == 0:
                    continue
                step_dists = [
                    math.hypot(pts_i[t].x - pts_j[t].x, pts_i[t].y - pts_j[t].y)
                    for t in range(n)
                ]
                pairwise.append(statistics.fmean(step_dists))
        return statistics.fmean(pairwise) if pairwise else 0.0

    def evaluate_stochastic_sample(
        self,
        sample: EvaluationSample,
        *,
        k_samples: int = 20,
        timestep: float = 0.1,
        context: PredictionContext | None = None,
        seed: int | None = 42,
    ) -> StochasticSampleEvaluationResult:
        """Evaluate any StochasticTrajectoryPredictor on one sample across K trajectories."""
        sample_id = f"{sample.agent_id}_t{sample.reference_timestamp:.3f}"
        horizon = len(sample.ground_truth_future)
        snapshot = sample.to_snapshot(timestep=timestep)
        nominal_interval = self._infer_nominal_interval(sample, timestep)

        try:
            resolved_ctx = self._resolve_context(sample, context=context)
            multi = invoke_stochastic_predictor(
                self.predictor,
                snapshot=snapshot,
                agent_id=sample.agent_id,
                k_samples=k_samples,
                horizon=horizon,
                prediction_interval=nominal_interval,
                context=resolved_ctx,
                seed=seed,
            )
        except Exception as err:
            return StochasticSampleEvaluationResult(
                sample_id=sample_id,
                agent_id=sample.agent_id,
                cohort=sample.cohort,
                reference_timestamp=sample.reference_timestamp,
                k_samples=k_samples,
                matched_samples=0,
                mean_of_k_ade=float("nan"),
                mean_of_k_fde=float("nan"),
                oracle_best_of_k_ade=float("nan"),
                oracle_best_of_k_fde=float("nan"),
                mean_trajectory_ade=float("nan"),
                mean_trajectory_fde=float("nan"),
                sample_diversity=float("nan"),
                status="FAILED",
                error_message=str(err),
            )

        sampled_trajs: Sequence[TrajectoryPrediction] = getattr(multi, "samples", ())
        if not sampled_trajs:
            return StochasticSampleEvaluationResult(
                sample_id=sample_id,
                agent_id=sample.agent_id,
                cohort=sample.cohort,
                reference_timestamp=sample.reference_timestamp,
                k_samples=k_samples,
                matched_samples=0,
                mean_of_k_ade=float("nan"),
                mean_of_k_fde=float("nan"),
                oracle_best_of_k_ade=float("nan"),
                oracle_best_of_k_fde=float("nan"),
                mean_trajectory_ade=float("nan"),
                mean_trajectory_fde=float("nan"),
                sample_diversity=float("nan"),
                status="FAILED",
                error_message="Stochastic predictor returned 0 sampled trajectories.",
            )

        per_sample_ades: list[float] = []
        per_sample_fdes: list[float] = []
        any_partial = False
        for traj in sampled_trajs:
            matched_gt, matched_pred, _ = self._align_prediction_with_ground_truth(traj, sample)
            if not matched_gt:
                continue
            if len(matched_gt) < len(sample.ground_truth_future):
                any_partial = True
            per_sample_ades.append(calculate_ade(matched_gt, matched_pred))
            per_sample_fdes.append(calculate_fde(matched_gt, matched_pred))

        if not per_sample_ades:
            return StochasticSampleEvaluationResult(
                sample_id=sample_id,
                agent_id=sample.agent_id,
                cohort=sample.cohort,
                reference_timestamp=sample.reference_timestamp,
                k_samples=k_samples,
                matched_samples=0,
                mean_of_k_ade=float("nan"),
                mean_of_k_fde=float("nan"),
                oracle_best_of_k_ade=float("nan"),
                oracle_best_of_k_fde=float("nan"),
                mean_trajectory_ade=float("nan"),
                mean_trajectory_fde=float("nan"),
                sample_diversity=float("nan"),
                status="FAILED",
                error_message="Timestamp alignment yielded 0 matching sampled trajectories.",
            )

        # Evaluate mean_prediction separately (never treated as one of the K samples)
        mean_pred = getattr(multi, "mean_prediction", None)
        mean_traj_ade = float("nan")
        mean_traj_fde = float("nan")
        if isinstance(mean_pred, TrajectoryPrediction):
            m_gt, m_pr, _ = self._align_prediction_with_ground_truth(mean_pred, sample)
            if m_gt:
                mean_traj_ade = calculate_ade(m_gt, m_pr)
                mean_traj_fde = calculate_fde(m_gt, m_pr)

        diversity = self._compute_sample_diversity(sampled_trajs)
        is_partial = any_partial or len(per_sample_ades) < len(sampled_trajs) or sample.cohort == "evacuated"
        return StochasticSampleEvaluationResult(
            sample_id=sample_id,
            agent_id=sample.agent_id,
            cohort=sample.cohort,
            reference_timestamp=sample.reference_timestamp,
            k_samples=len(sampled_trajs),
            matched_samples=len(per_sample_ades),
            mean_of_k_ade=statistics.fmean(per_sample_ades),
            mean_of_k_fde=statistics.fmean(per_sample_fdes),
            oracle_best_of_k_ade=min(per_sample_ades),
            oracle_best_of_k_fde=min(per_sample_fdes),
            mean_trajectory_ade=mean_traj_ade,
            mean_trajectory_fde=mean_traj_fde,
            sample_diversity=diversity,
            status="PARTIAL" if is_partial else "SUCCESS",
            error_message="",
        )

    def evaluate_stochastic_samples(
        self,
        samples: Sequence[EvaluationSample],
        *,
        k_samples: int = 20,
        timestep: float = 0.1,
        context_resolver: PredictionContextResolver | None = None,
        seed: int | None = 42,
    ) -> StochasticEvaluationReport:
        """Generic stochastic evaluation pathway for MID, Trajectron++, and future K-sample models."""
        if not samples:
            return StochasticEvaluationReport(
                k_samples=k_samples,
                seed=seed,
                total_samples=0,
                evaluated_samples=0,
                skipped_samples=0,
                successful_samples=0,
                partial_samples=0,
                failed_samples=0,
                mean_of_k_ade=float("nan"),
                mean_of_k_fde=float("nan"),
                oracle_best_of_k_ade=float("nan"),
                oracle_best_of_k_fde=float("nan"),
                mean_trajectory_ade=float("nan"),
                mean_trajectory_fde=float("nan"),
                mean_sample_diversity=float("nan"),
                skip_reasons=["Empty dataset provided"],
                results=[],
            )

        results: list[StochasticSampleEvaluationResult] = []
        skip_reasons: list[str] = []
        mean_k_ades: list[float] = []
        mean_k_fdes: list[float] = []
        oracle_ades: list[float] = []
        oracle_fdes: list[float] = []
        mean_traj_ades: list[float] = []
        mean_traj_fdes: list[float] = []
        diversities: list[float] = []

        for idx, sample in enumerate(samples):
            sample_seed = (seed + idx) if seed is not None else None
            try:
                ctx = self._resolve_context(sample, context_resolver=context_resolver)
            except Exception as err:
                sample_id = f"{sample.agent_id}_t{sample.reference_timestamp:.3f}"
                res = StochasticSampleEvaluationResult(
                    sample_id=sample_id,
                    agent_id=sample.agent_id,
                    cohort=sample.cohort,
                    reference_timestamp=sample.reference_timestamp,
                    k_samples=k_samples,
                    matched_samples=0,
                    mean_of_k_ade=float("nan"),
                    mean_of_k_fde=float("nan"),
                    oracle_best_of_k_ade=float("nan"),
                    oracle_best_of_k_fde=float("nan"),
                    mean_trajectory_ade=float("nan"),
                    mean_trajectory_fde=float("nan"),
                    sample_diversity=float("nan"),
                    status="FAILED",
                    error_message=str(err),
                )
                results.append(res)
                skip_reasons.append(f"{sample_id}: {err}")
                continue

            res = self.evaluate_stochastic_sample(
                sample,
                k_samples=k_samples,
                timestep=timestep,
                context=ctx,
                seed=sample_seed,
            )
            results.append(res)
            if math.isfinite(res.mean_of_k_ade) and math.isfinite(res.oracle_best_of_k_ade):
                mean_k_ades.append(res.mean_of_k_ade)
                mean_k_fdes.append(res.mean_of_k_fde)
                oracle_ades.append(res.oracle_best_of_k_ade)
                oracle_fdes.append(res.oracle_best_of_k_fde)
                diversities.append(res.sample_diversity)
                if math.isfinite(res.mean_trajectory_ade):
                    mean_traj_ades.append(res.mean_trajectory_ade)
                if math.isfinite(res.mean_trajectory_fde):
                    mean_traj_fdes.append(res.mean_trajectory_fde)
            elif res.error_message:
                skip_reasons.append(f"{res.sample_id}: {res.error_message}")

        successful = sum(1 for r in results if r.status == "SUCCESS")
        partial = sum(1 for r in results if r.status == "PARTIAL")
        failed = sum(1 for r in results if r.status == "FAILED")

        return StochasticEvaluationReport(
            k_samples=k_samples,
            seed=seed,
            total_samples=len(samples),
            evaluated_samples=len(mean_k_ades),
            skipped_samples=len(samples) - len(mean_k_ades) - failed,
            successful_samples=successful,
            partial_samples=partial,
            failed_samples=failed,
            mean_of_k_ade=statistics.fmean(mean_k_ades) if mean_k_ades else float("nan"),
            mean_of_k_fde=statistics.fmean(mean_k_fdes) if mean_k_fdes else float("nan"),
            oracle_best_of_k_ade=statistics.fmean(oracle_ades) if oracle_ades else float("nan"),
            oracle_best_of_k_fde=statistics.fmean(oracle_fdes) if oracle_fdes else float("nan"),
            mean_trajectory_ade=statistics.fmean(mean_traj_ades) if mean_traj_ades else float("nan"),
            mean_trajectory_fde=statistics.fmean(mean_traj_fdes) if mean_traj_fdes else float("nan"),
            mean_sample_diversity=statistics.fmean(diversities) if diversities else float("nan"),
            skip_reasons=skip_reasons,
            results=results,
        )
