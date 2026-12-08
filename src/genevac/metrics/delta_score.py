"""Transparent Delta Score metric-comparison utilities for GenEvac-Sentinel (Module B, Part 2).

Provides:
  - Raw delta: ``Delta M = M_candidate - M_baseline`` (always preserved in original units).
  - Optional direction-aware improvement:
      - lower-is-better:  ``I_M = M_baseline - M_candidate``
      - higher-is-better: ``I_M = M_candidate - M_baseline``
  - Relative percentage change:
      ``Delta M_percent = 100 * (M_candidate - M_baseline) / abs(M_baseline)``
      when ``M_baseline != 0``, else explicitly marked ``NOT_DEFINED``.
  - ERSI delta (``calculate_ersi_delta``) enforcing strict comparability across
    formula version, component profile, required components, weights, thresholds,
    units, and measurement protocol.
  - Multi-metric comparison container preserving each metric separately without
    collapsing unrelated metrics into an undocumented scalar.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from genevac.metrics.ersi import ERSIResult, ERSIStatus


NOT_DEFINED = "NOT_DEFINED"
DEFINED = "DEFINED"


class MetricDirection(str, Enum):
    """Interpretation direction of a metric for optional improvement calculation."""

    HIGHER_IS_BETTER = "higher_is_better"
    LOWER_IS_BETTER = "lower_is_better"
    NEUTRAL = "neutral"


class DeltaStatus(str, Enum):
    """Validity state of a Delta Score comparison."""

    VALID = "VALID"
    NOT_COMPARABLE = "NOT_COMPARABLE"
    INVALID_INPUT = "INVALID_INPUT"


def _is_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and not isinstance(value, bool) and math.isfinite(float(value))


@dataclass(frozen=True)
class DeltaResult:
    """Structured result of comparing a candidate metric against a baseline metric."""

    metric_name: str
    baseline_value: Optional[float]
    candidate_value: Optional[float]
    raw_delta: Optional[float]
    unit: str
    directionality: MetricDirection
    direction_aware_improvement: Optional[float]
    relative_percentage: Optional[float]
    relative_percentage_status: str
    status: DeltaStatus
    invalid_reasons: Tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return self.status == DeltaStatus.VALID

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metric_name": self.metric_name,
            "baseline_value": self.baseline_value,
            "candidate_value": self.candidate_value,
            "raw_delta": self.raw_delta,
            "unit": self.unit,
            "directionality": self.directionality.value,
            "direction_aware_improvement": self.direction_aware_improvement,
            "relative_percentage": self.relative_percentage,
            "relative_percentage_status": self.relative_percentage_status,
            "status": self.status.value,
            "is_valid": self.is_valid,
            "invalid_reasons": list(self.invalid_reasons),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class MultiMetricDeltaReport:
    """Transparent side-by-side comparison of multiple metrics without scalar collapse."""

    comparisons: Mapping[str, DeltaResult]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def all_valid(self) -> bool:
        return bool(self.comparisons) and all(res.is_valid for res in self.comparisons.values())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "all_valid": self.all_valid,
            "comparisons": {k: v.to_dict() for k, v in self.comparisons.items()},
            "metadata": dict(self.metadata),
        }


def calculate_delta_score(
    metric_name: str,
    baseline_value: Optional[float],
    candidate_value: Optional[float],
    *,
    unit: str = "",
    directionality: MetricDirection = MetricDirection.NEUTRAL,
    include_direction_aware_improvement: bool = True,
    metadata: Optional[Mapping[str, Any]] = None,
) -> DeltaResult:
    """Compute raw delta, optional direction-aware improvement, and relative percentage."""
    meta = MappingProxyType(dict(metadata or {}))
    reasons: List[str] = []
    if not isinstance(metric_name, str) or not metric_name.strip():
        reasons.append("metric_name must be a non-empty string")
    if not _is_finite_number(baseline_value):
        reasons.append(f"baseline_value must be a finite number, got {baseline_value!r}")
    if not _is_finite_number(candidate_value):
        reasons.append(f"candidate_value must be a finite number, got {candidate_value!r}")

    if reasons:
        return DeltaResult(
            metric_name=str(metric_name),
            baseline_value=float(baseline_value) if _is_finite_number(baseline_value) else None,
            candidate_value=float(candidate_value) if _is_finite_number(candidate_value) else None,
            raw_delta=None,
            unit=unit,
            directionality=directionality,
            direction_aware_improvement=None,
            relative_percentage=None,
            relative_percentage_status=NOT_DEFINED,
            status=DeltaStatus.INVALID_INPUT,
            invalid_reasons=tuple(reasons),
            metadata=meta,
        )

    b_val = float(baseline_value)  # type: ignore[arg-type]
    c_val = float(candidate_value)  # type: ignore[arg-type]
    raw_delta = c_val - b_val

    improvement: Optional[float] = None
    if include_direction_aware_improvement:
        if directionality == MetricDirection.HIGHER_IS_BETTER:
            improvement = c_val - b_val
        elif directionality == MetricDirection.LOWER_IS_BETTER:
            improvement = b_val - c_val

    if b_val == 0.0:
        rel_pct: Optional[float] = None
        rel_status = NOT_DEFINED
    else:
        rel_pct = 100.0 * (c_val - b_val) / abs(b_val)
        rel_status = DEFINED

    return DeltaResult(
        metric_name=metric_name,
        baseline_value=b_val,
        candidate_value=c_val,
        raw_delta=raw_delta,
        unit=unit,
        directionality=directionality,
        direction_aware_improvement=improvement,
        relative_percentage=rel_pct,
        relative_percentage_status=rel_status,
        status=DeltaStatus.VALID,
        invalid_reasons=(),
        metadata=meta,
    )


def _check_ersi_comparability(baseline: ERSIResult, candidate: ERSIResult) -> List[str]:
    """Verify strict comparability between two ERSIResult instances."""
    reasons: List[str] = []

    if not baseline.is_valid_score:
        reasons.append(f"Baseline ERSI is not a valid FEASIBLE score (status={baseline.status.value}).")
    if not candidate.is_valid_score:
        reasons.append(f"Candidate ERSI is not a valid FEASIBLE score (status={candidate.status.value}).")

    b_cfg = baseline.config
    c_cfg = candidate.config

    if baseline.formula_version != candidate.formula_version or b_cfg.formula_version != c_cfg.formula_version:
        reasons.append(
            f"Mismatched formula_version: baseline={baseline.formula_version!r} vs candidate={candidate.formula_version!r}."
        )
    if b_cfg.component_profile != c_cfg.component_profile:
        reasons.append(
            f"Mismatched component_profile: baseline={b_cfg.component_profile!r} vs candidate={c_cfg.component_profile!r}."
        )
    if b_cfg.required_components != c_cfg.required_components:
        reasons.append(
            f"Mismatched required_components: baseline={b_cfg.required_components} vs candidate={c_cfg.required_components}."
        )
    if b_cfg.measurement_protocol != c_cfg.measurement_protocol:
        reasons.append(
            f"Mismatched measurement_protocol: baseline={b_cfg.measurement_protocol!r} vs candidate={c_cfg.measurement_protocol!r}."
        )
    if b_cfg.units_map() != c_cfg.units_map():
        reasons.append(
            f"Mismatched component units: baseline={b_cfg.units_map()} vs candidate={c_cfg.units_map()}."
        )

    # Compare weights
    tol = 1e-9
    b_weights = dict(b_cfg.weights)
    c_weights = dict(c_cfg.weights)
    if set(b_weights.keys()) != set(c_weights.keys()) or any(
        abs(b_weights[k] - c_weights[k]) > tol for k in b_weights
    ):
        reasons.append(f"Mismatched component weights: baseline={b_weights} vs candidate={c_weights}.")

    # Compare thresholds
    b_thresh = b_cfg.thresholds_map()
    c_thresh = c_cfg.thresholds_map()
    if any(abs(b_thresh[k] - c_thresh[k]) > tol for k in b_thresh):
        reasons.append(f"Mismatched thresholds: baseline={b_thresh} vs candidate={c_thresh}.")

    return reasons


def calculate_ersi_delta(
    baseline_ersi: ERSIResult,
    candidate_ersi: ERSIResult,
    *,
    include_direction_aware_improvement: bool = True,
) -> DeltaResult:
    """Compute ``Delta ERSI = ERSI_candidate - ERSI_baseline`` with strict comparability enforcement."""
    reasons = _check_ersi_comparability(baseline_ersi, candidate_ersi)
    if reasons:
        return DeltaResult(
            metric_name="ERSI",
            baseline_value=baseline_ersi.ersi if baseline_ersi.is_valid_score else None,
            candidate_value=candidate_ersi.ersi if candidate_ersi.is_valid_score else None,
            raw_delta=None,
            unit="index_0_100",
            directionality=MetricDirection.HIGHER_IS_BETTER,
            direction_aware_improvement=None,
            relative_percentage=None,
            relative_percentage_status=NOT_DEFINED,
            status=DeltaStatus.NOT_COMPARABLE,
            invalid_reasons=tuple(reasons),
            metadata=MappingProxyType(
                {
                    "baseline_status": baseline_ersi.status.value,
                    "candidate_status": candidate_ersi.status.value,
                    "baseline_formula_version": baseline_ersi.formula_version,
                    "candidate_formula_version": candidate_ersi.formula_version,
                }
            ),
        )

    return calculate_delta_score(
        metric_name="ERSI",
        baseline_value=baseline_ersi.ersi,
        candidate_value=candidate_ersi.ersi,
        unit="index_0_100",
        directionality=MetricDirection.HIGHER_IS_BETTER,
        include_direction_aware_improvement=include_direction_aware_improvement,
        metadata={
            "formula_version": baseline_ersi.formula_version,
            "component_profile": baseline_ersi.config.component_profile,
            "weight_status": baseline_ersi.config.weight_status,
        },
    )


def compare_multiple_metrics(
    metric_specs: Sequence[Mapping[str, Any]],
    *,
    metadata: Optional[Mapping[str, Any]] = None,
) -> MultiMetricDeltaReport:
    """Compare multiple metrics transparently without combining them into a single scalar.

    Each entry in ``metric_specs`` may be either:
      - A dict with ``metric_name``, ``baseline_value``, ``candidate_value``, optional ``unit``,
        ``directionality``, and ``include_direction_aware_improvement``; OR
      - A dict with ``baseline_ersi`` and ``candidate_ersi`` (``ERSIResult`` instances).
    """
    results: Dict[str, DeltaResult] = {}
    for spec in metric_specs:
        if "baseline_ersi" in spec and "candidate_ersi" in spec:
            key = str(spec.get("metric_name", "ERSI"))
            if key in results:
                raise ValueError(f"Duplicate metric_name in compare_multiple_metrics: {key!r}")
            results[key] = calculate_ersi_delta(
                spec["baseline_ersi"],
                spec["candidate_ersi"],
                include_direction_aware_improvement=bool(spec.get("include_direction_aware_improvement", True)),
            )
        else:
            name = str(spec["metric_name"])
            if name in results:
                raise ValueError(f"Duplicate metric_name in compare_multiple_metrics: {name!r}")
            direction = spec.get("directionality", MetricDirection.NEUTRAL)
            if isinstance(direction, str):
                direction = MetricDirection(direction)
            results[name] = calculate_delta_score(
                metric_name=name,
                baseline_value=spec.get("baseline_value"),
                candidate_value=spec.get("candidate_value"),
                unit=str(spec.get("unit", "")),
                directionality=direction,
                include_direction_aware_improvement=bool(spec.get("include_direction_aware_improvement", True)),
                metadata=spec.get("metadata"),
            )
    return MultiMetricDeltaReport(
        comparisons=MappingProxyType(results),
        metadata=MappingProxyType(dict(metadata or {})),
    )


__all__ = [
    "DEFINED",
    "NOT_DEFINED",
    "DeltaResult",
    "DeltaStatus",
    "MetricDirection",
    "MultiMetricDeltaReport",
    "calculate_delta_score",
    "calculate_ersi_delta",
    "compare_multiple_metrics",
]
