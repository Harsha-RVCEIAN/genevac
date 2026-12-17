"""Evacuation Route Safety Index (ERSI) for GenEvac-Sentinel (Module B, Part 2).

Implements ERSI as a transparent, route-level geometric safety score strictly
separate from trajectory-prediction accuracy metrics (ADE, FDE) and evacuation
clearance time.

Mathematical Specification:
  Five normalized risk components r_i in [0, 1] (0 = no measured risk, 1 = max risk):
    - Detour risk:          r_L   = clip((L / L_min - 1) / d_max, 0, 1)
    - Clearance risk:       r_C   = clip(1 - C_min / C_safe, 0, 1)
    - Crowd-density risk:   r_rho = clip(rho_max / rho_crit, 0, 1)
    - Exit-congestion risk: r_Q   = clip(Q / Q_ref, 0, 1)
    - Visibility risk:      r_V   = clip(1 - V / V_ref, 0, 1)

  Weighted geometric aggregation:
    ERSI = 100 * prod((1 - r_i) ** w_i)  in [0, 100], higher = safer route.

  Default weights (0.2 each) and default thresholds are explicitly marked
  PROVISIONAL and NOT EMPIRICALLY CALIBRATED.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from genevac.metrics.route_checks import (
    PathCheckStatus,
    PathValidationSummary,
    validate_evacuation_path,
)


ERSI_COMPONENT_NAMES: Tuple[str, str, str, str, str] = (
    "detour",
    "clearance",
    "crowd_density",
    "exit_congestion",
    "visibility",
)

PROVISIONAL_DEFAULT_WEIGHTS: Mapping[str, float] = MappingProxyType(
    {name: 0.2 for name in ERSI_COMPONENT_NAMES}
)

PROVISIONAL_WEIGHT_STATUS = "PROVISIONAL_NOT_EMPIRICALLY_CALIBRATED"
DEFAULT_ERSI_FORMULA_VERSION = "1.0.0-provisional"


class ERSIStatus(str, Enum):
    """Explicit evaluation state for an ERSI computation."""

    FEASIBLE = "FEASIBLE"
    INFEASIBLE = "INFEASIBLE"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    INVALID_INPUT = "INVALID_INPUT"


def _clip01(value: float) -> float:
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return float(value)


def _is_valid_number(value: Any) -> bool:
    return type(value) in (int, float) and not isinstance(value, bool) and math.isfinite(float(value))


@dataclass(frozen=True)
class ERSIConfig:
    """Validated configuration for ERSI calculation.

    Default weights (0.2 each) and reference thresholds are PROVISIONAL
    engineering defaults and are NOT empirically calibrated.
    """

    formula_version: str = DEFAULT_ERSI_FORMULA_VERSION
    component_profile: str = "standard_5_component"
    required_components: Tuple[str, ...] = ERSI_COMPONENT_NAMES
    weights: Mapping[str, float] = field(default_factory=lambda: dict(PROVISIONAL_DEFAULT_WEIGHTS))
    weight_sum_tolerance: float = 1e-6
    weight_status: str = PROVISIONAL_WEIGHT_STATUS
    weight_provenance: str = (
        "PROVISIONAL equal weights (0.2 each); NOT empirically calibrated or officially validated."
    )

    # Thresholds and explicit units (provisional defaults)
    max_detour_ratio: float = 0.5
    max_detour_unit: str = "ratio"
    safe_clearance_m: float = 1.0
    clearance_unit: str = "m"
    critical_density_ped_per_m2: float = 4.0
    density_unit: str = "ped/m^2"
    exit_congestion_ref: float = 20.0
    exit_congestion_unit: str = "pedestrians"
    visibility_ref_m: float = 10.0
    visibility_unit: str = "m"

    measurement_protocol: str = "route_level_v1"
    risk_cap: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.formula_version, str) or not self.formula_version.strip():
            raise ValueError("formula_version must be a non-empty string")
        if not isinstance(self.component_profile, str) or not self.component_profile.strip():
            raise ValueError("component_profile must be a non-empty string")
        if not isinstance(self.measurement_protocol, str) or not self.measurement_protocol.strip():
            raise ValueError("measurement_protocol must be a non-empty string")

        req = tuple(self.required_components)
        if not req:
            raise ValueError("required_components must be non-empty")
        unknown_req = [c for c in req if c not in ERSI_COMPONENT_NAMES]
        if unknown_req:
            raise ValueError(f"Unknown required_components: {unknown_req}")
        if len(set(req)) != len(req):
            raise ValueError(f"Duplicate entries in required_components: {req}")
        object.__setattr__(self, "required_components", req)

        if not _is_valid_number(self.weight_sum_tolerance) or float(self.weight_sum_tolerance) < 0.0:
            raise ValueError(f"weight_sum_tolerance must be finite and >= 0, got {self.weight_sum_tolerance!r}")

        # Validate weights
        w_dict: Dict[str, float] = {}
        for k, v in dict(self.weights).items():
            if k not in ERSI_COMPONENT_NAMES:
                raise ValueError(f"Unknown ERSI weight component: {k!r}")
            if not _is_valid_number(v):
                raise ValueError(f"Weight for '{k}' must be a finite number, got {v!r}")
            fv = float(v)
            if fv < 0.0:
                raise ValueError(f"Weight for '{k}' must be non-negative, got {fv}")
            w_dict[k] = fv

        missing_w = [c for c in req if c not in w_dict]
        if missing_w:
            raise ValueError(f"Missing weights for required components: {missing_w}")

        # Active weights are those for required components (plus any extra must be 0)
        for k, fv in w_dict.items():
            if k not in req and fv > 0.0:
                raise ValueError(f"Non-zero weight provided for non-required component '{k}'")

        total_w = sum(w_dict[c] for c in req)
        if abs(total_w - 1.0) > float(self.weight_sum_tolerance):
            raise ValueError(
                f"Component weights must sum to 1.0 within tolerance {self.weight_sum_tolerance}, "
                f"got sum={total_w:.12f}"
            )
        object.__setattr__(self, "weights", MappingProxyType(w_dict))

        # Validate positive finite thresholds (denominators)
        positive_thresholds = (
            ("max_detour_ratio", self.max_detour_ratio),
            ("safe_clearance_m", self.safe_clearance_m),
            ("critical_density_ped_per_m2", self.critical_density_ped_per_m2),
            ("exit_congestion_ref", self.exit_congestion_ref),
            ("visibility_ref_m", self.visibility_ref_m),
        )
        for name, val in positive_thresholds:
            if not _is_valid_number(val) or float(val) <= 0.0:
                raise ValueError(f"Threshold '{name}' must be a finite positive number (> 0), got {val!r}")

        # Validate non-empty unit strings
        unit_fields = (
            ("max_detour_unit", self.max_detour_unit),
            ("clearance_unit", self.clearance_unit),
            ("density_unit", self.density_unit),
            ("exit_congestion_unit", self.exit_congestion_unit),
            ("visibility_unit", self.visibility_unit),
        )
        for uname, uval in unit_fields:
            if not isinstance(uval, str) or not uval.strip():
                raise ValueError(f"Unit '{uname}' must be a non-empty string, got {uval!r}")

        if not _is_valid_number(self.risk_cap) or not (0.0 < float(self.risk_cap) <= 1.0):
            raise ValueError(f"risk_cap must be a finite number in (0, 1], got {self.risk_cap!r}")

    def units_map(self) -> Dict[str, str]:
        return {
            "detour": self.max_detour_unit,
            "clearance": self.clearance_unit,
            "crowd_density": self.density_unit,
            "exit_congestion": self.exit_congestion_unit,
            "visibility": self.visibility_unit,
        }

    def thresholds_map(self) -> Dict[str, float]:
        return {
            "max_detour_ratio": float(self.max_detour_ratio),
            "safe_clearance_m": float(self.safe_clearance_m),
            "critical_density_ped_per_m2": float(self.critical_density_ped_per_m2),
            "exit_congestion_ref": float(self.exit_congestion_ref),
            "visibility_ref_m": float(self.visibility_ref_m),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "formula_version": self.formula_version,
            "component_profile": self.component_profile,
            "required_components": list(self.required_components),
            "weights": dict(self.weights),
            "weight_sum_tolerance": self.weight_sum_tolerance,
            "weight_status": self.weight_status,
            "weight_provenance": self.weight_provenance,
            "thresholds": self.thresholds_map(),
            "units": self.units_map(),
            "measurement_protocol": self.measurement_protocol,
            "risk_cap": float(self.risk_cap),
        }


@dataclass(frozen=True)
class ERSIMeasurements:
    """Raw route-level measurements supplied to ERSI calculation.

    Missing values remain ``None`` and are NEVER silently converted to zero risk.
    """

    route_length_m: Optional[float] = None
    shortest_feasible_length_m: Optional[float] = None
    min_clearance_m: Optional[float] = None
    max_density_ped_per_m2: Optional[float] = None
    exit_congestion: Optional[float] = None
    visibility_m: Optional[float] = None
    is_feasible: Optional[bool] = None
    validation_summary: Optional[PathValidationSummary] = None
    infeasibility_reasons: Tuple[str, ...] = ()
    provenance: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ERSIComponentBreakdown:
    """Explainable breakdown for a single ERSI risk component."""

    name: str
    raw_value: Any
    unit: str
    threshold: float
    normalized_risk: float
    safety_factor: float  # 1 - r_i
    weight: float
    weighted_factor: float  # (1 - r_i) ** w_i

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "raw_value": self.raw_value,
            "unit": self.unit,
            "threshold": self.threshold,
            "normalized_risk": self.normalized_risk,
            "safety_factor": self.safety_factor,
            "weight": self.weight,
            "weighted_factor": self.weighted_factor,
        }


@dataclass(frozen=True)
class ERSIResult:
    """Structured output of an ERSI evaluation with explicit state and provenance."""

    status: ERSIStatus
    ersi: Optional[float]
    formula_version: str
    config: ERSIConfig
    components: Mapping[str, ERSIComponentBreakdown] = field(default_factory=dict)
    missing_components: Tuple[str, ...] = ()
    reasons: Tuple[str, ...] = ()
    provenance: Mapping[str, Any] = field(default_factory=dict)

    @property
    def is_valid_score(self) -> bool:
        return self.status == ERSIStatus.FEASIBLE and self.ersi is not None and math.isfinite(self.ersi)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "ersi": self.ersi,
            "unit": "index_0_100",
            "formula_version": self.formula_version,
            "config": self.config.to_dict(),
            "components": {k: v.to_dict() for k, v in self.components.items()},
            "missing_components": list(self.missing_components),
            "reasons": list(self.reasons),
            "provenance": dict(self.provenance),
        }


def _compute_detour_risk(route_length_m: float, shortest_feasible_length_m: float, d_max: float) -> float:
    """r_L = clip((L / L_min - 1) / d_max, 0, 1)."""
    return _clip01(((route_length_m / shortest_feasible_length_m) - 1.0) / d_max)


def _compute_clearance_risk(min_clearance_m: float, c_safe: float) -> float:
    """r_C = clip(1 - C_min / C_safe, 0, 1)."""
    return _clip01(1.0 - (min_clearance_m / c_safe))


def _compute_crowd_density_risk(max_density_ped_per_m2: float, rho_crit: float) -> float:
    """r_rho = clip(rho_max / rho_crit, 0, 1)."""
    return _clip01(max_density_ped_per_m2 / rho_crit)


def _compute_exit_congestion_risk(exit_congestion: float, q_ref: float) -> float:
    """r_Q = clip(Q / Q_ref, 0, 1)."""
    return _clip01(exit_congestion / q_ref)


def _compute_visibility_risk(visibility_m: float, v_ref: float) -> float:
    """r_V = clip(1 - V / V_ref, 0, 1)."""
    return _clip01(1.0 - (visibility_m / v_ref))


def calculate_ersi(
    measurements: ERSIMeasurements,
    config: Optional[ERSIConfig] = None,
) -> ERSIResult:
    """Calculate the Evacuation Route Safety Index (ERSI) from route measurements.

    Order of checks:
      1. Validate provided numerical inputs and structural route validity (INVALID_INPUT).
      2. Enforce hard route feasibility from ``is_feasible`` / ``validation_summary`` (INFEASIBLE).
      3. Enforce completeness of all required components (INSUFFICIENT_DATA).
      4. Compute normalized risks r_i in [0, 1] and weighted geometric aggregation
         ERSI = 100 * prod((1 - r_i) ** w_i) in [0, 100] (FEASIBLE).
    """
    cfg = config if config is not None else ERSIConfig()
    prov = dict(measurements.provenance)
    prov.setdefault("weight_status", cfg.weight_status)
    prov.setdefault("formula", "ERSI = 100 * prod((1 - r_i) ** w_i)")

    # 1. Validate structural route input errors from PathValidationSummary (RC01/RC02)
    invalid_reasons: List[str] = []
    vs = measurements.validation_summary
    if vs is not None:
        prov["route_checks_total"] = vs.total_checks
        prov["route_checks_failed"] = vs.failed_checks
        for chk in vs.results:
            if chk.status == PathCheckStatus.FAIL and chk.check_id in ("RC01_NON_EMPTY", "RC02_FINITE_COORDS"):
                invalid_reasons.append(f"{chk.check_id}: {chk.reason}")

    # Validate any supplied numerical measurement for finiteness and physical domain
    route_len = measurements.route_length_m
    if route_len is None and vs is not None and vs.path_length > 0.0:
        route_len = vs.path_length

    if route_len is not None:
        if not _is_valid_number(route_len) or float(route_len) < 0.0:
            invalid_reasons.append(f"route_length_m must be finite and >= 0, got {route_len!r}")
    if measurements.shortest_feasible_length_m is not None:
        if not _is_valid_number(measurements.shortest_feasible_length_m) or float(measurements.shortest_feasible_length_m) <= 0.0:
            invalid_reasons.append(
                f"shortest_feasible_length_m must be finite and > 0, got {measurements.shortest_feasible_length_m!r}"
            )
    if measurements.min_clearance_m is not None:
        if not _is_valid_number(measurements.min_clearance_m) or float(measurements.min_clearance_m) < 0.0:
            invalid_reasons.append(f"min_clearance_m must be finite and >= 0, got {measurements.min_clearance_m!r}")
    if measurements.max_density_ped_per_m2 is not None:
        if not _is_valid_number(measurements.max_density_ped_per_m2) or float(measurements.max_density_ped_per_m2) < 0.0:
            invalid_reasons.append(
                f"max_density_ped_per_m2 must be finite and >= 0, got {measurements.max_density_ped_per_m2!r}"
            )
    if measurements.exit_congestion is not None:
        if not _is_valid_number(measurements.exit_congestion) or float(measurements.exit_congestion) < 0.0:
            invalid_reasons.append(f"exit_congestion must be finite and >= 0, got {measurements.exit_congestion!r}")
    if measurements.visibility_m is not None:
        if not _is_valid_number(measurements.visibility_m) or float(measurements.visibility_m) < 0.0:
            invalid_reasons.append(f"visibility_m must be finite and >= 0, got {measurements.visibility_m!r}")

    if invalid_reasons:
        return ERSIResult(
            status=ERSIStatus.INVALID_INPUT,
            ersi=None,
            formula_version=cfg.formula_version,
            config=cfg,
            reasons=tuple(invalid_reasons),
            provenance=MappingProxyType(prov),
        )

    # 2. Hard route feasibility gate (reusing route_checks.py PathValidationSummary)
    infeasible_reasons: List[str] = list(measurements.infeasibility_reasons)
    is_infeasible = False
    if measurements.is_feasible is False:
        is_infeasible = True
        if not infeasible_reasons:
            infeasible_reasons.append("Route explicitly marked infeasible (is_feasible=False).")
    if vs is not None and not vs.is_valid:
        is_infeasible = True
        for chk in vs.results:
            if chk.status == PathCheckStatus.FAIL:
                infeasible_reasons.append(f"{chk.check_id}: {chk.reason}")

    if is_infeasible:
        return ERSIResult(
            status=ERSIStatus.INFEASIBLE,
            ersi=None,
            formula_version=cfg.formula_version,
            config=cfg,
            reasons=tuple(infeasible_reasons),
            provenance=MappingProxyType(prov),
        )

    # 3. Missing-data check — NEVER silently substitute zero or renormalize weights
    missing: List[str] = []
    if "detour" in cfg.required_components:
        if route_len is None or measurements.shortest_feasible_length_m is None:
            missing.append("detour")
    if "clearance" in cfg.required_components and measurements.min_clearance_m is None:
        missing.append("clearance")
    if "crowd_density" in cfg.required_components and measurements.max_density_ped_per_m2 is None:
        missing.append("crowd_density")
    if "exit_congestion" in cfg.required_components and measurements.exit_congestion is None:
        missing.append("exit_congestion")
    if "visibility" in cfg.required_components and measurements.visibility_m is None:
        missing.append("visibility")

    if missing:
        return ERSIResult(
            status=ERSIStatus.INSUFFICIENT_DATA,
            ersi=None,
            formula_version=cfg.formula_version,
            config=cfg,
            missing_components=tuple(missing),
            reasons=(f"Missing required ERSI components: {', '.join(missing)}",),
            provenance=MappingProxyType(prov),
        )

    # 4. Compute normalized risk components & weighted geometric aggregation
    breakdowns: Dict[str, ERSIComponentBreakdown] = {}
    product = 1.0

    for comp in cfg.required_components:
        w = float(cfg.weights[comp])
        if comp == "detour":
            assert route_len is not None and measurements.shortest_feasible_length_m is not None
            r_val = _compute_detour_risk(float(route_len), float(measurements.shortest_feasible_length_m), float(cfg.max_detour_ratio))
            raw_v: Any = {"route_length_m": float(route_len), "shortest_feasible_length_m": float(measurements.shortest_feasible_length_m)}
            unit = cfg.max_detour_unit
            thresh = float(cfg.max_detour_ratio)
        elif comp == "clearance":
            assert measurements.min_clearance_m is not None
            r_val = _compute_clearance_risk(float(measurements.min_clearance_m), float(cfg.safe_clearance_m))
            raw_v = float(measurements.min_clearance_m)
            unit = cfg.clearance_unit
            thresh = float(cfg.safe_clearance_m)
        elif comp == "crowd_density":
            assert measurements.max_density_ped_per_m2 is not None
            r_val = _compute_crowd_density_risk(float(measurements.max_density_ped_per_m2), float(cfg.critical_density_ped_per_m2))
            raw_v = float(measurements.max_density_ped_per_m2)
            unit = cfg.density_unit
            thresh = float(cfg.critical_density_ped_per_m2)
        elif comp == "exit_congestion":
            assert measurements.exit_congestion is not None
            r_val = _compute_exit_congestion_risk(float(measurements.exit_congestion), float(cfg.exit_congestion_ref))
            raw_v = float(measurements.exit_congestion)
            unit = cfg.exit_congestion_unit
            thresh = float(cfg.exit_congestion_ref)
        elif comp == "visibility":
            assert measurements.visibility_m is not None
            r_val = _compute_visibility_risk(float(measurements.visibility_m), float(cfg.visibility_ref_m))
            raw_v = float(measurements.visibility_m)
            unit = cfg.visibility_unit
            thresh = float(cfg.visibility_ref_m)
        else:  # pragma: no cover
            raise ValueError(f"Unsupported ERSI component: {comp}")

        r_val = min(r_val, float(cfg.risk_cap))
        safety_factor = 1.0 - r_val
        weighted_factor = 1.0 if w == 0.0 else (0.0 if safety_factor <= 0.0 else safety_factor ** w)
        product *= weighted_factor

        breakdowns[comp] = ERSIComponentBreakdown(
            name=comp,
            raw_value=raw_v,
            unit=unit,
            threshold=thresh,
            normalized_risk=r_val,
            safety_factor=safety_factor,
            weight=w,
            weighted_factor=weighted_factor,
        )

    ersi_score = max(0.0, min(100.0, 100.0 * product))
    return ERSIResult(
        status=ERSIStatus.FEASIBLE,
        ersi=ersi_score,
        formula_version=cfg.formula_version,
        config=cfg,
        components=MappingProxyType(breakdowns),
        missing_components=(),
        reasons=(),
        provenance=MappingProxyType(prov),
    )


def evaluate_route_ersi(
    path: Sequence[Tuple[float, float]],
    *,
    shortest_feasible_length_m: Optional[float] = None,
    min_clearance_m: Optional[float] = None,
    max_density_ped_per_m2: Optional[float] = None,
    exit_congestion: Optional[float] = None,
    visibility_m: Optional[float] = None,
    world_bounds: Optional[Tuple[float, float, float, float]] = None,
    obstacles: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    target_exit: Optional[Tuple[float, float]] = None,
    exit_tolerance: float = 1.5,
    max_step_distance: float = 5.0,
    min_static_clearance: float = 0.3,
    config: Optional[ERSIConfig] = None,
    provenance: Optional[Mapping[str, Any]] = None,
) -> ERSIResult:
    """Validate a candidate route via ``route_checks.validate_evacuation_path`` and compute ERSI.

    Reuses the 13 deterministic geometric checks in ``route_checks.py`` directly
    without duplicating route-validation logic.
    """
    summary = validate_evacuation_path(
        path,
        world_bounds=world_bounds,
        obstacles=obstacles,
        target_exit=target_exit,
        exit_tolerance=exit_tolerance,
        max_step_distance=max_step_distance,
        min_static_clearance=min_static_clearance,
    )
    measurements = ERSIMeasurements(
        route_length_m=summary.path_length if summary.path_length > 0.0 else None,
        shortest_feasible_length_m=shortest_feasible_length_m,
        min_clearance_m=min_clearance_m,
        max_density_ped_per_m2=max_density_ped_per_m2,
        exit_congestion=exit_congestion,
        visibility_m=visibility_m,
        validation_summary=summary,
        provenance=dict(provenance or {}),
    )
    return calculate_ersi(measurements, config=config)


__all__ = [
    "DEFAULT_ERSI_FORMULA_VERSION",
    "ERSI_COMPONENT_NAMES",
    "PROVISIONAL_DEFAULT_WEIGHTS",
    "PROVISIONAL_WEIGHT_STATUS",
    "ERSIComponentBreakdown",
    "ERSIConfig",
    "ERSIMeasurements",
    "ERSIResult",
    "ERSIStatus",
    "calculate_ersi",
    "evaluate_route_ersi",
]
