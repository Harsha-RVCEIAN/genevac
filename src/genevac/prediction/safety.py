"""Prediction-level trajectory safety wrapper for GenEvac-Sentinel.

Wraps complete predicted trajectories (``TrajectoryPrediction`` or
``MultiTrajectoryPrediction``) without altering the existing movement-command
behavior of ``CollisionAvoidanceSafetyLayer``.

Key guarantees:
- Always preserves ``raw_prediction`` untouched alongside ``safe_prediction``.
- Checks every trajectory segment ``p[k-1] -> p[k]`` (not just the final point),
  including walkable-area membership, wall/obstacle segment intersection, and
  dynamic neighbor clearance over each time interval using ONLY historical
  snapshot observations.
- Never invents a fake "safe" result when geometry is missing or unsupported:
  returns ``safety_evaluated=False`` with an explicit ``unsupported_reason``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

from genevac.prediction.controller import (
    CollisionAvoidanceSafetyLayer,
    _continuous_segment_min_distance,
)
from genevac.prediction.data_contract import (
    PredictedPosition,
    TrajectoryPrediction,
    TrajectorySnapshot,
)
from genevac.prediction.interfaces import PredictionContext


@dataclass(frozen=True)
class TrajectorySafetyViolation:
    """Structured record of a single step-level safety violation and correction."""

    step_index: int
    timestamp: float
    violation_type: str
    raw_position: Tuple[float, float]
    adjusted_position: Tuple[float, float]
    correction_magnitude_m: float
    details: str = ""


@dataclass(frozen=True)
class SafeTrajectoryResult:
    """Result of applying trajectory-level safety checks and corrections.

    Preserves ``raw_prediction`` unmodified so evaluators can report raw and
    safety-adjusted accuracy side by side.
    """

    raw_prediction: TrajectoryPrediction
    safe_prediction: TrajectoryPrediction
    safety_evaluated: bool
    unsupported_reason: Optional[str] = None
    is_raw_safe: Optional[bool] = None
    is_adjusted_safe: Optional[bool] = None
    interventions_applied: int = 0
    total_correction_m: float = 0.0
    max_correction_m: float = 0.0
    mean_correction_m: float = 0.0
    wall_obstacle_violations: int = 0
    walkable_violations: int = 0
    neighbor_violations: int = 0
    violations: Tuple[TrajectorySafetyViolation, ...] = ()


def _segment_intersects_box(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    box: Tuple[float, float, float, float],
    margin: float = 0.0,
) -> bool:
    """Liang-Barsky continuous segment vs expanded AABB intersection test."""
    min_x, min_y, max_x, max_y = (
        box[0] - margin,
        box[1] - margin,
        box[2] + margin,
        box[3] + margin,
    )
    x1, y1 = p1
    x2, y2 = p2
    dx = x2 - x1
    dy = y2 - y1
    t0, t1 = 0.0, 1.0
    for p_val, q_val in (
        (-dx, x1 - min_x),
        (dx, max_x - x1),
        (-dy, y1 - min_y),
        (dy, max_y - y1),
    ):
        if abs(p_val) < 1e-12:
            if q_val < 0.0:
                return False
        else:
            r = q_val / p_val
            if p_val < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


class TrajectorySafetyAdapter:
    """Applies static and dynamic safety constraints to complete predicted trajectories.

    Supports:
    - Authoritative ``genevac.environment.models.Building`` (via authoritative
      ``is_position_in_walkable_space`` and ``check_collision`` from
      ``genevac.simulation.movement``).
    - Legacy ``genevac.environment.EnvironmentMap`` (via ``is_walkable`` and
      continuous segment-box obstacle checks).
    - Dynamic neighbor clearance checks derived strictly from historical
      ``snapshot.trajectories`` (never using future observations).
    """

    def __init__(
        self,
        safety_layer: Optional[CollisionAvoidanceSafetyLayer] = None,
        hard_margin_m: float = 0.05,
        default_radius_m: float = 0.3,
    ) -> None:
        self.safety_layer = safety_layer
        self.hard_margin_m = (
            float(safety_layer.hard_margin_m)
            if safety_layer is not None
            else float(hard_margin_m)
        )
        self.default_radius_m = float(default_radius_m)

    @staticmethod
    def _classify_environment(environment: Any) -> str:
        """Identify supported environment geometry type without importing heavy modules."""
        if environment is None:
            return "none"
        # Authoritative Building has walkable_areas, walls, exits
        if (
            hasattr(environment, "walkable_areas")
            and hasattr(environment, "walls")
            and hasattr(environment, "exits")
        ):
            return "building"
        # Legacy EnvironmentMap has is_walkable(x, y, radius), width, height, obstacles
        if (
            callable(getattr(environment, "is_walkable", None))
            and hasattr(environment, "width")
            and hasattr(environment, "height")
            and hasattr(environment, "obstacles")
        ):
            return "environment_map"
        return "unsupported"

    @staticmethod
    def _extract_historical_neighbors(
        snapshot: TrajectorySnapshot,
        agent_id: str,
    ) -> List[Tuple[str, float, float, float, float, float]]:
        """Extract (id, x, y, vx, vy, t_last) for neighbors using ONLY snapshot history."""
        ref_t = float(snapshot.current_timestamp)
        neighbors: List[Tuple[str, float, float, float, float, float]] = []
        for aid, seq in snapshot.trajectories.items():
            if aid == agent_id or not seq:
                continue
            valid = [o for o in seq if o.timestamp <= ref_t + 1e-9]
            if not valid:
                continue
            last = valid[-1]
            if ref_t - float(last.timestamp) > 1.5:
                continue
            vx, vy = 0.0, 0.0
            if len(valid) >= 2:
                prev = valid[-2]
                dt = float(last.timestamp) - float(prev.timestamp)
                if dt > 1e-6 and math.isfinite(dt):
                    vx = (float(last.x) - float(prev.x)) / dt
                    vy = (float(last.y) - float(prev.y)) / dt
                    if not (math.isfinite(vx) and math.isfinite(vy)):
                        vx, vy = 0.0, 0.0
            neighbors.append((aid, float(last.x), float(last.y), vx, vy, float(last.timestamp)))
        return neighbors

    def _check_static_segment(
        self,
        env_kind: str,
        environment: Any,
        start_xy: Tuple[float, float],
        end_xy: Tuple[float, float],
        radius: float,
        target_exit_obj: Any,
    ) -> Tuple[bool, Optional[str]]:
        """Verify continuous segment safety across walkable space, walls, and obstacles."""
        sx, sy = start_xy
        ex, ey = end_xy
        if not (math.isfinite(ex) and math.isfinite(ey)):
            return False, "non_finite"

        if env_kind == "building":
            from genevac.environment.geometry import Point
            from genevac.simulation.movement import (
                check_collision,
                is_position_in_walkable_space,
            )

            p0 = Point(sx, sy)
            p1 = Point(ex, ey)
            for frac in (0.25, 0.5, 0.75, 1.0):
                pt = Point(sx + (ex - sx) * frac, sy + (ey - sy) * frac)
                if not is_position_in_walkable_space(pt, radius, environment, target_exit_obj):
                    return False, "walkable_violation"
            if check_collision(p0, p1, radius, environment, target_exit_obj):
                return False, "wall_obstacle_collision"
            return True, None

        if env_kind == "environment_map":
            for frac in (0.25, 0.5, 0.75, 1.0):
                px = sx + (ex - sx) * frac
                py = sy + (ey - sy) * frac
                if not environment.is_walkable(px, py, radius=radius):
                    return False, "walkable_violation"
            for obs in environment.obstacles:
                if _segment_intersects_box((sx, sy), (ex, ey), obs.bounds, margin=radius):
                    return False, "wall_obstacle_collision"
            return True, None

        return False, "unsupported_geometry"

    def _check_dynamic_segment(
        self,
        start_xy: Tuple[float, float],
        end_xy: Tuple[float, float],
        t_start: float,
        t_end: float,
        radius: float,
        neighbors: Sequence[Tuple[str, float, float, float, float, float]],
    ) -> Tuple[bool, Optional[str]]:
        """Check continuous swept-segment clearance against linearly extrapolated neighbors."""
        if not neighbors:
            return True, None
        sx, sy = start_xy
        ex, ey = end_xy
        combined_r = 2.0 * radius
        for nid, nx0, ny0, nvx, nvy, nt0 in neighbors:
            dt0 = max(0.0, t_start - nt0)
            dt1 = max(0.0, t_end - nt0)
            nsx = nx0 + nvx * dt0
            nsy = ny0 + nvy * dt0
            nex = nx0 + nvx * dt1
            ney = ny0 + nvy * dt1
            d_min, _, _ = _continuous_segment_min_distance(
                sx, sy, ex, ey, nsx, nsy, nex, ney
            )
            if d_min < combined_r + self.hard_margin_m:
                return False, f"dynamic_neighbor_clearance:{nid}"
        return True, None

    def _find_safe_step(
        self,
        env_kind: str,
        environment: Any,
        start_xy: Tuple[float, float],
        raw_xy: Tuple[float, float],
        t_start: float,
        t_end: float,
        radius: float,
        target_exit_obj: Any,
        neighbors: Sequence[Tuple[str, float, float, float, float, float]],
    ) -> Tuple[Tuple[float, float], bool]:
        """Search speed-modulated and angularly deflected fallback targets for a safe step."""
        sx, sy = start_xy
        rx, ry = raw_xy
        dx = rx - sx
        dy = ry - sy
        dist = math.hypot(dx, dy)
        base_angle = math.atan2(dy, dx) if dist > 1e-9 else 0.0

        best_xy = start_xy
        best_cost = float("inf")
        found = False

        if dist > 1e-9:
            for frac in (1.0, 0.75, 0.5, 0.25):
                for deg in (0, 15, -15, 30, -30, 45, -45, 60, -60, 90, -90):
                    if frac == 1.0 and deg == 0:
                        continue
                    ang = base_angle + math.radians(deg)
                    cand_x = sx + math.cos(ang) * dist * frac
                    cand_y = sy + math.sin(ang) * dist * frac
                    s_ok, _ = self._check_static_segment(
                        env_kind, environment, start_xy, (cand_x, cand_y), radius, target_exit_obj
                    )
                    if not s_ok:
                        continue
                    d_ok, _ = self._check_dynamic_segment(
                        start_xy, (cand_x, cand_y), t_start, t_end, radius, neighbors
                    )
                    if not d_ok:
                        continue
                    cost = math.hypot(cand_x - rx, cand_y - ry)
                    if cost < best_cost:
                        best_cost = cost
                        best_xy = (cand_x, cand_y)
                        found = True

        if found:
            return best_xy, True

        # Fallback: hold current safe position if staying in place is valid
        s_hold, _ = self._check_static_segment(
            env_kind, environment, start_xy, start_xy, radius, target_exit_obj
        )
        d_hold, _ = self._check_dynamic_segment(
            start_xy, start_xy, t_start, t_end, radius, neighbors
        )
        return start_xy, (s_hold and d_hold)

    def apply(
        self,
        prediction: TrajectoryPrediction,
        snapshot: TrajectorySnapshot,
        context: Optional[PredictionContext] = None,
    ) -> SafeTrajectoryResult:
        """Validate and adjust a complete predicted trajectory while preserving raw output."""
        environment = context.environment if context is not None else (
            self.safety_layer.building if self.safety_layer is not None else None
        )
        env_kind = self._classify_environment(environment)
        if env_kind in ("none", "unsupported"):
            reason = (
                "No environment geometry provided in PredictionContext."
                if env_kind == "none"
                else f"Unsupported environment geometry type: {type(environment).__name__}."
            )
            return SafeTrajectoryResult(
                raw_prediction=prediction,
                safe_prediction=prediction,
                safety_evaluated=False,
                unsupported_reason=reason,
                is_raw_safe=None,
                is_adjusted_safe=None,
            )

        radius = context.pedestrian_radius if context is not None else self.default_radius_m
        target_exit_obj = None
        if context is not None and context.target_exit_id is not None:
            for ex in getattr(environment, "exits", ()):
                if getattr(ex, "id", None) == context.target_exit_id:
                    target_exit_obj = ex
                    break

        obs_seq = snapshot.trajectories.get(prediction.agent_id, ())
        if obs_seq:
            curr_xy = (float(obs_seq[-1].x), float(obs_seq[-1].y))
            curr_t = float(obs_seq[-1].timestamp)
        else:
            first_p = prediction.predictions[0]
            curr_xy = (float(first_p.x), float(first_p.y))
            curr_t = float(prediction.source_timestamp)

        neighbors = self._extract_historical_neighbors(snapshot, prediction.agent_id)

        adjusted_points: List[PredictedPosition] = []
        violations: List[TrajectorySafetyViolation] = []
        wall_obs_count = 0
        walkable_count = 0
        neighbor_count = 0
        all_adjusted_safe = True

        for idx, pred_pt in enumerate(prediction.predictions):
            raw_xy = (float(pred_pt.x), float(pred_pt.y))
            next_t = float(pred_pt.timestamp)

            s_ok, s_reason = self._check_static_segment(
                env_kind, environment, curr_xy, raw_xy, radius, target_exit_obj
            )
            d_ok, d_reason = self._check_dynamic_segment(
                curr_xy, raw_xy, curr_t, next_t, radius, neighbors
            )

            if s_ok and d_ok:
                adjusted_points.append(pred_pt)
                curr_xy = raw_xy
                curr_t = next_t
                continue

            if not s_ok:
                if s_reason == "walkable_violation":
                    walkable_count += 1
                else:
                    wall_obs_count += 1
                v_type = str(s_reason)
                v_details = f"Static segment violation ({s_reason})"
            else:
                neighbor_count += 1
                v_type = "dynamic_neighbor_clearance"
                v_details = str(d_reason or "dynamic_neighbor_clearance")

            safe_xy, step_is_safe = self._find_safe_step(
                env_kind,
                environment,
                curr_xy,
                raw_xy,
                curr_t,
                next_t,
                radius,
                target_exit_obj,
                neighbors,
            )
            if not step_is_safe:
                all_adjusted_safe = False

            corr_mag = math.hypot(safe_xy[0] - raw_xy[0], safe_xy[1] - raw_xy[1])
            violations.append(
                TrajectorySafetyViolation(
                    step_index=idx,
                    timestamp=next_t,
                    violation_type=v_type,
                    raw_position=raw_xy,
                    adjusted_position=safe_xy,
                    correction_magnitude_m=corr_mag,
                    details=v_details,
                )
            )
            adjusted_points.append(
                PredictedPosition(timestamp=next_t, x=safe_xy[0], y=safe_xy[1])
            )
            curr_xy = safe_xy
            curr_t = next_t

        safe_pred = TrajectoryPrediction(
            agent_id=prediction.agent_id,
            source_step_index=prediction.source_step_index,
            source_timestamp=prediction.source_timestamp,
            predictions=tuple(adjusted_points),
        )
        mags = [v.correction_magnitude_m for v in violations]
        total_corr = sum(mags)
        max_corr = max(mags) if mags else 0.0
        mean_corr = total_corr / len(mags) if mags else 0.0

        return SafeTrajectoryResult(
            raw_prediction=prediction,
            safe_prediction=safe_pred,
            safety_evaluated=True,
            unsupported_reason=None,
            is_raw_safe=(len(violations) == 0),
            is_adjusted_safe=all_adjusted_safe,
            interventions_applied=len(violations),
            total_correction_m=total_corr,
            max_correction_m=max_corr,
            mean_correction_m=mean_corr,
            wall_obstacle_violations=wall_obs_count,
            walkable_violations=walkable_count,
            neighbor_violations=neighbor_count,
            violations=tuple(violations),
        )

    def apply_to_samples(
        self,
        multi_prediction: Any,
        snapshot: TrajectorySnapshot,
        context: Optional[PredictionContext] = None,
    ) -> Tuple[SafeTrajectoryResult, ...]:
        """Apply trajectory safety checks to each sampled trajectory in a MultiTrajectoryPrediction."""
        return tuple(
            self.apply(sample_pred, snapshot, context=context)
            for sample_pred in multi_prediction.samples
        )


__all__ = [
    "TrajectorySafetyViolation",
    "SafeTrajectoryResult",
    "TrajectorySafetyAdapter",
]
