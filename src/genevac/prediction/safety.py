"""Prediction-level trajectory safety wrapper for GenEvac-Sentinel.

Wraps complete predicted trajectories (``TrajectoryPrediction`` or
``MultiTrajectoryPrediction``) without altering the existing movement-command
behavior of ``CollisionAvoidanceSafetyLayer``.

Key guarantees:
- Always preserves ``raw_prediction`` untouched alongside ``safe_prediction``.
- Checks every trajectory segment ``p[k-1] -> p[k]`` (not just the final point),
  including walkable-area membership, wall intersection, static obstacle
  intersection, and dynamic neighbor clearance over each time interval using
  ONLY historical snapshot observations.
- Never invents a fake "safe" result when geometry is missing or invalid:
  returns ``safety_evaluated=False`` with an explicit ``unsupported_reason``.
- Records violation counts both BEFORE (raw) and AFTER (adjusted) correction,
  as well as unresolved violations when no feasible correction exists.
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
class SafetyConfig:
    """Configurable parameters for geometry-aware trajectory safety correction."""

    hard_margin_m: float = 0.05
    default_radius_m: float = 0.3
    min_pedestrian_separation_m: Optional[float] = None
    max_correction_distance_m: Optional[float] = None
    collision_tolerance_m: float = 0.0
    max_iterations: int = 3
    correction_strength: float = 1.0

    def __post_init__(self) -> None:
        if self.hard_margin_m < 0.0 or not math.isfinite(self.hard_margin_m):
            raise ValueError(f"hard_margin_m must be finite and >= 0, got {self.hard_margin_m}")
        if self.default_radius_m <= 0.0 or not math.isfinite(self.default_radius_m):
            raise ValueError(f"default_radius_m must be finite and > 0, got {self.default_radius_m}")
        if self.min_pedestrian_separation_m is not None and (
            self.min_pedestrian_separation_m <= 0.0 or not math.isfinite(self.min_pedestrian_separation_m)
        ):
            raise ValueError(f"min_pedestrian_separation_m must be finite and > 0, got {self.min_pedestrian_separation_m}")
        if self.max_correction_distance_m is not None and (
            self.max_correction_distance_m < 0.0 or not math.isfinite(self.max_correction_distance_m)
        ):
            raise ValueError(f"max_correction_distance_m must be finite and >= 0, got {self.max_correction_distance_m}")
        if self.collision_tolerance_m < 0.0 or not math.isfinite(self.collision_tolerance_m):
            raise ValueError(f"collision_tolerance_m must be finite and >= 0, got {self.collision_tolerance_m}")
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ValueError(f"max_iterations must be int >= 1, got {self.max_iterations}")
        if not (0.0 < self.correction_strength <= 1.0) or not math.isfinite(self.correction_strength):
            raise ValueError(f"correction_strength must be in (0, 1], got {self.correction_strength}")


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
    resolved: bool = True


@dataclass(frozen=True)
class SafeTrajectoryResult:
    """Result of applying trajectory-level safety checks and corrections.

    Preserves ``raw_prediction`` unmodified so evaluators can report raw and
    safety-adjusted accuracy side by side, along with before/after violation counts.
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
    # Phase 5 additive before/after breakdown fields
    raw_wall_violations: int = 0
    adjusted_wall_violations: int = 0
    raw_obstacle_violations: int = 0
    adjusted_obstacle_violations: int = 0
    raw_walkable_violations: int = 0
    adjusted_walkable_violations: int = 0
    raw_neighbor_violations: int = 0
    adjusted_neighbor_violations: int = 0
    unresolved_violations: int = 0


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


def _segment_distance_to_segment(
    a1: Tuple[float, float],
    a2: Tuple[float, float],
    b1: Tuple[float, float],
    b2: Tuple[float, float],
) -> float:
    """Minimum Euclidean distance between two 2D line segments a1-a2 and b1-b2."""
    # Check intersection via orientation
    def _orient(p: Tuple[float, float], q: Tuple[float, float], r: Tuple[float, float]) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    def _on_seg(p: Tuple[float, float], q: Tuple[float, float], r: Tuple[float, float]) -> bool:
        return (
            min(p[0], r[0]) - 1e-12 <= q[0] <= max(p[0], r[0]) + 1e-12
            and min(p[1], r[1]) - 1e-12 <= q[1] <= max(p[1], r[1]) + 1e-12
        )

    o1, o2 = _orient(a1, a2, b1), _orient(a1, a2, b2)
    o3, o4 = _orient(b1, b2, a1), _orient(b1, b2, a2)
    if (o1 * o2 < 0.0) and (o3 * o4 < 0.0):
        return 0.0
    if abs(o1) < 1e-12 and _on_seg(a1, b1, a2):
        return 0.0
    if abs(o2) < 1e-12 and _on_seg(a1, b2, a2):
        return 0.0
    if abs(o3) < 1e-12 and _on_seg(b1, a1, b2):
        return 0.0
    if abs(o4) < 1e-12 and _on_seg(b1, a2, b2):
        return 0.0

    def _pt_seg_dist(p: Tuple[float, float], s1: Tuple[float, float], s2: Tuple[float, float]) -> float:
        vx, vy = s2[0] - s1[0], s2[1] - s1[1]
        l2 = vx * vx + vy * vy
        if l2 < 1e-12:
            return math.hypot(p[0] - s1[0], p[1] - s1[1])
        t = max(0.0, min(1.0, ((p[0] - s1[0]) * vx + (p[1] - s1[1]) * vy) / l2))
        return math.hypot(p[0] - (s1[0] + t * vx), p[1] - (s1[1] + t * vy))

    return min(
        _pt_seg_dist(a1, b1, b2),
        _pt_seg_dist(a2, b1, b2),
        _pt_seg_dist(b1, a1, a2),
        _pt_seg_dist(b2, a1, a2),
    )


class TrajectorySafetyAdapter:
    """Applies static and dynamic safety constraints to complete predicted trajectories.

    Supports:
    - Authoritative ``genevac.environment.models.Building`` (distinguishing wall
      collisions, static obstacle collisions, and walkable-area violations).
    - Legacy ``genevac.environment.EnvironmentMap`` (via ``is_walkable`` and
      continuous segment-box obstacle checks).
    - Verified ``SceneLayoutRaster`` (only when ``has_valid_layout == True``).
    - Dynamic neighbor clearance & minimum pedestrian separation checks derived
      strictly from historical ``snapshot.trajectories`` (never future observations).
    """

    def __init__(
        self,
        safety_layer: Optional[CollisionAvoidanceSafetyLayer] = None,
        hard_margin_m: float = 0.05,
        default_radius_m: float = 0.3,
        *,
        config: Optional[SafetyConfig] = None,
        min_pedestrian_separation_m: Optional[float] = None,
        max_correction_distance_m: Optional[float] = None,
        collision_tolerance_m: float = 0.0,
        max_iterations: int = 3,
        correction_strength: float = 1.0,
    ) -> None:
        self.safety_layer = safety_layer
        if config is not None:
            self.config = config
        else:
            eff_margin = (
                float(safety_layer.hard_margin_m)
                if safety_layer is not None
                else float(hard_margin_m)
            )
            self.config = SafetyConfig(
                hard_margin_m=eff_margin,
                default_radius_m=float(default_radius_m),
                min_pedestrian_separation_m=min_pedestrian_separation_m,
                max_correction_distance_m=max_correction_distance_m,
                collision_tolerance_m=float(collision_tolerance_m),
                max_iterations=int(max_iterations),
                correction_strength=float(correction_strength),
            )
        self.hard_margin_m = self.config.hard_margin_m
        self.default_radius_m = self.config.default_radius_m

    @staticmethod
    def _classify_environment(environment: Any) -> Tuple[str, Optional[str]]:
        """Identify and validate supported environment geometry type."""
        if environment is None:
            return "none", "No environment geometry provided in PredictionContext."

        # Authoritative Building
        if (
            hasattr(environment, "walkable_areas")
            and hasattr(environment, "walls")
            and hasattr(environment, "exits")
        ):
            w = getattr(environment, "width", None)
            h = getattr(environment, "height", None)
            if (
                w is None
                or h is None
                or not (math.isfinite(float(w)) and math.isfinite(float(h)))
                or float(w) <= 0.0
                or float(h) <= 0.0
            ):
                return "invalid", f"Invalid Building dimensions: width={w!r}, height={h!r}."
            if not getattr(environment, "walkable_areas", None):
                return "invalid", "Invalid Building geometry: walkable_areas is empty."
            return "building", None

        # Legacy EnvironmentMap
        if (
            callable(getattr(environment, "is_walkable", None))
            and hasattr(environment, "width")
            and hasattr(environment, "height")
            and hasattr(environment, "obstacles")
        ):
            w = float(getattr(environment, "width", 0.0))
            h = float(getattr(environment, "height", 0.0))
            if not (math.isfinite(w) and math.isfinite(h) and w > 0.0 and h > 0.0):
                return "invalid", f"Invalid EnvironmentMap dimensions: width={w}, height={h}."
            return "environment_map", None

        # Verified SceneLayoutRaster (Phase 4 Prompt 2)
        if hasattr(environment, "has_valid_layout") and hasattr(environment, "sample_at_world_m"):
            if not bool(environment.has_valid_layout):
                reason = getattr(environment, "unavailable_reason", None) or (
                    "SceneLayoutRaster has no valid ground-truth geometry channels."
                )
                return "unsupported", str(reason)
            return "layout_raster", None

        return "unsupported", f"Unsupported environment geometry type: {type(environment).__name__}."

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
        """Verify continuous segment safety across obstacles, walls, and walkable space."""
        sx, sy = start_xy
        ex, ey = end_xy
        if not (math.isfinite(ex) and math.isfinite(ey)):
            return False, "non_finite"

        eff_radius = radius + self.config.collision_tolerance_m

        if env_kind == "building":
            from genevac.environment.geometry import Point
            from genevac.simulation.movement import (
                check_collision,
                is_position_in_walkable_space,
            )

            # 1. Explicit obstacle intersection check first so obstacle vs wall is distinct
            for obs in getattr(environment, "obstacles", ()):
                b = getattr(obs, "bounds", None)
                if b is not None:
                    if hasattr(b, "left") and hasattr(b, "right"):
                        box = (float(b.left), float(b.top), float(b.right), float(b.bottom))
                    else:
                        box = (float(b.min_x), float(b.min_y), float(b.max_x), float(b.max_y))
                    if _segment_intersects_box(start_xy, end_xy, box, margin=eff_radius):
                        return False, "obstacle_collision"

            # 2. Explicit wall intersection check
            for wall in getattr(environment, "walls", ()):
                ws = getattr(wall, "start", None)
                we = getattr(wall, "end", None)
                if ws is not None and we is not None:
                    d_wall = _segment_distance_to_segment(
                        start_xy, end_xy, (float(ws.x), float(ws.y)), (float(we.x), float(we.y))
                    )
                    if d_wall < eff_radius - 1e-9:
                        # Allow crossing if point is inside an open target exit aperture
                        p1 = Point(ex, ey)
                        if target_exit_obj is None or not is_position_in_walkable_space(
                            p1, radius, environment, target_exit_obj
                        ):
                            return False, "wall_collision"

            # 3. Walkable-space containment along segment
            for frac in (0.25, 0.5, 0.75, 1.0):
                pt = Point(sx + (ex - sx) * frac, sy + (ey - sy) * frac)
                if not is_position_in_walkable_space(pt, eff_radius, environment, target_exit_obj):
                    return False, "walkable_violation"

            # 4. Authoritative building collision check
            if check_collision(Point(sx, sy), Point(ex, ey), eff_radius, environment, target_exit_obj):
                return False, "wall_collision"
            return True, None

        if env_kind == "environment_map":
            for obs in environment.obstacles:
                if _segment_intersects_box((sx, sy), (ex, ey), obs.bounds, margin=eff_radius):
                    return False, "obstacle_collision"
            for frac in (0.25, 0.5, 0.75, 1.0):
                px = sx + (ex - sx) * frac
                py = sy + (ey - sy) * frac
                if not environment.is_walkable(px, py, radius=eff_radius):
                    return False, "walkable_violation"
            return True, None

        if env_kind == "layout_raster":
            for frac in (0.25, 0.5, 0.75, 1.0):
                px = sx + (ex - sx) * frac
                py = sy + (ey - sy) * frac
                q = environment.sample_at_world_m(px, py)
                if q.get("obstacles") is not None and q["obstacles"] >= 0.5:
                    return False, "obstacle_collision"
                if q.get("walkable") is not None and q["walkable"] < 0.5:
                    return False, "walkable_violation"
            return True, None

        return False, "unsupported_geometry"

    def _effective_min_separation(self, radius: float) -> float:
        base = 2.0 * radius + self.config.hard_margin_m
        if self.config.min_pedestrian_separation_m is not None:
            base = max(base, self.config.min_pedestrian_separation_m)
        return base + self.config.collision_tolerance_m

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
        min_sep = self._effective_min_separation(radius)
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
            if d_min < min_sep:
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
        """Bounded iterative search for minimal-deviation safe fallback step."""
        sx, sy = start_xy
        rx, ry = raw_xy
        dx = rx - sx
        dy = ry - sy
        dist = math.hypot(dx, dy)
        base_angle = math.atan2(dy, dx) if dist > 1e-9 else 0.0
        max_corr = self.config.max_correction_distance_m
        strength = self.config.correction_strength

        best_xy = start_xy
        best_cost = float("inf")
        found = False

        # Candidate search bounded by config.max_iterations (prevents infinite loops)
        angle_sets = (
            (0, 15, -15, 30, -30, 45, -45, 60, -60, 90, -90),
            (105, -105, 120, -120, 135, -135, 150, -150, 180),
            (7.5, -7.5, 22.5, -22.5, 37.5, -37.5, 52.5, -52.5),
        )
        step_scales = (1.0, 0.75, 0.5, 0.25)

        for it_idx in range(min(self.config.max_iterations, len(angle_sets))):
            angles = angle_sets[it_idx]
            search_dist = dist if dist > 1e-9 else max(radius, 0.3)
            for frac in step_scales:
                for deg in angles:
                    if it_idx == 0 and frac == 1.0 and deg == 0 and dist > 1e-9:
                        continue
                    ang = base_angle + math.radians(deg)
                    cand_x = sx + math.cos(ang) * search_dist * frac
                    cand_y = sy + math.sin(ang) * search_dist * frac
                    # Apply correction_strength blending toward raw_xy if < 1.0
                    if strength < 1.0:
                        cand_x = rx + strength * (cand_x - rx)
                        cand_y = ry + strength * (cand_y - ry)
                    corr = math.hypot(cand_x - rx, cand_y - ry)
                    if max_corr is not None and corr > max_corr + 1e-9:
                        continue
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
                    if corr < best_cost:
                        best_cost = corr
                        best_xy = (cand_x, cand_y)
                        found = True
            if found:
                break

        if found:
            return best_xy, True

        # Fallback: hold current safe position if within max_correction_distance_m
        hold_corr = math.hypot(sx - rx, sy - ry)
        if max_corr is None or hold_corr <= max_corr + 1e-9:
            s_hold, _ = self._check_static_segment(
                env_kind, environment, start_xy, start_xy, radius, target_exit_obj
            )
            d_hold, _ = self._check_dynamic_segment(
                start_xy, start_xy, t_start, t_end, radius, neighbors
            )
            return start_xy, (s_hold and d_hold)

        # No feasible correction within max_correction_distance_m
        return raw_xy, False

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
        env_kind, err_reason = self._classify_environment(environment)
        if env_kind in ("none", "unsupported", "invalid"):
            return SafeTrajectoryResult(
                raw_prediction=prediction,
                safe_prediction=prediction,
                safety_evaluated=False,
                unsupported_reason=err_reason,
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

        raw_wall = 0
        raw_obst = 0
        raw_walk = 0
        raw_nbr = 0
        adj_wall = 0
        adj_obst = 0
        adj_walk = 0
        adj_nbr = 0
        unresolved = 0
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
                    raw_walk += 1
                elif s_reason == "obstacle_collision":
                    raw_obst += 1
                else:
                    raw_wall += 1
                v_type = str(s_reason)
                v_details = f"Static segment violation ({s_reason})"
            if not d_ok:
                raw_nbr += 1
                if s_ok:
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

            # Re-verify adjusted step independently to count post-correction violations accurately
            post_s_ok, post_s_reason = self._check_static_segment(
                env_kind, environment, curr_xy, safe_xy, radius, target_exit_obj
            )
            post_d_ok, _ = self._check_dynamic_segment(
                curr_xy, safe_xy, curr_t, next_t, radius, neighbors
            )
            resolved = bool(step_is_safe and post_s_ok and post_d_ok)
            if not resolved:
                all_adjusted_safe = False
                unresolved += 1
                if not post_s_ok:
                    if post_s_reason == "walkable_violation":
                        adj_walk += 1
                    elif post_s_reason == "obstacle_collision":
                        adj_obst += 1
                    else:
                        adj_wall += 1
                if not post_d_ok:
                    adj_nbr += 1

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
                    resolved=resolved,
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
            wall_obstacle_violations=(raw_wall + raw_obst),
            walkable_violations=raw_walk,
            neighbor_violations=raw_nbr,
            violations=tuple(violations),
            raw_wall_violations=raw_wall,
            adjusted_wall_violations=adj_wall,
            raw_obstacle_violations=raw_obst,
            adjusted_obstacle_violations=adj_obst,
            raw_walkable_violations=raw_walk,
            adjusted_walkable_violations=adj_walk,
            raw_neighbor_violations=raw_nbr,
            adjusted_neighbor_violations=adj_nbr,
            unresolved_violations=unresolved,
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
    "SafetyConfig",
    "TrajectorySafetyViolation",
    "SafeTrajectoryResult",
    "TrajectorySafetyAdapter",
]
