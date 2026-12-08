"""Independent geometric and quality evaluation metrics for Phase 4 MID safety validation.

All checks operate read-only on trajectories and the Phase 1 converted layout /
authoritative Building geometry. Never mutates predictions or simulation state,
and strictly distinguishes:
- Trajectory-level vs timestep-level geometric violations.
- Wall intersections vs static obstacle intersections vs boundary violations.
- Predicted-trajectory pedestrian collision risk (historical-extrapolation and
  simultaneous pairwise predicted-to-predicted) vs simulation collision events.
- Overall horizon distortion vs intervened-step correction magnitude.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from genevac.environment.models import Building
from genevac.metrics.trajectory import calculate_prediction_coverage
from genevac.prediction.controller import _continuous_segment_min_distance
from genevac.prediction.data_contract import TrajectoryPrediction, TrajectorySnapshot
from genevac.prediction.safety import _segment_intersects_box
from genevac.simulation.mid_layout_adapter import AdaptedMIDLayout


@dataclass(frozen=True)
class TrajectoryGeometryAudit:
    """Exact timestep-level and trajectory-level geometric audit of one predicted trajectory."""

    agent_id: str
    horizon: int
    wall_violation_steps: int
    obstacle_violation_steps: int
    boundary_violation_steps: int
    historical_neighbor_violation_steps: int
    any_geometric_violation_steps: int

    @property
    def has_wall_violation(self) -> bool:
        return self.wall_violation_steps > 0

    @property
    def has_obstacle_violation(self) -> bool:
        return self.obstacle_violation_steps > 0

    @property
    def has_boundary_violation(self) -> bool:
        return self.boundary_violation_steps > 0

    @property
    def has_historical_neighbor_violation(self) -> bool:
        return self.historical_neighbor_violation_steps > 0

    @property
    def has_any_static_violation(self) -> bool:
        return (
            self.wall_violation_steps > 0
            or self.obstacle_violation_steps > 0
            or self.boundary_violation_steps > 0
        )


@dataclass(frozen=True)
class TrajectoryDisplacementAudit:
    """Displacement statistics comparing a raw MID trajectory against its safety-corrected version."""

    agent_id: str
    horizon: int
    step_displacements_m: Tuple[float, ...]
    mean_displacement_all_steps_m: float
    mean_displacement_changed_steps_m: float
    max_displacement_m: float
    changed_steps: int
    is_changed: bool
    is_substantially_changed: bool
    substantial_threshold_m: float


def _point_in_open_exit_aperture(
    x: float,
    y: float,
    radius: float,
    building: Optional[Building],
) -> bool:
    """Return True if (x, y) crosses through an open exterior exit opening."""
    if building is None:
        return False
    eps = 1e-6
    for ex in building.exits:
        if not ex.is_open:
            continue
        sx, sy = float(ex.segment.start.x), float(ex.segment.start.y)
        ex_x, ex_y = float(ex.segment.end.x), float(ex.segment.end.y)
        if ex.boundary in ("left", "right"):
            y_min, y_max = min(sy, ex_y), max(sy, ex_y)
            if (y_min + radius - eps) <= y <= (y_max - radius + eps):
                if ex.boundary == "left" and x <= radius + eps:
                    return True
                if ex.boundary == "right" and x >= float(building.width) - radius - eps:
                    return True
        elif ex.boundary in ("top", "bottom"):
            x_min, x_max = min(sx, ex_x), max(sx, ex_x)
            if (x_min + radius - eps) <= x <= (x_max - radius + eps):
                if ex.boundary == "top" and y <= radius + eps:
                    return True
                if ex.boundary == "bottom" and y >= float(building.height) - radius - eps:
                    return True
    return False


def _segment_violates_boundary(
    start_xy: Tuple[float, float],
    end_xy: Tuple[float, float],
    width: float,
    height: float,
    radius: float,
    building: Optional[Building] = None,
) -> bool:
    """Return True if any sub-sample on segment [start_xy, end_xy] violates building exterior bounds."""
    sx, sy = start_xy
    ex, ey = end_xy
    eps = 1e-6
    for frac in (0.25, 0.5, 0.75, 1.0):
        px = sx + (ex - sx) * frac
        py = sy + (ey - sy) * frac
        if not (math.isfinite(px) and math.isfinite(py)):
            return True
        # Strictly outside outer building footprint [0, width] x [0, height]
        if px < -eps or px > width + eps or py < -eps or py > height + eps:
            return True
        # Within pedestrian radius of exterior perimeter (unless inside an open exit portal)
        if (
            px < radius - eps
            or px > width - radius + eps
            or py < radius - eps
            or py > height - radius + eps
        ):
            if not _point_in_open_exit_aperture(px, py, radius, building):
                return True
    return False


def _extract_historical_neighbors(
    snapshot: TrajectorySnapshot,
    agent_id: str,
) -> List[Tuple[str, float, float, float, float, float]]:
    """Mirror TrajectorySafetyAdapter's strictly historical neighbor extraction."""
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


def audit_trajectory_geometry(
    prediction: TrajectoryPrediction,
    snapshot: TrajectorySnapshot,
    adapted_layout: AdaptedMIDLayout,
    *,
    building: Optional[Building] = None,
    pedestrian_radius_m: float = 0.3,
    hard_margin_m: float = 0.05,
    min_pedestrian_separation_m: Optional[float] = None,
) -> TrajectoryGeometryAudit:
    """Independently classify wall, obstacle, boundary, and historical-neighbor violations.

    Uses the exact Phase 1 ``adapted_layout.environment_map`` AABBs split cleanly by
    ``adapted_layout.wall_ids`` vs ``adapted_layout.obstacle_ids`` so wall intersections
    and static obstacle intersections are never conflated.
    """
    env_map = adapted_layout.environment_map
    wall_id_set = set(adapted_layout.wall_ids)
    obstacle_id_set = set(adapted_layout.obstacle_ids)

    wall_boxes = [obs.bounds for obs in env_map.obstacles if obs.id in wall_id_set]
    obstacle_boxes = [obs.bounds for obs in env_map.obstacles if obs.id in obstacle_id_set]

    if not prediction.predictions:
        return TrajectoryGeometryAudit(
            agent_id=prediction.agent_id,
            horizon=0,
            wall_violation_steps=0,
            obstacle_violation_steps=0,
            boundary_violation_steps=0,
            historical_neighbor_violation_steps=0,
            any_geometric_violation_steps=0,
        )

    obs_seq = snapshot.trajectories.get(prediction.agent_id, ())
    if obs_seq:
        curr_xy = (float(obs_seq[-1].x), float(obs_seq[-1].y))
        curr_t = float(obs_seq[-1].timestamp)
    else:
        first_p = prediction.predictions[0]
        curr_xy = (float(first_p.x), float(first_p.y))
        curr_t = float(prediction.source_timestamp)

    neighbors = _extract_historical_neighbors(snapshot, prediction.agent_id)
    min_sep = 2.0 * pedestrian_radius_m + hard_margin_m
    if min_pedestrian_separation_m is not None:
        min_sep = max(min_sep, float(min_pedestrian_separation_m))

    wall_steps = 0
    obstacle_steps = 0
    boundary_steps = 0
    neighbor_steps = 0
    any_geo_steps = 0

    for pred_pt in prediction.predictions:
        next_xy = (float(pred_pt.x), float(pred_pt.y))
        next_t = float(pred_pt.timestamp)

        hit_wall = any(
            _segment_intersects_box(curr_xy, next_xy, box, margin=pedestrian_radius_m)
            for box in wall_boxes
        )
        hit_obs = any(
            _segment_intersects_box(curr_xy, next_xy, box, margin=pedestrian_radius_m)
            for box in obstacle_boxes
        )
        hit_bound = _segment_violates_boundary(
            curr_xy,
            next_xy,
            width=float(env_map.width),
            height=float(env_map.height),
            radius=pedestrian_radius_m,
            building=building,
        )

        hit_nbr = False
        for _, nx0, ny0, nvx, nvy, nt0 in neighbors:
            dt0 = max(0.0, curr_t - nt0)
            dt1 = max(0.0, next_t - nt0)
            d_min, _, _ = _continuous_segment_min_distance(
                curr_xy[0],
                curr_xy[1],
                next_xy[0],
                next_xy[1],
                nx0 + nvx * dt0,
                ny0 + nvy * dt0,
                nx0 + nvx * dt1,
                ny0 + nvy * dt1,
            )
            if d_min < min_sep:
                hit_nbr = True
                break

        if hit_wall:
            wall_steps += 1
        if hit_obs:
            obstacle_steps += 1
        if hit_bound:
            boundary_steps += 1
        if hit_nbr:
            neighbor_steps += 1
        if hit_wall or hit_obs or hit_bound:
            any_geo_steps += 1

        curr_xy = next_xy
        curr_t = next_t

    return TrajectoryGeometryAudit(
        agent_id=prediction.agent_id,
        horizon=len(prediction.predictions),
        wall_violation_steps=wall_steps,
        obstacle_violation_steps=obstacle_steps,
        boundary_violation_steps=boundary_steps,
        historical_neighbor_violation_steps=neighbor_steps,
        any_geometric_violation_steps=any_geo_steps,
    )


def audit_pairwise_predicted_collision_risk(
    predictions_by_agent: Mapping[str, TrajectoryPrediction],
    snapshot: TrajectorySnapshot,
    *,
    pedestrian_radius_m: float = 0.3,
    hard_margin_m: float = 0.05,
    timestamp_tolerance_s: float = 1e-4,
) -> Dict[str, Any]:
    """Measure simultaneous predicted-to-predicted pedestrian collision risk at one tick.

    Strictly operates on predicted trajectories (never simulation collision events).
    Two agents are in predicted collision risk at horizon step ``k`` if their matched
    timestamps align within ``timestamp_tolerance_s`` and the continuous minimum
    distance between their swept segments ``[k-1 -> k]`` is strictly less than
    ``2 * pedestrian_radius_m + hard_margin_m``.
    """
    agent_ids = sorted(predictions_by_agent.keys())
    min_sep = 2.0 * pedestrian_radius_m + hard_margin_m
    total_pairs = 0
    colliding_pairs = 0
    total_pair_steps = 0
    colliding_pair_steps = 0
    agents_with_risk: set[str] = set()
    agent_risk_steps: Dict[str, int] = {aid: 0 for aid in agent_ids}

    anchors: Dict[str, Tuple[float, float]] = {}
    for aid in agent_ids:
        seq = snapshot.trajectories.get(aid, ())
        if seq:
            anchors[aid] = (float(seq[-1].x), float(seq[-1].y))
        else:
            p0 = predictions_by_agent[aid].predictions[0]
            anchors[aid] = (float(p0.x), float(p0.y))

    for i in range(len(agent_ids)):
        aid_a = agent_ids[i]
        pred_a = predictions_by_agent[aid_a]
        for j in range(i + 1, len(agent_ids)):
            aid_b = agent_ids[j]
            pred_b = predictions_by_agent[aid_b]
            total_pairs += 1

            n_steps = min(len(pred_a.predictions), len(pred_b.predictions))
            prev_a = anchors[aid_a]
            prev_b = anchors[aid_b]
            pair_hit = False

            for k in range(n_steps):
                pa = pred_a.predictions[k]
                pb = pred_b.predictions[k]
                next_a = (float(pa.x), float(pa.y))
                next_b = (float(pb.x), float(pb.y))
                if abs(float(pa.timestamp) - float(pb.timestamp)) <= timestamp_tolerance_s:
                    total_pair_steps += 1
                    d_min, _, _ = _continuous_segment_min_distance(
                        prev_a[0], prev_a[1], next_a[0], next_a[1],
                        prev_b[0], prev_b[1], next_b[0], next_b[1],
                    )
                    if d_min < min_sep:
                        colliding_pair_steps += 1
                        pair_hit = True
                        agents_with_risk.add(aid_a)
                        agents_with_risk.add(aid_b)
                        agent_risk_steps[aid_a] += 1
                        agent_risk_steps[aid_b] += 1
                prev_a = next_a
                prev_b = next_b

            if pair_hit:
                colliding_pairs += 1

    return {
        "threshold_m": min_sep,
        "evaluated_agents": len(agent_ids),
        "agents_with_pairwise_risk": len(agents_with_risk),
        "agent_risk_steps": agent_risk_steps,
        "total_pairs": total_pairs,
        "colliding_pairs": colliding_pairs,
        "total_pair_steps": total_pair_steps,
        "colliding_pair_steps": colliding_pair_steps,
    }


def audit_trajectory_displacement(
    raw_prediction: TrajectoryPrediction,
    corrected_prediction: TrajectoryPrediction,
    *,
    substantial_threshold_m: float = 0.25,
    change_epsilon_m: float = 1e-6,
) -> TrajectoryDisplacementAudit:
    """Measure exact per-step Euclidean displacement between raw and corrected trajectories."""
    if raw_prediction.agent_id != corrected_prediction.agent_id:
        raise ValueError(
            f"Agent ID mismatch: raw={raw_prediction.agent_id!r}, corrected={corrected_prediction.agent_id!r}"
        )
    if len(raw_prediction.predictions) != len(corrected_prediction.predictions):
        raise ValueError(
            f"Horizon mismatch: raw={len(raw_prediction.predictions)}, corrected={len(corrected_prediction.predictions)}"
        )

    disps: List[float] = []
    for idx, (rp, cp) in enumerate(zip(raw_prediction.predictions, corrected_prediction.predictions)):
        if abs(float(rp.timestamp) - float(cp.timestamp)) > 1e-4:
            raise ValueError(
                f"Timestamp mismatch at step {idx}: raw={rp.timestamp}, corrected={cp.timestamp}"
            )
        rx, ry, cx, cy = float(rp.x), float(rp.y), float(cp.x), float(cp.y)
        if not (math.isfinite(rx) and math.isfinite(ry) and math.isfinite(cx) and math.isfinite(cy)):
            raise ValueError(f"Non-finite coordinates at step {idx}: raw=({rx},{ry}), corrected=({cx},{cy})")
        disps.append(math.hypot(cx - rx, cy - ry))

    changed = [d for d in disps if d > change_epsilon_m]
    max_d = max(disps) if disps else 0.0
    mean_all = (sum(disps) / len(disps)) if disps else 0.0
    mean_changed = (sum(changed) / len(changed)) if changed else 0.0

    return TrajectoryDisplacementAudit(
        agent_id=raw_prediction.agent_id,
        horizon=len(disps),
        step_displacements_m=tuple(disps),
        mean_displacement_all_steps_m=mean_all,
        mean_displacement_changed_steps_m=mean_changed,
        max_displacement_m=max_d,
        changed_steps=len(changed),
        is_changed=len(changed) > 0,
        is_substantially_changed=(max_d >= substantial_threshold_m),
        substantial_threshold_m=float(substantial_threshold_m),
    )


def evaluate_aligned_ground_truth_accuracy(
    prediction: TrajectoryPrediction,
    authoritative_positions_by_timestamp: Mapping[float, Tuple[float, float]],
    *,
    timestamp_tolerance_s: float = 1e-4,
) -> Optional[Dict[str, Any]]:
    """Compute simulator-relative ADE/FDE strictly against aligned genuine future observations.

    Returns ``None`` if no future predicted timestamps align with genuine authoritative
    observations (e.g., pedestrian already evacuated before the first predicted timestamp).
    Never uses predictions as ground truth and never labels simulator-relative accuracy
    as real-world forecasting accuracy.
    """
    if not authoritative_positions_by_timestamp or not prediction.predictions:
        return None

    gt_items = sorted(authoritative_positions_by_timestamp.items(), key=lambda kv: kv[0])
    errors: List[float] = []
    full_horizon_aligned = True

    for pred_pt in prediction.predictions:
        pt_t = float(pred_pt.timestamp)
        matched_xy: Optional[Tuple[float, float]] = None
        for gt_t, gt_xy in gt_items:
            if abs(gt_t - pt_t) <= timestamp_tolerance_s:
                matched_xy = gt_xy
                break
        if matched_xy is None:
            full_horizon_aligned = False
            continue
        errors.append(math.hypot(float(pred_pt.x) - matched_xy[0], float(pred_pt.y) - matched_xy[1]))

    if not errors:
        return None

    return {
        "aligned_steps": float(len(errors)),
        "horizon": float(len(prediction.predictions)),
        "prediction_coverage": calculate_prediction_coverage(len(errors), len(prediction.predictions)),
        "full_horizon_aligned": 1.0 if full_horizon_aligned else 0.0,
        "ade_m": sum(errors) / len(errors),
        "fde_m": errors[-1],
        "last_aligned_error_m": errors[-1],
        "full_horizon_fde_m": errors[-1] if full_horizon_aligned else None,
        "evaluation_basis": "simulator_relative_not_real_world",
    }


__all__ = [
    "TrajectoryDisplacementAudit",
    "TrajectoryGeometryAudit",
    "audit_pairwise_predicted_collision_risk",
    "audit_trajectory_displacement",
    "audit_trajectory_geometry",
    "evaluate_aligned_ground_truth_accuracy",
]
