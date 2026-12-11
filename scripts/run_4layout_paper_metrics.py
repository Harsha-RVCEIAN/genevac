"""Reproducible 4-Layout Paper Metrics, ERSI, Delta Score, Safety & Traceability Runner.

Executes genuine experiments across all four integrated Pavan procedural layouts:
  1. open_hall        (40m x 30m, 6 pillars, 2 exits)
  2. bottleneck       (40m x 20m, 2 chambers, 1.2m constriction, 1 exit)
  3. corridor_network (40m x 23m, T-junction, 1 doorway, 3 exits)
  4. multi_room       (30m x 27m, 4 flanking rooms + corridor, 4 doorways, 4 SpawnRegions, 2 exits)

Produces machine-readable CSV/JSON artifacts in results/layout_4family_benchmark/:
  - layout_sfm_ersi_metrics.csv
  - layout_delta_scores.csv
  - layout_safety_metrics.csv
  - layout_traceability.csv
  - layout_benchmark_metadata.json
"""

from __future__ import annotations

import csv
import datetime
import json
import math
from pathlib import Path
import random
import statistics
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from genevac.environment.generation.factory import LayoutFamily, generate_layout
from genevac.environment.geometry import Point
from genevac.metrics.delta_score import (
    MetricDirection,
    calculate_delta_score,
    calculate_ersi_delta,
)
from genevac.metrics.ersi import (
    ERSIConfig,
    ERSIMeasurements,
    calculate_ersi,
    evaluate_route_ersi,
)
from genevac.metrics.route_checks import calculate_geometric_path_length
from genevac.pedestrian.models import PedestrianState, Velocity2D
from genevac.prediction.adapter import SimulationTrajectoryAdapter
from genevac.prediction.data_contract import TrajectoryCategory, TrajectoryObservation
from genevac.prediction.evaluation import calculate_ade, calculate_fde
from genevac.prediction.interfaces import PredictionContext
from genevac.prediction.mid import EvacuationMIDPredictor
from genevac.prediction.mid_safety_metrics import (
    audit_pairwise_predicted_collision_risk,
    audit_trajectory_displacement,
    audit_trajectory_geometry,
    evaluate_aligned_ground_truth_accuracy,
)
from genevac.prediction.safety import SafetyConfig, TrajectorySafetyAdapter
from genevac.prediction.sfm import SFMConfig, SocialForceEvacuationBaseline
from genevac.simulation.engine import SimulationEngine
from genevac.simulation.mid_layout_adapter import MidLayoutCompatibilityError, convert_building_for_mid
from genevac.simulation.movement import (
    check_pedestrian_overlap,
    generate_deterministic_route,
    get_exit_midpoint,
    is_position_in_walkable_space,
)

OUT_DIR = PROJECT_ROOT / "results" / "layout_4family_benchmark"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_PATH = PROJECT_ROOT / "data" / "processed" / "real_world" / "checkpoints" / "eth_eth_loso_mid.pt"


def spawn_valid_population(
    building: Any,
    count: int,
    *,
    seed: int,
    radius: float = 0.3,
    desired_speed: float = 1.34,
) -> List[PedestrianState]:
    """Deterministically spawn *count* valid non-overlapping pedestrians respecting SpawnRegions."""
    rng = random.Random(seed)
    open_exits = [ex for ex in building.exits if ex.is_open]
    area_by_id = {a.id: a for a in building.walkable_areas}
    valid_srs = [sr for sr in getattr(building, "spawn_regions", []) if sr.walkable_area_id in area_by_id]
    sr_weights = [float(sr.weight) for sr in valid_srs]

    peds: List[PedestrianState] = []
    for _ in range(max(4000, count * 500)):
        if len(peds) >= count:
            break
        if valid_srs:
            sr = rng.choices(valid_srs, weights=sr_weights, k=1)[0]
            area = area_by_id[sr.walkable_area_id]
            b = sr.bounds
            margin = min(0.45, max(0.05, min(b.width, b.height) * 0.15))
        else:
            area = rng.choice(building.walkable_areas)
            b = area.bounds
            margin = min(0.50, max(0.35, min(b.width, b.height) * 0.2))
        if b.width <= 2.0 * margin or b.height <= 2.0 * margin:
            continue
        x = rng.uniform(b.left + margin, b.right - margin)
        y = rng.uniform(b.top + margin, b.bottom - margin)
        pt = Point(x, y)

        sorted_exits = sorted(
            open_exits,
            key=lambda ex: math.hypot(get_exit_midpoint(ex).x - x, get_exit_midpoint(ex).y - y),
        )
        chosen = None
        for ex in sorted_exits:
            if not is_position_in_walkable_space(pt, radius, building, target_exit=ex):
                continue
            if any(check_pedestrian_overlap(pt, radius, o.position, o.radius) for o in peds):
                break
            if generate_deterministic_route(building, pt, area.id, ex.id, radius=radius):
                chosen = ex
                break
        if chosen is None:
            continue
        peds.append(
            PedestrianState(
                id=f"ped_{len(peds) + 1}",
                position=pt,
                velocity=Velocity2D(0.0, 0.0),
                preferred_speed=desired_speed,
                radius=radius,
                target_exit_id=chosen.id,
                current_area_id=area.id,
            )
        )
    if len(peds) < count:
        raise RuntimeError(f"Spawned only {len(peds)}/{count} pedestrians in {building.id}")
    return peds


def _dist_point_to_segment(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _dist_point_to_box(px: float, py: float, box: Tuple[float, float, float, float]) -> float:
    cx = max(box[0], min(px, box[2]))
    cy = max(box[1], min(py, box[3]))
    return math.hypot(px - cx, py - cy)


def _min_route_clearance(route: Sequence[Tuple[float, float]], building: Any) -> float:
    obs_boxes = [
        (o.bounds.left, o.bounds.top, o.bounds.right, o.bounds.bottom)
        for o in building.obstacles
    ]
    min_c = float("inf")
    for idx in range(len(route) - 1):
        ax, ay = route[idx]
        bx, by = route[idx + 1]
        for s in range(11):
            frac = s / 10.0
            px = ax + (bx - ax) * frac
            py = ay + (by - ay) * frac
            for box in obs_boxes:
                min_c = min(min_c, _dist_point_to_box(px, py, box))
            for w in building.walls:
                d_w = _dist_point_to_segment(px, py, w.start.x, w.start.y, w.end.x, w.end.y)
                min_c = min(min_c, max(0.0, d_w - w.thickness / 2.0))
    return min_c if math.isfinite(min_c) else 1.0


def _route_peak_density_and_queue(
    route: Sequence[Tuple[float, float]],
    target_exit_xy: Tuple[float, float],
    trajs: Dict[str, Tuple[TrajectoryObservation, ...]],
    half_width_m: float = 2.0,
) -> Tuple[float, int]:
    by_step: Dict[int, List[Tuple[float, float]]] = {}
    for obs_list in trajs.values():
        for o in obs_list:
            by_step.setdefault(int(o.step_index), []).append((float(o.x), float(o.y)))

    route_len = calculate_geometric_path_length(route)
    corridor_area = max(1.0, route_len * 2.0 * half_width_m)
    peak_rho = 0.0
    peak_q = 0
    for pts in by_step.values():
        in_corr = 0
        q_cnt = 0
        for px, py in pts:
            d_route = min(
                _dist_point_to_segment(px, py, route[i][0], route[i][1], route[i + 1][0], route[i + 1][1])
                for i in range(len(route) - 1)
            )
            if d_route <= half_width_m:
                in_corr += 1
            if math.hypot(px - target_exit_xy[0], py - target_exit_xy[1]) <= 2.5:
                q_cnt += 1
        peak_rho = max(peak_rho, in_corr / corridor_area)
        peak_q = max(peak_q, q_cnt)
    return peak_rho, peak_q


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    seeds = (42, 43, 44)
    pop_sfm = 12
    ersi_cfg = ERSIConfig()

    sfm_rows: List[Dict[str, Any]] = []
    ersi_results_by_family: Dict[str, Any] = {}
    summary_by_family: Dict[str, Dict[str, float]] = {}

    for fam in LayoutFamily:
        outcome = generate_layout(fam, seed=42, validate=True, raise_on_error=True)
        bldg = outcome.building
        assert bldg is not None

        # Representative route from deepest walkable area center to nearest open exit
        area0 = bldg.walkable_areas[0]
        start_pt = Point(area0.bounds.left + area0.bounds.width * 0.25, area0.bounds.top + area0.bounds.height * 0.5)
        nearest_ex = min(
            [ex for ex in bldg.exits if ex.is_open],
            key=lambda ex: math.hypot(get_exit_midpoint(ex).x - start_pt.x, get_exit_midpoint(ex).y - start_pt.y),
        )
        route_pts = generate_deterministic_route(bldg, start_pt, area0.id, nearest_ex.id, radius=0.3)
        eval_route = [(float(start_pt.x), float(start_pt.y))] + [(float(p.x), float(p.y)) for p in route_pts]
        route_len = calculate_geometric_path_length(eval_route)
        shortest_direct = max(1.0, math.hypot(eval_route[-1][0] - eval_route[0][0], eval_route[-1][1] - eval_route[0][1]))
        min_c = _min_route_clearance(eval_route, bldg)
        ex_mid = get_exit_midpoint(nearest_ex)

        fam_clearances: List[float] = []
        fam_throughputs: List[float] = []
        fam_mean_evacs: List[float] = []
        fam_ersis: List[float] = []
        fam_wall_viols: List[float] = []
        fam_coll_steps: List[float] = []

        for seed in seeds:
            peds = spawn_valid_population(bldg, pop_sfm, seed=seed)
            sfm = SocialForceEvacuationBaseline(bldg, peds, config=SFMConfig(dt_s=0.1, max_steps=600), seed=seed)
            m = sfm.run()
            peak_rho, peak_q = _route_peak_density_and_queue(eval_route, (float(ex_mid.x), float(ex_mid.y)), sfm.trajectories)

            ersi_res = calculate_ersi(
                ERSIMeasurements(
                    route_length_m=route_len,
                    shortest_feasible_length_m=shortest_direct,
                    min_clearance_m=min_c,
                    max_density_ped_per_m2=peak_rho,
                    exit_congestion=float(peak_q),
                    visibility_m=10.0,
                    is_feasible=True,
                    provenance={"layout_family": fam.value, "seed": seed, "visibility_protocol": "clear_air_10m"},
                ),
                config=ersi_cfg,
            )
            assert ersi_res.ersi is not None
            if seed == 42:
                ersi_results_by_family[fam.value] = ersi_res

            fam_clearances.append(float(m.total_evacuation_time_s))
            fam_throughputs.append(float(m.throughput_ped_per_s))
            if m.mean_evacuation_time_s is not None:
                fam_mean_evacs.append(float(m.mean_evacuation_time_s))
            fam_ersis.append(float(ersi_res.ersi))
            fam_wall_viols.append(float(m.wall_obstacle_violations))
            fam_coll_steps.append(float(m.collision_events))

            sfm_rows.append({
                "layout_family": fam.value,
                "building_id": bldg.id,
                "width_m": bldg.width,
                "height_m": bldg.height,
                "seed": seed,
                "population": pop_sfm,
                "evacuated_count": m.evacuated_count,
                "completion_rate": round(m.evacuated_count / pop_sfm, 4),
                "clearance_time_s": round(m.total_evacuation_time_s, 3),
                "mean_evac_time_s": round(m.mean_evacuation_time_s, 3) if m.mean_evacuation_time_s is not None else "",
                "throughput_ped_per_s": round(m.throughput_ped_per_s, 4),
                "wall_obstacle_violations": m.wall_obstacle_violations,
                "collision_pair_timesteps": m.collision_events,
                "route_length_m": round(route_len, 3),
                "shortest_direct_m": round(shortest_direct, 3),
                "min_clearance_m": round(min_c, 3),
                "peak_route_density_ped_per_m2": round(peak_rho, 4),
                "peak_exit_queue_peds": peak_q,
                "visibility_m": 10.0,
                "r_detour": round(ersi_res.components["detour"].normalized_risk, 4),
                "r_clearance": round(ersi_res.components["clearance"].normalized_risk, 4),
                "r_density": round(ersi_res.components["crowd_density"].normalized_risk, 4),
                "r_exit_congestion": round(ersi_res.components["exit_congestion"].normalized_risk, 4),
                "r_visibility": round(ersi_res.components["visibility"].normalized_risk, 4),
                "ersi_score": round(ersi_res.ersi, 4),
                "ersi_status": ersi_res.status.value,
            })

        summary_by_family[fam.value] = {
            "clearance_mean": statistics.fmean(fam_clearances),
            "clearance_std": statistics.stdev(fam_clearances),
            "throughput_mean": statistics.fmean(fam_throughputs),
            "throughput_std": statistics.stdev(fam_throughputs),
            "mean_evac_mean": statistics.fmean(fam_mean_evacs) if fam_mean_evacs else float("nan"),
            "mean_evac_std": statistics.stdev(fam_mean_evacs) if len(fam_mean_evacs) > 1 else 0.0,
            "ersi_mean": statistics.fmean(fam_ersis),
            "ersi_std": statistics.stdev(fam_ersis),
            "wall_viol_mean": statistics.fmean(fam_wall_viols),
            "coll_steps_mean": statistics.fmean(fam_coll_steps),
        }

    # Delta Scores: compare bottleneck, corridor_network, multi_room vs open_hall baseline
    delta_rows: List[Dict[str, Any]] = []
    base_fam = LayoutFamily.OPEN_HALL.value
    base_sum = summary_by_family[base_fam]
    base_ersi = ersi_results_by_family[base_fam]

    for fam in (LayoutFamily.BOTTLENECK, LayoutFamily.CORRIDOR_NETWORK, LayoutFamily.MULTI_ROOM):
        c_sum = summary_by_family[fam.value]
        for mname, key, unit, direction in [
            ("clearance_time_mean_s", "clearance_mean", "s", MetricDirection.LOWER_IS_BETTER),
            ("throughput_mean_ped_per_s", "throughput_mean", "ped/s", MetricDirection.HIGHER_IS_BETTER),
            ("mean_evac_time_s", "mean_evac_mean", "s", MetricDirection.LOWER_IS_BETTER),
            ("ersi_3seed_mean", "ersi_mean", "score", MetricDirection.HIGHER_IS_BETTER),
        ]:
            dres = calculate_delta_score(
                mname,
                base_sum[key],
                c_sum[key],
                unit=unit,
                directionality=direction,
            )
            delta_rows.append({
                "baseline_layout": base_fam,
                "candidate_layout": fam.value,
                "metric_name": mname,
                "unit": unit,
                "directionality": direction.value,
                "baseline_value": round(dres.baseline_value, 4),
                "candidate_value": round(dres.candidate_value, 4),
                "raw_delta": round(dres.raw_delta, 4),
                "direction_aware_improvement": round(dres.direction_aware_improvement, 4),
                "relative_pct": round(dres.relative_percentage, 2) if dres.relative_percentage is not None else "NOT_DEFINED",
                "status": dres.status.value,
            })
        # Formal ERSI Delta (seed=42)
        edelta = calculate_ersi_delta(base_ersi, ersi_results_by_family[fam.value])
        delta_rows.append({
            "baseline_layout": base_fam,
            "candidate_layout": fam.value,
            "metric_name": "ersi_seed42_formal_delta",
            "unit": "score",
            "directionality": MetricDirection.HIGHER_IS_BETTER.value,
            "baseline_value": round(edelta.baseline_value, 4),
            "candidate_value": round(edelta.candidate_value, 4),
            "raw_delta": round(edelta.raw_delta, 4),
            "direction_aware_improvement": round(edelta.direction_aware_improvement, 4),
            "relative_pct": round(edelta.relative_percentage, 2) if edelta.relative_percentage is not None else "NOT_DEFINED",
            "status": edelta.status.value,
        })

    # Part 1 SimulationEngine + EvacuationMIDPredictor + CollisionAvoidanceSafetyLayer across all 4 layouts (N=10, 40 steps)
    safety_rows: List[Dict[str, Any]] = []
    predictor = EvacuationMIDPredictor.load_checkpoint(CKPT_PATH, device="cpu")
    safety_adapter = TrajectorySafetyAdapter(config=SafetyConfig(hard_margin_m=0.05, default_radius_m=0.3))

    for fam in LayoutFamily:
        bldg = generate_layout(fam, seed=42, validate=True, raise_on_error=True).building
        assert bldg is not None
        try:
            adapted = convert_building_for_mid(bldg)
        except MidLayoutCompatibilityError as exc:
            safety_rows.append({
                "layout_family": fam.value,
                "population": 10,
                "seed": 42,
                "total_trajectories": 0,
                "raw_wall_viol_trajs": "",
                "corrected_wall_viol_trajs": "",
                "raw_boundary_viol_trajs": "",
                "corrected_boundary_viol_trajs": "",
                "raw_hist_nbr_trajs": "",
                "corrected_hist_nbr_trajs": "",
                "raw_pairwise_colliding_pairs": "",
                "corrected_pairwise_colliding_pairs": "",
                "total_pairs": 0,
                "infeasible_trajs": "",
                "mean_disp_m": "",
                "raw_sim_rel_ade_m": "",
                "corrected_sim_rel_ade_m": "",
                "evaluation_basis": f"NOT_EVALUATED_UNSUPPORTED_ENVMAP: {type(exc).__name__} (non-rectangular T-junction void)",
            })
            continue
        peds = spawn_valid_population(bldg, 10, seed=42)
        engine = SimulationEngine(building=bldg, registry=peds, dt=0.1, observation_interval=0.4)
        adapter = SimulationTrajectoryAdapter(observation_interval=0.4, min_history_required=2, window_size=30)
        adapter.adapt_snapshot(engine.latest_snapshot)

        raw_wall = corr_wall = raw_bnd = corr_bnd = raw_nbr = corr_nbr = infeas = total_trajs = 0
        raw_pairs = corr_pairs = tot_pairs = 0
        disps: List[float] = []
        raw_ades: List[float] = []
        corr_ades: List[float] = []

        # Collect snapshots and authoritative ground truth across 40 steps
        snaps: List[Tuple[int, Any]] = []
        gt_positions: Dict[str, Dict[float, Tuple[float, float]]] = {}
        for p in engine.registry:
            gt_positions[p.id] = {0.0: (float(p.position.x), float(p.position.y))}
        for step_idx in range(1, 41):
            engine.step()
            t_s = round(engine.clock.timestamp, 6)
            for p in engine.registry:
                gt_positions.setdefault(p.id, {})[t_s] = (float(p.position.x), float(p.position.y))
            if step_idx % 4 == 0 and engine.latest_snapshot is not None:
                adapter.adapt_snapshot(engine.latest_snapshot)
                snap = adapter.buffer.get_snapshot(engine.clock.step_count, engine.clock.timestamp)
                if snap is not None:
                    snaps.append((step_idx, snap))

        for _, snap in snaps:
            raw_by_agent: Dict[str, Any] = {}
            corr_by_agent: Dict[str, Any] = {}
            for aid, seq in snap.trajectories.items():
                if len(seq) < 2:
                    continue
                multi = predictor.predict_samples(
                    snap, aid, k_samples=6, horizon=12, prediction_interval=0.1, seed=42
                )
                raw_pred = multi.mean_prediction
                ctx = PredictionContext(environment=adapted.environment_map, metadata={"snapshot": snap, "building": bldg})
                safe_res = safety_adapter.apply(raw_pred, snapshot=snap, context=ctx)
                corr_pred = safe_res.safe_prediction
                total_trajs += 1

                a_raw = audit_trajectory_geometry(raw_pred, snap, adapted, building=bldg)
                a_cor = audit_trajectory_geometry(corr_pred, snap, adapted, building=bldg)
                raw_wall += int(a_raw.has_wall_violation)
                corr_wall += int(a_cor.has_wall_violation)
                raw_bnd += int(a_raw.has_boundary_violation)
                corr_bnd += int(a_cor.has_boundary_violation)
                raw_nbr += int(a_raw.has_historical_neighbor_violation)
                corr_nbr += int(a_cor.has_historical_neighbor_violation)
                if safe_res.unresolved_violations > 0:
                    infeas += 1

                d_aud = audit_trajectory_displacement(raw_pred, corr_pred)
                disps.append(d_aud.mean_displacement_all_steps_m)

                g_raw = evaluate_aligned_ground_truth_accuracy(raw_pred, gt_positions.get(aid, {}))
                g_cor = evaluate_aligned_ground_truth_accuracy(corr_pred, gt_positions.get(aid, {}))
                if g_raw is not None and g_cor is not None:
                    raw_ades.append(float(g_raw["ade_m"]))
                    corr_ades.append(float(g_cor["ade_m"]))

                raw_by_agent[aid] = raw_pred
                corr_by_agent[aid] = corr_pred

            if len(raw_by_agent) >= 2:
                pr_raw = audit_pairwise_predicted_collision_risk(raw_by_agent, snap)
                pr_cor = audit_pairwise_predicted_collision_risk(corr_by_agent, snap)
                raw_pairs += int(pr_raw["colliding_pairs"])
                corr_pairs += int(pr_cor["colliding_pairs"])
                tot_pairs += int(pr_raw["total_pairs"])

        safety_rows.append({
            "layout_family": fam.value,
            "population": 10,
            "seed": 42,
            "total_trajectories": total_trajs,
            "raw_wall_viol_trajs": raw_wall,
            "corrected_wall_viol_trajs": corr_wall,
            "raw_boundary_viol_trajs": raw_bnd,
            "corrected_boundary_viol_trajs": corr_bnd,
            "raw_hist_nbr_trajs": raw_nbr,
            "corrected_hist_nbr_trajs": corr_nbr,
            "raw_pairwise_colliding_pairs": raw_pairs,
            "corrected_pairwise_colliding_pairs": corr_pairs,
            "total_pairs": tot_pairs,
            "infeasible_trajs": infeas,
            "mean_disp_m": round(statistics.fmean(disps), 4) if disps else 0.0,
            "raw_sim_rel_ade_m": round(statistics.fmean(raw_ades), 4) if raw_ades else "",
            "corrected_sim_rel_ade_m": round(statistics.fmean(corr_ades), 4) if corr_ades else "",
            "evaluation_basis": "simulator_relative_not_real_world",
        })

    # Traceability Matrix
    trace_rows = [
        {
            "trace_id": f"L4_SFM_ERSI_{fam.value}",
            "layout_family": fam.value,
            "experiment_id": "EXP_4LAYOUT_SFM_ERSI",
            "seeds": "42,43,44",
            "population": pop_sfm,
            "formula_used": "Clearance=step*0.1; Throughput=evac/T; ERSI=100*prod((1-r_i)^0.2)",
            "source_implementation": "src/genevac/prediction/sfm.py; src/genevac/metrics/ersi.py",
            "result_csv": "results/layout_4family_benchmark/layout_sfm_ersi_metrics.csv",
            "report_section": "Table 1 & Table 2 (4-Layout SFM & ERSI)",
            "status": "VERIFIED_PROVISIONAL_ERSI",
        }
        for fam in LayoutFamily
    ] + [
        {
            "trace_id": f"L4_DELTA_{fam.value}",
            "layout_family": fam.value,
            "experiment_id": "EXP_4LAYOUT_DELTA_VS_OPEN_HALL",
            "seeds": "42,43,44",
            "population": pop_sfm,
            "formula_used": "DeltaM = M_cand - M_base; I_M = +/-DeltaM; Pct = 100*DeltaM/|M_base|",
            "source_implementation": "src/genevac/metrics/delta_score.py::calculate_delta_score,calculate_ersi_delta",
            "result_csv": "results/layout_4family_benchmark/layout_delta_scores.csv",
            "report_section": "Table 3 (4-Layout Delta Score Comparison)",
            "status": "VERIFIED",
        }
        for fam in (LayoutFamily.BOTTLENECK, LayoutFamily.CORRIDOR_NETWORK, LayoutFamily.MULTI_ROOM)
    ] + [
        {
            "trace_id": f"L4_SAFETY_{fam.value}",
            "layout_family": fam.value,
            "experiment_id": "EXP_4LAYOUT_SAFETY_N10",
            "seeds": "42",
            "population": 10,
            "formula_used": "Wall/Bnd/Nbr segment-AABB & 2r+0.05m check before vs after safety layer",
            "source_implementation": "src/genevac/prediction/{safety.py,mid_safety_metrics.py}",
            "result_csv": "results/layout_4family_benchmark/layout_safety_metrics.csv",
            "report_section": "Table 4 (4-Layout Safety Layer Raw vs Corrected)",
            "status": "VERIFIED_SIM_RELATIVE",
        }
        for fam in LayoutFamily
    ]

    _write_csv(OUT_DIR / "layout_sfm_ersi_metrics.csv", sfm_rows)
    _write_csv(OUT_DIR / "layout_delta_scores.csv", delta_rows)
    _write_csv(OUT_DIR / "layout_safety_metrics.csv", safety_rows)
    _write_csv(OUT_DIR / "layout_traceability.csv", trace_rows)

    meta = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "seeds_sfm_ersi": list(seeds),
        "population_sfm_ersi": pop_sfm,
        "ersi_status": "PROVISIONAL_NOT_EMPIRICALLY_CALIBRATED",
        "ersi_visibility_reference_m": 10.0,
        "summary_by_family": {k: {sk: round(sv, 4) for sk, sv in v.items()} for k, v in summary_by_family.items()},
    }
    (OUT_DIR / "layout_benchmark_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("4LAYOUT_BENCHMARK_DONE:", len(sfm_rows), len(delta_rows), len(safety_rows), len(trace_rows))


if __name__ == "__main__":
    main()
