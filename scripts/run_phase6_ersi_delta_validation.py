"""Phase 6: Controlled Experimental Validation of ERSI and Delta Score.

Uses ONLY real GenEvac geometry (`Building`, `WalkableArea`, `Obstacle`, `Wall`, `Exit`),
authoritative `SimulationEngine` + `SocialForceEvacuationBaseline`, `route_checks.py`,
`ersi.py`, and `delta_score.py`.

Never modifies ERSI formulas, weights, or thresholds; provisional equal weights (0.2 each)
and explicit clear-air visibility provenance (no smoke model in simulator) are recorded
transparently in every output artifact.

Outputs written to: ``data/processed/real_world/reports/phase6_ersi_validation/``
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from genevac.environment.geometry import LineSegment, Point, Rectangle, WallAlignment
from genevac.environment.models import Building, Exit, Obstacle, WalkableArea, Wall
from genevac.metrics import (
    ERSIConfig,
    ERSIMeasurements,
    ERSIStatus,
    MetricDirection,
    calculate_area_density,
    calculate_ersi,
    calculate_ersi_delta,
    calculate_geometric_path_length,
    compare_multiple_metrics,
    evaluate_route_ersi,
    validate_evacuation_path,
)
from genevac.pedestrian.models import PedestrianState
from genevac.prediction.sfm import SFMConfig, SocialForceEvacuationBaseline


OUT_DIR = Path("data/processed/real_world/reports/phase6_ersi_validation")


def _build_hall(
    width: float = 16.0,
    height: float = 10.0,
    obstacles: Sequence[Obstacle] = (),
    building_id: str = "phase6_hall",
) -> Building:
    area = WalkableArea(id="hall", bounds=Rectangle(0.0, 0.0, width, height))
    exit_y0 = height / 2.0 - 1.0
    exit_y1 = height / 2.0 + 1.0
    walls = [
        Wall(id="w_top", start=Point(0.0, 0.0), end=Point(width, 0.0), alignment=WallAlignment.POSITIVE),
        Wall(id="w_bot", start=Point(0.0, height), end=Point(width, height), alignment=WallAlignment.NEGATIVE),
        Wall(id="w_left", start=Point(0.0, 0.0), end=Point(0.0, height), alignment=WallAlignment.POSITIVE),
        Wall(id="w_right_top", start=Point(width, 0.0), end=Point(width, exit_y0), alignment=WallAlignment.NEGATIVE),
        Wall(id="w_right_bot", start=Point(width, exit_y1), end=Point(width, height), alignment=WallAlignment.NEGATIVE),
    ]
    ex = Exit(
        id="exit_east",
        segment=LineSegment(Point(width, exit_y0), Point(width, exit_y1)),
        width=2.0,
        boundary="right",
        connected_area_id="hall",
    )
    return Building(
        id=building_id,
        width=width,
        height=height,
        walkable_areas=[area],
        walls=walls,
        obstacles=list(obstacles),
        exits=[ex],
    )


def _point_to_box_distance(px: float, py: float, box: Tuple[float, float, float, float]) -> float:
    x0, y0, x1, y1 = box
    cx = max(x0, min(px, x1))
    cy = max(y0, min(py, y1))
    return math.hypot(px - cx, py - cy)


def _min_path_clearance_to_boxes_and_walls(
    path: Sequence[Tuple[float, float]],
    world_bounds: Tuple[float, float, float, float],
    obstacle_boxes: Sequence[Tuple[float, float, float, float]],
    samples_per_seg: int = 20,
) -> Tuple[float, float]:
    """Compute (min_obstacle_clearance_m, min_wall_clearance_m) along polyline segments."""
    min_x, min_y, max_x, max_y = world_bounds
    min_obs = float("inf")
    min_wall = float("inf")
    for i in range(len(path) - 1):
        x1, y1 = path[i]
        x2, y2 = path[i + 1]
        for k in range(samples_per_seg + 1):
            frac = k / float(samples_per_seg)
            px = x1 + (x2 - x1) * frac
            py = y1 + (y2 - y1) * frac
            # Distance to exterior walls (excluding open east exit aperture at x=max_x, y in [4,6])
            d_top = abs(py - min_y)
            d_bot = abs(max_y - py)
            d_left = abs(px - min_x)
            d_right = abs(max_x - px) if not (4.0 <= py <= 6.0) else float("inf")
            min_wall = min(min_wall, d_top, d_bot, d_left, d_right)
            for box in obstacle_boxes:
                min_obs = min(min_obs, _point_to_box_distance(px, py, box))
    return (min_obs if math.isfinite(min_obs) else min_wall), min_wall


def _local_route_density(
    path: Sequence[Tuple[float, float]],
    ped_positions: Sequence[Tuple[float, float]],
    corridor_half_width_m: float = 2.0,
) -> float:
    """Measure maximum local pedestrian density (ped/m^2) in square windows along route waypoints."""
    max_rho = 0.0
    for wx, wy in path:
        box = (wx - corridor_half_width_m, wy - corridor_half_width_m, wx + corridor_half_width_m, wy + corridor_half_width_m)
        rho = calculate_area_density(ped_positions, box)
        if rho > max_rho:
            max_rho = rho
    return max_rho


# ---------------------------------------------------------------------------
# Experiment 1 — Controlled Route Comparison
# ---------------------------------------------------------------------------
def run_experiment_1_route_comparison() -> Dict[str, Any]:
    """Compare alternative feasible routes under identical building, crowd, and seed."""
    # Central narrow pillar at [6.5, 8.5] x [4.2, 5.8]; crowd concentrated near center y in [3.0, 7.0]
    obs = Obstacle(id="center_pillar", bounds=Rectangle(6.5, 4.2, 2.0, 1.6))
    obs_boxes = [(6.5, 4.2, 8.5, 5.8)]
    bounds = (0.0, 0.0, 16.0, 10.0)
    target_exit = (16.0, 5.0)

    rng = np.random.default_rng(42)
    # 16 pedestrians concentrated in the central corridor (x in [5.5, 11.5], y in [3.2, 6.8])
    crowd_positions: List[Tuple[float, float]] = []
    while len(crowd_positions) < 16:
        px = float(rng.uniform(5.5, 11.5))
        py = float(rng.uniform(3.2, 6.8))
        if not (6.2 <= px <= 8.8 and 3.9 <= py <= 6.1):
            crowd_positions.append((px, py))

    # Exit congestion = pedestrians within 2.5m of east exit (identical building/crowd)
    exit_queue = float(sum(1 for px, py in crowd_positions if math.hypot(px - 16.0, py - 5.0) <= 2.5))

    # Route A: Shortest feasible route hugging the central pillar through the crowded center
    route_a = [(1.5, 5.0), (5.5, 4.0), (9.5, 4.0), (13.0, 4.6), (15.5, 5.0)]
    # Route B: Wider north perimeter detour (longer, much higher clearance, avoids central crowd)
    route_b = [(1.5, 5.0), (4.5, 1.5), (9.0, 1.5), (13.0, 2.2), (15.5, 5.0)]

    len_a = calculate_geometric_path_length(route_a)
    len_b = calculate_geometric_path_length(route_b)
    l_min = min(len_a, len_b)

    cfg = ERSIConfig()  # Provisional equal weights (0.2 each)

    def _eval_route(name: str, path: List[Tuple[float, float]], visibility_m: float | None) -> Tuple[Any, Dict[str, Any]]:
        min_obs_c, min_wall_c = _min_path_clearance_to_boxes_and_walls(path, bounds, obs_boxes)
        min_c = min(min_obs_c, min_wall_c)
        rho_max = _local_route_density(path, crowd_positions, corridor_half_width_m=2.0)
        res = evaluate_route_ersi(
            path,
            shortest_feasible_length_m=l_min,
            min_clearance_m=min_c,
            max_density_ped_per_m2=rho_max,
            exit_congestion=exit_queue,
            visibility_m=visibility_m,
            world_bounds=bounds,
            obstacles=obs_boxes,
            target_exit=target_exit,
            # Route A intentionally tests a tight 0.20 m squeeze corridor below the 0.30 m default
            min_static_clearance=0.15,
            config=cfg,
            provenance={
                "route_name": name,
                "visibility_protocol": (
                    "explicit_clear_air_reference_10m_no_smoke_model" if visibility_m is not None else "omitted_unmeasured"
                ),
            },
        )
        return res, {
            "route_name": name,
            "route_length_m": round(calculate_geometric_path_length(path), 4),
            "shortest_feasible_length_m": round(l_min, 4),
            "min_obstacle_clearance_m": round(min_obs_c, 4),
            "min_wall_clearance_m": round(min_wall_c, 4),
            "min_clearance_m": round(min_c, 4),
            "max_local_density_ped_per_m2": round(rho_max, 4),
            "exit_congestion_peds": exit_queue,
            "visibility_m": visibility_m,
            "ersi_result": res.to_dict(),
        }

    res_a, rec_a = _eval_route("Route_A_Short_Crowded_Narrow", route_a, visibility_m=10.0)
    res_b, rec_b = _eval_route("Route_B_Detour_Wide_Clear", route_b, visibility_m=10.0)
    res_c, rec_c = _eval_route("Route_B_Missing_Visibility", route_b, visibility_m=None)

    delta_ab = compare_multiple_metrics(
        [
            {"metric_name": "ERSI", "baseline_ersi": res_a, "candidate_ersi": res_b},
            {
                "metric_name": "route_length",
                "baseline_value": rec_a["route_length_m"],
                "candidate_value": rec_b["route_length_m"],
                "unit": "m",
                "directionality": MetricDirection.LOWER_IS_BETTER,
            },
            {
                "metric_name": "min_clearance",
                "baseline_value": rec_a["min_clearance_m"],
                "candidate_value": rec_b["min_clearance_m"],
                "unit": "m",
                "directionality": MetricDirection.HIGHER_IS_BETTER,
            },
            {
                "metric_name": "max_local_density",
                "baseline_value": rec_a["max_local_density_ped_per_m2"],
                "candidate_value": rec_b["max_local_density_ped_per_m2"],
                "unit": "ped/m^2",
                "directionality": MetricDirection.LOWER_IS_BETTER,
            },
        ],
        metadata={"baseline": "Route_A_Short_Crowded_Narrow", "candidate": "Route_B_Detour_Wide_Clear"},
    )

    return {
        "experiment": "Experiment 1 — Controlled Route Comparison",
        "controlled_constants": {
            "building_dimensions_m": [16.0, 10.0],
            "obstacle_box": obs_boxes[0],
            "pedestrian_count": len(crowd_positions),
            "seed": 42,
            "visibility_note": "Simulator has no smoke model; Routes A & B use explicit clear-air reference 10.0m, and Route C omits visibility to verify INSUFFICIENT_DATA.",
        },
        "routes": [rec_a, rec_b, rec_c],
        "delta_route_b_vs_route_a": delta_ab.to_dict(),
        "finding": {
            "shortest_route_is_safest": bool(res_a.ersi is not None and res_b.ersi is not None and res_a.ersi >= res_b.ersi),
            "route_a_ersi": res_a.ersi,
            "route_b_ersi": res_b.ersi,
            "delta_ersi_b_minus_a": delta_ab.comparisons["ERSI"].raw_delta,
            "missing_visibility_status": res_c.status.value,
        },
    }


# ---------------------------------------------------------------------------
# Experiment 2 — Obstacle and Clearance Sensitivity
# ---------------------------------------------------------------------------
def run_experiment_2_clearance_sensitivity() -> Dict[str, Any]:
    """Vary obstacle clearance across 4 controlled levels including an infeasible collision."""
    bounds = (0.0, 0.0, 16.0, 10.0)
    target_exit = (16.0, 5.0)
    # Fixed straight evacuation path along y = 5.0 from x = 2.0 to x = 15.5
    path = [(2.0, 5.0), (6.0, 5.0), (10.0, 5.0), (14.0, 5.0), (15.5, 5.0)]
    path_len = calculate_geometric_path_length(path)
    cfg = ERSIConfig()

    # Obstacle [7.0, 9.0] x [y_top, y_top + 1.5] shifted closer to y = 5.0:
    # Clearance = y_top - 5.0 for y_top > 5.0, and intersecting when y_top = 4.2
    configs = [
        ("clearance_1.20m_wide", (7.0, 6.20, 9.0, 7.70)),
        ("clearance_0.60m_moderate", (7.0, 5.60, 9.0, 7.10)),
        ("clearance_0.25m_tight", (7.0, 5.25, 9.0, 6.75)),
        ("clearance_0.00m_infeasible_collision", (7.0, 4.20, 9.0, 5.70)),
    ]

    records: List[Dict[str, Any]] = []
    ersi_objs = []
    for label, box in configs:
        # Scenario 3 intentionally tests tight 0.25 m clearance (< 0.30 m default) while
        # Scenario 4 collides directly (0.00 m -> RC08 & RC12 FAIL -> INFEASIBLE).
        summary = validate_evacuation_path(
            path, world_bounds=bounds, obstacles=[box], target_exit=target_exit, min_static_clearance=0.15
        )
        min_obs_c, min_wall_c = _min_path_clearance_to_boxes_and_walls(path, bounds, [box])
        min_c = min(min_obs_c, min_wall_c)
        res = evaluate_route_ersi(
            path,
            shortest_feasible_length_m=path_len,
            min_clearance_m=min_c,
            max_density_ped_per_m2=0.5,
            exit_congestion=2.0,
            visibility_m=10.0,
            world_bounds=bounds,
            obstacles=[box],
            target_exit=target_exit,
            min_static_clearance=0.15,
            config=cfg,
            provenance={"scenario": label, "visibility_protocol": "explicit_clear_air_reference_10m_no_smoke_model"},
        )
        ersi_objs.append(res)
        records.append(
            {
                "scenario": label,
                "obstacle_box": list(box),
                "route_checks_valid": summary.is_valid,
                "route_checks_failed": summary.failed_checks,
                "min_obstacle_clearance_m": round(min_obs_c, 4),
                "min_wall_clearance_m": round(min_wall_c, 4),
                "clearance_risk": (
                    round(res.components["clearance"].normalized_risk, 4)
                    if "clearance" in res.components
                    else None
                ),
                "ersi_status": res.status.value,
                "ersi": round(res.ersi, 4) if res.ersi is not None else None,
                "reasons": list(res.reasons),
            }
        )

    delta_wide_to_tight = calculate_ersi_delta(ersi_objs[0], ersi_objs[2])
    delta_wide_to_infeasible = calculate_ersi_delta(ersi_objs[0], ersi_objs[3])

    feasible_risks = [r["clearance_risk"] for r in records[:3]]
    feasible_ersis = [r["ersi"] for r in records[:3]]

    return {
        "experiment": "Experiment 2 — Obstacle and Clearance Sensitivity",
        "scenarios": records,
        "delta_tight_vs_wide": delta_wide_to_tight.to_dict(),
        "delta_infeasible_vs_wide": delta_wide_to_infeasible.to_dict(),
        "verification": {
            "clearance_risk_monotonically_increases": bool(feasible_risks[0] < feasible_risks[1] < feasible_risks[2]),
            "ersi_monotonically_decreases": bool(feasible_ersis[0] > feasible_ersis[1] > feasible_ersis[2]),
            "infeasible_route_has_no_numeric_ersi": bool(records[3]["ersi_status"] == "INFEASIBLE" and records[3]["ersi"] is None),
            "delta_against_infeasible_is_not_comparable": bool(delta_wide_to_infeasible.status.value == "NOT_COMPARABLE"),
        },
    }


# ---------------------------------------------------------------------------
# Experiment 3 — Crowd Density Sensitivity (Real SFM Evacuation Simulations)
# ---------------------------------------------------------------------------
def _spawn_controlled_crowd(n_peds: int, seed: int = 42) -> List[PedestrianState]:
    rng = np.random.default_rng(seed)
    peds: List[PedestrianState] = []
    attempts = 0
    while len(peds) < n_peds and attempts < 5000:
        attempts += 1
        x = float(rng.uniform(1.2, 6.5))
        y = float(rng.uniform(1.0, 9.0))
        if all(math.hypot(x - p.position.x, y - p.position.y) >= 0.72 for p in peds):
            peds.append(
                PedestrianState(
                    id=f"p{len(peds) + 1}",
                    position=Point(x, y),
                    target_exit_id="exit_east",
                    radius=0.3,
                )
            )
    return peds


def run_experiment_3_crowd_density_sensitivity() -> Dict[str, Any]:
    """Run controlled SFM evacuation simulations across N = 4, 10, 20, 32 pedestrians."""
    obs = Obstacle(id="pillar", bounds=Rectangle(8.5, 4.0, 1.5, 2.0))
    obs_boxes = [(8.5, 4.0, 10.0, 6.0)]
    bounds = (0.0, 0.0, 16.0, 10.0)
    target_exit = (16.0, 5.0)
    building = _build_hall(width=16.0, height=10.0, obstacles=[obs], building_id="phase6_crowd_hall")

    # Reference evaluation route from west center around pillar to east exit
    eval_route = [(2.0, 5.0), (6.0, 3.0), (10.5, 3.0), (13.8, 4.2), (15.5, 5.0)]
    route_len = calculate_geometric_path_length(eval_route)
    min_obs_c, min_wall_c = _min_path_clearance_to_boxes_and_walls(eval_route, bounds, obs_boxes)
    min_c = min(min_obs_c, min_wall_c)
    cfg = ERSIConfig()

    pop_levels = (4, 10, 20, 32)
    runs: List[Dict[str, Any]] = []
    ersi_by_n: Dict[int, Any] = {}

    for n_peds in pop_levels:
        peds = _spawn_controlled_crowd(n_peds, seed=42)
        sfm = SocialForceEvacuationBaseline(
            building, peds, config=SFMConfig(dt_s=0.1, max_steps=600), seed=42
        )
        m = sfm.run()
        trajs = sfm.trajectories  # agent_id -> list[TrajectoryObservation]

        # Group observed positions by step_index to measure actual peak route density & peak exit queue
        by_step: Dict[int, List[Tuple[float, float]]] = {}
        for obs_list in trajs.values():
            for o in obs_list:
                by_step.setdefault(int(o.step_index), []).append((float(o.x), float(o.y)))

        peak_route_density = 0.0
        peak_exit_queue = 0
        for pts in by_step.values():
            rho = _local_route_density(eval_route, pts, corridor_half_width_m=2.0)
            if rho > peak_route_density:
                peak_route_density = rho
            q = sum(1 for px, py in pts if math.hypot(px - 16.0, py - 5.0) <= 2.5)
            if q > peak_exit_queue:
                peak_exit_queue = q

        ersi_res = evaluate_route_ersi(
            eval_route,
            shortest_feasible_length_m=route_len,
            min_clearance_m=min_c,
            max_density_ped_per_m2=peak_route_density,
            exit_congestion=float(peak_exit_queue),
            visibility_m=10.0,
            world_bounds=bounds,
            obstacles=obs_boxes,
            target_exit=target_exit,
            config=cfg,
            provenance={
                "population": n_peds,
                "seed": 42,
                "visibility_protocol": "explicit_clear_air_reference_10m_no_smoke_model",
            },
        )
        ersi_by_n[n_peds] = ersi_res
        runs.append(
            {
                "pedestrian_count": n_peds,
                "evacuated_count": m.evacuated_count,
                "remaining_count": m.remaining_count,
                "evacuation_completion_time_s": round(m.total_evacuation_time_s, 3),
                "throughput_ped_per_s": round(m.throughput_ped_per_s, 4),
                "collision_events": m.collision_events,
                "wall_obstacle_violations": m.wall_obstacle_violations,
                "peak_route_density_ped_per_m2": round(peak_route_density, 4),
                "peak_exit_queue_peds": peak_exit_queue,
                "density_risk": round(ersi_res.components["crowd_density"].normalized_risk, 4),
                "exit_congestion_risk": round(ersi_res.components["exit_congestion"].normalized_risk, 4),
                "ersi_status": ersi_res.status.value,
                "ersi": round(ersi_res.ersi, 4) if ersi_res.ersi is not None else None,
            }
        )

    # Delta Scores vs N=4 baseline
    deltas_vs_n4: Dict[str, Any] = {}
    base_run = runs[0]
    for r in runs[1:]:
        n = r["pedestrian_count"]
        deltas_vs_n4[f"N{n}_vs_N4"] = compare_multiple_metrics(
            [
                {"metric_name": "ERSI", "baseline_ersi": ersi_by_n[4], "candidate_ersi": ersi_by_n[n]},
                {
                    "metric_name": "evacuation_time",
                    "baseline_value": base_run["evacuation_completion_time_s"],
                    "candidate_value": r["evacuation_completion_time_s"],
                    "unit": "s",
                    "directionality": MetricDirection.LOWER_IS_BETTER,
                },
                {
                    "metric_name": "peak_route_density",
                    "baseline_value": base_run["peak_route_density_ped_per_m2"],
                    "candidate_value": r["peak_route_density_ped_per_m2"],
                    "unit": "ped/m^2",
                    "directionality": MetricDirection.LOWER_IS_BETTER,
                },
                {
                    "metric_name": "collision_events",
                    "baseline_value": base_run["collision_events"],
                    "candidate_value": r["collision_events"],
                    "unit": "count",
                    "directionality": MetricDirection.LOWER_IS_BETTER,
                },
            ],
            metadata={"baseline": "N=4", "candidate": f"N={n}"},
        ).to_dict()

    return {
        "experiment": "Experiment 3 — Crowd Density Sensitivity (Real SFM Evacuation Simulations)",
        "controlled_constants": {
            "building_id": building.id,
            "dimensions_m": [16.0, 10.0],
            "obstacle_box": obs_boxes[0],
            "seed": 42,
            "sfm_dt_s": 0.1,
            "visibility_note": "Explicit clear-air reference 10.0m (no smoke model in simulator).",
        },
        "population_runs": runs,
        "deltas_vs_N4": deltas_vs_n4,
        "verification": {
            "density_increases_from_N4_to_N32": bool(runs[-1]["peak_route_density_ped_per_m2"] > runs[0]["peak_route_density_ped_per_m2"]),
            "exit_queue_increases_from_N4_to_N32": bool(runs[-1]["peak_exit_queue_peds"] > runs[0]["peak_exit_queue_peds"]),
            "ersi_decreases_from_N4_to_N32": bool(runs[-1]["ersi"] < runs[0]["ersi"]),
        },
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    exp1 = run_experiment_1_route_comparison()
    exp2 = run_experiment_2_clearance_sensitivity()
    exp3 = run_experiment_3_crowd_density_sensitivity()

    (OUT_DIR / "phase6_experiment1_route_comparison.json").write_text(
        json.dumps(exp1, indent=2, allow_nan=False), encoding="utf-8"
    )
    (OUT_DIR / "phase6_experiment2_clearance_sensitivity.json").write_text(
        json.dumps(exp2, indent=2, allow_nan=False), encoding="utf-8"
    )
    (OUT_DIR / "phase6_experiment3_crowd_density_sensitivity.json").write_text(
        json.dumps(exp3, indent=2, allow_nan=False), encoding="utf-8"
    )

    # Write concise Markdown summary
    md_lines = [
        "# Phase 6 — ERSI & Delta Score Controlled Experimental Validation",
        "",
        "**Weights & Thresholds Status:** `PROVISIONAL_NOT_EMPIRICALLY_CALIBRATED` (equal weights `0.2` each; formulas unchanged).",
        "**Visibility Provenance:** Simulator has no smoke/visibility model; clear-air reference `10.0 m` is passed explicitly for controlled experiments, and missing visibility is verified separately to return `INSUFFICIENT_DATA`.",
        "",
        "## Experiment 1 — Controlled Route Comparison",
        f"- **Route A (Short, Narrow, Crowded):** length = `{exp1['routes'][0]['route_length_m']} m`, clearance = `{exp1['routes'][0]['min_clearance_m']} m`, density = `{exp1['routes'][0]['max_local_density_ped_per_m2']} ped/m^2` → **ERSI = `{exp1['finding']['route_a_ersi']:.2f}`**",
        f"- **Route B (Wider Perimeter Detour):** length = `{exp1['routes'][1]['route_length_m']} m`, clearance = `{exp1['routes'][1]['min_clearance_m']} m`, density = `{exp1['routes'][1]['max_local_density_ped_per_m2']} ped/m^2` → **ERSI = `{exp1['finding']['route_b_ersi']:.2f}`**",
        f"- **Delta ERSI (Route B − Route A):** **`{exp1['finding']['delta_ersi_b_minus_a']:+.2f}`** (longer, wider, less-crowded detour scores higher than the shortest route).",
        f"- **Route C (Missing visibility):** status = **`{exp1['finding']['missing_visibility_status']}`** (`ersi = None`).",
        "",
        "## Experiment 2 — Obstacle & Clearance Sensitivity",
        "| Scenario | Min Obstacle Clearance (m) | Clearance Risk | ERSI Status | ERSI |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in exp2["scenarios"]:
        md_lines.append(
            f"| {r['scenario']} | {r['min_obstacle_clearance_m']} | {r['clearance_risk']} | {r['ersi_status']} | {r['ersi']} |"
        )
    md_lines += [
        "",
        f"- **Delta ERSI (tight vs wide):** `{exp2['delta_tight_vs_wide']['raw_delta']:+.2f}`",
        f"- **Delta ERSI (infeasible vs wide):** `{exp2['delta_infeasible_vs_wide']['status']}` (blocked from numeric delta)",
        "",
        "## Experiment 3 — Crowd Density Sensitivity (Real SFM Simulations, Seed 42)",
        "| Pop (N) | Evac Time (s) | Collisions | Peak Route Density (ped/m^2) | Peak Exit Queue | Density Risk | Queue Risk | ERSI |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in exp3["population_runs"]:
        md_lines.append(
            f"| {r['pedestrian_count']} | {r['evacuation_completion_time_s']} | {r['collision_events']} | "
            f"{r['peak_route_density_ped_per_m2']} | {r['peak_exit_queue_peds']} | {r['density_risk']} | "
            f"{r['exit_congestion_risk']} | **{r['ersi']}** |"
        )
    (OUT_DIR / "phase6_ersi_delta_validation_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(json.dumps({
        "exp1_finding": exp1["finding"],
        "exp2_verification": exp2["verification"],
        "exp3_verification": exp3["verification"],
        "exp3_runs": exp3["population_runs"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
