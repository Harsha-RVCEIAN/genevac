"""Resumable ERSI Calibration Study Runner (multiprocessing).

Derived from scripts/run_4layout_paper_metrics.py:
  - Same 4 layout families (open_hall, bottleneck, corridor_network, multi_room)
  - Same geometry seed 42
  - Same run-seed pattern (starting at 42)
  - Appends each completed run to results/ersi_calibration/runs.csv so runs can
    be resumed and already-present (family, N, seed) runs are skipped.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
import os
from pathlib import Path
import random
import statistics
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from genevac.environment.generation.factory import LayoutFamily, generate_layout
from genevac.environment.geometry import Point
from genevac.metrics.ersi import ERSIConfig, ERSIMeasurements, calculate_ersi
from genevac.metrics.route_checks import calculate_geometric_path_length
from genevac.pedestrian.models import PedestrianState, Velocity2D
from genevac.prediction.data_contract import TrajectoryObservation
from genevac.prediction.sfm import SFMConfig, SocialForceEvacuationBaseline
from genevac.simulation.movement import (
    check_pedestrian_overlap,
    generate_deterministic_route,
    get_exit_midpoint,
    is_position_in_walkable_space,
)

DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "ersi_calibration"

RUN_FIELDNAMES: List[str] = [
    "family",
    "N",
    "seed",
    "evacuated_count",
    "completion_rate",
    "clearance_time_s",
    "throughput",
    "wall_obstacle_violations",
    "collision_pair_timesteps",
    "route_length_m",
    "shortest_feasible_length_m",
    "min_clearance_m",
    "max_density_ped_per_m2",
    "exit_congestion",
    "r_detour",
    "r_clearance",
    "r_crowd_density",
    "r_exit_congestion",
    "ersi_score",
    "ersi_status",
]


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


def _local_peak_density_and_queue(
    target_exit_xy: Tuple[float, float],
    trajs: Dict[str, Tuple[TrajectoryObservation, ...]],
    local_radius_m: float = 1.0,
) -> Tuple[float, int]:
    """Compute peak local crowd density (within 1.0 m) and peak exit queue (within 2.5 m)."""
    by_step: Dict[int, List[Tuple[float, float]]] = {}
    for obs_list in trajs.values():
        for o in obs_list:
            by_step.setdefault(int(o.step_index), []).append((float(o.x), float(o.y)))

    r2 = local_radius_m * local_radius_m
    area_circle = math.pi * (local_radius_m ** 2)
    peak_rho = 0.0
    peak_q = 0
    for pts in by_step.values():
        n_pts = len(pts)
        q_cnt = 0
        for i in range(n_pts):
            xi, yi = pts[i]
            if math.hypot(xi - target_exit_xy[0], yi - target_exit_xy[1]) <= 2.5:
                q_cnt += 1
            other_cnt = 0
            for j in range(n_pts):
                if i == j:
                    continue
                dx = pts[j][0] - xi
                dy = pts[j][1] - yi
                if dx * dx + dy * dy <= r2:
                    other_cnt += 1
            rho_i = (other_cnt + 1) / area_circle
            if rho_i > peak_rho:
                peak_rho = rho_i
        if q_cnt > peak_q:
            peak_q = q_cnt
    return peak_rho, peak_q


def _mean_evacuated_walked_length(
    pedestrians: Sequence[Any],
    trajs: Dict[str, Tuple[TrajectoryObservation, ...]],
) -> Optional[float]:
    """Mean walked path length of evacuated pedestrians from sorted trajectories."""
    evac_ids = [
        p.id
        for p in pedestrians
        if str(getattr(getattr(p, "status", None), "value", getattr(p, "status", None))).lower() == "evacuated"
    ]
    walked_lengths: List[float] = []
    for pid in evac_ids:
        seq = sorted(trajs.get(pid, ()), key=lambda o: int(o.step_index))
        if len(seq) < 2:
            if len(seq) == 1:
                walked_lengths.append(0.0)
            continue
        dist = 0.0
        for idx in range(len(seq) - 1):
            dist += math.hypot(float(seq[idx + 1].x) - float(seq[idx].x), float(seq[idx + 1].y) - float(seq[idx].y))
        walked_lengths.append(dist)
    if not walked_lengths:
        return None
    return statistics.fmean(walked_lengths)


def run_single_simulation(family_value: str, pop: int, seed: int, max_steps: int = 600) -> Dict[str, Any]:
    """Execute one (family, N, seed) SFM + ERSI run and return a flat CSV row dict."""
    fam = LayoutFamily(family_value)
    outcome = generate_layout(fam, seed=42, validate=True, raise_on_error=True)
    bldg = outcome.building
    assert bldg is not None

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

    peds = spawn_valid_population(bldg, pop, seed=seed)
    sfm = SocialForceEvacuationBaseline(bldg, peds, config=SFMConfig(dt_s=0.1, max_steps=max_steps), seed=seed)
    m = sfm.run()
    peak_rho, peak_q = _local_peak_density_and_queue((float(ex_mid.x), float(ex_mid.y)), sfm.trajectories)
    mean_walked_len = _mean_evacuated_walked_length(sfm.pedestrians, sfm.trajectories)

    ersi_cfg = ERSIConfig(
        component_profile="no_visibility_4_component",
        required_components=("detour", "clearance", "crowd_density", "exit_congestion"),
        weights={
            "detour": 0.25,
            "clearance": 0.25,
            "crowd_density": 0.25,
            "exit_congestion": 0.25,
            "visibility": 0.0,
        },
    )
    ersi_res = calculate_ersi(
        ERSIMeasurements(
            route_length_m=mean_walked_len,
            shortest_feasible_length_m=shortest_direct,
            min_clearance_m=min_c,
            max_density_ped_per_m2=peak_rho,
            exit_congestion=float(peak_q),
            visibility_m=None,
            is_feasible=True,
            provenance={"layout_family": fam.value, "seed": seed, "population": pop},
        ),
        config=ersi_cfg,
    )

    return {
        "family": fam.value,
        "N": pop,
        "seed": seed,
        "evacuated_count": m.evacuated_count,
        "completion_rate": round(m.evacuated_count / pop, 6),
        "clearance_time_s": round(float(m.total_evacuation_time_s), 4),
        "throughput": round(float(m.throughput_ped_per_s), 6),
        "wall_obstacle_violations": int(m.wall_obstacle_violations),
        "collision_pair_timesteps": int(m.collision_events),
        "route_length_m": round(mean_walked_len, 4) if mean_walked_len is not None else "",
        "shortest_feasible_length_m": round(shortest_direct, 4),
        "min_clearance_m": round(min_c, 4),
        "max_density_ped_per_m2": round(peak_rho, 6),
        "exit_congestion": int(peak_q),
        "r_detour": round(ersi_res.components["detour"].normalized_risk, 6) if "detour" in ersi_res.components else "",
        "r_clearance": round(ersi_res.components["clearance"].normalized_risk, 6) if "clearance" in ersi_res.components else "",
        "r_crowd_density": round(ersi_res.components["crowd_density"].normalized_risk, 6) if "crowd_density" in ersi_res.components else "",
        "r_exit_congestion": round(ersi_res.components["exit_congestion"].normalized_risk, 6) if "exit_congestion" in ersi_res.components else "",
        "ersi_score": round(float(ersi_res.ersi), 6) if ersi_res.ersi is not None else "",
        "ersi_status": ersi_res.status.value,
    }


def load_existing_keys(csv_path: Path) -> Set[Tuple[str, int, int]]:
    if not csv_path.exists():
        return set()
    keys: Set[Tuple[str, int, int]] = set()
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("family") and row.get("N") and row.get("seed"):
                keys.add((row["family"], int(row["N"]), int(row["seed"])))
    return keys


def append_row(csv_path: Path, row: Dict[str, Any], fieldnames: Sequence[str] = RUN_FIELDNAMES) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        f.flush()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Resumable ERSI calibration study runner.")
    p.add_argument("--populations", type=int, nargs="+", default=[12])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--max-steps", type=int, default=600)
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return p.parse_args(argv)


def _bootstrap_mean_ci(values: Sequence[float], rng: Any, n_boot: int = 2000) -> Tuple[float, float, float]:
    import numpy as np

    arr = np.asarray(values, dtype=float)
    mean_v = float(np.mean(arr))
    if len(arr) <= 1:
        return mean_v, mean_v, mean_v
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean_v, float(lo), float(hi)


def summarize_runs(runs_csv: Path, summary_csv: Path) -> None:
    import numpy as np
    import pandas as pd

    if not runs_csv.exists():
        return
    df = pd.read_csv(runs_csv)
    if df.empty:
        return

    rng = np.random.default_rng(42)
    rows: List[Dict[str, Any]] = []
    for n_val in sorted(df["N"].unique()):
        dfn = df[df["N"] == n_val]
        ersi_vals = pd.to_numeric(dfn["ersi_score"], errors="coerce")
        zero_share_n = float((ersi_vals == 0.0).mean())
        print(f"\n=== N={n_val} (runs={len(dfn)}, ERSI==0 share={zero_share_n:.3f}) ===")
        for fam in [f.value for f in LayoutFamily]:
            dff = dfn[dfn["family"] == fam]
            if dff.empty:
                continue
            ct_m, ct_lo, ct_hi = _bootstrap_mean_ci(dff["clearance_time_s"].astype(float).tolist(), rng)
            cr_m, cr_lo, cr_hi = _bootstrap_mean_ci(dff["completion_rate"].astype(float).tolist(), rng)
            f_ersi = pd.to_numeric(dff["ersi_score"], errors="coerce")
            f_zero_share = float((f_ersi == 0.0).mean())
            ersi_m = float(f_ersi.mean()) if f_ersi.notna().any() else float("nan")
            print(
                f"  {fam:18s} | clearance={ct_m:6.2f}s [{ct_lo:6.2f}, {ct_hi:6.2f}] | "
                f"comp={cr_m:5.3f} [{cr_lo:5.3f}, {cr_hi:5.3f}] | "
                f"ERSI_mean={ersi_m:6.2f} | ERSI==0={f_zero_share:.2f}"
            )
            rows.append({
                "N": int(n_val),
                "family": fam,
                "runs": int(len(dff)),
                "clearance_time_mean_s": round(ct_m, 4),
                "clearance_time_ci95_lo_s": round(ct_lo, 4),
                "clearance_time_ci95_hi_s": round(ct_hi, 4),
                "completion_rate_mean": round(cr_m, 6),
                "completion_rate_ci95_lo": round(cr_lo, 6),
                "completion_rate_ci95_hi": round(cr_hi, 6),
                "ersi_mean": round(ersi_m, 4) if math.isfinite(ersi_m) else "",
                "ersi_zero_share_family": round(f_zero_share, 4),
                "ersi_zero_share_N": round(zero_share_n, 4),
            })

    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    runs_csv = args.out_dir / "runs.csv"
    summary_csv = args.out_dir / "summary.csv"
    existing = load_existing_keys(runs_csv)

    jobs: List[Tuple[str, int, int]] = []
    for pop in args.populations:
        for fam in LayoutFamily:
            for seed in args.seeds:
                key = (fam.value, int(pop), int(seed))
                if key not in existing:
                    jobs.append(key)

    print(f"EXISTING={len(existing)} | PENDING={len(jobs)} | WORKERS={args.workers}")
    if not jobs:
        print("ALL_REQUESTED_RUNS_ALREADY_PRESENT")
        summarize_runs(runs_csv, summary_csv)
        return

    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        fut_to_job = {
            ex.submit(run_single_simulation, fam, pop, seed, args.max_steps): (fam, pop, seed)
            for fam, pop, seed in jobs
        }
        completed = 0
        for fut in as_completed(fut_to_job):
            fam, pop, seed = fut_to_job[fut]
            row = fut.result()
            append_row(runs_csv, row, RUN_FIELDNAMES)
            completed += 1
            print(
                f"[{completed}/{len(jobs)}] {fam} N={pop} seed={seed} "
                f"evac={row['evacuated_count']}/{pop} t={row['clearance_time_s']}s ersi={row['ersi_score']}"
            )
    summarize_runs(runs_csv, summary_csv)


if __name__ == "__main__":
    main()
