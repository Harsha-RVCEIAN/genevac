"""Audit wall_obstacle_violations in multi_room at N=12 and N=40 (seeds 42..51).

Logs the (x, y) of each violating step without modifying src/genevac/prediction/sfm.py,
and reports how many violating steps are within 1.0 m of any doorway segment.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from genevac.environment.generation.factory import LayoutFamily, generate_layout
from genevac.prediction.sfm import SFMConfig, SocialForceEvacuationBaseline
import genevac.simulation.movement as movement_mod
from scripts.run_ersi_calibration_study import spawn_valid_population

OUT_MD = PROJECT_ROOT / "results" / "ersi_calibration" / "violations_multi_room.md"


def _dist_point_to_segment(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def run_and_log_violations(bldg: Any, pop: int, seed: int) -> Tuple[int, List[Tuple[int, float, float, float]]]:
    """Run SFM and return (reported_violations, list of (step, x, y, min_door_dist_m))."""
    peds = spawn_valid_population(bldg, pop, seed=seed)
    sfm = SocialForceEvacuationBaseline(bldg, peds, config=SFMConfig(dt_s=0.1, max_steps=600), seed=seed)

    orig_walkable = movement_mod.is_position_in_walkable_space
    orig_collision = movement_mod.check_collision

    seen_turns: Set[Tuple[int, int]] = set()
    logged: List[Tuple[int, float, float, float]] = []

    def _record(px: float, py: float) -> None:
        turn_key = (sfm._step_count, sfm._active_ped_steps)
        if turn_key in seen_turns:
            return
        seen_turns.add(turn_key)
        if bldg.doorways:
            d_door = min(
                _dist_point_to_segment(
                    px, py,
                    d.segment.start.x, d.segment.start.y,
                    d.segment.end.x, d.segment.end.y,
                )
                for d in bldg.doorways
            )
        else:
            d_door = float("inf")
        logged.append((sfm._step_count, px, py, d_door))

    def wrapped_walkable(pos: Any, radius: float, building: Any, target_exit: Any = None) -> bool:
        ok = orig_walkable(pos, radius, building, target_exit)
        if not ok:
            _record(float(pos.x), float(pos.y))
        return ok

    def wrapped_collision(p1: Any, p2: Any, radius: float, building: Any, target_exit: Any = None) -> bool:
        hit = orig_collision(p1, p2, radius, building, target_exit)
        if hit:
            _record(float(p2.x), float(p2.y))
        return hit

    movement_mod.is_position_in_walkable_space = wrapped_walkable
    movement_mod.check_collision = wrapped_collision
    try:
        metrics = sfm.run()
    finally:
        movement_mod.is_position_in_walkable_space = orig_walkable
        movement_mod.check_collision = orig_collision

    assert len(logged) == metrics.wall_obstacle_violations, (
        f"Mismatch: logged={len(logged)} vs sfm={metrics.wall_obstacle_violations}"
    )
    return int(metrics.wall_obstacle_violations), logged


def main() -> None:
    bldg = generate_layout(LayoutFamily.MULTI_ROOM, seed=42, validate=True, raise_on_error=True).building
    assert bldg is not None

    seeds = list(range(42, 52))
    lines = [
        "# `multi_room` `wall_obstacle_violations` Audit",
        "",
        "## Where `wall_obstacle_violations` is counted",
        "- File: `src/genevac/prediction/sfm.py` (`SocialForceEvacuationBaseline.step`, lines 490–498).",
        "- Condition: incremented by `1` whenever a proposed step `next_pos` fails `is_position_in_walkable_space(next_pos, ped.radius, self.building, target_exit)` or triggers `check_collision(prev_pos, next_pos, ped.radius, self.building, target_exit)`.",
        f"- Building: `{bldg.id}` (`{bldg.width}m x {bldg.height}m`), doorways: {len(bldg.doorways)}.",
        "",
        "## Doorway Proximity Summary (Seeds 42–51)",
        "",
        "| N | Seed | Total Violations | Within 1.0 m of Doorway | Share Within 1.0 m |",
        "|---:|---:|---:|---:|---:|",
    ]

    sample_coords: Dict[int, List[Tuple[int, float, float, float]]] = {}

    for pop in (12, 40):
        tot_v = 0
        tot_near = 0
        for seed in seeds:
            n_v, logs = run_and_log_violations(bldg, pop, seed)
            near = sum(1 for _, _, _, d in logs if d <= 1.0)
            tot_v += n_v
            tot_near += near
            if seed == 42:
                sample_coords[pop] = logs
            share = (100.0 * near / n_v) if n_v > 0 else 0.0
            lines.append(f"| {pop} | {seed} | {n_v} | {near} | {share:.1f}% |")
        tot_share = (100.0 * tot_near / tot_v) if tot_v > 0 else 0.0
        lines.append(f"| **{pop}** | **ALL (10 seeds)** | **{tot_v}** | **{tot_near}** | **{tot_share:.1f}%** |")
        print(f"N={pop}: total_violations={tot_v}, within_1.0m_of_doorway={tot_near} ({tot_share:.1f}%)")

    lines.extend([
        "",
        "## Sample Logged `(x, y)` Violating Steps (Seed 42, first 15 per N)",
        "",
    ])
    for pop in (12, 40):
        lines.append(f"### N={pop} (seed=42, total={len(sample_coords[pop])})")
        lines.append("")
        lines.append("| Step | x (m) | y (m) | Min Doorway Dist (m) | Within 1.0 m |")
        lines.append("|---:|---:|---:|---:|---|")
        for st, x, y, d in sample_coords[pop][:15]:
            lines.append(f"| {st} | {x:.3f} | {y:.3f} | {d:.3f} | {'YES' if d <= 1.0 else 'NO'} |")
        lines.append("")

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"SAVED: {OUT_MD}")


if __name__ == "__main__":
    main()
