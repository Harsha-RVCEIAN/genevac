"""Run the standalone Social Force Model (SFM) evacuation baseline across building layouts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from genevac.environment.builder import create_initial_building
from genevac.prediction.sfm import SFMConfig, run_sfm_benchmark


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--max-steps", type=int, default=800)
    parser.add_argument("--desired-speed", type=float, default=1.34)
    parser.add_argument("--relaxation-time", type=float, default=0.5)
    parser.add_argument(
        "--output",
        default="data/simulation/reports/sfm_baseline_report.json",
        help="Destination path for structured JSON evacuation metrics",
    )
    args = parser.parse_args()

    building = create_initial_building()
    cfg = SFMConfig(
        desired_speed_mps=args.desired_speed,
        relaxation_time_s=args.relaxation_time,
        dt_s=args.dt,
        max_steps=args.max_steps,
    )
    report = run_sfm_benchmark(
        layouts=[building],
        seeds=args.seeds,
        population_size=args.population,
        config=cfg,
        output_json=Path(args.output),
    )
    print(json.dumps({
        "output": args.output,
        "total_runs": report["total_runs"],
        "summary": [
            {
                "layout_id": r["layout_id"],
                "seed": r["seed"],
                "evacuated": r["evacuated_count"],
                "remaining": r["remaining_count"],
                "total_evacuation_time_s": r["total_evacuation_time_s"],
                "throughput_ped_per_s": round(r["throughput_ped_per_s"], 4),
                "collision_events": r["collision_events"],
                "wall_obstacle_violations": r["wall_obstacle_violations"],
                "termination_reason": r["termination_reason"],
            }
            for r in report["runs"]
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
