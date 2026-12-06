"""Phase 2 End-to-End Demonstration: Pavan SimulationEngine + Trained MID Bridge.

Runs a controlled simulation on Pavan's canonical ``building_main`` layout
(``pavan-part1-reference/maps/building_main.json``) with a 4-pedestrian cohort
and the actual trained ``EvacuationMIDPredictor`` checkpoint
(``data/processed/real_world/checkpoints/eth_eth_loso_mid.pt``) connected via
``MIDSimulationBridge``.

Verifies twin-engine zero-mutation invariance and saves a machine-readable JSON
report to:
    data/processed/real_world/reports/phase2_mid_integration/phase2_mid_simulation_demo_report.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
from typing import Any, Dict, List

import numpy as np

from genevac.environment.geometry import Point
from genevac.environment.serialization import load_building
from genevac.pedestrian.models import PedestrianState
from genevac.prediction.mid_simulation_bridge import (
    BridgePredictionStatus,
    DEFAULT_MID_CHECKPOINT_PATH,
    MIDBridgeConfig,
    MIDSimulationBridge,
)
from genevac.simulation.engine import SimulationEngine


REPO_ROOT = Path(__file__).resolve().parents[1]
BUILDING_MAIN_JSON = REPO_ROOT / "pavan-part1-reference" / "maps" / "building_main.json"
OUT_PATH = (
    REPO_ROOT
    / "data"
    / "processed"
    / "real_world"
    / "reports"
    / "phase2_mid_integration"
    / "phase2_mid_simulation_demo_report.json"
)


def _create_demo_cohort() -> List[PedestrianState]:
    return [
        PedestrianState(
            id="ped_1",
            position=Point(8.0, 6.0),
            target_exit_id="exit_left",
            current_area_id="room_1",
            preferred_speed=1.3,
            radius=0.3,
        ),
        PedestrianState(
            id="ped_2",
            position=Point(28.0, 6.0),
            target_exit_id="exit_right",
            current_area_id="room_2",
            preferred_speed=1.4,
            radius=0.3,
        ),
        PedestrianState(
            id="ped_3",
            position=Point(20.0, 15.0),
            target_exit_id="exit_left",
            current_area_id="main_corridor",
            preferred_speed=1.5,
            radius=0.3,
        ),
        PedestrianState(
            id="ped_4",
            position=Point(12.0, 24.0),
            target_exit_id="exit_bottom",
            current_area_id="room_3",
            preferred_speed=1.3,
            radius=0.3,
        ),
    ]


def run_demo(num_steps: int = 60) -> Dict[str, Any]:
    building = load_building(BUILDING_MAIN_JSON)
    building_ref = load_building(BUILDING_MAIN_JSON)

    ckpt_path = REPO_ROOT / DEFAULT_MID_CHECKPOINT_PATH
    bridge = MIDSimulationBridge(
        config=MIDBridgeConfig(
            enabled=True,
            checkpoint_path=str(ckpt_path),
            device="cpu",
            observation_interval=0.4,
            seed=42,
            run_id="phase2_building_main_demo",
        ),
        building=building,
    )

    engine = SimulationEngine(
        building=building,
        registry=_create_demo_cohort(),
        dt=0.1,
        observation_interval=0.4,
        prediction_service=bridge,
    )
    ref_engine = SimulationEngine(
        building=building_ref,
        registry=_create_demo_cohort(),
        dt=0.1,
        observation_interval=0.4,
    )

    # Record initial t=0.0 snapshot alongside stepped snapshots
    snaps = [engine.latest_snapshot]
    ref_snaps = [ref_engine.latest_snapshot]

    snaps.extend(engine.run_steps(num_steps))
    ref_snaps.extend(ref_engine.run_steps(num_steps))

    # Verify strict read-only invariance against unbridged twin engine
    twin_state_identical = (
        len(snaps) == len(ref_snaps)
        and all(s.to_dict() == r.to_dict() for s, r in zip(snaps, ref_snaps))
        and engine.clock.step_count == ref_engine.clock.step_count
        and engine.clock.timestamp == ref_engine.clock.timestamp
    )

    # Aggregate observation, prediction, and latency statistics
    latencies_ms: List[float] = []
    status_counts: Dict[str, int] = {}
    total_observations_ingested = 0
    total_valid_predictions = 0
    total_invalid_or_failed = 0
    total_insufficient_history = 0
    tick_summaries: List[Dict[str, Any]] = []

    for snap, tick in zip(snaps, bridge.tick_history):
        assert snap is not None
        if tick.adaptation_report is not None:
            total_observations_ingested += tick.adaptation_report.accepted_observations

        ped_obs_summary = {
            p.pedestrian_id: {
                "x": round(p.x, 4),
                "y": round(p.y, 4),
                "vx": round(p.vx, 4),
                "vy": round(p.vy, 4),
                "status": p.status,
                "target_exit_id": p.target_exit_id,
            }
            for p in snap.pedestrians
        }

        pred_summary: Dict[str, Any] = {}
        for pid, rec in tick.predictions.items():
            st = rec.status.value
            status_counts[st] = status_counts.get(st, 0) + 1
            if rec.status == BridgePredictionStatus.OK:
                total_valid_predictions += 1
                latencies_ms.append(rec.inference_latency_ms)
            elif rec.status == BridgePredictionStatus.INSUFFICIENT_HISTORY:
                total_insufficient_history += 1
            else:
                total_invalid_or_failed += 1

            pred_summary[pid] = {
                "status": st,
                "target_exit_id": rec.target_exit_id,
                "history_length": rec.history_length,
                "sample_count": rec.sample_count,
                "horizon": rec.horizon,
                "first_predicted_xy": list(rec.predicted_coordinates[0]) if rec.predicted_coordinates else None,
                "final_predicted_xy": list(rec.predicted_coordinates[-1]) if rec.predicted_coordinates else None,
                "sample_diversity_m": (
                    round(float(rec.stochastic_prediction.sample_diversity), 4)
                    if rec.stochastic_prediction is not None
                    else None
                ),
                "point_walkability": (
                    round(float(rec.stochastic_prediction.point_walkability), 4)
                    if (rec.stochastic_prediction is not None and rec.stochastic_prediction.point_walkability is not None)
                    else None
                ),
                "segment_collision_free": (
                    round(float(rec.stochastic_prediction.segment_collision_free), 4)
                    if (
                        rec.stochastic_prediction is not None
                        and rec.stochastic_prediction.segment_collision_free is not None
                    )
                    else None
                ),
                "inference_latency_ms": round(rec.inference_latency_ms, 4),
            }

        tick_summaries.append(
            {
                "snapshot_id": tick.snapshot_id,
                "step_index": tick.step_index,
                "timestamp_s": round(tick.timestamp, 4),
                "active_count": snap.active_count,
                "evacuated_count": snap.evacuated_count,
                "valid_predictions": tick.valid_prediction_count,
                "invalid_or_failed_predictions": tick.invalid_or_failed_count,
                "observations": ped_obs_summary,
                "predictions": pred_summary,
            }
        )

    # Verify movement occurred from t=0 to final step
    start_pos = {p.pedestrian_id: (p.x, p.y) for p in snaps[0].pedestrians}  # type: ignore[union-attr]
    end_pos = {p.pedestrian_id: (p.x, p.y) for p in snaps[-1].pedestrians}  # type: ignore[union-attr]
    displacements_m = {
        pid: round(math.hypot(end_pos[pid][0] - start_pos[pid][0], end_pos[pid][1] - start_pos[pid][1]), 4)
        for pid in start_pos
    }

    latency_stats = {
        "inference_calls": len(latencies_ms),
        "mean_ms": round(float(statistics.fmean(latencies_ms)), 4) if latencies_ms else None,
        "std_ms": round(float(statistics.stdev(latencies_ms)), 4) if len(latencies_ms) > 1 else 0.0,
        "median_ms": round(float(statistics.median(latencies_ms)), 4) if latencies_ms else None,
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 4) if latencies_ms else None,
        "min_ms": round(float(min(latencies_ms)), 4) if latencies_ms else None,
        "max_ms": round(float(max(latencies_ms)), 4) if latencies_ms else None,
        "total_ms": round(float(sum(latencies_ms)), 4),
    }

    ckpt = bridge.checkpoint_info
    assert ckpt is not None
    report = {
        "phase": "Phase 2 — MID-to-Pavan Simulation Integration Demo",
        "layout": {
            "building_id": building.id,
            "source_path": str(BUILDING_MAIN_JSON.relative_to(REPO_ROOT).as_posix()),
            "dimensions_m": [building.width, building.height],
            "exits": list(bridge.adapted_layout.exit_ids) if bridge.adapted_layout else [],
            "environment_map_obstacles_count": (
                len(bridge.adapted_layout.environment_map.obstacles) if bridge.adapted_layout else 0
            ),
        },
        "selected_model": {
            "predictor_class": ckpt.predictor_class,
            "checkpoint_path": str(Path(ckpt.checkpoint_path).relative_to(REPO_ROOT).as_posix()),
            "is_trained": ckpt.is_trained,
            "training_sample_count": ckpt.training_sample_count,
            "training_epochs": ckpt.training_epochs,
            "horizon": bridge.effective_horizon,
            "prediction_interval_s": bridge.effective_prediction_interval,
            "k_samples": bridge.effective_k_samples,
            "min_history_required": bridge.effective_min_history,
            "uses_environment_map": ckpt.uses_environment_map,
            "uses_target_exit": ckpt.uses_target_exit,
            "device": bridge.config.device,
        },
        "simulation_timing": {
            "physics_dt_s": 0.1,
            "observation_interval_s": 0.4,
            "steps_executed": num_steps,
            "simulated_duration_s": round(engine.clock.timestamp, 4),
            "observation_ticks_total": len(snaps),
        },
        "summary_counts": {
            "total_observations_ingested": total_observations_ingested,
            "total_valid_predictions": total_valid_predictions,
            "total_insufficient_history": total_insufficient_history,
            "total_invalid_or_failed": total_invalid_or_failed,
            "status_counts": status_counts,
            "pedestrian_displacements_m": displacements_m,
            "all_pedestrians_moved": all(d > 0.5 for d in displacements_m.values()),
            "twin_engine_zero_mutation_verified": twin_state_identical,
        },
        "inference_latency_ms": latency_stats,
        "ticks": tick_summaries,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    report = run_demo(num_steps=60)
    print(
        json.dumps(
            {
                "selected_model": report["selected_model"],
                "simulation_timing": report["simulation_timing"],
                "summary_counts": report["summary_counts"],
                "inference_latency_ms": report["inference_latency_ms"],
                "report_path": str(OUT_PATH.relative_to(REPO_ROOT).as_posix()),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
