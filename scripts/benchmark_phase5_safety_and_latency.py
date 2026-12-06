"""Phase 5 Parts C & F: Raw-vs-Corrected Safety Evaluation & Inference/Safety Latency Benchmarks.

Produces two versioned reports (never overwriting existing reports):
  1. ``data/processed/real_world/reports/phase5_v1_safety_evaluation.json``
  2. ``data/processed/real_world/reports/phase5_v1_latency_benchmark.json``
"""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from genevac.environment.geometry import LineSegment, Point, Rectangle, WallAlignment
from genevac.environment.models import Building, Exit, Obstacle, WalkableArea, Wall
from genevac.pedestrian.models import PedestrianState
from genevac.prediction import (
    ConstantVelocityPredictor,
    MIDPredictor,
    PredictionContext,
    PredictionEvaluator,
    SampleGenerator,
    SimulationTrajectoryAdapter,
    SocialLSTMPredictor,
    StaticContextResolver,
    TrajectoryHistoryBuffer,
    TrajectorySafetyAdapter,
    build_multi_agent_samples,
    load_eth_ucy,
    resolve_execution_device,
)
from genevac.prediction.trajectron_adapter import TrajectronPredictor
from genevac.simulation.engine import SimulationEngine


def _build_evacuation_hall() -> tuple[Building, list[PedestrianState]]:
    area = WalkableArea(id="hall", bounds=Rectangle(0.0, 0.0, 14.0, 8.0))
    obs1 = Obstacle(id="pillar_1", bounds=Rectangle(5.5, 2.5, 2.0, 3.0))
    walls = [
        Wall(id="w_top", start=Point(0.0, 0.0), end=Point(14.0, 0.0), alignment=WallAlignment.POSITIVE),
        Wall(id="w_bot", start=Point(0.0, 8.0), end=Point(14.0, 8.0), alignment=WallAlignment.NEGATIVE),
        Wall(id="w_left", start=Point(0.0, 0.0), end=Point(0.0, 8.0), alignment=WallAlignment.POSITIVE),
        Wall(id="w_right_top", start=Point(14.0, 0.0), end=Point(14.0, 3.0), alignment=WallAlignment.NEGATIVE),
        Wall(id="w_right_bot", start=Point(14.0, 5.0), end=Point(14.0, 8.0), alignment=WallAlignment.NEGATIVE),
    ]
    ex = Exit(
        id="exit_east",
        segment=LineSegment(Point(14.0, 3.0), Point(14.0, 5.0)),
        width=2.0,
        boundary="right",
        connected_area_id="hall",
    )
    building = Building(
        id="phase5_safety_hall",
        width=14.0,
        height=8.0,
        walkable_areas=[area],
        walls=walls,
        obstacles=[obs1],
        exits=[ex],
    )
    peds = [
        PedestrianState(id="p1", position=Point(2.0, 3.5), target_exit_id="exit_east", radius=0.3),
        PedestrianState(id="p2", position=Point(2.0, 4.5), target_exit_id="exit_east", radius=0.3),
        PedestrianState(id="p3", position=Point(3.2, 2.0), target_exit_id="exit_east", radius=0.3),
        PedestrianState(id="p4", position=Point(3.2, 6.0), target_exit_id="exit_east", radius=0.3),
        PedestrianState(id="p5", position=Point(1.5, 1.8), target_exit_id="exit_east", radius=0.3),
        PedestrianState(id="p6", position=Point(1.5, 6.2), target_exit_id="exit_east", radius=0.3),
    ]
    return building, peds


def run_safety_evaluation() -> Dict[str, Any]:
    building, peds = _build_evacuation_hall()
    engine = SimulationEngine(building=building, registry=peds, dt=0.1, observation_interval=0.4)
    buf = TrajectoryHistoryBuffer(window_size=200, min_history_required=2)
    adapter = SimulationTrajectoryAdapter(buffer=buf)
    adapter.adapt_snapshot(engine.latest_snapshot)
    for snap in engine.run_steps(120):
        adapter.adapt_snapshot(snap)

    trajs = {aid: list(buf.history[aid]) for aid in buf.history}
    gen = SampleGenerator(history_length=8, prediction_horizon=12, stride=2)
    samples = gen.generate_samples(trajs, include_neighbors=True)

    ctx_resolver = StaticContextResolver(
        PredictionContext(environment=building, target_exit_id="exit_east", pedestrian_radius=0.3)
    )
    safety = TrajectorySafetyAdapter()

    models = {
        "constant_velocity": ConstantVelocityPredictor(),
        "social_lstm": SocialLSTMPredictor.load_checkpoint("data/processed/real_world/checkpoints/eth_social_lstm.pt"),
        "mid_inspired_diffusion_mean": MIDPredictor.load_checkpoint("data/processed/real_world/checkpoints/eth_mid_core.pt"),
    }

    results: Dict[str, Any] = {}
    for name, pred in models.items():
        rep = PredictionEvaluator(pred).evaluate_samples_with_safety(
            samples,
            timestep=0.4,
            context_resolver=ctx_resolver,
            safety_adapter=safety,
        )
        results[name] = rep.to_dict()

    return {
        "report_version": "phase5_v1",
        "scenario": {
            "building_id": building.id,
            "dimensions_m": [building.width, building.height],
            "obstacles": 1,
            "pedestrians": len(peds),
            "evaluation_samples": len(samples),
            "note": (
                "Evaluates raw vs safety-adjusted trajectories on authoritative SimulationEngine "
                "building geometry (obstacles + walls + walkable space + dynamic neighbors). "
                "This is an evaluation-only geometry test, NOT training data."
            ),
        },
        "models": results,
    }


def run_latency_benchmarks() -> Dict[str, Any]:
    tracks = load_eth_ucy(Path("data/raw/eth/test/biwi_eth.txt"))
    samples = build_multi_agent_samples(
        tracks, history_length=8, prediction_horizon=12, stride=1, expected_dt=0.4, require_regular_dt=True
    ).samples
    s0 = samples[0]
    snap0 = s0.to_snapshot(timestep=0.4)

    building, _ = _build_evacuation_hall()
    safety = TrajectorySafetyAdapter()
    ctx = PredictionContext(environment=building, pedestrian_radius=0.3)

    cv = ConstantVelocityPredictor()
    lstm = SocialLSTMPredictor.load_checkpoint("data/processed/real_world/checkpoints/eth_social_lstm.pt")
    mid = MIDPredictor.load_checkpoint("data/processed/real_world/checkpoints/eth_mid_core.pt")
    tr = TrajectronPredictor.load_checkpoint(
        "data/processed/real_world/checkpoints/eth_trajectron",
        epoch=5,
        upstream_repo_path=r"C:\Users\harsh\.gemini\antigravity\brain\ed81681a-3d6a-43ff-b167-747cfc23b2ce\scratch\Trajectron-plus-plus",
    )

    def _bench(fn, n: int = 5) -> Dict[str, float]:
        # Warmup
        out = fn()
        tracemalloc.start()
        times_ms = []
        for _ in range(n):
            t0 = time.perf_counter()
            out = fn()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return {
            "runs": n,
            "mean_ms": round(float(np.mean(times_ms)), 3),
            "min_ms": round(float(np.min(times_ms)), 3),
            "max_ms": round(float(np.max(times_ms)), 3),
            "peak_python_heap_kb": round(peak_bytes / 1024.0, 2),
        }, out

    cv_lat, cv_pred = _bench(lambda: cv.predict(snap0, s0.agent_id, horizon=12, prediction_interval=0.4), n=20)
    lstm_lat, _ = _bench(lambda: lstm.predict(snap0, s0.agent_id, horizon=12, prediction_interval=0.4), n=10)
    mid_k1_lat, _ = _bench(lambda: mid.predict_samples(snap0, s0.agent_id, k_samples=1, horizon=12, prediction_interval=0.4, seed=42), n=5)
    mid_k20_lat, _ = _bench(lambda: mid.predict_samples(snap0, s0.agent_id, k_samples=20, horizon=12, prediction_interval=0.4, seed=42), n=5)
    tr_k1_lat, _ = _bench(lambda: tr.predict(snap0, s0.agent_id, horizon=12, prediction_interval=0.4), n=5)
    tr_k20_lat, _ = _bench(lambda: tr.predict_samples(snap0, s0.agent_id, k_samples=20, horizon=12, prediction_interval=0.4, seed=42), n=5)
    safety_lat, _ = _bench(lambda: safety.apply(cv_pred, snap0, context=ctx), n=20)

    def _mid_plus_safety():
        m = mid.predict_samples(snap0, s0.agent_id, k_samples=20, horizon=12, prediction_interval=0.4, seed=42)
        return safety.apply(m.mean_prediction, snap0, context=ctx)

    total_mid_safe_lat, _ = _bench(_mid_plus_safety, n=5)

    return {
        "report_version": "phase5_v1",
        "hardware": {
            "cuda_available": bool(torch.cuda.is_available()),
            "resolved_device_auto": resolve_execution_device("auto"),
            "resolved_device_cuda_request": resolve_execution_device("cuda"),
            "torch_version": torch.__version__,
        },
        "latencies": {
            "constant_velocity_single": cv_lat,
            "social_lstm_single": lstm_lat,
            "mid_inspired_k1": mid_k1_lat,
            "mid_inspired_k20": mid_k20_lat,
            "trajectron_pp_single": tr_k1_lat,
            "trajectron_pp_k20": tr_k20_lat,
            "safety_correction_single": safety_lat,
            "total_mid_k20_plus_safety": total_mid_safe_lat,
        },
    }


def main() -> int:
    reports_dir = Path("data/processed/real_world/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    safety_rep = run_safety_evaluation()
    s_out = reports_dir / "phase5_v1_safety_evaluation.json"
    s_out.write_text(json.dumps(safety_rep, indent=2), encoding="utf-8")

    lat_rep = run_latency_benchmarks()
    l_out = reports_dir / "phase5_v1_latency_benchmark.json"
    l_out.write_text(json.dumps(lat_rep, indent=2), encoding="utf-8")

    print(json.dumps({"safety_report": safety_rep, "latency_report": lat_rep}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
