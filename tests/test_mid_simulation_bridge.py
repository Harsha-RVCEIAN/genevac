"""Phase 2 tests: Isolated MID-to-Pavan Simulation Bridge.

Covers all 14 required verification scenarios:
1. Pedestrian ID preservation.
2. Position and coordinate conversion.
3. Timestamp and observation interval preservation (+ timing mismatch detection).
4. Insufficient history handling.
5. Phase 1 layout adapter environment conversion.
6. Target-exit mapping (+ missing/invalid exit graceful handling).
7. Actual trained MID predictor invocation with real checkpoint (eth_eth_loso_mid.pt).
8. Prediction output shape, stochastic sample preservation, and finite-coordinate validation.
9. Multiple pedestrians across rooms/exits.
10. MID disabled mode.
11. Prediction failure does not stop simulation.
12. Prediction does not mutate authoritative simulation state (exact twin-engine invariance).
13. Repeated snapshots do not corrupt trajectory history.
14. Pedestrians entering or leaving the active cohort (new entrants, evacuation, disappearance).
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional

import pytest

from genevac.environment.geometry import Point
from genevac.environment.models import Building
from genevac.environment.serialization import load_building
from genevac.pedestrian.models import PedestrianState
from genevac.prediction.data_contract import PredictedPosition, TrajectoryPrediction, TrajectorySnapshot
from genevac.prediction.mid import EvacuationMIDPredictor, MultiTrajectoryPrediction
from genevac.prediction.mid_simulation_bridge import (
    BridgePredictionStatus,
    DEFAULT_MID_CHECKPOINT_PATH,
    MIDBridgeConfig,
    MIDSimulationBridge,
    inspect_mid_checkpoint,
)
from genevac.simulation.engine import SimulationEngine
from genevac.simulation.observation import PedestrianObservation, SimulationObservationSnapshot


REPO_ROOT = Path(__file__).resolve().parents[1]
BUILDING_MAIN_JSON = REPO_ROOT / "pavan-part1-reference" / "maps" / "building_main.json"
ETH_LOSO_CKPT = REPO_ROOT / DEFAULT_MID_CHECKPOINT_PATH
ETH_CORE_CKPT = REPO_ROOT / "data" / "processed" / "real_world" / "checkpoints" / "eth_mid_core.pt"


@pytest.fixture(scope="module")
def building_main() -> Building:
    return load_building(BUILDING_MAIN_JSON)


def _make_cohort() -> List[PedestrianState]:
    return [
        PedestrianState(id="ped_1", position=Point(8.0, 6.0), target_exit_id="exit_left", current_area_id="room_1", preferred_speed=1.3, radius=0.3),
        PedestrianState(id="ped_2", position=Point(28.0, 6.0), target_exit_id="exit_right", current_area_id="room_2", preferred_speed=1.4, radius=0.3),
        PedestrianState(id="ped_3", position=Point(20.0, 15.0), target_exit_id="exit_left", current_area_id="main_corridor", preferred_speed=1.5, radius=0.3),
        PedestrianState(id="ped_4", position=Point(12.0, 24.0), target_exit_id="exit_bottom", current_area_id="room_3", preferred_speed=1.3, radius=0.3),
    ]


class _SpyStochasticPredictor:
    """Isolated test spy capturing exact arguments passed by MIDSimulationBridge."""

    def __init__(self, *, raise_error: bool = False, bad_coords: bool = False, wrong_horizon: bool = False) -> None:
        self.calls: List[dict[str, Any]] = []
        self.raise_error = raise_error
        self.bad_coords = bad_coords
        self.wrong_horizon = wrong_horizon

    def predict_samples(
        self,
        snapshot: TrajectorySnapshot,
        agent_id: str,
        k_samples: int = 4,
        horizon: int = 12,
        environment: Any = None,
        target_exit_id: Optional[str] = None,
        prediction_interval: float = 0.4,
        seed: Optional[int] = None,
    ) -> Any:
        self.calls.append(
            {
                "snapshot": snapshot,
                "agent_id": agent_id,
                "k_samples": k_samples,
                "horizon": horizon,
                "environment": environment,
                "target_exit_id": target_exit_id,
                "prediction_interval": prediction_interval,
                "seed": seed,
            }
        )
        if self.raise_error:
            raise RuntimeError("Injected predictor inference failure")

        obs_last = snapshot.trajectories[agent_id][-1]
        if self.bad_coords:
            # Return a duck-typed malformed prediction with NaN coordinate bypassing PredictedPosition validation
            bad_pt = SimpleNamespace(timestamp=snapshot.current_timestamp + prediction_interval, x=float("nan"), y=obs_last.y)
            return SimpleNamespace(
                mean_prediction=SimpleNamespace(agent_id=agent_id, predictions=(bad_pt,)),
                samples=(),
                sample_count=1,
            )

        out_h = (horizon - 2) if self.wrong_horizon else horizon
        samples = []
        for s_idx in range(k_samples):
            pts = tuple(
                PredictedPosition(
                    timestamp=round(snapshot.current_timestamp + (i + 1) * prediction_interval, 6),
                    x=obs_last.x + 0.1 * (i + 1) + 0.01 * s_idx,
                    y=obs_last.y,
                )
                for i in range(out_h)
            )
            samples.append(
                TrajectoryPrediction(
                    agent_id=agent_id,
                    source_step_index=snapshot.current_step,
                    source_timestamp=snapshot.current_timestamp,
                    predictions=pts,
                )
            )
        return MultiTrajectoryPrediction(
            agent_id=agent_id,
            source_step_index=snapshot.current_step,
            source_timestamp=snapshot.current_timestamp,
            samples=tuple(samples),
            mean_prediction=samples[0],
            sample_diversity=0.05,
            point_walkability=1.0,
            segment_collision_free=1.0,
            walkable_validity=1.0,
            is_trained_model=False,
            sample_count=k_samples,
        )


def _make_manual_snapshot(
    step_count: int,
    timestamp: float,
    peds: tuple[PedestrianObservation, ...],
    *,
    dt: float = 0.1,
    observation_interval: float = 0.4,
    snapshot_id: Optional[str] = None,
) -> SimulationObservationSnapshot:
    active = sum(1 for p in peds if p.status == "active")
    evac = sum(1 for p in peds if p.status == "evacuated")
    blocked = sum(1 for p in peds if p.status == "blocked")
    inactive = sum(1 for p in peds if p.status == "inactive")
    return SimulationObservationSnapshot(
        snapshot_id=snapshot_id or f"snap_{step_count:06d}",
        step_count=step_count,
        timestamp=timestamp,
        dt=dt,
        observation_interval=observation_interval,
        total_count=len(peds),
        active_count=active,
        evacuated_count=evac,
        blocked_count=blocked,
        inactive_count=inactive,
        pedestrians=peds,
    )


class TestMIDSimulationBridge:
    def test_checkpoint_inspection_identifies_actual_models(self) -> None:
        info_evac = inspect_mid_checkpoint(ETH_LOSO_CKPT)
        assert info_evac.predictor_class == "EvacuationMIDPredictor"
        assert info_evac.is_trained is True
        assert info_evac.horizon == 12
        assert info_evac.prediction_interval == pytest.approx(0.4)
        assert info_evac.k_samples == 20
        assert info_evac.uses_environment_map is True
        assert info_evac.uses_target_exit is True

        if ETH_CORE_CKPT.is_file():
            info_core = inspect_mid_checkpoint(ETH_CORE_CKPT)
            assert info_core.predictor_class == "MIDPredictor"
            assert info_core.is_trained is True
            assert info_core.uses_environment_map is False

    def test_1_2_3_4_5_6_ids_coords_timing_history_layout_and_exits(self, building_main: Building) -> None:
        """Verify IDs, coordinates, timestamps, observation interval, Phase 1 layout, and exit mapping."""
        spy = _SpyStochasticPredictor()
        bridge = MIDSimulationBridge(
            config=MIDBridgeConfig(enabled=True, checkpoint_path=None, observation_interval=0.4, prediction_interval=0.4, horizon=12, k_samples=4),
            building=building_main,
            predictor=spy,
        )
        engine = SimulationEngine(building=building_main, registry=_make_cohort(), dt=0.1, observation_interval=0.4)

        # Tick 0 (t=0.0): only 1 observation -> INSUFFICIENT_HISTORY for all 4 pedestrians
        tick0 = bridge.process_snapshot(engine.latest_snapshot, building=building_main, registry=engine.registry)
        assert set(tick0.predictions.keys()) == {"ped_1", "ped_2", "ped_3", "ped_4"}
        assert all(r.status == BridgePredictionStatus.INSUFFICIENT_HISTORY for r in tick0.predictions.values())
        assert len(spy.calls) == 0

        # Advance 4 physics steps (0.4 s) -> Tick 1 emitted at step=4, t=0.4s -> history len=2 -> OK!
        snaps = engine.run_steps(4)
        assert len(snaps) == 1
        snap1 = snaps[0]
        tick1 = bridge.process_snapshot(snap1, building=building_main, registry=engine.registry)

        assert tick1.valid_prediction_count == 4
        assert len(spy.calls) == 4
        assert bridge.adapted_layout is not None
        assert len(bridge.adapted_layout.environment_map.obstacles) == 21  # 4 obstacles + 17 walls
        assert bridge.adapted_layout.exit_ids == ("exit_left", "exit_right", "exit_bottom")

        # Verify exact ID, coordinate, timestamp, observation_interval (0.4, NOT physics 0.1), and exit mapping
        snap_peds = {p.pedestrian_id: p for p in snap1.pedestrians}
        for call in spy.calls:
            aid = call["agent_id"]
            assert aid in snap_peds
            assert call["target_exit_id"] == snap_peds[aid].target_exit_id
            assert call["prediction_interval"] == pytest.approx(0.4)
            assert call["snapshot"].timestep == pytest.approx(0.1)  # physics dt per step_index
            assert call["environment"] is bridge.adapted_layout.environment_map
            hist = call["snapshot"].trajectories[aid]
            assert len(hist) == 2
            assert hist[-1].step_index - hist[-2].step_index == 4
            assert hist[-1].x == pytest.approx(snap_peds[aid].x)
            assert hist[-1].y == pytest.approx(snap_peds[aid].y)
            assert hist[-1].timestamp == pytest.approx(0.4)
            assert hist[-1].timestamp - hist[-2].timestamp == pytest.approx(0.4)

    def test_3b_timing_mismatch_explicitly_reported(self, building_main: Building) -> None:
        spy = _SpyStochasticPredictor()
        bridge = MIDSimulationBridge(
            config=MIDBridgeConfig(enabled=True, checkpoint_path=None, observation_interval=0.2, prediction_interval=0.4, horizon=12, k_samples=4),
            building=building_main,
            predictor=spy,
        )
        p0 = PedestrianObservation("p1", 10.0, 15.0, -1.0, 0.0, 1.0, "active", "exit_left", ())
        p1 = PedestrianObservation("p1", 9.8, 15.0, -1.0, 0.0, 1.0, "active", "exit_left", ())
        bridge.process_snapshot(_make_manual_snapshot(0, 0.0, (p0,), observation_interval=0.2), building=building_main)
        t1 = bridge.process_snapshot(_make_manual_snapshot(2, 0.2, (p1,), observation_interval=0.2), building=building_main)
        assert t1.predictions["p1"].status == BridgePredictionStatus.TIMING_MISMATCH
        assert len(spy.calls) == 0

    def test_6b_missing_and_invalid_target_exit_handled_gracefully(self, building_main: Building) -> None:
        spy = _SpyStochasticPredictor()
        bridge = MIDSimulationBridge(
            config=MIDBridgeConfig(enabled=True, checkpoint_path=None, observation_interval=0.4, prediction_interval=0.4, horizon=12, k_samples=4),
            building=building_main,
            predictor=spy,
        )
        s0 = _make_manual_snapshot(
            0, 0.0,
            (
                PedestrianObservation("p_ok", 10.0, 15.0, -1.0, 0.0, 1.0, "active", "exit_left", ()),
                PedestrianObservation("p_none", 12.0, 15.0, -1.0, 0.0, 1.0, "active", None, ()),
                PedestrianObservation("p_bad", 14.0, 15.0, -1.0, 0.0, 1.0, "active", "exit_nonexistent", ()),
            ),
        )
        s1 = _make_manual_snapshot(
            4, 0.4,
            (
                PedestrianObservation("p_ok", 9.6, 15.0, -1.0, 0.0, 1.0, "active", "exit_left", ()),
                PedestrianObservation("p_none", 11.6, 15.0, -1.0, 0.0, 1.0, "active", None, ()),
                PedestrianObservation("p_bad", 13.6, 15.0, -1.0, 0.0, 1.0, "active", "exit_nonexistent", ()),
            ),
        )
        bridge.process_snapshot(s0, building=building_main)
        res = bridge.process_snapshot(s1, building=building_main)
        assert res.predictions["p_ok"].status == BridgePredictionStatus.OK
        assert res.predictions["p_none"].status == BridgePredictionStatus.INVALID_TARGET_EXIT
        assert res.predictions["p_bad"].status == BridgePredictionStatus.INVALID_TARGET_EXIT
        assert len(spy.calls) == 1

    def test_7_8_9_actual_trained_mid_checkpoint_invocation_multi_pedestrian(self, building_main: Building) -> None:
        """Integration test invoking the ACTUAL trained EvacuationMIDPredictor checkpoint."""
        assert ETH_LOSO_CKPT.is_file(), f"Missing real MID checkpoint: {ETH_LOSO_CKPT}"

        bridge = MIDSimulationBridge(
            config=MIDBridgeConfig(enabled=True, checkpoint_path=str(ETH_LOSO_CKPT), device="cpu", seed=42),
            building=building_main,
        )
        assert isinstance(bridge.predictor, EvacuationMIDPredictor)
        assert bridge.predictor.is_trained is True

        engine = SimulationEngine(building=building_main, registry=_make_cohort(), dt=0.1, observation_interval=0.4)
        bridge.process_snapshot(engine.latest_snapshot, building=building_main, registry=engine.registry)

        snaps = engine.run_steps(8)  # t = 0.4s and t = 0.8s
        assert len(snaps) == 2

        for snap in snaps:
            tick = bridge.process_snapshot(snap, building=building_main, registry=engine.registry)
            assert tick.valid_prediction_count == 4
            assert tick.invalid_or_failed_count == 0
            for pid, rec in tick.predictions.items():
                assert rec.status == BridgePredictionStatus.OK
                assert rec.pedestrian_id == pid
                assert rec.horizon == 12
                assert rec.prediction_interval_s == pytest.approx(0.4)
                assert rec.sample_count == 20
                assert rec.stochastic_prediction is not None
                assert len(rec.stochastic_prediction.samples) == 20
                assert rec.stochastic_prediction.is_trained_model is True
                assert len(rec.predicted_coordinates) == 12
                assert len(rec.predicted_timestamps) == 12
                assert rec.inference_latency_ms > 0.0
                for idx, ((px, py), pt) in enumerate(zip(rec.predicted_coordinates, rec.predicted_timestamps)):
                    assert math.isfinite(px) and math.isfinite(py) and math.isfinite(pt)
                    assert pt == pytest.approx(snap.timestamp + (idx + 1) * 0.4, abs=1e-5)

    def test_8b_invalid_prediction_coordinates_and_wrong_horizon_rejected(self, building_main: Building) -> None:
        p0 = PedestrianObservation("p1", 10.0, 15.0, -1.0, 0.0, 1.0, "active", "exit_left", ())
        p1 = PedestrianObservation("p1", 9.6, 15.0, -1.0, 0.0, 1.0, "active", "exit_left", ())

        for spy in (_SpyStochasticPredictor(bad_coords=True), _SpyStochasticPredictor(wrong_horizon=True)):
            bridge = MIDSimulationBridge(
                config=MIDBridgeConfig(enabled=True, checkpoint_path=None, observation_interval=0.4, prediction_interval=0.4, horizon=12, k_samples=4),
                building=building_main,
                predictor=spy,
            )
            bridge.process_snapshot(_make_manual_snapshot(0, 0.0, (p0,)), building=building_main)
            res = bridge.process_snapshot(_make_manual_snapshot(4, 0.4, (p1,)), building=building_main)
            assert res.predictions["p1"].status == BridgePredictionStatus.INVALID_PREDICTION
            assert res.predictions["p1"].is_valid is False

    def test_10_mid_disabled_mode(self, building_main: Building) -> None:
        spy = _SpyStochasticPredictor()
        bridge = MIDSimulationBridge(
            config=MIDBridgeConfig(enabled=False, checkpoint_path=None),
            building=building_main,
            predictor=spy,
        )
        engine = SimulationEngine(
            building=building_main,
            registry=_make_cohort(),
            dt=0.1,
            observation_interval=0.4,
            prediction_service=bridge,
        )
        snaps = engine.run_steps(8)
        assert len(snaps) == 2
        assert len(spy.calls) == 0
        assert bridge.latest_tick_result is not None
        assert bridge.latest_tick_result.enabled is False
        assert bridge.latest_predictions == {}

    def test_11_prediction_failure_does_not_stop_simulation(self, building_main: Building) -> None:
        failing_spy = _SpyStochasticPredictor(raise_error=True)
        bridge = MIDSimulationBridge(
            config=MIDBridgeConfig(enabled=True, checkpoint_path=None, observation_interval=0.4, prediction_interval=0.4, horizon=12, k_samples=4),
            building=building_main,
            predictor=failing_spy,
        )
        engine = SimulationEngine(
            building=building_main,
            registry=_make_cohort(),
            dt=0.1,
            observation_interval=0.4,
            prediction_service=bridge,
        )
        snaps = engine.run_steps(12)  # Must run all 12 steps despite predictor raising every tick
        assert len(snaps) == 3
        assert engine.clock.step_count == 12
        assert bridge.latest_tick_result is not None
        assert bridge.latest_tick_result.invalid_or_failed_count == 4
        assert all(r.status == BridgePredictionStatus.PREDICTION_FAILED for r in bridge.latest_predictions.values())

    def test_12_prediction_does_not_mutate_simulation_state(self, building_main: Building) -> None:
        """Run twin engines (with vs without trained MID bridge) and verify bit-identical sim state."""
        engine_plain = SimulationEngine(
            building=load_building(BUILDING_MAIN_JSON),
            registry=_make_cohort(),
            dt=0.1,
            observation_interval=0.4,
        )
        b_with = load_building(BUILDING_MAIN_JSON)
        bridge = MIDSimulationBridge(
            config=MIDBridgeConfig(enabled=True, checkpoint_path=str(ETH_LOSO_CKPT), device="cpu", seed=42),
            building=b_with,
        )
        engine_with_mid = SimulationEngine(
            building=b_with,
            registry=_make_cohort(),
            dt=0.1,
            observation_interval=0.4,
            prediction_service=bridge,
        )

        snaps_plain = engine_plain.run_steps(20)
        snaps_mid = engine_with_mid.run_steps(20)

        assert len(snaps_plain) == len(snaps_mid) == 5
        assert bridge.latest_tick_result is not None
        assert bridge.latest_tick_result.valid_prediction_count > 0

        for sp, sm in zip(snaps_plain, snaps_mid):
            assert sp.to_dict() == sm.to_dict()
        assert engine_plain.clock.step_count == engine_with_mid.clock.step_count
        assert engine_plain.clock.timestamp == engine_with_mid.clock.timestamp
        assert len(engine_plain.events) == len(engine_with_mid.events)

    def test_13_repeated_snapshots_do_not_corrupt_history(self, building_main: Building) -> None:
        spy = _SpyStochasticPredictor()
        bridge = MIDSimulationBridge(
            config=MIDBridgeConfig(enabled=True, checkpoint_path=None, observation_interval=0.4, prediction_interval=0.4, horizon=12, k_samples=4),
            building=building_main,
            predictor=spy,
        )
        engine = SimulationEngine(building=building_main, registry=_make_cohort(), dt=0.1, observation_interval=0.4)
        snap0 = engine.latest_snapshot
        snap1 = engine.run_steps(4)[0]

        bridge.process_snapshot(snap0, building=building_main)
        t1_first = bridge.process_snapshot(snap1, building=building_main)
        calls_after_first = len(spy.calls)
        hist_len_first = len(bridge.latest_snapshot.trajectories["ped_1"])  # type: ignore[union-attr]

        # Re-feed identical snap1 -> marked duplicate, history NOT duplicated, predictor NOT re-invoked
        t1_dup = bridge.process_snapshot(snap1, building=building_main)
        assert t1_first.is_duplicate_snapshot is False
        assert t1_dup.is_duplicate_snapshot is True
        assert len(spy.calls) == calls_after_first
        assert len(bridge.latest_snapshot.trajectories["ped_1"]) == hist_len_first == 2  # type: ignore[union-attr]

    def test_14_pedestrians_entering_and_leaving_active_cohort(self, building_main: Building) -> None:
        spy = _SpyStochasticPredictor()
        bridge = MIDSimulationBridge(
            config=MIDBridgeConfig(enabled=True, checkpoint_path=None, observation_interval=0.4, prediction_interval=0.4, horizon=12, k_samples=4),
            building=building_main,
            predictor=spy,
        )
        # t=0.0: ped_a and ped_b active
        s0 = _make_manual_snapshot(
            0, 0.0,
            (
                PedestrianObservation("ped_a", 10.0, 15.0, -1.0, 0.0, 1.0, "active", "exit_left", ()),
                PedestrianObservation("ped_b", 20.0, 15.0, -1.0, 0.0, 1.0, "active", "exit_left", ()),
            ),
        )
        # t=0.4: ped_a & ped_b active, NEW ped_c enters!
        s1 = _make_manual_snapshot(
            4, 0.4,
            (
                PedestrianObservation("ped_a", 9.6, 15.0, -1.0, 0.0, 1.0, "active", "exit_left", ()),
                PedestrianObservation("ped_b", 19.6, 15.0, -1.0, 0.0, 1.0, "active", "exit_left", ()),
                PedestrianObservation("ped_c", 28.0, 15.0, 1.0, 0.0, 1.0, "active", "exit_right", ()),
            ),
        )
        # t=0.8: ped_a EVACUATED, ped_b disappeared from snapshot, ped_c reaches 2 observations!
        s2 = _make_manual_snapshot(
            8, 0.8,
            (
                PedestrianObservation("ped_a", 0.0, 15.0, 0.0, 0.0, 0.0, "evacuated", "exit_left", ()),
                PedestrianObservation("ped_c", 28.4, 15.0, 1.0, 0.0, 1.0, "active", "exit_right", ()),
            ),
        )

        bridge.process_snapshot(s0, building=building_main)
        t1 = bridge.process_snapshot(s1, building=building_main)
        assert t1.predictions["ped_a"].status == BridgePredictionStatus.OK
        assert t1.predictions["ped_b"].status == BridgePredictionStatus.OK
        assert t1.predictions["ped_c"].status == BridgePredictionStatus.INSUFFICIENT_HISTORY

        t2 = bridge.process_snapshot(s2, building=building_main)
        assert "ped_a" not in t2.predictions
        assert t2.skipped_pedestrian_statuses["ped_a"] == "evacuated"
        assert "ped_b" not in t2.predictions
        assert t2.predictions["ped_c"].status == BridgePredictionStatus.OK
        assert t2.predictions["ped_c"].target_exit_id == "exit_right"
