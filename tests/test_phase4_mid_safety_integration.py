"""Phase 4 automated tests: MID prediction safety-layer integration and validation.

Covers all 12 required verification areas using the actual Phase 1 ``building_main.json``
geometry, the existing ``CollisionAvoidanceSafetyLayer`` + ``TrajectorySafetyAdapter``,
and the trained ``eth_eth_loso_mid.pt`` checkpoint.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

from genevac.environment.geometry import Point
from genevac.environment.serialization import load_building
from genevac.pedestrian.models import PedestrianState
from genevac.prediction.data_contract import PredictedPosition, TrajectoryPrediction, TrajectorySnapshot
from genevac.prediction.mid import MultiTrajectoryPrediction
from genevac.prediction.mid_safety_metrics import (
    audit_pairwise_predicted_collision_risk,
    audit_trajectory_displacement,
    audit_trajectory_geometry,
)
from genevac.prediction.mid_simulation_bridge import (
    BridgePredictionStatus,
    DEFAULT_MID_CHECKPOINT_PATH,
    MIDBridgeConfig,
    MIDSimulationBridge,
    SafetyCorrectionStatus,
)
from genevac.prediction.safety import SafetyConfig
from genevac.simulation.engine import SimulationEngine
from genevac.visualization.renderer import EnvironmentRenderer, WorldViewport

BUILDING_MAIN_PATH = Path("pavan-part1-reference/maps/building_main.json")


class _ScriptedStochasticPredictor:
    """Deterministic stochastic predictor for targeted geometry tests on building_main.json.

    Emits controlled raw mean + K=20 samples so the REAL CollisionAvoidanceSafetyLayer
    and TrajectorySafetyAdapter are tested against real walls, obstacles, doorways,
    and nearby pedestrians without bypassing safety logic.
    """

    def __init__(
        self,
        waypoints_by_agent: Dict[str, List[Tuple[float, float]]],
        *,
        k_samples: int = 20,
    ) -> None:
        self.waypoints_by_agent = waypoints_by_agent
        self.k_samples = k_samples

    def predict_samples(
        self,
        snapshot: TrajectorySnapshot,
        agent_id: str,
        k_samples: int = 20,
        horizon: int = 12,
        prediction_interval: float = 0.4,
        context: Any = None,
        seed: Optional[int] = None,
    ) -> MultiTrajectoryPrediction:
        t0 = float(snapshot.current_timestamp)
        base_pts = self.waypoints_by_agent[agent_id]
        # Repeat last point if shorter than horizon
        seq = [base_pts[min(i, len(base_pts) - 1)] for i in range(horizon)]
        mean_preds = tuple(
            PredictedPosition(timestamp=t0 + prediction_interval * (i + 1), x=seq[i][0], y=seq[i][1])
            for i in range(horizon)
        )
        mean_traj = TrajectoryPrediction(
            agent_id=agent_id,
            source_step_index=snapshot.current_step,
            source_timestamp=t0,
            predictions=mean_preds,
        )
        samples: List[TrajectoryPrediction] = []
        eff_k = int(k_samples or self.k_samples)
        for s_idx in range(eff_k):
            # Tiny deterministic spread (+/- 0.04m) preserving exact mean
            offset = ((s_idx - (eff_k - 1) / 2.0) / max(1.0, eff_k)) * 0.08
            s_pts = tuple(
                PredictedPosition(
                    timestamp=t0 + prediction_interval * (i + 1),
                    x=seq[i][0] + offset,
                    y=seq[i][1],
                )
                for i in range(horizon)
            )
            samples.append(
                TrajectoryPrediction(
                    agent_id=agent_id,
                    source_step_index=snapshot.current_step,
                    source_timestamp=t0,
                    predictions=s_pts,
                )
            )
        return MultiTrajectoryPrediction(
            agent_id=agent_id,
            source_step_index=snapshot.current_step,
            source_timestamp=t0,
            samples=tuple(samples),
            mean_prediction=mean_traj,
            sample_diversity=0.02,
            point_walkability=1.0,
            segment_collision_free=1.0,
            walkable_validity=1.0,
            is_trained_model=False,
            sample_count=len(samples),
        )


def _make_two_obs_snapshots(
    building: Any,
    ped_specs: List[Tuple[str, Tuple[float, float], Tuple[float, float], str]],
) -> Tuple[Any, Any]:
    """Build two consecutive read-only Pavan snapshots (t=0.0, t=0.4) at exact positions."""
    from types import SimpleNamespace

    def _snap(step: int, t: float, idx: int) -> Any:
        peds = []
        for pid, p0, p1, exit_id in ped_specs:
            px, py = p0 if idx == 0 else p1
            vx = (p1[0] - p0[0]) / 0.4
            vy = (p1[1] - p0[1]) / 0.4
            peds.append(
                SimpleNamespace(
                    pedestrian_id=pid,
                    id=pid,
                    x=px,
                    y=py,
                    vx=vx,
                    vy=vy,
                    status="active",
                    target_exit_id=exit_id,
                )
            )
        return SimpleNamespace(
            snapshot_id=f"snap_{step:06d}",
            step_count=step,
            timestamp=t,
            dt=0.1,
            observation_interval=0.4,
            pedestrians=tuple(peds),
        )

    return _snap(0, 0.0, 0), _snap(4, 0.4, 1)


def _make_population(building: Any, count: int) -> List[PedestrianState]:
    """Deterministic multi-room population inside building_main.json."""
    spawn_specs = [
        ("ped_1", Point(10.0, 7.0), "room_1", "exit_left"),
        ("ped_2", Point(30.0, 7.0), "room_2", "exit_right"),
        ("ped_3", Point(10.0, 23.0), "room_3", "exit_bottom"),
        ("ped_4", Point(30.0, 23.0), "room_4", "exit_right"),
        ("ped_5", Point(7.5, 9.5), "room_1", "exit_left"),
        ("ped_6", Point(32.5, 9.5), "room_2", "exit_right"),
        ("ped_7", Point(7.5, 20.5), "room_3", "exit_bottom"),
        ("ped_8", Point(32.5, 20.5), "room_4", "exit_right"),
    ]
    peds: List[PedestrianState] = []
    for pid, pos, area_id, exit_id in spawn_specs[:count]:
        peds.append(
            PedestrianState(
                id=pid,
                position=pos,
                current_area_id=area_id,
                target_exit_id=exit_id,
                radius=0.3,
                preferred_speed=1.35,
            )
        )
    return peds


def _snapshot_signature(snap: Any) -> Tuple[Any, ...]:
    """Exact bit-level tuple signature of a SimulationObservationSnapshot."""
    return (
        int(snap.step_count),
        float(snap.timestamp),
        tuple(
            (
                str(p.pedestrian_id),
                float(p.x),
                float(p.y),
                float(p.vx),
                float(p.vy),
                str(getattr(p.status, "value", p.status)),
                str(p.target_exit_id),
            )
            for p in snap.pedestrians
        ),
    )


class TestPhase4MIDSafetyIntegration:
    """Comprehensive tests covering all 12 Phase 4 safety integration requirements."""

    def test_01_02_03_04_wall_intersection_detected_raw_unchanged_ids_and_timestamps_preserved(self) -> None:
        """Tests 1, 2, 3, 4: Raw unchanged, agent IDs, timestamps/horizons valid, wall intersection detected & fixed."""
        building = load_building(BUILDING_MAIN_PATH)
        # Agent in room_1 moving south directly into interior wall wall_int_room1_corr_w (y=13.5, x in [0, 9])
        raw_pts = [(5.0, 12.6 + 0.45 * (i + 1)) for i in range(6)]
        predictor = _ScriptedStochasticPredictor({"ped_wall": raw_pts}, k_samples=20)
        bridge = MIDSimulationBridge(
            MIDBridgeConfig(
                enabled=True,
                horizon=6,
                k_samples=20,
                safety_enabled=True,
                safety_apply_to_samples=True,
            ),
            building=building,
            predictor=predictor,
        )
        s0, s1 = _make_two_obs_snapshots(
            building, [("ped_wall", (5.0, 12.1), (5.0, 12.6), "exit_left")]
        )
        bridge.process_snapshot(s0, building=building)
        tick = bridge.process_snapshot(s1, building=building)

        rec = tick.predictions["ped_wall"]
        assert rec.status == BridgePredictionStatus.OK
        assert rec.safety_enabled is True
        assert rec.safety_status == SafetyCorrectionStatus.CORRECTED_SAFE
        assert rec.safety_result is not None and rec.safety_result.safety_evaluated is True

        # (1) Raw predictions remain completely untouched
        assert rec.mean_prediction is not None
        assert rec.stochastic_prediction is not None
        for idx, (rx, ry) in enumerate(raw_pts):
            assert rec.mean_prediction.predictions[idx].x == pytest.approx(rx)
            assert rec.mean_prediction.predictions[idx].y == pytest.approx(ry)
        assert rec.stochastic_prediction.sample_count == 20

        # (2) Corrected predictions preserve agent ID and target exit ID
        assert rec.safe_mean_prediction is not None
        assert rec.safe_mean_prediction.agent_id == "ped_wall"
        assert rec.target_exit_id == "exit_left"
        assert rec.safe_stochastic_prediction is not None
        assert rec.safe_stochastic_prediction.agent_id == "ped_wall"
        assert rec.safe_stochastic_prediction.sample_count == 20
        for s_traj in rec.safe_stochastic_prediction.samples:
            assert s_traj.agent_id == "ped_wall"

        # (3) Timestamps and horizon remain valid and identical to raw
        assert len(rec.safe_mean_prediction.predictions) == 6
        raw_ts = [p.timestamp for p in rec.mean_prediction.predictions]
        safe_ts = [p.timestamp for p in rec.safe_mean_prediction.predictions]
        assert safe_ts == raw_ts
        assert all(t > 0.4 for t in safe_ts)

        # (4) Independent geometric audit confirms wall violation detected in raw & eliminated in corrected
        assert bridge.adapted_layout is not None
        assert bridge.latest_snapshot is not None
        raw_audit = audit_trajectory_geometry(rec.mean_prediction, bridge.latest_snapshot, bridge.adapted_layout, building=building)
        safe_audit = audit_trajectory_geometry(rec.safe_mean_prediction, bridge.latest_snapshot, bridge.adapted_layout, building=building)
        assert raw_audit.has_wall_violation is True
        assert raw_audit.wall_violation_steps >= 1
        assert safe_audit.has_wall_violation is False
        assert safe_audit.wall_violation_steps == 0

    def test_05_obstacle_intersection_detected_and_corrected(self) -> None:
        """Test 5: Obstacle intersections on building_main obstacle_room1 [4..6]x[4..5.5] detected & resolved."""
        building = load_building(BUILDING_MAIN_PATH)
        # Heading east straight through obstacle_room1 at y=4.75
        raw_pts = [(3.4 + 0.55 * (i + 1), 4.75) for i in range(6)]
        predictor = _ScriptedStochasticPredictor({"ped_obs": raw_pts}, k_samples=6)
        bridge = MIDSimulationBridge(
            MIDBridgeConfig(enabled=True, horizon=6, k_samples=6, safety_enabled=True),
            building=building,
            predictor=predictor,
        )
        s0, s1 = _make_two_obs_snapshots(
            building, [("ped_obs", (2.9, 4.75), (3.4, 4.75), "exit_left")]
        )
        bridge.process_snapshot(s0, building=building)
        tick = bridge.process_snapshot(s1, building=building)
        rec = tick.predictions["ped_obs"]

        assert rec.safety_status == SafetyCorrectionStatus.CORRECTED_SAFE
        assert rec.mean_prediction is not None and rec.safe_mean_prediction is not None
        assert bridge.adapted_layout is not None and bridge.latest_snapshot is not None

        raw_audit = audit_trajectory_geometry(rec.mean_prediction, bridge.latest_snapshot, bridge.adapted_layout, building=building)
        safe_audit = audit_trajectory_geometry(rec.safe_mean_prediction, bridge.latest_snapshot, bridge.adapted_layout, building=building)
        assert raw_audit.has_obstacle_violation is True
        assert safe_audit.has_obstacle_violation is False
        assert safe_audit.has_any_static_violation is False

    def test_06_doorway_openings_remain_traversable(self) -> None:
        """Test 6: Trajectory passing straight through door_room1_corridor (x in [9..11], y=13.5) is NOT blocked."""
        building = load_building(BUILDING_MAIN_PATH)
        # Clean traversal from room_1 through x=10.0 doorway into main_corridor then west toward exit_left
        raw_pts = [
            (10.0, 13.0),
            (10.0, 13.5),
            (10.0, 14.2),
            (10.0, 15.0),
            (9.2, 15.0),
            (8.4, 15.0),
        ]
        predictor = _ScriptedStochasticPredictor({"ped_door": raw_pts}, k_samples=6)
        bridge = MIDSimulationBridge(
            MIDBridgeConfig(enabled=True, horizon=6, k_samples=6, safety_enabled=True),
            building=building,
            predictor=predictor,
        )
        s0, s1 = _make_two_obs_snapshots(
            building, [("ped_door", (10.0, 11.8), (10.0, 12.4), "exit_left")]
        )
        bridge.process_snapshot(s0, building=building)
        tick = bridge.process_snapshot(s1, building=building)
        rec = tick.predictions["ped_door"]

        assert rec.status == BridgePredictionStatus.OK
        assert rec.safety_status == SafetyCorrectionStatus.UNCHANGED_SAFE
        assert rec.safety_result is not None
        assert rec.safety_result.is_raw_safe is True
        assert rec.safety_result.interventions_applied == 0
        assert rec.mean_prediction is not None and rec.safe_mean_prediction is not None
        disp = audit_trajectory_displacement(rec.mean_prediction, rec.safe_mean_prediction)
        assert disp.max_displacement_m == pytest.approx(0.0)

    def test_07_nearby_pedestrian_handling(self) -> None:
        """Test 7: Head-on dynamic pedestrian conflict inside room_1 is detected and resolved."""
        building = load_building(BUILDING_MAIN_PATH)
        # ped_a moving east at y=9.0, ped_b moving west at y=9.0 (head-on conflict)
        pred_a = [(12.4 + 0.45 * (i + 1), 9.0) for i in range(6)]
        pred_b = [(13.6 - 0.45 * (i + 1), 9.0) for i in range(6)]
        predictor = _ScriptedStochasticPredictor({"ped_a": pred_a, "ped_b": pred_b}, k_samples=4)
        bridge = MIDSimulationBridge(
            MIDBridgeConfig(
                enabled=True,
                horizon=6,
                k_samples=4,
                safety_enabled=True,
                safety_config=SafetyConfig(min_pedestrian_separation_m=0.8, hard_margin_m=0.05),
            ),
            building=building,
            predictor=predictor,
        )
        s0, s1 = _make_two_obs_snapshots(
            building,
            [
                ("ped_a", (12.0, 9.0), (12.4, 9.0), "exit_left"),
                ("ped_b", (14.0, 9.0), (13.6, 9.0), "exit_left"),
            ],
        )
        bridge.process_snapshot(s0, building=building)
        tick = bridge.process_snapshot(s1, building=building)
        rec_a = tick.predictions["ped_a"]

        assert rec_a.safety_result is not None
        assert rec_a.safety_result.raw_neighbor_violations >= 1
        assert rec_a.safety_result.adjusted_neighbor_violations == 0
        assert rec_a.safety_status == SafetyCorrectionStatus.CORRECTED_SAFE

        # Also verify pairwise predicted-trajectory risk audit detects the raw conflict
        assert bridge.latest_snapshot is not None
        raw_pair = audit_pairwise_predicted_collision_risk(
            {"ped_a": rec_a.mean_prediction, "ped_b": tick.predictions["ped_b"].mean_prediction},  # type: ignore[dict-item]
            bridge.latest_snapshot,
        )
        assert raw_pair["colliding_pairs"] == 1

    def test_08_infeasible_correction_reported_explicitly(self) -> None:
        """Test 8: Impossible correction (max_correction_distance_m=0.0) reported explicitly as INFEASIBLE."""
        building = load_building(BUILDING_MAIN_PATH)
        raw_pts = [(5.0, 12.6 + 0.55 * (i + 1)) for i in range(4)]
        predictor = _ScriptedStochasticPredictor({"ped_inf": raw_pts}, k_samples=4)
        bridge = MIDSimulationBridge(
            MIDBridgeConfig(
                enabled=True,
                horizon=4,
                k_samples=4,
                safety_enabled=True,
                safety_config=SafetyConfig(max_correction_distance_m=0.0),
            ),
            building=building,
            predictor=predictor,
        )
        s0, s1 = _make_two_obs_snapshots(
            building, [("ped_inf", (5.0, 12.1), (5.0, 12.6), "exit_left")]
        )
        bridge.process_snapshot(s0, building=building)
        tick = bridge.process_snapshot(s1, building=building)
        rec = tick.predictions["ped_inf"]

        assert rec.status == BridgePredictionStatus.OK
        assert rec.safety_status == SafetyCorrectionStatus.INFEASIBLE
        assert rec.has_safe_prediction is False
        assert rec.safety_result is not None
        assert rec.safety_result.is_adjusted_safe is False
        assert rec.safety_result.unresolved_violations >= 1
        assert "unresolved" in rec.safety_error_message.lower()
        # Did not fabricate an arbitrary safe teleport; uncorrectable coordinates stay anchored to raw
        assert rec.mean_prediction is not None and rec.safe_mean_prediction is not None
        assert rec.safe_mean_prediction.predictions[0].y == pytest.approx(raw_pts[0][1])

    def test_09_safety_disabled_preserves_phase2_phase3_behavior(self) -> None:
        """Test 9: With safety_enabled=False, safety does not run and visualization stays in Phase 3 mode."""
        building = load_building(BUILDING_MAIN_PATH)
        raw_pts = [(5.0, 12.6 + 0.45 * (i + 1)) for i in range(4)]
        predictor = _ScriptedStochasticPredictor({"ped_off": raw_pts}, k_samples=4)
        bridge = MIDSimulationBridge(
            MIDBridgeConfig(enabled=True, horizon=4, k_samples=4, safety_enabled=False),
            building=building,
            predictor=predictor,
        )
        s0, s1 = _make_two_obs_snapshots(
            building, [("ped_off", (5.0, 12.1), (5.0, 12.6), "exit_left")]
        )
        bridge.process_snapshot(s0, building=building)
        tick = bridge.process_snapshot(s1, building=building)
        rec = tick.predictions["ped_off"]

        assert tick.safety_enabled is False
        assert tick.total_safety_latency_ms == 0.0
        assert rec.safety_enabled is False
        assert rec.safety_status == SafetyCorrectionStatus.DISABLED
        assert rec.safe_mean_prediction is None
        assert rec.safe_stochastic_prediction is None
        assert rec.safety_result is None
        assert rec.safety_latency_ms == 0.0

        # Verify renderer preserves Phase 3 mode (no safety overlay) when safety is disabled
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame

        pygame.init()
        try:
            screen = pygame.Surface((800, 600))
            viewport = WorldViewport(building.width, building.height, 800, 600, right_panel_width=240)
            renderer = EnvironmentRenderer()
            draw_summary = renderer.draw_predictions(
                screen,
                viewport,
                tick.predictions,
                trajectory_snapshot=bridge.latest_snapshot,
                building=building,
                show_stochastic_samples=True,
            )
            panel_summary = renderer.draw_prediction_status_panel(screen, tick.predictions)
            assert draw_summary["safe_trajectories_drawn"] == 0
            assert draw_summary["mean_trajectories_drawn"] == 1
            assert panel_summary["safety_mode_active"] is False
        finally:
            pygame.quit()

    def test_10_safety_failure_does_not_stop_simulation(self) -> None:
        """Test 10: Exception inside safety layer is isolated; simulation continues and raw prediction survives."""
        building = load_building(BUILDING_MAIN_PATH)

        class _ExplodingSafetyAdapter:
            def apply(self, *args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("simulated safety kernel crash")

        raw_pts = [(10.0, 12.8 + 0.3 * (i + 1)) for i in range(4)]
        predictor = _ScriptedStochasticPredictor({"ped_1": raw_pts}, k_samples=4)
        bridge = MIDSimulationBridge(
            MIDBridgeConfig(enabled=True, horizon=4, k_samples=4, safety_enabled=True),
            building=building,
            predictor=predictor,
            safety_adapter=_ExplodingSafetyAdapter(),  # type: ignore[arg-type]
        )
        peds = _make_population(building, 1)
        engine = SimulationEngine(
            building=building,
            registry=peds,
            dt=0.1,
            observation_interval=0.4,
            prediction_service=bridge,
        )
        snaps = engine.run_steps(12)
        assert len(snaps) == 3  # Emits at observation_interval=0.4s (steps 4, 8, 12)
        assert engine.clock.step_count == 12

        rec = bridge.latest_predictions["ped_1"]
        assert rec.status == BridgePredictionStatus.OK
        assert rec.mean_prediction is not None
        assert rec.stochastic_prediction is not None
        assert rec.safety_status == SafetyCorrectionStatus.SAFETY_FAILED
        assert "simulated safety kernel crash" in rec.safety_error_message
        assert rec.safe_mean_prediction is None

    def test_11_12_real_mid_multi_pedestrian_stochastic_and_bit_identical_simulation(self) -> None:
        """Tests 11 & 12: Real trained MID + K=20 samples + safety + visualization keep simulation bit-identical."""
        assert DEFAULT_MID_CHECKPOINT_PATH.is_file(), f"Missing trained checkpoint: {DEFAULT_MID_CHECKPOINT_PATH}"
        building = load_building(BUILDING_MAIN_PATH)

        # Mode A: MID only (safety disabled)
        bridge_raw = MIDSimulationBridge(
            MIDBridgeConfig(
                enabled=True,
                checkpoint_path=str(DEFAULT_MID_CHECKPOINT_PATH),
                seed=42,
                safety_enabled=False,
            ),
            building=building,
        )
        eng_raw = SimulationEngine(
            building=building,
            registry=_make_population(building, 4),
            dt=0.1,
            observation_interval=0.4,
            prediction_service=bridge_raw,
        )
        snaps_raw = eng_raw.run_steps(16)

        # Mode B: MID + safety
        bridge_safe = MIDSimulationBridge(
            MIDBridgeConfig(
                enabled=True,
                checkpoint_path=str(DEFAULT_MID_CHECKPOINT_PATH),
                seed=42,
                safety_enabled=True,
                safety_apply_to_samples=True,
            ),
            building=building,
        )
        eng_safe = SimulationEngine(
            building=building,
            registry=_make_population(building, 4),
            dt=0.1,
            observation_interval=0.4,
            prediction_service=bridge_safe,
        )
        snaps_safe = eng_safe.run_steps(16)

        # Mode C: MID + safety + headless Pygame visualization
        bridge_viz = MIDSimulationBridge(
            MIDBridgeConfig(
                enabled=True,
                checkpoint_path=str(DEFAULT_MID_CHECKPOINT_PATH),
                seed=42,
                safety_enabled=True,
                safety_apply_to_samples=True,
            ),
            building=building,
        )
        eng_viz = SimulationEngine(
            building=building,
            registry=_make_population(building, 4),
            dt=0.1,
            observation_interval=0.4,
            prediction_service=bridge_viz,
        )
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame

        pygame.init()
        try:
            screen = pygame.Surface((1100, 720))
            viewport = WorldViewport(building.width, building.height, 1100, 720, right_panel_width=310)
            renderer = EnvironmentRenderer()
            snaps_viz = []
            for _ in range(16):
                snap = eng_viz.step()
                if snap is not None:
                    snaps_viz.append(snap)
                renderer.draw(
                    screen,
                    building,
                    viewport,
                    engine=eng_viz,
                    show_predictions=True,
                    show_stochastic_samples=True,
                    show_status_panel=True,
                    show_safety_overlay=True,
                )
            assert renderer.last_render_summary["safe_trajectories_drawn"] == 4
            assert renderer.last_render_summary["stochastic_samples_drawn"] == 80
        finally:
            pygame.quit()

        # (11) Bit-identical authoritative simulation snapshots across all 3 modes
        assert [_snapshot_signature(s) for s in snaps_raw] == [_snapshot_signature(s) for s in snaps_safe]
        assert [_snapshot_signature(s) for s in snaps_raw] == [_snapshot_signature(s) for s in snaps_viz]

        # (12) Multi-pedestrian + K=20 stochastic sample preservation & exact raw equivalence vs MID-only
        assert len(bridge_safe.latest_predictions) == 4
        for pid, rec_safe in bridge_safe.latest_predictions.items():
            rec_raw = bridge_raw.latest_predictions[pid]
            assert rec_safe.status == BridgePredictionStatus.OK
            assert rec_safe.mean_prediction == rec_raw.mean_prediction
            assert rec_safe.stochastic_prediction is not None
            assert rec_safe.stochastic_prediction.sample_count == 20
            assert rec_safe.safe_mean_prediction is not None
            assert rec_safe.safe_mean_prediction.agent_id == pid
            assert rec_safe.safe_stochastic_prediction is not None
            assert rec_safe.safe_stochastic_prediction.sample_count == 20
            assert len(rec_safe.sample_safety_results) == 20
            assert rec_safe.prediction_provenance.get("raw_prediction_preserved") is True
            assert rec_safe.prediction_provenance.get("is_trained_model") is True
