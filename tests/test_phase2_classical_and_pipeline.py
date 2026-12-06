"""Focused Phase 2 tests for Classical Models (SFM, CV) and Dataset Pipeline.

Covers:
- SFM desired movement toward exit, pedestrian repulsion, wall/obstacle avoidance,
  exit detection/evacuation completion, reproducibility, and evacuation metrics.
- ConstantVelocityPredictor with known trajectories, varying history lengths /
  velocity_window, irregular timestamps, and duplicate timestamp rejection.
- Dataset loading, invertible CoordinateTransform, temporal resampling with gap guard,
  sliding windows, multi-agent neighbor alignment (zero future leakage), and
  DatasetQualityReport for missing/malformed observations.
- Scene-level split leakage prevention & reproducible scene split manifests.
- Layout-level and layout-family split leakage prevention (held-out family).
- End-to-end conversion into EvaluationSample/TrajectorySnapshot and evaluation
  through Phase 1 PredictionEvaluator.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from genevac.environment.builder import create_initial_building
from genevac.environment.geometry import Point
from genevac.pedestrian.models import PedestrianState, PedestrianStatus, Velocity2D
from genevac.prediction import (
    ConstantVelocityPredictor,
    CoordinateTransform,
    PredictionEvaluator,
    SFMConfig,
    SimulationEvacuationBaseline,
    SocialForceEvacuationBaseline,
    TrajectoryCategory,
    TrajectoryObservation,
    TrajectoryPredictor,
    TrajectorySnapshot,
    TrajectoryValidationError,
    build_multi_agent_samples,
    check_scene_leakage,
    load_eth_ucy,
    load_sdd_table,
    load_simulation_samples_by_split,
    normalize_tracks,
    resample_track_with_gap_guard,
    run_sfm_benchmark,
    spawn_sfm_population,
    split_by_scene,
    write_scene_split_manifest,
)
from genevac.prediction.simulation_recorder import record_full_run
from genevac.prediction.simulation_split import (
    check_leakage,
    load_split_manifest,
    split_by_layout_family,
    write_split_manifest,
)
from genevac.simulation.engine import SimulationEngine


# ---------------------------------------------------------------------------
# 1. Social Force Model (SFM) Evacuation Baseline Tests
# ---------------------------------------------------------------------------


class TestSFMEvacuationBaseline:
    def test_sfm_implements_simulation_baseline_not_trajectory_predictor(self):
        building = create_initial_building()
        ped = PedestrianState(
            id="p1",
            position=Point(5.0, 15.0),
            velocity=Velocity2D(0.0, 0.0),
            preferred_speed=1.34,
            radius=0.3,
            target_exit_id="exit_left",
        )
        sfm = SocialForceEvacuationBaseline(building, [ped], config=SFMConfig(max_steps=100))
        assert isinstance(sfm, SimulationEvacuationBaseline)
        assert not isinstance(sfm, TrajectoryPredictor)

    def test_sfm_desired_movement_and_exit_evacuation(self):
        building = create_initial_building()
        # Start in main corridor (y=15.0) near exit_left (x=0.0, y in [14, 16])
        ped = PedestrianState(
            id="p_corridor",
            position=Point(4.0, 15.0),
            velocity=Velocity2D(0.0, 0.0),
            preferred_speed=1.34,
            radius=0.3,
            target_exit_id="exit_left",
        )
        sfm = SocialForceEvacuationBaseline(building, [ped], config=SFMConfig(dt_s=0.1, max_steps=100))
        sfm.step()
        # Moved left toward exit_left
        assert sfm.pedestrians[0].position.x < 4.0

        metrics = sfm.run()
        assert metrics.evacuated_count == 1
        assert metrics.remaining_count == 0
        assert metrics.termination_reason == "evacuation_completed"
        assert "p_corridor" in metrics.individual_evacuation_times
        assert metrics.total_evacuation_time_s > 0.0
        assert metrics.throughput_ped_per_s > 0.0
        assert sfm.pedestrians[0].status == PedestrianStatus.EVACUATED
        # Calling step() after completion is a no-op
        assert sfm.step() == 0

    def test_sfm_pedestrian_repulsion_separates_close_agents(self):
        building = create_initial_building()
        p1 = PedestrianState(
            id="p1", position=Point(10.0, 15.0), velocity=Velocity2D(0.0, 0.0),
            preferred_speed=1.34, radius=0.3, target_exit_id="exit_left",
        )
        p2 = PedestrianState(
            id="p2", position=Point(10.5, 15.0), velocity=Velocity2D(0.0, 0.0),
            preferred_speed=1.34, radius=0.3, target_exit_id="exit_right",
        )
        sfm = SocialForceEvacuationBaseline(building, [p1, p2], config=SFMConfig())
        fx1, fy1 = sfm.compute_pedestrian_repulsion(p1, [p1, p2])
        fx2, fy2 = sfm.compute_pedestrian_repulsion(p2, [p1, p2])
        # p1 is left of p2 -> repelled left (fx1 < 0); p2 is right of p1 -> repelled right (fx2 > 0)
        assert fx1 < -1.0
        assert fx2 > 1.0
        assert abs(fx1 + fx2) < 1e-6

    def test_sfm_wall_and_obstacle_repulsion_and_containment(self):
        building = create_initial_building()
        # Place pedestrian close to top wall of corridor (y=13.5)
        ped = PedestrianState(
            id="p_wall", position=Point(15.0, 13.85), velocity=Velocity2D(0.0, -0.5),
            preferred_speed=1.34, radius=0.3, target_exit_id="exit_left",
        )
        sfm = SocialForceEvacuationBaseline(building, [ped], config=SFMConfig(dt_s=0.1, max_steps=20))
        _, fy_wall = sfm.compute_wall_obstacle_repulsion(ped)
        # Wall at y=13.5 is above ped (y=13.85) -> repulsion pushes downward (+Y)
        assert fy_wall > 0.0

        for _ in range(15):
            sfm.step()
            # Pedestrian must never tunnel outside corridor/building bounds
            assert 0.0 <= sfm.pedestrians[0].position.x <= building.width
            assert 0.0 <= sfm.pedestrians[0].position.y <= building.height

    def test_sfm_reproducible_and_benchmark_runner_saves_json(self, tmp_path: Path):
        building = create_initial_building()
        cfg = SFMConfig(dt_s=0.1, max_steps=120)
        peds1 = spawn_sfm_population(building, 4, seed=99, config=cfg)
        peds2 = spawn_sfm_population(building, 4, seed=99, config=cfg)

        m1 = SocialForceEvacuationBaseline(building, peds1, config=cfg, seed=99).run()
        m2 = SocialForceEvacuationBaseline(building, peds2, config=cfg, seed=99).run()
        assert m1 == m2

        out_json = tmp_path / "sfm_bench.json"
        report = run_sfm_benchmark(
            layouts=[building],
            seeds=[42, 43],
            population_size=4,
            config=cfg,
            output_json=out_json,
        )
        assert out_json.is_file()
        loaded = json.loads(out_json.read_text(encoding="utf-8"))
        assert loaded["total_runs"] == 2
        assert loaded["runs"][0]["peak_density_ped_per_m2"] >= 0.0


# ---------------------------------------------------------------------------
# 2. Strengthened Constant Velocity Baseline Tests
# ---------------------------------------------------------------------------


class TestStrengthenedConstantVelocity:
    def test_cv_known_trajectory_and_configurable_velocity_window(self):
        obs = tuple(
            TrajectoryObservation(
                agent_id="p1",
                step_index=i,
                timestamp=round(i * 0.4, 6),
                x=1.0 + 1.5 * i * 0.4,
                y=2.0 - 0.5 * i * 0.4,
                category=TrajectoryCategory.OBSERVED,
            )
            for i in range(6)
        )
        snap = TrajectorySnapshot(
            current_step=5, current_timestamp=obs[-1].timestamp, timestep=0.4, trajectories={"p1": obs}
        )
        for win in (2, 4):
            cv = ConstantVelocityPredictor(velocity_window=win)
            pred = cv.predict(snap, "p1", horizon=3, prediction_interval=0.4)
            assert len(pred.predictions) == 3
            assert pred.predictions[-1].timestamp == pytest.approx(2.0 + 1.2)
            assert pred.predictions[-1].x == pytest.approx(1.0 + 1.5 * 3.2)
            assert pred.predictions[-1].y == pytest.approx(2.0 - 0.5 * 3.2)

    def test_cv_rejects_duplicate_timestamps_anywhere_in_history(self):
        obs = (
            TrajectoryObservation("p1", 0, 0.0, 0.0, 0.0, TrajectoryCategory.OBSERVED),
            TrajectoryObservation("p1", 1, 0.0, 0.5, 0.0, TrajectoryCategory.OBSERVED),  # duplicate!
            TrajectoryObservation("p1", 2, 0.4, 1.0, 0.0, TrajectoryCategory.OBSERVED),
        )
        snap = TrajectorySnapshot(current_step=2, current_timestamp=0.4, timestep=0.4, trajectories={"p1": obs})
        with pytest.raises(TrajectoryValidationError, match="Duplicate or non-increasing timestamp"):
            ConstantVelocityPredictor().predict(snap, "p1", horizon=2, prediction_interval=0.4)


# ---------------------------------------------------------------------------
# 3. Dataset Preprocessing, Coordinate Transform, Resampling & Multi-Agent Tests
# ---------------------------------------------------------------------------


class TestDatasetPreprocessingAndSplitting:
    def test_coordinate_transform_round_trip_and_track_normalization(self, tmp_path: Path):
        fx = tmp_path / "eth_fx.txt"
        fx.write_text("0 1 2.0 3.0\n10 1 4.0 5.0\n20 1 6.0 7.0\n", encoding="utf-8")
        tracks = load_eth_ucy(fx)

        tf = CoordinateTransform(
            source_units="metres", scale_x=2.0, scale_y=2.0, offset_x=1.0, offset_y=1.0, flip_y=True, source_fps=25.0
        )
        norm = normalize_tracks(tracks, tf)
        # (2.0, 3.0) -> x_int = (2-1)*2 = 2.0, y_int = -((3-1)*2) = -4.0
        assert norm["1"][0].x == pytest.approx(2.0)
        assert norm["1"][0].y == pytest.approx(-4.0)
        # Exact inverse round-trip back to source coordinates
        x_back, y_back = tf.to_source(norm["1"][0].x, norm["1"][0].y)
        assert x_back == pytest.approx(2.0)
        assert y_back == pytest.approx(3.0)

    def test_sdd_loader_and_temporal_resampling_with_gap_guard(self, tmp_path: Path):
        sdd = tmp_path / "sdd_world.csv"
        sdd.write_text(
            "track_id,timestamp,x,y\n"
            "a1,0.0,0.0,0.0\n"
            "a1,0.2,1.0,0.0\n"
            "a1,0.4,2.0,0.0\n"
            "a1,5.0,10.0,0.0\n"  # large 4.6s gap -> must NOT be interpolated across!
            "a1,5.2,11.0,0.0\n"
            "a1,5.4,12.0,0.0\n",
            encoding="utf-8",
        )
        tracks = load_sdd_table(sdd, coordinates_in_metres=True)
        segments = resample_track_with_gap_guard(tracks["a1"], target_dt=0.1, max_gap_seconds=1.0)
        # Must split into 2 separate segments rather than bridging the 4.6s gap
        assert len(segments) == 2
        assert segments[0][-1].timestamp == pytest.approx(0.4)
        assert segments[1][0].timestamp == pytest.approx(5.0)
        assert segments[0][1].x == pytest.approx(0.5)  # linear interpolation at t=0.1

    def test_multi_agent_neighbor_alignment_no_future_leakage_and_quality_report(self):
        # 2 valid agents (20 steps each -> 8 hist + 12 fut), 1 short agent (skipped), 1 bad agent (rejected)
        tracks = {
            "p1": [
                TrajectoryObservation("p1", i, round(i * 0.4, 6), float(i), 0.0, TrajectoryCategory.OBSERVED)
                for i in range(20)
            ],
            "p2": [
                TrajectoryObservation("p2", i, round(i * 0.4, 6), float(i), 1.5, TrajectoryCategory.OBSERVED)
                for i in range(20)
            ],
            "p_short": [
                TrajectoryObservation("p_short", i, round(i * 0.4, 6), float(i), 5.0, TrajectoryCategory.OBSERVED)
                for i in range(5)
            ],
            "p_bad": [
                TrajectoryObservation("wrong_id", 0, 0.0, 0.0, 0.0, TrajectoryCategory.OBSERVED),
                TrajectoryObservation("wrong_id", 1, 0.4, 1.0, 0.0, TrajectoryCategory.OBSERVED),
            ],
        }
        report = build_multi_agent_samples(
            tracks,
            history_length=8,
            prediction_horizon=12,
            stride=1,
            neighbor_radius_m=5.0,
            max_neighbors=4,
            expected_dt=0.4,
            require_regular_dt=True,
        )
        assert report.total_agents == 4
        assert report.valid_agents == 2
        assert report.skipped_samples == 1  # p_short
        assert report.rejected_samples == 1  # p_bad
        assert report.accepted_samples == 2  # 1 window each for p1 and p2

        sample_p1 = next(s for s in report.samples if s.agent_id == "p1")
        assert len(sample_p1.neighbor_trajectories) == 1
        nbr_id, nbr_seq = sample_p1.neighbor_trajectories[0]
        assert nbr_id == "p2"
        # Strict no-future-leakage invariant on neighbor observations
        assert all(obs.timestamp <= sample_p1.reference_timestamp for obs in nbr_seq)

        # Evaluate directly with Phase 1 PredictionEvaluator + ConstantVelocityPredictor
        ev_report = PredictionEvaluator(ConstantVelocityPredictor()).evaluate_samples(
            report.samples, timestep=0.4
        )
        assert ev_report.evaluated_samples == 2
        assert ev_report.mean_ade == pytest.approx(0.0, abs=1e-6)
        assert ev_report.mean_fde == pytest.approx(0.0, abs=1e-6)

    def test_scene_level_split_and_manifest_prevent_leakage(self, tmp_path: Path):
        scenes = ["eth", "hotel", "univ", "zara1", "zara2"]
        s1 = split_by_scene(scenes, test_scenes=["eth"], seed=42)
        s2 = split_by_scene(scenes, test_scenes=["eth"], seed=42)
        assert s1 == s2
        assert s1["test"] == ["eth"]
        assert check_scene_leakage(s1) == []

        mfst = write_scene_split_manifest(s1, tmp_path / "scene_split.json", strategy="leave_one_scene_out", seed=42)
        loaded = json.loads(mfst.read_text(encoding="utf-8"))
        assert loaded["splits"]["test"] == ["eth"]

        # Verify leakage detector catches a scene placed in two splits
        leaking = {"train": ["eth", "hotel"], "test": ["eth"]}
        assert len(check_scene_leakage(leaking)) >= 1

    def test_layout_family_split_isolates_held_out_family_and_loads_sim_samples(self, tmp_path: Path):
        layout_to_runs = {
            "hall_1": ["r1", "r2"],
            "hall_2": ["r3"],
            "corridor_1": ["r4"],
            "atrium_heldout": ["r5", "r6"],
        }
        layout_to_family = {
            "hall_1": "hall",
            "hall_2": "hall",
            "corridor_1": "corridor",
            "atrium_heldout": "atrium",
        }
        assignments = split_by_layout_family(
            layout_to_runs,
            layout_to_family,
            held_out_families=["atrium"],
            seed=42,
        )
        assert assignments["r5"] == "test"
        assert assignments["r6"] == "test"
        assert assignments["r1"] == assignments["r2"]  # same layout stays together

        run_to_layout = {rid: lid for lid, rids in layout_to_runs.items() for rid in rids}
        run_to_family = {rid: layout_to_family[lid] for rid, lid in run_to_layout.items()}
        assert check_leakage(
            assignments,
            run_to_layout=run_to_layout,
            run_to_family=run_to_family,
            held_out_families=["atrium"],
        ) == []

        # Persist and reload manifest
        split_file = tmp_path / "layout_family_split.json"
        write_split_manifest(
            assignments,
            split_file,
            seed=42,
            extra_meta={"layout_to_family": layout_to_family, "held_out_families": ["atrium"]},
        )
        assert load_split_manifest(split_file) == assignments

        # End-to-end synthetic workflow: SimulationEngine -> record_full_run -> load_simulation_samples_by_split -> PredictionEvaluator
        building = create_initial_building()
        peds = [
            PedestrianState(
                id="sp1", position=Point(15.0, 15.0), velocity=Velocity2D(0.0, 0.0),
                preferred_speed=1.34, radius=0.3, target_exit_id="exit_left",
            ),
            PedestrianState(
                id="sp2", position=Point(18.0, 15.0), velocity=Velocity2D(0.0, 0.0),
                preferred_speed=1.34, radius=0.3, target_exit_id="exit_left",
            ),
        ]
        engine = SimulationEngine(building=building, registry=peds, dt=0.1)
        meta, _ = record_full_run(
            engine,
            scenario_id="sc_phase2",
            layout_id="building_main",
            seed=42,
            trajectories_dir=tmp_path / "traj",
            manifests_dir=tmp_path / "mfst",
            events_dir=tmp_path / "evts",
            max_steps=30,
        )
        by_split = load_simulation_samples_by_split(
            tmp_path / "mfst",
            {meta.run_id: "test"},
            history_length=8,
            prediction_horizon=12,
            stride=1,
        )
        assert len(by_split["test"]) > 0
        ev = PredictionEvaluator(ConstantVelocityPredictor()).evaluate_samples(
            by_split["test"], timestep=0.1
        )
        assert ev.evaluated_samples == len(by_split["test"])
        assert math.isfinite(ev.mean_ade)
