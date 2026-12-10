"""Comprehensive unit and integration test suite for GenEvac dataset generation pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import pytest

from genevac.datasets import (
    ConflictResolution,
    DatasetConfig,
    DatasetError,
    DatasetPipeline,
    DatasetValidationError,
    DatasetValidator,
    DatasetWriter,
    EventStreamWriter,
    ExperimentMatrixConfig,
    ExperimentPlanner,
    FailurePolicy,
    LayoutVariantSpec,
    PlannedRunSpec,
    PopulationVariantSpec,
    RunIdCollisionError,
    RunValidator,
    SimulationRunExecutor,
    SimulationStoppingCondition,
    TrajectoryStreamWriter,
    build_run_id,
    compute_run_specification_fingerprint,
)
from genevac.experiments.scenario import RunStatus, TerminationReason
from genevac.pedestrian.models import PedestrianState, PedestrianStatus, Velocity2D
from genevac.prediction.data_contract import TrajectoryCategory, TrajectoryObservation, TrajectoryValidator
from genevac.simulation.engine import SimulationEngine


# ==============================================================================
# 1. Planning and Run Identity Tests
# ==============================================================================

class TestPlanningAndRunIdentity:
    """Tests for deterministic run planning, fingerprinting, and collision detection."""

    def test_full_fingerprint_and_16_char_suffix(self):
        spec_dict = {"param_b": 2, "param_a": 1}
        full_fp, suffix = compute_run_specification_fingerprint(spec_dict)
        assert len(full_fp) == 64
        assert len(suffix) == 16
        assert full_fp.startswith(suffix)

    def test_deterministic_run_planning(self):
        matrix = ExperimentMatrixConfig(
            matrix_id="matrix_plan_test",
            layouts=[
                LayoutVariantSpec(family="bottleneck", variant_name="v1", parameters={"room_width": 20.0}),
                LayoutVariantSpec(family="open_hall", variant_name="v2", parameters={"width": 25.0}),
            ],
            env_seeds=[10, 20],
            populations=[
                PopulationVariantSpec(count=5),
                PopulationVariantSpec(count=10),
            ],
            pop_seeds=[101, 102],
        )
        planned = ExperimentPlanner.plan_matrix(matrix)
        # Expected count: 2 layouts * 2 env_seeds * 2 pops * 2 pop_seeds = 16 runs
        assert len(planned) == 16
        assert len({r.run_id for r in planned}) == 16

        # Second planning run must produce identical order and run_ids
        planned_2 = ExperimentPlanner.plan_matrix(matrix)
        assert [r.run_id for r in planned] == [r.run_id for r in planned_2]
        assert [r.full_spec_fingerprint for r in planned] == [r.full_spec_fingerprint for r in planned_2]

    def test_fingerprint_changes_on_any_dimension_change(self):
        base_layout = LayoutVariantSpec(family="bottleneck", variant_name="v1", parameters={"constriction_width": 1.5})
        base_pop = PopulationVariantSpec(count=5)
        base_spec = ExperimentPlanner.create_planned_spec(
            layout=base_layout,
            env_seed=42,
            population=base_pop,
            pop_seed=101,
            dt=0.1,
            observation_interval=0.4,
        )

        # 1. Change layout parameter
        diff_layout = LayoutVariantSpec(family="bottleneck", variant_name="v1", parameters={"constriction_width": 1.6})
        spec_diff_layout = ExperimentPlanner.create_planned_spec(
            layout=diff_layout, env_seed=42, population=base_pop, pop_seed=101
        )
        assert spec_diff_layout.full_spec_fingerprint != base_spec.full_spec_fingerprint
        assert spec_diff_layout.run_id != base_spec.run_id

        # 2. Change env seed
        spec_diff_env = ExperimentPlanner.create_planned_spec(
            layout=base_layout, env_seed=43, population=base_pop, pop_seed=101
        )
        assert spec_diff_env.full_spec_fingerprint != base_spec.full_spec_fingerprint

        # 3. Change pop count
        spec_diff_count = ExperimentPlanner.create_planned_spec(
            layout=base_layout, env_seed=42, population=PopulationVariantSpec(count=6), pop_seed=101
        )
        assert spec_diff_count.full_spec_fingerprint != base_spec.full_spec_fingerprint

        # 4. Change pop seed
        spec_diff_pop_seed = ExperimentPlanner.create_planned_spec(
            layout=base_layout, env_seed=42, population=base_pop, pop_seed=102
        )
        assert spec_diff_pop_seed.full_spec_fingerprint != base_spec.full_spec_fingerprint

        # 5. Change dt
        spec_diff_dt = ExperimentPlanner.create_planned_spec(
            layout=base_layout, env_seed=42, population=base_pop, pop_seed=101, dt=0.05
        )
        assert spec_diff_dt.full_spec_fingerprint != base_spec.full_spec_fingerprint

        # 6. Change stopping condition
        spec_diff_stop = ExperimentPlanner.create_planned_spec(
            layout=base_layout,
            env_seed=42,
            population=base_pop,
            pop_seed=101,
            stopping_condition=SimulationStoppingCondition(max_steps=500),
        )
        assert spec_diff_stop.full_spec_fingerprint != base_spec.full_spec_fingerprint


# ==============================================================================
# 2. Environment and Population Integration Tests
# ==============================================================================

class TestEnvironmentAndPopulationIntegration:
    """Tests layout generation, environment deduplication, and population determinism."""

    def test_environment_deduplication(self, tmp_path):
        cfg = DatasetConfig(dataset_name="test_env_dedup", output_dir=tmp_path)
        pipeline = DatasetPipeline(cfg)

        matrix = ExperimentMatrixConfig(
            matrix_id="env_dedup_matrix",
            layouts=[
                LayoutVariantSpec(family="bottleneck", variant_name="v1", parameters={"room_width": 20.0, "room_height": 10.0, "constriction_width": 1.5}),
            ],
            env_seeds=[42],  # 1 environment
            populations=[
                PopulationVariantSpec(count=2),
                PopulationVariantSpec(count=4),
            ],  # 2 different populations
            pop_seeds=[101, 102],  # 2 pop seeds
            stopping_condition=SimulationStoppingCondition(max_steps=10),
        )

        res = pipeline.execute_matrix(matrix)
        assert res["total_completed"] == 4
        # Exactly 1 environment file must have been created in environments/
        env_files = list((tmp_path / "environments").glob("*.json"))
        assert len(env_files) == 1
        assert res["manifest"]["total_environments"] == 1

    def test_environment_cache_identity_with_different_parameters(self, tmp_path):
        """Verifies that two layouts with same family, variant name, and seed but different parameters
        do not accidentally reuse the cached building from the first variant."""
        cfg = DatasetConfig(dataset_name="test_cache_identity", output_dir=tmp_path)
        pipeline = DatasetPipeline(cfg)

        matrix = ExperimentMatrixConfig(
            matrix_id="cache_identity_matrix",
            layouts=[
                # Same family "bottleneck", same variant_name "shared_name", same env_seed 42, but different dimensions:
                LayoutVariantSpec(family="bottleneck", variant_name="shared_name", parameters={"room_width": 20.0, "room_height": 10.0, "constriction_width": 1.2}),
                LayoutVariantSpec(family="bottleneck", variant_name="shared_name", parameters={"room_width": 30.0, "room_height": 15.0, "constriction_width": 2.0}),
            ],
            env_seeds=[42],
            populations=[PopulationVariantSpec(count=2)],
            pop_seeds=[101],
            stopping_condition=SimulationStoppingCondition(max_steps=10),
        )

        res = pipeline.execute_matrix(matrix)
        assert res["total_completed"] == 2
        # Must produce 2 distinct environment files on disk because parameters differ
        env_files = list((tmp_path / "environments").glob("*.json"))
        assert len(env_files) == 2
        assert res["manifest"]["total_environments"] == 2

        # Verify that the two runs have distinct specification fingerprints
        runs = res["manifest"]["runs"]
        assert len(runs) == 2
        assert runs[0]["full_spec_fingerprint"] != runs[1]["full_spec_fingerprint"]

    def test_all_three_layout_families(self, tmp_path):
        cfg = DatasetConfig(dataset_name="test_3_families", output_dir=tmp_path)
        pipeline = DatasetPipeline(cfg)

        matrix = ExperimentMatrixConfig(
            matrix_id="three_families",
            layouts=[
                LayoutVariantSpec(family="bottleneck", variant_name="bn", parameters={"room_width": 20.0, "room_height": 10.0, "constriction_width": 1.5}),
                LayoutVariantSpec(family="open_hall", variant_name="oh", parameters={"width": 20.0, "height": 15.0, "pillar_rows": 1, "pillar_cols": 1}),
                LayoutVariantSpec(family="corridor_network", variant_name="cn", parameters={"spine_length": 25.0, "spine_width": 3.0, "junction_type": "T_JUNCTION"}),
            ],
            env_seeds=[50],
            populations=[PopulationVariantSpec(count=2)],
            pop_seeds=[200],
            stopping_condition=SimulationStoppingCondition(max_steps=15),
        )

        res = pipeline.execute_matrix(matrix)
        assert res["total_completed"] == 3
        assert res["total_failed"] == 0
        assert res["manifest"]["total_environments"] == 3

    def test_population_determinism(self, tmp_path):
        spec1 = ExperimentPlanner.create_planned_spec(
            layout=LayoutVariantSpec(family="bottleneck", variant_name="std", parameters={"room_width": 20.0, "room_height": 10.0}),
            env_seed=42,
            population=PopulationVariantSpec(count=4),
            pop_seed=777,
            stopping_condition=SimulationStoppingCondition(max_steps=10),
        )
        spec2 = ExperimentPlanner.create_planned_spec(
            layout=LayoutVariantSpec(family="bottleneck", variant_name="std", parameters={"room_width": 20.0, "room_height": 10.0}),
            env_seed=42,
            population=PopulationVariantSpec(count=4),
            pop_seed=777,
            stopping_condition=SimulationStoppingCondition(max_steps=10),
        )

        dir1 = tmp_path / "run1"
        dir2 = tmp_path / "run2"
        sum1 = SimulationRunExecutor.execute(spec1, dir1)
        sum2 = SimulationRunExecutor.execute(spec2, dir2)

        with open(dir1 / "trajectories.jsonl") as f1, open(dir2 / "trajectories.jsonl") as f2:
            lines1 = f1.readlines()
            lines2 = f2.readlines()

        assert lines1 == lines2


# ==============================================================================
# 3. Trajectory Recording, Cadence, and Validation Tests
# ==============================================================================

class TestTrajectoryRecordingAndValidation:
    """Tests observation capture, duplicate prevention, and monotonicity."""

    def test_initial_observation_at_step_0(self, tmp_path):
        spec = ExperimentPlanner.create_planned_spec(
            layout=LayoutVariantSpec(family="bottleneck", variant_name="std", parameters={"room_width": 20.0, "room_height": 10.0}),
            env_seed=42,
            population=PopulationVariantSpec(count=3),
            pop_seed=101,
            stopping_condition=SimulationStoppingCondition(max_steps=10),
        )
        staging = tmp_path / "staging"
        SimulationRunExecutor.execute(spec, staging)

        step_0_found = set()
        with open(staging / "trajectories.jsonl") as f:
            for line in f:
                rec = json.loads(line)
                if rec["step_index"] == 0:
                    assert rec["timestamp"] == 0.0
                    step_0_found.add(rec["agent_id"])

        assert len(step_0_found) == 3

    def test_final_non_stride_observation_recorded(self, tmp_path):
        # observation_interval=0.4 on dt=0.1 means observation stride is 4 steps (steps 0, 4, 8, 12, ...)
        # max_steps=7 terminates on step 7 (not an observation tick!)
        spec = ExperimentPlanner.create_planned_spec(
            layout=LayoutVariantSpec(family="bottleneck", variant_name="std", parameters={"room_width": 20.0, "room_height": 10.0}),
            env_seed=42,
            population=PopulationVariantSpec(count=2),
            pop_seed=101,
            dt=0.1,
            observation_interval=0.4,
            stopping_condition=SimulationStoppingCondition(max_steps=7),
        )
        staging = tmp_path / "staging"
        SimulationRunExecutor.execute(spec, staging)

        steps_recorded = set()
        has_final_flag = False
        with open(staging / "trajectories.jsonl") as f:
            for line in f:
                rec = json.loads(line)
                steps_recorded.add(rec["step_index"])
                if rec.get("is_final"):
                    has_final_flag = True

        # Must record step 0, regular stride step 4, and final step 7!
        assert 0 in steps_recorded
        assert 4 in steps_recorded
        assert 7 in steps_recorded
        assert has_final_flag is True

    def test_no_duplicate_snapshot_when_stride_coincides(self, tmp_path):
        # max_steps=8 terminates on step 8, which IS an observation tick (stride is 4)
        spec = ExperimentPlanner.create_planned_spec(
            layout=LayoutVariantSpec(family="bottleneck", variant_name="std", parameters={"room_width": 20.0, "room_height": 10.0}),
            env_seed=42,
            population=PopulationVariantSpec(count=2),
            pop_seed=101,
            dt=0.1,
            observation_interval=0.4,
            stopping_condition=SimulationStoppingCondition(max_steps=8),
        )
        staging = tmp_path / "staging"
        SimulationRunExecutor.execute(spec, staging)

        step_counts: dict[str, list[int]] = {}
        with open(staging / "trajectories.jsonl") as f:
            for line in f:
                rec = json.loads(line)
                pid = rec["agent_id"]
                step_counts.setdefault(pid, []).append(rec["step_index"])

        for pid, steps in step_counts.items():
            # Must record steps 0, 4, 8 once each. No duplicate 8!
            assert steps == [0, 4, 8]

    def test_per_agent_trajectory_monotonicity(self, tmp_path):
        spec = ExperimentPlanner.create_planned_spec(
            layout=LayoutVariantSpec(family="bottleneck", variant_name="std", parameters={"room_width": 20.0, "room_height": 10.0}),
            env_seed=42,
            population=PopulationVariantSpec(count=3),
            pop_seed=101,
            dt=0.1,
            observation_interval=0.4,
            stopping_condition=SimulationStoppingCondition(max_steps=20),
        )
        staging = tmp_path / "staging"
        SimulationRunExecutor.execute(spec, staging)

        # Validation must pass without raising non-monotonic error
        errors = RunValidator.validate_run_directory(staging, expected_spec=spec)
        assert len(errors) == 0

    def test_all_four_pedestrian_statuses_preserved_in_snapshot_and_stream(self):
        """Directly verifies that create_observation_snapshot and TrajectoryStreamWriter
        preserve all 4 statuses: ACTIVE, BLOCKED, EVACUATED, and INACTIVE."""
        from io import StringIO
        from genevac.environment.geometry import Point
        from genevac.pedestrian.registry import PedestrianRegistry
        from genevac.simulation.observation import create_observation_snapshot

        registry = PedestrianRegistry()
        p_active = PedestrianState(id="ped_01_active", position=Point(1.0, 1.0), velocity=Velocity2D(1.0, 0.0), status=PedestrianStatus.ACTIVE)
        p_blocked = PedestrianState(id="ped_02_blocked", position=Point(2.0, 2.0), velocity=Velocity2D(0.0, 0.0), status=PedestrianStatus.BLOCKED)
        p_evac = PedestrianState(id="ped_03_evac", position=Point(3.0, 3.0), velocity=Velocity2D(0.0, 0.0), status=PedestrianStatus.EVACUATED)
        p_inact = PedestrianState(id="ped_04_inact", position=Point(4.0, 4.0), velocity=Velocity2D(0.0, 0.0), status=PedestrianStatus.INACTIVE)

        for p in (p_active, p_blocked, p_evac, p_inact):
            registry.register(p)

        # Snapshot generation
        snap = create_observation_snapshot(registry=registry, step_count=4, timestamp=0.4, dt=0.1, observation_interval=0.4)
        assert snap.total_count == 4
        assert snap.active_count == 1
        assert snap.blocked_count == 1
        assert snap.evacuated_count == 1
        assert snap.inactive_count == 1
        assert len(snap.pedestrians) == 4

        # Stream writing
        buf = StringIO()
        writer = TrajectoryStreamWriter(buf, run_id="run_test_statuses")
        written = writer.record_snapshot(snap)
        assert written == 4

        buf.seek(0)
        lines = [json.loads(l) for l in buf]
        assert len(lines) == 4
        statuses = {l["agent_id"]: l["status"] for l in lines}
        assert statuses == {
            "ped_01_active": "active",
            "ped_02_blocked": "blocked",
            "ped_03_evac": "evacuated",
            "ped_04_inact": "inactive",
        }


# ==============================================================================
# 4. Termination and Conservation Invariant Tests
# ==============================================================================

class TestTerminationAndConservation:
    """Tests population conservation, status classification, and zero-population runs."""

    def test_zero_population_run_handles_gracefully(self, tmp_path):
        spec = ExperimentPlanner.create_planned_spec(
            layout=LayoutVariantSpec(family="bottleneck", variant_name="std", parameters={"room_width": 20.0, "room_height": 10.0}),
            env_seed=42,
            population=PopulationVariantSpec(count=0),
            pop_seed=101,
            stopping_condition=SimulationStoppingCondition(max_steps=10),
        )
        staging = tmp_path / "staging"
        summary = SimulationRunExecutor.execute(spec, staging)

        assert summary["execution"]["status"] == RunStatus.SUCCESS.value
        assert summary["execution"]["termination_reason"] == TerminationReason.COMPLETED.value
        assert summary["execution"]["termination_detail"] == "all_terminal"
        assert summary["population_summary"]["initial_count"] == 0
        assert summary["evacuation_outcome"]["evacuation_rate_pct"] == 0.0

        errors = RunValidator.validate_run_directory(staging, expected_spec=spec)
        assert len(errors) == 0

    def test_conservation_invariant_enforced(self, tmp_path):
        spec = ExperimentPlanner.create_planned_spec(
            layout=LayoutVariantSpec(family="bottleneck", variant_name="std", parameters={"room_width": 20.0, "room_height": 10.0}),
            env_seed=42,
            population=PopulationVariantSpec(count=5),
            pop_seed=101,
            stopping_condition=SimulationStoppingCondition(max_steps=15),
        )
        staging = tmp_path / "staging"
        summary = SimulationRunExecutor.execute(spec, staging)

        pop = summary["population_summary"]
        assert pop["evacuated_count"] + pop["blocked_count"] + pop["active_count"] + pop["inactive_count"] == pop["initial_count"]

    def test_max_steps_termination(self, tmp_path):
        spec = ExperimentPlanner.create_planned_spec(
            layout=LayoutVariantSpec(family="bottleneck", variant_name="std", parameters={"room_width": 30.0, "room_height": 20.0}),
            env_seed=42,
            population=PopulationVariantSpec(count=10),
            pop_seed=101,
            stopping_condition=SimulationStoppingCondition(max_steps=10, max_duration_sec=100.0),
        )
        staging = tmp_path / "staging"
        summary = SimulationRunExecutor.execute(spec, staging)

        assert summary["execution"]["status"] == RunStatus.PARTIAL.value
        assert summary["execution"]["termination_reason"] == TerminationReason.MAX_STEPS_REACHED.value
        assert summary["execution"]["termination_detail"] == "max_steps"

    def test_max_duration_termination(self, tmp_path):
        # max_steps is high (1000), but max_duration_sec is small (0.5s = 5 steps)
        spec = ExperimentPlanner.create_planned_spec(
            layout=LayoutVariantSpec(family="bottleneck", variant_name="std", parameters={"room_width": 30.0, "room_height": 20.0}),
            env_seed=42,
            population=PopulationVariantSpec(count=10),
            pop_seed=101,
            dt=0.1,
            observation_interval=0.4,
            stopping_condition=SimulationStoppingCondition(max_steps=1000, max_duration_sec=0.5),
        )
        staging = tmp_path / "staging"
        summary = SimulationRunExecutor.execute(spec, staging)

        assert summary["execution"]["status"] == RunStatus.PARTIAL.value
        assert summary["execution"]["termination_reason"] == TerminationReason.STOPPED_EARLY.value
        assert summary["execution"]["termination_detail"] == "max_duration"

    def test_all_terminal_classification(self, tmp_path):
        # Small room, 1 agent close to exit, generous steps (300) -> evacuates cleanly
        spec = ExperimentPlanner.create_planned_spec(
            layout=LayoutVariantSpec(family="bottleneck", variant_name="std", parameters={"room_width": 10.0, "room_height": 10.0, "constriction_width": 3.0}),
            env_seed=42,
            population=PopulationVariantSpec(count=1),
            pop_seed=101,
            stopping_condition=SimulationStoppingCondition(max_steps=300),
        )
        staging = tmp_path / "staging"
        summary = SimulationRunExecutor.execute(spec, staging)

        assert summary["execution"]["status"] == RunStatus.SUCCESS.value
        assert summary["execution"]["termination_reason"] == TerminationReason.COMPLETED.value
        assert summary["execution"]["termination_detail"] == "all_terminal"
        assert summary["population_summary"]["active_count"] == 0

    def test_stall_detector_triggers_stopped_early(self, tmp_path):
        """Verifies that stall detection is disabled by default, but when enabled with
        agents exhibiting zero displacement, correctly triggers STOPPED_EARLY + PARTIAL."""
        # 1. Verify disabled by default
        default_cond = SimulationStoppingCondition()
        assert default_cond.enable_stall_detection is False

        # 2. Enabled stall detector in a deterministic scenario with speed=0
        spec = ExperimentPlanner.create_planned_spec(
            layout=LayoutVariantSpec(family="bottleneck", variant_name="std", parameters={"room_width": 20.0, "room_height": 10.0}),
            env_seed=42,
            population=PopulationVariantSpec(
                count=2,
                attribute_profile={"mean_speed": 0.0, "std_speed": 0.0, "min_speed": 0.0, "max_speed": 0.0},
            ),
            pop_seed=101,
            dt=0.1,
            observation_interval=0.4,
            stopping_condition=SimulationStoppingCondition(
                max_steps=500,
                max_duration_sec=50.0,
                enable_stall_detection=True,
                stall_window_sec=0.5,
                stall_displacement_threshold=0.05,
            ),
        )
        staging = tmp_path / "staging_stall"
        summary = SimulationRunExecutor.execute(spec, staging)

        assert summary["execution"]["status"] == RunStatus.PARTIAL.value
        assert summary["execution"]["termination_reason"] == TerminationReason.STOPPED_EARLY.value
        assert summary["execution"]["termination_detail"] == "stall"
        assert summary["execution"]["sim_duration_sec"] == 0.5
        assert summary["population_summary"]["active_count"] == 2

        # Conservation invariant remains valid
        pop = summary["population_summary"]
        assert pop["evacuated_count"] + pop["blocked_count"] + pop["active_count"] + pop["inactive_count"] == pop["initial_count"]

        # Final observation correctly captured
        errors = RunValidator.validate_run_directory(staging, expected_spec=spec)
        assert len(errors) == 0


# ==============================================================================
# 5. Staging, Commit, Recovery, and Conflict Tests
# ==============================================================================

class TestStagingCommitAndRecovery:
    """Tests atomic staging, commit, conflict resolution, and manifest reconciliation."""

    def test_atomic_directory_commit(self, tmp_path):
        writer = DatasetWriter(root_dir=tmp_path)
        spec = ExperimentPlanner.create_planned_spec(
            layout=LayoutVariantSpec(family="bottleneck", variant_name="std", parameters={"room_width": 20.0}),
            env_seed=42,
            population=PopulationVariantSpec(count=2),
            pop_seed=101,
        )

        staging_dir = writer.stage_run(spec.run_id)
        assert staging_dir.exists()
        assert staging_dir.name.startswith(".tmp_")

        # Fake valid run artifacts
        (staging_dir / "trajectories.jsonl").write_text("")
        (staging_dir / "events.jsonl").write_text("")
        (staging_dir / "summary.json").write_text(json.dumps({
            "run_id": spec.run_id,
            "full_spec_fingerprint": spec.full_spec_fingerprint,
        }))

        committed = writer.commit_run(staging_dir, spec.run_id, spec)
        assert committed.exists()
        assert not staging_dir.exists()
        assert committed == tmp_path / "runs" / spec.run_id

    def test_destination_conflict_detection(self, tmp_path):
        writer = DatasetWriter(root_dir=tmp_path)
        spec1 = ExperimentPlanner.create_planned_spec(
            layout=LayoutVariantSpec(family="bottleneck", variant_name="std", parameters={"room_width": 20.0}),
            env_seed=42,
            population=PopulationVariantSpec(count=2),
            pop_seed=101,
        )
        spec2 = ExperimentPlanner.create_planned_spec(
            layout=LayoutVariantSpec(family="bottleneck", variant_name="std", parameters={"room_width": 25.0}),  # Different!
            env_seed=42,
            population=PopulationVariantSpec(count=2),
            pop_seed=101,
        )

        target_dir = tmp_path / "runs" / spec1.run_id
        target_dir.mkdir(parents=True)
        (target_dir / "summary.json").write_text(json.dumps({
            "run_id": spec1.run_id,
            "full_spec_fingerprint": spec1.full_spec_fingerprint,
        }))

        # Attempt to commit spec2 to spec1's run_id -> must raise RunIdCollisionError
        staging_dir = writer.stage_run(spec1.run_id)
        with pytest.raises(RunIdCollisionError) as exc_info:
            writer.commit_run(staging_dir, spec1.run_id, spec2)
        assert "Run ID conflict" in str(exc_info.value)

    def test_safe_reuse_on_exact_fingerprint_match(self, tmp_path):
        writer = DatasetWriter(root_dir=tmp_path)
        spec = ExperimentPlanner.create_planned_spec(
            layout=LayoutVariantSpec(family="bottleneck", variant_name="std", parameters={"room_width": 20.0}),
            env_seed=42,
            population=PopulationVariantSpec(count=2),
            pop_seed=101,
        )

        target_dir = tmp_path / "runs" / spec.run_id
        target_dir.mkdir(parents=True)
        (target_dir / "summary.json").write_text(json.dumps({
            "run_id": spec.run_id,
            "full_spec_fingerprint": spec.full_spec_fingerprint,
        }))

        staging_dir = writer.stage_run(spec.run_id)
        committed = writer.commit_run(staging_dir, spec.run_id, spec, conflict_resolution=ConflictResolution.SKIP_EXISTING)
        assert committed == target_dir
        assert not staging_dir.exists()

    def test_manifest_reconciler_recovers_missing_runs(self, tmp_path):
        writer = DatasetWriter(root_dir=tmp_path)
        # Create 2 runs on disk
        for i in (1, 2):
            r_dir = tmp_path / "runs" / f"run_00{i}"
            r_dir.mkdir(parents=True)
            (r_dir / "summary.json").write_text(json.dumps({
                "run_id": f"run_00{i}",
                "full_spec_fingerprint": f"fp_00{i}",
                "execution": {"status": "SUCCESS", "step_count": 50},
                "population_summary": {"initial_count": 5, "evacuated_count": 5},
            }))

        # Reconcile manifest
        manifest = writer.reconcile_manifest(dataset_name="reconciled_test")
        assert manifest["total_runs"] == 2
        run_ids = {r["run_id"] for r in manifest["runs"]}
        assert run_ids == {"run_001", "run_002"}
        assert (tmp_path / "manifest.json").exists()

    def test_interrupted_staging_cleanup(self, tmp_path):
        writer = DatasetWriter(root_dir=tmp_path)
        # Create stale staging folders
        stale1 = tmp_path / "staging" / ".tmp_interrupted_1"
        stale2 = tmp_path / "staging" / ".tmp_interrupted_2"
        stale1.mkdir(parents=True)
        stale2.mkdir(parents=True)

        purged = writer.cleanup_staging()
        assert purged == 2
        assert not stale1.exists()
        assert not stale2.exists()

    def test_controlled_exception_failure_handling(self, tmp_path, monkeypatch):
        """Verify controlled simulation error marks run failed, records error termination, and prevents invalid commit."""
        from genevac.simulation.engine import SimulationEngine

        spec = ExperimentPlanner.create_planned_spec(
            layout=LayoutVariantSpec(family="bottleneck", variant_name="std", parameters={"room_width": 20.0, "room_height": 10.0}),
            env_seed=42,
            population=PopulationVariantSpec(count=2),
            pop_seed=101,
            stopping_condition=SimulationStoppingCondition(max_steps=20),
        )

        def mock_step(self):
            raise RuntimeError("Controlled simulation engine hardware/physics exception")

        monkeypatch.setattr(SimulationEngine, "step", mock_step)

        # 1. Direct executor verification: marks failed with TerminationReason.ERROR
        staging_dir = tmp_path / "staging_failed"
        summary = SimulationRunExecutor.execute(spec, staging_dir)
        assert summary["execution"]["status"] == RunStatus.FAILED.value
        assert summary["execution"]["termination_reason"] == TerminationReason.ERROR.value
        assert "simulation_error: Controlled simulation engine" in summary["execution"]["termination_detail"]

        # 2. Pipeline matrix sweep verification: invalid output is not committed to runs/ and manifest is preserved
        dataset_dir = tmp_path / "dataset_failure"
        cfg = DatasetConfig(dataset_name="test_failure", output_dir=dataset_dir, failure_policy=FailurePolicy.SKIP_AND_LOG)
        pipeline = DatasetPipeline(cfg)
        matrix = ExperimentMatrixConfig(
            matrix_id="failing_matrix",
            layouts=[spec.layout],
            env_seeds=[42],
            populations=[spec.population],
            pop_seeds=[101],
        )

        res = pipeline.execute_matrix(matrix)
        assert res["total_completed"] == 0
        assert res["total_failed"] == 1
        assert "Controlled simulation engine" in res["failures"][0]["error"]
        assert not (dataset_dir / "runs" / spec.run_id).exists()
        assert len(res["manifest"]["runs"]) == 0
        assert res["validation"]["total_runs_validated"] == 0


# ==============================================================================
# 6. Reproducibility Tests
# ==============================================================================

class TestReproducibility:
    """Verifies byte-for-byte trajectory stream reproducibility across repeated runs."""

    def test_byte_identical_trajectory_reproducibility(self, tmp_path):
        spec = ExperimentPlanner.create_planned_spec(
            layout=LayoutVariantSpec(family="bottleneck", variant_name="std", parameters={"room_width": 20.0, "room_height": 10.0, "constriction_width": 1.5}),
            env_seed=42,
            population=PopulationVariantSpec(count=4),
            pop_seed=303,
            dt=0.1,
            observation_interval=0.4,
            stopping_condition=SimulationStoppingCondition(max_steps=30),
        )

        dir_a = tmp_path / "run_a"
        dir_b = tmp_path / "run_b"
        SimulationRunExecutor.execute(spec, dir_a)
        SimulationRunExecutor.execute(spec, dir_b)

        # Byte comparison of trajectory stream
        bytes_a = (dir_a / "trajectories.jsonl").read_bytes()
        bytes_b = (dir_b / "trajectories.jsonl").read_bytes()
        assert bytes_a == bytes_b

        # Event stream comparison (events have deterministic IDs and steps)
        evt_a = (dir_a / "events.jsonl").read_text()
        evt_b = (dir_b / "events.jsonl").read_text()
        assert evt_a == evt_b


def test_dataset_pipeline_supports_multi_room_layout():
    """Verify LayoutVariantSpec and create_building_for_spec seamlessly support multi_room layouts."""
    from genevac.datasets.runner import create_building_for_spec

    spec = PlannedRunSpec(
        run_id="run_mr_test_01",
        full_spec_fingerprint="0" * 64,
        layout=LayoutVariantSpec(
            family="multi_room",
            variant_name="flanking_4",
            parameters={"num_rooms": 4, "room_width": 15.0, "room_height": 10.0},
        ),
        population=PopulationVariantSpec(count=6),
        env_seed=101,
        pop_seed=202,
    )
    bld = create_building_for_spec(spec)
    assert bld is not None
    assert bld.width == 30.0  # 2 * 15
    assert len(bld.walkable_areas) == 5  # 4 rooms + 1 corridor
    assert len(bld.spawn_regions) == 4
    bld.validate()

