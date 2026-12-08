"""Targeted regression tests for every confirmed defect fixed in Metrics Audit Prompt 1.

Covers defects D1-D16 across:
- src/genevac/metrics/trajectory.py
- src/genevac/metrics/evacuation.py
- src/genevac/metrics/crowd.py
- src/genevac/metrics/aggregation.py
- src/genevac/metrics/route_checks.py
- src/genevac/metrics/delta_score.py
- src/genevac/prediction/evaluation.py
- src/genevac/prediction/mid_safety_metrics.py
"""

from __future__ import annotations

import math

import pytest

from genevac.metrics import (
    DeltaStatus,
    MetricDirection,
    PathCheckStatus,
    aggregate_metric_series,
    calculate_agent_evacuation_times,
    calculate_area_density,
    calculate_clearance_time,
    calculate_evacuation_rate_series,
    calculate_exit_throughput,
    calculate_fde,
    calculate_geometric_path_length,
    calculate_minimum_separation,
    calculate_prediction_coverage,
    compare_multiple_metrics,
    validate_evacuation_path,
)
from genevac.metrics.delta_score import MultiMetricDeltaReport
from genevac.prediction.data_contract import (
    PredictedPosition,
    TrajectoryCategory,
    TrajectoryObservation,
    TrajectoryPrediction,
)
from genevac.prediction.evaluation import (
    EvaluationSample,
    PredictionEvaluator,
    SampleGenerator,
)
from genevac.prediction.mid_safety_metrics import (
    audit_trajectory_displacement,
    evaluate_aligned_ground_truth_accuracy,
)


def _obs(aid: str, step: int, ts: float, x: float, y: float) -> TrajectoryObservation:
    return TrajectoryObservation(
        agent_id=aid,
        step_index=step,
        timestamp=ts,
        x=x,
        y=y,
        category=TrajectoryCategory.SIMULATED,
    )


class TestTrajectoryFixes:
    def test_d1_fde_rejects_malformed_point_tuples(self) -> None:
        with pytest.raises(ValueError, match="Final points must be"):
            calculate_fde([(0.0, 0.0, 1.0)], [(0.0, 0.0)])  # type: ignore[list-item]
        with pytest.raises(ValueError, match="Final points must be"):
            calculate_fde([(0.0, 0.0)], [(1.0,)])  # type: ignore[list-item]

    def test_d2_prediction_coverage_undefined_for_zero_expected_never_zero(self) -> None:
        cov_zero = calculate_prediction_coverage(0, 0)
        assert math.isnan(cov_zero)
        with pytest.raises(ValueError, match="expected_count cannot be negative"):
            calculate_prediction_coverage(0, -1)
        with pytest.raises(ValueError, match="matched_count must be an int"):
            calculate_prediction_coverage(True, 5)  # type: ignore[arg-type]


class TestEvacuationFixes:
    def test_d3_agent_evacuation_times_order_independent_and_duration_vs_timestamp(self) -> None:
        # Unsorted duplicate exit events must return the earliest timestamp deterministically
        out_of_order = [("p1", 9.0), ("p2", 8.4), ("p1", 5.2)]
        abs_times = calculate_agent_evacuation_times(out_of_order)
        assert abs_times["p1"] == pytest.approx(5.2)
        assert abs_times["p2"] == pytest.approx(8.4)

        # True evacuation duration when spawn_times > 0
        durations = calculate_agent_evacuation_times(
            out_of_order,
            spawn_times={"p1": 1.2, "p2": 2.4},
        )
        assert durations["p1"] == pytest.approx(4.0)
        assert durations["p2"] == pytest.approx(6.0)

        # Exit preceding spawn raises ValueError
        with pytest.raises(ValueError, match="precedes spawn timestamp"):
            calculate_agent_evacuation_times([("p1", 3.0)], spawn_times={"p1": 5.0})

        # Missing spawn time raises ValueError
        with pytest.raises(ValueError, match="Missing spawn_time"):
            calculate_agent_evacuation_times([("p1", 3.0)], spawn_times={})

        # Reject bool inputs in clearance time & throughput
        with pytest.raises(ValueError):
            calculate_clearance_time(True, 0.1)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            calculate_exit_throughput(True, 1.0)  # type: ignore[arg-type]

    def test_d4_evacuation_rate_series_enforces_monotonicity_and_population_bound(self) -> None:
        with pytest.raises(ValueError, match="decreased"):
            calculate_evacuation_rate_series([0, 5, 3, 10], total_population=10)
        with pytest.raises(ValueError, match="exceeds total_population"):
            calculate_evacuation_rate_series([0, 5, 11], total_population=10)
        assert calculate_evacuation_rate_series([0, 5, 5, 10], total_population=10) == [0.0, 0.5, 0.5, 1.0]


class TestCrowdFixes:
    def test_d5_minimum_separation_rejects_non_finite_and_malformed_coords(self) -> None:
        with pytest.raises(ValueError, match="Non-finite"):
            calculate_minimum_separation([(0.0, 0.0), (float("nan"), 0.0), (10.0, 0.0)])
        with pytest.raises(ValueError, match="Non-finite"):
            calculate_minimum_separation([(float("inf"), 0.0)])
        with pytest.raises(ValueError, match="2-tuple"):
            calculate_minimum_separation([(0.0, 0.0, 0.0)])  # type: ignore[list-item]

    def test_d6_area_density_rejects_non_finite_bounds_and_agent_coords(self) -> None:
        with pytest.raises(ValueError, match="finite"):
            calculate_area_density([(1.0, 1.0)], (0.0, 0.0, float("inf"), 10.0))
        with pytest.raises(ValueError, match="finite"):
            calculate_area_density([(1.0, 1.0)], (0.0, 0.0, float("nan"), 10.0))
        with pytest.raises(ValueError, match="Non-finite"):
            calculate_area_density([(1.0, 1.0), (float("nan"), 2.0)], (0.0, 0.0, 10.0, 10.0))


class TestAggregationFixes:
    def test_d7_d8_aggregation_reports_exclusions_and_single_sample_std_is_nan(self) -> None:
        # Single sample -> sample std_dev (ddof=1) must be NaN, never 0.0
        s1 = aggregate_metric_series([4.2], metric_name="ade", unit="m")
        assert s1.is_valid is True
        assert s1.sample_count == 1
        assert s1.mean == pytest.approx(4.2)
        assert math.isnan(s1.std_dev)
        assert s1.std_dev_convention == "sample_ddof_1"

        # Mixed valid, NaN, inf, None -> exclusions explicitly counted
        s_mix = aggregate_metric_series(
            [1.0, float("nan"), None, float("inf"), 3.0],
            metric_name="ade",
            unit="m",
        )
        assert s_mix.is_valid is True
        assert s_mix.total_count == 5
        assert s_mix.sample_count == 2
        assert s_mix.excluded_count == 3
        assert s_mix.non_finite_count == 2
        assert s_mix.missing_count == 1
        assert s_mix.mean == pytest.approx(2.0)
        assert s_mix.std_dev == pytest.approx(math.sqrt(2.0))

        # All missing / non-finite -> is_valid is False and stats are NaN
        s_empty = aggregate_metric_series([None, float("nan")], metric_name="ade", unit="m")
        assert s_empty.is_valid is False
        assert s_empty.sample_count == 0
        assert s_empty.excluded_count == 2
        assert math.isnan(s_empty.mean)


class TestRouteChecksFixes:
    def test_d9_obstacle_intersection_catches_interior_collinear_and_corner_segments(self) -> None:
        obs = [(2.0, 2.0, 6.0, 6.0)]
        # Segment completely inside obstacle
        res_inside = validate_evacuation_path([(3.0, 3.0), (5.0, 5.0)], obstacles=obs)
        rc08_in = {c.check_id: c for c in res_inside.results}["RC08_OBSTACLE_INTERSECTION"]
        assert rc08_in.status == PathCheckStatus.FAIL
        assert res_inside.is_valid is False

        # Segment running collinearly along top boundary y=2.0
        res_edge = validate_evacuation_path([(1.0, 2.0), (4.0, 2.0)], obstacles=obs)
        rc08_edge = {c.check_id: c for c in res_edge.results}["RC08_OBSTACLE_INTERSECTION"]
        assert rc08_edge.status == PathCheckStatus.FAIL

        # Segment grazing corner (2.0, 2.0)
        res_corner = validate_evacuation_path([(1.0, 3.0), (3.0, 1.0)], obstacles=obs)
        rc08_corner = {c.check_id: c for c in res_corner.results}["RC08_OBSTACLE_INTERSECTION"]
        assert rc08_corner.status == PathCheckStatus.FAIL

    def test_d10_rc06_rc09_rc12_real_geometry_checks_not_hardcoded_pass(self) -> None:
        obs = [(4.0, 4.0, 6.0, 6.0)]
        # Start point inside obstacle -> RC06 and RC09 must FAIL
        res_start_bad = validate_evacuation_path(
            [(5.0, 5.0), (8.0, 5.0)],
            world_bounds=(0.0, 0.0, 10.0, 10.0),
            obstacles=obs,
        )
        by_id = {c.check_id: c for c in res_start_bad.results}
        assert by_id["RC06_START_VALIDITY"].status == PathCheckStatus.FAIL
        assert by_id["RC09_WALKABLE_SPACE"].status == PathCheckStatus.FAIL

        # Path passing 0.1m from obstacle when min_static_clearance=0.3m -> RC12 must FAIL
        res_tight = validate_evacuation_path(
            [(3.0, 3.9), (7.0, 3.9)],
            world_bounds=(0.0, 0.0, 10.0, 10.0),
            obstacles=obs,
            min_static_clearance=0.3,
        )
        by_id_tight = {c.check_id: c for c in res_tight.results}
        assert by_id_tight["RC08_OBSTACLE_INTERSECTION"].status == PathCheckStatus.PASS
        assert by_id_tight["RC12_STATIC_CLEARANCE"].status == PathCheckStatus.FAIL
        assert by_id_tight["RC12_STATIC_CLEARANCE"].details["min_clearance_m"] == pytest.approx(0.1, abs=1e-6)
        assert res_tight.is_valid is False

        # No bounds / no obstacles -> RC09 and RC12 must be UNKNOWN (not fake PASS)
        res_no_geo = validate_evacuation_path([(0.0, 0.0), (2.0, 0.0)])
        by_id_nogeo = {c.check_id: c for c in res_no_geo.results}
        assert by_id_nogeo["RC09_WALKABLE_SPACE"].status == PathCheckStatus.UNKNOWN
        assert by_id_nogeo["RC12_STATIC_CLEARANCE"].status == PathCheckStatus.UNKNOWN

    def test_d11_non_finite_path_does_not_fabricate_pass_in_rc04_rc05_rc10(self) -> None:
        res_nan = validate_evacuation_path([(0.0, 0.0), (float("nan"), 1.0)])
        by_id = {c.check_id: c for c in res_nan.results}
        assert res_nan.is_valid is False
        assert math.isnan(res_nan.path_length)
        assert by_id["RC02_FINITE_COORDS"].status == PathCheckStatus.FAIL
        assert by_id["RC04_NO_CONSECUTIVE_DUPLICATES"].status == PathCheckStatus.UNKNOWN
        assert by_id["RC10_ROUTE_LENGTH"].status == PathCheckStatus.UNKNOWN
        with pytest.raises(ValueError, match="Non-finite"):
            calculate_geometric_path_length([(0.0, 0.0), (float("nan"), 1.0)])


class TestDeltaScoreFixes:
    def test_d12_duplicate_metric_keys_and_empty_report_all_valid(self) -> None:
        empty_report = MultiMetricDeltaReport(comparisons={})
        assert empty_report.all_valid is False
        with pytest.raises(ValueError, match="Duplicate metric_name"):
            compare_multiple_metrics(
                [
                    {"metric_name": "ADE", "baseline_value": 1.0, "candidate_value": 0.9, "directionality": MetricDirection.LOWER_IS_BETTER},
                    {"metric_name": "ADE", "baseline_value": 1.0, "candidate_value": 0.8, "directionality": MetricDirection.LOWER_IS_BETTER},
                ]
            )


class TestPredictionEvaluationFixes:
    def test_d13_strict_timestamp_alignment_and_agent_id_check(self) -> None:
        sample = EvaluationSample(
            agent_id="p1",
            reference_step=1,
            reference_timestamp=0.4,
            history=(_obs("p1", 0, 0.0, 0.0, 0.0), _obs("p1", 1, 0.4, 1.0, 0.0)),
            ground_truth_future=(_obs("p1", 2, 0.8, 2.0, 0.0), _obs("p1", 3, 1.2, 3.0, 0.0)),
        )

        # Predictor emitting completely misaligned timestamps must NOT fall back to index zipping
        class _WrongTimestampPredictor:
            def predict(self, snapshot, agent_id, horizon, prediction_interval=0.4, context=None, seed=None):
                return TrajectoryPrediction(
                    agent_id=agent_id,
                    source_step_index=snapshot.current_step,
                    source_timestamp=snapshot.current_timestamp,
                    predictions=(
                        PredictedPosition(timestamp=10.8, x=2.0, y=0.0),
                        PredictedPosition(timestamp=11.2, x=3.0, y=0.0),
                    ),
                )

        res_ts = PredictionEvaluator(predictor=_WrongTimestampPredictor()).evaluate_sample(sample)
        assert res_ts.status == "FAILED"
        assert res_ts.matched_points == 0
        assert math.isnan(res_ts.ade)

        # Predictor emitting wrong agent_id must be rejected
        class _WrongAgentPredictor:
            def predict(self, snapshot, agent_id, horizon, prediction_interval=0.4, context=None, seed=None):
                return TrajectoryPrediction(
                    agent_id="wrong_agent",
                    source_step_index=snapshot.current_step,
                    source_timestamp=snapshot.current_timestamp,
                    predictions=(
                        PredictedPosition(timestamp=0.8, x=2.0, y=0.0),
                        PredictedPosition(timestamp=1.2, x=3.0, y=0.0),
                    ),
                )

        res_aid = PredictionEvaluator(predictor=_WrongAgentPredictor()).evaluate_sample(sample)
        assert res_aid.status == "FAILED"
        assert "agent_id mismatch" in res_aid.error_message

    def test_d14_d15_macro_vs_weighted_ade_coverage_skipped_count_and_unsorted_guard(self) -> None:
        # Sample 1: 4 future steps, constant velocity -> ADE=0.0, matched=4
        s_long = EvaluationSample(
            agent_id="p_long",
            reference_step=1,
            reference_timestamp=1.0,
            history=(_obs("p_long", 0, 0.0, 0.0, 0.0), _obs("p_long", 1, 1.0, 1.0, 0.0)),
            ground_truth_future=tuple(_obs("p_long", 2 + i, 2.0 + i, 2.0 + i, 0.0) for i in range(4)),
        )
        # Sample 2: 1 future step, sudden stop -> ADE=1.0, matched=1
        s_short = EvaluationSample(
            agent_id="p_short",
            reference_step=1,
            reference_timestamp=1.0,
            history=(_obs("p_short", 0, 0.0, 0.0, 0.0), _obs("p_short", 1, 1.0, 1.0, 0.0)),
            ground_truth_future=(_obs("p_short", 2, 2.0, 1.0, 0.0),),
        )
        report = PredictionEvaluator().evaluate_samples([s_long, s_short], timestep=1.0)
        # Macro ADE = (0.0 + 1.0) / 2 = 0.5; Point-weighted ADE = (4*0.0 + 1*1.0) / 5 = 0.2
        assert report.mean_ade == pytest.approx(0.5)
        assert report.weighted_mean_ade == pytest.approx(0.2)
        assert report.prediction_coverage == pytest.approx(1.0)
        assert report.evaluated_samples + report.skipped_samples + report.failed_samples == report.total_samples

        # Unsorted trajectory sequence rejected by SampleGenerator
        gen = SampleGenerator(history_length=2, prediction_horizon=1)
        unsorted = {
            "p_bad": [
                _obs("p_bad", 0, 0.0, 0.0, 0.0),
                _obs("p_bad", 2, 0.8, 2.0, 0.0),
                _obs("p_bad", 1, 0.4, 1.0, 0.0),
            ]
        }
        with pytest.raises(ValueError, match="Non-chronological"):
            gen.generate_samples(unsorted)


class TestMIDSafetyMetricsFixes:
    def test_d16_partial_gt_fde_distinction_and_displacement_timestamp_check(self) -> None:
        raw = TrajectoryPrediction(
            agent_id="p1",
            source_step_index=1,
            source_timestamp=0.4,
            predictions=(
                PredictedPosition(timestamp=0.8, x=1.0, y=0.0),
                PredictedPosition(timestamp=1.2, x=2.0, y=0.0),
            ),
        )
        # Partial future GT (only t=0.8 present, agent evacuated before t=1.2)
        gt_eval = evaluate_aligned_ground_truth_accuracy(raw, {0.8: (1.5, 0.0)})
        assert gt_eval is not None
        assert gt_eval["prediction_coverage"] == pytest.approx(0.5)
        assert gt_eval["last_aligned_error_m"] == pytest.approx(0.5)
        assert gt_eval["full_horizon_fde_m"] is None
        assert gt_eval["evaluation_basis"] == "simulator_relative_not_real_world"

        # Mismatched timestamps rejected in audit_trajectory_displacement
        bad_corr = TrajectoryPrediction(
            agent_id="p1",
            source_step_index=1,
            source_timestamp=0.4,
            predictions=(
                PredictedPosition(timestamp=0.9, x=1.0, y=0.0),
                PredictedPosition(timestamp=1.2, x=2.0, y=0.0),
            ),
        )
        with pytest.raises(ValueError, match="Timestamp mismatch"):
            audit_trajectory_displacement(raw, bad_corr)


class TestStrictJsonSerialization:
    def test_d17_strict_json_serialization_no_nan_tokens(self, tmp_path) -> None:
        import json

        def _reject_constant(token: str):
            raise ValueError(f"Non-standard JSON token: {token}")

        # 1. Empty AggregateEvaluationReport -> all NaN fields serialized as null
        empty_report = PredictionEvaluator().evaluate_samples([])
        out_empty = tmp_path / "empty_report.json"
        empty_report.save_json(out_empty)
        raw_empty = out_empty.read_text(encoding="utf-8")
        parsed_empty = json.loads(raw_empty, parse_constant=_reject_constant)
        assert parsed_empty["mean_ade"] is None
        assert parsed_empty["weighted_mean_ade"] is None
        assert parsed_empty["prediction_coverage"] is None

        # 2. Failed sample AggregateEvaluationReport -> per-sample NaN ADE/FDE serialized as null
        sample = EvaluationSample(
            agent_id="p1",
            reference_step=1,
            reference_timestamp=0.4,
            history=(_obs("p1", 0, 0.0, 0.0, 0.0), _obs("p1", 1, 0.4, 1.0, 0.0)),
            ground_truth_future=(_obs("p1", 2, 0.8, 2.0, 0.0),),
        )

        class _FailingPredictor:
            def predict(self, snapshot, agent_id, horizon, prediction_interval=0.4, context=None, seed=None):
                raise RuntimeError("intentional failure")

        failed_report = PredictionEvaluator(predictor=_FailingPredictor()).evaluate_samples([sample])
        out_failed = tmp_path / "failed_report.json"
        failed_report.save_json(out_failed)
        raw_failed = out_failed.read_text(encoding="utf-8")
        parsed_failed = json.loads(raw_failed, parse_constant=_reject_constant)
        assert parsed_failed["failed_samples"] == 1
        assert parsed_failed["mean_ade"] is None
        assert parsed_failed["results"][0]["ade"] is None
        assert parsed_failed["results"][0]["fde"] is None

        # 3. MetricSummary.to_dict() on single-sample & empty series -> strict JSON (no NaN)
        single = aggregate_metric_series([3.5, None, float("nan")], metric_name="ade", unit="m")
        dumped_single = json.dumps(single.to_dict(), allow_nan=False)
        parsed_single = json.loads(dumped_single, parse_constant=_reject_constant)
        assert parsed_single["sample_count"] == 1
        assert parsed_single["excluded_count"] == 2
        assert parsed_single["missing_count"] == 1
        assert parsed_single["non_finite_count"] == 1
        assert parsed_single["std_dev"] is None
        assert parsed_single["is_valid"] is True

        empty_s = aggregate_metric_series([None, float("inf")], metric_name="ade", unit="m")
        dumped_empty_s = json.dumps(empty_s.to_dict(), allow_nan=False)
        parsed_empty_s = json.loads(dumped_empty_s, parse_constant=_reject_constant)
        assert parsed_empty_s["is_valid"] is False
        assert parsed_empty_s["mean"] is None
        assert parsed_empty_s["std_dev"] is None
