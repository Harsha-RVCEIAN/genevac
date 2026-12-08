"""Independent reference verification tests for GenEvac-Sentinel Module B metrics.

CRITICAL INVARIANT:
Every reference function in this file is implemented from first principles using pure
Python math (no calls to ``genevac.metrics.*``, ``PredictionEvaluator``, or
``mid_safety_metrics``) and compared against the production implementations on
hand-calculated synthetic examples and all 17 required edge/boundary cases.
"""

from __future__ import annotations

import math
import statistics
from typing import Dict, List, Sequence, Tuple

import pytest

from genevac.environment.geometry import LineSegment, Point, Rectangle
from genevac.environment.models import Building, Exit, Obstacle, WalkableArea, Wall
from genevac.metrics.aggregation import aggregate_metric_series
from genevac.metrics.crowd import calculate_area_density, calculate_minimum_separation
from genevac.metrics.delta_score import MetricDirection, calculate_delta_score
from genevac.metrics.ersi import ERSIConfig, ERSIMeasurements, ERSIStatus, calculate_ersi
from genevac.metrics.evacuation import (
    calculate_agent_evacuation_times,
    calculate_clearance_time,
    calculate_evacuation_rate_series,
    calculate_exit_throughput,
)
from genevac.metrics.trajectory import (
    calculate_ade,
    calculate_fde,
    calculate_prediction_coverage,
)
from genevac.prediction.baseline import ConstantVelocityPredictor
from genevac.prediction.data_contract import (
    PredictedPosition,
    TrajectoryCategory,
    TrajectoryObservation,
    TrajectoryPrediction,
    TrajectorySnapshot,
)
from genevac.prediction.evaluation import EvaluationSample, PredictionEvaluator
from genevac.prediction.mid_safety_metrics import (
    audit_pairwise_predicted_collision_risk,
    audit_trajectory_displacement,
    audit_trajectory_geometry,
)
from genevac.prediction.sfm import SFMConfig, SocialForceEvacuationBaseline
from genevac.simulation.mid_layout_adapter import convert_building_for_mid


# =============================================================================
# Independent First-Principles Reference Implementations
# =============================================================================


def ref_ade(gt: Sequence[Tuple[float, float]], pr: Sequence[Tuple[float, float]]) -> float:
    assert len(gt) == len(pr) and len(gt) > 0
    return sum(math.sqrt((gx - px) ** 2 + (gy - py) ** 2) for (gx, gy), (px, py) in zip(gt, pr)) / len(gt)


def ref_fde(gt: Sequence[Tuple[float, float]], pr: Sequence[Tuple[float, float]]) -> float:
    assert len(gt) == len(pr) and len(gt) > 0
    gx, gy = gt[-1]
    px, py = pr[-1]
    return math.sqrt((gx - px) ** 2 + (gy - py) ** 2)


def ref_stochastic_summary(
    gt: Sequence[Tuple[float, float]],
    samples: Sequence[Sequence[Tuple[float, float]]],
) -> Dict[str, float]:
    ades = [ref_ade(gt, s) for s in samples]
    fdes = [ref_fde(gt, s) for s in samples]
    k = len(samples)
    pair_means: List[float] = []
    for i in range(k):
        for j in range(i + 1, k):
            n = min(len(samples[i]), len(samples[j]))
            pair_means.append(
                sum(
                    math.sqrt((samples[i][t][0] - samples[j][t][0]) ** 2 + (samples[i][t][1] - samples[j][t][1]) ** 2)
                    for t in range(n)
                ) / n
            )
    return {
        "mean_of_k_ade": sum(ades) / k,
        "mean_of_k_fde": sum(fdes) / k,
        "oracle_best_of_k_ade": min(ades),
        "oracle_best_of_k_fde": min(fdes),
        "diversity": sum(pair_means) / len(pair_means) if pair_means else 0.0,
    }


def ref_ersi(
    route_len: float,
    shortest_len: float,
    min_clearance: float,
    max_density: float,
    exit_q: float,
    visibility: float,
    *,
    d_max: float = 0.5,
    c_safe: float = 1.0,
    rho_crit: float = 4.0,
    q_ref: float = 20.0,
    v_ref: float = 10.0,
    weights: Tuple[float, ...] = (0.2, 0.2, 0.2, 0.2, 0.2),
) -> float:
    r_l = min(1.0, max(0.0, ((route_len / shortest_len) - 1.0) / d_max))
    r_c = min(1.0, max(0.0, 1.0 - (min_clearance / c_safe)))
    r_rho = min(1.0, max(0.0, max_density / rho_crit))
    r_q = min(1.0, max(0.0, exit_q / q_ref))
    r_v = min(1.0, max(0.0, 1.0 - (visibility / v_ref)))
    prod = 1.0
    for r_i, w_i in zip((r_l, r_c, r_rho, r_q, r_v), weights):
        prod *= (1.0 - r_i) ** w_i
    return 100.0 * prod


# =============================================================================
# 17 Required Independent Verification Cases
# =============================================================================


def test_01_perfect_prediction():
    gt = [(1.0, 2.0), (2.0, 3.0), (3.5, 4.5)]
    pr = list(gt)
    assert calculate_ade(gt, pr) == pytest.approx(0.0, abs=1e-12)
    assert calculate_fde(gt, pr) == pytest.approx(0.0, abs=1e-12)
    assert ref_ade(gt, pr) == 0.0
    assert ref_fde(gt, pr) == 0.0


def test_02_constant_positional_error():
    # Constant (3, 4) offset => Euclidean error = 5.0 at every step
    gt = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0)]
    pr = [(3.0, 4.0), (4.0, 4.0), (5.0, 4.0), (6.0, 4.0)]
    assert calculate_ade(gt, pr) == pytest.approx(5.0, abs=1e-12)
    assert calculate_fde(gt, pr) == pytest.approx(5.0, abs=1e-12)
    assert calculate_ade(gt, pr) == pytest.approx(ref_ade(gt, pr), abs=1e-12)
    assert calculate_fde(gt, pr) == pytest.approx(ref_fde(gt, pr), abs=1e-12)


def test_03_increasing_positional_error():
    # Errors at t=1..4 are 1, 2, 3, 4 => ADE = 2.5, FDE = 4.0
    gt = [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]
    pr = [(1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0)]
    assert calculate_ade(gt, pr) == pytest.approx(2.5, abs=1e-12)
    assert calculate_fde(gt, pr) == pytest.approx(4.0, abs=1e-12)
    assert calculate_ade(gt, pr) == pytest.approx(ref_ade(gt, pr), abs=1e-12)
    assert calculate_fde(gt, pr) == pytest.approx(ref_fde(gt, pr), abs=1e-12)


def test_04_zero_length_trajectories():
    with pytest.raises(ValueError):
        calculate_ade([], [])
    with pytest.raises(ValueError):
        calculate_fde([], [])
    assert math.isnan(calculate_prediction_coverage(0, 0))


def test_05_different_trajectory_lengths():
    with pytest.raises(ValueError):
        calculate_ade([(0.0, 0.0), (1.0, 1.0)], [(0.0, 0.0)])
    with pytest.raises(ValueError):
        calculate_fde([(0.0, 0.0), (1.0, 1.0)], [(0.0, 0.0)])


def test_06_missing_pedestrian_observations():
    # Evaluator must record FAILED / NaN when predicted agent is missing from snapshot
    hist = (
        TrajectoryObservation("p1", 0, 0.0, 0.0, 0.0, TrajectoryCategory.SIMULATED),
        TrajectoryObservation("p1", 1, 0.4, 1.0, 0.0, TrajectoryCategory.SIMULATED),
    )
    fut = (
        TrajectoryObservation("p1", 2, 0.8, 2.0, 0.0, TrajectoryCategory.SIMULATED),
        TrajectoryObservation("p1", 3, 1.2, 3.0, 0.0, TrajectoryCategory.SIMULATED),
    )
    sample = EvaluationSample("p1", 1, 0.4, hist, fut)

    class EmptyPredictor:
        def predict(self, snapshot, agent_id, horizon=12, prediction_interval=0.1):
            return TrajectoryPrediction(
                agent_id=agent_id,
                source_step=snapshot.current_step,
                source_timestamp=snapshot.current_timestamp,
                predictions=(),
            )

    report = PredictionEvaluator(EmptyPredictor()).evaluate_samples([sample], timestep=0.4)
    assert report.total_samples == 1
    assert report.failed_samples == 1
    assert report.evaluated_samples == 0
    assert math.isnan(report.mean_ade)
    assert math.isnan(report.mean_fde)


def test_07_invalid_numerical_values():
    with pytest.raises(ValueError):
        calculate_ade([(0.0, float("nan"))], [(0.0, 0.0)])
    with pytest.raises(ValueError):
        calculate_fde([(0.0, 0.0)], [(float("inf"), 0.0)])
    summary = aggregate_metric_series([1.0, float("nan"), None, 3.0], metric_name="ade", unit="m")
    assert summary.sample_count == 2
    assert summary.excluded_count == 2
    assert summary.non_finite_count == 1
    assert summary.missing_count == 1
    assert summary.mean == pytest.approx(2.0, abs=1e-12)


def test_08_empty_input():
    ev = PredictionEvaluator(ConstantVelocityPredictor())
    det_rep = ev.evaluate_samples([])
    assert det_rep.total_samples == 0
    assert math.isnan(det_rep.mean_ade)
    agg = aggregate_metric_series([], metric_name="empty", unit="m")
    assert agg.is_valid is False
    assert math.isnan(agg.mean)
    assert calculate_minimum_separation([]) == float("inf")


def test_09_and_10_multiple_pedestrians_and_multiple_windows():
    # Window 1 (p1): constant error 1.0 across 2 steps -> ADE=1.0, FDE=1.0
    # Window 2 (p2): errors [2.0, 4.0] across 2 steps -> ADE=3.0, FDE=4.0
    # Macro mean ADE = (1.0 + 3.0)/2 = 2.0, Macro mean FDE = (1.0 + 4.0)/2 = 2.5
    p1_hist = (
        TrajectoryObservation("p1", 0, 0.0, 0.0, 0.0, TrajectoryCategory.SIMULATED),
        TrajectoryObservation("p1", 1, 1.0, 1.0, 0.0, TrajectoryCategory.SIMULATED),
    )
    p1_fut = (
        TrajectoryObservation("p1", 2, 2.0, 2.0, 1.0, TrajectoryCategory.SIMULATED),
        TrajectoryObservation("p1", 3, 3.0, 3.0, 1.0, TrajectoryCategory.SIMULATED),
    )
    p2_hist = (
        TrajectoryObservation("p2", 0, 0.0, 0.0, 0.0, TrajectoryCategory.SIMULATED),
        TrajectoryObservation("p2", 1, 1.0, 1.0, 0.0, TrajectoryCategory.SIMULATED),
    )
    p2_fut = (
        TrajectoryObservation("p2", 2, 2.0, 2.0, 2.0, TrajectoryCategory.SIMULATED),
        TrajectoryObservation("p2", 3, 3.0, 3.0, 4.0, TrajectoryCategory.SIMULATED),
    )
    samples = [
        EvaluationSample("p1", 1, 1.0, p1_hist, p1_fut),
        EvaluationSample("p2", 1, 1.0, p2_hist, p2_fut),
    ]
    report = PredictionEvaluator(ConstantVelocityPredictor()).evaluate_samples(samples, timestep=1.0)
    assert report.evaluated_samples == 2
    assert report.mean_ade == pytest.approx(2.0, abs=1e-12)
    assert report.mean_fde == pytest.approx(2.5, abs=1e-12)
    assert report.median_ade == pytest.approx(2.0, abs=1e-12)
    assert report.median_fde == pytest.approx(2.5, abs=1e-12)


def test_11_multiple_stochastic_samples():
    # Ground truth: [(1, 0), (2, 0)]
    # Sample 0: exact match -> ADE=0, FDE=0
    # Sample 1: [(1, 2), (2, 2)] -> ADE=2, FDE=2
    # Sample 2: [(1, -2), (2, -2)] -> ADE=2, FDE=2
    # Mean-of-3 ADE = 4/3, Oracle Best-of-3 ADE = 0.0
    # Mean-Traj = [(1, 0), (2, 0)] -> Mean-Traj ADE = 0.0
    # Pairwise step distances: (0,1)=2, (0,2)=2, (1,2)=4 => mean diversity = 8/3
    gt = [(1.0, 0.0), (2.0, 0.0)]
    raw_samples = [
        [(1.0, 0.0), (2.0, 0.0)],
        [(1.0, 2.0), (2.0, 2.0)],
        [(1.0, -2.0), (2.0, -2.0)],
    ]
    expected = ref_stochastic_summary(gt, raw_samples)
    assert expected["mean_of_k_ade"] == pytest.approx(4.0 / 3.0, abs=1e-12)
    assert expected["oracle_best_of_k_ade"] == pytest.approx(0.0, abs=1e-12)
    assert expected["diversity"] == pytest.approx(8.0 / 3.0, abs=1e-12)

    from genevac.prediction.interfaces import StochasticTrajectoryPredictor

    class FixedStochasticPredictor(StochasticTrajectoryPredictor):
        def predict_samples(self, snapshot, agent_id, k_samples=3, horizon=2, prediction_interval=1.0, context=None, seed=42):
            preds = []
            for idx, pts in enumerate(raw_samples[:k_samples]):
                preds.append(
                    TrajectoryPrediction(
                        agent_id=agent_id,
                        source_step_index=snapshot.current_step,
                        source_timestamp=snapshot.current_timestamp,
                        predictions=tuple(
                            PredictedPosition(x=x, y=y, timestamp=snapshot.current_timestamp + (t + 1) * 1.0)
                            for t, (x, y) in enumerate(pts)
                        ),
                    )
                )
            mean_pred = preds[0]
            return type("Multi", (), {"samples": tuple(preds), "mean_prediction": mean_pred})()

    hist = (
        TrajectoryObservation("p1", 0, 0.0, -1.0, 0.0, TrajectoryCategory.SIMULATED),
        TrajectoryObservation("p1", 1, 1.0, 0.0, 0.0, TrajectoryCategory.SIMULATED),
    )
    fut = (
        TrajectoryObservation("p1", 2, 2.0, 1.0, 0.0, TrajectoryCategory.SIMULATED),
        TrajectoryObservation("p1", 3, 3.0, 2.0, 0.0, TrajectoryCategory.SIMULATED),
    )
    sample = EvaluationSample("p1", 1, 1.0, hist, fut)
    rep = PredictionEvaluator(FixedStochasticPredictor()).evaluate_stochastic_samples([sample], k_samples=3, timestep=1.0)
    assert rep.mean_of_k_ade == pytest.approx(expected["mean_of_k_ade"], abs=1e-12)
    assert rep.oracle_best_of_k_ade == pytest.approx(expected["oracle_best_of_k_ade"], abs=1e-12)
    assert rep.mean_trajectory_ade == pytest.approx(0.0, abs=1e-12)
    assert rep.mean_sample_diversity == pytest.approx(expected["diversity"], abs=1e-12)


def _make_hall_with_dividing_wall() -> Building:
    from genevac.environment.generation import BottleneckConfig, BottleneckGenerator
    res = BottleneckGenerator().generate(
        BottleneckConfig(
            building_id="audit_wall_hall",
            room_width=10.0,
            room_height=10.0,
            num_chambers=2,
            constriction_width=2.0,
            seed=42,
        )
    )
    assert res.success and res.building is not None
    return res.building


def test_12_and_13_zero_violations_and_known_wall_intersection():
    bldg = _make_hall_with_dividing_wall()
    adapted = convert_building_for_mid(bldg)

    # Zero-violation trajectory in open upper corridor (y=1.0)
    snap = TrajectorySnapshot(
        current_step=1,
        current_timestamp=0.4,
        timestep=0.4,
        trajectories={
            "p_safe": (
                TrajectoryObservation("p_safe", 0, 0.0, 2.0, 1.0, TrajectoryCategory.SIMULATED),
                TrajectoryObservation("p_safe", 1, 0.4, 3.0, 1.0, TrajectoryCategory.SIMULATED),
            ),
            "p_wall": (
                TrajectoryObservation("p_wall", 0, 0.0, 8.0, 2.0, TrajectoryCategory.SIMULATED),
                TrajectoryObservation("p_wall", 1, 0.4, 9.0, 2.0, TrajectoryCategory.SIMULATED),
            ),
        },
    )
    safe_pred = TrajectoryPrediction(
        agent_id="p_safe",
        source_step_index=1,
        source_timestamp=0.4,
        predictions=(
            PredictedPosition(x=4.0, y=1.0, timestamp=0.8),
            PredictedPosition(x=5.0, y=1.0, timestamp=1.2),
        ),
    )
    wall_pred = TrajectoryPrediction(
        agent_id="p_wall",
        source_step_index=1,
        source_timestamp=0.4,
        predictions=(
            PredictedPosition(x=11.0, y=2.0, timestamp=0.8),  # crosses dividing wall at x=10, y=2 (door is y in [4,6])
            PredictedPosition(x=12.0, y=2.0, timestamp=1.2),
        ),
    )
    audit_safe = audit_trajectory_geometry(safe_pred, snap, adapted, building=bldg)
    assert audit_safe.wall_violation_steps == 0
    assert audit_safe.obstacle_violation_steps == 0
    assert audit_safe.boundary_violation_steps == 0

    audit_wall = audit_trajectory_geometry(wall_pred, snap, adapted, building=bldg)
    assert audit_wall.has_wall_violation is True
    assert audit_wall.wall_violation_steps == 1


def test_14_known_pairwise_proximity_violation():
    snap = TrajectorySnapshot(
        current_step=0,
        current_timestamp=0.0,
        timestep=0.4,
        trajectories={
            "a": (TrajectoryObservation("a", 0, 0.0, 5.0, 5.0, TrajectoryCategory.SIMULATED),),
            "b": (TrajectoryObservation("b", 0, 0.0, 5.2, 5.0, TrajectoryCategory.SIMULATED),),
        },
    )
    # Agents stay 0.2 m apart (< 2*0.3 + 0.05 = 0.65 m)
    pred_a = TrajectoryPrediction("a", 0, 0.0, (PredictedPosition(x=5.0, y=5.5, timestamp=0.4),))
    pred_b = TrajectoryPrediction("b", 0, 0.0, (PredictedPosition(x=5.2, y=5.5, timestamp=0.4),))
    res = audit_pairwise_predicted_collision_risk({"a": pred_a, "b": pred_b}, snap)
    assert res["total_pairs"] == 1
    assert res["colliding_pairs"] == 1
    assert res["colliding_pair_steps"] == 1
    assert res["threshold_m"] == pytest.approx(0.65, abs=1e-12)
    assert calculate_minimum_separation([(5.0, 5.0), (5.2, 5.0)]) == pytest.approx(0.2, abs=1e-12)


def test_15_and_16_incomplete_vs_complete_evacuation():
    # Complete evacuation: 2 agents exit at t=2.0 and t=4.0; step_count=40, dt=0.1 -> T=4.0 s
    assert calculate_clearance_time(40, 0.1) == pytest.approx(4.0, abs=1e-12)
    assert calculate_exit_throughput(2, 4.0) == pytest.approx(0.5, abs=1e-12)
    times = calculate_agent_evacuation_times([("a1", 2.0), ("a2", 4.0), ("a1", 2.5)])
    assert times == {"a1": 2.0, "a2": 4.0}
    series = calculate_evacuation_rate_series([0, 1, 2], total_population=2)
    assert series == [0.0, 0.5, 1.0]

    # Incomplete evacuation via SFM with max_steps=2 (far from exit -> 0/2 evacuated)
    from genevac.pedestrian.models import PedestrianState, Velocity2D
    bldg = _make_hall_with_dividing_wall()
    area_id = bldg.walkable_areas[0].id
    exit_id = bldg.exits[0].id
    peds = [
        PedestrianState(id="p1", position=Point(2.0, 5.0), velocity=Velocity2D(0, 0), target_exit_id=exit_id, current_area_id=area_id),
        PedestrianState(id="p2", position=Point(2.0, 3.0), velocity=Velocity2D(0, 0), target_exit_id=exit_id, current_area_id=area_id),
    ]
    sfm = SocialForceEvacuationBaseline(bldg, peds, config=SFMConfig(max_steps=2, dt_s=0.1), seed=42)
    m = sfm.run()
    assert m.evacuated_count == 0
    assert m.remaining_count == 2
    assert m.mean_evacuation_time_s is None
    assert m.throughput_ped_per_s == 0.0
    assert m.termination_reason == "max_steps_reached"


def test_17_ersI_formula_and_multiseed_aggregation():
    # Hand-calculated ERSI test:
    # detour: L=12, L_min=10, d_max=0.5 => r_L = (1.2 - 1)/0.5 = 0.4
    # clearance: C_min=0.8, C_safe=1.0 => r_C = 0.2
    # density: rho=1.0, rho_crit=4.0 => r_rho = 0.25
    # exit_q: Q=4.0, Q_ref=20.0 => r_Q = 0.2
    # visibility: V=10.0, V_ref=10.0 => r_V = 0.0
    # ERSI = 100 * ((0.6 * 0.8 * 0.75 * 0.8 * 1.0) ** 0.2) = 100 * (0.288 ** 0.2)
    expected_ersi = ref_ersi(12.0, 10.0, 0.8, 1.0, 4.0, 10.0)
    res = calculate_ersi(
        ERSIMeasurements(
            route_length_m=12.0,
            shortest_feasible_length_m=10.0,
            min_clearance_m=0.8,
            max_density_ped_per_m2=1.0,
            exit_congestion=4.0,
            visibility_m=10.0,
            is_feasible=True,
        ),
        config=ERSIConfig(),
    )
    assert res.status == ERSIStatus.FEASIBLE
    assert res.ersi == pytest.approx(expected_ersi, abs=1e-9)
    assert res.ersi == pytest.approx(100.0 * (0.288 ** 0.2), abs=1e-9)

    # Aggregation across multiple seeds (sample std ddof=1)
    seed_vals = [95.0, 96.0, 97.0]
    agg = aggregate_metric_series(seed_vals, metric_name="ersi", unit="score")
    assert agg.mean == pytest.approx(statistics.fmean(seed_vals), abs=1e-12)
    assert agg.std_dev == pytest.approx(statistics.stdev(seed_vals), abs=1e-12)
    assert agg.std_dev_convention == "sample_ddof_1"
