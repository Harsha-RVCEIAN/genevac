"""Focused Phase 1 tests for the shared prediction and evaluation architecture.

Verifies:
1. Existing public contracts remain compatible.
2. ConstantVelocityPredictor satisfies TrajectoryPredictor and works through PredictionEvaluator.
3. Context-free and context-aware prediction (EnvironmentMap and Building).
4. Future observations cannot enter PredictionContext.
5. Invalid target_exit_id is rejected with TrajectoryValidationError.
6. Deterministic and stochastic predictors use the common PredictionEvaluator pathway.
7. Mean-of-K, oracle best-of-K, mean-trajectory ADE/FDE, and sample diversity are exact
   (and mean_prediction is never silently treated as a sampled trajectory).
8. TrajectorySafetyAdapter preserves raw_prediction, checks intermediate segments and
   dynamic neighbors, reports correction metadata, and refuses to fabricate safety on
   missing/unsupported geometry.
9. Existing CollisionAvoidanceSafetyLayer movement-command behavior remains unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pytest

from genevac.environment import EnvironmentMap, Exit, Obstacle
from genevac.environment.builder import create_initial_building
from genevac.environment.geometry import Point
from genevac.pedestrian.models import PedestrianState, Velocity2D
from genevac.prediction import (
    CollisionAvoidanceSafetyLayer,
    ConstantVelocityPredictor,
    EvaluationSample,
    EvacuationMIDConfig,
    EvacuationMIDPredictor,
    MultiTrajectoryPrediction,
    PredictedPosition,
    PredictionContext,
    PredictionEvaluator,
    SafeTrajectoryResult,
    SimulationEvacuationBaseline,
    StaticContextResolver,
    StochasticEvaluationReport,
    StochasticTrajectoryPredictor,
    TrajectoryCategory,
    TrajectoryObservation,
    TrajectoryPrediction,
    TrajectoryPredictor,
    TrajectorySafetyAdapter,
    TrajectorySafetyWrapper,
    TrajectorySnapshot,
    TrajectoryValidationError,
)
from genevac.simulation.movement import check_collision, is_position_in_walkable_space


def _make_linear_sample(
    agent_id: str = "p1",
    x0: float = 2.0,
    y0: float = 5.0,
    vx: float = 1.0,
    vy: float = 0.0,
    dt: float = 0.4,
    n_hist: int = 4,
    n_fut: int = 4,
    neighbors: tuple = (),
) -> EvaluationSample:
    history = tuple(
        TrajectoryObservation(
            agent_id=agent_id,
            step_index=i,
            timestamp=round(i * dt, 6),
            x=x0 + vx * i * dt,
            y=y0 + vy * i * dt,
            category=TrajectoryCategory.OBSERVED,
        )
        for i in range(n_hist)
    )
    future = tuple(
        TrajectoryObservation(
            agent_id=agent_id,
            step_index=n_hist + k,
            timestamp=round((n_hist + k) * dt, 6),
            x=x0 + vx * (n_hist + k) * dt,
            y=y0 + vy * (n_hist + k) * dt,
            category=TrajectoryCategory.OBSERVED,
        )
        for k in range(n_fut)
    )
    return EvaluationSample(
        agent_id=agent_id,
        reference_step=history[-1].step_index,
        reference_timestamp=history[-1].timestamp,
        history=history,
        ground_truth_future=future,
        neighbor_trajectories=neighbors,
    )


class _RecordingContextPredictor:
    """Minimal contextual predictor fixture that records received environment and exit."""

    def __init__(self) -> None:
        self.received_contexts: list[PredictionContext | None] = []
        self._cv = ConstantVelocityPredictor()

    def predict(
        self,
        snapshot: TrajectorySnapshot,
        agent_id: str,
        horizon: int = 12,
        prediction_interval: float | None = None,
        context: PredictionContext | None = None,
    ) -> TrajectoryPrediction:
        self.received_contexts.append(context)
        return self._cv.predict(
            snapshot=snapshot,
            agent_id=agent_id,
            horizon=horizon,
            prediction_interval=prediction_interval,
        )


class _ExactStochasticFixturePredictor:
    """Deterministic K-sample fixture with analytically known ADE, FDE, and diversity.

    Produces K=2 samples offset in +Y by +1.0 m and +3.0 m relative to constant velocity,
    plus a distinct mean_prediction offset in +Y by +2.0 m (and a deliberately distinct
    check that mean_prediction is NOT included in the K samples).
    """

    def __init__(self, offsets_y: tuple[float, ...] = (1.0, 3.0), mean_offset_y: float = 2.0) -> None:
        self.offsets_y = offsets_y
        self.mean_offset_y = mean_offset_y
        self.received_seeds: list[int | None] = []
        self.received_contexts: list[PredictionContext | None] = []
        self._cv = ConstantVelocityPredictor()

    def predict_samples(
        self,
        snapshot: TrajectorySnapshot,
        agent_id: str,
        k_samples: int | None = None,
        horizon: int | None = None,
        prediction_interval: float | None = None,
        seed: int | None = None,
        context: PredictionContext | None = None,
    ) -> MultiTrajectoryPrediction:
        self.received_seeds.append(seed)
        self.received_contexts.append(context)
        h = horizon or 4
        base = self._cv.predict(snapshot, agent_id, horizon=h, prediction_interval=prediction_interval)
        samples = []
        for offset in self.offsets_y[: (k_samples or len(self.offsets_y))]:
            pts = tuple(
                PredictedPosition(timestamp=p.timestamp, x=p.x, y=p.y + offset)
                for p in base.predictions
            )
            samples.append(
                TrajectoryPrediction(
                    agent_id=agent_id,
                    source_step_index=base.source_step_index,
                    source_timestamp=base.source_timestamp,
                    predictions=pts,
                )
            )
        mean_pts = tuple(
            PredictedPosition(timestamp=p.timestamp, x=p.x, y=p.y + self.mean_offset_y)
            for p in base.predictions
        )
        mean_pred = TrajectoryPrediction(
            agent_id=agent_id,
            source_step_index=base.source_step_index,
            source_timestamp=base.source_timestamp,
            predictions=mean_pts,
        )
        return MultiTrajectoryPrediction(
            agent_id=agent_id,
            source_step_index=base.source_step_index,
            source_timestamp=base.source_timestamp,
            samples=tuple(samples),
            mean_prediction=mean_pred,
            sample_diversity=2.0,
            point_walkability=1.0,
            segment_collision_free=1.0,
            walkable_validity=1.0,
            is_trained_model=False,
            sample_count=len(samples),
        )


class TestSharedPredictionArchitecture:
    def test_existing_contracts_and_protocols_compatible(self):
        cv = ConstantVelocityPredictor()
        assert isinstance(cv, TrajectoryPredictor)
        assert not isinstance(cv, StochasticTrajectoryPredictor)

        mid = EvacuationMIDPredictor(EvacuationMIDConfig(diffusion_steps=3, horizon=4, prediction_interval=0.4))
        assert isinstance(mid, TrajectoryPredictor)
        assert isinstance(mid, StochasticTrajectoryPredictor)

        adapter = TrajectorySafetyAdapter()
        assert isinstance(adapter, TrajectorySafetyWrapper)

        sample = _make_linear_sample()
        snap = sample.to_snapshot(timestep=0.4)
        assert isinstance(snap, TrajectorySnapshot)
        assert not hasattr(sample, "environment")

    def test_constant_velocity_works_through_common_evaluator_context_free(self):
        sample = _make_linear_sample(vx=1.5, vy=-0.5, dt=0.4)
        evaluator = PredictionEvaluator(ConstantVelocityPredictor())
        report = evaluator.evaluate_samples([sample], timestep=0.4)
        assert report.evaluated_samples == 1
        assert report.failed_samples == 0
        assert report.mean_ade == pytest.approx(0.0, abs=1e-6)
        assert report.mean_fde == pytest.approx(0.0, abs=1e-6)

    def test_prediction_context_rejects_future_keys_and_invalid_exits(self):
        env = EnvironmentMap(width=20.0, height=10.0)
        env.add_exit(Exit(id="exit_east", position=(20.0, 5.0), width=2.0))

        # Future keys in metadata must be rejected
        for forbidden in ("ground_truth", "ground_truth_future", "future", "future_positions"):
            with pytest.raises(ValueError, match="prohibited"):
                PredictionContext(environment=env, metadata={forbidden: [1, 2, 3]})

        # Invalid exit ID in environment must raise TrajectoryValidationError
        with pytest.raises(TrajectoryValidationError, match="Invalid target_exit_id"):
            PredictionContext(environment=env, target_exit_id="nonexistent_exit")

        # Specifying target_exit_id with environment=None must raise TrajectoryValidationError
        with pytest.raises(TrajectoryValidationError, match="environment is None"):
            PredictionContext(environment=None, target_exit_id="exit_east")

        # Valid context with EnvironmentMap and Building
        ctx_env = PredictionContext(environment=env, target_exit_id="exit_east")
        assert ctx_env.target_exit_id == "exit_east"

        building = create_initial_building()
        valid_exit_id = building.exits[0].id
        ctx_bldg = PredictionContext(environment=building, target_exit_id=valid_exit_id)
        assert ctx_bldg.environment is building
        assert ctx_bldg.target_exit_id == valid_exit_id

    def test_context_aware_predictor_receives_correct_per_sample_context(self):
        env = EnvironmentMap(width=20.0, height=10.0)
        env.add_exit(Exit(id="exit_A", position=(20.0, 3.0), width=2.0))
        env.add_exit(Exit(id="exit_B", position=(20.0, 7.0), width=2.0))

        s1 = _make_linear_sample(agent_id="p1")
        s2 = _make_linear_sample(agent_id="p2")

        ctx_a = PredictionContext(environment=env, target_exit_id="exit_A")
        ctx_b = PredictionContext(environment=env, target_exit_id="exit_B")
        resolver = StaticContextResolver(per_agent_contexts={"p1": ctx_a, "p2": ctx_b})

        predictor = _RecordingContextPredictor()
        evaluator = PredictionEvaluator(predictor=predictor, context_resolver=resolver)
        report = evaluator.evaluate_samples([s1, s2], timestep=0.4)

        assert report.evaluated_samples == 2
        assert len(predictor.received_contexts) == 2
        assert predictor.received_contexts[0] is ctx_a
        assert predictor.received_contexts[1] is ctx_b

    def test_generic_stochastic_evaluation_exact_metrics_and_mean_separation(self):
        sample = _make_linear_sample(vx=1.0, vy=0.0, dt=0.4, n_hist=4, n_fut=4)
        # Samples have Y-offsets +1.0 and +3.0; mean_prediction has a distinct offset +0.25
        # to prove mean_prediction is NOT mixed into the K=2 sampled trajectories.
        stoch_pred = _ExactStochasticFixturePredictor(offsets_y=(1.0, 3.0), mean_offset_y=0.25)
        evaluator = PredictionEvaluator(predictor=stoch_pred)
        report = evaluator.evaluate_stochastic_samples([sample], k_samples=2, timestep=0.4, seed=100)

        assert isinstance(report, StochasticEvaluationReport)
        assert report.evaluated_samples == 1
        assert report.failed_samples == 0
        assert report.skipped_samples == 0
        assert stoch_pred.received_seeds == [100]

        # Exact expected values:
        # K=2 samples have constant errors 1.0 and 3.0 -> mean_of_k = 2.0, oracle_best_of_k = 1.0
        assert report.mean_of_k_ade == pytest.approx(2.0, abs=1e-6)
        assert report.mean_of_k_fde == pytest.approx(2.0, abs=1e-6)
        assert report.oracle_best_of_k_ade == pytest.approx(1.0, abs=1e-6)
        assert report.oracle_best_of_k_fde == pytest.approx(1.0, abs=1e-6)
        # Mean trajectory evaluated separately (0.25 m), NOT treated as a sampled trajectory
        assert report.mean_trajectory_ade == pytest.approx(0.25, abs=1e-6)
        assert report.mean_trajectory_fde == pytest.approx(0.25, abs=1e-6)
        # Pairwise distance between +1.0 and +3.0 trajectories is exactly 2.0 m
        assert report.mean_sample_diversity == pytest.approx(2.0, abs=1e-6)

    def test_mid_works_through_generic_stochastic_evaluator_with_context(self):
        env = EnvironmentMap(width=30.0, height=15.0)
        env.add_exit(Exit(id="exit_east", position=(30.0, 7.5), width=2.0))
        ctx = PredictionContext(environment=env, target_exit_id="exit_east")
        resolver = StaticContextResolver(default_context=ctx)

        mid = EvacuationMIDPredictor(
            EvacuationMIDConfig(diffusion_steps=4, horizon=4, prediction_interval=0.4, k_samples=3)
        )
        sample = _make_linear_sample(x0=5.0, y0=7.5, vx=1.0, vy=0.0, dt=0.4, n_hist=4, n_fut=4)
        evaluator = PredictionEvaluator(predictor=mid, context_resolver=resolver)

        r1 = evaluator.evaluate_stochastic_samples([sample], k_samples=3, timestep=0.4, seed=77)
        r2 = evaluator.evaluate_stochastic_samples([sample], k_samples=3, timestep=0.4, seed=77)

        assert r1.evaluated_samples == 1
        assert math.isfinite(r1.mean_of_k_ade)
        assert math.isfinite(r1.oracle_best_of_k_ade)
        assert r1.oracle_best_of_k_ade <= r1.mean_of_k_ade + 1e-9
        # Reproducible with same seed
        assert r1.mean_of_k_ade == pytest.approx(r2.mean_of_k_ade, abs=1e-9)

    def test_safety_adapter_preserves_raw_checks_segments_and_reports_metadata(self):
        env = EnvironmentMap(width=20.0, height=10.0)
        # Obstacle sits directly between x=4.0 and x=8.0 at y=4.0..6.0
        env.add_obstacle(Obstacle(id="obs_mid", bounds=(4.5, 4.0, 6.5, 6.0)))
        ctx = PredictionContext(environment=env, pedestrian_radius=0.3)

        # Agent is at (3.5, 5.0) moving right; step 0 jumps straight through obstacle to (7.5, 5.0)
        # Note: final point (7.5, 5.0) is walkable, but the SEGMENT (3.5, 5.0)->(7.5, 5.0) crosses the obstacle!
        sample = _make_linear_sample(x0=2.3, y0=5.0, vx=1.0, vy=0.0, dt=0.4, n_hist=4, n_fut=2)
        snap = sample.to_snapshot(timestep=0.4)
        raw_pred = TrajectoryPrediction(
            agent_id="p1",
            source_step_index=3,
            source_timestamp=1.2,
            predictions=(
                PredictedPosition(timestamp=1.6, x=7.5, y=5.0),
                PredictedPosition(timestamp=2.0, x=8.5, y=5.0),
            ),
        )

        adapter = TrajectorySafetyAdapter()
        res = adapter.apply(raw_pred, snap, context=ctx)

        assert isinstance(res, SafeTrajectoryResult)
        assert res.safety_evaluated is True
        assert res.raw_prediction == raw_pred  # raw preserved unmodified
        assert res.is_raw_safe is False  # caught intermediate obstacle crossing even though endpoint is walkable!
        assert res.interventions_applied >= 1
        assert res.wall_obstacle_violations + res.walkable_violations >= 1
        assert res.total_correction_m > 0.0
        assert res.max_correction_m > 0.0
        assert res.safe_prediction != res.raw_prediction

    def test_safety_adapter_checks_dynamic_neighbors_and_rejects_missing_geometry(self):
        env = EnvironmentMap(width=20.0, height=10.0)
        ctx = PredictionContext(environment=env, pedestrian_radius=0.3)

        # Neighbor p2 stationary right at (4.0, 5.0) where p1 is predicted to step
        nbr_seq = (
            TrajectoryObservation("p2", 0, 0.8, 4.0, 5.0, TrajectoryCategory.OBSERVED),
            TrajectoryObservation("p2", 1, 1.2, 4.0, 5.0, TrajectoryCategory.OBSERVED),
        )
        sample = _make_linear_sample(
            agent_id="p1", x0=2.0, y0=5.0, vx=1.0, vy=0.0, dt=0.4, n_hist=4, n_fut=2,
            neighbors=(("p2", nbr_seq),),
        )
        snap = sample.to_snapshot(timestep=0.4)
        cv_pred = ConstantVelocityPredictor().predict(snap, "p1", horizon=2, prediction_interval=0.4)

        adapter = TrajectorySafetyAdapter()
        res = adapter.apply(cv_pred, snap, context=ctx)
        assert res.safety_evaluated is True
        assert res.is_raw_safe is False
        assert res.neighbor_violations >= 1
        assert res.interventions_applied >= 1

        # Missing geometry must NOT fabricate a fake safe result
        res_no_env = adapter.apply(cv_pred, snap, context=None)
        assert res_no_env.safety_evaluated is False
        assert res_no_env.is_raw_safe is None
        assert res_no_env.is_adjusted_safe is None
        assert res_no_env.unsupported_reason is not None

        # Unsupported geometry object must NOT fabricate a fake safe result
        res_bad_env = adapter.apply(cv_pred, snap, context=PredictionContext(environment=object()))
        assert res_bad_env.safety_evaluated is False
        assert res_bad_env.is_raw_safe is None

    def test_evaluator_with_safety_separates_raw_and_safe_reports(self):
        env = EnvironmentMap(width=20.0, height=10.0)
        env.add_obstacle(Obstacle(id="obs_block", bounds=(4.5, 4.0, 6.5, 6.0)))
        resolver = StaticContextResolver(default_context=PredictionContext(environment=env))

        sample = _make_linear_sample(x0=2.0, y0=5.0, vx=2.0, vy=0.0, dt=0.4, n_hist=4, n_fut=2)
        evaluator = PredictionEvaluator(
            predictor=ConstantVelocityPredictor(),
            context_resolver=resolver,
            safety_adapter=TrajectorySafetyAdapter(),
        )
        comp = evaluator.evaluate_samples_with_safety([sample], timestep=0.4)
        assert comp.safety_evaluated_samples == 1
        assert comp.raw_report.evaluated_samples == 1
        assert comp.safe_report.evaluated_samples == 1
        assert comp.raw_safe_samples == 0
        assert comp.total_interventions >= 1

    def test_existing_collision_avoidance_safety_layer_movement_command_unchanged(self):
        building = create_initial_building()
        safety = CollisionAvoidanceSafetyLayer(building)
        exit_obj = building.exits[0]
        ped = PedestrianState(
            id="p_cmd",
            position=Point(2.0, 5.0),
            velocity=Velocity2D(1.0, 0.0),
            preferred_speed=1.34,
            radius=0.3,
            target_exit_id=exit_obj.id,
        )
        res = safety.evaluate_and_enforce(
            agent_id="p_cmd",
            current_pedestrian=ped,
            proposed_target=(2.13, 5.0),
            dt=0.1,
            step_index=1,
            current_time=0.1,
            target_exit_obj=exit_obj,
            is_walkable_fn=is_position_in_walkable_space,
            check_collision_fn=check_collision,
        )
        assert res.is_proposed_safe is True
        assert res.intervention_applied is False

        # Also verify TrajectorySafetyAdapter works on authoritative Building geometry
        bldg_ctx = PredictionContext(environment=building, target_exit_id=exit_obj.id, pedestrian_radius=0.3)
        sample = _make_linear_sample(x0=2.0, y0=5.0, vx=1.0, vy=0.0, dt=0.1, n_hist=3, n_fut=2)
        snap = sample.to_snapshot(timestep=0.1)
        pred = ConstantVelocityPredictor().predict(snap, "p1", horizon=2, prediction_interval=0.1)
        bldg_res = TrajectorySafetyAdapter().apply(pred, snap, context=bldg_ctx)
        assert bldg_res.safety_evaluated is True
        assert bldg_res.raw_prediction == pred
