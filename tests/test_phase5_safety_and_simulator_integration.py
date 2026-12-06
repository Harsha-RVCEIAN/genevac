"""Phase 5 tests: Geometry-Aware Safety Layer, SimulationEngine Integration, GUI & Model Execution."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import pytest


def _load_local_cls(rel_path: str, cls_name: str):
    """Load a class from local src/ without mutating sys.modules or sys.path."""
    mod_path = Path(__file__).resolve().parents[1] / "src" / rel_path
    spec = importlib.util.spec_from_file_location(f"_local_phase5_{cls_name}", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, cls_name)


def _load_local_simulation_engine_cls():
    return _load_local_cls("genevac/simulation/engine.py", "SimulationEngine")

from genevac.environment.geometry import LineSegment, Point, Rectangle, WallAlignment
from genevac.environment.models import Building, Exit, Obstacle, WalkableArea, Wall
from genevac.pedestrian.models import PedestrianState, PedestrianStatus, Velocity2D
from genevac.prediction import (
    AgentPredictionRecord,
    ConstantVelocityPredictor,
    MIDCoreConfig,
    MIDPredictor,
    PredictedPosition,
    PredictionContext,
    PredictionEvaluator,
    PredictionRuntimeConfig,
    SafetyConfig,
    SceneLayoutRaster,
    SimulationPredictionService,
    StaticContextResolver,
    TrajectoryCategory,
    TrajectoryObservation,
    TrajectoryPrediction,
    TrajectorySafetyAdapter,
    TrajectorySnapshot,
    resolve_execution_device,
)
from genevac.simulation.engine import SimulationEngine


def _make_building_with_obstacle() -> Building:
    """Create a 12m x 8m hall with a central 2m x 2m obstacle and one east exit."""
    area = WalkableArea(id="hall", bounds=Rectangle(0.0, 0.0, 12.0, 8.0))
    obstacle = Obstacle(id="pillar", bounds=Rectangle(5.0, 3.0, 2.0, 2.0))
    walls = [
        Wall(id="w_top", start=Point(0.0, 0.0), end=Point(12.0, 0.0), alignment=WallAlignment.POSITIVE),
        Wall(id="w_bot", start=Point(0.0, 8.0), end=Point(12.0, 8.0), alignment=WallAlignment.NEGATIVE),
        Wall(id="w_left", start=Point(0.0, 0.0), end=Point(0.0, 8.0), alignment=WallAlignment.POSITIVE),
        Wall(id="w_right_top", start=Point(12.0, 0.0), end=Point(12.0, 3.0), alignment=WallAlignment.NEGATIVE),
        Wall(id="w_right_bot", start=Point(12.0, 5.0), end=Point(12.0, 8.0), alignment=WallAlignment.NEGATIVE),
    ]
    exit_e = Exit(
        id="exit_east",
        segment=LineSegment(Point(12.0, 3.0), Point(12.0, 5.0)),
        width=2.0,
        boundary="right",
        connected_area_id="hall",
    )
    return Building(
        id="phase5_hall",
        width=12.0,
        height=8.0,
        walkable_areas=[area],
        walls=walls,
        obstacles=[obstacle],
        exits=[exit_e],
    )


def _make_snapshot(agent_id: str, pts: list[tuple[float, float, float]], neighbors: dict | None = None) -> TrajectorySnapshot:
    trajs = {
        agent_id: tuple(
            TrajectoryObservation(
                agent_id=agent_id, x=x, y=y, step_index=i, timestamp=t, category=TrajectoryCategory.SIMULATED
            )
            for i, (x, y, t) in enumerate(pts)
        )
    }
    if neighbors:
        for nid, npts in neighbors.items():
            trajs[nid] = tuple(
                TrajectoryObservation(
                    agent_id=nid, x=x, y=y, step_index=i, timestamp=t, category=TrajectoryCategory.SIMULATED
                )
                for i, (x, y, t) in enumerate(npts)
            )
    return TrajectorySnapshot(
        current_step=len(pts) - 1,
        current_timestamp=pts[-1][2],
        timestep=0.4,
        trajectories=trajs,
    )


class TestPhase5SafetyLayer:
    def test_wall_crossing_obstacle_crossing_and_walkable_violation_correction(self) -> None:
        b = _make_building_with_obstacle()
        adapter = TrajectorySafetyAdapter()
        ctx = PredictionContext(environment=b, pedestrian_radius=0.3)

        # 1. Wall-crossing trajectory (heading north through y=0 wall)
        snap_wall = _make_snapshot("p_wall", [(2.0, 1.2, 0.0), (2.0, 0.8, 0.4)])
        raw_wall = TrajectoryPrediction(
            agent_id="p_wall",
            source_step_index=1,
            source_timestamp=0.4,
            predictions=(
                PredictedPosition(timestamp=0.8, x=2.0, y=0.2),
                PredictedPosition(timestamp=1.2, x=2.0, y=-0.5),
            ),
        )
        res_wall = adapter.apply(raw_wall, snap_wall, context=ctx)
        assert res_wall.safety_evaluated is True
        assert res_wall.is_raw_safe is False
        assert res_wall.raw_wall_violations >= 1
        assert res_wall.adjusted_wall_violations == 0
        assert res_wall.is_adjusted_safe is True
        # Original prediction immutability
        assert res_wall.raw_prediction.predictions[-1].y == -0.5

        # 2. Obstacle-crossing trajectory (heading straight into pillar [5..7]x[3..5])
        snap_obs = _make_snapshot("p_obs", [(4.0, 4.0, 0.0), (4.5, 4.0, 0.4)])
        raw_obs = TrajectoryPrediction(
            agent_id="p_obs",
            source_step_index=1,
            source_timestamp=0.4,
            predictions=(
                PredictedPosition(timestamp=0.8, x=5.5, y=4.0),
                PredictedPosition(timestamp=1.2, x=6.2, y=4.0),
            ),
        )
        res_obs = adapter.apply(raw_obs, snap_obs, context=ctx)
        assert res_obs.safety_evaluated is True
        assert res_obs.raw_obstacle_violations >= 1
        assert res_obs.adjusted_obstacle_violations == 0
        assert res_obs.is_adjusted_safe is True

        # 3. Walkable-region violation (jumping outside building bounds)
        snap_walk = _make_snapshot("p_walk", [(2.0, 2.0, 0.0), (2.2, 2.0, 0.4)])
        raw_walk = TrajectoryPrediction(
            agent_id="p_walk",
            source_step_index=1,
            source_timestamp=0.4,
            predictions=(PredictedPosition(timestamp=0.8, x=15.0, y=2.0),),
        )
        res_walk = adapter.apply(raw_walk, snap_walk, context=ctx)
        assert res_walk.safety_evaluated is True
        assert res_walk.is_raw_safe is False
        assert res_walk.interventions_applied == 1

    def test_dynamic_pedestrian_intersection_and_min_separation_enforcement(self) -> None:
        b = _make_building_with_obstacle()
        cfg = SafetyConfig(min_pedestrian_separation_m=1.0, hard_margin_m=0.05)
        adapter = TrajectorySafetyAdapter(config=cfg)
        ctx = PredictionContext(environment=b, pedestrian_radius=0.3)

        # Target moving east at y=2.0, neighbor moving west at y=2.0 -> head-on conflict at t=0.8
        # Separated by 1.2m at t=0.4 (> min_pedestrian_separation_m=1.0), colliding at t=0.8
        snap = _make_snapshot(
            "p1",
            [(2.0, 2.0, 0.0), (2.4, 2.0, 0.4)],
            neighbors={"p2": [(4.0, 2.0, 0.0), (3.6, 2.0, 0.4)]},
        )
        raw = TrajectoryPrediction(
            agent_id="p1",
            source_step_index=1,
            source_timestamp=0.4,
            predictions=(
                PredictedPosition(timestamp=0.8, x=2.9, y=2.0),
                PredictedPosition(timestamp=1.2, x=3.4, y=2.0),
            ),
        )
        res = adapter.apply(raw, snap, context=ctx)
        assert res.safety_evaluated is True
        assert res.raw_neighbor_violations >= 1
        assert res.adjusted_neighbor_violations == 0
        assert res.is_adjusted_safe is True
        assert res.total_correction_m > 0.0

    def test_impossible_correction_and_missing_invalid_geometry(self) -> None:
        b = _make_building_with_obstacle()
        # Cap max correction to 0.0m -> impossible to move away from obstacle
        strict_adapter = TrajectorySafetyAdapter(config=SafetyConfig(max_correction_distance_m=0.0))
        ctx = PredictionContext(environment=b, pedestrian_radius=0.3)
        snap = _make_snapshot("p_obs", [(4.0, 4.0, 0.0), (4.5, 4.0, 0.4)])
        raw = TrajectoryPrediction(
            agent_id="p_obs",
            source_step_index=1,
            source_timestamp=0.4,
            predictions=(PredictedPosition(timestamp=0.8, x=5.5, y=4.0),),
        )
        res_imp = strict_adapter.apply(raw, snap, context=ctx)
        assert res_imp.safety_evaluated is True
        assert res_imp.is_adjusted_safe is False
        assert res_imp.unresolved_violations == 1

        # Missing geometry
        res_none = strict_adapter.apply(raw, snap, context=PredictionContext(environment=None))
        assert res_none.safety_evaluated is False
        assert res_none.unsupported_reason is not None

        # Invalid geometry (Building-like object with empty walkable_areas)
        invalid_b = SimpleNamespace(width=10.0, height=10.0, walkable_areas=[], walls=[], exits=[])
        res_inv = strict_adapter.apply(raw, snap, context=PredictionContext(environment=invalid_b))
        assert res_inv.safety_evaluated is False
        assert "walkable_areas" in (res_inv.unsupported_reason or "")

        # Unavailable SceneLayoutRaster
        res_unavail = strict_adapter.apply(
            raw, snap, context=PredictionContext(environment=SceneLayoutRaster.unavailable("biwi_eth"))
        )
        assert res_unavail.safety_evaluated is False


class TestPhase5SimulatorAndGUIIntegration:
    def test_simulation_engine_prediction_disabled_and_enabled_no_future_leakage(self) -> None:
        LocalSimulationEngine = _load_local_simulation_engine_cls()
        b = _make_building_with_obstacle()
        peds = [
            PedestrianState(id="p1", position=Point(2.0, 2.0), target_exit_id="exit_east", radius=0.3),
            PedestrianState(id="p2", position=Point(2.0, 6.0), target_exit_id="exit_east", radius=0.3),
        ]

        # 1. Disabled prediction (default)
        eng_off = LocalSimulationEngine(building=b, registry=peds, dt=0.1, observation_interval=0.4)
        eng_off.run_steps(8)
        assert eng_off.prediction_service is None
        assert eng_off.latest_predictions == {}

        # 2. Enabled prediction with ConstantVelocity + Safety Layer
        peds2 = [
            PedestrianState(id="p1", position=Point(2.0, 2.0), target_exit_id="exit_east", radius=0.3),
            PedestrianState(id="p2", position=Point(2.0, 6.0), target_exit_id="exit_east", radius=0.3),
        ]
        cfg = PredictionRuntimeConfig(
            enabled=True,
            model_name="constant_velocity",
            horizon=6,
            prediction_interval=0.4,
            safety_enabled=True,
        )
        eng_on = LocalSimulationEngine(building=b, registry=peds2, dt=0.1, observation_interval=0.4, prediction_config=cfg)
        # At t=0, only 1 observation exists -> INSUFFICIENT_HISTORY
        assert eng_on.latest_predictions["p1"].status == "INSUFFICIENT_HISTORY"

        # Advance 8 steps (2 observation ticks: t=0.4 and t=0.8)
        eng_on.run_steps(8)
        preds = eng_on.latest_predictions
        assert preds["p1"].status == "OK"
        assert preds["p1"].raw_prediction is not None
        assert preds["p1"].safe_prediction is not None
        assert preds["p1"].safety_result is not None
        assert preds["p1"].safety_result.safety_evaluated is True

        # Verify strict historical isolation: all snapshot observations <= current_timestamp
        snap = eng_on.prediction_service.latest_snapshot
        assert snap is not None
        for seq in snap.trajectories.values():
            for o in seq:
                assert o.timestamp <= snap.current_timestamp + 1e-9

        # 3. GUI rendering with prediction overlays on a headless Pygame surface
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame

        pygame.init()
        try:
            surf = pygame.Surface((320, 240))
            viewport = SimpleNamespace(
                world_to_screen_point=lambda pt: (pt[0] * 20.0 + 10.0, pt[1] * 20.0 + 10.0),
                world_to_screen_dim=lambda v: v * 20.0,
            )
            EnvironmentRenderer = _load_local_cls("genevac/visualization/renderer.py", "EnvironmentRenderer")

            renderer = EnvironmentRenderer()
            renderer.draw(surf, b, viewport, engine=eng_on, show_predictions=True, show_stochastic_samples=True)
        finally:
            pygame.quit()

    def test_predictor_exception_missing_geometry_and_stochastic_cpu_fallback(self) -> None:
        LocalSimulationEngine = _load_local_simulation_engine_cls()
        b = _make_building_with_obstacle()
        assert resolve_execution_device("cpu") == "cpu"
        # Graceful fallback when CUDA is unavailable (or valid 'cuda' if available)
        dev = resolve_execution_device("cuda")
        assert dev in ("cpu", "cuda")

        # Failing predictor must NOT crash SimulationEngine
        class _BrokenPredictor:
            def predict(self, *args, **kwargs):
                raise RuntimeError("simulated predictor failure")

        svc = SimulationPredictionService(
            PredictionRuntimeConfig(enabled=True, safety_enabled=True),
            predictor=_BrokenPredictor(),
        )
        peds = [PedestrianState(id="p1", position=Point(2.0, 2.0), target_exit_id="exit_east", radius=0.3)]
        eng = LocalSimulationEngine(building=b, registry=peds, dt=0.1, observation_interval=0.4, prediction_service=svc)
        eng.run_steps(4)
        assert eng.latest_predictions["p1"].status == "FAILED"
        assert "simulated predictor failure" in eng.latest_predictions["p1"].error_message

        # Missing geometry handled gracefully by service
        svc_nogeo = SimulationPredictionService(
            PredictionRuntimeConfig(enabled=True, model_name="constant_velocity", safety_enabled=True)
        )
        eng2 = LocalSimulationEngine(
            building=b,
            registry=[PedestrianState(id="p1", position=Point(2.0, 2.0), target_exit_id="exit_east", radius=0.3)],
            dt=0.1,
            observation_interval=0.4,
        )
        snaps = eng2.run_steps(4)
        svc_nogeo.on_snapshot(eng2.get_snapshot(), building=None)
        recs = svc_nogeo.on_snapshot(snaps[-1], building=None)
        # Second snapshot at same step has 1 or 2 obs; run 4 more steps to guarantee >=2
        snaps2 = eng2.run_steps(4)
        recs = svc_nogeo.on_snapshot(snaps2[-1], building=None)
        assert recs["p1"].status == "OK"
        assert recs["p1"].safety_result is not None
        assert recs["p1"].safety_result.safety_evaluated is False

        # Stochastic MID K-sample + deterministic seed inside SimulationEngine
        mid_cfg = MIDCoreConfig(d_model=16, denoiser_layers=1, denoiser_heads=2, social_heads=2, train_diffusion_steps=10, sampling_steps=4, k_samples=4)
        mid_svc = SimulationPredictionService(
            PredictionRuntimeConfig(enabled=True, horizon=6, k_samples=4, seed=42, safety_enabled=True),
            predictor=MIDPredictor(config=mid_cfg, seed=42),
        )
        eng3 = LocalSimulationEngine(
            building=b,
            registry=[PedestrianState(id="p1", position=Point(2.0, 2.0), target_exit_id="exit_east", radius=0.3)],
            dt=0.1,
            observation_interval=0.4,
            prediction_service=mid_svc,
        )
        eng3.run_steps(4)
        rec = eng3.latest_predictions["p1"]
        assert rec.status == "OK"
        assert rec.stochastic_prediction is not None
        assert rec.stochastic_prediction.sample_count == 4
        assert rec.safety_result is not None and rec.safety_result.safety_evaluated is True

    def test_trajectron_runtime_factory_errors_and_genuine_execution(self) -> None:
        from genevac.prediction.trajectron_adapter import TrajectronUpstreamUnavailableError

        # 1. Explicit error when checkpoint_path or checkpoint_epoch is omitted
        with pytest.raises(ValueError, match="checkpoint_path"):
            SimulationPredictionService(PredictionRuntimeConfig(enabled=True, model_name="trajectron++"))
        with pytest.raises(ValueError, match="checkpoint_epoch"):
            SimulationPredictionService(
                PredictionRuntimeConfig(enabled=True, model_name="trajectron++", checkpoint_path="nonexistent_dir")
            )
        # 2. Explicit error when checkpoint directory/file does not exist (no mocking)
        with pytest.raises((TrajectronUpstreamUnavailableError, FileNotFoundError)):
            SimulationPredictionService(
                PredictionRuntimeConfig(
                    enabled=True,
                    model_name="trajectron++",
                    checkpoint_path="nonexistent_checkpoint_dir_phase5",
                    checkpoint_epoch=5,
                )
            )

        # 3. Genuine runtime integration when upstream repo + checkpoint are present
        upstream_env = os.environ.get("GENEVAC_TRAJECTRON_REPO")
        ckpt_dir = Path("data/processed/real_world/checkpoints/eth_trajectron")
        if upstream_env and (ckpt_dir / "model_registrar-5.pt").is_file():
            LocalSimulationEngine = _load_local_simulation_engine_cls()
            b = _make_building_with_obstacle()
            cfg = PredictionRuntimeConfig(
                enabled=True,
                model_name="trajectron++",
                checkpoint_path=str(ckpt_dir),
                checkpoint_epoch=5,
                upstream_repo_path=upstream_env,
                horizon=12,
                prediction_interval=0.4,
                k_samples=5,
                safety_enabled=True,
                seed=42,
            )
            eng = LocalSimulationEngine(
                building=b,
                registry=[PedestrianState(id="p1", position=Point(2.0, 2.0), target_exit_id="exit_east", radius=0.3)],
                dt=0.1,
                observation_interval=0.4,
                prediction_config=cfg,
            )
            eng.run_steps(4)
            rec = eng.latest_predictions["p1"]
            assert rec.status == "OK"
            assert rec.stochastic_prediction is not None
            assert rec.stochastic_prediction.sample_count == 5
            assert len(rec.raw_prediction.predictions) == 12
            assert rec.safety_result is not None and rec.safety_result.safety_evaluated is True
