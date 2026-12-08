"""Final Task — Module A -> Module B Application Handoff Verification Tests.

Tests the actual IntegratedSimulationApp end-to-end across:
- Building schema v1.0 contract & round-trip serialization
- Scenarios A/B (building_main, N=4 & N=8) and C/D (two_room_dual_exit, N=4 & N=8)
- Population validation, infeasible placement, missing/invalid layouts, reset & determinism
- Prediction fault isolation, authoritative non-mutation, heatmaps, headless rendering,
  strict standard JSON metadata export, and MID initialization provenance distinction.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame
import pytest

from genevac.environment.geometry import LineSegment, Point, Rectangle, WallAlignment
from genevac.environment.models import Building, Doorway, Exit, Obstacle, WalkableArea, Wall, WallType
from genevac.environment.serialization import building_from_dict, building_to_dict, load_building, save_building
from genevac.prediction.mid import EvacuationMIDConfig, EvacuationMIDPredictor
from genevac.prediction.mid_simulation_bridge import DEFAULT_MID_CHECKPOINT_PATH
from genevac.visualization.integrated_app import (
    IntegratedSimulationApp,
    OperatingMode,
    PAVAN,
    PredictionStatus,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUILDING_MAIN = PROJECT_ROOT / "pavan-part1-reference" / "maps" / "building_main.json"
ETH_CKPT = PROJECT_ROOT / DEFAULT_MID_CHECKPOINT_PATH


def _reject_nonstandard_json(token: str):
    raise ValueError(f"Non-standard JSON token emitted: {token}")


def _build_two_room_dual_exit() -> Building:
    w, h, t = 24.0, 14.0, 0.2
    return Building(
        id="two_room_dual_exit",
        width=w,
        height=h,
        walkable_areas=[
            WalkableArea(id="west_hall", bounds=Rectangle(0.0, 0.0, 12.0, 14.0), connected_area_ids=["east_hall"], area_type="room"),
            WalkableArea(id="east_hall", bounds=Rectangle(12.0, 0.0, 12.0, 14.0), connected_area_ids=["west_hall"], area_type="room"),
        ],
        doorways=[
            Doorway(
                id="center_door",
                connected_area_ids=("west_hall", "east_hall"),
                segment=LineSegment(Point(12.0, 6.0), Point(12.0, 8.0)),
                width=2.0,
            )
        ],
        exits=[
            Exit(id="exit_west", segment=LineSegment(Point(0.0, 6.0), Point(0.0, 8.0)), width=2.0, boundary="left", connected_area_id="west_hall", is_open=True),
            Exit(id="exit_east", segment=LineSegment(Point(24.0, 6.0), Point(24.0, 8.0)), width=2.0, boundary="right", connected_area_id="east_hall", is_open=True),
        ],
        walls=[
            Wall(id="w_top", start=Point(0.0, 0.0), end=Point(24.0, 0.0), thickness=t, wall_type=WallType.EXTERIOR, alignment=WallAlignment.POSITIVE),
            Wall(id="w_bot", start=Point(0.0, 14.0), end=Point(24.0, 14.0), thickness=t, wall_type=WallType.EXTERIOR, alignment=WallAlignment.NEGATIVE),
            Wall(id="w_left_top", start=Point(0.0, 0.0), end=Point(0.0, 6.0), thickness=t, wall_type=WallType.EXTERIOR, alignment=WallAlignment.POSITIVE),
            Wall(id="w_left_bot", start=Point(0.0, 8.0), end=Point(0.0, 14.0), thickness=t, wall_type=WallType.EXTERIOR, alignment=WallAlignment.POSITIVE),
            Wall(id="w_right_top", start=Point(24.0, 0.0), end=Point(24.0, 6.0), thickness=t, wall_type=WallType.EXTERIOR, alignment=WallAlignment.NEGATIVE),
            Wall(id="w_right_bot", start=Point(24.0, 8.0), end=Point(24.0, 14.0), thickness=t, wall_type=WallType.EXTERIOR, alignment=WallAlignment.NEGATIVE),
            Wall(id="w_mid_top", start=Point(12.0, 0.0), end=Point(12.0, 6.0), thickness=t, wall_type=WallType.INTERIOR, alignment=WallAlignment.CENTER),
            Wall(id="w_mid_bot", start=Point(12.0, 8.0), end=Point(12.0, 14.0), thickness=t, wall_type=WallType.INTERIOR, alignment=WallAlignment.CENTER),
        ],
        obstacles=[
            Obstacle(id="obs_desk_w", bounds=Rectangle(4.5, 2.0, 2.0, 2.0)),
            Obstacle(id="obs_desk_e", bounds=Rectangle(17.5, 10.0, 2.0, 2.0)),
        ],
    )


def _build_tiny_room() -> Building:
    w, h, t = 4.0, 4.0, 0.2
    return Building(
        id="tiny_room_capacity_test",
        width=w,
        height=h,
        walkable_areas=[
            WalkableArea(id="tiny_area", bounds=Rectangle(0.0, 0.0, 4.0, 4.0), connected_area_ids=[], area_type="room"),
        ],
        doorways=[],
        exits=[
            Exit(id="exit_east", segment=LineSegment(Point(4.0, 1.0), Point(4.0, 3.0)), width=2.0, boundary="right", connected_area_id="tiny_area", is_open=True),
        ],
        walls=[
            Wall(id="wt", start=Point(0.0, 0.0), end=Point(4.0, 0.0), thickness=t, wall_type=WallType.EXTERIOR, alignment=WallAlignment.POSITIVE),
            Wall(id="wb", start=Point(0.0, 4.0), end=Point(4.0, 4.0), thickness=t, wall_type=WallType.EXTERIOR, alignment=WallAlignment.NEGATIVE),
            Wall(id="wl", start=Point(0.0, 0.0), end=Point(0.0, 4.0), thickness=t, wall_type=WallType.EXTERIOR, alignment=WallAlignment.POSITIVE),
            Wall(id="wr1", start=Point(4.0, 0.0), end=Point(4.0, 1.0), thickness=t, wall_type=WallType.EXTERIOR, alignment=WallAlignment.NEGATIVE),
            Wall(id="wr2", start=Point(4.0, 3.0), end=Point(4.0, 4.0), thickness=t, wall_type=WallType.EXTERIOR, alignment=WallAlignment.NEGATIVE),
        ],
        obstacles=[],
    )


@pytest.fixture(scope="module")
def loaded_mid_ckpt() -> EvacuationMIDPredictor:
    if not ETH_CKPT.is_file():
        pytest.skip(f"Checkpoint not found: {ETH_CKPT}")
    return EvacuationMIDPredictor.load_checkpoint(ETH_CKPT, device="cpu")


@pytest.fixture(scope="module")
def two_room_json(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("layouts") / "two_room_dual_exit.json"
    save_building(_build_two_room_dual_exit(), p)
    return p


class TestBuildingSchemaContract:
    def test_building_main_schema_v1_and_roundtrip(self, tmp_path: Path) -> None:
        raw = json.loads(BUILDING_MAIN.read_text(encoding="utf-8"), parse_constant=_reject_nonstandard_json)
        assert raw["schema_version"] == "1.0"
        assert raw["id"] == "building_main"
        assert raw["width"] == 40.0 and raw["height"] == 30.0
        assert len(raw["walkable_areas"]) == 5
        assert len(raw["walls"]) == 17
        assert len(raw["doorways"]) == 4
        assert len(raw["exits"]) == 3
        assert len(raw["obstacles"]) == 4

        b = load_building(BUILDING_MAIN)
        out = tmp_path / "rt_main.json"
        save_building(b, out)
        b2 = load_building(out)
        assert building_to_dict(b) == building_to_dict(b2)

    def test_two_room_dual_exit_roundtrip(self, two_room_json: Path) -> None:
        raw = json.loads(two_room_json.read_text(encoding="utf-8"), parse_constant=_reject_nonstandard_json)
        assert raw["schema_version"] == "1.0"
        b = load_building(two_room_json)
        assert b.id == "two_room_dual_exit"
        assert b.width == 24.0 and b.height == 14.0
        assert len(b.walkable_areas) == 2
        assert len(b.exits) == 2 and all(ex.is_open for ex in b.exits)
        assert building_to_dict(building_from_dict(raw)) == raw


class TestApplicationHandoffScenarios:
    @pytest.mark.parametrize(
        "scenario_name,layout_key,pop,max_steps,expect_complete",
        [
            ("A_building_main_N4", "main", 4, 420, True),
            ("B_building_main_N8_incomplete_window", "main", 8, 30, False),
            ("C_two_room_N4", "two_room", 4, 220, True),
            ("D_two_room_N8", "two_room", 8, 220, True),
        ],
    )
    def test_e2e_integrated_app_scenarios(
        self,
        scenario_name: str,
        layout_key: str,
        pop: int,
        max_steps: int,
        expect_complete: bool,
        loaded_mid_ckpt: EvacuationMIDPredictor,
        two_room_json: Path,
        tmp_path: Path,
    ) -> None:
        pygame.init()
        pygame.font.init()
        map_path = BUILDING_MAIN if layout_key == "main" else two_room_json

        app = IntegratedSimulationApp(
            map_path=map_path,
            width=1280,
            height=760,
            fps=30,
            mid_predictor=loaded_mid_ckpt,
            population_count=pop,
            seed=42,
        )
        app.screen = pygame.Surface((app.width, app.height))
        app._ensure_fonts()
        app.operating_mode = OperatingMode.MID_PREDICTION_ONLY
        app.show_heatmap = True

        # 1. Exact requested population, unique IDs, valid initial placement
        peds = list(app.engine.registry)
        assert len(peds) == pop
        assert len({p.id for p in peds}) == pop
        for i, p in enumerate(peds):
            ex = app.building.get_exit(p.target_exit_id)
            assert ex is not None and ex.is_open
            assert PAVAN["is_position_in_walkable_space"](p.position, p.radius, app.building, target_exit=ex)
            for q in peds[i + 1 :]:
                assert not PAVAN["check_pedestrian_overlap"](p.position, p.radius, q.position, q.radius)

        initial_positions = {p.id: (float(p.position.x), float(p.position.y)) for p in peds}

        # 2. Step simulation, generate predictions, render headless frame & heatmap
        rendered_once = False
        pred_generated = False
        for step_i in range(1, max_steps + 1):
            app.update_physics(0.1)
            if step_i == 16:
                app.renderer.draw(app.screen, app.building, app.viewport, engine=app.engine)
                app._render_spatial_heatmap(app.screen)
                app.renderer._draw_pedestrians(app.screen, app.engine.registry, app.viewport)
                app._render_predictions(app.screen)
                app._render_hud_and_telemetry(app.screen)
                arr = pygame.surfarray.array3d(app.screen)
                assert arr.max() > 0
                rendered_once = True
                if app.mid_status == PredictionStatus.ACTIVE and app.cv_status == PredictionStatus.ACTIVE:
                    pred_generated = True
            if all(str(getattr(p.status, "value", p.status)).lower() == "evacuated" for p in app.engine.registry):
                break

        assert rendered_once
        assert pred_generated
        assert app.engine.clock.step_count > 0

        # Verify movement occurred
        moved = any(
            math.hypot(float(p.position.x) - initial_positions[p.id][0], float(p.position.y) - initial_positions[p.id][1]) > 0.1
            for p in app.engine.registry
        )
        assert moved

        # Verify prediction/safety did NOT mutate authoritative simulation state vs baseline ref
        sel_d, mean_d, max_d = app._compute_baseline_divergence(app.selected_agent_id)
        assert max_d == pytest.approx(0.0, abs=1e-9)

        # Verify trajectory history accumulated & heatmap works
        assert len(app.actual_traversed_paths) == pop
        all_pts = [(x, y) for seq in app.actual_traversed_paths.values() for (_, _, x, y) in seq]
        hm = app.heatmap_engine.aggregate_positions(all_pts, run_id=scenario_name)
        assert hm.accepted_agents > 0 and hm.rejected_agents == 0

        # Verify strict JSON metadata export & completed vs incomplete classification
        out_json = tmp_path / f"{scenario_name}.json"
        meta = app.export_run_summary_json(out_json)
        parsed = json.loads(out_json.read_text(encoding="utf-8"), parse_constant=_reject_nonstandard_json)

        assert parsed["layout_id"] == app.building.id
        assert parsed["seed"] == 42
        assert parsed["requested_population"] == pop
        assert parsed["actual_initial_population"] == pop
        assert parsed["duplicate_evacuation_events"] == 0
        assert parsed["mid_provenance"]["initialization_mode"] == "loaded_checkpoint_injected"
        assert parsed["mid_provenance"]["caller_injected"] is True

        if expect_complete:
            assert parsed["simulation_status"] == "COMPLETED"
            assert parsed["completed_population"] == pop
            assert isinstance(parsed["clearance_time_s"], float) and parsed["clearance_time_s"] > 0.0
            assert len(parsed["evacuation_timestamps"]) == pop
        else:
            assert parsed["simulation_status"] == "INCOMPLETE"
            assert parsed["completed_population"] < pop
            assert parsed["clearance_time_s"] is None


class TestHandoffEdgeCasesAndProvenance:
    def test_invalid_and_missing_layouts_rejected(self, tmp_path: Path, loaded_mid_ckpt: EvacuationMIDPredictor) -> None:
        with pytest.raises(FileNotFoundError):
            IntegratedSimulationApp(map_path=tmp_path / "does_not_exist.json", mid_predictor=loaded_mid_ckpt)

        bad_json = tmp_path / "invalid_building.json"
        bad_json.write_text(json.dumps({"id": "broken", "width": -5.0}), encoding="utf-8")
        with pytest.raises(ValueError):
            IntegratedSimulationApp(map_path=bad_json, mid_predictor=loaded_mid_ckpt)

    @pytest.mark.parametrize("bad_pop", [0, -1, -10, True, False, 3.5])
    def test_invalid_population_rejected(self, bad_pop, loaded_mid_ckpt: EvacuationMIDPredictor) -> None:
        with pytest.raises(ValueError):
            IntegratedSimulationApp(map_path=BUILDING_MAIN, mid_predictor=loaded_mid_ckpt, population_count=bad_pop)

    def test_infeasible_population_raises_without_silent_drop(self, tmp_path: Path, loaded_mid_ckpt: EvacuationMIDPredictor) -> None:
        tiny_path = tmp_path / "tiny.json"
        save_building(_build_tiny_room(), tiny_path)
        with pytest.raises(ValueError, match="Unable to safely place requested population_count"):
            IntegratedSimulationApp(map_path=tiny_path, mid_predictor=loaded_mid_ckpt, population_count=80, seed=42)

    def test_default_behavior_preserved_when_population_omitted(self, loaded_mid_ckpt: EvacuationMIDPredictor) -> None:
        app = IntegratedSimulationApp(map_path=BUILDING_MAIN, mid_predictor=loaded_mid_ckpt)
        assert app.requested_population_count is None
        assert len(list(app.engine.registry)) == 8
        assert app.get_run_metadata()["actual_initial_population"] == 8

    def test_reset_and_repeated_determinism(self, two_room_json: Path, loaded_mid_ckpt: EvacuationMIDPredictor) -> None:
        app1 = IntegratedSimulationApp(map_path=two_room_json, mid_predictor=loaded_mid_ckpt, population_count=6, seed=77)
        app2 = IntegratedSimulationApp(map_path=two_room_json, mid_predictor=loaded_mid_ckpt, population_count=6, seed=77)

        init1 = [(p.id, float(p.position.x), float(p.position.y), p.target_exit_id) for p in app1.engine.registry]
        init2 = [(p.id, float(p.position.x), float(p.position.y), p.target_exit_id) for p in app2.engine.registry]
        assert init1 == init2

        for _ in range(15):
            app1.update_physics(0.1)
            app2.update_physics(0.1)
        pos1 = [(p.id, float(p.position.x), float(p.position.y)) for p in app1.engine.registry]
        pos2 = [(p.id, float(p.position.x), float(p.position.y)) for p in app2.engine.registry]
        assert pos1 == pos2

        app1.reset_simulation()
        assert app1.engine.clock.step_count == 0
        reset1 = [(p.id, float(p.position.x), float(p.position.y), p.target_exit_id) for p in app1.engine.registry]
        assert reset1 == init1

    def test_prediction_failure_isolated_without_crashing_sim(self, loaded_mid_ckpt: EvacuationMIDPredictor) -> None:
        pygame.init()
        pygame.font.init()

        class _ExplodingMID:
            is_trained = True
            training_provenance = {"is_trained": True, "training_source": "fault_injection_mock", "training_sample_count": 0, "training_epochs_completed": 0}
            def predict_samples(self, *args, **kwargs):
                raise RuntimeError("Injected MID failure")

        app = IntegratedSimulationApp(
            map_path=BUILDING_MAIN,
            width=1280,
            height=760,
            mid_predictor=_ExplodingMID(),  # type: ignore[arg-type]
            population_count=4,
            seed=42,
        )
        app.screen = pygame.Surface((app.width, app.height))
        app._ensure_fonts()
        app.operating_mode = OperatingMode.MID_PREDICTION_ONLY

        for _ in range(12):
            app.update_physics(0.1)
        app._render_predictions(app.screen)

        assert app.engine.clock.step_count == 12
        assert app.mid_status == PredictionStatus.ERROR
        assert app.latest_prediction_error is not None and "Injected MID failure" in app.latest_prediction_error
        _, _, max_d = app._compute_baseline_divergence(app.selected_agent_id)
        assert max_d == pytest.approx(0.0, abs=1e-9)

    def test_mid_provenance_distinction(self) -> None:
        untrained = EvacuationMIDPredictor(config=EvacuationMIDConfig(horizon=12, k_samples=4))
        app_untrained = IntegratedSimulationApp(map_path=BUILDING_MAIN, mid_predictor=untrained, population_count=4, seed=42)
        p_u = app_untrained.get_mid_provenance_summary()
        assert p_u["initialization_mode"] == "untrained_injected"
        assert p_u["is_trained"] is False
        assert app_untrained.mid_status == PredictionStatus.UNTRAINED
