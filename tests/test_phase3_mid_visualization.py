"""Phase 3 tests: MID prediction visualization, HUD status panel, and non-mutation invariance."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame
import pytest

from genevac.environment.geometry import Point
from genevac.environment.serialization import load_building
from genevac.pedestrian.models import PedestrianState
from genevac.prediction.mid_simulation_bridge import (
    BridgePredictionStatus,
    DEFAULT_MID_CHECKPOINT_PATH,
    MIDBridgeConfig,
    MIDSimulationBridge,
    PedestrianMIDPredictionRecord,
)
from genevac.simulation.engine import SimulationEngine
from genevac.visualization.renderer import EnvironmentRenderer, WorldViewport


REPO_ROOT = Path(__file__).resolve().parents[1]
BUILDING_MAIN_JSON = REPO_ROOT / "pavan-part1-reference" / "maps" / "building_main.json"
ETH_LOSO_CKPT = REPO_ROOT / DEFAULT_MID_CHECKPOINT_PATH


@pytest.fixture(scope="module")
def pygame_runtime():
    pygame.init()
    pygame.font.init()
    yield
    pygame.quit()


def _demo_4_cohort() -> list[PedestrianState]:
    return [
        PedestrianState(id="ped_1", position=Point(8.0, 6.0), target_exit_id="exit_left", current_area_id="room_1", preferred_speed=1.3, radius=0.3),
        PedestrianState(id="ped_2", position=Point(28.0, 6.0), target_exit_id="exit_right", current_area_id="room_2", preferred_speed=1.4, radius=0.3),
        PedestrianState(id="ped_3", position=Point(20.0, 15.0), target_exit_id="exit_left", current_area_id="main_corridor", preferred_speed=1.5, radius=0.3),
        PedestrianState(id="ped_4", position=Point(12.0, 24.0), target_exit_id="exit_bottom", current_area_id="room_3", preferred_speed=1.3, radius=0.3),
    ]


class TestPhase3MIDVisualization:
    def test_world_viewport_preserves_orientation_and_aspect_ratio(self) -> None:
        vp = WorldViewport(world_width=40.0, world_height=30.0, screen_width=1360, screen_height=780, right_panel_width=320)
        p00 = vp.world_to_screen_point((0.0, 0.0))
        p_east = vp.world_to_screen_point((40.0, 0.0))
        p_south = vp.world_to_screen_point((0.0, 30.0))
        # +X goes right, +Y goes down (top-left origin), uniform scale
        assert p_east[0] > p00[0]
        assert p_south[1] > p00[1]
        assert (p_east[0] - p00[0]) / 40.0 == pytest.approx((p_south[1] - p00[1]) / 30.0, rel=1e-6)

    def test_renders_k20_stochastic_samples_mean_history_and_status_panel(self, pygame_runtime) -> None:
        building = load_building(BUILDING_MAIN_JSON)
        bridge = MIDSimulationBridge(
            config=MIDBridgeConfig(enabled=True, checkpoint_path=str(ETH_LOSO_CKPT), device="cpu", seed=42),
            building=building,
        )
        engine = SimulationEngine(
            building=building,
            registry=_demo_4_cohort(),
            dt=0.1,
            observation_interval=0.4,
            prediction_service=bridge,
        )
        engine.run_steps(8)  # t = 0.8s (3 observations -> valid K=20 MID predictions)

        surface = pygame.Surface((1360, 780))
        vp = WorldViewport(world_width=building.width, world_height=building.height, screen_width=1360, screen_height=780, right_panel_width=320)
        renderer = EnvironmentRenderer(draw_labels=True)

        renderer.draw(
            surface,
            building,
            vp,
            engine=engine,
            show_predictions=True,
            show_stochastic_samples=True,
            max_stochastic_samples=20,
            show_status_panel=True,
            selected_pedestrian_id="ped_1",
        )

        summary = renderer.last_render_summary
        assert set(summary["rendered_pedestrian_ids"]) == {"ped_1", "ped_2", "ped_3", "ped_4"}
        assert summary["skipped_non_ok_ids"] == []
        assert summary["observed_histories_drawn"] == 4
        assert summary["mean_trajectories_drawn"] == 4
        assert summary["stochastic_samples_drawn"] == 80  # 4 pedestrians * 20 samples

        panel_info = renderer.draw_prediction_status_panel(
            surface,
            engine.latest_predictions,
            selected_pedestrian_id="ped_1",
            sim_timestamp=engine.clock.timestamp,
            step_index=engine.clock.step_count,
        )
        assert panel_info["total_records"] == 4
        assert panel_info["valid_records"] == 4
        assert panel_info["displayed_records"] == 4
        assert panel_info["mean_latency_ms"] > 0.0

    def test_invalid_and_insufficient_history_predictions_never_rendered_as_valid(self, pygame_runtime) -> None:
        building = load_building(BUILDING_MAIN_JSON)
        surface = pygame.Surface((1200, 720))
        vp = WorldViewport(world_width=building.width, world_height=building.height, screen_width=1200, screen_height=720)
        renderer = EnvironmentRenderer(draw_labels=True)

        bad_records = {
            "ped_insuff": PedestrianMIDPredictionRecord(
                pedestrian_id="ped_insuff",
                step_index=0,
                observation_timestamp=0.0,
                target_exit_id="exit_left",
                status=BridgePredictionStatus.INSUFFICIENT_HISTORY,
                history_length=1,
                prediction_interval_s=0.4,
                horizon=12,
            ),
            "ped_invalid": PedestrianMIDPredictionRecord(
                pedestrian_id="ped_invalid",
                step_index=4,
                observation_timestamp=0.4,
                target_exit_id="bad_exit",
                status=BridgePredictionStatus.INVALID_TARGET_EXIT,
                history_length=2,
                prediction_interval_s=0.4,
                horizon=12,
                error_message="Invalid exit",
            ),
            "ped_failed": PedestrianMIDPredictionRecord(
                pedestrian_id="ped_failed",
                step_index=4,
                observation_timestamp=0.4,
                target_exit_id="exit_left",
                status=BridgePredictionStatus.PREDICTION_FAILED,
                history_length=2,
                prediction_interval_s=0.4,
                horizon=12,
                error_message="Inference error",
            ),
        }

        summary = renderer.draw_predictions(
            surface,
            vp,
            bad_records,
            building=building,
            show_stochastic_samples=True,
            max_stochastic_samples=20,
        )
        assert summary["rendered_pedestrian_ids"] == []
        assert set(summary["skipped_non_ok_ids"]) == {"ped_insuff", "ped_invalid", "ped_failed"}
        assert summary["stochastic_samples_drawn"] == 0
        assert summary["mean_trajectories_drawn"] == 0

    def test_rendering_and_mid_do_not_mutate_simulation_state(self, pygame_runtime) -> None:
        b1 = load_building(BUILDING_MAIN_JSON)
        b2 = load_building(BUILDING_MAIN_JSON)
        b3 = load_building(BUILDING_MAIN_JSON)

        e_plain = SimulationEngine(building=b1, registry=_demo_4_cohort(), dt=0.1, observation_interval=0.4)

        bridge_noviz = MIDSimulationBridge(
            config=MIDBridgeConfig(enabled=True, checkpoint_path=str(ETH_LOSO_CKPT), device="cpu", seed=42),
            building=b2,
        )
        e_mid = SimulationEngine(
            building=b2, registry=_demo_4_cohort(), dt=0.1, observation_interval=0.4, prediction_service=bridge_noviz
        )

        bridge_viz = MIDSimulationBridge(
            config=MIDBridgeConfig(enabled=True, checkpoint_path=str(ETH_LOSO_CKPT), device="cpu", seed=42),
            building=b3,
        )
        e_viz = SimulationEngine(
            building=b3, registry=_demo_4_cohort(), dt=0.1, observation_interval=0.4, prediction_service=bridge_viz
        )

        surface = pygame.Surface((1360, 780))
        vp = WorldViewport(world_width=b3.width, world_height=b3.height, screen_width=1360, screen_height=780, right_panel_width=320)
        renderer = EnvironmentRenderer()

        snaps_plain = [e_plain.latest_snapshot]
        snaps_mid = [e_mid.latest_snapshot]
        snaps_viz = [e_viz.latest_snapshot]

        for _ in range(12):
            s1 = e_plain.step()
            s2 = e_mid.step()
            s3 = e_viz.step()
            if s1 is not None:
                snaps_plain.append(s1)
            if s2 is not None:
                snaps_mid.append(s2)
            if s3 is not None:
                snaps_viz.append(s3)
                renderer.draw(
                    surface,
                    b3,
                    vp,
                    engine=e_viz,
                    show_predictions=True,
                    show_stochastic_samples=True,
                    max_stochastic_samples=20,
                    show_status_panel=True,
                )

        assert [s.to_dict() for s in snaps_plain] == [s.to_dict() for s in snaps_mid] == [s.to_dict() for s in snaps_viz]
        assert e_plain.clock.step_count == e_mid.clock.step_count == e_viz.clock.step_count == 12
        assert e_plain.clock.timestamp == e_mid.clock.timestamp == e_viz.clock.timestamp
        assert len(e_plain.events) == len(e_mid.events) == len(e_viz.events)
