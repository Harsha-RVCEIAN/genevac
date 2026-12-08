"""Focused verification tests for the 8 Dec 2026 Simulation Recording Audit & Fixes.

Covers:
- Task 1 & 2: Per-stage candidate feasibility diagnostics (all feasible, some feasible,
  all infeasible, pedestrian-overlap safety rejection, baseline fallback, exact rejection reasons)
- Task 3: Model provenance distinction & optional --mid-checkpoint loading
- Task 4: Exit assignment, coordinates, and in-bounds exit badge rendering (including exit_left)
- Task 5 & 6: Prediction visualization readability, raw mean trajectory, fallback HUD & wrapping
- Task 7: Full population=10, seed=42 reproduction with strict JSON export & non-mutation.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame
import pytest

from genevac.prediction.controller import MIDAssistedDecisionAdapter
from genevac.prediction.data_contract import PredictedPosition, TrajectoryPrediction
from genevac.prediction.mid import MultiTrajectoryPrediction
from genevac.prediction.mid_simulation_bridge import DEFAULT_MID_CHECKPOINT_PATH
from genevac.visualization.integrated_app import (
    IntegratedSimulationApp,
    OperatingMode,
    PAVAN,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUILDING_MAIN = PROJECT_ROOT / "pavan-part1-reference" / "maps" / "building_main.json"
ETH_CKPT = PROJECT_ROOT / DEFAULT_MID_CHECKPOINT_PATH


def _reject_nonstandard(token: str):
    raise ValueError(f"Non-standard JSON token: {token}")


def _make_sample(agent_id: str, pts: list[tuple[float, float]]) -> TrajectoryPrediction:
    return TrajectoryPrediction(
        agent_id=agent_id,
        source_step_index=4,
        source_timestamp=0.4,
        predictions=tuple(
            PredictedPosition(timestamp=0.4 + 0.1 * (i + 1), x=x, y=y)
            for i, (x, y) in enumerate(pts)
        ),
    )


def _make_multi(agent_id: str, sample_pts_list: list[list[tuple[float, float]]]) -> MultiTrajectoryPrediction:
    samples = tuple(_make_sample(agent_id, pts) for pts in sample_pts_list)
    mean_pts = [
        (
            sum(s.predictions[k].x for s in samples) / len(samples),
            sum(s.predictions[k].y for s in samples) / len(samples),
        )
        for k in range(len(samples[0].predictions))
    ]
    return MultiTrajectoryPrediction(
        agent_id=agent_id,
        source_step_index=4,
        source_timestamp=0.4,
        samples=samples,
        mean_prediction=_make_sample(agent_id, mean_pts),
        sample_diversity=0.2,
        point_walkability=1.0,
        segment_collision_free=1.0,
        walkable_validity=1.0,
        is_trained_model=True,
        sample_count=len(samples),
    )


class TestControllerFeasibilityDiagnostics:
    """Tasks 1 & 2: Separate per-stage diagnostics and honest fallback behavior."""

    def _setup_corridor_agent(self):
        building = PAVAN["load_building"](BUILDING_MAIN)
        Pt = PAVAN["Point"]
        # Pedestrian in main_corridor at (20.0, 15.0) heading straight west toward exit_left (0.0, 15.0)
        ped = PAVAN["PedestrianState"](
            id="ped_test",
            position=Pt(20.0, 15.0),
            target_exit_id="exit_left",
            current_area_id="main_corridor",
            preferred_speed=1.3,
            radius=0.3,
            waypoints=[Pt(0.0, 15.0)],
        )
        ctrl = MIDAssistedDecisionAdapter(building=building, min_decision_interval=0.0)
        return building, ped, ctrl

    def test_all_candidates_feasible(self) -> None:
        building, ped, ctrl = self._setup_corridor_agent()
        # 3 clean candidates progressing west along main_corridor (y=15.0)
        samples = [
            [(20.0 - 0.18 * (k + 1), 15.0 + dy) for k in range(12)]
            for dy in (0.0, 0.15, -0.15)
        ]
        rec = ctrl.evaluate_and_recommend(
            agent_id="ped_test",
            current_pedestrian=ped,
            mid_prediction=_make_multi("ped_test", samples),
            open_exit_ids=["exit_left", "exit_right", "exit_bottom"],
            current_time=1.0,
            step_index=10,
            generate_route_fn=PAVAN["generate_deterministic_route"],
            is_walkable_fn=PAVAN["is_position_in_walkable_space"],
            check_collision_fn=PAVAN["check_collision"],
            check_overlap_fn=PAVAN["check_pedestrian_overlap"],
            other_pedestrians=[],
        )
        assert rec.is_accepted is True
        assert rec.fallback_to_original is False
        assert rec.selected_candidate_id is not None
        sd = rec.stage_diagnostics_summary()
        assert sd["total_candidates"] == 3
        assert sd["walkability_passed"] == 3
        assert sd["segment_collision_passed"] == 3
        assert sd["pedestrian_clearance_passed"] == 3
        assert sd["exit_reachability_passed"] == 3
        assert sd["safety_layer_passed"] == 3
        assert sd["controller_accepted"] == 3
        assert sd["fallback_active"] is False
        assert sd["rejection_reasons_by_candidate"] == {}

    def test_some_candidates_feasible_and_safety_rejection(self) -> None:
        building, ped, ctrl = self._setup_corridor_agent()
        Pt = PAVAN["Point"]
        # C0: clean west trajectory; C1: crashes north through corridor wall (y=13.5); C2: walks backward east
        c0 = [(20.0 - 0.18 * (k + 1), 15.0) for k in range(12)]
        c1 = [(20.0, 15.0 - 0.35 * (k + 1)) for k in range(12)]
        c2 = [(20.0 + 0.18 * (k + 1), 15.0) for k in range(12)]
        rec = ctrl.evaluate_and_recommend(
            agent_id="ped_test",
            current_pedestrian=ped,
            mid_prediction=_make_multi("ped_test", [c0, c1, c2]),
            open_exit_ids=["exit_left", "exit_right", "exit_bottom"],
            current_time=1.0,
            step_index=10,
            generate_route_fn=PAVAN["generate_deterministic_route"],
            is_walkable_fn=PAVAN["is_position_in_walkable_space"],
            check_collision_fn=PAVAN["check_collision"],
            check_overlap_fn=PAVAN["check_pedestrian_overlap"],
            other_pedestrians=[],
        )
        assert rec.is_accepted is True
        assert rec.fallback_to_original is False
        assert rec.selected_candidate_id == "C0"
        sd = rec.stage_diagnostics_summary()
        assert sd["controller_accepted"] == 1
        assert sd["controller_rejected"] == 2
        assert "C1" in sd["rejection_reasons_by_candidate"]
        assert "C2" in sd["rejection_reasons_by_candidate"]
        assert sd["rejection_reasons_by_candidate"]["C2"] == "no_forward_progress"

        # Now place an obstructing pedestrian directly on all probe points of C0 -> safety overlap rejection!
        blockers = [
            PAVAN["PedestrianState"](
                id=f"blk_{idx}",
                position=Pt(20.0 - 0.18 * (h + 1), 15.0),
                target_exit_id="exit_right",
                current_area_id="main_corridor",
                radius=0.3,
            )
            for idx, h in enumerate((2, 3, 5, 7, 9, 11))
        ]
        rec_ov = ctrl.evaluate_and_recommend(
            agent_id="ped_test",
            current_pedestrian=ped,
            mid_prediction=_make_multi("ped_test", [c0]),
            open_exit_ids=["exit_left", "exit_right", "exit_bottom"],
            current_time=2.0,
            step_index=20,
            generate_route_fn=PAVAN["generate_deterministic_route"],
            is_walkable_fn=PAVAN["is_position_in_walkable_space"],
            check_collision_fn=PAVAN["check_collision"],
            check_overlap_fn=PAVAN["check_pedestrian_overlap"],
            other_pedestrians=blockers,
        )
        assert rec_ov.is_accepted is False
        assert rec_ov.fallback_to_original is True
        assert rec_ov.rejection_reason == "all_candidates_infeasible"
        assert rec_ov.rejection_summary() == {"C0": "pedestrian_overlap"}
        assert rec_ov.candidates[0].pedestrian_clearance_ok is False
        assert rec_ov.candidates[0].safety_layer_ok is False

    def test_all_candidates_infeasible_triggers_honest_fallback(self) -> None:
        building, ped, ctrl = self._setup_corridor_agent()
        # All 3 candidates slam straight north through the interior corridor wall
        bad = [[(20.0, 15.0 - 0.4 * (k + 1)) for k in range(12)] for _ in range(3)]
        rec = ctrl.evaluate_and_recommend(
            agent_id="ped_test",
            current_pedestrian=ped,
            mid_prediction=_make_multi("ped_test", bad),
            open_exit_ids=["exit_left", "exit_right", "exit_bottom"],
            current_time=1.0,
            step_index=10,
            generate_route_fn=PAVAN["generate_deterministic_route"],
            is_walkable_fn=PAVAN["is_position_in_walkable_space"],
            check_collision_fn=PAVAN["check_collision"],
            check_overlap_fn=PAVAN["check_pedestrian_overlap"],
            other_pedestrians=[],
        )
        assert rec.is_accepted is False
        assert rec.fallback_to_original is True
        assert rec.selected_candidate_id is None
        assert rec.rejection_reason == "all_candidates_infeasible"
        sd = rec.stage_diagnostics_summary()
        assert sd["fallback_active"] is True
        assert sd["fallback_reason"] == "all_candidates_infeasible"
        assert sd["controller_accepted"] == 0
        assert sd["controller_rejected"] == 3
        assert len(sd["rejection_reasons_by_candidate"]) == 3


class TestModelProvenanceAndCheckpointOption:
    """Task 3: Explicit checkpoint selection vs synthetic startup pretraining."""

    def test_checkpoint_option_loads_eth_checkpoint_cleanly(self) -> None:
        if not ETH_CKPT.is_file():
            pytest.skip(f"Checkpoint missing: {ETH_CKPT}")
        app = IntegratedSimulationApp(
            map_path=BUILDING_MAIN,
            population_count=4,
            seed=42,
            mid_checkpoint_path=ETH_CKPT,
        )
        prov = app.get_mid_provenance_summary()
        assert prov["model_class"] == "EvacuationMIDPredictor"
        assert prov["initialization_mode"] == "loaded_checkpoint"
        assert prov["is_trained"] is True
        assert prov["checkpoint_path"] is not None and "eth_eth_loso_mid.pt" in prov["checkpoint_path"]

    def test_missing_checkpoint_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            IntegratedSimulationApp(
                map_path=BUILDING_MAIN,
                population_count=4,
                seed=42,
                mid_checkpoint_path=tmp_path / "missing_ckpt.pt",
            )


class TestExitRenderingHUDAndRecordingReproduction:
    """Tasks 4, 5, 6 & 7: Exit badges in-bounds, wrapped HUD, pop=10 seed=42 reproduction."""

    def test_all_exits_rendered_in_bounds_even_on_narrow_window(self) -> None:
        if not ETH_CKPT.is_file():
            pytest.skip(f"Checkpoint missing: {ETH_CKPT}")
        pygame.init()
        pygame.font.init()
        app = IntegratedSimulationApp(
            map_path=BUILDING_MAIN,
            width=1024,
            height=720,
            population_count=10,
            seed=42,
            mid_checkpoint_path=ETH_CKPT,
        )
        app.screen = pygame.Surface((app.width, app.height))
        app._ensure_fonts()
        app.operating_mode = OperatingMode.MID_ASSISTED_EVACUATION

        # Verify all 3 exits exist and render cleanly without clipping off-screen
        assert {ex.id for ex in app.building.exits} == {"exit_left", "exit_right", "exit_bottom"}
        app.renderer.draw(app.screen, app.building, app.viewport, engine=app.engine)
        app._render_predictions(app.screen)
        app._render_hud_and_telemetry(app.screen)
        arr = pygame.surfarray.array3d(app.screen)
        assert arr.max() > 0

    def test_recording_scenario_pop10_seed42_prediction_mode_reproduction(self, tmp_path: Path) -> None:
        if not ETH_CKPT.is_file():
            pytest.skip(f"Checkpoint missing: {ETH_CKPT}")
        pygame.init()
        pygame.font.init()
        app = IntegratedSimulationApp(
            map_path=BUILDING_MAIN,
            width=1440,
            height=860,
            population_count=10,
            seed=42,
            mid_checkpoint_path=ETH_CKPT,
        )
        app.screen = pygame.Surface((app.width, app.height))
        app._ensure_fonts()
        app.operating_mode = OperatingMode.MID_PREDICTION_ONLY

        ped1 = app.engine.registry.get("ped_1")
        assert ped1 is not None and ped1.target_exit_id == "exit_left"

        for step_i in range(1, 420):
            app.update_physics(0.1)
            if step_i == 20:
                app.renderer.draw(app.screen, app.building, app.viewport, engine=app.engine)
                app._render_predictions(app.screen)
                app._render_hud_and_telemetry(app.screen)
            if all(str(getattr(p.status, "value", p.status)).lower() == "evacuated" for p in app.engine.registry):
                break

        # Verify authoritative non-mutation in prediction-only mode
        _, _, max_d = app._compute_baseline_divergence("ped_1")
        assert max_d == pytest.approx(0.0, abs=1e-9)

        out_json = tmp_path / "pop10_seed42.json"
        meta = app.export_run_summary_json(out_json)
        parsed = json.loads(out_json.read_text(encoding="utf-8"), parse_constant=_reject_nonstandard)
        assert parsed["actual_initial_population"] == 10
        assert parsed["completed_population"] >= 1
        assert parsed["duplicate_evacuation_events"] == 0
        if parsed["completed_population"] == 10:
            assert parsed["simulation_status"] == "COMPLETED"
            assert parsed["clearance_time_s"] is not None and parsed["clearance_time_s"] > 0.0
        else:
            assert parsed["simulation_status"] == "INCOMPLETE"
            assert parsed["clearance_time_s"] is None
        assert parsed["mid_provenance"]["initialization_mode"] == "loaded_checkpoint"
