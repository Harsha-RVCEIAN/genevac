"""Tests for Phase 2 Pygame Layout Editor: Load and Manipulate Existing Generated Layouts."""

from __future__ import annotations

import os
from pathlib import Path
import pytest

os.environ["SDL_VIDEODRIVER"] = "dummy"
import pygame

from genevac.environment.builder import create_initial_building
from genevac.environment.generation import MultiRoomConfig, MultiRoomGenerator, OpenHallConfig, OpenHallGenerator
from genevac.environment.geometry import Point, Rectangle
from genevac.environment.models import Obstacle
from genevac.environment.serialization import save_building
from genevac.visualization import AppMode, EditorTool
from genevac.visualization.app import SimulationApp


@pytest.fixture(autouse=True)
def init_pygame():
    if not pygame.get_init():
        pygame.init()
    yield


# 1. Loading each of the four layout families
@pytest.mark.parametrize(
    "family,expected_id",
    [
        ("OpenHall", "editor_open_hall"),
        ("Bottleneck", "editor_bottleneck"),
        ("CorridorNetwork", "editor_corridor_network"),
        ("MultiRoom", "editor_multi_room"),
    ],
)
def test_load_all_four_layout_families(family: str, expected_id: str):
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    ok = app.editor.load_generated_family(family, seed=42)
    assert ok is True
    assert app.building.id == expected_id
    assert app.editor.has_unsaved_changes is False
    surface = pygame.Surface((1200, 800))
    app.render(surface)


# 2, 3, 4, 15. JSON loading, corrupt JSON handling, preservation on failure & unsaved confirmation
def test_json_loading_corrupt_handling_and_source_protection(tmp_path: Path):
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)

    # Save a valid OpenHall JSON
    src_bld = OpenHallGenerator().generate(
        OpenHallConfig(building_id="json_src_hall", width=30.0, height=20.0, pillar_rows=1, pillar_cols=1, pillar_jitter=0.0),
        seed=7,
    ).building
    json_path = tmp_path / "valid_hall.json"
    save_building(src_bld, json_path)
    orig_bytes = json_path.read_bytes()

    assert app.editor.load_json_file(json_path) is True
    assert app.building.id == "json_src_hall"

    # Attempt to load corrupt JSON -> fails safely, preserves current working layout
    bad_path = tmp_path / "corrupt.json"
    bad_path.write_text("{not valid json!!!", encoding="utf-8")
    assert app.editor.load_json_file(bad_path) is False
    assert app.building.id == "json_src_hall"
    assert app.editor.status_is_error is True

    # Modify working copy -> original JSON file on disk must remain untouched
    obs_id = app.building.obstacles[0].id
    pt_obs = app.viewport.world_to_screen_point(Point(app.building.obstacles[0].bounds.x + 0.5, app.building.obstacles[0].bounds.y + 0.5))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": (int(pt_obs[0]), int(pt_obs[1]))}))
    assert app.editor.move_selected(app.building, 2.0, 1.0) is True
    assert app.editor.has_unsaved_changes is True
    assert json_path.read_bytes() == orig_bytes

    # Loading another family without confirm=True triggers unsaved-changes guard
    assert app.editor.load_generated_family("MultiRoom", confirm=False) is False
    assert app.building.id == "json_src_hall"
    assert app.editor.confirm_pending_load() is True
    assert app.building.id == "editor_multi_room"


# 5 & 6. Component selection across types + overlapping cycling + highlighting
def test_component_selection_all_types_and_cycling():
    bld = MultiRoomGenerator().generate(MultiRoomConfig(building_id="sel_test", num_rooms=4), seed=42).building
    app = SimulationApp(building=bld, initial_mode=AppMode.EDITOR, width=1200, height=800)

    # Overlapping spawn_region + walkable_area (room) at same click point -> cycles
    sr0 = app.building.spawn_regions[0]
    click_px = app.viewport.world_to_screen_point(Point(sr0.bounds.x + 2.0, sr0.bounds.y + 2.0))
    pos = (int(round(click_px[0])), int(round(click_px[1])))

    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": pos}))
    assert app.editor.selected_entity is not None
    assert app.editor.selected_entity.kind == "spawn_region"

    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": pos}))
    assert app.editor.selected_entity is not None
    assert app.editor.selected_entity.kind == "walkable_area"
    assert app.editor.selected_entity.subkind == "room"

    # Corridor selection
    corr = next(a for a in app.building.walkable_areas if a.area_type == "corridor")
    corr_px = app.viewport.world_to_screen_point(Point(corr.bounds.x + 5.0, corr.bounds.y + 1.5))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": (int(corr_px[0]), int(corr_px[1]))}))
    assert app.editor.selected_entity.kind == "walkable_area"
    assert app.editor.selected_entity.subkind == "corridor"

    # Doorway, Exit, Wall direct selection
    door0 = app.building.doorways[0]
    d_px = app.viewport.world_to_screen_point(door0.segment.midpoint)
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": (int(d_px[0]), int(d_px[1]))}))
    assert app.editor.selected_entity.kind == "doorway"

    ex0 = app.building.exits[0]
    e_px = app.viewport.world_to_screen_point(ex0.segment.midpoint)
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": (int(e_px[0]), int(e_px[1]))}))
    assert app.editor.selected_entity.kind == "exit"

    wall0 = app.building.walls[0]
    w_px = app.viewport.world_to_screen_point(wall0.segment.midpoint)
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": (int(w_px[0]), int(w_px[1]))}))
    assert app.editor.selected_entity.kind == "wall"

    surface = pygame.Surface((1200, 800))
    app.render(surface)


# 7, 8, 9. Component movement, zoom invariance, and snap-to-grid
def test_component_movement_at_zoom_and_with_snap():
    bld = create_initial_building()
    app = SimulationApp(building=bld, initial_mode=AppMode.EDITOR, width=1200, height=800)

    # Select obstacle_room1 (x=4..6, y=4..5.5)
    obs = app.building.obstacles[0]
    orig_x, orig_y = obs.bounds.x, obs.bounds.y

    # Zoom in 1.5x and pan so the obstacle remains inside the canvas before dragging with Move tool
    app.viewport.zoom_at(1.5, app.editor.canvas_rect.center)
    app.viewport.pan_by(120.0, 80.0)
    app.editor.set_tool(EditorTool.MOVE)

    start_px = app.viewport.world_to_screen_point(Point(orig_x + 0.5, orig_y + 0.5))
    end_px = app.viewport.world_to_screen_point(Point(orig_x + 2.8, orig_y + 1.8))
    assert app.editor.is_in_canvas((int(round(start_px[0])), int(round(start_px[1]))))
    assert app.editor.is_in_canvas((int(round(end_px[0])), int(round(end_px[1]))))

    # Drag without snap
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": (int(round(start_px[0])), int(round(start_px[1])))}))
    app.handle_event(pygame.event.Event(pygame.MOUSEMOTION, {"pos": (int(round(end_px[0])), int(round(end_px[1]))), "rel": (0, 0), "buttons": (1, 0, 0)}))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, {"button": 1, "pos": (int(round(end_px[0])), int(round(end_px[1])))}))

    assert obs.bounds.x == pytest.approx(orig_x + 2.3, abs=0.15)
    assert obs.bounds.y == pytest.approx(orig_y + 1.3, abs=0.15)

    # Move with snap-to-grid enabled -> snaps to 1.0m grid
    app.editor.toggle_snap()
    assert app.editor.move_selected(app.building, 0.37, 0.41) is True
    assert obs.bounds.x == pytest.approx(round(obs.bounds.x))
    assert obs.bounds.y == pytest.approx(round(obs.bounds.y))


# 10. Structural/connected components are safely locked
def test_structural_components_locked_against_unsafe_edits():
    bld = create_initial_building()
    app = SimulationApp(building=bld, initial_mode=AppMode.EDITOR)

    for world_pt, expected_kind in [
        (Point(15.0, 6.0), "walkable_area"),
        (bld.doorways[0].segment.midpoint, "doorway"),
        (bld.exits[0].segment.midpoint, "exit"),
        (bld.walls[0].segment.midpoint, "wall"),
    ]:
        px = app.viewport.world_to_screen_point(world_pt)
        app.editor.clear_selection()
        app.editor.select_at_world_point(app.building, world_pt, app.viewport)
        assert app.editor.selected_entity.kind == expected_kind
        assert app.editor.selected_entity.is_manipulable is False
        assert app.editor.move_selected(app.building, 1.0, 1.0) is False
        assert app.editor.rotate_selected(app.building) is False
        assert app.editor.resize_selected(app.building, Rectangle(0, 0, 5, 5)) is False


# 11, 12, 13, 14. Rotation, resizing, invalid dimension rejection, and validation
def test_rotation_resizing_and_validation_rejection():
    bld = create_initial_building()
    app = SimulationApp(building=bld, initial_mode=AppMode.EDITOR, width=1200, height=800)
    obs = app.building.obstacles[0]  # 2.0 x 1.5 m at (4.0, 4.0)
    app.editor.select_at_world_point(app.building, Point(4.5, 4.5), app.viewport)

    # Rotate 90 deg -> swaps 2.0 x 1.5 to 1.5 x 2.0 around center
    assert app.editor.rotate_selected(app.building) is True
    assert obs.bounds.width == pytest.approx(1.5)
    assert obs.bounds.height == pytest.approx(2.0)

    # Resize via SE handle drag
    handles = app.editor._get_resize_handles(obs.bounds, app.viewport)
    se_center = handles["se"].center
    target_px = app.viewport.world_to_screen_point(Point(obs.bounds.right + 1.0, obs.bounds.bottom + 0.5))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": se_center}))
    app.handle_event(pygame.event.Event(pygame.MOUSEMOTION, {"pos": (int(round(target_px[0])), int(round(target_px[1]))), "rel": (0, 0), "buttons": (1, 0, 0)}))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, {"button": 1, "pos": (int(round(target_px[0])), int(round(target_px[1])))}))
    assert obs.bounds.width == pytest.approx(2.5, abs=0.15)
    assert obs.bounds.height == pytest.approx(2.5, abs=0.15)

    # Reject below minimum dimension (< 0.3m)
    prev_bounds = obs.bounds
    assert app.editor.resize_selected(app.building, Rectangle(prev_bounds.x, prev_bounds.y, 0.1, 1.0)) is False
    assert obs.bounds == prev_bounds

    # Reject move that blocks an exit approach buffer (exit_left is at x=0, y=14..16)
    assert app.editor.move_selected(app.building, -obs.bounds.x + 0.1, 14.2 - obs.bounds.y) is False
    assert obs.bounds == prev_bounds

    # Original create_initial_building() remains unmodified
    fresh = create_initial_building()
    assert fresh.obstacles[0].bounds == Rectangle(4.0, 4.0, 2.0, 1.5)
