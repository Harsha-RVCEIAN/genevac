"""Tests for Phase 7 Pygame Layout Editor: Save and Load Custom Layouts."""

from __future__ import annotations

import json
import os
import pytest

os.environ["SDL_VIDEODRIVER"] = "dummy"
import pygame

from genevac.environment.geometry import LineSegment, Point, Rectangle
from genevac.environment.models import SpawnRegion
from genevac.visualization import AppMode
from genevac.visualization.app import SimulationApp


@pytest.fixture(autouse=True)
def init_pygame():
    if not pygame.get_init():
        pygame.init()
    yield


def test_save_and_reload_complete_custom_layout_with_staged_groups(tmp_path):
    """Verify full round-trip Save/Load of rooms, corridors, doorways, exits,
    obstacles, spawn regions, manual + auto walls, metadata, and staged groups."""
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(60.0, 45.0) is True

    r1 = app.editor.add_room(app.building, Rectangle(0.0, 8.0, 8.0, 6.0))
    c1 = app.editor.add_corridor(app.building, Rectangle(8.0, 9.5, 6.0, 3.0), is_horizontal=True)
    assert r1 is not None and c1 is not None
    obs = app.editor.add_obstacle(app.building, Rectangle(2.0, 9.0, 1.5, 1.5))
    assert obs is not None
    sr = SpawnRegion(id="spawn_1", bounds=Rectangle(4.0, 9.0, 2.5, 2.5), walkable_area_id=r1.id)
    app.building.spawn_regions.append(sr)
    door = app.editor.add_doorway(app.building, Point(8.0, 11.0), width=1.4)
    assert door is not None
    ex = app.editor.add_exit(app.building, Point(0.0, 11.0), width=2.0)
    assert ex is not None
    manual_w = app.editor.add_wall(app.building, LineSegment(Point(1.0, 13.0), Point(5.0, 13.0)))
    assert manual_w is not None

    # Stage a MultiRoom group (disconnected)
    assert app.editor.start_palette_drag("layout:MultiRoom", app.building, Point(30.0, 15.0)) is True
    assert app.editor.commit_compose(app.building) is True
    assert len(app.editor.staged_groups) == 1

    save_path = tmp_path / "custom_phase7.json"
    assert app.editor.save_layout_as(app.building, save_path) is True
    assert save_path.is_file()
    assert app.editor.has_unsaved_changes is False
    assert app.editor.current_file_path == save_path

    orig_area_count = len(app.building.walkable_areas)
    orig_wall_count = len(app.building.walls)
    orig_auto_count = sum(1 for w in app.building.walls if w.id.startswith("wall_auto_"))
    orig_door_count = len(app.building.doorways)
    orig_exit_count = len(app.building.exits)
    orig_obs_count = len(app.building.obstacles)
    orig_sr_count = len(app.building.spawn_regions)

    # Load into a fresh SimulationApp
    app2 = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app2.editor.load_custom_layout(save_path) is True
    assert len(app2.building.walkable_areas) == orig_area_count
    assert len(app2.building.walls) == orig_wall_count
    assert len(app2.building.doorways) == orig_door_count
    assert len(app2.building.exits) == orig_exit_count
    assert len(app2.building.obstacles) == orig_obs_count
    assert len(app2.building.spawn_regions) == orig_sr_count
    assert len(app2.editor.staged_groups) == 1
    assert app2.editor.current_file_path == save_path
    assert c1.id in app2.building.get_walkable_area(r1.id).connected_area_ids

    # Regenerating auto walls after load produces no duplicates
    ok, _, new_auto = app2.editor.regenerate_auto_walls(app2.building)
    assert ok is True
    assert new_auto == orig_auto_count


def test_load_rejections_preserve_current_layout(tmp_path):
    """Verify malformed JSON, unsupported schema_version, and invalid geometry leave layout untouched."""
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_generated_family("OpenHall") is True
    orig_id = app.building.id
    orig_areas = len(app.building.walkable_areas)

    # 1. Malformed JSON
    bad_json = tmp_path / "malformed.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    assert app.editor.load_custom_layout(bad_json) is False
    assert app.building.id == orig_id
    assert len(app.building.walkable_areas) == orig_areas

    # 2. Unsupported schema version
    bad_ver = tmp_path / "bad_ver.json"
    bad_ver.write_text(json.dumps({"schema_version": "99.0", "building": {}}), encoding="utf-8")
    assert app.editor.load_custom_layout(bad_ver) is False
    assert "unsupported schema" in app.editor.status_message.lower()
    assert app.building.id == orig_id

    # 3. Invalid geometry (negative width)
    bad_geom = tmp_path / "bad_geom.json"
    bad_geom.write_text(
        json.dumps({"schema_version": "1.0", "building": {"id": "bad", "width": -5.0, "height": 10.0}}),
        encoding="utf-8",
    )
    assert app.editor.load_custom_layout(bad_geom) is False
    assert app.building.id == orig_id


def test_unsaved_changes_guard_save_discard_cancel_and_ctrl_s(tmp_path):
    """Verify Save, Discard, Cancel choices on unsaved changes and Ctrl+S shortcut."""
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(40.0, 30.0) is True
    app.editor.add_room(app.building, Rectangle(4.0, 8.0, 8.0, 6.0))
    first_file = tmp_path / "first.json"
    assert app.editor.save_layout_as(app.building, first_file) is True

    # Create a second saved layout to load later
    second_file = tmp_path / "second.json"
    app_tmp = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    app_tmp.editor.load_generated_family("OpenHall")
    app_tmp.editor.save_layout_as(app_tmp.building, second_file)

    # Modify first layout -> dirty
    app.editor.add_corridor(app.building, Rectangle(12.0, 9.5, 6.0, 3.0), is_horizontal=True)
    assert app.editor.has_unsaved_changes is True

    # Attempt load -> blocked by unsaved guard; Cancel leaves current layout untouched
    assert app.editor.load_custom_layout(second_file) is False
    assert app.editor._pending_load_action is not None
    app.editor.cancel_pending_load()
    assert len(app.building.walkable_areas) == 2

    # Attempt load -> Save & Confirm saves first_file then loads second_file
    assert app.editor.load_custom_layout(second_file) is False
    assert app.editor.save_and_confirm_pending_load(app.building) is True
    assert app.editor.current_file_path == second_file
    assert len(app.building.walkable_areas) == 1

    # Verify first_file on disk has both areas saved
    app_check = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app_check.editor.load_custom_layout(first_file) is True
    assert len(app_check.building.walkable_areas) == 2

    # Ctrl+S shortcut saves without switching to Simulation Mode
    app.editor.add_obstacle(app.building, Rectangle(2.0, 2.0, 1.5, 1.5))
    assert app.editor.has_unsaved_changes is True
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_s, "mod": pygame.KMOD_CTRL}))
    assert app.mode == AppMode.EDITOR
    assert app.editor.has_unsaved_changes is False
