"""Tests for Phase 6 Pygame Layout Editor: Interactive Exit and Doorway Controls."""

from __future__ import annotations

import os
import pytest

os.environ["SDL_VIDEODRIVER"] = "dummy"
import pygame

from genevac.environment.geometry import LineSegment, Point, Rectangle, Wall, WallAlignment, WallType
from genevac.visualization import AppMode, EditorTool
from genevac.visualization.app import SimulationApp


@pytest.fixture(autouse=True)
def init_pygame():
    if not pygame.get_init():
        pygame.init()
    yield


def _click_world(app: SimulationApp, pt: Point) -> None:
    s = app.viewport.world_to_screen_point(pt)
    px = (int(round(s[0])), int(round(s[1])))
    assert app.editor.is_in_canvas(px)
    app.handle_event(pygame.event.Event(pygame.MOUSEMOTION, {"pos": px, "rel": (0, 0), "buttons": (0, 0, 0)}))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": px}))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, {"button": 1, "pos": px}))


def test_exit_add_invalid_move_resize_toggle_and_delete():
    """Verify Exit placement, invalid rejection, move, resize, open/closed toggle, and delete."""
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_generated_family("OpenHall") is True
    orig_exits = len(app.building.exits)

    # Activate Add Exit tool via '5' hotkey
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_5}))
    assert app.editor.active_tool == EditorTool.DRAW_EXIT

    # 1. Invalid interior exit position -> rejected & Building unchanged
    _click_world(app, Point(20.0, 15.0))
    assert len(app.building.exits) == orig_exits
    assert "rejected" in app.editor.status_message.lower()

    # 2. Valid exit on top exterior boundary (x=20.0, y=0.0)
    _click_world(app, Point(20.0, 0.0))
    assert len(app.building.exits) == orig_exits + 1
    new_ex = app.building.exits[-1]
    assert new_ex.boundary == "top"
    assert abs(new_ex.width - 2.0) <= 1e-4

    # 3. Move exit along top boundary to x=25.0
    assert app.editor.move_exit(app.building, new_ex.id, Point(25.0, 0.0)) is True
    assert abs(new_ex.segment.midpoint.x - 25.0) <= 1e-4

    # 4. Resize exit to 3.0m, and reject below 0.8m minimum with rollback
    assert app.editor.resize_exit(app.building, new_ex.id, 3.0) is True
    assert abs(new_ex.width - 3.0) <= 1e-4
    assert app.editor.resize_exit(app.building, new_ex.id, 0.4) is False
    assert abs(new_ex.width - 3.0) <= 1e-4

    # 5. Toggle exit closed (valid because OpenHall still has original open exit), then reopen via 'O'
    assert app.editor.toggle_exit_open(app.building, new_ex.id) is True
    assert new_ex.is_open is False
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_o}))
    assert new_ex.is_open is True

    # 6. Delete exit with confirmation & cancellation
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_DELETE}))
    assert app.editor._pending_delete_action is not None
    app.editor.cancel_pending_delete()
    assert len(app.building.exits) == orig_exits + 1

    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_DELETE}))
    assert app.editor.confirm_pending_delete() is True
    assert len(app.building.exits) == orig_exits
    app.building.validate()


def test_doorway_add_invalid_move_resize_and_safe_delete():
    """Verify Doorway placement on shared boundary, invalid rejection, move, resize, and safe delete."""
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_generated_family("MultiRoom") is True
    orig_doors = len(app.building.doorways)

    # Activate Add Doorway tool via '6' hotkey
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_6}))
    assert app.editor.active_tool == EditorTool.DRAW_DOORWAY

    # 1. Invalid doorway in center of room (not on shared boundary) -> rejected
    _click_world(app, Point(10.0, 10.0))
    assert len(app.building.doorways) == orig_doors
    assert "rejected" in app.editor.status_message.lower()

    # 2. Valid second doorway on shared boundary between room1 and corridor_main
    room1 = next(a for a in app.building.walkable_areas if a.area_type == "room")
    corr = next(a for a in app.building.walkable_areas if a.area_type == "corridor")
    shared_y = room1.bounds.bottom if abs(room1.bounds.bottom - corr.bounds.top) <= 1e-4 else room1.bounds.top
    shared_x = room1.bounds.x + 2.5
    door = app.editor.add_doorway(app.building, Point(shared_x, shared_y), width=1.2)
    assert door is not None
    assert len(app.building.doorways) == orig_doors + 1
    assert door.connects(room1.id, corr.id)

    # 3. Move doorway along shared boundary & resize width
    assert app.editor.move_doorway(app.building, door.id, Point(shared_x + 1.0, shared_y)) is True
    assert app.editor.resize_doorway(app.building, door.id, 1.8) is True
    assert abs(door.width - 1.8) <= 1e-4

    # Reject oversize doorway (> shared boundary) with rollback
    assert app.editor.resize_doorway(app.building, door.id, 25.0) is False
    assert abs(door.width - 1.8) <= 1e-4

    # 4. Delete the extra doorway safely (original doorway still connects room1 <-> corr)
    app.editor.selected_entity = app.editor.selected_entity
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_DELETE}))
    assert app.editor.confirm_pending_delete() is True
    assert len(app.building.doorways) == orig_doors
    assert corr.id in room1.connected_area_ids

    # 5. Attempting to delete the ONLY doorway separating room_1 from corridor_main is rejected & rolled back
    sole_door = next(d for d in app.building.doorways if d.connects(room1.id, corr.id))
    app.editor.select_at_world_point(app.building, sole_door.segment.midpoint, app.viewport)
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_DELETE}))
    assert app.editor.confirm_pending_delete() is True
    assert any(d.id == sole_door.id for d in app.building.doorways)
    assert corr.id in room1.connected_area_ids
    app.building.validate()


def test_adaptive_exit_and_doorway_sizing_on_gaps_and_narrow_edges():
    """Verify adaptive Doorway and Exit sizing automatically fits blank wall gaps and narrow edges."""
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(40.0, 30.0) is True

    # Room on left [0..8, 8..16], 3.0m Corridor attached on right [8..16, 10.5..13.5]
    r1 = app.editor.add_room(app.building, Rectangle(0.0, 8.0, 8.0, 8.0))
    c1 = app.editor.add_corridor(app.building, Rectangle(8.0, 10.5, 8.0, 3.0), is_horizontal=True)
    assert r1 is not None and c1 is not None

    # Click the 3.0m open gap between r1 and c1 with Add Doorway -> adapts to full 3.0m!
    door = app.editor.add_doorway(app.building, Point(8.0, 12.0))
    assert door is not None
    assert abs(door.width - 3.0) <= 1e-4

    # Narrow 1.2m corridor attached to left exterior boundary (x=0.0, y=20.0..21.2)
    c_narrow = app.editor.add_corridor(app.building, Rectangle(16.0, 11.4, 6.0, 1.2), is_horizontal=True)
    # Also test adaptive Exit on a 1.2m corridor touching x=0.0
    app2 = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app2.editor.load_blank_canvas(20.0, 10.0) is True
    app2.editor.corridor_width_m = 1.2
    c_ext = app2.editor.add_corridor(app2.building, Rectangle(0.0, 4.0, 8.0, 1.2), is_horizontal=True)
    assert c_ext is not None
    ex = app2.editor.add_exit(app2.building, Point(0.0, 4.6))  # default 2.0m adapts to 1.2m!
    assert ex is not None
    assert abs(ex.width - 1.2) <= 1e-4
    _ = c_narrow

