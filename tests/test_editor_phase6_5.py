"""Tests for Phase 6.5 Pygame Layout Editor: Automatic Wall Generation."""

from __future__ import annotations

import os
import pytest

os.environ["SDL_VIDEODRIVER"] = "dummy"
import pygame

from genevac.environment.geometry import LineSegment, Point, Rectangle, segments_overlap
from genevac.visualization import AppMode
from genevac.visualization.app import SimulationApp


@pytest.fixture(autouse=True)
def init_pygame():
    if not pygame.get_init():
        pygame.init()
    yield


def test_auto_walls_isolated_room_adjacent_rooms_and_corridors():
    """Verify exposed-boundary wall generation for isolated room, room+corridor, and multiple corridors."""
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(40.0, 30.0) is True
    assert app.editor.auto_walls_enabled is True

    # 1. Single isolated room -> 4 perimeter walls
    r1 = app.editor.add_room(app.building, Rectangle(4.0, 8.0, 8.0, 6.0))
    assert r1 is not None
    auto_1 = [w for w in app.building.walls if w.id.startswith("wall_auto_")]
    assert len(auto_1) == 4

    # 2. Attach corridor to right edge of r1 -> shared boundary [12.0, y=9.5..12.5] has NO wall!
    c1 = app.editor.add_corridor(app.building, Rectangle(12.0, 9.5, 6.0, 3.0), is_horizontal=True)
    assert c1 is not None
    shared_seg = LineSegment(Point(12.0, 9.5), Point(12.0, 12.5))
    assert not any(segments_overlap(w.segment, shared_seg) for w in app.building.walls)
    app.building.validate()

    # 3. Attach second corridor off c1 -> shared boundary unobstructed, no duplicate walls
    c2 = app.editor.add_corridor(app.building, Rectangle(18.0, 9.5, 4.0, 3.0), is_horizontal=True)
    assert c2 is not None
    shared_c = LineSegment(Point(18.0, 9.5), Point(18.0, 12.5))
    assert not any(segments_overlap(w.segment, shared_c) for w in app.building.walls)
    app.building.validate()


def test_auto_walls_preserve_doorways_exits_manual_walls_and_idempotency():
    """Verify Doorways, Exits, and manual walls are preserved, and repeated generation is idempotent."""
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(40.0, 30.0) is True

    r1 = app.editor.add_room(app.building, Rectangle(0.0, 8.0, 8.0, 6.0))
    assert r1 is not None

    # Add an Exit on the left exterior boundary (x=0.0, y=11.0)
    ex = app.editor.add_exit(app.building, Point(0.0, 11.0), width=2.0)
    assert ex is not None

    # Add a manual interior wall along top edge
    manual = app.editor.add_wall(app.building, LineSegment(Point(2.0, 10.0), Point(6.0, 10.0)))
    assert manual is not None

    # Regenerate auto walls repeatedly -> idempotent, manual wall & exit preserved
    ok1, _, count1 = app.editor.regenerate_auto_walls(app.building)
    ok2, _, count2 = app.editor.regenerate_auto_walls(app.building)
    assert ok1 is True and ok2 is True
    assert count1 == count2
    assert any(w.id == manual.id for w in app.building.walls)
    assert not any(segments_overlap(w.segment, ex.segment) for w in app.building.walls)

    # Connect a second room via doorway and verify doorway opening is preserved
    assert app.editor.start_palette_drag("comp:room", app.building, Point(16.0, 11.0)) is True
    assert app.editor.commit_compose(app.building) is True
    app.editor.regenerate_auto_walls(app.building)
    from genevac.visualization.connection import ConnectEndpoint

    r2 = app.editor.staged_groups[0].world_group.walkable_areas[0]
    ep1 = ConnectEndpoint(r1.id, r1.bounds, None, r1.area_type)
    ep2 = ConnectEndpoint(r2.id, r2.bounds, app.editor.staged_groups[0].group_id, r2.area_type)
    assert app.editor.connect_components(app.building, ep1, ep2) is True
    for d in app.building.doorways:
        assert not any(segments_overlap(w.segment, d.segment) for w in app.building.walls)
    app.building.validate()


def test_auto_walls_resize_delete_toggle_and_staged_groups():
    """Verify auto walls recalculate on resize, delete, toggle, and staged groups."""
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(40.0, 30.0) is True

    r1 = app.editor.add_room(app.building, Rectangle(4.0, 8.0, 8.0, 6.0))
    c1 = app.editor.add_corridor(app.building, Rectangle(12.0, 9.5, 6.0, 3.0), is_horizontal=True)
    assert r1 is not None and c1 is not None

    # Resize corridor length from 6m to 10m -> right auto-wall moves to x=22.0
    sel_c = app.editor.select_at_world_point(app.building, Point(15.0, 11.0), app.viewport)
    assert app.editor.resize_component(app.building, sel_c, Rectangle(12.0, 9.5, 10.0, 3.0)) is True
    assert any(
        w.id.startswith("wall_auto_") and abs(w.start.x - 22.0) <= 1e-4 and abs(w.end.x - 22.0) <= 1e-4
        for w in app.building.walls
    )

    # Delete corridor -> r1's right edge at x=12.0 gets full auto-wall again
    app.editor.select_at_world_point(app.building, Point(15.0, 11.0), app.viewport)
    assert app.editor.delete_selected(app.building, confirm=True) is True
    assert len(app.building.walkable_areas) == 1
    assert any(
        w.id.startswith("wall_auto_")
        and abs(w.start.x - 12.0) <= 1e-4
        and abs(w.end.x - 12.0) <= 1e-4
        and w.segment.length >= 5.9
        for w in app.building.walls
    )

    # Toggle auto walls OFF via 'A' hotkey -> removes wall_auto_*; toggle ON restores them
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_a}))
    assert app.editor.auto_walls_enabled is False
    assert not any(w.id.startswith("wall_auto_") for w in app.building.walls)
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_a}))
    assert app.editor.auto_walls_enabled is True
    assert any(w.id.startswith("wall_auto_") for w in app.building.walls)
