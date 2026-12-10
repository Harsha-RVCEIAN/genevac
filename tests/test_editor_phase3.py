"""Tests for Phase 3 Pygame Layout Editor: Manual Drawing of Rooms, Corridors, Walls & Obstacles."""

from __future__ import annotations

import os
import pytest

os.environ["SDL_VIDEODRIVER"] = "dummy"
import pygame

from genevac.environment.builder import create_initial_building
from genevac.environment.geometry import Point, Rectangle
from genevac.visualization import AppMode, EditorTool
from genevac.visualization.app import SimulationApp


@pytest.fixture(autouse=True)
def init_pygame():
    if not pygame.get_init():
        pygame.init()
    yield


def _drag_canvas(app: SimulationApp, p1_world: Point, p2_world: Point) -> None:
    s1 = app.viewport.world_to_screen_point(p1_world)
    s2 = app.viewport.world_to_screen_point(p2_world)
    pos1 = (int(round(s1[0])), int(round(s1[1])))
    pos2 = (int(round(s2[0])), int(round(s2[1])))
    assert app.editor.is_in_canvas(pos1)
    assert app.editor.is_in_canvas(pos2)
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": pos1}))
    app.handle_event(pygame.event.Event(pygame.MOUSEMOTION, {"pos": pos2, "rel": (0, 0), "buttons": (1, 0, 0)}))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, {"button": 1, "pos": pos2}))


# 1 & 2. Room drawing via mouse + world-coordinate dimensions
def test_draw_room_mouse_and_world_dimensions():
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(40.0, 30.0) is True
    assert len(app.building.walkable_areas) == 0

    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_1}))
    assert app.editor.active_tool == EditorTool.DRAW_ROOM

    _drag_canvas(app, Point(2.0, 3.0), Point(14.0, 11.0))
    assert len(app.building.walkable_areas) == 1
    room = app.building.walkable_areas[0]
    assert room.area_type == "room"
    assert room.bounds.x == pytest.approx(2.0, abs=0.15)
    assert room.bounds.y == pytest.approx(3.0, abs=0.15)
    assert room.bounds.width == pytest.approx(12.0, abs=0.2)
    assert room.bounds.height == pytest.approx(8.0, abs=0.2)


# 3, 4, 5. Horizontal & vertical corridor drawing + width configuration
def test_draw_corridor_horizontal_vertical_and_width():
    # Horizontal corridor
    app_h = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    app_h.editor.load_blank_canvas(40.0, 30.0)
    app_h.editor.set_corridor_width(4.0)
    app_h.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_2}))
    assert app_h.editor.active_tool == EditorTool.DRAW_CORRIDOR

    _drag_canvas(app_h, Point(5.0, 15.0), Point(25.0, 16.0))
    assert len(app_h.building.walkable_areas) == 1
    c_h = app_h.building.walkable_areas[0]
    assert c_h.area_type == "corridor"
    assert c_h.bounds.width == pytest.approx(20.0, abs=0.2)
    assert c_h.bounds.height == pytest.approx(4.0, abs=1e-6)

    # Vertical corridor with keyboard width adjustment ']' -> +0.5m
    app_v = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    app_v.editor.load_blank_canvas(40.0, 30.0)
    app_v.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_RIGHTBRACKET}))
    assert app_v.editor.corridor_width_m == pytest.approx(3.5)
    app_v.editor.set_tool(EditorTool.DRAW_CORRIDOR)

    _drag_canvas(app_v, Point(20.0, 4.0), Point(20.5, 22.0))
    c_v = app_v.building.walkable_areas[0]
    assert c_v.area_type == "corridor"
    assert c_v.bounds.width == pytest.approx(3.5, abs=1e-6)
    assert c_v.bounds.height == pytest.approx(18.0, abs=0.2)


# 6 & 7. Horizontal & vertical wall drawing
def test_draw_wall_horizontal_and_vertical():
    app = SimulationApp(building=create_initial_building(), initial_mode=AppMode.EDITOR, width=1200, height=800)
    orig_walls = len(app.building.walls)
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_3}))
    assert app.editor.active_tool == EditorTool.DRAW_WALL

    # Horizontal wall inside room_1 (away from obstacle_room1 and doorway route)
    _drag_canvas(app, Point(2.0, 10.0), Point(7.0, 10.2))
    assert len(app.building.walls) == orig_walls + 1
    w_h = app.building.walls[-1]
    assert w_h.start.y == pytest.approx(w_h.end.y, abs=1e-6)
    assert w_h.length == pytest.approx(5.0, abs=0.2)

    # Vertical wall inside room_2 (x=20..40, y=0..13.5)
    _drag_canvas(app, Point(32.0, 2.0), Point(32.3, 9.0))
    assert len(app.building.walls) == orig_walls + 2
    w_v = app.building.walls[-1]
    assert w_v.start.x == pytest.approx(w_v.end.x, abs=1e-6)
    assert w_v.length == pytest.approx(7.0, abs=0.2)


# 8 & 16. Obstacle drawing + unique ID generation + Phase 2 compatibility
def test_draw_obstacle_unique_ids_and_phase2_compatible():
    app = SimulationApp(building=create_initial_building(), initial_mode=AppMode.EDITOR, width=1200, height=800)
    orig_obs = len(app.building.obstacles)
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_4}))
    assert app.editor.active_tool == EditorTool.DRAW_OBSTACLE

    _drag_canvas(app, Point(12.0, 2.0), Point(15.0, 5.0))
    _drag_canvas(app, Point(12.0, 20.0), Point(14.5, 22.0))
    assert len(app.building.obstacles) == orig_obs + 2
    obs_new = app.building.obstacles[-1]
    assert obs_new.id == "obstacle_2"

    # Phase 2 move/rotate works on newly drawn obstacle
    assert app.editor.move_selected(app.building, 1.0, 0.5) is True
    assert app.editor.rotate_selected(app.building) is True


# 9, 10, 11. Snap-to-grid, zoom, and pan accuracy while drawing
def test_draw_with_snap_zoom_and_pan():
    app = SimulationApp(building=create_initial_building(), initial_mode=AppMode.EDITOR, width=1200, height=800)
    app.editor.toggle_snap()  # Snap ON (1.0m)
    app.viewport.zoom_at(1.5, app.editor.canvas_rect.center)
    app.viewport.pan_by(-80.0, 60.0)
    app.editor.set_tool(EditorTool.DRAW_OBSTACLE)

    _drag_canvas(app, Point(28.3, 18.7), Point(31.8, 21.2))
    obs = app.building.obstacles[-1]
    assert obs.bounds.x == pytest.approx(round(obs.bounds.x))
    assert obs.bounds.y == pytest.approx(round(obs.bounds.y))
    assert obs.bounds.width == pytest.approx(round(obs.bounds.width))
    assert obs.bounds.height == pytest.approx(round(obs.bounds.height))


# 12 & 13. Live preview rendering and Escape cancelling drawing
def test_live_preview_and_escape_cancels_drawing():
    app = SimulationApp(building=create_initial_building(), initial_mode=AppMode.EDITOR, width=1200, height=800)
    orig_obs = len(app.building.obstacles)
    app.editor.set_tool(EditorTool.DRAW_OBSTACLE)

    s1 = app.viewport.world_to_screen_point(Point(12.0, 2.0))
    s2 = app.viewport.world_to_screen_point(Point(15.0, 5.0))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": (int(s1[0]), int(s1[1]))}))
    app.handle_event(pygame.event.Event(pygame.MOUSEMOTION, {"pos": (int(s2[0]), int(s2[1])), "rel": (0, 0), "buttons": (1, 0, 0)}))

    assert app.editor._drag_preview_bounds is not None
    assert "x" in app.editor._drag_preview_label
    surface = pygame.Surface((1200, 800))
    app.render(surface)

    # Escape cancels without committing
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_ESCAPE}))
    assert app.editor._drag_preview_bounds is None
    assert len(app.building.obstacles) == orig_obs


# 14, 15, 17, 18. Zero-size, min-dimension, invalid geometry rejection & rollback
def test_drawing_validation_rejections_and_rollback():
    app = SimulationApp(building=create_initial_building(), initial_mode=AppMode.EDITOR, width=1200, height=800)
    orig_obs = len(app.building.obstacles)
    orig_walls = len(app.building.walls)
    orig_areas = len(app.building.walkable_areas)

    # 1. Zero-size drag rejected
    app.editor.set_tool(EditorTool.DRAW_OBSTACLE)
    _drag_canvas(app, Point(12.0, 2.0), Point(12.0, 2.0))
    assert len(app.building.obstacles) == orig_obs
    assert app.editor.status_is_error is True

    # 2. Below minimum dimensions rejected
    assert app.editor.add_obstacle(app.building, Rectangle(12.0, 2.0, 0.1, 0.5)) is None
    assert app.editor.add_room(app.building, Rectangle(0.0, 0.0, 0.5, 0.5)) is None
    assert len(app.building.obstacles) == orig_obs

    # 3. Obstacle penetrating existing interior wall (y=13.5 between room_1 and main_corridor) -> rolled back
    assert app.editor.add_obstacle(app.building, Rectangle(3.0, 12.5, 2.0, 2.0)) is None
    assert len(app.building.obstacles) == orig_obs

    # 4. Disconnected 2nd room in existing building -> rejected and rolled back by Building.validate()
    assert app.editor.add_room(app.building, Rectangle(1.0, 1.0, 5.0, 5.0)) is None
    assert len(app.building.walkable_areas) == orig_areas

    # 5. Obstacle outside walkable areas (e.g., on CorridorNetwork exterior void) -> rejected
    app.editor.load_generated_family("CorridorNetwork", confirm=True)
    assert app.editor.add_obstacle(app.building, Rectangle(5.0, 10.0, 2.0, 2.0)) is None

    # 6. Wall covering doorway -> rejected and rolled back
    app.editor.load_generated_family("MultiRoom", confirm=True)
    mw = len(app.building.walls)
    door_seg = app.building.doorways[0].segment
    from genevac.environment.geometry import LineSegment
    assert app.editor.add_wall(
        app.building,
        LineSegment(Point(door_seg.start.x - 1.0, door_seg.start.y), Point(door_seg.end.x + 1.0, door_seg.end.y)),
    ) is None
    assert len(app.building.walls) == mw
    assert orig_walls > 0


# 19. Toolbar event isolation during drawing
def test_toolbar_isolation_when_drawing_tool_active():
    app = SimulationApp(building=create_initial_building(), initial_mode=AppMode.EDITOR, width=1200, height=800)
    app.editor.set_tool(EditorTool.DRAW_OBSTACLE)
    empty_tb = (20, app.editor.toolbar_rect.bottom - 10)
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": empty_tb}))
    assert app.editor._drag_mode is None


# 20. Corridor connected to existing room + disconnected/overlapping rollback + zoom/pan/snap
def test_corridor_connected_to_existing_room_and_rollback_regression():
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    app.editor.load_blank_canvas(40.0, 30.0)

    # Draw room_1 at [4, 6]..[14, 16]
    room = app.editor.add_room(app.building, Rectangle(4.0, 6.0, 10.0, 10.0))
    assert room is not None and room.id == "room_1"

    # Draw horizontal corridor touching room_1's right edge (x=14.0) with snap ON and zoom/pan active
    app.editor.toggle_snap()
    app.viewport.zoom_at(1.4, app.editor.canvas_rect.center)
    app.viewport.pan_by(20.0, -10.0)
    app.editor.set_corridor_width(2.0)
    app.editor.set_tool(EditorTool.DRAW_CORRIDOR)

    _drag_canvas(app, Point(14.0, 11.0), Point(26.0, 11.2))
    assert len(app.building.walkable_areas) == 2
    corr1 = app.building.walkable_areas[1]
    assert corr1.id == "corridor_1"
    assert corr1.area_type == "corridor"
    assert "room_1" in corr1.connected_area_ids
    assert "corridor_1" in room.connected_area_ids

    # Draw vertical corridor touching corridor_1's bottom edge (y=12.0 on 1.0m snap grid)
    app.editor.set_corridor_width(2.5)
    _drag_canvas(app, Point(20.0, 12.0), Point(20.1, 22.0))
    assert len(app.building.walkable_areas) == 3
    corr2 = app.building.walkable_areas[2]
    assert corr2.id == "corridor_2"
    assert "corridor_1" in corr2.connected_area_ids

    # Invalid corridor dimensions (< 1.0m length) -> rejected
    assert app.editor.add_corridor(app.building, Rectangle(26.0, 10.0, 0.5, 3.0)) is None
    assert len(app.building.walkable_areas) == 3

    # Disconnected floating corridor -> rejected and rolled back
    assert app.editor.add_corridor(app.building, Rectangle(30.0, 2.0, 6.0, 3.0)) is None
    assert len(app.building.walkable_areas) == 3

    # Overlapping corridor -> rejected and rolled back cleanly without leaving dangling connected_area_ids
    assert app.editor.add_corridor(app.building, Rectangle(10.0, 10.0, 10.0, 3.0)) is None
    assert len(app.building.walkable_areas) == 3
    assert all("corridor_3" not in a.connected_area_ids for a in app.building.walkable_areas)


def test_vertical_corridor_top_bottom_and_reverse_drag():
    """Vertical corridors attach cleanly to top/bottom room edges, support reverse drag,
    and connect to other corridors with reciprocal connected_area_ids."""
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(40.0, 30.0) is True
    app.editor.corridor_width_m = 3.0

    # Central room: [10, 20] x [10, 18]
    room = app.editor.add_room(app.building, Rectangle(10.0, 10.0, 10.0, 8.0))
    assert room is not None

    app.editor.set_tool(EditorTool.DRAW_CORRIDOR)

    # 1. Vertical corridor attached to TOP edge of room (drawn top-to-bottom: y=4 -> y=10)
    _drag_canvas(app, Point(15.0, 4.0), Point(15.0, 10.0))
    assert len(app.building.walkable_areas) == 2
    v_top = app.building.walkable_areas[1]
    assert v_top.area_type == "corridor"
    assert abs(v_top.bounds.bottom - 10.0) <= 1e-4
    assert abs(v_top.bounds.width - 3.0) <= 1e-4
    assert abs(v_top.bounds.height - 6.0) <= 0.1
    assert v_top.id in room.connected_area_ids
    assert room.id in v_top.connected_area_ids

    # 2. Vertical corridor attached to BOTTOM edge of room (drawn top-to-bottom: y=18 -> y=25)
    _drag_canvas(app, Point(15.0, 18.0), Point(15.0, 25.0))
    assert len(app.building.walkable_areas) == 3
    v_bot = app.building.walkable_areas[2]
    assert v_bot.area_type == "corridor"
    assert abs(v_bot.bounds.top - 18.0) <= 1e-4
    assert abs(v_bot.bounds.width - 3.0) <= 1e-4
    assert abs(v_bot.bounds.height - 7.0) <= 0.1
    assert v_bot.id in room.connected_area_ids
    assert room.id in v_bot.connected_area_ids

    # 3. Reverse-direction vertical drag (bottom-to-top) attached to top edge of room
    _drag_canvas(app, Point(11.5, 10.0), Point(11.5, 5.0))
    assert len(app.building.walkable_areas) == 4
    v_rev = app.building.walkable_areas[3]
    assert v_rev.area_type == "corridor"
    assert abs(v_rev.bounds.bottom - 10.0) <= 1e-4
    assert abs(v_rev.bounds.top - 5.0) <= 0.1
    assert v_rev.id in room.connected_area_ids
    assert room.id in v_rev.connected_area_ids

    # 4. Horizontal corridor off right edge, then vertical corridor attached to that corridor
    _drag_canvas(app, Point(20.0, 14.0), Point(28.0, 14.0))
    assert len(app.building.walkable_areas) == 5
    h_corr = app.building.walkable_areas[4]
    _drag_canvas(app, Point(25.0, 15.5), Point(25.0, 22.0))
    assert len(app.building.walkable_areas) == 6
    v_from_h = app.building.walkable_areas[5]
    assert v_from_h.area_type == "corridor"
    assert v_from_h.id in h_corr.connected_area_ids
    assert h_corr.id in v_from_h.connected_area_ids


def test_vertical_corridor_short_snap_zoom_pan_and_rejections():
    """Verify short vertical corridors (length < corridor_width_m), snap ON/OFF,
    zoom/pan, parallel side-touching, and disconnected/overlapping rejections."""
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(40.0, 30.0) is True
    app.editor.corridor_width_m = 3.0

    room = app.editor.add_room(app.building, Rectangle(10.0, 10.0, 10.0, 8.0))
    assert room is not None
    app.editor.set_tool(EditorTool.DRAW_CORRIDOR)

    # 5 & 6. Snap OFF + short vertical corridor (2.5m tall < 3.0m wide)
    app.editor.snap_to_grid = False
    _drag_canvas(app, Point(15.0, 7.5), Point(15.0, 10.0))
    assert len(app.building.walkable_areas) == 2
    v_short = app.building.walkable_areas[1]
    assert v_short.area_type == "corridor"
    assert abs(v_short.bounds.width - 3.0) <= 1e-4
    assert abs(v_short.bounds.height - 2.5) <= 0.2
    assert v_short.id in room.connected_area_ids
    assert room.id in v_short.connected_area_ids

    # 7. Snap ON + zoom + pan while drawing vertical corridor off bottom edge
    app.editor.snap_to_grid = True
    app.editor.grid_size_m = 1.0
    app.viewport.zoom_at(1.3, app.editor.canvas_rect.center)
    app.viewport.pan_by(-20.0, 15.0)
    _drag_canvas(app, Point(15.0, 18.0), Point(15.0, 24.0))
    assert len(app.building.walkable_areas) == 3
    v_zoomed = app.building.walkable_areas[2]
    assert abs(v_zoomed.bounds.top - 18.0) <= 1e-4
    assert abs(v_zoomed.bounds.bottom - 24.0) <= 1e-4
    assert v_zoomed.id in room.connected_area_ids

    # 8. Parallel side-touching vertical corridor (within tol=0.25 of room's right edge x=20.0)
    v_side = app.editor.add_corridor(
        app.building, Rectangle(20.1, 11.0, 3.0, 6.0), is_horizontal=False
    )
    assert v_side is not None
    assert abs(v_side.bounds.left - 20.0) <= 1e-4
    assert abs(v_side.bounds.width - 3.0) <= 1e-4
    assert v_side.id in room.connected_area_ids

    # 9. Disconnected floating vertical corridor -> rejected and rolled back
    count_before = len(app.building.walkable_areas)
    assert app.editor.add_corridor(
        app.building, Rectangle(32.0, 2.0, 3.0, 6.0), is_horizontal=False
    ) is None
    assert len(app.building.walkable_areas) == count_before

    # 10. Overlapping vertical corridor -> rejected and rolled back cleanly
    assert app.editor.add_corridor(
        app.building, Rectangle(13.0, 11.0, 3.0, 6.0), is_horizontal=False
    ) is None
    assert len(app.building.walkable_areas) == count_before
    assert all(
        f"corridor_{count_before}" not in a.connected_area_ids
        for a in app.building.walkable_areas
    )


def test_general_corridor_all_directions_tolerance_and_rejections():
    """Verify horizontal left/right attachment, reverse horizontal drag, imprecise
    mouse placement within 0.45m tolerance on all 4 edges + parallel side touching,
    fast mouse-up without mouse-motion, zero-length, min-length, and beyond-tolerance rejections."""
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(40.0, 30.0) is True
    app.editor.corridor_width_m = 3.0
    assert app.editor.corridor_edge_tolerance_m == 0.45

    # Central room: [14, 24] x [10, 18]
    room = app.editor.add_room(app.building, Rectangle(14.0, 10.0, 10.0, 8.0))
    assert room is not None
    app.editor.set_tool(EditorTool.DRAW_CORRIDOR)

    # 1. Horizontal LEFT-edge attachment (L->R ending 0.35m short of room.left=14.0)
    _drag_canvas(app, Point(8.0, 14.0), Point(13.65, 14.0))
    assert len(app.building.walkable_areas) == 2
    h_left = app.building.walkable_areas[1]
    assert abs(h_left.bounds.right - 14.0) <= 1e-4
    assert h_left.id in room.connected_area_ids
    assert room.id in h_left.connected_area_ids

    # 2. Horizontal RIGHT-edge attachment via reverse R->L drag (starting 0.35m inside room.right=24.0)
    _drag_canvas(app, Point(30.0, 14.0), Point(23.65, 14.0))
    assert len(app.building.walkable_areas) == 3
    h_right = app.building.walkable_areas[2]
    assert abs(h_right.bounds.left - 24.0) <= 1e-4
    assert h_right.id in room.connected_area_ids
    assert room.id in h_right.connected_area_ids

    # 3. Imprecise vertical TOP-edge attachment (0.35m inside room.top=10.0)
    _drag_canvas(app, Point(19.0, 5.0), Point(19.0, 10.35))
    assert len(app.building.walkable_areas) == 4
    v_top = app.building.walkable_areas[3]
    assert abs(v_top.bounds.bottom - 10.0) <= 1e-4
    assert v_top.id in room.connected_area_ids

    # 4. Imprecise vertical BOTTOM-edge attachment (0.35m outside room.bottom=18.0)
    _drag_canvas(app, Point(19.0, 18.35), Point(19.0, 23.0))
    assert len(app.building.walkable_areas) == 5
    v_bot = app.building.walkable_areas[4]
    assert abs(v_bot.bounds.top - 18.0) <= 1e-4
    assert v_bot.id in room.connected_area_ids

    # 5. Parallel side-touching horizontal corridor along bottom of h_right (with 0.25m overlap)
    h_parallel = app.editor.add_corridor(
        app.building, Rectangle(25.0, 15.25, 5.0, 3.0), is_horizontal=True
    )
    assert h_parallel is not None
    assert abs(h_parallel.bounds.top - h_right.bounds.bottom) <= 1e-4
    assert h_parallel.id in h_right.connected_area_ids

    # 6. Fast MOUSEBUTTONDOWN -> MOUSEBUTTONUP without intermediate MOUSEMOTION
    s1 = app.viewport.world_to_screen_point(Point(27.0, 12.5))
    s2 = app.viewport.world_to_screen_point(Point(27.0, 7.0))
    p1_px = (int(round(s1[0])), int(round(s1[1])))
    p2_px = (int(round(s2[0])), int(round(s2[1])))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": p1_px}))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, {"button": 1, "pos": p2_px}))
    assert len(app.building.walkable_areas) == 7
    v_fast = app.building.walkable_areas[6]
    assert abs(v_fast.bounds.bottom - h_right.bounds.top) <= 1e-4
    assert v_fast.id in h_right.connected_area_ids

    # 7. Zero-length rejection (click & release at same point)
    count_before = len(app.building.walkable_areas)
    _drag_canvas(app, Point(19.0, 14.0), Point(19.0, 14.0))
    assert len(app.building.walkable_areas) == count_before
    assert "zero-length" in app.editor.status_message.lower()

    # 8. Minimum-length rejection (0.5m < MIN_CORRIDOR_LENGTH_M=1.0m)
    _drag_canvas(app, Point(24.0, 14.0), Point(24.5, 14.0))
    assert len(app.building.walkable_areas) == count_before
    assert "min length" in app.editor.status_message.lower()

    # 9. Beyond-tolerance disconnected corridor (0.60m > 0.45m away from room) -> rejected
    assert app.editor.add_corridor(
        app.building, Rectangle(14.0, 23.6, 3.0, 4.0), is_horizontal=False
    ) is None
    assert len(app.building.walkable_areas) == count_before
