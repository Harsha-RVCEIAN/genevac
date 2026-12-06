"""Tests for Phase 1 Pygame Layout Editor Mode, Toolbar, and Canvas Interactions."""

from __future__ import annotations

import os
import pytest

os.environ["SDL_VIDEODRIVER"] = "dummy"
import pygame

from genevac.environment.builder import create_initial_building
from genevac.environment.generation import MultiRoomConfig, MultiRoomGenerator
from genevac.environment.geometry import Point
from genevac.visualization import AppMode, EditorController, EditorTool
from genevac.visualization.app import SimulationApp, run_app


@pytest.fixture(autouse=True)
def init_pygame():
    """Ensure Pygame is initialized in headless mode."""
    if not pygame.get_init():
        pygame.init()
    yield


def _btn_center(editor: EditorController, action_id: str) -> tuple[int, int]:
    for btn in editor.buttons:
        if btn.action_id == action_id:
            return btn.rect.center
    raise AssertionError(f"Button {action_id!r} not found")


# 1. Editor mode initialization
def test_editor_mode_initialization():
    bld = create_initial_building()
    app = SimulationApp(building=bld, initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.mode == AppMode.EDITOR
    assert app.editor.active_tool == EditorTool.SELECT
    assert app.editor.grid_visible is True
    assert app.editor.snap_to_grid is False
    assert app.viewport.left_offset == float(EditorController.TOOLBAR_WIDTH)

    # run_app with mode="editor" launches and exits cleanly
    run_app(building=bld, mode="editor", max_frames=2, width=1000, height=700)


# 2. Simulation / editor mode switching
def test_mode_switching_and_simulation_isolation():
    app = SimulationApp(width=1200, height=800)
    assert app.mode == AppMode.SIMULATION

    # Switch to Editor Mode via [E]
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_e}))
    assert app.mode == AppMode.EDITOR
    # Physics must not advance while in Editor Mode
    steps_in_editor = app.update(0.5)
    assert steps_in_editor == 0
    assert app.engine.clock.step_count == 0

    # Switch back to Simulation Mode via [S]
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_s}))
    assert app.mode == AppMode.SIMULATION
    assert app.viewport.left_offset == 0.0
    steps_in_sim = app.update(0.2)
    assert steps_in_sim == 2

    # Switch to Editor Mode via API, then back via Sim Mode toolbar button
    app.set_mode(AppMode.EDITOR)
    assert app.mode == AppMode.EDITOR
    sim_btn_pos = _btn_center(app.editor, "sim_mode")
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": sim_btn_pos}))
    assert app.mode == AppMode.SIMULATION


# 3. Toolbar tool selection & Escape reset
def test_toolbar_tool_selection_and_shortcuts():
    app = SimulationApp(initial_mode=AppMode.EDITOR)
    ed = app.editor
    assert ed.active_tool == EditorTool.SELECT

    # Click Pan button on toolbar
    pan_pos = _btn_center(ed, "pan")
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": pan_pos}))
    assert ed.active_tool == EditorTool.PAN
    assert next(b for b in ed.buttons if b.action_id == "pan").is_active
    assert not next(b for b in ed.buttons if b.action_id == "select").is_active

    # [V] selects Select tool, [H] selects Pan tool
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_v}))
    assert ed.active_tool == EditorTool.SELECT
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_h}))
    assert ed.active_tool == EditorTool.PAN

    # [Escape] returns to default Select tool and clears selection
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_ESCAPE}))
    assert ed.active_tool == EditorTool.SELECT
    assert ed.selected_entity is None


# 4. Zoom in and zoom out
def test_toolbar_zoom_in_and_out():
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.viewport.zoom == pytest.approx(1.0)

    zoom_in_pos = _btn_center(app.editor, "zoom_in")
    zoom_out_pos = _btn_center(app.editor, "zoom_out")

    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": zoom_in_pos}))
    assert app.viewport.zoom > 1.0
    z_in = app.viewport.zoom

    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": zoom_out_pos}))
    assert app.viewport.zoom < z_in
    assert app.viewport.zoom == pytest.approx(1.0)


# 5. Zoom around mouse pointer
def test_editor_zoom_around_mouse_pointer(monkeypatch):
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    cursor = app.editor.canvas_rect.center
    # Move away from exact center to verify cursor pinning
    cursor = (cursor[0] + 90, cursor[1] - 60)
    assert app.editor.is_in_canvas(cursor)

    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: cursor)
    world_before = app.viewport.screen_to_world_point(cursor)

    app.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, {"x": 0, "y": 2}))
    assert app.viewport.zoom > 1.0
    screen_after = app.viewport.world_to_screen_point(world_before)
    assert screen_after[0] == pytest.approx(cursor[0], abs=1e-5)
    assert screen_after[1] == pytest.approx(cursor[1], abs=1e-5)


# 6. Canvas panning
def test_editor_canvas_panning():
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_h}))  # Pan tool
    start = app.editor.canvas_rect.center
    end = (start[0] + 75, start[1] - 45)

    ox0, oy0 = app.viewport.offset_x, app.viewport.offset_y
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": start}))
    app.handle_event(pygame.event.Event(pygame.MOUSEMOTION, {"pos": end, "rel": (75, -45), "buttons": (1, 0, 0)}))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, {"button": 1, "pos": end}))

    assert app.viewport.offset_x == pytest.approx(ox0 + 75.0)
    assert app.viewport.offset_y == pytest.approx(oy0 - 45.0)


# 7. Fit-to-layout functionality
def test_editor_fit_to_layout():
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    app.editor.zoom_in(app.viewport)
    app.viewport.pan_by(120.0, -80.0)
    assert app.viewport.zoom != 1.0
    assert app.viewport.pan_x != 0.0

    fit_pos = _btn_center(app.editor, "fit")
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": fit_pos}))
    assert app.viewport.zoom == pytest.approx(1.0)
    assert app.viewport.pan_x == pytest.approx(0.0)
    assert app.viewport.pan_y == pytest.approx(0.0)


# 8. Grid visibility toggle
def test_editor_grid_visibility_toggle():
    app = SimulationApp(initial_mode=AppMode.EDITOR)
    assert app.editor.grid_visible is True

    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_g, "mod": 0}))
    assert app.editor.grid_visible is False

    grid_pos = _btn_center(app.editor, "grid")
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": grid_pos}))
    assert app.editor.grid_visible is True


# 9. Snap-to-grid toggle & snapping math
def test_editor_snap_to_grid_toggle_and_snapping():
    app = SimulationApp(initial_mode=AppMode.EDITOR)
    assert app.editor.snap_to_grid is False

    raw = Point(12.34, 7.68)
    assert app.editor.snap_point(raw) == raw

    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_g, "mod": pygame.KMOD_SHIFT}))
    assert app.editor.snap_to_grid is True
    snapped = app.editor.snap_point(raw)
    assert snapped.x == pytest.approx(12.0)
    assert snapped.y == pytest.approx(8.0)

    snap_pos = _btn_center(app.editor, "snap")
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": snap_pos}))
    assert app.editor.snap_to_grid is False


# 10. Coordinate conversion accuracy & aspect ratio in Editor Mode
def test_editor_coordinate_conversion_and_aspect_ratio():
    bld = MultiRoomGenerator().generate(MultiRoomConfig(building_id="ed_coord", num_rooms=4)).building
    app = SimulationApp(building=bld, initial_mode=AppMode.EDITOR, width=1200, height=800)
    vp = app.viewport

    assert (vp.building_px_w / vp.building_px_h) == pytest.approx(bld.width / bld.height)
    for pt in (Point(0.0, 0.0), Point(bld.width, bld.height), Point(10.5, 13.25)):
        sx, sy = vp.world_to_screen_point(pt)
        back = vp.screen_to_world_point((sx, sy))
        assert back.x == pytest.approx(pt.x)
        assert back.y == pytest.approx(pt.y)


# 11. Window resize handling
def test_editor_window_resize_updates_panels_and_viewport():
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    app.handle_event(pygame.event.Event(pygame.VIDEORESIZE, {"w": 1600, "h": 950}))

    assert (app.viewport.screen_width, app.viewport.screen_height) == (1600, 950)
    assert app.editor.canvas_rect.width == (
        1600 - EditorController.TOOLBAR_WIDTH - EditorController.PROPS_WIDTH
    )
    assert app.editor.canvas_rect.height == 950 - EditorController.TOP_BAR_HEIGHT - EditorController.STATUS_BAR_HEIGHT
    assert app.editor.status_bar_rect.bottom == 950

    surface = pygame.Surface((1600, 950))
    app.render(surface)


# 12. Toolbar events must not leak into canvas interactions
def test_toolbar_events_do_not_leak_to_canvas(monkeypatch):
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    ed = app.editor

    # Clicking empty toolbar background must not select any walkable area or start pan
    empty_toolbar_pt = (20, ed.toolbar_rect.bottom - 15)
    assert ed.toolbar_rect.collidepoint(empty_toolbar_pt)
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": empty_toolbar_pt}))
    assert ed.selected_entity is None
    assert ed._is_panning is False

    # Mousewheel over toolbar must not zoom canvas
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: empty_toolbar_pt)
    zoom_before = app.viewport.zoom
    app.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, {"x": 0, "y": 2}))
    assert app.viewport.zoom == zoom_before


# 13. Basic canvas selection of Building components
def test_editor_canvas_selection():
    bld = create_initial_building()
    app = SimulationApp(building=bld, initial_mode=AppMode.EDITOR, width=1200, height=800)

    # Click inside room_1 (away from obstacle_room1 at [4,6]x[4,5.5])
    pt_room1 = app.viewport.world_to_screen_point(Point(15.0, 6.0))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": (int(pt_room1[0]), int(pt_room1[1]))}))
    assert app.editor.selected_entity is not None
    assert app.editor.selected_entity.kind == "walkable_area"
    assert app.editor.selected_entity.id == "room_1"

    # Click inside obstacle_room1 center (x=5.0, y=4.75)
    pt_obs = app.viewport.world_to_screen_point(Point(5.0, 4.75))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": (int(pt_obs[0]), int(pt_obs[1]))}))
    assert app.editor.selected_entity is not None
    assert app.editor.selected_entity.kind == "obstacle"
    assert app.editor.selected_entity.id == "obstacle_room1"

    surface = pygame.Surface((1200, 800))
    app.render(surface)
