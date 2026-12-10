"""Tests for Phase 4 Pygame Layout Editor: Drag-and-Drop Layout Composition."""

from __future__ import annotations

import os
import pytest

os.environ["SDL_VIDEODRIVER"] = "dummy"
import pygame

from genevac.environment.geometry import LineSegment, Point, Rectangle, Wall, WallAlignment, WallType
from genevac.environment.models import Obstacle, SpawnRegion, WalkableArea
from genevac.visualization import AppMode, EditorTool
from genevac.visualization.app import SimulationApp
from genevac.visualization.composition import PALETTE_ITEMS, rotate_group_cw90


@pytest.fixture(autouse=True)
def init_pygame():
    if not pygame.get_init():
        pygame.init()
    yield


def _drag_palette_item_to_world(app: SimulationApp, item_id: str, target_world: Point) -> None:
    """Simulate pressing a palette button and dragging/releasing onto `target_world` on canvas."""
    if not app.editor.palette_open:
        app.editor.toggle_palette()
    btn_rect = next(r for it, r in app.editor._palette_buttons if it.item_id == item_id)
    start_px = btn_rect.center
    end_s = app.viewport.world_to_screen_point(target_world)
    end_px = (int(round(end_s[0])), int(round(end_s[1])))
    assert app.editor.is_in_canvas(end_px)
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": start_px}))
    app.handle_event(pygame.event.Event(pygame.MOUSEMOTION, {"pos": end_px, "rel": (0, 0), "buttons": (1, 0, 0)}))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, {"button": 1, "pos": end_px}))


# 1, 2, 3. Palette initialization, layout selection, component selection, & isolation from canvas
def test_palette_initialization_selection_and_canvas_isolation():
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(40.0, 30.0) is True
    assert app.editor.palette_open is False

    # Open palette via 'P' hotkey
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_p}))
    assert app.editor.palette_open is True
    assert len(app.editor._palette_buttons) == len(PALETTE_ITEMS)

    # All 4 generated layouts and 5 individual components are present
    ids = {it.item_id for it in PALETTE_ITEMS}
    for req in (
        "layout:OpenHall",
        "layout:Bottleneck",
        "layout:CorridorNetwork",
        "layout:MultiRoom",
        "comp:room",
        "comp:corridor",
        "comp:wall",
        "comp:obstacle",
        "comp:spawn_region",
    ):
        assert req in ids
        assert app.editor.select_palette_item(req) is not None

    spawn_item = next(it for it in PALETTE_ITEMS if it.item_id == "comp:spawn_region")
    assert spawn_item.requires_parent is True

    # Clicking empty area inside palette drawer must NOT trigger canvas drawing or selection
    app.editor.set_tool(EditorTool.DRAW_ROOM)
    palette_bg_pt = (app.editor.palette_rect.x + 10, app.editor.palette_rect.bottom - 10)
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": palette_bg_pt}))
    assert app.editor._drag_mode is None
    assert len(app.building.walkable_areas) == 0


# 4, 5, 6, 8. Drag initiation, live preview, valid/invalid feedback, placement, and Escape cancel
def test_palette_drag_preview_placement_and_escape_cancel():
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(40.0, 30.0) is True
    app.editor.toggle_palette()

    # Drag Room onto canvas
    _drag_palette_item_to_world(app, "comp:room", Point(20.0, 15.0))
    assert len(app.building.walkable_areas) == 1
    room = app.building.walkable_areas[0]
    assert room.area_type == "room"
    assert abs(room.bounds.width - 8.0) <= 1e-4
    assert abs(room.bounds.height - 6.0) <= 1e-4

    # Drag Obstacle inside the Room (bottom-right of room [16..24, 12..18])
    _drag_palette_item_to_world(app, "comp:obstacle", Point(22.0, 16.0))
    assert len(app.building.obstacles) == 1

    # Drag SpawnRegion inside the Room (top-left of room, clear of Obstacle)
    _drag_palette_item_to_world(app, "comp:spawn_region", Point(18.0, 14.0))
    assert len(app.building.spawn_regions) == 1
    assert app.building.spawn_regions[0].walkable_area_id == room.id

    # Start drag for Wall and verify live preview, then cancel with Escape
    assert app.editor.start_palette_drag("comp:wall", app.building, Point(20.0, 12.0)) is True
    assert app.editor._drag_mode == "compose"
    assert app.editor._compose_group is not None
    assert app.editor._compose_preview_valid is True

    surface = pygame.Surface((1200, 800))
    app.render(surface)  # should render preview & palette without error

    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_ESCAPE}))
    assert app.editor._drag_mode is None
    assert len(app.building.walls) == 0


# 9, 10, 11. Snap-to-grid, zoom, and pan during drag-and-drop placement
def test_compose_snap_zoom_and_pan():
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(40.0, 30.0) is True
    app.editor.snap_to_grid = True
    app.editor.grid_spacing_m = 1.0

    # Zoom & pan before dragging
    app.viewport.zoom_at(1.4, app.editor.canvas_rect.center)
    app.viewport.pan_by(-25.0, 18.0)

    _drag_palette_item_to_world(app, "comp:room", Point(20.3, 15.4))
    assert len(app.building.walkable_areas) == 1
    b = app.building.walkable_areas[0].bounds
    # Top-left snapped to integer grid
    assert abs(b.x - round(b.x)) <= 1e-6
    assert abs(b.y - round(b.y)) <= 1e-6


# 7, 12, 13, 14, 17. Duplicate component/structural group, ID regeneration, and parent preservation
def test_duplicate_structural_group_and_id_regeneration():
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(40.0, 30.0) is True

    # Build room_1 with an interior wall, obstacle, and spawn region
    room = app.editor.add_room(app.building, Rectangle(4.0, 6.0, 8.0, 6.0))
    assert room is not None
    obs = app.editor.add_obstacle(app.building, Rectangle(5.0, 7.0, 1.5, 1.5))
    assert obs is not None
    sr = SpawnRegion(id="spawn_1", bounds=Rectangle(8.0, 8.0, 2.5, 2.5), walkable_area_id=room.id)
    app.building.spawn_regions.append(sr)
    wall = Wall(
        id="wall_1",
        start=Point(4.0, 6.0),
        end=Point(12.0, 6.0),
        thickness=0.2,
        wall_type=WallType.INTERIOR,
        alignment=WallAlignment.CENTER,
    )
    app.building.walls.append(wall)

    # Select room_1 and duplicate via 'D' hotkey
    app.editor.select_at_world_point(app.building, Point(4.5, 11.5), app.viewport)
    assert app.editor.selected_entity is not None
    assert app.editor.selected_entity.id == room.id

    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_d}))
    assert app.editor._drag_mode == "compose"
    assert app.editor._compose_group is not None
    assert len(app.editor._compose_group.obstacles) == 1
    assert len(app.editor._compose_group.spawn_regions) == 1
    assert len(app.editor._compose_group.walls) == 1

    # Place duplicate adjacent to right edge of room_1 (center at x=16.0, y=9.0 -> top-left at (12.0, 6.0))
    app.editor.update_compose_preview(app.building, Point(16.0, 9.0))
    assert app.editor.commit_compose(app.building) is True

    assert len(app.building.walkable_areas) == 2
    assert len(app.building.obstacles) == 2
    assert len(app.building.spawn_regions) == 2
    manual_walls = [w for w in app.building.walls if not w.id.startswith("wall_auto_")]
    assert len(manual_walls) == 2

    # All IDs must be unique and regenerated; new spawn region points to new room ID
    new_room = app.building.walkable_areas[1]
    new_sr = app.building.spawn_regions[1]
    assert new_room.id != room.id
    assert new_sr.id != sr.id
    assert new_sr.walkable_area_id == new_room.id
    assert new_room.id in room.connected_area_ids
    assert room.id in new_room.connected_area_ids


# 15, 16. Generated layout composition, rotation, and corridor connectivity preservation
def test_generated_layout_composition_rotation_and_connectivity():
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(28.0, 10.0) is True

    # Place first OpenHall at left (x=0..14, y=0..10 -> exit_left at x=0.0)
    assert app.editor.start_palette_drag("layout:OpenHall", app.building, Point(7.0, 5.0)) is True
    assert app.editor.commit_compose(app.building) is True
    areas_after_first = len(app.building.walkable_areas)
    assert areas_after_first >= 1

    # Test rotate_compose_preview on CorridorNetwork
    assert app.editor.start_palette_drag("layout:CorridorNetwork", app.building, Point(20.0, 5.0)) is True
    orig_w = app.editor._compose_group.width
    orig_h = app.editor._compose_group.height
    assert app.editor.rotate_compose_preview(app.building) is True
    assert abs(app.editor._compose_group.width - orig_h) <= 1e-4
    assert abs(app.editor._compose_group.height - orig_w) <= 1e-4
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_ESCAPE}))

    # Place second OpenHall at right (x=14..28, y=0..10) -> staged cleanly until Phase 5 connection
    assert app.editor.start_palette_drag("layout:OpenHall", app.building, Point(21.0, 5.0)) is True
    app.editor._compose_top_left = Point(14.0, 0.0)
    assert app.editor.commit_compose(app.building) is True
    assert len(app.editor.staged_groups) == 1
    assert app.editor.staged_groups[0].status == "Pending Connection"
    app.building.validate()

    # Also test rotate_group_cw90 preserves internal relationships on MultiRoom
    from genevac.visualization.composition import group_from_generated_layout

    mr = group_from_generated_layout("MultiRoom")
    mr_rot = rotate_group_cw90(mr)
    assert abs(mr_rot.width - mr.height) <= 1e-4
    assert len(mr_rot.doorways) == len(mr.doorways)
    assert len(mr_rot.walkable_areas) == len(mr.walkable_areas)


# 18, 19, 20. Invalid overlap, disconnected, missing-parent SpawnRegion rejection & rollback
def test_invalid_composition_rejections_and_rollback():
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(40.0, 30.0) is True

    room = app.editor.add_room(app.building, Rectangle(10.0, 10.0, 8.0, 6.0))
    assert room is not None

    # 1. SpawnRegion placed in empty void (no parent WalkableArea) -> rejected & rolled back
    assert app.editor.start_palette_drag("comp:spawn_region", app.building, Point(30.0, 20.0)) is True
    assert app.editor._compose_preview_valid is False
    assert app.editor.commit_compose(app.building) is False
    assert len(app.building.spawn_regions) == 0

    # 2. Disconnected Room placed far away -> staged as Pending Connection (canonical Building untouched)
    assert app.editor.start_palette_drag("comp:room", app.building, Point(30.0, 22.0)) is True
    assert app.editor._compose_preview_valid is True
    assert app.editor.commit_compose(app.building) is True
    assert len(app.building.walkable_areas) == 1
    assert len(app.editor.staged_groups) == 1
    assert app.editor.staged_groups[0].status == "Pending Connection"
    assert room.connected_area_ids == []

    # 3. Overlapping Room -> rejected & rolled back
    assert app.editor.start_palette_drag("comp:room", app.building, Point(12.0, 12.0)) is True
    assert app.editor._compose_preview_valid is False
    assert app.editor.commit_compose(app.building) is False
    assert len(app.building.walkable_areas) == 1

    # 4. Existing Phase 2 movement and Phase 3 drawing still work cleanly
    obs = app.editor.add_obstacle(app.building, Rectangle(11.0, 11.0, 1.5, 1.5))
    assert obs is not None
    app.editor.select_at_world_point(app.building, Point(11.5, 11.5), app.viewport)
    assert app.editor.move_selected(app.building, 1.0, 1.0) is True
    assert abs(obs.bounds.x - 12.0) <= 1e-4


def test_multiple_disconnected_layouts_staging_move_and_duplicate():
    """Verify OpenHall + MultiRoom can coexist via temporary staging, move independently,
    duplicate with regenerated IDs, and reject overlaps while keeping Building valid."""
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(40.0, 30.0) is True

    # 1. Place OpenHall at left (x=0..14, y=2..12)
    assert app.editor.start_palette_drag("layout:OpenHall", app.building, Point(7.0, 7.0)) is True
    assert app.editor.commit_compose(app.building) is True
    assert len(app.building.walkable_areas) == 1
    assert len(app.editor.staged_groups) == 0

    # 2. Place MultiRoom separately at right (x=22..36, y=4..13) -> staged as Pending Connection
    assert app.editor.start_palette_drag("layout:MultiRoom", app.building, Point(29.0, 8.5)) is True
    assert app.editor._compose_preview_valid is True
    assert app.editor._compose_preview_reason == "Pending Connection"
    assert app.editor.commit_compose(app.building) is True
    assert len(app.editor.staged_groups) == 1
    sg1 = app.editor.staged_groups[0]
    assert sg1.status == "Pending Connection"
    assert len(sg1.group.doorways) > 0
    assert len(sg1.group.spawn_regions) > 0

    # Canonical Building remains valid
    app.building.validate()

    # 3. Render both simultaneously without error
    surface = pygame.Surface((1200, 800))
    app.render(surface)

    # 4. Move staged MultiRoom independently
    old_x = sg1.top_left.x
    assert app.editor.move_staged_group(app.building, sg1.group_id, 2.0, 3.0) is True
    assert abs(sg1.top_left.x - (old_x + 2.0)) <= 1e-4

    # 5. Overlapping move is rejected and rolled back
    assert app.editor.move_staged_group(app.building, sg1.group_id, -20.0, 0.0) is False
    assert abs(sg1.top_left.x - (old_x + 2.0)) <= 1e-4

    # 6. Duplicate staged group with regenerated IDs
    app.editor.selected_staged_group_id = sg1.group_id
    assert app.editor.duplicate_selected(app.building, offset=Point(29.0, 22.0)) is True
    assert app.editor.commit_compose(app.building) is True
    assert len(app.editor.staged_groups) == 2
    sg2 = app.editor.staged_groups[1]
    ids1 = {a.id for a in sg1.group.walkable_areas}
    ids2 = {a.id for a in sg2.group.walkable_areas}
    assert ids1.isdisjoint(ids2)


def test_universal_resizing_individual_components_and_handles():
    """Verify corner/side handles and resizing for rooms, corridors, walls, obstacles, spawn regions."""
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(40.0, 30.0) is True

    # Corner + side handles check
    handles = app.editor._get_resize_handles(Rectangle(5.0, 5.0, 6.0, 4.0), app.viewport)
    assert set(handles.keys()) == {"nw", "ne", "sw", "se", "n", "s", "w", "e"}

    # Room + Corridor + Wall + Obstacle + SpawnRegion
    room = app.editor.add_room(app.building, Rectangle(4.0, 6.0, 8.0, 6.0))
    assert room is not None
    corr = app.editor.add_corridor(app.building, Rectangle(12.0, 7.5, 6.0, 3.0), is_horizontal=True)
    assert corr is not None
    obs = app.editor.add_obstacle(app.building, Rectangle(5.0, 7.0, 1.5, 1.5))
    assert obs is not None
    sr = SpawnRegion(id="spawn_1", bounds=Rectangle(8.0, 7.0, 2.0, 2.0), walkable_area_id=room.id)
    app.building.spawn_regions.append(sr)
    wall = app.editor.add_wall(app.building, LineSegment(Point(4.0, 15.0), Point(10.0, 15.0)))
    assert wall is not None

    # Resize Corridor length & width
    sel_corr = app.editor.select_at_world_point(app.building, Point(15.0, 9.0), app.viewport)
    assert sel_corr is not None and sel_corr.id == corr.id
    assert app.editor.resize_component(app.building, sel_corr, Rectangle(12.0, 7.5, 9.0, 4.0)) is True
    assert abs(corr.bounds.width - 9.0) <= 1e-4
    assert abs(corr.bounds.height - 4.0) <= 1e-4

    # Reject Corridor below min width (0.5m < 0.8m) and rollback
    assert app.editor.resize_component(app.building, sel_corr, Rectangle(12.0, 7.5, 9.0, 0.5)) is False
    assert abs(corr.bounds.height - 4.0) <= 1e-4

    # Resize Wall length and thickness
    sel_wall = app.editor.select_at_world_point(app.building, Point(7.0, 15.0), app.viewport)
    assert sel_wall is not None and sel_wall.id == wall.id
    assert app.editor.resize_component(app.building, sel_wall, Rectangle(4.0, 15.0, 10.0, 0.2), wall_thickness=0.35) is True
    assert abs(wall.segment.length - 10.0) <= 1e-4
    assert abs(wall.thickness - 0.35) <= 1e-4

    # Resize Room, Obstacle, SpawnRegion
    sel_obs = app.editor.select_at_world_point(app.building, Point(5.5, 7.5), app.viewport)
    assert app.editor.resize_component(app.building, sel_obs, Rectangle(5.0, 7.0, 2.0, 2.0)) is True
    assert abs(obs.bounds.width - 2.0) <= 1e-4

    sel_sr = app.editor.select_at_world_point(app.building, Point(9.0, 8.0), app.viewport)
    assert app.editor.resize_component(app.building, sel_sr, Rectangle(8.0, 7.0, 3.0, 3.0)) is True
    assert abs(sr.bounds.width - 3.0) <= 1e-4

    sel_room = app.editor.select_at_world_point(app.building, Point(4.5, 11.5), app.viewport)
    assert app.editor.resize_component(app.building, sel_room, Rectangle(4.0, 5.0, 8.0, 8.0)) is True
    assert abs(room.bounds.height - 8.0) <= 1e-4


def test_universal_scaling_all_four_families_uniform_nonuniform_and_reset():
    """Verify uniform/non-uniform scaling and reset across all 4 generated layout families."""
    for family in ("OpenHall", "Bottleneck", "CorridorNetwork", "MultiRoom"):
        app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
        assert app.editor.load_generated_family(family) is True
        orig_w, orig_h = app.building.width, app.building.height
        orig_doors = len(app.building.doorways)
        orig_exits = len(app.building.exits)

        # Uniform 120% scale
        assert app.editor.scale_selected(app.building, scale_pct=120.0, uniform=True) is True
        assert abs(app.building.width - orig_w * 1.2) <= 1e-3
        assert abs(app.building.height - orig_h * 1.2) <= 1e-3
        assert len(app.building.doorways) == orig_doors
        assert len(app.building.exits) == orig_exits
        app.building.validate()

        # Non-uniform scale (width x 1.1, height x 0.95)
        w_before = app.building.width
        assert app.editor.scale_selected(app.building, scale_x=1.1, scale_y=0.95, uniform=False) is True
        assert abs(app.building.width - w_before * 1.1) <= 1e-3
        app.building.validate()

        # Invalid tiny scale (below exit/doorway 0.8m min) -> rejected and rolled back
        w_cur = app.building.width
        assert app.editor.scale_selected(app.building, scale_pct=10.0, uniform=True) is False
        assert abs(app.building.width - w_cur) <= 1e-3

        # Reset to original dimensions
        assert app.editor.reset_selected_scale(app.building) is True
        assert abs(app.building.width - orig_w) <= 1e-3
        assert abs(app.building.height - orig_h) <= 1e-3


def test_five_generated_layouts_mixed_and_duplicate_families():
    """Verify 5+ generated layouts (all 4 families + duplicate OpenHall) can coexist,
    move independently, and scale independently without hitting a 2-layout cap."""
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(60.0, 45.0) is True

    placements = [
        ("layout:OpenHall", Point(8.0, 6.0)),
        ("layout:Bottleneck", Point(30.0, 6.0)),
        ("layout:CorridorNetwork", Point(10.0, 22.0)),
        ("layout:MultiRoom", Point(35.0, 22.0)),
        ("layout:OpenHall", Point(50.0, 8.0)),
    ]
    for fam, pt in placements:
        assert app.editor.start_palette_drag(fam, app.building, pt) is True
        assert app.editor.commit_compose(app.building) is True

    assert len(app.building.walkable_areas) == 1
    assert len(app.editor.staged_groups) == 4  # 1 committed + 4 staged = 5 generated layouts

    # Independently move and scale each staged group without affecting others
    for sg in app.editor.staged_groups:
        orig_x = sg.top_left.x
        assert app.editor.move_staged_group(app.building, sg.group_id, 1.0, 1.0) is True
        assert abs(sg.top_left.x - (orig_x + 1.0)) <= 1e-4

        orig_w = sg.group.width
        assert app.editor.scale_staged_group(app.building, sg.group_id, 1.05, 1.05, uniform=True) is True
        assert abs(sg.group.width - orig_w * 1.05) <= 1e-3

    app.building.validate()


def test_delete_staged_group_individual_components_and_cancel():
    """Verify Delete/Backspace shortcuts, confirmation, cancellation, and safe dependency cleanup."""
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(60.0, 45.0) is True

    assert app.editor.start_palette_drag("layout:OpenHall", app.building, Point(8.0, 6.0)) is True
    assert app.editor.commit_compose(app.building) is True
    assert app.editor.start_palette_drag("layout:MultiRoom", app.building, Point(30.0, 6.0)) is True
    assert app.editor.commit_compose(app.building) is True
    assert app.editor.start_palette_drag("layout:CorridorNetwork", app.building, Point(10.0, 24.0)) is True
    assert app.editor.commit_compose(app.building) is True
    assert len(app.editor.staged_groups) == 2

    # Select first staged group and press Delete -> prompts confirmation; Cancel leaves intact
    sg1 = app.editor.staged_groups[0]
    app.editor.selected_staged_group_id = sg1.group_id
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_DELETE}))
    assert app.editor._pending_delete_action is not None
    app.editor.cancel_pending_delete()
    assert len(app.editor.staged_groups) == 2

    # Confirm delete of sg1 -> removes only sg1, preserving sg2 and committed OpenHall
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_BACKSPACE}))
    assert app.editor.confirm_pending_delete() is True
    assert len(app.editor.staged_groups) == 1
    assert app.editor.staged_groups[0].group.name == "CorridorNetwork"
    assert len(app.building.walkable_areas) == 1

    # Add obstacle & room attached to OpenHall, then delete obstacle directly
    obs = app.editor.add_obstacle(app.building, Rectangle(2.0, 2.0, 1.5, 1.5))
    assert obs is not None
    obs_count_before = len(app.building.obstacles)
    app.editor.select_at_world_point(app.building, Point(2.5, 2.5), app.viewport)
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_DELETE}))
    assert len(app.building.obstacles) == obs_count_before - 1


def test_eight_resize_handles_drag_on_corridor_and_staged_group():
    """Verify mouse drag on side & corner resize handles for corridors and staged groups,
    plus invalid resize rollback and structural preservation."""
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(40.0, 30.0) is True

    # Create room + corridor
    room = app.editor.add_room(app.building, Rectangle(4.0, 8.0, 8.0, 6.0))
    assert room is not None
    corr = app.editor.add_corridor(app.building, Rectangle(12.0, 9.5, 6.0, 3.0), is_horizontal=True)
    assert corr is not None

    # Select corridor: must be resizable (NOT locked)
    sel = app.editor.select_at_world_point(app.building, Point(15.0, 11.0), app.viewport)
    assert sel is not None and sel.id == corr.id
    assert sel.is_resizable is True

    # Drag east ('e') side handle to extend corridor length from 6m to 9m
    handles = app.editor._get_resize_handles(corr.bounds, app.viewport)
    assert set(handles.keys()) == {"nw", "ne", "sw", "se", "n", "s", "w", "e"}
    e_px = handles["e"].center
    target_e = app.viewport.world_to_screen_point(Point(21.0, 11.0))
    target_px = (int(round(target_e[0])), int(round(target_e[1])))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": e_px}))
    app.handle_event(pygame.event.Event(pygame.MOUSEMOTION, {"pos": target_px, "rel": (0, 0), "buttons": (1, 0, 0)}))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, {"button": 1, "pos": target_px}))
    assert abs(corr.bounds.width - 9.0) <= 0.2

    # Drag south ('s') side handle to widen corridor from 3m to 4m
    handles2 = app.editor._get_resize_handles(corr.bounds, app.viewport)
    s_px = handles2["s"].center
    target_s = app.viewport.world_to_screen_point(Point(16.5, 13.5))
    target_s_px = (int(round(target_s[0])), int(round(target_s[1])))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": s_px}))
    app.handle_event(pygame.event.Event(pygame.MOUSEMOTION, {"pos": target_s_px, "rel": (0, 0), "buttons": (1, 0, 0)}))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, {"button": 1, "pos": target_s_px}))
    assert abs(corr.bounds.height - 4.0) <= 0.2

    # Stage a MultiRoom group and drag its 'se' corner handle
    assert app.editor.start_palette_drag("layout:MultiRoom", app.building, Point(30.0, 10.0)) is True
    assert app.editor.commit_compose(app.building) is True
    sg = app.editor.staged_groups[0]
    orig_w, orig_h = sg.group.width, sg.group.height
    sg_handles = app.editor._get_resize_handles(sg.bounds, app.viewport)
    se_px = sg_handles["se"].center
    target_se = app.viewport.world_to_screen_point(
        Point(sg.bounds.right + 2.0, sg.bounds.bottom + 1.5)
    )
    target_se_px = (int(round(target_se[0])), int(round(target_se[1])))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": se_px}))
    app.handle_event(pygame.event.Event(pygame.MOUSEMOTION, {"pos": target_se_px, "rel": (0, 0), "buttons": (1, 0, 0)}))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, {"button": 1, "pos": target_se_px}))
    assert sg.group.width > orig_w
    assert sg.group.height > orig_h
    assert len(sg.group.doorways) > 0
    assert len(sg.group.spawn_regions) > 0


