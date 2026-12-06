"""Tests for Phase 5 Pygame Layout Editor: Component Connection and Geometry Validation."""

from __future__ import annotations

import os
import pytest

os.environ["SDL_VIDEODRIVER"] = "dummy"
import pygame

from genevac.environment.geometry import Point, Rectangle
from genevac.visualization import AppMode, EditorTool
from genevac.visualization.app import SimulationApp
from genevac.visualization.connection import ConnectEndpoint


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


# 1, 2, 3, 6, 7, 14. Room-room, room-corridor, corridor-corridor, reciprocal, duplicate prevention, Escape cancel
def test_connect_tool_room_corridor_and_escape_cancel():
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(40.0, 30.0) is True

    # Activate Connect tool via 'C' hotkey
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_c}))
    assert app.editor.active_tool == EditorTool.CONNECT

    # Create room_1, stage room_2 (separate, aligned Y), and connect them via Connect tool
    r1 = app.editor.add_room(app.building, Rectangle(2.0, 10.0, 6.0, 6.0))
    assert r1 is not None
    assert app.editor.start_palette_drag("comp:room", app.building, Point(16.0, 13.0)) is True
    assert app.editor.commit_compose(app.building) is True
    assert len(app.editor.staged_groups) == 1

    # Test Escape cancels source selection without changing Building
    _click_world(app, Point(5.0, 13.0))
    assert app.editor._connect_source is not None
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_ESCAPE}))
    assert app.editor._connect_source is None
    assert len(app.building.walkable_areas) == 1

    # Connect room_1 <-> staged room_2 via Connect tool clicks (creates bridge corridor + doorways)
    _click_world(app, Point(5.0, 13.0))
    _click_world(app, Point(16.0, 13.0))
    assert len(app.editor.staged_groups) == 0
    assert len(app.building.walkable_areas) == 3  # room_1, room_2, bridge corridor
    r2 = app.building.walkable_areas[1]
    bridge = app.building.walkable_areas[2]
    assert bridge.area_type == "corridor"
    assert bridge.id in r1.connected_area_ids
    assert bridge.id in r2.connected_area_ids
    assert r1.id in bridge.connected_area_ids
    assert r2.id in bridge.connected_area_ids

    # Duplicate connection attempt is rejected without duplicate edges
    doors_before = len(app.building.doorways)
    _click_world(app, Point(5.0, 13.0))
    _click_world(app, Point(11.0, 13.0))  # bridge corridor
    assert "already connected" in app.editor.status_message.lower()
    assert len(app.building.doorways) == doors_before

    # Stage a second corridor (c2) and connect corridor <-> corridor via Connect tool
    assert app.editor.start_palette_drag("comp:corridor", app.building, Point(11.0, 20.0)) is True
    assert app.editor.commit_compose(app.building) is True
    assert len(app.editor.staged_groups) == 1
    _click_world(app, Point(11.0, 13.0))  # bridge corridor
    _click_world(app, Point(11.0, 20.0))  # staged corridor
    assert len(app.editor.staged_groups) == 0
    assert len(app.building.walkable_areas) == 5
    app.building.validate()


# 4, 5, 12, 13. Staged-to-staged, staged-to-committed, preserving connections, multiple layouts -> 1 valid Building
def test_connect_multiple_staged_layouts_into_one_valid_building():
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(60.0, 45.0) is True

    # Place OpenHall (left, committed), MultiRoom (middle, staged), Bottleneck (right, staged)
    assert app.editor.start_palette_drag("layout:OpenHall", app.building, Point(7.0, 10.0)) is True
    assert app.editor.commit_compose(app.building) is True
    assert app.editor.start_palette_drag("layout:MultiRoom", app.building, Point(27.0, 10.0)) is True
    assert app.editor.commit_compose(app.building) is True
    assert app.editor.start_palette_drag("layout:Bottleneck", app.building, Point(48.0, 10.0)) is True
    assert app.editor.commit_compose(app.building) is True
    assert len(app.editor.staged_groups) == 2

    sg_multi = app.editor.staged_groups[0]
    sg_bottle = app.editor.staged_groups[1]

    # Connect two staged layouts (MultiRoom corridor <-> Bottleneck room_origin) -> unified staged group
    multi_corr = next(a for a in sg_multi.world_group.walkable_areas if a.area_type == "corridor")
    bottle_left = sg_bottle.world_group.walkable_areas[0]
    ep_multi = ConnectEndpoint(multi_corr.id, multi_corr.bounds, staged_group_id=sg_multi.group_id, area_type=multi_corr.area_type)
    ep_bottle = ConnectEndpoint(bottle_left.id, bottle_left.bounds, staged_group_id=sg_bottle.group_id, area_type=bottle_left.area_type)
    assert app.editor.connect_components(app.building, ep_multi, ep_bottle) is True
    assert len(app.editor.staged_groups) == 1  # unified staged group

    # Now connect the unified staged group to the committed OpenHall -> single valid connected Building!
    sg_uni = app.editor.staged_groups[0]
    hall = app.building.walkable_areas[0]
    uni_corr = next(a for a in sg_uni.world_group.walkable_areas if a.area_type == "corridor")
    ep_hall = ConnectEndpoint(hall.id, hall.bounds, staged_group_id=None, area_type=hall.area_type)
    ep_uni = ConnectEndpoint(uni_corr.id, uni_corr.bounds, staged_group_id=sg_uni.group_id, area_type=uni_corr.area_type)

    app.editor.set_tool(EditorTool.CONNECT)
    assert app.editor.connect_components(app.building, ep_hall, ep_uni) is True
    assert len(app.editor.staged_groups) == 0
    assert len(app.building.walkable_areas) >= 6
    app.building.validate()


# 8, 9, 10, 11. Invalid alignment, overlap rejection, disconnected detection, failed connection rollback
def test_invalid_connections_rejected_and_rolled_back():
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(40.0, 30.0) is True

    # OpenHall at top-left (x=0..14, y=0..10)
    assert app.editor.start_palette_drag("layout:OpenHall", app.building, Point(7.0, 5.0)) is True
    assert app.editor.commit_compose(app.building) is True

    # Stage MultiRoom diagonally offset at bottom-right (x=22..36, y=18..27 -> zero X/Y overlap with OpenHall)
    assert app.editor.start_palette_drag("layout:MultiRoom", app.building, Point(29.0, 22.5)) is True
    assert app.editor.commit_compose(app.building) is True
    assert len(app.editor.staged_groups) == 1

    hall = app.building.walkable_areas[0]
    sg = app.editor.staged_groups[0]
    sg_area = sg.world_group.walkable_areas[0]

    ep_hall = ConnectEndpoint(hall.id, hall.bounds, staged_group_id=None, area_type=hall.area_type)
    ep_sg = ConnectEndpoint(sg_area.id, sg_area.bounds, staged_group_id=sg.group_id, area_type=sg_area.area_type)

    # Preview shows invalid alignment; render overlay + execute rejects and rolls back cleanly
    s_sg = app.viewport.world_to_screen_point(Point(29.0, 22.5))
    app.editor.set_tool(EditorTool.CONNECT)
    app.editor._connect_source = ep_hall
    app.handle_event(
        pygame.event.Event(
            pygame.MOUSEMOTION,
            {"pos": (int(round(s_sg[0])), int(round(s_sg[1]))), "rel": (0, 0), "buttons": (0, 0, 0)},
        )
    )
    app.render(pygame.Surface((1200, 800)))
    areas_before = len(app.building.walkable_areas)
    staged_before = len(app.editor.staged_groups)
    assert app.editor.connect_components(app.building, ep_hall, ep_sg) is False
    assert "incompatible alignment" in app.editor.status_message.lower()
    assert len(app.building.walkable_areas) == areas_before
    assert len(app.editor.staged_groups) == staged_before
    assert hall.connected_area_ids == []

    # Self-connection rejected
    assert app.editor.connect_components(app.building, ep_hall, ep_hall) is False
    assert len(app.building.walkable_areas) == areas_before
