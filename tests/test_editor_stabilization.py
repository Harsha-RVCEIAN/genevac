"""Pre-Phase 8 Stabilization regression tests."""

from __future__ import annotations

import json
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


def test_toolbar_fits_without_overflow_on_smaller_windows():
    """Verify adaptive toolbar sizing keeps all buttons inside toolbar_rect at 1024x700 and 800x600."""
    for w, h in ((1200, 800), (1024, 700), (800, 600)):
        app = SimulationApp(initial_mode=AppMode.EDITOR, width=w, height=h)
        tb = app.editor.toolbar_rect
        btns = app.editor.buttons
        for i, b in enumerate(btns):
            assert tb.contains(b.rect), f"Button {b.action_id} overflowed at {w}x{h}: {b.rect} vs {tb}"
            for b2 in btns[i + 1 :]:
                assert not b.rect.colliderect(b2.rect), f"Buttons overlapped at {w}x{h}"


def test_portal_move_and_delete_heals_auto_walls():
    """Verify moving or deleting an Exit heals the previous wall_auto_* opening."""
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(40.0, 30.0) is True
    r1 = app.editor.add_room(app.building, Rectangle(0.0, 0.0, 12.0, 8.0))
    assert r1 is not None
    ex = app.editor.add_exit(app.building, Point(4.0, 0.0), width=2.0)
    assert ex is not None
    old_seg = ex.segment

    # Move exit along top edge to x=8.0 -> old gap [3.0, 5.0] must now be covered by a wall_auto_*
    assert app.editor.move_exit(app.building, ex.id, Point(8.0, 0.0)) is True
    assert any(
        w.id.startswith("wall_auto_") and segments_overlap(w.segment, old_seg)
        for w in app.building.walls
    )

    # Delete exit -> new gap [7.0, 9.0] also healed
    new_seg = ex.segment
    app.editor.selected_entity = app.editor.selected_entity
    assert app.editor.delete_selected(app.building, confirm=True) is True
    assert any(
        w.id.startswith("wall_auto_") and segments_overlap(w.segment, new_seg)
        for w in app.building.walls
    )


def test_mode_switch_cancels_active_editor_drag_and_rejects_staged_id_collisions(tmp_path):
    """Verify switching Editor->Simulation cancels active drags, and duplicate IDs in JSON are rejected."""
    app = SimulationApp(initial_mode=AppMode.EDITOR, width=1200, height=800)
    assert app.editor.load_blank_canvas(40.0, 30.0) is True
    assert app.editor.start_palette_drag("comp:room", app.building, Point(20.0, 15.0)) is True
    assert app.editor._drag_mode == "compose"

    app.set_mode(AppMode.SIMULATION)
    assert app.editor._drag_mode is None
    app.set_mode(AppMode.EDITOR)
    assert app.mode == AppMode.EDITOR

    # Duplicate ID between building and staged_groups in JSON must be rejected
    app.editor.add_room(app.building, Rectangle(2.0, 2.0, 8.0, 6.0))
    app.editor.start_palette_drag("layout:OpenHall", app.building, Point(25.0, 15.0))
    app.editor.commit_compose(app.building)
    path = tmp_path / "dup_ids.json"
    app.editor.save_layout_as(app.building, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["staged_groups"][0]["walkable_areas"][0]["id"] = app.building.walkable_areas[0].id
    path.write_text(json.dumps(data), encoding="utf-8")

    assert app.editor.load_custom_layout(path) is False
    assert "duplicate" in app.editor.status_message.lower()
