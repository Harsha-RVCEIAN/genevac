"""Phase 6 Interactive Exit and Doorway Controls.

Provides validated placement, movement, resizing, property editing, and
dependency-aware deletion for canonical `Exit` and `Doorway` objects.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Optional

from genevac.environment.generation.composer import GeometryComposer
from genevac.environment.geometry import (
    LineSegment,
    Point,
    Wall,
    segment_intersects_rect,
    segments_overlap,
)
from genevac.environment.models import Building, Doorway, Exit, WalkableArea
from genevac.visualization.auto_walls import _subtract_interval
from genevac.visualization.connection import _allocate_id, _split_walls_around_opening

EPSILON = 1e-6
MIN_PORTAL_WIDTH_M = 0.8
MAX_PORTAL_WIDTH_M = 10.0


@dataclass(frozen=True)
class ExitPlan:
    """Preview/validation plan for placing or moving an Exit."""

    is_valid: bool
    reason: str
    boundary: str = "bottom"
    segment: Optional[LineSegment] = None
    width: float = 2.0
    connected_area_id: str = ""


@dataclass(frozen=True)
class DoorwayPlan:
    """Preview/validation plan for placing or moving a Doorway."""

    is_valid: bool
    reason: str
    area_a_id: str = ""
    area_b_id: str = ""
    segment: Optional[LineSegment] = None
    width: float = 1.5


def _point_to_segment_dist(pt: Point, seg: LineSegment) -> float:
    vx = seg.end.x - seg.start.x
    vy = seg.end.y - seg.start.y
    wx = pt.x - seg.start.x
    wy = pt.y - seg.start.y
    len_sq = vx * vx + vy * vy
    if len_sq <= 1e-12:
        return pt.distance_to(seg.start)
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / len_sq))
    proj = Point(seg.start.x + t * vx, seg.start.y + t * vy)
    return pt.distance_to(proj)


def _all_ids(building: Building) -> set[str]:
    return (
        {a.id for a in building.walkable_areas}
        | {w.id for w in building.walls}
        | {d.id for d in building.doorways}
        | {e.id for e in building.exits}
        | {o.id for o in building.obstacles}
        | {s.id for s in building.spawn_regions}
    )


def _find_wall_free_gap(
    is_horiz: bool,
    coord: float,
    span_min: float,
    span_max: float,
    walls: list[Wall],
    portals: list,
    target_pos: float,
    exclude_id: Optional[str] = None,
) -> Optional[tuple[float, float]]:
    """Find a contiguous wall-free and portal-free interval containing/near `target_pos`."""
    intervals: list[tuple[float, float]] = [(span_min, span_max)]
    for w in walls:
        if is_horiz and math.isclose(w.start.y, coord, abs_tol=w.thickness + 1e-3) and math.isclose(
            w.end.y, coord, abs_tol=w.thickness + 1e-3
        ):
            intervals = _subtract_interval(intervals, min(w.start.x, w.end.x), max(w.start.x, w.end.x))
        elif (not is_horiz) and math.isclose(w.start.x, coord, abs_tol=w.thickness + 1e-3) and math.isclose(
            w.end.x, coord, abs_tol=w.thickness + 1e-3
        ):
            intervals = _subtract_interval(intervals, min(w.start.y, w.end.y), max(w.start.y, w.end.y))
    for p in portals:
        if p.id == exclude_id or p.segment is None:
            continue
        s = p.segment
        if is_horiz and math.isclose(s.start.y, coord, abs_tol=1e-4) and math.isclose(s.end.y, coord, abs_tol=1e-4):
            intervals = _subtract_interval(intervals, min(s.start.x, s.end.x), max(s.start.x, s.end.x))
        elif (not is_horiz) and math.isclose(s.start.x, coord, abs_tol=1e-4) and math.isclose(s.end.x, coord, abs_tol=1e-4):
            intervals = _subtract_interval(intervals, min(s.start.y, s.end.y), max(s.start.y, s.end.y))

    for gs, ge in intervals:
        if gs - 0.5 <= target_pos <= ge + 0.5 and (ge - gs) >= MIN_PORTAL_WIDTH_M - 1e-4:
            return (gs, ge)
    return None


def plan_exit_placement(
    building: Building,
    world_pt: Point,
    width: float = 2.0,
    snap_tol: float = 0.75,
    exclude_exit_id: Optional[str] = None,
    adaptive: bool = False,
) -> ExitPlan:
    """Plan and pre-check placing or moving an Exit near an exterior boundary."""
    w = float(width)
    if w < MIN_PORTAL_WIDTH_M - 1e-4 or w > MAX_PORTAL_WIDTH_M + 1e-4:
        return ExitPlan(False, f"Exit width must be between {MIN_PORTAL_WIDTH_M:.1f}m and {MAX_PORTAL_WIDTH_M:.1f}m")

    candidates = [
        ("left", abs(world_pt.x - 0.0)),
        ("right", abs(world_pt.x - building.width)),
        ("top", abs(world_pt.y - 0.0)),
        ("bottom", abs(world_pt.y - building.height)),
    ]
    boundary, dist = min(candidates, key=lambda c: c[1])
    if dist > snap_tol:
        return ExitPlan(False, "Exit must be placed on an exterior building boundary")

    is_horiz = boundary in ("top", "bottom")
    coord = 0.0 if boundary in ("left", "top") else (building.width if boundary == "right" else building.height)
    target_pos = world_pt.x if is_horiz else world_pt.y

    # Adaptive sizing: check matching WalkableArea span & wall-free gap
    if adaptive:
        for area in building.walkable_areas:
            ab = area.bounds
            on_edge = (
                (boundary == "left" and abs(ab.left) <= 1e-4)
                or (boundary == "right" and abs(ab.right - building.width) <= 1e-4)
                or (boundary == "top" and abs(ab.top) <= 1e-4)
                or (boundary == "bottom" and abs(ab.bottom - building.height) <= 1e-4)
            )
            if not on_edge:
                continue
            a_min, a_max = (ab.left, ab.right) if is_horiz else (ab.top, ab.bottom)
            if a_min - snap_tol <= target_pos <= a_max + snap_tol:
                gap = _find_wall_free_gap(
                    is_horiz, coord, a_min, a_max, building.walls, building.exits, target_pos, exclude_exit_id
                )
                if gap is not None and (gap[1] - gap[0]) < (a_max - a_min) - 1e-4 and (gap[1] - gap[0]) <= MAX_PORTAL_WIDTH_M:
                    w = gap[1] - gap[0]
                    target_pos = (gap[0] + gap[1]) / 2.0
                elif (a_max - a_min) < w and (a_max - a_min) >= MIN_PORTAL_WIDTH_M - 1e-4:
                    w = a_max - a_min
                    target_pos = (a_min + a_max) / 2.0
                break

    hw = w / 2.0
    if boundary in ("left", "right"):
        x = 0.0 if boundary == "left" else building.width
        cy = max(hw, min(building.height - hw, target_pos))
        if hw * 2.0 > building.height + 1e-4:
            return ExitPlan(False, "Exit width exceeds building height")
        seg = LineSegment(Point(x, cy - hw), Point(x, cy + hw))
    else:
        y = 0.0 if boundary == "top" else building.height
        cx = max(hw, min(building.width - hw, target_pos))
        if hw * 2.0 > building.width + 1e-4:
            return ExitPlan(False, "Exit width exceeds building width")
        seg = LineSegment(Point(cx - hw, y), Point(cx + hw, y))

    # Find walkable area containing this boundary segment
    conn_area: Optional[WalkableArea] = None
    for area in building.walkable_areas:
        ab = area.bounds
        if (
            ab.left - 1e-4 <= seg.start.x <= ab.right + 1e-4
            and ab.top - 1e-4 <= seg.start.y <= ab.bottom + 1e-4
            and ab.left - 1e-4 <= seg.end.x <= ab.right + 1e-4
            and ab.top - 1e-4 <= seg.end.y <= ab.bottom + 1e-4
        ):
            conn_area = area
            break
    if conn_area is None:
        return ExitPlan(False, "Exit must lie along a walkable area boundary")

    # Check overlap with existing exits or obstacles
    for ex in building.exits:
        if ex.id == exclude_exit_id or ex.segment is None:
            continue
        if segments_overlap(ex.segment, seg):
            return ExitPlan(False, f"Overlaps existing exit '{ex.id}'")
    for obs in building.obstacles:
        if segment_intersects_rect(seg, obs.bounds):
            return ExitPlan(False, f"Blocked by obstacle '{obs.id}'")

    return ExitPlan(True, f"Exit on {boundary} ({w:.1f}m)", boundary=boundary, segment=seg, width=w, connected_area_id=conn_area.id)


def add_exit_at(
    building: Building,
    world_pt: Point,
    validate_fn,
    width: float = 2.0,
    adaptive: bool = True,
) -> tuple[bool, str, Optional[Exit]]:
    """Add a validated Exit at `world_pt`, splitting any overlapping perimeter wall."""
    plan = plan_exit_placement(building, world_pt, width=width, adaptive=adaptive)
    if not plan.is_valid or plan.segment is None:
        return (False, f"Exit rejected: {plan.reason}", None)

    orig_exits = copy.deepcopy(building.exits)
    orig_walls = copy.deepcopy(building.walls)

    used_ids = _all_ids(building)
    ex_id = _allocate_id("exit", used_ids)
    ex = Exit(
        id=ex_id,
        segment=plan.segment,
        width=plan.width,
        boundary=plan.boundary,
        connected_area_id=plan.connected_area_id,
        is_open=True,
    )
    building.walls = _split_walls_around_opening(building.walls, plan.segment, used_ids)
    building.exits.append(ex)

    err = validate_fn(building)
    if err is not None:
        building.exits = orig_exits
        building.walls = orig_walls
        return (False, f"Exit rejected: {err}", None)
    return (True, f"Added {ex.id} on {ex.boundary} ({ex.width:.1f}m)", ex)


def move_exit(
    building: Building,
    exit_id: str,
    target_world_pt: Point,
    validate_fn,
) -> tuple[bool, str]:
    """Move an existing Exit along a valid exterior boundary with full rollback."""
    ex = building.get_exit(exit_id)
    if ex is None:
        return (False, f"Exit '{exit_id}' not found")

    plan = plan_exit_placement(building, target_world_pt, width=ex.width, exclude_exit_id=ex.id)
    if not plan.is_valid or plan.segment is None:
        return (False, f"Move exit rejected: {plan.reason}")

    orig_exits = copy.deepcopy(building.exits)
    orig_walls = copy.deepcopy(building.walls)
    used_ids = _all_ids(building)

    ex.boundary = plan.boundary
    ex.segment = plan.segment
    ex.position = (plan.segment.midpoint.x, plan.segment.midpoint.y)
    ex.connected_area_id = plan.connected_area_id
    building.walls = _split_walls_around_opening(building.walls, plan.segment, used_ids)

    err = validate_fn(building)
    if err is not None:
        building.exits = orig_exits
        building.walls = orig_walls
        return (False, f"Move exit rejected: {err}")
    return (True, f"Moved {ex.id} along {ex.boundary}")


def resize_exit(
    building: Building,
    exit_id: str,
    new_width: float,
    validate_fn,
) -> tuple[bool, str]:
    """Resize an existing Exit opening width around its midpoint with full rollback."""
    ex = building.get_exit(exit_id)
    if ex is None or ex.segment is None:
        return (False, f"Exit '{exit_id}' not found")
    mid = ex.segment.midpoint
    plan = plan_exit_placement(building, mid, width=new_width, exclude_exit_id=ex.id)
    if not plan.is_valid or plan.segment is None:
        return (False, f"Resize exit rejected: {plan.reason}")

    orig_exits = copy.deepcopy(building.exits)
    orig_walls = copy.deepcopy(building.walls)
    used_ids = _all_ids(building)

    ex.width = plan.width
    ex.segment = plan.segment
    ex.position = (plan.segment.midpoint.x, plan.segment.midpoint.y)
    building.walls = _split_walls_around_opening(building.walls, plan.segment, used_ids)

    err = validate_fn(building)
    if err is not None:
        building.exits = orig_exits
        building.walls = orig_walls
        return (False, f"Resize exit rejected: {err}")
    return (True, f"Resized {ex.id} to {ex.width:.1f}m")


def toggle_exit_open(building: Building, exit_id: str, validate_fn) -> tuple[bool, str]:
    """Toggle `is_open` on an Exit and validate building egress reachability."""
    ex = building.get_exit(exit_id)
    if ex is None:
        return (False, f"Exit '{exit_id}' not found")
    old_state = ex.is_open
    ex.is_open = not old_state
    err = validate_fn(building)
    if err is not None:
        ex.is_open = old_state
        return (False, f"Toggle exit rejected: {err}")
    return (True, f"{ex.id} is now {'OPEN' if ex.is_open else 'CLOSED'}")


def plan_doorway_placement(
    building: Building,
    world_pt: Point,
    width: float = 1.5,
    snap_tol: float = 0.75,
    exclude_doorway_id: Optional[str] = None,
    restrict_areas: Optional[tuple[str, str]] = None,
    adaptive: bool = False,
) -> DoorwayPlan:
    """Plan and pre-check placing or moving a Doorway on a shared area boundary."""
    w = float(width)
    if w < MIN_PORTAL_WIDTH_M - 1e-4 or w > MAX_PORTAL_WIDTH_M + 1e-4:
        return DoorwayPlan(False, f"Doorway width must be between {MIN_PORTAL_WIDTH_M:.1f}m and {MAX_PORTAL_WIDTH_M:.1f}m")

    best: Optional[tuple[float, WalkableArea, WalkableArea, LineSegment]] = None
    areas = building.walkable_areas
    for i in range(len(areas)):
        for j in range(i + 1, len(areas)):
            a, b = areas[i], areas[j]
            if restrict_areas is not None and {a.id, b.id} != set(restrict_areas):
                continue
            shared = GeometryComposer.compute_shared_boundary(a.bounds, b.bounds)
            if shared is None or shared.length < MIN_PORTAL_WIDTH_M - 1e-4:
                continue
            d = _point_to_segment_dist(world_pt, shared)
            if d <= snap_tol and (best is None or d < best[0]):
                best = (d, a, b, shared)

    if best is None:
        return DoorwayPlan(False, "Doorway must be placed on a shared boundary between two walkable areas")

    _, area_a, area_b, shared = best
    is_vert = math.isclose(shared.start.x, shared.end.x, abs_tol=1e-4)
    coord = shared.start.x if is_vert else shared.start.y
    s_min = min(shared.start.y, shared.end.y) if is_vert else min(shared.start.x, shared.end.x)
    s_max = max(shared.start.y, shared.end.y) if is_vert else max(shared.start.x, shared.end.x)
    target_pos = world_pt.y if is_vert else world_pt.x

    if adaptive:
        gap = _find_wall_free_gap(
            not is_vert, coord, s_min, s_max, building.walls, building.doorways, target_pos, exclude_doorway_id
        )
        if gap is not None and (gap[1] - gap[0]) < shared.length - 1e-4 and (gap[1] - gap[0]) <= MAX_PORTAL_WIDTH_M:
            w = gap[1] - gap[0]
            target_pos = (gap[0] + gap[1]) / 2.0
        elif shared.length <= 4.0 and (gap is not None and abs((gap[1] - gap[0]) - shared.length) <= 1e-4):
            w = shared.length
            target_pos = (s_min + s_max) / 2.0
        elif shared.length < w and shared.length >= MIN_PORTAL_WIDTH_M - 1e-4:
            w = shared.length
            target_pos = (s_min + s_max) / 2.0

    if w > shared.length + 1e-4:
        return DoorwayPlan(False, f"Doorway width {w:.1f}m exceeds shared boundary {shared.length:.1f}m")

    hw = w / 2.0
    if is_vert:
        cy = max(s_min + hw, min(s_max - hw, target_pos))
        seg = LineSegment(Point(shared.start.x, cy - hw), Point(shared.start.x, cy + hw))
    else:
        cx = max(s_min + hw, min(s_max - hw, target_pos))
        seg = LineSegment(Point(cx - hw, shared.start.y), Point(cx + hw, shared.start.y))

    for d in building.doorways:
        if d.id == exclude_doorway_id:
            continue
        if segments_overlap(d.segment, seg):
            return DoorwayPlan(False, f"Overlaps existing doorway '{d.id}'")
    for obs in building.obstacles:
        if segment_intersects_rect(seg, obs.bounds):
            return DoorwayPlan(False, f"Blocked by obstacle '{obs.id}'")

    return DoorwayPlan(
        True,
        f"Doorway {area_a.id}<->{area_b.id} ({w:.1f}m)",
        area_a_id=area_a.id,
        area_b_id=area_b.id,
        segment=seg,
        width=w,
    )


def add_doorway_at(
    building: Building,
    world_pt: Point,
    validate_fn,
    width: float = 1.5,
    adaptive: bool = True,
) -> tuple[bool, str, Optional[Doorway]]:
    """Add a validated Doorway at `world_pt`, splitting walls and updating connectivity."""
    plan = plan_doorway_placement(building, world_pt, width=width, adaptive=adaptive)
    if not plan.is_valid or plan.segment is None:
        return (False, f"Doorway rejected: {plan.reason}", None)

    orig_doors = copy.deepcopy(building.doorways)
    orig_walls = copy.deepcopy(building.walls)
    orig_conn = {a.id: list(a.connected_area_ids) for a in building.walkable_areas}

    used_ids = _all_ids(building)
    door_id = _allocate_id("door", used_ids)
    door = Doorway(
        id=door_id,
        connected_area_ids=(plan.area_a_id, plan.area_b_id),
        segment=plan.segment,
        width=plan.width,
    )
    area_a = building.get_walkable_area(plan.area_a_id)
    area_b = building.get_walkable_area(plan.area_b_id)
    if area_a and area_b:
        if area_b.id not in area_a.connected_area_ids:
            area_a.connected_area_ids.append(area_b.id)
        if area_a.id not in area_b.connected_area_ids:
            area_b.connected_area_ids.append(area_a.id)

    building.walls = _split_walls_around_opening(building.walls, plan.segment, used_ids)
    building.doorways.append(door)

    err = validate_fn(building)
    if err is not None:
        building.doorways = orig_doors
        building.walls = orig_walls
        for a in building.walkable_areas:
            a.connected_area_ids = orig_conn[a.id]
        return (False, f"Doorway rejected: {err}", None)
    return (True, f"Added {door.id} ({door.width:.1f}m)", door)


def move_doorway(
    building: Building,
    doorway_id: str,
    target_world_pt: Point,
    validate_fn,
) -> tuple[bool, str]:
    """Slide an existing Doorway along its shared boundary with full rollback."""
    door = building.get_doorway(doorway_id)
    if door is None:
        return (False, f"Doorway '{doorway_id}' not found")

    plan = plan_doorway_placement(
        building,
        target_world_pt,
        width=door.width,
        exclude_doorway_id=door.id,
        restrict_areas=door.connected_area_ids,
    )
    if not plan.is_valid or plan.segment is None:
        return (False, f"Move doorway rejected: {plan.reason}")

    orig_doors = copy.deepcopy(building.doorways)
    orig_walls = copy.deepcopy(building.walls)
    used_ids = _all_ids(building)

    door.segment = plan.segment
    building.walls = _split_walls_around_opening(building.walls, plan.segment, used_ids)

    err = validate_fn(building)
    if err is not None:
        building.doorways = orig_doors
        building.walls = orig_walls
        return (False, f"Move doorway rejected: {err}")
    return (True, f"Moved {door.id}")


def resize_doorway(
    building: Building,
    doorway_id: str,
    new_width: float,
    validate_fn,
) -> tuple[bool, str]:
    """Resize an existing Doorway opening width along its shared boundary with full rollback."""
    door = building.get_doorway(doorway_id)
    if door is None:
        return (False, f"Doorway '{doorway_id}' not found")

    plan = plan_doorway_placement(
        building,
        door.segment.midpoint,
        width=new_width,
        exclude_doorway_id=door.id,
        restrict_areas=door.connected_area_ids,
    )
    if not plan.is_valid or plan.segment is None:
        return (False, f"Resize doorway rejected: {plan.reason}")

    orig_doors = copy.deepcopy(building.doorways)
    orig_walls = copy.deepcopy(building.walls)
    used_ids = _all_ids(building)

    door.width = plan.width
    door.segment = plan.segment
    building.walls = _split_walls_around_opening(building.walls, plan.segment, used_ids)

    err = validate_fn(building)
    if err is not None:
        building.doorways = orig_doors
        building.walls = orig_walls
        return (False, f"Resize doorway rejected: {err}")
    return (True, f"Resized {door.id} to {door.width:.1f}m")


def delete_doorway(building: Building, doorway_id: str, validate_fn) -> tuple[bool, str]:
    """Safely delete a Doorway, preserving or cleaning connectivity with rollback."""
    door = building.get_doorway(doorway_id)
    if door is None:
        return (False, f"Doorway '{doorway_id}' not found")

    orig_doors = copy.deepcopy(building.doorways)
    orig_conn = {a.id: list(a.connected_area_ids) for a in building.walkable_areas}

    building.doorways = [d for d in building.doorways if d.id != doorway_id]

    # If no remaining doorway connects (area_a, area_b) and a wall lies on their shared boundary,
    # remove the graph edge so LayoutValidator checks if an alternate route still exists.
    a_id, b_id = door.connected_area_ids
    other_door = any(d.connects(a_id, b_id) for d in building.doorways)
    if not other_door:
        area_a = building.get_walkable_area(a_id)
        area_b = building.get_walkable_area(b_id)
        if area_a and area_b:
            shared = GeometryComposer.compute_shared_boundary(area_a.bounds, area_b.bounds)
            has_wall = shared is not None and any(segments_overlap(w.segment, shared) for w in building.walls)
            if has_wall:
                if b_id in area_a.connected_area_ids:
                    area_a.connected_area_ids.remove(b_id)
                if a_id in area_b.connected_area_ids:
                    area_b.connected_area_ids.remove(a_id)

    err = validate_fn(building)
    if err is not None:
        building.doorways = orig_doors
        for a in building.walkable_areas:
            a.connected_area_ids = orig_conn[a.id]
        return (False, f"Delete doorway rejected: {err}")
    return (True, f"Deleted {doorway_id}")
