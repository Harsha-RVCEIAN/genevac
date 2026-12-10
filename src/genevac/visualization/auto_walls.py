"""Phase 6.5 Automatic Wall Generation along exposed WalkableArea boundaries.

Deterministically and idempotently generates `wall_auto_*` Wall segments along
exposed WalkableArea perimeters, preserving manual walls, generator walls,
Doorways, and Exits without creating duplicates or overlaps.
"""

from __future__ import annotations

import copy
import math
from typing import Optional

from genevac.environment.geometry import (
    LineSegment,
    Point,
    Wall,
    WallAlignment,
    WallType,
    rectangles_intersect,
)
from genevac.environment.models import Building, Doorway, Exit, WalkableArea
from genevac.visualization.composition import StagedGroup

AUTO_WALL_PREFIX = "wall_auto_"
EPS = 1e-4


def _subtract_interval(
    intervals: list[tuple[float, float]], cut_start: float, cut_end: float
) -> list[tuple[float, float]]:
    """Subtract [cut_start, cut_end] from a sorted list of 1D intervals."""
    if cut_end <= cut_start + EPS:
        return intervals
    out: list[tuple[float, float]] = []
    for s, e in intervals:
        if cut_end <= s + EPS or cut_start >= e - EPS:
            out.append((s, e))
        else:
            if cut_start - s > EPS:
                out.append((s, cut_start))
            if e - cut_end > EPS:
                out.append((cut_end, e))
    return out


def _generate_walls_for_containers(
    width: float,
    height: float,
    walkable_areas: list[WalkableArea],
    existing_walls: list[Wall],
    doorways: list[Doorway],
    exits: list[Exit],
    thickness: float = 0.2,
    prefix: str = AUTO_WALL_PREFIX,
) -> list[Wall]:
    """Compute exposed-boundary auto-walls for a Building or StagedGroup."""
    preserved_walls = [w for w in existing_walls if not w.id.startswith(AUTO_WALL_PREFIX)]
    used_ids = {w.id for w in preserved_walls}

    # Track emitted (is_horiz, coord, s_min, s_max) to prevent duplicates across areas
    emitted: list[tuple[bool, float, float, float]] = []
    new_auto_walls: list[Wall] = []
    auto_idx = 1

    def _next_auto_id() -> str:
        nonlocal auto_idx
        while f"{prefix}{auto_idx}" in used_ids:
            auto_idx += 1
        wid = f"{prefix}{auto_idx}"
        used_ids.add(wid)
        return wid

    for area in walkable_areas:
        b = area.bounds
        edges = [
            # (is_horiz, coord, span_min, span_max, side_tag)
            (True, b.top, b.left, b.right, "top"),
            (True, b.bottom, b.left, b.right, "bottom"),
            (False, b.left, b.top, b.bottom, "left"),
            (False, b.right, b.top, b.bottom, "right"),
        ]
        for is_horiz, coord, span_min, span_max, side_tag in edges:
            intervals = [(span_min, span_max)]

            # 1. Subtract shared boundaries with any adjacent WalkableArea
            for other in walkable_areas:
                if other.id == area.id:
                    continue
                ob = other.bounds
                if is_horiz:
                    if math.isclose(coord, ob.top, abs_tol=EPS) or math.isclose(coord, ob.bottom, abs_tol=EPS):
                        intervals = _subtract_interval(intervals, max(span_min, ob.left), min(span_max, ob.right))
                else:
                    if math.isclose(coord, ob.left, abs_tol=EPS) or math.isclose(coord, ob.right, abs_tol=EPS):
                        intervals = _subtract_interval(intervals, max(span_min, ob.top), min(span_max, ob.bottom))

            # 2. Subtract Doorway & Exit openings
            for portal in (*doorways, *exits):
                seg = portal.segment
                if seg is None:
                    continue
                if is_horiz and math.isclose(seg.start.y, coord, abs_tol=EPS) and math.isclose(seg.end.y, coord, abs_tol=EPS):
                    intervals = _subtract_interval(
                        intervals, min(seg.start.x, seg.end.x), max(seg.start.x, seg.end.x)
                    )
                elif (not is_horiz) and math.isclose(seg.start.x, coord, abs_tol=EPS) and math.isclose(seg.end.x, coord, abs_tol=EPS):
                    intervals = _subtract_interval(
                        intervals, min(seg.start.y, seg.end.y), max(seg.start.y, seg.end.y)
                    )

            # 3. Subtract existing preserved (manual/generator) walls on this line
            for w in preserved_walls:
                if is_horiz and math.isclose(w.start.y, coord, abs_tol=w.thickness + 1e-3) and math.isclose(w.end.y, coord, abs_tol=w.thickness + 1e-3):
                    intervals = _subtract_interval(intervals, min(w.start.x, w.end.x), max(w.start.x, w.end.x))
                elif (not is_horiz) and math.isclose(w.start.x, coord, abs_tol=w.thickness + 1e-3) and math.isclose(w.end.x, coord, abs_tol=w.thickness + 1e-3):
                    intervals = _subtract_interval(intervals, min(w.start.y, w.end.y), max(w.start.y, w.end.y))

            # 4. Subtract already emitted auto walls on this line
            for e_h, e_c, e_min, e_max in emitted:
                if e_h == is_horiz and math.isclose(e_c, coord, abs_tol=EPS):
                    intervals = _subtract_interval(intervals, e_min, e_max)

            for s_min, s_max in intervals:
                if s_max - s_min < 0.1:
                    continue
                if is_horiz:
                    start = Point(s_min, coord)
                    end = Point(s_max, coord)
                    if coord <= EPS:
                        wtype, align = WallType.EXTERIOR, WallAlignment.POSITIVE
                    elif abs(coord - height) <= EPS:
                        wtype, align = WallType.EXTERIOR, WallAlignment.NEGATIVE
                    elif side_tag == "top":
                        wtype = WallType.INTERIOR
                        align = WallAlignment.NEGATIVE if coord >= thickness - EPS else WallAlignment.POSITIVE
                    else:
                        wtype = WallType.INTERIOR
                        align = WallAlignment.POSITIVE if coord + thickness <= height + EPS else WallAlignment.NEGATIVE
                else:
                    start = Point(coord, s_min)
                    end = Point(coord, s_max)
                    if coord <= EPS:
                        wtype, align = WallType.EXTERIOR, WallAlignment.POSITIVE
                    elif abs(coord - width) <= EPS:
                        wtype, align = WallType.EXTERIOR, WallAlignment.NEGATIVE
                    elif side_tag == "left":
                        wtype = WallType.INTERIOR
                        align = WallAlignment.NEGATIVE if coord >= thickness - EPS else WallAlignment.POSITIVE
                    else:
                        wtype = WallType.INTERIOR
                        align = WallAlignment.POSITIVE if coord + thickness <= width + EPS else WallAlignment.NEGATIVE

                wall = Wall(
                    id=_next_auto_id(),
                    start=start,
                    end=end,
                    thickness=thickness,
                    wall_type=wtype,
                    alignment=align,
                )
                new_auto_walls.append(wall)
                emitted.append((is_horiz, coord, s_min, s_max))

    return preserved_walls + new_auto_walls


def regenerate_auto_walls(
    building: Building,
    validate_fn=None,
    thickness: float = 0.2,
) -> tuple[bool, str, int]:
    """Regenerate `wall_auto_*` walls on `building` with rollback on validation failure.

    Returns `(success, message, auto_wall_count)`.
    """
    orig_walls = copy.deepcopy(building.walls)
    updated_walls = _generate_walls_for_containers(
        width=building.width,
        height=building.height,
        walkable_areas=building.walkable_areas,
        existing_walls=building.walls,
        doorways=building.doorways,
        exits=building.exits,
        thickness=thickness,
    )
    # Filter out any auto-wall whose footprint would collide with an obstacle
    safe_walls: list[Wall] = []
    for w in updated_walls:
        if w.id.startswith(AUTO_WALL_PREFIX) and any(
            rectangles_intersect(w.footprint, obs.bounds) for obs in building.obstacles
        ):
            continue
        safe_walls.append(w)

    building.walls = safe_walls
    err = validate_fn(building) if validate_fn is not None else None
    if err is None and validate_fn is None:
        try:
            building.validate()
        except Exception as exc:
            err = str(exc)

    if err is not None:
        building.walls = orig_walls
        return (False, f"Auto-wall generation rejected: {err}", 0)

    count = sum(1 for w in building.walls if w.id.startswith(AUTO_WALL_PREFIX))
    return (True, f"Generated {count} perimeter wall(s)", count)


def regenerate_auto_walls_for_staged_group(
    sg: StagedGroup,
    thickness: float = 0.2,
) -> int:
    """Regenerate `wall_auto_*` walls inside a StagedGroup's local geometry."""
    g = sg.group
    prefix = f"{AUTO_WALL_PREFIX}{sg.group_id}_"
    g.walls = _generate_walls_for_containers(
        width=g.width,
        height=g.height,
        walkable_areas=g.walkable_areas,
        existing_walls=g.walls,
        doorways=g.doorways,
        exits=g.exits,
        thickness=thickness,
        prefix=prefix,
    )
    return sum(1 for w in g.walls if w.id.startswith(AUTO_WALL_PREFIX))
