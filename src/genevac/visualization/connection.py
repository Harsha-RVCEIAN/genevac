"""Phase 5 Component Connection & Geometry Validation logic.

Reuses canonical Building, WalkableArea, Wall, Doorway, Exit, Obstacle, SpawnRegion,
and GeometryComposer primitives without introducing duplicate geometry models.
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
    Rectangle,
    Wall,
    WallAlignment,
    WallType,
    rectangles_intersect,
    segment_intersects_rect,
    segments_overlap,
)
from genevac.environment.models import Building, Doorway, Exit, WalkableArea
from genevac.visualization.composition import (
    CompositionGroup,
    StagedGroup,
    all_used_ids,
    validate_staged_group,
)

EPSILON = 1e-6
MIN_CONNECTION_WIDTH_M = 0.8
MIN_BRIDGE_LENGTH_M = 1.0


@dataclass(frozen=True)
class ConnectEndpoint:
    """Identifies a connectable WalkableArea in either committed Building or a StagedGroup."""

    area_id: str
    bounds: Rectangle
    staged_group_id: Optional[str] = None
    area_type: str = "room"

    @property
    def label(self) -> str:
        if self.staged_group_id:
            return f"{self.staged_group_id}:{self.area_id}"
        return self.area_id


@dataclass(frozen=True)
class ConnectionPlan:
    """Computed geometric plan for connecting two endpoints."""

    is_valid: bool
    mode: str  # "shared_boundary", "bridge_corridor", or "invalid"
    reason: str
    shared_segment: Optional[LineSegment] = None
    bridge_rect: Optional[Rectangle] = None
    doorway_width: float = 1.5


def find_connect_endpoint_at(
    building: Building,
    staged_groups: list[StagedGroup],
    world_pt: Point,
) -> Optional[ConnectEndpoint]:
    """Find a connectable WalkableArea at `world_pt` in committed Building or staged groups."""
    for area in reversed(building.walkable_areas):
        if area.bounds.contains_point(world_pt):
            return ConnectEndpoint(
                area_id=area.id,
                bounds=area.bounds,
                staged_group_id=None,
                area_type=area.area_type,
            )
    for sg in reversed(staged_groups):
        wg = sg.world_group
        for area in reversed(wg.walkable_areas):
            if area.bounds.contains_point(world_pt):
                return ConnectEndpoint(
                    area_id=area.id,
                    bounds=area.bounds,
                    staged_group_id=sg.group_id,
                    area_type=area.area_type,
                )
    return None


def list_all_connect_endpoints(
    building: Building,
    staged_groups: list[StagedGroup],
) -> list[ConnectEndpoint]:
    """Return all connectable WalkableArea endpoints across Building and staged groups."""
    eps = [
        ConnectEndpoint(area_id=a.id, bounds=a.bounds, staged_group_id=None, area_type=a.area_type)
        for a in building.walkable_areas
    ]
    for sg in staged_groups:
        wg = sg.world_group
        for a in wg.walkable_areas:
            eps.append(
                ConnectEndpoint(
                    area_id=a.id,
                    bounds=a.bounds,
                    staged_group_id=sg.group_id,
                    area_type=a.area_type,
                )
            )
    return eps


def _allocate_id(prefix: str, used: set[str]) -> str:
    idx = 1
    while f"{prefix}_{idx}" in used:
        idx += 1
    nid = f"{prefix}_{idx}"
    used.add(nid)
    return nid


def _split_walls_around_opening(
    walls: list[Wall],
    opening: LineSegment,
    used_ids: set[str],
) -> list[Wall]:
    """Split any Wall overlapping `opening` so the opening is unobstructed."""
    is_horiz_open = math.isclose(opening.start.y, opening.end.y, abs_tol=1e-4)
    open_min = min(opening.start.x, opening.end.x) if is_horiz_open else min(opening.start.y, opening.end.y)
    open_max = max(opening.start.x, opening.end.x) if is_horiz_open else max(opening.start.y, opening.end.y)

    result: list[Wall] = []
    for w in walls:
        if not (segments_overlap(w.segment, opening) or segment_intersects_rect(opening, w.footprint)):
            result.append(w)
            continue

        is_horiz_w = math.isclose(w.start.y, w.end.y, abs_tol=1e-4)
        is_vert_w = math.isclose(w.start.x, w.end.x, abs_tol=1e-4)
        if is_horiz_open and is_horiz_w and math.isclose(w.start.y, opening.start.y, abs_tol=w.thickness + 1e-3):
            y = w.start.y
            w_min = min(w.start.x, w.end.x)
            w_max = max(w.start.x, w.end.x)
            if open_min - w_min > 0.05:
                result.append(
                    Wall(
                        id=_allocate_id(f"{w.id}_a", used_ids) if w.id in used_ids else w.id,
                        start=Point(w_min, y),
                        end=Point(open_min, y),
                        thickness=w.thickness,
                        wall_type=w.wall_type,
                        alignment=w.alignment,
                    )
                )
                used_ids.add(result[-1].id)
            if w_max - open_max > 0.05:
                result.append(
                    Wall(
                        id=_allocate_id("wall_split", used_ids),
                        start=Point(open_max, y),
                        end=Point(w_max, y),
                        thickness=w.thickness,
                        wall_type=w.wall_type,
                        alignment=w.alignment,
                    )
                )
        elif (not is_horiz_open) and is_vert_w and math.isclose(w.start.x, opening.start.x, abs_tol=w.thickness + 1e-3):
            x = w.start.x
            w_min = min(w.start.y, w.end.y)
            w_max = max(w.start.y, w.end.y)
            if open_min - w_min > 0.05:
                result.append(
                    Wall(
                        id=_allocate_id(f"{w.id}_a", used_ids) if w.id in used_ids else w.id,
                        start=Point(x, w_min),
                        end=Point(x, open_min),
                        thickness=w.thickness,
                        wall_type=w.wall_type,
                        alignment=w.alignment,
                    )
                )
                used_ids.add(result[-1].id)
            if w_max - open_max > 0.05:
                result.append(
                    Wall(
                        id=_allocate_id("wall_split", used_ids),
                        start=Point(x, open_max),
                        end=Point(x, w_max),
                        thickness=w.thickness,
                        wall_type=w.wall_type,
                        alignment=w.alignment,
                    )
                )
        else:
            # Perpendicular wall that does not lie collinearly on the opening
            result.append(w)
    return result


def plan_connection(
    building: Building,
    staged_groups: list[StagedGroup],
    src: ConnectEndpoint,
    dst: ConnectEndpoint,
    corridor_width_m: float = 3.0,
) -> ConnectionPlan:
    """Compute and pre-check the geometric connection plan between `src` and `dst`."""
    if src.area_id == dst.area_id and src.staged_group_id == dst.staged_group_id:
        return ConnectionPlan(False, "invalid", "Cannot connect a component to itself")

    # Check if already directly connected in same container
    if src.staged_group_id == dst.staged_group_id:
        if src.staged_group_id is None:
            a_src = building.get_walkable_area(src.area_id)
            a_dst = building.get_walkable_area(dst.area_id)
        else:
            sg = next((g for g in staged_groups if g.group_id == src.staged_group_id), None)
            a_src = next((a for a in sg.group.walkable_areas if a.id == src.area_id), None) if sg else None
            a_dst = next((a for a in sg.group.walkable_areas if a.id == dst.area_id), None) if sg else None
        if a_src and a_dst and dst.area_id in a_src.connected_area_ids:
            return ConnectionPlan(False, "invalid", f"{src.area_id} and {dst.area_id} are already connected")

    ra, rb = src.bounds, dst.bounds
    if rectangles_intersect(ra, rb):
        return ConnectionPlan(False, "invalid", "Areas overlap in 2D space")

    # 1. Direct shared boundary
    shared = GeometryComposer.compute_shared_boundary(ra, rb)
    if shared is not None:
        if shared.length < MIN_CONNECTION_WIDTH_M - 1e-4:
            return ConnectionPlan(
                False,
                "invalid",
                f"Shared boundary {shared.length:.2f}m < {MIN_CONNECTION_WIDTH_M:.1f}m minimum",
            )
        door_w = min(1.5, max(MIN_CONNECTION_WIDTH_M, shared.length - 0.2))
        if door_w > shared.length:
            door_w = shared.length
        return ConnectionPlan(
            True,
            "shared_boundary",
            f"Connect via {door_w:.1f}m opening",
            shared_segment=shared,
            doorway_width=door_w,
        )

    # 2. Separated areas -> check axis-aligned corridor bridge
    y_lo = max(ra.top, rb.top)
    y_hi = min(ra.bottom, rb.bottom)
    x_lo = max(ra.left, rb.left)
    x_hi = min(ra.right, rb.right)

    bridge_rect: Optional[Rectangle] = None
    if y_hi - y_lo >= MIN_CONNECTION_WIDTH_M - 1e-4 and (ra.right < rb.left - 1e-4 or rb.right < ra.left - 1e-4):
        left_x = min(ra.right, rb.right)
        right_x = max(ra.left, rb.left)
        length = right_x - left_x
        if length < MIN_BRIDGE_LENGTH_M - 1e-4:
            return ConnectionPlan(
                False, "invalid", f"Gap {length:.2f}m is below {MIN_BRIDGE_LENGTH_M:.1f}m min corridor length"
            )
        bw = min(float(corridor_width_m), y_hi - y_lo)
        y_mid = (y_lo + y_hi) / 2.0
        bridge_rect = Rectangle(left_x, y_mid - bw / 2.0, length, bw)
    elif x_hi - x_lo >= MIN_CONNECTION_WIDTH_M - 1e-4 and (ra.bottom < rb.top - 1e-4 or rb.bottom < ra.top - 1e-4):
        top_y = min(ra.bottom, rb.bottom)
        bot_y = max(ra.top, rb.top)
        length = bot_y - top_y
        if length < MIN_BRIDGE_LENGTH_M - 1e-4:
            return ConnectionPlan(
                False, "invalid", f"Gap {length:.2f}m is below {MIN_BRIDGE_LENGTH_M:.1f}m min corridor length"
            )
        bw = min(float(corridor_width_m), x_hi - x_lo)
        x_mid = (x_lo + x_hi) / 2.0
        bridge_rect = Rectangle(x_mid - bw / 2.0, top_y, bw, length)

    if bridge_rect is None:
        return ConnectionPlan(
            False,
            "invalid",
            "Incompatible alignment: areas must share a boundary or align by >= 0.8m",
        )

    # Check bridge does not overlap any existing committed or staged walkable area
    for area in building.walkable_areas:
        if rectangles_intersect(bridge_rect, area.bounds):
            return ConnectionPlan(False, "invalid", f"Bridge overlaps area '{area.id}'")
    for sg in staged_groups:
        for area in sg.world_group.walkable_areas:
            if rectangles_intersect(bridge_rect, area.bounds):
                return ConnectionPlan(False, "invalid", f"Bridge overlaps staged area '{area.id}'")

    return ConnectionPlan(
        True,
        "bridge_corridor",
        f"Bridge corridor ({bridge_rect.width:.1f}x{bridge_rect.height:.1f}m)",
        bridge_rect=bridge_rect,
        doorway_width=min(1.5, min(bridge_rect.width, bridge_rect.height)),
    )


def _merge_group_into_building_raw(building: Building, sg: StagedGroup) -> None:
    """Append a StagedGroup's world-space components into `building` without validating yet."""
    wg = sg.world_group
    for w in wg.walls:
        if w.id.startswith("wall_auto_"):
            continue
        wtype = w.wall_type
        if wtype == WallType.EXTERIOR:
            # Interiorize exterior walls of sub-layout unless on building exterior boundary
            s = w.segment
            on_ext = (
                (abs(s.start.x) <= 1e-4 and abs(s.end.x) <= 1e-4)
                or (abs(s.start.x - building.width) <= 1e-4 and abs(s.end.x - building.width) <= 1e-4)
                or (abs(s.start.y) <= 1e-4 and abs(s.end.y) <= 1e-4)
                or (abs(s.start.y - building.height) <= 1e-4 and abs(s.end.y - building.height) <= 1e-4)
            )
            if not on_ext:
                wtype = WallType.INTERIOR
        building.walls.append(
            Wall(
                id=w.id,
                start=w.segment.start,
                end=w.segment.end,
                thickness=w.thickness,
                wall_type=wtype,
                alignment=w.alignment,
            )
        )
    building.walkable_areas.extend(wg.walkable_areas)
    building.obstacles.extend(wg.obstacles)
    building.doorways.extend(wg.doorways)
    building.spawn_regions.extend(wg.spawn_regions)
    for ex in wg.exits:
        if ex.segment is None:
            continue
        s = ex.segment
        matches = (
            (ex.boundary == "left" and abs(s.start.x) <= 1e-4 and abs(s.end.x) <= 1e-4)
            or (ex.boundary == "right" and abs(s.start.x - building.width) <= 1e-4 and abs(s.end.x - building.width) <= 1e-4)
            or (ex.boundary == "top" and abs(s.start.y) <= 1e-4 and abs(s.end.y) <= 1e-4)
            or (ex.boundary == "bottom" and abs(s.start.y - building.height) <= 1e-4 and abs(s.end.y - building.height) <= 1e-4)
        )
        if matches:
            building.exits.append(ex)


def _apply_plan_on_containers(
    walkable_areas: list[WalkableArea],
    walls: list[Wall],
    doorways: list[Doorway],
    area_a_id: str,
    area_b_id: str,
    plan: ConnectionPlan,
    used_ids: set[str],
) -> tuple[list[Wall], Optional[str]]:
    """Apply `plan` (shared_boundary or bridge_corridor) onto mutable lists; return updated walls."""
    area_a = next(a for a in walkable_areas if a.id == area_a_id)
    area_b = next(a for a in walkable_areas if a.id == area_b_id)

    if plan.mode == "shared_boundary" and plan.shared_segment is not None:
        seg = plan.shared_segment
        door_id = _allocate_id("door", used_ids)
        door = GeometryComposer.create_doorway_on_boundary(
            doorway_id=door_id,
            area_a_id=area_a.id,
            area_b_id=area_b.id,
            boundary_seg=seg,
            width=plan.doorway_width,
        )
        walls = _split_walls_around_opening(walls, door.segment, used_ids)
        doorways.append(door)
        if area_b.id not in area_a.connected_area_ids:
            area_a.connected_area_ids.append(area_b.id)
        if area_a.id not in area_b.connected_area_ids:
            area_b.connected_area_ids.append(area_a.id)
        return (walls, None)

    if plan.mode == "bridge_corridor" and plan.bridge_rect is not None:
        corr_id = _allocate_id("corridor", used_ids)
        corr = WalkableArea(
            id=corr_id,
            bounds=plan.bridge_rect,
            connected_area_ids=[area_a.id, area_b.id],
            area_type="corridor",
        )
        walkable_areas.append(corr)
        area_a.connected_area_ids.append(corr_id)
        area_b.connected_area_ids.append(corr_id)

        for ep in (area_a, area_b):
            b_seg = GeometryComposer.compute_shared_boundary(ep.bounds, corr.bounds)
            if b_seg is not None and b_seg.length >= MIN_CONNECTION_WIDTH_M - 1e-4:
                dw = min(plan.doorway_width, max(MIN_CONNECTION_WIDTH_M, b_seg.length - 0.1))
                dw = min(dw, b_seg.length)
                door = GeometryComposer.create_doorway_on_boundary(
                    doorway_id=_allocate_id("door", used_ids),
                    area_a_id=ep.id,
                    area_b_id=corr.id,
                    boundary_seg=b_seg,
                    width=dw,
                )
                walls = _split_walls_around_opening(walls, door.segment, used_ids)
                doorways.append(door)
        return (walls, corr_id)

    return (walls, None)


def execute_connection(
    building: Building,
    staged_groups: list[StagedGroup],
    src: ConnectEndpoint,
    dst: ConnectEndpoint,
    validate_fn,
    corridor_width_m: float = 3.0,
) -> tuple[bool, str]:
    """Connect `src` and `dst`, merging staged groups as needed, with full rollback on failure."""
    plan = plan_connection(building, staged_groups, src, dst, corridor_width_m=corridor_width_m)
    if not plan.is_valid:
        return (False, f"Connection rejected: {plan.reason}")

    # Snapshot both Building and staged_groups for transactional rollback
    orig_areas = copy.deepcopy(building.walkable_areas)
    orig_walls = copy.deepcopy(building.walls)
    orig_obs = copy.deepcopy(building.obstacles)
    orig_exits = copy.deepcopy(building.exits)
    orig_doors = copy.deepcopy(building.doorways)
    orig_spawns = copy.deepcopy(building.spawn_regions)
    orig_staged = copy.deepcopy(staged_groups)

    def _rollback(reason: str) -> tuple[bool, str]:
        building.walkable_areas = orig_areas
        building.walls = orig_walls
        building.obstacles = orig_obs
        building.exits = orig_exits
        building.doorways = orig_doors
        building.spawn_regions = orig_spawns
        staged_groups[:] = orig_staged
        return (False, reason)

    used_ids = all_used_ids(building, staged_groups)

    # Case 1: Both endpoints are in staged groups (two staged layouts -> unified staged group)
    if src.staged_group_id is not None and dst.staged_group_id is not None:
        sg_a = next((g for g in staged_groups if g.group_id == src.staged_group_id), None)
        sg_b = next((g for g in staged_groups if g.group_id == dst.staged_group_id), None)
        if sg_a is None or sg_b is None:
            return _rollback("Connection rejected: staged group not found")

        if sg_a.group_id == sg_b.group_id:
            # Intra-group connection in world coords then re-normalize
            wg = sg_a.world_group
            new_walls, _ = _apply_plan_on_containers(
                wg.walkable_areas, wg.walls, wg.doorways, src.area_id, dst.area_id, plan, used_ids
            )
            wg.walls = new_walls
            from genevac.visualization.composition import normalize_group_to_origin

            norm = normalize_group_to_origin(wg)
            sg_a.top_left = Point(
                min(sg_a.top_left.x, plan.bridge_rect.left) if plan.bridge_rect else sg_a.top_left.x,
                min(sg_a.top_left.y, plan.bridge_rect.top) if plan.bridge_rect else sg_a.top_left.y,
            )
            sg_a.group = norm
            err = validate_staged_group(
                building, staged_groups, sg_a, validate_fn, exclude_group_id=sg_a.group_id
            )
            if err is not None:
                return _rollback(f"Connection rejected: {err}")
            return (True, f"Connected {src.area_id} <-> {dst.area_id}")

        # Merge sg_b into sg_a in world space, then normalize
        wg_a = sg_a.world_group
        wg_b = sg_b.world_group
        combined_areas = wg_a.walkable_areas + wg_b.walkable_areas
        combined_walls = wg_a.walls + wg_b.walls
        combined_doors = wg_a.doorways + wg_b.doorways
        combined_walls, _ = _apply_plan_on_containers(
            combined_areas, combined_walls, combined_doors, src.area_id, dst.area_id, plan, used_ids
        )
        from genevac.visualization.composition import _compute_components_bbox, normalize_group_to_origin

        all_areas = combined_areas
        all_obstacles = wg_a.obstacles + wg_b.obstacles
        all_spawns = wg_a.spawn_regions + wg_b.spawn_regions
        min_x, min_y, max_x, max_y = _compute_components_bbox(
            all_areas,
            combined_walls,
            all_obstacles,
            wg_a.exits + wg_b.exits,
            combined_doors,
            all_spawns,
        )
        comb_w = max_x - min_x
        comb_h = max_y - min_y

        # Filter exits to those on the combined outer bounding box
        kept_exits: list[Exit] = []
        for ex in wg_a.exits + wg_b.exits:
            if ex.segment is None:
                continue
            s = ex.segment
            on_outer = (
                (ex.boundary == "left" and abs(s.start.x - min_x) <= 1e-4 and abs(s.end.x - min_x) <= 1e-4)
                or (ex.boundary == "right" and abs(s.start.x - max_x) <= 1e-4 and abs(s.end.x - max_x) <= 1e-4)
                or (ex.boundary == "top" and abs(s.start.y - min_y) <= 1e-4 and abs(s.end.y - min_y) <= 1e-4)
                or (ex.boundary == "bottom" and abs(s.start.y - max_y) <= 1e-4 and abs(s.end.y - max_y) <= 1e-4)
            )
            if on_outer:
                kept_exits.append(ex)

        # Interiorize sub-layout exterior walls that are now inside the combined bbox
        norm_walls: list[Wall] = []
        for w in combined_walls:
            wt = w.wall_type
            if wt == WallType.EXTERIOR:
                s = w.segment
                on_outer = (
                    (abs(s.start.x - min_x) <= 1e-4 and abs(s.end.x - min_x) <= 1e-4)
                    or (abs(s.start.x - max_x) <= 1e-4 and abs(s.end.x - max_x) <= 1e-4)
                    or (abs(s.start.y - min_y) <= 1e-4 and abs(s.end.y - min_y) <= 1e-4)
                    or (abs(s.start.y - max_y) <= 1e-4 and abs(s.end.y - max_y) <= 1e-4)
                )
                if not on_outer:
                    wt = WallType.INTERIOR
            norm_walls.append(
                Wall(
                    id=w.id,
                    start=w.segment.start,
                    end=w.segment.end,
                    thickness=w.thickness,
                    wall_type=wt,
                    alignment=w.alignment,
                )
            )

        combined = CompositionGroup(
            name=f"{sg_a.group.name}+{sg_b.group.name}",
            width=comb_w,
            height=comb_h,
            walkable_areas=combined_areas,
            walls=norm_walls,
            obstacles=all_obstacles,
            exits=kept_exits,
            doorways=combined_doors,
            spawn_regions=all_spawns,
            source_kind="layout",
            is_structural_group=True,
        )
        sg_a.group = normalize_group_to_origin(combined)
        sg_a.top_left = Point(min_x, min_y)
        sg_a.original_group = copy.deepcopy(sg_a.group)
        staged_groups[:] = [g for g in staged_groups if g.group_id != sg_b.group_id]

        err = validate_staged_group(
            building, staged_groups, sg_a, validate_fn, exclude_group_id=sg_a.group_id
        )
        if err is not None:
            return _rollback(f"Connection rejected: {err}")
        return (True, f"Connected {sg_a.group_id} ({plan.reason})")

    # Case 2: At least one endpoint is in committed Building -> merge any staged endpoint into Building
    for gid in {src.staged_group_id, dst.staged_group_id} - {None}:
        sg = next((g for g in staged_groups if g.group_id == gid), None)
        if sg is None:
            return _rollback("Connection rejected: staged group not found")
        _merge_group_into_building_raw(building, sg)
        staged_groups[:] = [g for g in staged_groups if g.group_id != gid]

    building.walls, _ = _apply_plan_on_containers(
        building.walkable_areas, building.walls, building.doorways, src.area_id, dst.area_id, plan, used_ids
    )
    err = validate_fn(building)
    if err is not None:
        return _rollback(f"Connection rejected: {err}")

    return (True, f"Connected {src.area_id} <-> {dst.area_id} ({plan.reason})")
