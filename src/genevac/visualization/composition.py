"""Phase 4 Drag-and-Drop Layout Composition models, group extraction, transforms, and merge.

Keeps all composed geometry in the canonical `Building` model without duplicating
domain classes or weakening `Building.validate()` / `LayoutValidator`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
from typing import Any, Optional

from genevac.environment.generation import (
    BottleneckConfig,
    BottleneckGenerator,
    CorridorNetworkConfig,
    CorridorNetworkGenerator,
    MultiRoomConfig,
    MultiRoomGenerator,
    OpenHallConfig,
    OpenHallGenerator,
)
from genevac.environment.geometry import (
    LineSegment,
    Point,
    Rectangle,
    Wall,
    WallAlignment,
    WallType,
    rectangles_intersect,
)
from genevac.environment.models import Building, Doorway, Exit, Obstacle, SpawnRegion, WalkableArea

EPSILON = 1e-6


@dataclass(frozen=True)
class PaletteItem:
    """Descriptor for an item in the Phase 4 Composition Palette."""

    item_id: str
    label: str
    category: str  # "layout" or "component"
    badge: str = ""
    requires_parent: bool = False
    description: str = ""


PALETTE_ITEMS: tuple[PaletteItem, ...] = (
    PaletteItem("layout:OpenHall", "OpenHall", "layout", badge="Group", description="Generated open hall layout"),
    PaletteItem("layout:Bottleneck", "Bottleneck", "layout", badge="Group", description="Generated bottleneck layout"),
    PaletteItem(
        "layout:CorridorNetwork",
        "CorridorNetwork",
        "layout",
        badge="Group",
        description="Generated corridor T-junction",
    ),
    PaletteItem("layout:MultiRoom", "MultiRoom", "layout", badge="Group", description="Generated multi-room layout"),
    PaletteItem("comp:room", "Room", "component", badge="Area", description="8x6m walkable room"),
    PaletteItem("comp:corridor", "Corridor", "component", badge="Area", description="6m walkable corridor"),
    PaletteItem("comp:wall", "Wall", "component", badge="Struct", description="6m interior wall segment"),
    PaletteItem("comp:obstacle", "Obstacle", "component", badge="Item", description="2x2m rectangular obstacle"),
    PaletteItem(
        "comp:spawn_region",
        "SpawnRegion",
        "component",
        badge="Area Req",
        requires_parent=True,
        description="3x3m spawn zone (requires parent WalkableArea)",
    ),
)


@dataclass
class CompositionGroup:
    """Self-contained relocatable group of canonical Building components in local (0, 0) coordinates."""

    name: str
    width: float
    height: float
    walkable_areas: list[WalkableArea] = field(default_factory=list)
    walls: list[Wall] = field(default_factory=list)
    obstacles: list[Obstacle] = field(default_factory=list)
    exits: list[Exit] = field(default_factory=list)
    doorways: list[Doorway] = field(default_factory=list)
    spawn_regions: list[SpawnRegion] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    source_kind: str = "component"  # "layout", "structural_group", "component"
    is_structural_group: bool = False

    @property
    def bounds(self) -> Rectangle:
        """Local bounding box of the group."""
        return Rectangle(0.0, 0.0, max(0.1, self.width), max(0.1, self.height))


def _translate_point(pt: Point, dx: float, dy: float) -> Point:
    return Point(pt.x + dx, pt.y + dy)


def _translate_rect(rect: Rectangle, dx: float, dy: float) -> Rectangle:
    return Rectangle(rect.x + dx, rect.y + dy, rect.width, rect.height)


def _translate_segment(seg: LineSegment, dx: float, dy: float) -> LineSegment:
    return LineSegment(_translate_point(seg.start, dx, dy), _translate_point(seg.end, dx, dy))


def _rotate_point_cw90(pt: Point, height: float) -> Point:
    return Point(height - pt.y, pt.x)


def _rotate_rect_cw90(rect: Rectangle, height: float) -> Rectangle:
    return Rectangle(height - rect.bottom, rect.x, rect.height, rect.width)


def _rotate_segment_cw90(seg: LineSegment, height: float) -> LineSegment:
    return LineSegment(_rotate_point_cw90(seg.start, height), _rotate_point_cw90(seg.end, height))


def _rotate_boundary_cw90(boundary: str) -> str:
    return {
        "top": "right",
        "right": "bottom",
        "bottom": "left",
        "left": "top",
    }.get(boundary, boundary)


def _compute_components_bbox(
    walkable_areas: list[WalkableArea],
    walls: list[Wall],
    obstacles: list[Obstacle],
    exits: list[Exit],
    doorways: list[Doorway],
    spawn_regions: list[SpawnRegion],
) -> tuple[float, float, float, float]:
    """Compute (min_x, min_y, max_x, max_y) across all components."""
    xs: list[float] = []
    ys: list[float] = []
    for rect_item in (*walkable_areas, *obstacles, *spawn_regions):
        b = rect_item.bounds
        xs.extend((b.left, b.right))
        ys.extend((b.top, b.bottom))
    for seg_item in (*walls, *doorways):
        s = seg_item.segment
        xs.extend((s.start.x, s.end.x))
        ys.extend((s.start.y, s.end.y))
    for ex in exits:
        if ex.segment is not None:
            xs.extend((ex.segment.start.x, ex.segment.end.x))
            ys.extend((ex.segment.start.y, ex.segment.end.y))
    if not xs or not ys:
        return (0.0, 0.0, 1.0, 1.0)
    return (min(xs), min(ys), max(xs), max(ys))


def normalize_group_to_origin(group: CompositionGroup) -> CompositionGroup:
    """Shift all components in `group` so their bounding box starts at (0, 0)."""
    min_x, min_y, max_x, max_y = _compute_components_bbox(
        group.walkable_areas,
        group.walls,
        group.obstacles,
        group.exits,
        group.doorways,
        group.spawn_regions,
    )
    dx, dy = -min_x, -min_y
    return CompositionGroup(
        name=group.name,
        width=max(0.1, max_x - min_x),
        height=max(0.1, max_y - min_y),
        walkable_areas=[
            WalkableArea(
                id=a.id,
                bounds=_translate_rect(a.bounds, dx, dy),
                connected_area_ids=list(a.connected_area_ids),
                area_type=a.area_type,
            )
            for a in group.walkable_areas
        ],
        walls=[
            Wall(
                id=w.id,
                start=_translate_point(w.segment.start, dx, dy),
                end=_translate_point(w.segment.end, dx, dy),
                thickness=w.thickness,
                wall_type=w.wall_type,
                alignment=w.alignment,
            )
            for w in group.walls
        ],
        obstacles=[Obstacle(id=o.id, bounds=_translate_rect(o.bounds, dx, dy)) for o in group.obstacles],
        exits=[
            Exit(
                id=e.id,
                segment=_translate_segment(e.segment, dx, dy) if e.segment is not None else None,
                width=e.width,
                boundary=e.boundary,
                connected_area_id=e.connected_area_id,
                is_open=e.is_open,
            )
            for e in group.exits
        ],
        doorways=[
            Doorway(
                id=d.id,
                connected_area_ids=d.connected_area_ids,
                segment=_translate_segment(d.segment, dx, dy),
                width=d.width,
            )
            for d in group.doorways
        ],
        spawn_regions=[
            SpawnRegion(
                id=s.id,
                bounds=_translate_rect(s.bounds, dx, dy),
                walkable_area_id=s.walkable_area_id,
                weight=s.weight,
            )
            for s in group.spawn_regions
        ],
        metadata=copy.deepcopy(group.metadata),
        source_kind=group.source_kind,
        is_structural_group=group.is_structural_group,
    )


def translate_group(group: CompositionGroup, dx: float, dy: float) -> CompositionGroup:
    """Return a copy of `group` translated by (dx, dy) in world coordinates."""
    return CompositionGroup(
        name=group.name,
        width=group.width,
        height=group.height,
        walkable_areas=[
            WalkableArea(
                id=a.id,
                bounds=_translate_rect(a.bounds, dx, dy),
                connected_area_ids=list(a.connected_area_ids),
                area_type=a.area_type,
            )
            for a in group.walkable_areas
        ],
        walls=[
            Wall(
                id=w.id,
                start=_translate_point(w.segment.start, dx, dy),
                end=_translate_point(w.segment.end, dx, dy),
                thickness=w.thickness,
                wall_type=w.wall_type,
                alignment=w.alignment,
            )
            for w in group.walls
        ],
        obstacles=[Obstacle(id=o.id, bounds=_translate_rect(o.bounds, dx, dy)) for o in group.obstacles],
        exits=[
            Exit(
                id=e.id,
                segment=_translate_segment(e.segment, dx, dy) if e.segment is not None else None,
                width=e.width,
                boundary=e.boundary,
                connected_area_id=e.connected_area_id,
                is_open=e.is_open,
            )
            for e in group.exits
        ],
        doorways=[
            Doorway(
                id=d.id,
                connected_area_ids=d.connected_area_ids,
                segment=_translate_segment(d.segment, dx, dy),
                width=d.width,
            )
            for d in group.doorways
        ],
        spawn_regions=[
            SpawnRegion(
                id=s.id,
                bounds=_translate_rect(s.bounds, dx, dy),
                walkable_area_id=s.walkable_area_id,
                weight=s.weight,
            )
            for s in group.spawn_regions
        ],
        metadata=copy.deepcopy(group.metadata),
        source_kind=group.source_kind,
        is_structural_group=group.is_structural_group,
    )


def rotate_group_cw90(group: CompositionGroup) -> CompositionGroup:
    """Rotate `group` 90 degrees clockwise in local space and normalize to (0, 0)."""
    h = group.height
    rotated = CompositionGroup(
        name=group.name,
        width=group.height,
        height=group.width,
        walkable_areas=[
            WalkableArea(
                id=a.id,
                bounds=_rotate_rect_cw90(a.bounds, h),
                connected_area_ids=list(a.connected_area_ids),
                area_type=a.area_type,
            )
            for a in group.walkable_areas
        ],
        walls=[
            Wall(
                id=w.id,
                start=_rotate_point_cw90(w.segment.start, h),
                end=_rotate_point_cw90(w.segment.end, h),
                thickness=w.thickness,
                wall_type=w.wall_type,
                alignment=w.alignment,
            )
            for w in group.walls
        ],
        obstacles=[Obstacle(id=o.id, bounds=_rotate_rect_cw90(o.bounds, h)) for o in group.obstacles],
        exits=[
            Exit(
                id=e.id,
                segment=_rotate_segment_cw90(e.segment, h) if e.segment is not None else None,
                width=e.width,
                boundary=_rotate_boundary_cw90(e.boundary),
                connected_area_id=e.connected_area_id,
                is_open=e.is_open,
            )
            for e in group.exits
        ],
        doorways=[
            Doorway(
                id=d.id,
                connected_area_ids=d.connected_area_ids,
                segment=_rotate_segment_cw90(d.segment, h),
                width=d.width,
            )
            for d in group.doorways
        ],
        spawn_regions=[
            SpawnRegion(
                id=s.id,
                bounds=_rotate_rect_cw90(s.bounds, h),
                walkable_area_id=s.walkable_area_id,
                weight=s.weight,
            )
            for s in group.spawn_regions
        ],
        metadata=copy.deepcopy(group.metadata),
        source_kind=group.source_kind,
        is_structural_group=group.is_structural_group,
    )
    return normalize_group_to_origin(rotated)


def group_from_generated_layout(family: str, seed: int = 42) -> CompositionGroup:
    """Generate a compact layout from one of the 4 existing generators as a CompositionGroup."""
    if family == "OpenHall":
        bld = OpenHallGenerator().generate(
            OpenHallConfig(
                building_id="tmpl_open_hall",
                width=14.0,
                height=10.0,
                exit_boundaries=("left", "right"),
                seed=seed,
            )
        ).building
    elif family == "Bottleneck":
        bld = BottleneckGenerator().generate(
            BottleneckConfig(
                building_id="tmpl_bottleneck",
                room_width=8.0,
                room_height=10.0,
                constriction_width=1.4,
                seed=seed,
            )
        ).building
    elif family == "CorridorNetwork":
        bld = CorridorNetworkGenerator().generate(
            CorridorNetworkConfig(
                building_id="tmpl_corridor_net",
                spine_length=14.0,
                spine_width=3.0,
                junction_type="T_JUNCTION",
                branch_length=6.0,
                branch_width=3.0,
                branch_offset=7.0,
                seed=seed,
            )
        ).building
    elif family == "MultiRoom":
        bld = MultiRoomGenerator().generate(
            MultiRoomConfig(
                building_id="tmpl_multi_room",
                num_rooms=2,
                room_width=7.0,
                room_height=6.0,
                corridor_width=3.0,
                arrangement="single_sided",
                seed=seed,
            )
        ).building
    else:
        raise ValueError(f"Unknown layout family: {family!r}")

    return CompositionGroup(
        name=family,
        width=bld.width,
        height=bld.height,
        walkable_areas=copy.deepcopy(bld.walkable_areas),
        walls=copy.deepcopy(bld.walls),
        obstacles=copy.deepcopy(bld.obstacles),
        exits=copy.deepcopy(bld.exits),
        doorways=copy.deepcopy(bld.doorways),
        spawn_regions=copy.deepcopy(bld.spawn_regions),
        metadata=copy.deepcopy(bld.metadata),
        source_kind="layout",
        is_structural_group=True,
    )


def group_from_palette_item(item_id: str, corridor_width_m: float = 3.0) -> CompositionGroup:
    """Create a CompositionGroup from a PaletteItem ID."""
    if item_id.startswith("layout:"):
        family = item_id.split(":", 1)[1]
        return group_from_generated_layout(family)

    if item_id == "comp:room":
        return CompositionGroup(
            name="Room",
            width=8.0,
            height=6.0,
            walkable_areas=[WalkableArea(id="room_1", bounds=Rectangle(0.0, 0.0, 8.0, 6.0), area_type="room")],
            source_kind="component",
            is_structural_group=False,
        )
    if item_id == "comp:corridor":
        cw = float(corridor_width_m)
        return CompositionGroup(
            name="Corridor",
            width=6.0,
            height=cw,
            walkable_areas=[
                WalkableArea(id="corridor_1", bounds=Rectangle(0.0, 0.0, 6.0, cw), area_type="corridor")
            ],
            source_kind="component",
            is_structural_group=False,
        )
    if item_id == "comp:wall":
        return CompositionGroup(
            name="Wall",
            width=6.0,
            height=0.2,
            walls=[
                Wall(
                    id="wall_1",
                    start=Point(0.0, 0.1),
                    end=Point(6.0, 0.1),
                    thickness=0.2,
                    wall_type=WallType.INTERIOR,
                    alignment=WallAlignment.CENTER,
                )
            ],
            source_kind="component",
            is_structural_group=False,
        )
    if item_id == "comp:obstacle":
        return CompositionGroup(
            name="Obstacle",
            width=2.0,
            height=2.0,
            obstacles=[Obstacle(id="obs_1", bounds=Rectangle(0.0, 0.0, 2.0, 2.0))],
            source_kind="component",
            is_structural_group=False,
        )
    if item_id == "comp:spawn_region":
        return CompositionGroup(
            name="SpawnRegion",
            width=3.0,
            height=3.0,
            spawn_regions=[
                SpawnRegion(
                    id="spawn_1",
                    bounds=Rectangle(0.0, 0.0, 3.0, 3.0),
                    walkable_area_id="__AUTO_PARENT__",
                    weight=1.0,
                )
            ],
            source_kind="component",
            is_structural_group=False,
        )
    raise ValueError(f"Unsupported palette item: {item_id!r}")


def _rect_contains_rect(outer: Rectangle, inner: Rectangle, eps: float = 1e-4) -> bool:
    return (
        inner.left >= outer.left - eps
        and inner.right <= outer.right + eps
        and inner.top >= outer.top - eps
        and inner.bottom <= outer.bottom + eps
    )


def _segment_on_rect_boundary(seg: LineSegment, rect: Rectangle, eps: float = 1e-4) -> bool:
    on_left = math.isclose(seg.start.x, rect.left, abs_tol=eps) and math.isclose(seg.end.x, rect.left, abs_tol=eps)
    on_right = math.isclose(seg.start.x, rect.right, abs_tol=eps) and math.isclose(seg.end.x, rect.right, abs_tol=eps)
    on_top = math.isclose(seg.start.y, rect.top, abs_tol=eps) and math.isclose(seg.end.y, rect.top, abs_tol=eps)
    on_bottom = math.isclose(seg.start.y, rect.bottom, abs_tol=eps) and math.isclose(seg.end.y, rect.bottom, abs_tol=eps)
    if on_left or on_right:
        return min(seg.start.y, seg.end.y) >= rect.top - eps and max(seg.start.y, seg.end.y) <= rect.bottom + eps
    if on_top or on_bottom:
        return min(seg.start.x, seg.end.x) >= rect.left - eps and max(seg.start.x, seg.end.x) <= rect.right + eps
    return False


def extract_structural_group(building: Building, kind: str, entity_id: str) -> Optional[CompositionGroup]:
    """Extract a component and its structurally dependent Building elements as a normalized CompositionGroup."""
    if kind == "obstacle":
        obs = building.get_obstacle(entity_id)
        if obs is None:
            return None
        return normalize_group_to_origin(
            CompositionGroup(
                name=f"Obstacle:{obs.id}",
                width=obs.bounds.width,
                height=obs.bounds.height,
                obstacles=[copy.deepcopy(obs)],
                source_kind="component",
                is_structural_group=False,
            )
        )

    if kind == "spawn_region":
        sr = building.get_spawn_region(entity_id)
        if sr is None:
            return None
        return normalize_group_to_origin(
            CompositionGroup(
                name=f"Spawn:{sr.id}",
                width=sr.bounds.width,
                height=sr.bounds.height,
                spawn_regions=[
                    SpawnRegion(
                        id=sr.id,
                        bounds=copy.deepcopy(sr.bounds),
                        walkable_area_id="__AUTO_PARENT__",
                        weight=sr.weight,
                    )
                ],
                source_kind="component",
                is_structural_group=False,
            )
        )

    if kind == "wall":
        wall = building.get_wall(entity_id)
        if wall is None:
            return None
        return normalize_group_to_origin(
            CompositionGroup(
                name=f"Wall:{wall.id}",
                width=max(0.2, wall.footprint.width),
                height=max(0.2, wall.footprint.height),
                walls=[copy.deepcopy(wall)],
                source_kind="component",
                is_structural_group=False,
            )
        )

    if kind == "walkable_area":
        area = building.get_walkable_area(entity_id)
        if area is None:
            return None
        # Collect dependent children from actual Building relationships
        spawns = [copy.deepcopy(s) for s in building.spawn_regions if s.walkable_area_id == area.id]
        obstacles = [copy.deepcopy(o) for o in building.obstacles if _rect_contains_rect(area.bounds, o.bounds)]
        walls = [
            copy.deepcopy(w)
            for w in building.walls
            if not w.id.startswith("wall_auto_")
            and w.wall_type == WallType.INTERIOR
            and _segment_on_rect_boundary(w.segment, area.bounds)
        ]
        area_copy = WalkableArea(
            id=area.id,
            bounds=copy.deepcopy(area.bounds),
            connected_area_ids=[],
            area_type=area.area_type,
        )
        return normalize_group_to_origin(
            CompositionGroup(
                name=f"Group:{area.id}",
                width=area.bounds.width,
                height=area.bounds.height,
                walkable_areas=[area_copy],
                walls=walls,
                obstacles=obstacles,
                spawn_regions=spawns,
                source_kind="structural_group",
                is_structural_group=True,
            )
        )

    return None


def _all_ids(building: Building) -> set[str]:
    return (
        {a.id for a in building.walkable_areas}
        | {w.id for w in building.walls}
        | {d.id for d in building.doorways}
        | {e.id for e in building.exits}
        | {o.id for o in building.obstacles}
        | {s.id for s in building.spawn_regions}
    )


def _allocate_unique_id(preferred: str, used_ids: set[str], fallback_prefix: str) -> str:
    if preferred and preferred not in used_ids:
        used_ids.add(preferred)
        return preferred
    idx = 1
    while f"{fallback_prefix}_{idx}" in used_ids:
        idx += 1
    new_id = f"{fallback_prefix}_{idx}"
    used_ids.add(new_id)
    return new_id


def _areas_touch(a: Rectangle, b: Rectangle, eps: float = 1e-4) -> bool:
    if math.isclose(a.left, b.right, abs_tol=eps) or math.isclose(a.right, b.left, abs_tol=eps):
        if min(a.bottom, b.bottom) - max(a.top, b.top) > eps:
            return True
    if math.isclose(a.top, b.bottom, abs_tol=eps) or math.isclose(a.bottom, b.top, abs_tol=eps):
        if min(a.right, b.right) - max(a.left, b.left) > eps:
            return True
    return False


def _exit_matches_building_boundary(ex: Exit, building: Building, eps: float = 1e-4) -> bool:
    if ex.segment is None:
        return False
    s = ex.segment
    if ex.boundary == "left":
        return abs(s.start.x) <= eps and abs(s.end.x) <= eps
    if ex.boundary == "right":
        return abs(s.start.x - building.width) <= eps and abs(s.end.x - building.width) <= eps
    if ex.boundary == "top":
        return abs(s.start.y) <= eps and abs(s.end.y) <= eps
    if ex.boundary == "bottom":
        return abs(s.start.y - building.height) <= eps and abs(s.end.y - building.height) <= eps
    return False


def _snap_single_area_group_to_existing(
    building: Building, placed: CompositionGroup, tol: float
) -> CompositionGroup:
    """Snap a single-WalkableArea group to a nearby existing WalkableArea boundary within `tol`."""
    if len(placed.walkable_areas) != 1 or not building.walkable_areas:
        return placed
    ab_new = placed.walkable_areas[0].bounds
    dx, dy = 0.0, 0.0
    for existing in building.walkable_areas:
        eb = existing.bounds
        # Horizontal edge alignment when Y overlaps
        if min(ab_new.bottom, eb.bottom) - max(ab_new.top, eb.top) > 1e-4:
            if abs(ab_new.left - eb.right) <= tol:
                dx = eb.right - ab_new.left
                break
            if abs(ab_new.right - eb.left) <= tol:
                dx = eb.left - ab_new.right
                break
        # Vertical edge alignment when X overlaps
        if min(ab_new.right, eb.right) - max(ab_new.left, eb.left) > 1e-4:
            if abs(ab_new.top - eb.bottom) <= tol:
                dy = eb.bottom - ab_new.top
                break
            if abs(ab_new.bottom - eb.top) <= tol:
                dy = eb.top - ab_new.bottom
                break
    if abs(dx) > 0.0 or abs(dy) > 0.0:
        return translate_group(placed, dx, dy)
    return placed


def compose_group_into_building(
    building: Building,
    group: CompositionGroup,
    top_left: Point,
    validate_fn,
    edge_tol: float = 0.45,
) -> tuple[bool, str, Optional[tuple[str, str, Rectangle]]]:
    """Place `group` at `top_left` inside `building` with ID regeneration, connectivity, and rollback.

    Returns `(success, message, primary_selection)` where `primary_selection` is `(kind, id, bounds)`.
    """
    placed = translate_group(group, top_left.x, top_left.y)
    placed = _snap_single_area_group_to_existing(building, placed, tol=edge_tol)

    # Snapshot for transactional rollback
    orig_counts = (
        len(building.walkable_areas),
        len(building.walls),
        len(building.obstacles),
        len(building.exits),
        len(building.doorways),
        len(building.spawn_regions),
    )
    orig_conn = {a.id: list(a.connected_area_ids) for a in building.walkable_areas}
    orig_meta = copy.deepcopy(building.metadata)

    def _rollback(reason: str) -> tuple[bool, str, Optional[tuple[str, str, Rectangle]]]:
        del building.walkable_areas[orig_counts[0] :]
        del building.walls[orig_counts[1] :]
        del building.obstacles[orig_counts[2] :]
        del building.exits[orig_counts[3] :]
        del building.doorways[orig_counts[4] :]
        del building.spawn_regions[orig_counts[5] :]
        for area in building.walkable_areas:
            area.connected_area_ids = list(orig_conn[area.id])
        building.metadata = orig_meta
        return (False, reason, None)

    used_ids = _all_ids(building)
    area_id_map: dict[str, str] = {}
    new_areas: list[WalkableArea] = []

    for area in placed.walkable_areas:
        prefix = "corridor" if area.area_type == "corridor" else "room"
        new_id = _allocate_unique_id(area.id, used_ids, prefix)
        area_id_map[area.id] = new_id
        new_areas.append(
            WalkableArea(
                id=new_id,
                bounds=area.bounds,
                connected_area_ids=[],
                area_type=area.area_type,
            )
        )

    # Restore internal connectivity among imported walkable areas
    for orig_area, new_area in zip(placed.walkable_areas, new_areas):
        for cid in orig_area.connected_area_ids:
            mapped = area_id_map.get(cid)
            if mapped and mapped != new_area.id and mapped not in new_area.connected_area_ids:
                new_area.connected_area_ids.append(mapped)

    # Connect touching boundary areas between imported group and existing Building
    existing_areas = list(building.walkable_areas)
    for new_area in new_areas:
        for ex_area in existing_areas:
            if not rectangles_intersect(new_area.bounds, ex_area.bounds) and _areas_touch(
                new_area.bounds, ex_area.bounds
            ):
                if ex_area.id not in new_area.connected_area_ids:
                    new_area.connected_area_ids.append(ex_area.id)
                if new_area.id not in ex_area.connected_area_ids:
                    ex_area.connected_area_ids.append(new_area.id)

    new_walls = [
        Wall(
            id=_allocate_unique_id(w.id, used_ids, "wall"),
            start=w.segment.start,
            end=w.segment.end,
            thickness=w.thickness,
            wall_type=WallType.INTERIOR if placed.source_kind == "layout" and w.wall_type == WallType.EXTERIOR and not _segment_on_rect_boundary(w.segment, building.exterior_boundary) else w.wall_type,
            alignment=w.alignment,
        )
        for w in placed.walls
    ]
    new_obstacles = [
        Obstacle(id=_allocate_unique_id(o.id, used_ids, "obs"), bounds=o.bounds)
        for o in placed.obstacles
    ]
    new_doorways = [
        Doorway(
            id=_allocate_unique_id(d.id, used_ids, "door"),
            connected_area_ids=(
                area_id_map.get(d.area_a_id, d.area_a_id),
                area_id_map.get(d.area_b_id, d.area_b_id),
            ),
            segment=d.segment,
            width=d.width,
        )
        for d in placed.doorways
    ]

    # Preserve exits on exterior boundary; omit interior exits from sub-layouts
    new_exits: list[Exit] = []
    for ex in placed.exits:
        if _exit_matches_building_boundary(ex, building):
            new_exits.append(
                Exit(
                    id=_allocate_unique_id(ex.id, used_ids, "exit"),
                    segment=ex.segment,
                    width=ex.width,
                    boundary=ex.boundary,
                    connected_area_id=area_id_map.get(ex.connected_area_id, ex.connected_area_id),
                    is_open=ex.is_open,
                )
            )

    # Resolve spawn region parent walkable_area_id
    candidate_areas = existing_areas + new_areas
    new_spawns: list[SpawnRegion] = []
    for sr in placed.spawn_regions:
        if sr.walkable_area_id == "__AUTO_PARENT__":
            parent = next(
                (a for a in candidate_areas if _rect_contains_rect(a.bounds, sr.bounds)),
                None,
            )
            if parent is None:
                return _rollback("SpawnRegion requires a parent WalkableArea underneath it")
            parent_id = parent.id
        else:
            parent_id = area_id_map.get(sr.walkable_area_id, sr.walkable_area_id)
        new_spawns.append(
            SpawnRegion(
                id=_allocate_unique_id(sr.id, used_ids, "spawn"),
                bounds=sr.bounds,
                walkable_area_id=parent_id,
                weight=sr.weight,
            )
        )

    building.walkable_areas.extend(new_areas)
    building.walls.extend(new_walls)
    building.obstacles.extend(new_obstacles)
    building.doorways.extend(new_doorways)
    building.exits.extend(new_exits)
    building.spawn_regions.extend(new_spawns)

    err = validate_fn(building)
    if err is not None:
        return _rollback(f"Placement rejected: {err}")

    if placed.metadata:
        composed_list = list(building.metadata.get("composed_groups", []))
        composed_list.append(placed.name)
        building.metadata["composed_groups"] = composed_list

    primary: Optional[tuple[str, str, Rectangle]] = None
    if new_areas:
        primary = ("walkable_area", new_areas[0].id, new_areas[0].bounds)
    elif new_obstacles:
        primary = ("obstacle", new_obstacles[0].id, new_obstacles[0].bounds)
    elif new_spawns:
        primary = ("spawn_region", new_spawns[0].id, new_spawns[0].bounds)
    elif new_walls:
        primary = ("wall", new_walls[0].id, new_walls[0].footprint)

    return (True, f"Composed {placed.name}", primary)


# ---------------------------------------------------------------------------
# Phase 4 Staging & Universal Scaling / Transformation Core
# ---------------------------------------------------------------------------


@dataclass
class StagedGroup:
    """Temporarily staged CompositionGroup on the canvas awaiting Phase 5 connection."""

    group_id: str
    group: CompositionGroup
    top_left: Point
    original_group: CompositionGroup
    status: str = "Pending Connection"

    @property
    def bounds(self) -> Rectangle:
        """World-space bounding box of this staged group."""
        return Rectangle(self.top_left.x, self.top_left.y, self.group.width, self.group.height)

    @property
    def world_group(self) -> CompositionGroup:
        """Return a copy of the group translated to world coordinates."""
        return translate_group(self.group, self.top_left.x, self.top_left.y)


def _scale_point(pt: Point, sx: float, sy: float) -> Point:
    return Point(pt.x * sx, pt.y * sy)


def _scale_rect(rect: Rectangle, sx: float, sy: float) -> Rectangle:
    return Rectangle(rect.x * sx, rect.y * sy, rect.width * sx, rect.height * sy)


def scale_composition_group(
    group: CompositionGroup,
    scale_x: float,
    scale_y: float,
    uniform: bool = False,
) -> CompositionGroup:
    """Scale all components of `group` around local origin (0, 0) while preserving relationships."""
    sx = float(scale_x)
    sy = sx if uniform else float(scale_y)
    if sx <= 0.0 or sy <= 0.0:
        raise ValueError("Scale factors must be strictly positive (> 0)")

    wall_scale = sx if uniform else min(sx, sy)
    scaled_walls: list[Wall] = []
    for w in group.walls:
        new_thick = max(0.05, min(1.0, round(w.thickness * wall_scale, 3)))
        scaled_walls.append(
            Wall(
                id=w.id,
                start=_scale_point(w.segment.start, sx, sy),
                end=_scale_point(w.segment.end, sx, sy),
                thickness=new_thick,
                wall_type=w.wall_type,
                alignment=w.alignment,
            )
        )

    scaled_doors: list[Doorway] = []
    for d in group.doorways:
        seg = LineSegment(_scale_point(d.segment.start, sx, sy), _scale_point(d.segment.end, sx, sy))
        scaled_doors.append(
            Doorway(
                id=d.id,
                connected_area_ids=d.connected_area_ids,
                segment=seg,
                width=max(1e-4, seg.length),
            )
        )

    scaled_exits: list[Exit] = []
    for e in group.exits:
        if e.segment is not None:
            seg = LineSegment(_scale_point(e.segment.start, sx, sy), _scale_point(e.segment.end, sx, sy))
            scaled_exits.append(
                Exit(
                    id=e.id,
                    segment=seg,
                    width=max(1e-4, seg.length),
                    boundary=e.boundary,
                    connected_area_id=e.connected_area_id,
                    is_open=e.is_open,
                )
            )

    return CompositionGroup(
        name=group.name,
        width=max(0.1, group.width * sx),
        height=max(0.1, group.height * sy),
        walkable_areas=[
            WalkableArea(
                id=a.id,
                bounds=_scale_rect(a.bounds, sx, sy),
                connected_area_ids=list(a.connected_area_ids),
                area_type=a.area_type,
            )
            for a in group.walkable_areas
        ],
        walls=scaled_walls,
        obstacles=[Obstacle(id=o.id, bounds=_scale_rect(o.bounds, sx, sy)) for o in group.obstacles],
        exits=scaled_exits,
        doorways=scaled_doors,
        spawn_regions=[
            SpawnRegion(
                id=s.id,
                bounds=_scale_rect(s.bounds, sx, sy),
                walkable_area_id=s.walkable_area_id,
                weight=s.weight,
            )
            for s in group.spawn_regions
        ],
        metadata=copy.deepcopy(group.metadata),
        source_kind=group.source_kind,
        is_structural_group=group.is_structural_group,
    )


def scale_building_layout(
    building: Building,
    scale_x: float,
    scale_y: float,
    uniform: bool = False,
    validate_fn=None,
) -> tuple[bool, str]:
    """Scale an entire canonical Building layout uniformly or non-uniformly with full rollback."""
    orig_w, orig_h = building.width, building.height
    orig_areas = copy.deepcopy(building.walkable_areas)
    orig_walls = copy.deepcopy(building.walls)
    orig_obs = copy.deepcopy(building.obstacles)
    orig_exits = copy.deepcopy(building.exits)
    orig_doors = copy.deepcopy(building.doorways)
    orig_spawns = copy.deepcopy(building.spawn_regions)

    group = CompositionGroup(
        name=building.id,
        width=building.width,
        height=building.height,
        walkable_areas=copy.deepcopy(building.walkable_areas),
        walls=copy.deepcopy(building.walls),
        obstacles=copy.deepcopy(building.obstacles),
        exits=copy.deepcopy(building.exits),
        doorways=copy.deepcopy(building.doorways),
        spawn_regions=copy.deepcopy(building.spawn_regions),
        source_kind="layout",
        is_structural_group=True,
    )
    try:
        scaled = scale_composition_group(group, scale_x, scale_y, uniform=uniform)
    except Exception as exc:
        return (False, f"Scale rejected: {exc}")

    # Enforce minimum doorway/exit widths (0.8m) and obstacle/spawn sizes
    for d in scaled.doorways:
        if d.width < 0.8 - EPSILON:
            return (False, f"Scale rejected: doorway '{d.id}' width {d.width:.2f}m < 0.80m")
    for e in scaled.exits:
        if e.width < 0.8 - EPSILON:
            return (False, f"Scale rejected: exit '{e.id}' width {e.width:.2f}m < 0.80m")
    for o in scaled.obstacles:
        if o.bounds.width < 0.3 - EPSILON or o.bounds.height < 0.3 - EPSILON:
            return (False, f"Scale rejected: obstacle '{o.id}' below 0.30m minimum")
    for s in scaled.spawn_regions:
        if s.bounds.width < 0.5 - EPSILON or s.bounds.height < 0.5 - EPSILON:
            return (False, f"Scale rejected: spawn '{s.id}' below 0.50m minimum")

    building.width = scaled.width
    building.height = scaled.height
    building.walkable_areas = scaled.walkable_areas
    building.walls = scaled.walls
    building.obstacles = scaled.obstacles
    building.exits = scaled.exits
    building.doorways = scaled.doorways
    building.spawn_regions = scaled.spawn_regions

    err = validate_fn(building) if validate_fn is not None else None
    if err is None and validate_fn is None:
        try:
            building.validate()
        except Exception as exc:
            err = str(exc)

    if err is not None:
        building.width = orig_w
        building.height = orig_h
        building.walkable_areas = orig_areas
        building.walls = orig_walls
        building.obstacles = orig_obs
        building.exits = orig_exits
        building.doorways = orig_doors
        building.spawn_regions = orig_spawns
        return (False, f"Scale rejected: {err}")

    return (True, f"Scaled layout to {building.width:.1f}x{building.height:.1f}m")


def all_used_ids(building: Building, staged_groups: list[StagedGroup]) -> set[str]:
    """Return all IDs across the committed Building and all staged groups."""
    used = _all_ids(building)
    for sg in staged_groups:
        g = sg.group
        used.update(a.id for a in g.walkable_areas)
        used.update(w.id for w in g.walls)
        used.update(o.id for o in g.obstacles)
        used.update(e.id for e in g.exits)
        used.update(d.id for d in g.doorways)
        used.update(s.id for s in g.spawn_regions)
    return used


def remap_group_ids_for_staging(group: CompositionGroup, used_ids: set[str]) -> CompositionGroup:
    """Regenerate colliding IDs in `group` while preserving all internal references."""
    local_used = set(used_ids)
    area_map: dict[str, str] = {}
    new_areas: list[WalkableArea] = []

    for area in group.walkable_areas:
        prefix = "corridor" if area.area_type == "corridor" else "room"
        nid = _allocate_unique_id(area.id, local_used, prefix)
        area_map[area.id] = nid
        new_areas.append(
            WalkableArea(
                id=nid,
                bounds=copy.deepcopy(area.bounds),
                connected_area_ids=[],
                area_type=area.area_type,
            )
        )

    for orig_a, new_a in zip(group.walkable_areas, new_areas):
        new_a.connected_area_ids = [area_map[cid] for cid in orig_a.connected_area_ids if cid in area_map]

    new_walls = [
        Wall(
            id=_allocate_unique_id(w.id, local_used, "wall"),
            start=Point(w.segment.start.x, w.segment.start.y),
            end=Point(w.segment.end.x, w.segment.end.y),
            thickness=w.thickness,
            wall_type=w.wall_type,
            alignment=w.alignment,
        )
        for w in group.walls
    ]
    new_obstacles = [
        Obstacle(id=_allocate_unique_id(o.id, local_used, "obs"), bounds=copy.deepcopy(o.bounds))
        for o in group.obstacles
    ]
    new_doors = [
        Doorway(
            id=_allocate_unique_id(d.id, local_used, "door"),
            connected_area_ids=(
                area_map.get(d.area_a_id, d.area_a_id),
                area_map.get(d.area_b_id, d.area_b_id),
            ),
            segment=LineSegment(Point(d.segment.start.x, d.segment.start.y), Point(d.segment.end.x, d.segment.end.y)),
            width=d.width,
        )
        for d in group.doorways
    ]
    new_exits = [
        Exit(
            id=_allocate_unique_id(e.id, local_used, "exit"),
            segment=LineSegment(Point(e.segment.start.x, e.segment.start.y), Point(e.segment.end.x, e.segment.end.y))
            if e.segment is not None
            else None,
            width=e.width,
            boundary=e.boundary,
            connected_area_id=area_map.get(e.connected_area_id, e.connected_area_id),
            is_open=e.is_open,
        )
        for e in group.exits
    ]
    new_spawns = [
        SpawnRegion(
            id=_allocate_unique_id(s.id, local_used, "spawn"),
            bounds=copy.deepcopy(s.bounds),
            walkable_area_id=area_map.get(s.walkable_area_id, s.walkable_area_id),
            weight=s.weight,
        )
        for s in group.spawn_regions
    ]

    return CompositionGroup(
        name=group.name,
        width=group.width,
        height=group.height,
        walkable_areas=new_areas,
        walls=new_walls,
        obstacles=new_obstacles,
        exits=new_exits,
        doorways=new_doors,
        spawn_regions=new_spawns,
        metadata=copy.deepcopy(group.metadata),
        source_kind=group.source_kind,
        is_structural_group=group.is_structural_group,
    )


def validate_staged_group(
    building: Building,
    staged_groups: list[StagedGroup],
    candidate: StagedGroup,
    validate_fn,
    exclude_group_id: Optional[str] = None,
) -> Optional[str]:
    """Validate a staged group's bounds, non-overlap with committed/staged areas, and internal integrity."""
    eps = 1e-4
    b = candidate.bounds
    if b.left < -eps or b.top < -eps or b.right > building.width + eps or b.bottom > building.height + eps:
        return "Group extends outside building bounds"

    # Check overlaps against committed building areas and other staged groups
    for new_area in candidate.world_group.walkable_areas:
        for ex_area in building.walkable_areas:
            if rectangles_intersect(new_area.bounds, ex_area.bounds):
                return f"Overlaps committed area '{ex_area.id}'"
        for sg in staged_groups:
            if sg.group_id == exclude_group_id:
                continue
            for st_area in sg.world_group.walkable_areas:
                if rectangles_intersect(new_area.bounds, st_area.bounds):
                    return f"Overlaps staged group '{sg.group_id}'"

    # Enforce minimum doorway/exit widths and obstacle/spawn sizes
    g = candidate.group
    for d in g.doorways:
        if d.width < 0.8 - EPSILON:
            return f"Doorway '{d.id}' width {d.width:.2f}m below 0.80m minimum"
    for e in g.exits:
        if e.width < 0.8 - EPSILON:
            return f"Exit '{e.id}' width {e.width:.2f}m below 0.80m minimum"
    for o in g.obstacles:
        if o.bounds.width < 0.3 - EPSILON or o.bounds.height < 0.3 - EPSILON:
            return f"Obstacle '{o.id}' below 0.30m minimum"
    for s in g.spawn_regions:
        if s.bounds.width < 0.5 - EPSILON or s.bounds.height < 0.5 - EPSILON:
            return f"SpawnRegion '{s.id}' below 0.50m minimum"

    # Validate internal geometry & connectivity in local group frame
    try:
        local_bld = Building(
            id=f"staged_{candidate.group_id}",
            width=g.width,
            height=g.height,
            walkable_areas=copy.deepcopy(g.walkable_areas),
            walls=copy.deepcopy(g.walls),
            obstacles=copy.deepcopy(g.obstacles),
            exits=copy.deepcopy(g.exits),
            doorways=copy.deepcopy(g.doorways),
            spawn_regions=copy.deepcopy(g.spawn_regions),
        )
    except Exception as exc:
        return str(exc)

    return validate_fn(local_bld)
