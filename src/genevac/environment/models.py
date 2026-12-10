"""Environment domain models for GenEvac-Sentinel.

Includes:
- WalkableArea
- Doorway
- Obstacle
- Exit
- Building (with comprehensive topological, geometric, and footprint validation)
- Re-exports of Wall, WallType, WallAlignment from geometry
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Optional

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

EPSILON = 1e-6

__all__ = [
    "Wall",
    "WallType",
    "WallAlignment",
    "WalkableArea",
    "Doorway",
    "Obstacle",
    "Exit",
    "SpawnRegion",
    "Building",
]


@dataclass
class WalkableArea:
    """A walkable rectangular zone (room or corridor) in the building."""

    id: str
    bounds: Rectangle
    connected_area_ids: list[str] = field(default_factory=list)
    area_type: str = "room"

    def __post_init__(self) -> None:
        if not self.id or not isinstance(self.id, str):
            raise ValueError(f"WalkableArea ID must be a non-empty string, got {self.id!r}")
        if not isinstance(self.bounds, Rectangle):
            raise TypeError(f"bounds must be a Rectangle, got {type(self.bounds)}")
        self.connected_area_ids = list(self.connected_area_ids)


@dataclass
class Doorway:
    """An explicit portal/doorway connecting two walkable areas."""

    id: str
    connected_area_ids: tuple[str, str]
    segment: LineSegment
    width: float

    def __post_init__(self) -> None:
        if not self.id or not isinstance(self.id, str):
            raise ValueError(f"Doorway ID must be a non-empty string, got {self.id!r}")
        if not isinstance(self.connected_area_ids, (tuple, list)) or len(self.connected_area_ids) != 2:
            raise ValueError(
                f"Doorway connected_area_ids must contain exactly 2 area IDs, got {self.connected_area_ids!r}"
            )
        self.connected_area_ids = (str(self.connected_area_ids[0]), str(self.connected_area_ids[1]))
        if self.connected_area_ids[0] == self.connected_area_ids[1]:
            raise ValueError(f"Doorway '{self.id}' cannot connect an area to itself: {self.connected_area_ids[0]}")
        if not isinstance(self.segment, LineSegment):
            raise TypeError(f"Doorway segment must be a LineSegment, got {type(self.segment)}")
        self.width = float(self.width)
        if self.width <= 0:
            raise ValueError(f"Doorway width must be strictly positive (> 0), got {self.width}")

    @property
    def area_a_id(self) -> str:
        """First connected walkable area ID."""
        return self.connected_area_ids[0]

    @property
    def area_b_id(self) -> str:
        """Second connected walkable area ID."""
        return self.connected_area_ids[1]

    def connects(self, area_1: str, area_2: str) -> bool:
        """Check if this doorway connects the specified two areas in either direction."""
        return (self.connected_area_ids == (area_1, area_2)) or (self.connected_area_ids == (area_2, area_1))


@dataclass
class Obstacle:
    """A static rectangular obstacle within the building."""

    id: str
    bounds: Union[Rectangle, Tuple[float, float, float, float]]

    def __post_init__(self) -> None:
        if not self.id or not isinstance(self.id, str):
            raise ValueError(f"Obstacle ID must be a non-empty string, got {self.id!r}")
        if isinstance(self.bounds, (tuple, list)) and len(self.bounds) == 4:
            min_x, min_y, max_x, max_y = (float(v) for v in self.bounds)
            object.__setattr__(self, "bounds", Rectangle(min_x, min_y, max_x - min_x, max_y - min_y))
        elif not isinstance(self.bounds, Rectangle):
            raise TypeError(f"bounds must be a Rectangle or 4-tuple, got {type(self.bounds)}")

    @property
    def x(self) -> float:
        """Top-left X coordinate in meters."""
        return self.bounds.x

    @property
    def y(self) -> float:
        """Top-left Y coordinate in meters."""
        return self.bounds.y

    @property
    def width(self) -> float:
        """Width in meters."""
        return self.bounds.width

    @property
    def height(self) -> float:
        """Height in meters."""
        return self.bounds.height


@dataclass
class Exit:
    """An exterior boundary exit opening connected to an accessible walkable area."""

    id: str
    segment: Optional[LineSegment] = None
    width: float = 2.0
    boundary: str = "bottom"  # "left", "right", "bottom", "top"
    connected_area_id: str = "exterior"
    is_open: bool = True
    position: Optional[Tuple[float, float]] = None

    def __post_init__(self) -> None:
        if not self.id or not isinstance(self.id, str):
            raise ValueError(f"Exit ID must be a non-empty string, got {self.id!r}")
        self.width = float(self.width)
        if self.width <= 0:
            raise ValueError(f"Exit width must be strictly positive (> 0), got {self.width}")

        if self.position is not None:
            px, py = float(self.position[0]), float(self.position[1])
            self.position = (px, py)
            if self.segment is None:
                hw = self.width / 2.0
                self.segment = LineSegment(Point(px - hw, py), Point(px + hw, py))
        elif self.segment is not None:
            if not isinstance(self.segment, LineSegment):
                raise TypeError(f"segment must be a LineSegment, got {type(self.segment)}")
            self.position = (self.segment.midpoint.x, self.segment.midpoint.y)
        else:
            raise TypeError("Exit requires either 'segment' (LineSegment) or 'position' (Tuple[float, float])")

        if not self.connected_area_id or not isinstance(self.connected_area_id, str):
            raise ValueError(f"connected_area_id must be a non-empty string, got {self.connected_area_id!r}")
        if not self.boundary or not isinstance(self.boundary, str):
            raise ValueError(f"boundary must be a non-empty string, got {self.boundary!r}")
        self.is_open = bool(self.is_open)

    def close(self) -> None:
        """Mark this exit as closed."""
        self.is_open = False

    def open(self) -> None:
        """Mark this exit as open."""
        self.is_open = True


@dataclass
class SpawnRegion:
    """A designated spatial zone for pedestrian spawning within a building."""

    id: str
    bounds: Rectangle
    walkable_area_id: str
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not self.id or not isinstance(self.id, str):
            raise ValueError(f"SpawnRegion ID must be a non-empty string, got {self.id!r}")
        if not isinstance(self.bounds, Rectangle):
            raise TypeError(f"bounds must be a Rectangle, got {type(self.bounds)}")
        if not self.walkable_area_id or not isinstance(self.walkable_area_id, str):
            raise ValueError(
                f"walkable_area_id must be a non-empty string, got {self.walkable_area_id!r}"
            )
        self.weight = float(self.weight)
        if self.weight <= 0.0:
            raise ValueError(f"SpawnRegion weight must be strictly positive (> 0), got {self.weight}")


@dataclass
class Building:
    """Top-level environment representation containing all building components."""

    id: str
    width: float
    height: float
    walkable_areas: list[WalkableArea] = field(default_factory=list)
    walls: list[Wall] = field(default_factory=list)
    obstacles: list[Obstacle] = field(default_factory=list)
    exits: list[Exit] = field(default_factory=list)
    doorways: list[Doorway] = field(default_factory=list)
    spawn_regions: list[SpawnRegion] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id or not isinstance(self.id, str):
            raise ValueError(f"Building ID must be a non-empty string, got {self.id!r}")
        self.width = float(self.width)
        self.height = float(self.height)
        if self.width <= 0:
            raise ValueError(f"Building width must be strictly positive (> 0), got {self.width}")
        if self.height <= 0:
            raise ValueError(f"Building height must be strictly positive (> 0), got {self.height}")

        self.walkable_areas = list(self.walkable_areas)
        self.walls = list(self.walls)
        self.obstacles = list(self.obstacles)
        self.exits = list(self.exits)
        self.doorways = list(self.doorways)
        self.spawn_regions = list(self.spawn_regions)
        if not isinstance(self.metadata, dict):
            try:
                self.metadata = dict(self.metadata)
            except Exception:
                self.metadata = {}

        self.validate()

    @property
    def exterior_boundary(self) -> Rectangle:
        """Bounding rectangle of the entire building."""
        return Rectangle(0.0, 0.0, self.width, self.height)

    @property
    def complexity_score(self) -> float:
        """Return the layout complexity score [0.0, 1.0], from metadata or calculated on demand."""
        if isinstance(self.metadata, dict) and "complexity_score" in self.metadata:
            return float(self.metadata["complexity_score"])
        from genevac.environment.generation.complexity import compute_layout_complexity

        return compute_layout_complexity(self).score

    def get_walkable_area(self, area_id: str) -> Optional[WalkableArea]:
        """Look up a walkable area by its ID."""
        for area in self.walkable_areas:
            if area.id == area_id:
                return area
        return None

    def get_doorway(self, doorway_id: str) -> Optional[Doorway]:
        """Look up a doorway by its ID."""
        for door in self.doorways:
            if door.id == doorway_id:
                return door
        return None

    def get_exit(self, exit_id: str) -> Optional[Exit]:
        """Look up an exit by its ID."""
        for ex in self.exits:
            if ex.id == exit_id:
                return ex
        return None

    def get_spawn_region(self, spawn_region_id: str) -> Optional[SpawnRegion]:
        """Look up a spawn region by its ID."""
        for sr in self.spawn_regions:
            if sr.id == spawn_region_id:
                return sr
        return None

    def get_wall(self, wall_id: str) -> Optional[Wall]:
        """Look up a wall by its ID."""
        for wall in self.walls:
            if wall.id == wall_id:
                return wall
        return None

    def get_obstacle(self, obstacle_id: str) -> Optional[Obstacle]:
        """Look up an obstacle by its ID."""
        for obs in self.obstacles:
            if obs.id == obstacle_id:
                return obs
        return None

    def get_exterior_walls(self) -> list[Wall]:
        """Return all exterior walls."""
        return [w for w in self.walls if w.wall_type == WallType.EXTERIOR]

    def get_interior_walls(self) -> list[Wall]:
        """Return all interior walls."""
        return [w for w in self.walls if w.wall_type == WallType.INTERIOR]

    def validate(self) -> None:
        """Perform comprehensive validation of all building components and relationships."""
        # 1. Unique IDs check across all component categories
        all_ids: set[str] = set()
        for category_name, collection in [
            ("walkable_areas", self.walkable_areas),
            ("walls", self.walls),
            ("obstacles", self.obstacles),
            ("exits", self.exits),
            ("doorways", self.doorways),
            ("spawn_regions", self.spawn_regions),
        ]:
            category_ids: set[str] = set()
            for item in collection:
                if item.id in category_ids:
                    raise ValueError(f"Duplicate ID '{item.id}' found in {category_name}")
                if item.id in all_ids:
                    raise ValueError(f"Duplicate ID '{item.id}' reused across building components")
                category_ids.add(item.id)
                all_ids.add(item.id)

        # 2. Walkable areas bounds and reciprocal connectivity check
        known_area_ids = {a.id for a in self.walkable_areas}
        area_map = {a.id: a for a in self.walkable_areas}

        for area in self.walkable_areas:
            if (
                area.bounds.left < -EPSILON
                or area.bounds.right > self.width + EPSILON
                or area.bounds.top < -EPSILON
                or area.bounds.bottom > self.height + EPSILON
            ):
                raise ValueError(
                    f"Walkable area '{area.id}' extends outside building bounds "
                    f"[0.0, {self.width}] x [0.0, {self.height}]"
                )

            # Check connectivity references
            for target_id in area.connected_area_ids:
                if target_id == area.id:
                    raise ValueError(f"Walkable area '{area.id}' cannot reference itself in connected_area_ids")
                if target_id not in known_area_ids:
                    raise ValueError(
                        f"Walkable area '{area.id}' references non-existent connected area '{target_id}'"
                    )
                # Reciprocal connectivity verification
                target_area = area_map[target_id]
                if area.id not in target_area.connected_area_ids:
                    raise ValueError(
                        f"Connectivity between '{area.id}' and '{target_id}' is not reciprocal: "
                        f"'{target_id}' does not list '{area.id}'"
                    )

        # 3. Complete walkable-area graph connectivity check (BFS)
        if self.walkable_areas:
            start_id = self.walkable_areas[0].id
            visited: set[str] = {start_id}
            queue = deque([start_id])
            while queue:
                curr_id = queue.popleft()
                for neighbor_id in area_map[curr_id].connected_area_ids:
                    if neighbor_id not in visited:
                        visited.add(neighbor_id)
                        queue.append(neighbor_id)

            if len(visited) < len(self.walkable_areas):
                unreachable = sorted(list(known_area_ids - visited))
                raise ValueError(
                    f"Walkable area network is disconnected: unreachable areas {unreachable}"
                )

        # 3b. Verify distinct walkable areas do not overlap in 2D space
        for i in range(len(self.walkable_areas)):
            for j in range(i + 1, len(self.walkable_areas)):
                a1 = self.walkable_areas[i]
                a2 = self.walkable_areas[j]
                if rectangles_intersect(a1.bounds, a2.bounds):
                    raise ValueError(
                        f"Distinct walkable areas '{a1.id}' and '{a2.id}' overlap in 2D space"
                    )

        # 4. Walls bounds and physical footprint check
        for wall in self.walls:
            if math.isclose(wall.start.x, wall.end.x, abs_tol=EPSILON) and math.isclose(wall.start.y, wall.end.y, abs_tol=EPSILON):
                raise ValueError(
                    f"Wall '{wall.id}' has degenerate zero length: ({wall.start.x}, {wall.start.y}) == ({wall.end.x}, {wall.end.y})"
                )

            for pt_name, pt in [("start", wall.start), ("end", wall.end)]:
                if (
                    pt.x < -EPSILON
                    or pt.x > self.width + EPSILON
                    or pt.y < -EPSILON
                    or pt.y > self.height + EPSILON
                ):
                    raise ValueError(
                        f"Wall '{wall.id}' {pt_name} point ({pt.x}, {pt.y}) "
                        f"extends outside building bounds [0.0, {self.width}] x [0.0, {self.height}]"
                    )

            # Verify physical footprint enclosed within building boundaries
            fp = wall.footprint
            if (
                fp.left < -EPSILON
                or fp.right > self.width + EPSILON
                or fp.top < -EPSILON
                or fp.bottom > self.height + EPSILON
            ):
                raise ValueError(
                    f"Wall '{wall.id}' physical footprint [{fp.left:.2f}, {fp.right:.2f}] x "
                    f"[{fp.top:.2f}, {fp.bottom:.2f}] extends outside building bounds [0.0, {self.width}] x [0.0, {self.height}]"
                )

        # 5. Obstacles bounds and non-overlapping check
        for i in range(len(self.obstacles)):
            obs = self.obstacles[i]
            if (
                obs.bounds.left < -EPSILON
                or obs.bounds.right > self.width + EPSILON
                or obs.bounds.top < -EPSILON
                or obs.bounds.bottom > self.height + EPSILON
            ):
                raise ValueError(
                    f"Obstacle '{obs.id}' extends outside building bounds "
                    f"[0.0, {self.width}] x [0.0, {self.height}]"
                )

            # Pairwise non-overlapping verification among obstacles
            for j in range(i + 1, len(self.obstacles)):
                other_obs = self.obstacles[j]
                if rectangles_intersect(obs.bounds, other_obs.bounds):
                    raise ValueError(
                        f"Obstacles '{obs.id}' and '{other_obs.id}' overlap in 2D space"
                    )

            # Obstacles must not penetrate solid walls
            for wall in self.walls:
                if wall.alignment == WallAlignment.CENTER:
                    # For interior walls with centered alignment, the wall centerline separates adjacent spaces.
                    # An obstacle penetrates the wall if it strictly straddles the wall centerline.
                    seg = wall.segment
                    if math.isclose(seg.start.y, seg.end.y, abs_tol=EPSILON):
                        y_wall = seg.start.y
                        x_min = min(seg.start.x, seg.end.x)
                        x_max = max(seg.start.x, seg.end.x)
                        if max(obs.bounds.left, x_min) < min(obs.bounds.right, x_max) - EPSILON:
                            if obs.bounds.top < y_wall - EPSILON and obs.bounds.bottom > y_wall + EPSILON:
                                raise ValueError(
                                    f"Obstacle '{obs.id}' penetrates physical footprint of solid wall '{wall.id}'"
                                )
                    elif math.isclose(seg.start.x, seg.end.x, abs_tol=EPSILON):
                        x_wall = seg.start.x
                        y_min = min(seg.start.y, seg.end.y)
                        y_max = max(seg.start.y, seg.end.y)
                        if max(obs.bounds.top, y_min) < min(obs.bounds.bottom, y_max) - EPSILON:
                            if obs.bounds.left < x_wall - EPSILON and obs.bounds.right > x_wall + EPSILON:
                                raise ValueError(
                                    f"Obstacle '{obs.id}' penetrates physical footprint of solid wall '{wall.id}'"
                                )
                    else:
                        if rectangles_intersect(obs.bounds, wall.footprint):
                            raise ValueError(
                                f"Obstacle '{obs.id}' penetrates physical footprint of solid wall '{wall.id}'"
                            )
                else:
                    # Exterior or directional wall: footprint represents the solid barrier
                    if rectangles_intersect(obs.bounds, wall.footprint):
                        raise ValueError(
                            f"Obstacle '{obs.id}' penetrates physical footprint of solid wall '{wall.id}'"
                        )

        # Helper for point in rectangle with tolerance
        def _rect_contains_point(rect: Rectangle, pt: Point) -> bool:
            return (
                rect.left - EPSILON <= pt.x <= rect.right + EPSILON
                and rect.top - EPSILON <= pt.y <= rect.bottom + EPSILON
            )

        # 6. Doorways validation
        for door in self.doorways:
            for pt_name, pt in [("start", door.segment.start), ("end", door.segment.end)]:
                if (
                    pt.x < -EPSILON
                    or pt.x > self.width + EPSILON
                    or pt.y < -EPSILON
                    or pt.y > self.height + EPSILON
                ):
                    raise ValueError(
                        f"Doorway '{door.id}' {pt_name} point ({pt.x}, {pt.y}) extends outside building bounds"
                    )

            # Check connected areas exist
            if door.area_a_id not in known_area_ids:
                raise ValueError(f"Doorway '{door.id}' references non-existent area '{door.area_a_id}'")
            if door.area_b_id not in known_area_ids:
                raise ValueError(f"Doorway '{door.id}' references non-existent area '{door.area_b_id}'")

            # Verify declared width matches segment length
            if not math.isclose(door.segment.length, door.width, abs_tol=EPSILON):
                raise ValueError(
                    f"Doorway '{door.id}' segment length ({door.segment.length:.3f} m) "
                    f"does not match declared width ({door.width:.3f} m)"
                )

            # Check doorway crossing segment is geometrically on the boundary of both connected areas
            area_a = area_map[door.area_a_id]
            area_b = area_map[door.area_b_id]
            if not (
                _rect_contains_point(area_a.bounds, door.segment.start)
                and _rect_contains_point(area_a.bounds, door.segment.end)
            ):
                raise ValueError(
                    f"Doorway '{door.id}' crossing segment is not on the boundary of '{door.area_a_id}'"
                )
            if not (
                _rect_contains_point(area_b.bounds, door.segment.start)
                and _rect_contains_point(area_b.bounds, door.segment.end)
            ):
                raise ValueError(
                    f"Doorway '{door.id}' crossing segment is not on the boundary of '{door.area_b_id}'"
                )

            # Check doorway areas are mutually declared in adjacency relationships
            if door.area_b_id not in area_map[door.area_a_id].connected_area_ids:
                raise ValueError(
                    f"Doorway '{door.id}' connects '{door.area_a_id}' and '{door.area_b_id}', "
                    f"but '{door.area_b_id}' is not in '{door.area_a_id}'.connected_area_ids"
                )

            # Ensure doorway is not blocked by a solid wall (checks both centerline and 2D footprint thickness)
            for wall in self.walls:
                if segments_overlap(wall.segment, door.segment) or segment_intersects_rect(
                    door.segment, wall.footprint
                ):
                    raise ValueError(
                        f"Doorway '{door.id}' opening is covered by solid wall '{wall.id}'"
                    )

            # Ensure doorway is not blocked by an obstacle
            for obs in self.obstacles:
                if segment_intersects_rect(door.segment, obs.bounds):
                    raise ValueError(
                        f"Doorway '{door.id}' opening is blocked by obstacle '{obs.id}'"
                    )

        # 7. Exits validation
        for ex in self.exits:
            for pt_name, pt in [("start", ex.segment.start), ("end", ex.segment.end)]:
                if (
                    pt.x < -EPSILON
                    or pt.x > self.width + EPSILON
                    or pt.y < -EPSILON
                    or pt.y > self.height + EPSILON
                ):
                    raise ValueError(
                        f"Exit '{ex.id}' {pt_name} point ({pt.x}, {pt.y}) extends outside building bounds"
                    )

            # Check connected area exists
            if ex.connected_area_id not in known_area_ids:
                raise ValueError(
                    f"Exit '{ex.id}' references non-existent walkable area '{ex.connected_area_id}'"
                )

            # Verify declared width matches segment length
            if not math.isclose(ex.segment.length, ex.width, abs_tol=EPSILON):
                raise ValueError(
                    f"Exit '{ex.id}' segment length ({ex.segment.length:.3f} m) "
                    f"does not match declared width ({ex.width:.3f} m)"
                )

            # Verify exit opening is on the boundary of its connected walkable area
            conn_area = area_map[ex.connected_area_id]
            if not (
                _rect_contains_point(conn_area.bounds, ex.segment.start)
                and _rect_contains_point(conn_area.bounds, ex.segment.end)
            ):
                raise ValueError(
                    f"Exit '{ex.id}' opening is not along the boundary of associated walkable area '{ex.connected_area_id}'"
                )

            # Check boundary alignment
            if ex.boundary == "left":
                if abs(ex.segment.start.x) > EPSILON or abs(ex.segment.end.x) > EPSILON:
                    raise ValueError(f"Exit '{ex.id}' specified on 'left' boundary but x != 0.0")
            elif ex.boundary == "right":
                if abs(ex.segment.start.x - self.width) > EPSILON or abs(ex.segment.end.x - self.width) > EPSILON:
                    raise ValueError(f"Exit '{ex.id}' specified on 'right' boundary but x != {self.width}")
            elif ex.boundary == "top":
                if abs(ex.segment.start.y) > EPSILON or abs(ex.segment.end.y) > EPSILON:
                    raise ValueError(f"Exit '{ex.id}' specified on 'top' boundary but y != 0.0")
            elif ex.boundary == "bottom":
                if abs(ex.segment.start.y - self.height) > EPSILON or abs(ex.segment.end.y - self.height) > EPSILON:
                    raise ValueError(f"Exit '{ex.id}' specified on 'bottom' boundary but y != {self.height}")

            # Ensure exit is not blocked by a solid wall (checks both centerline and 2D footprint thickness)
            for wall in self.walls:
                if segments_overlap(wall.segment, ex.segment) or segment_intersects_rect(
                    ex.segment, wall.footprint
                ):
                    raise ValueError(
                        f"Exit '{ex.id}' opening is covered by solid wall '{wall.id}'"
                    )

            # Ensure exit is not blocked by an obstacle
            for obs in self.obstacles:
                if segment_intersects_rect(ex.segment, obs.bounds):
                    raise ValueError(
                        f"Exit '{ex.id}' opening is blocked by obstacle '{obs.id}'"
                    )

        # 8. Spawn regions validation
        for sr in self.spawn_regions:
            for pt_name, pt in [
                ("top-left", Point(sr.bounds.left, sr.bounds.top)),
                ("bottom-right", Point(sr.bounds.right, sr.bounds.bottom)),
            ]:
                if (
                    pt.x < -EPSILON
                    or pt.x > self.width + EPSILON
                    or pt.y < -EPSILON
                    or pt.y > self.height + EPSILON
                ):
                    raise ValueError(
                        f"Spawn region '{sr.id}' {pt_name} point ({pt.x}, {pt.y}) extends outside building bounds"
                    )

            if sr.walkable_area_id not in known_area_ids:
                raise ValueError(
                    f"Spawn region '{sr.id}' references non-existent walkable area '{sr.walkable_area_id}'"
                )

            target_area = area_map[sr.walkable_area_id]
            if not (
                target_area.bounds.left - EPSILON <= sr.bounds.left
                and sr.bounds.right <= target_area.bounds.right + EPSILON
                and target_area.bounds.top - EPSILON <= sr.bounds.top
                and sr.bounds.bottom <= target_area.bounds.bottom + EPSILON
            ):
                raise ValueError(
                    f"Spawn region '{sr.id}' bounds [{sr.bounds.left:.2f}, {sr.bounds.right:.2f}] x "
                    f"[{sr.bounds.top:.2f}, {sr.bounds.bottom:.2f}] extend outside associated walkable area "
                    f"'{sr.walkable_area_id}' [{target_area.bounds.left:.2f}, {target_area.bounds.right:.2f}] x "
                    f"[{target_area.bounds.top:.2f}, {target_area.bounds.bottom:.2f}]"
                )

        # 9. Metadata validation
        if not isinstance(self.metadata, dict):
            raise TypeError(f"Building metadata must be a dict, got {type(self.metadata).__name__}")
