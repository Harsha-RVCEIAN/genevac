"""Geometry composition utilities for assembling valid walls, doors, exits, and rooms."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

from genevac.environment.geometry import (
    LineSegment,
    Point,
    Rectangle,
    Wall,
    WallAlignment,
    WallType,
)
from genevac.environment.models import Doorway, Exit, WalkableArea

EPSILON: float = 1e-6


class GeometryComposer:
    """Mathematical and geometric utilities for composing validated building structures."""

    @staticmethod
    def compute_shared_boundary(rect_a: Rectangle, rect_b: Rectangle) -> Optional[LineSegment]:
        """Calculate the 1D intersection segment between two adjacent rectangles.

        Returns:
            LineSegment if rect_a and rect_b share a contiguous edge of non-zero length,
            or None if they do not touch or touch only at an infinitesimal corner point.
        """
        # 1. Vertical adjacency: A is left of B (rect_a.right == rect_b.left)
        if math.isclose(rect_a.right, rect_b.left, abs_tol=EPSILON):
            y_start = max(rect_a.top, rect_b.top)
            y_end = min(rect_a.bottom, rect_b.bottom)
            if y_end - y_start > EPSILON:
                x = rect_a.right
                return LineSegment(Point(x, y_start), Point(x, y_end))

        # 2. Vertical adjacency: B is left of A (rect_b.right == rect_a.left)
        if math.isclose(rect_b.right, rect_a.left, abs_tol=EPSILON):
            y_start = max(rect_a.top, rect_b.top)
            y_end = min(rect_a.bottom, rect_b.bottom)
            if y_end - y_start > EPSILON:
                x = rect_b.right
                return LineSegment(Point(x, y_start), Point(x, y_end))

        # 3. Horizontal adjacency: A is above B (rect_a.bottom == rect_b.top)
        if math.isclose(rect_a.bottom, rect_b.top, abs_tol=EPSILON):
            x_start = max(rect_a.left, rect_b.left)
            x_end = min(rect_a.right, rect_b.right)
            if x_end - x_start > EPSILON:
                y = rect_a.bottom
                return LineSegment(Point(x_start, y), Point(x_end, y))

        # 4. Horizontal adjacency: B is above A (rect_b.bottom == rect_a.top)
        if math.isclose(rect_b.bottom, rect_a.top, abs_tol=EPSILON):
            x_start = max(rect_a.left, rect_b.left)
            x_end = min(rect_a.right, rect_b.right)
            if x_end - x_start > EPSILON:
                y = rect_b.bottom
                return LineSegment(Point(x_start, y), Point(x_end, y))

        return None

    @staticmethod
    def create_doorway_on_boundary(
        doorway_id: str,
        area_a_id: str,
        area_b_id: str,
        boundary_seg: LineSegment,
        width: float,
        offset: float = 0.0,
    ) -> Doorway:
        """Create a Doorway centered on the boundary segment with optional lateral offset.

        Raises:
            ValueError: If doorway width or offset exceeds the boundary segment length.
        """
        seg_len = boundary_seg.length
        if width > seg_len + EPSILON:
            raise ValueError(
                f"Doorway width {width:.3f}m exceeds shared boundary length {seg_len:.3f}m"
            )

        is_vertical = math.isclose(boundary_seg.start.x, boundary_seg.end.x, abs_tol=EPSILON)

        if is_vertical:
            x = boundary_seg.start.x
            y_min = min(boundary_seg.start.y, boundary_seg.end.y)
            y_max = max(boundary_seg.start.y, boundary_seg.end.y)
            mid_y = (y_min + y_max) / 2.0 + offset
            d_start_y = mid_y - width / 2.0
            d_end_y = mid_y + width / 2.0

            if d_start_y < y_min - EPSILON or d_end_y > y_max + EPSILON:
                raise ValueError(
                    f"Doorway [{d_start_y:.3f}, {d_end_y:.3f}] extends beyond boundary [{y_min:.3f}, {y_max:.3f}]"
                )

            door_seg = LineSegment(Point(x, d_start_y), Point(x, d_end_y))
        else:
            y = boundary_seg.start.y
            x_min = min(boundary_seg.start.x, boundary_seg.end.x)
            x_max = max(boundary_seg.start.x, boundary_seg.end.x)
            mid_x = (x_min + x_max) / 2.0 + offset
            d_start_x = mid_x - width / 2.0
            d_end_x = mid_x + width / 2.0

            if d_start_x < x_min - EPSILON or d_end_x > x_max + EPSILON:
                raise ValueError(
                    f"Doorway [{d_start_x:.3f}, {d_end_x:.3f}] extends beyond boundary [{x_min:.3f}, {x_max:.3f}]"
                )

            door_seg = LineSegment(Point(d_start_x, y), Point(d_end_x, y))

        return Doorway(
            id=doorway_id,
            connected_area_ids=(area_a_id, area_b_id),
            segment=door_seg,
            width=width,
        )

    @staticmethod
    def create_boundary_exit(
        exit_id: str,
        boundary: str,
        building_width: float,
        building_height: float,
        width: float,
        offset: float = 0.0,
        connected_area_id: str = "main",
        is_open: bool = True,
    ) -> Exit:
        """Create an Exit on a specified perimeter boundary with optional lateral offset from edge center."""
        norm_b = boundary.lower().strip()
        half_w = width / 2.0

        if norm_b == "left":
            center_y = building_height / 2.0 + offset
            start_y = center_y - half_w
            end_y = center_y + half_w
            if start_y < -EPSILON or end_y > building_height + EPSILON:
                raise ValueError(
                    f"Exit '{exit_id}' on boundary 'left' with offset {offset}m and width {width}m "
                    f"spans Y [{start_y:.2f}, {end_y:.2f}], extending outside [0.0, {building_height:.2f}]"
                )
            seg = LineSegment(Point(0.0, start_y), Point(0.0, end_y))
        elif norm_b == "right":
            center_y = building_height / 2.0 + offset
            start_y = center_y - half_w
            end_y = center_y + half_w
            if start_y < -EPSILON or end_y > building_height + EPSILON:
                raise ValueError(
                    f"Exit '{exit_id}' on boundary 'right' with offset {offset}m and width {width}m "
                    f"spans Y [{start_y:.2f}, {end_y:.2f}], extending outside [0.0, {building_height:.2f}]"
                )
            seg = LineSegment(Point(building_width, start_y), Point(building_width, end_y))
        elif norm_b == "top":
            center_x = building_width / 2.0 + offset
            start_x = center_x - half_w
            end_x = center_x + half_w
            if start_x < -EPSILON or end_x > building_width + EPSILON:
                raise ValueError(
                    f"Exit '{exit_id}' on boundary 'top' with offset {offset}m and width {width}m "
                    f"spans X [{start_x:.2f}, {end_x:.2f}], extending outside [0.0, {building_width:.2f}]"
                )
            seg = LineSegment(Point(start_x, 0.0), Point(end_x, 0.0))
        elif norm_b == "bottom":
            center_x = building_width / 2.0 + offset
            start_x = center_x - half_w
            end_x = center_x + half_w
            if start_x < -EPSILON or end_x > building_width + EPSILON:
                raise ValueError(
                    f"Exit '{exit_id}' on boundary 'bottom' with offset {offset}m and width {width}m "
                    f"spans X [{start_x:.2f}, {end_x:.2f}], extending outside [0.0, {building_width:.2f}]"
                )
            seg = LineSegment(Point(start_x, building_height), Point(end_x, building_height))
        else:
            raise ValueError(f"Invalid boundary '{boundary}'. Must be 'left', 'right', 'top', or 'bottom'.")

        return Exit(
            id=exit_id,
            segment=seg,
            width=width,
            boundary=norm_b,
            connected_area_id=connected_area_id,
            is_open=is_open,
        )

    @staticmethod
    def split_segment_by_intervals(
        total_start: float,
        total_end: float,
        openings: Sequence[Tuple[float, float]],
    ) -> List[Tuple[float, float]]:
        """Split 1D interval [total_start, total_end] into solid intervals excluding openings.

        Args:
            total_start: Start coordinate of line.
            total_end: End coordinate of line.
            openings: List of (open_start, open_end) tuples.

        Returns:
            List of (start, end) tuples representing solid wall spans.
        """
        if total_end <= total_start + EPSILON:
            return []

        # Normalize and sort opening intervals
        sorted_openings: List[Tuple[float, float]] = []
        for o_start, o_end in openings:
            s = max(total_start, min(o_start, o_end))
            e = min(total_end, max(o_start, o_end))
            if e > s + EPSILON:
                sorted_openings.append((s, e))

        sorted_openings.sort(key=lambda item: item[0])

        # Merge overlapping openings
        merged_openings: List[Tuple[float, float]] = []
        for s, e in sorted_openings:
            if not merged_openings:
                merged_openings.append((s, e))
            else:
                last_s, last_e = merged_openings[-1]
                if s <= last_e + EPSILON:
                    merged_openings[-1] = (last_s, max(last_e, e))
                else:
                    merged_openings.append((s, e))

        # Compute solid complement intervals
        solid_intervals: List[Tuple[float, float]] = []
        current = total_start

        for open_s, open_e in merged_openings:
            if open_s > current + EPSILON:
                solid_intervals.append((current, open_s))
            current = max(current, open_e)

        if current < total_end - EPSILON:
            solid_intervals.append((current, total_end))

        return solid_intervals

    @classmethod
    def create_exterior_walls(
        cls,
        width: float,
        height: float,
        exits: Sequence[Exit],
        wall_thickness: float = 0.2,
        id_prefix: str = "wall_ext",
    ) -> List[Wall]:
        """Generate exterior perimeter walls with openings split around all exits.

        Exterior walls use inward alignment:
        - Top: POSITIVE (+Y inward)
        - Bottom: NEGATIVE (-Y inward)
        - Left: POSITIVE (+X inward)
        - Right: NEGATIVE (-X inward)
        """
        walls: List[Wall] = []
        wall_idx = 0

        # Group exits by boundary edge
        exits_top: List[Tuple[float, float]] = []
        exits_bottom: List[Tuple[float, float]] = []
        exits_left: List[Tuple[float, float]] = []
        exits_right: List[Tuple[float, float]] = []

        for ex in exits:
            seg = ex.segment
            if ex.boundary == "top":
                exits_top.append((min(seg.start.x, seg.end.x), max(seg.start.x, seg.end.x)))
            elif ex.boundary == "bottom":
                exits_bottom.append((min(seg.start.x, seg.end.x), max(seg.start.x, seg.end.x)))
            elif ex.boundary == "left":
                exits_left.append((min(seg.start.y, seg.end.y), max(seg.start.y, seg.end.y)))
            elif ex.boundary == "right":
                exits_right.append((min(seg.start.y, seg.end.y), max(seg.start.y, seg.end.y)))

        # 1. Top boundary (Y = 0.0, X in [0, width])
        for s, e in cls.split_segment_by_intervals(0.0, width, exits_top):
            walls.append(
                Wall(
                    id=f"{id_prefix}_top_{wall_idx}",
                    start=Point(s, 0.0),
                    end=Point(e, 0.0),
                    thickness=wall_thickness,
                    wall_type=WallType.EXTERIOR,
                    alignment=WallAlignment.POSITIVE,
                )
            )
            wall_idx += 1

        # 2. Bottom boundary (Y = height, X in [0, width])
        for s, e in cls.split_segment_by_intervals(0.0, width, exits_bottom):
            walls.append(
                Wall(
                    id=f"{id_prefix}_bottom_{wall_idx}",
                    start=Point(s, height),
                    end=Point(e, height),
                    thickness=wall_thickness,
                    wall_type=WallType.EXTERIOR,
                    alignment=WallAlignment.NEGATIVE,
                )
            )
            wall_idx += 1

        # 3. Left boundary (X = 0.0, Y in [0, height])
        for s, e in cls.split_segment_by_intervals(0.0, height, exits_left):
            walls.append(
                Wall(
                    id=f"{id_prefix}_left_{wall_idx}",
                    start=Point(0.0, s),
                    end=Point(0.0, e),
                    thickness=wall_thickness,
                    wall_type=WallType.EXTERIOR,
                    alignment=WallAlignment.POSITIVE,
                )
            )
            wall_idx += 1

        # 4. Right boundary (X = width, Y in [0, height])
        for s, e in cls.split_segment_by_intervals(0.0, height, exits_right):
            walls.append(
                Wall(
                    id=f"{id_prefix}_right_{wall_idx}",
                    start=Point(width, s),
                    end=Point(width, e),
                    thickness=wall_thickness,
                    wall_type=WallType.EXTERIOR,
                    alignment=WallAlignment.NEGATIVE,
                )
            )
            wall_idx += 1

        return walls

    @classmethod
    def create_interior_wall_with_doors(
        cls,
        wall_seg: LineSegment,
        doorways: Sequence[Doorway],
        wall_thickness: float = 0.2,
        alignment: WallAlignment = WallAlignment.CENTER,
        id_prefix: str = "wall_int",
    ) -> List[Wall]:
        """Create interior dividing walls along wall_seg, splitting around doorways."""
        is_vertical = math.isclose(wall_seg.start.x, wall_seg.end.x, abs_tol=EPSILON)
        walls: List[Wall] = []
        openings: List[Tuple[float, float]] = []

        if is_vertical:
            x = wall_seg.start.x
            total_s = min(wall_seg.start.y, wall_seg.end.y)
            total_e = max(wall_seg.start.y, wall_seg.end.y)
            for d in doorways:
                if math.isclose(d.segment.start.x, x, abs_tol=EPSILON) and math.isclose(
                    d.segment.end.x, x, abs_tol=EPSILON
                ):
                    openings.append(
                        (min(d.segment.start.y, d.segment.end.y), max(d.segment.start.y, d.segment.end.y))
                    )
            intervals = cls.split_segment_by_intervals(total_s, total_e, openings)
            for idx, (s, e) in enumerate(intervals):
                walls.append(
                    Wall(
                        id=f"{id_prefix}_{idx}",
                        start=Point(x, s),
                        end=Point(x, e),
                        thickness=wall_thickness,
                        wall_type=WallType.INTERIOR,
                        alignment=alignment,
                    )
                )
        else:
            y = wall_seg.start.y
            total_s = min(wall_seg.start.x, wall_seg.end.x)
            total_e = max(wall_seg.start.x, wall_seg.end.x)
            for d in doorways:
                if math.isclose(d.segment.start.y, y, abs_tol=EPSILON) and math.isclose(
                    d.segment.end.y, y, abs_tol=EPSILON
                ):
                    openings.append(
                        (min(d.segment.start.x, d.segment.end.x), max(d.segment.start.x, d.segment.end.x))
                    )
            intervals = cls.split_segment_by_intervals(total_s, total_e, openings)
            for idx, (s, e) in enumerate(intervals):
                walls.append(
                    Wall(
                        id=f"{id_prefix}_{idx}",
                        start=Point(s, y),
                        end=Point(e, y),
                        thickness=wall_thickness,
                        wall_type=WallType.INTERIOR,
                        alignment=alignment,
                    )
                )

        return walls

