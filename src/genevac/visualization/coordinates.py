"""Coordinate conversion module for GenEvac-Sentinel visualization.

Converts 2D world coordinates (metres, top-left origin, X right, Y down)
to screen pixel coordinates while strictly preserving aspect ratio, centering
the building within the available viewport, and applying uniform margins.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from genevac.environment.geometry import Point, Rectangle


@dataclass
class Viewport:
    """Manages world-to-screen coordinate mapping with aspect ratio preservation and centering."""

    world_width: float
    world_height: float
    screen_width: int
    screen_height: int
    margin: float = 50.0
    top_offset: float = 60.0  # Room for title bar / header info
    bottom_offset: float = 50.0  # Room for bottom legend
    left_offset: float = 0.0  # Optional left panel (e.g., editor toolbar)
    right_offset: float = 0.0  # Optional right panel (e.g., editor properties)
    zoom: float = 1.0
    pan_x: float = 0.0
    pan_y: float = 0.0

    def __post_init__(self) -> None:
        if self.world_width <= 0 or self.world_height <= 0:
            raise ValueError("World dimensions must be strictly positive")
        if self.zoom <= 0:
            raise ValueError("Zoom factor must be strictly positive")
        self.recalculate()

    def recalculate(self) -> None:
        """Recalculate scale factor and centering offsets based on screen dimensions, zoom, and pan."""
        avail_w = max(
            10.0,
            float(self.screen_width) - self.left_offset - self.right_offset - 2.0 * self.margin,
        )
        avail_h = max(
            10.0,
            float(self.screen_height) - self.margin - self.top_offset - self.bottom_offset,
        )

        scale_x = avail_w / self.world_width
        scale_y = avail_h / self.world_height

        # Strict uniform scale factor preserves world aspect ratio without distortion
        base_scale = min(scale_x, scale_y)
        self.scale = base_scale * self.zoom

        # Rendered building dimensions in screen pixels
        self.building_px_w = self.world_width * self.scale
        self.building_px_h = self.world_height * self.scale

        # Base centered offsets at zoom=1.0, plus user pan offset
        self._base_offset_x = self.left_offset + self.margin + (avail_w - self.world_width * base_scale) / 2.0
        self._base_offset_y = self.top_offset + (avail_h - self.world_height * base_scale) / 2.0
        self.offset_x = self._base_offset_x + self.pan_x
        self.offset_y = self._base_offset_y + self.pan_y

    def zoom_at(
        self,
        factor: float,
        screen_point: tuple[float, float],
        min_zoom: float = 0.25,
        max_zoom: float = 10.0,
    ) -> None:
        """Zoom the viewport by `factor` keeping `screen_point` anchored to the same world point."""
        if factor <= 0:
            return
        world_pt = self.screen_to_world_point(screen_point)
        self.zoom = max(min_zoom, min(max_zoom, self.zoom * float(factor)))
        self.recalculate()
        self.pan_x = float(screen_point[0]) - self._base_offset_x - world_pt.x * self.scale
        self.pan_y = float(screen_point[1]) - self._base_offset_y - world_pt.y * self.scale
        self.recalculate()

    def pan_by(self, dx: float, dy: float) -> None:
        """Pan the viewport by (dx, dy) screen pixels."""
        self.pan_x += float(dx)
        self.pan_y += float(dy)
        self.recalculate()

    def reset_view(self) -> None:
        """Reset zoom and pan to default centered fit."""
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.recalculate()

    def update_screen_size(self, width: int, height: int) -> None:
        """Update screen size and recompute scale and offsets."""
        self.screen_width = max(100, int(width))
        self.screen_height = max(100, int(height))
        self.recalculate()

    def world_to_screen_x(self, world_x: float) -> float:
        """Convert a world X coordinate (metres) to screen X (pixels)."""
        return self.offset_x + float(world_x) * self.scale

    def world_to_screen_y(self, world_y: float) -> float:
        """Convert a world Y coordinate (metres) to screen Y (pixels)."""
        return self.offset_y + float(world_y) * self.scale

    def world_to_screen_point(
        self, point: Union[Point, tuple[float, float]]
    ) -> tuple[float, float]:
        """Convert a world point to screen pixel coordinates."""
        if isinstance(point, Point):
            wx, wy = point.x, point.y
        else:
            wx, wy = point[0], point[1]
        return (self.world_to_screen_x(wx), self.world_to_screen_y(wy))

    def world_to_screen_dim(self, meters: float) -> float:
        """Convert a scalar world distance/dimension in metres to screen pixels."""
        return float(meters) * self.scale

    def world_to_screen_rect(
        self, rect: Rectangle
    ) -> tuple[float, float, float, float]:
        """Convert a world Rectangle to screen tuple (screen_x, screen_y, screen_w, screen_h)."""
        sx = self.world_to_screen_x(rect.x)
        sy = self.world_to_screen_y(rect.y)
        sw = self.world_to_screen_dim(rect.width)
        sh = self.world_to_screen_dim(rect.height)
        return (sx, sy, sw, sh)

    def screen_to_world_point(
        self, screen_point: tuple[float, float]
    ) -> Point:
        """Convert screen pixel coordinates back to a world Point in metres."""
        sx, sy = screen_point
        wx = (sx - self.offset_x) / self.scale
        wy = (sy - self.offset_y) / self.scale
        return Point(x=wx, y=wy)

    @property
    def building_screen_bounds(self) -> tuple[float, float, float, float]:
        """Return screen bounding box (x, y, w, h) of the entire building."""
        return (self.offset_x, self.offset_y, self.building_px_w, self.building_px_h)
