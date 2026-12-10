"""Top-down 2D environment renderer using Pygame for GenEvac-Sentinel.

Renders 2D top-down visualization of a Building model using Pygame:
- Walkable areas (rooms, corridors) with distinct floor tones and labels
- Spawn regions with distinct purple/violet tint and labels
- Thick physical walls (exterior vs interior) using 2D footprint geometry
- Doorway portals with accent lines and jamb indicators
- Exterior boundary exits with safety-green bands and directional badges
- Static furniture obstacles with bold outlines
- Pedestrian markers with status coloring and dynamic ID badges
- HUD: title bar, elapsed simulation time, step count, pedestrian counts, pause indicator
- 10-meter physical scale bar and visual legend
- Debug overlay for exit approach clearance buffers, component IDs, and pedestrian routes
- Headless export functionality to write rendered surfaces to image files
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional
import pygame

from genevac.environment.geometry import Point, Rectangle, WallType
from genevac.environment.models import Building, Doorway, Exit, Obstacle, SpawnRegion, WalkableArea
from genevac.pedestrian.models import PedestrianState, PedestrianStatus
from genevac.pedestrian.registry import PedestrianRegistry
from genevac.simulation.engine import SimulationEngine
from genevac.visualization.coordinates import Viewport


class EnvironmentRenderer:
    """Renderer for drawing Building environments and simulation state using Pygame."""

    # Color Palette (Dark Theme / Professional CAD styling)
    COLOR_BG = (15, 23, 42)  # Slate 900: Window background
    COLOR_CANVAS = (30, 41, 59)  # Slate 800: Building floor background
    COLOR_ROOM_FLOOR = (30, 41, 59)  # Slate 800: Room interior floor
    COLOR_CORRIDOR_FLOOR = (40, 53, 76)  # Slightly lighter slate for circulation corridors
    COLOR_FLOOR_BORDER = (51, 65, 85)  # Slate 700: Room separation outline
    COLOR_WALL_EXTERIOR = (226, 232, 240)  # Slate 100: Heavy structural exterior wall
    COLOR_WALL_INTERIOR = (148, 163, 184)  # Slate 400: Interior dividing partition wall
    COLOR_WALL_OUTLINE = (71, 85, 105)  # Slate 600: Wall crisp boundary
    COLOR_DOORWAY = (56, 189, 248)  # Sky 400: Doorway openings
    COLOR_OBSTACLE = (100, 116, 139)  # Slate 500: Furniture obstacle interior
    COLOR_OBSTACLE_BORDER = (203, 213, 225)  # Slate 300: High-contrast obstacle outline
    COLOR_EXIT = (34, 197, 94)  # Emerald 500: Primary open evacuation exit
    COLOR_EXIT_CLOSED = (185, 28, 28)  # Red 700: Closed/unavailable exit
    COLOR_TEXT_TITLE = (248, 250, 252)  # Slate 50: Crisp white-ish header text
    COLOR_TEXT_MUTED = (148, 163, 184)  # Slate 400: Subtitles, legends, metrics
    COLOR_TEXT_FLOOR = (71, 85, 105)  # Subdued floor room labels
    COLOR_BORDER_BUILDING = (74, 85, 104)

    # Spawn region colors (distinct purple/violet treatment)
    COLOR_SPAWN_REGION = (139, 92, 246)
    COLOR_SPAWN_REGION_FILL = (139, 92, 246, 40)
    COLOR_SPAWN_REGION_BORDER = (168, 85, 247)
    COLOR_SPAWN_REGION_TEXT = (216, 180, 254)

    # Debug overlay colors
    COLOR_DEBUG_TEXT = (250, 204, 21)  # Bright amber
    COLOR_DEBUG_BUFFER_FILL = (234, 179, 8, 35)  # Translucent amber
    COLOR_DEBUG_BUFFER_BORDER = (234, 179, 8)
    COLOR_DEBUG_ROUTE = (244, 63, 94)  # Rose coral route lines

    # Pedestrian state colors (read-only visual representation)
    COLOR_PED_ACTIVE = (56, 189, 248)  # Electric cyan/blue
    COLOR_PED_ACTIVE_CORE = (255, 255, 255)  # White center dot
    COLOR_PED_EVACUATED = (34, 197, 94)  # Emerald green
    COLOR_PED_BLOCKED = (239, 68, 68)  # Coral red
    COLOR_PED_BLOCKED_BORDER = (153, 27, 27)  # Deep red border
    COLOR_PED_INACTIVE = (148, 163, 184)  # Slate grey
    COLOR_PED_BADGE_BG = (15, 23, 42)  # Dark badge pill
    COLOR_PED_BADGE_TEXT = (241, 245, 249)  # Light badge text
    COLOR_HUD_RUNNING = (34, 197, 94)  # Status green
    COLOR_HUD_PAUSED = (234, 179, 8)  # Status amber/yellow
    COLOR_HUD_DEBUG = (250, 204, 21)  # Debug yellow

    def __init__(self) -> None:
        if not pygame.font.get_init():
            pygame.font.init()

        # Cached fonts using system or default font
        self.font_title = pygame.font.Font(None, 24)
        self.font_body = pygame.font.Font(None, 18)
        self.font_small = pygame.font.Font(None, 14)
        self.font_badge = pygame.font.Font(None, 16)

    def draw(
        self,
        surface: pygame.Surface,
        building: Building,
        viewport: Viewport,
        engine: Optional[SimulationEngine] = None,
        registry: Optional[PedestrianRegistry] = None,
        show_debug: bool = False,
    ) -> None:
        """Draw the complete building environment and optional simulation state onto the surface."""
        # 1. Fill window background
        surface.fill(self.COLOR_BG)

        # 2. Draw fallback canvas area only if building defines no walkable areas
        bx, by, bw, bh = viewport.building_screen_bounds
        canvas_rect = pygame.Rect(int(bx), int(by), int(bw), int(bh))
        if not building.walkable_areas:
            pygame.draw.rect(surface, self.COLOR_CANVAS, canvas_rect)

        # 3. Draw walkable areas (floors)
        self._draw_walkable_areas(surface, building, viewport, show_debug=show_debug)

        # 4. Draw spawn regions (translucent tinted zones on floor)
        self._draw_spawn_regions(surface, building, viewport, show_debug=show_debug)

        # 5. Draw doorways (portal indicators and open clearances)
        self._draw_doorways(surface, building, viewport, show_debug=show_debug)

        # 6. Draw exits (safety green thresholds and badges)
        self._draw_exits(surface, building, viewport)

        # 7. Draw walls (using physical 2D footprints)
        self._draw_walls(surface, building, viewport)

        # 8. Draw obstacles
        self._draw_obstacles(surface, building, viewport, show_debug=show_debug)

        # 9. Draw building exterior outline only when no walkable areas exist
        if not building.walkable_areas:
            pygame.draw.rect(surface, self.COLOR_BORDER_BUILDING, canvas_rect, width=1)

        # 10. Draw pedestrians if simulation state or registry is available
        effective_registry = engine.registry if engine is not None else registry
        if effective_registry is not None:
            self._draw_pedestrians(surface, effective_registry, viewport)

        # 11. Draw debug overlays if requested
        if show_debug:
            self._draw_debug_overlays(
                surface, building, viewport, engine=engine, registry=effective_registry
            )

        # 12. Draw HUD: Title header, scale bar, and legend
        self._draw_header(surface, building, viewport, engine, effective_registry, show_debug=show_debug)
        self._draw_scale_bar(surface, viewport)
        self._draw_legend(
            surface,
            viewport,
            show_pedestrians=(effective_registry is not None),
            has_spawn_regions=bool(building.spawn_regions),
            show_debug=show_debug,
        )

    def _draw_walkable_areas(
        self,
        surface: pygame.Surface,
        building: Building,
        viewport: Viewport,
        show_debug: bool = False,
    ) -> None:
        """Render walkable rooms and corridors with distinct tones and labels."""
        for area in building.walkable_areas:
            sx, sy, sw, sh = viewport.world_to_screen_rect(area.bounds)
            rect = pygame.Rect(int(sx), int(sy), int(sw), int(sh))

            # Floor color distinction
            fill_color = (
                self.COLOR_CORRIDOR_FLOOR
                if area.area_type == "corridor"
                else self.COLOR_ROOM_FLOOR
            )
            pygame.draw.rect(surface, fill_color, rect)
            pygame.draw.rect(surface, self.COLOR_FLOOR_BORDER, rect, width=1)

            # Center text label
            if show_debug:
                label_text = f"{area.id} [{area.area_type}]"
            else:
                label_text = self._format_area_label(area)

            text_surf = self.font_body.render(label_text, True, self.COLOR_TEXT_FLOOR)
            text_rect = text_surf.get_rect(center=rect.center)
            surface.blit(text_surf, text_rect)

    def _draw_spawn_regions(
        self,
        surface: pygame.Surface,
        building: Building,
        viewport: Viewport,
        show_debug: bool = False,
    ) -> None:
        """Render spawn regions with translucent shaded rectangles, purple borders, and labels."""
        if not building.spawn_regions:
            return

        overlay = pygame.Surface((surface.get_width(), surface.get_height()), pygame.SRCALPHA)
        for sr in building.spawn_regions:
            sx, sy, sw, sh = viewport.world_to_screen_rect(sr.bounds)
            sw_px = max(2, int(sw))
            sh_px = max(2, int(sh))
            rect = pygame.Rect(int(sx), int(sy), sw_px, sh_px)

            # Semi-transparent purple/violet fill
            overlay.fill(self.COLOR_SPAWN_REGION_FILL, rect)
            pygame.draw.rect(overlay, self.COLOR_SPAWN_REGION_BORDER, rect, width=1)

            # Label text placed at top-left interior to avoid overlapping centered room/area labels
            area_ref = getattr(sr, "walkable_area_id", getattr(sr, "area_id", ""))
            label_text = f"Spawn: {sr.id}" if show_debug else f"Spawn ({area_ref})"
            label_surf = self.font_small.render(label_text, True, self.COLOR_SPAWN_REGION_TEXT)
            if rect.width >= label_surf.get_width() + 10 and rect.height >= label_surf.get_height() + 8:
                label_rect = label_surf.get_rect(topleft=(rect.x + 6, rect.y + 4))
            else:
                label_rect = label_surf.get_rect(center=rect.center)
            overlay.blit(label_surf, label_rect)

        surface.blit(overlay, (0, 0))

    def _format_area_label(self, area: WalkableArea) -> str:
        """Format a user-friendly label for a walkable zone."""
        name_map = {
            "room_1": "Room 1 (NW)",
            "room_2": "Room 2 (NE)",
            "main_corridor": "Main Corridor (3.0 m)",
            "room_3": "Room 3 (SW)",
            "room_4": "Room 4 (SE)",
        }
        return name_map.get(area.id, area.id.replace("_", " ").title())

    def _draw_walls(
        self, surface: pygame.Surface, building: Building, viewport: Viewport
    ) -> None:
        """Render walls as solid filled rectangles using their actual physical 2D footprints."""
        for wall in building.walls:
            sx, sy, sw, sh = viewport.world_to_screen_rect(wall.footprint)
            # Ensure minimum pixel dimension of 2px so thin walls remain visible on screen
            sw = max(2.0, sw)
            sh = max(2.0, sh)
            rect = pygame.Rect(int(sx), int(sy), int(sw), int(sh))

            color = (
                self.COLOR_WALL_EXTERIOR
                if wall.wall_type == WallType.EXTERIOR
                else self.COLOR_WALL_INTERIOR
            )
            pygame.draw.rect(surface, color, rect)
            pygame.draw.rect(surface, self.COLOR_WALL_OUTLINE, rect, width=1)

    def _draw_obstacles(
        self,
        surface: pygame.Surface,
        building: Building,
        viewport: Viewport,
        show_debug: bool = False,
    ) -> None:
        """Render static obstacles with distinct borders and identifiers."""
        for obs in building.obstacles:
            sx, sy, sw, sh = viewport.world_to_screen_rect(obs.bounds)
            rect = pygame.Rect(int(sx), int(sy), int(sw), int(sh))

            pygame.draw.rect(surface, self.COLOR_OBSTACLE, rect)
            pygame.draw.rect(surface, self.COLOR_OBSTACLE_BORDER, rect, width=2)

            # Small obstacle label
            label_str = obs.id if show_debug else "Obstacle"
            label = self.font_small.render(label_str, True, (255, 255, 255))
            label_rect = label.get_rect(center=rect.center)
            surface.blit(label, label_rect)

    def _draw_doorways(
        self,
        surface: pygame.Surface,
        building: Building,
        viewport: Viewport,
        show_debug: bool = False,
    ) -> None:
        """Render doorway portal thresholds with clear cyan accent lines and jamb markers."""
        for door in building.doorways:
            p1 = viewport.world_to_screen_point(door.segment.start)
            p2 = viewport.world_to_screen_point(door.segment.end)

            # Threshold line
            pygame.draw.line(surface, self.COLOR_DOORWAY, p1, p2, width=4)

            # Jamb markers at endpoints
            pygame.draw.circle(surface, self.COLOR_DOORWAY, (int(p1[0]), int(p1[1])), 3)
            pygame.draw.circle(surface, self.COLOR_DOORWAY, (int(p2[0]), int(p2[1])), 3)

            # In debug mode, label doorway ID at midpoint
            if show_debug:
                mid_x = (p1[0] + p2[0]) / 2.0
                mid_y = (p1[1] + p2[1]) / 2.0
                door_lbl = self.font_small.render(door.id, True, self.COLOR_DOORWAY)
                surface.blit(door_lbl, (mid_x - door_lbl.get_width() / 2.0, mid_y - 12))

    def _draw_exits(
        self, surface: pygame.Surface, building: Building, viewport: Viewport
    ) -> None:
        """Render exterior exits with distinct open (green/EXIT) vs closed (red/CLOSED) styling."""
        for ex in building.exits:
            p1 = viewport.world_to_screen_point(ex.segment.start)
            p2 = viewport.world_to_screen_point(ex.segment.end)

            is_open = getattr(ex, "is_open", True)
            exit_color = self.COLOR_EXIT if is_open else self.COLOR_EXIT_CLOSED
            badge_str = "EXIT" if is_open else "CLOSED"

            # Thick exit threshold band
            pygame.draw.line(surface, exit_color, p1, p2, width=8)

            # Draw badge alongside the opening
            mid_x = (p1[0] + p2[0]) / 2.0
            mid_y = (p1[1] + p2[1]) / 2.0

            badge_text = self.font_badge.render(badge_str, True, (255, 255, 255))
            badge_bg = pygame.Rect(0, 0, badge_text.get_width() + 8, badge_text.get_height() + 4)

            # Offset badge slightly based on boundary orientation
            if ex.boundary == "left":
                badge_bg.center = (int(mid_x - 24), int(mid_y))
            elif ex.boundary == "right":
                badge_bg.center = (int(mid_x + 24), int(mid_y))
            elif ex.boundary == "bottom":
                badge_bg.center = (int(mid_x), int(mid_y + 16))
            else:  # top
                badge_bg.center = (int(mid_x), int(mid_y - 16))

            pygame.draw.rect(surface, exit_color, badge_bg, border_radius=3)
            surface.blit(
                badge_text,
                (
                    badge_bg.x + 4,
                    badge_bg.y + 2,
                ),
            )

    def _draw_pedestrians(
        self,
        surface: pygame.Surface,
        registry: PedestrianRegistry,
        viewport: Viewport,
    ) -> None:
        """Render pedestrians at their world coordinates with status-coded markers and ID badges."""
        for ped in registry:
            sx, sy = viewport.world_to_screen_point(ped.position)
            # Physical pedestrian radius converted to screen pixels with minimum visibility clamp
            r_px = max(4.0, viewport.world_to_screen_dim(ped.radius))
            ix, iy = int(round(sx)), int(round(sy))
            ir = max(3, int(round(r_px)))

            if ped.status == PedestrianStatus.ACTIVE:
                # Active: Electric cyan/blue with crisp core
                pygame.draw.circle(surface, self.COLOR_PED_ACTIVE, (ix, iy), ir)
                pygame.draw.circle(surface, (14, 116, 144), (ix, iy), ir, width=1)
                pygame.draw.circle(surface, self.COLOR_PED_ACTIVE_CORE, (ix, iy), max(1, int(ir * 0.35)))
            elif ped.status == PedestrianStatus.EVACUATED:
                # Evacuated: Emerald green ring with center point
                pygame.draw.circle(surface, self.COLOR_PED_EVACUATED, (ix, iy), ir, width=2)
                pygame.draw.circle(surface, self.COLOR_PED_EVACUATED, (ix, iy), max(1, int(ir * 0.4)))
            elif ped.status == PedestrianStatus.BLOCKED:
                # Blocked: Coral red filled circle with dark red border
                pygame.draw.circle(surface, self.COLOR_PED_BLOCKED, (ix, iy), ir)
                pygame.draw.circle(surface, self.COLOR_PED_BLOCKED_BORDER, (ix, iy), ir, width=2)
            else:  # INACTIVE
                # Inactive: Muted slate grey
                pygame.draw.circle(surface, self.COLOR_PED_INACTIVE, (ix, iy), ir)

            # ID Badge above pedestrian marker
            badge_surf = self.font_badge.render(ped.id, True, self.COLOR_PED_BADGE_TEXT)
            bw = badge_surf.get_width() + 6
            bh = badge_surf.get_height() + 2
            bx = int(ix - bw / 2.0)
            by = int(iy - ir - bh - 2)

            badge_rect = pygame.Rect(bx, by, bw, bh)
            pygame.draw.rect(surface, self.COLOR_PED_BADGE_BG, badge_rect, border_radius=3)
            pygame.draw.rect(surface, self.COLOR_BORDER_BUILDING, badge_rect, width=1, border_radius=3)
            surface.blit(badge_surf, (bx + 3, by + 1))

    def _draw_debug_overlays(
        self,
        surface: pygame.Surface,
        building: Building,
        viewport: Viewport,
        engine: Optional[SimulationEngine] = None,
        registry: Optional[PedestrianRegistry] = None,
    ) -> None:
        """Render debug inspection overlays: exit clearance buffers and pedestrian waypoints."""
        overlay = pygame.Surface((surface.get_width(), surface.get_height()), pygame.SRCALPHA)

        # 1. Approach clearance buffer (1.0m box inwards from each exit)
        for ex in building.exits:
            seg = ex.segment
            if seg is None:
                continue
            min_y = min(seg.start.y, seg.end.y)
            max_y = max(seg.start.y, seg.end.y)
            min_x = min(seg.start.x, seg.end.x)
            max_x = max(seg.start.x, seg.end.x)
            seg_len_y = max(0.1, max_y - min_y)
            seg_len_x = max(0.1, max_x - min_x)

            # An inward 1.0m approach buffer into the building:
            # - left (X=0.0): extends eastward [0.0, 1.0]
            # - right (X=width): extends westward [width - 1.0, width]
            # - bottom (Y=height): extends northward [height - 1.0, height]
            # - top (Y=0.0): extends southward [0.0, 1.0]
            if ex.boundary == "left":
                buf_rect = Rectangle(0.0, min_y, 1.0, seg_len_y)
            elif ex.boundary == "right":
                buf_rect = Rectangle(max(0.0, building.width - 1.0), min_y, 1.0, seg_len_y)
            elif ex.boundary == "bottom":
                buf_rect = Rectangle(min_x, max(0.0, building.height - 1.0), seg_len_x, 1.0)
            else:  # top
                buf_rect = Rectangle(min_x, 0.0, seg_len_x, 1.0)

            bsx, bsy, bsw, bsh = viewport.world_to_screen_rect(buf_rect)
            brect = pygame.Rect(int(bsx), int(bsy), int(bsw), int(bsh))
            overlay.fill(self.COLOR_DEBUG_BUFFER_FILL, brect)
            pygame.draw.rect(overlay, self.COLOR_DEBUG_BUFFER_BORDER, brect, width=1)

            # Label exit ID and clear buffer indication
            label = self.font_small.render(f"{ex.id} (1.0m buf)", True, self.COLOR_DEBUG_TEXT)
            overlay.blit(label, (brect.x + 2, brect.y + 2))

        # 2. Pedestrian waypoints and planned routes (using PedestrianState.waypoints)
        reg = engine.registry if engine is not None else registry
        if reg is not None:
            for ped in reg:
                waypoints = getattr(ped, "waypoints", None)
                if ped.status == PedestrianStatus.ACTIVE and waypoints:
                    pts = [viewport.world_to_screen_point(ped.position)]
                    for wp in waypoints:
                        pts.append(viewport.world_to_screen_point(wp))
                    if len(pts) >= 2:
                        pygame.draw.lines(overlay, self.COLOR_DEBUG_ROUTE, False, pts, width=2)
                        for pt in pts[1:]:
                            pygame.draw.circle(
                                overlay, self.COLOR_DEBUG_ROUTE, (int(pt[0]), int(pt[1])), 3
                            )

        surface.blit(overlay, (0, 0))

    def _draw_header(
        self,
        surface: pygame.Surface,
        building: Building,
        viewport: Viewport,
        engine: Optional[SimulationEngine] = None,
        registry: Optional[PedestrianRegistry] = None,
        show_debug: bool = False,
    ) -> None:
        """Render header title bar with environment and simulation metadata."""
        # Main Title (Left)
        title_text = f"GenEvac-Sentinel: {building.id} ({building.width:.1f} m x {building.height:.1f} m)"
        if show_debug:
            title_text += " [DEBUG]"
        title = self.font_title.render(title_text, True, self.COLOR_TEXT_TITLE)
        surface.blit(title, (24, 14))

        if engine is not None:
            # Simulation State Pill (Top Right)
            status_text = "[PAUSED]" if engine.is_paused else "[RUNNING]"
            status_color = self.COLOR_HUD_PAUSED if engine.is_paused else self.COLOR_HUD_RUNNING
            status_surf = self.font_title.render(status_text, True, status_color)

            # Sim Time and Step
            time_text = f"Time: {engine.clock.timestamp:.2f} s | Step: {engine.clock.step_count}"
            time_surf = self.font_title.render(time_text, True, self.COLOR_TEXT_TITLE)

            total_right_w = status_surf.get_width() + 16 + time_surf.get_width()
            right_x = surface.get_width() - total_right_w - 24
            surface.blit(time_surf, (right_x, 14))
            surface.blit(status_surf, (right_x + time_surf.get_width() + 16, 14))

            # Row 2 (Subheader): Pedestrian Counts and Control Hints
            reg = registry if registry is not None else engine.registry
            ped_counts = (
                f"Pedestrians: {reg.total_count} Total | {reg.active_count} Active | "
                f"{reg.evacuated_count} Evacuated | {reg.blocked_count} Blocked"
            )
            sub_left = self.font_small.render(ped_counts, True, self.COLOR_TEXT_MUTED)
            surface.blit(sub_left, (24, 38))

            controls_text = "[SPACE] Pause/Resume  |  [R] Reset  |  [D] Debug  |  [Q / ESC] Quit"
            sub_right = self.font_small.render(controls_text, True, self.COLOR_TEXT_MUTED)
            surface.blit(sub_right, (surface.get_width() - sub_right.get_width() - 24, 38))
        else:
            # Dynamic subheader derived from building components
            rooms_count = sum(1 for a in building.walkable_areas if a.area_type == "room")
            corridors_count = sum(1 for a in building.walkable_areas if a.area_type == "corridor")
            other_count = len(building.walkable_areas) - rooms_count - corridors_count
            exits_count = len(building.exits)
            doorways_count = len(building.doorways)
            obstacles_count = len(building.obstacles)
            spawns_count = len(building.spawn_regions)

            parts = []
            if rooms_count:
                parts.append(f"{rooms_count} {'Room' if rooms_count == 1 else 'Rooms'}")
            if corridors_count:
                parts.append(f"{corridors_count} {'Corridor' if corridors_count == 1 else 'Corridors'}")
            if other_count:
                parts.append(f"{other_count} Other {'Zone' if other_count == 1 else 'Zones'}")
            if not building.walkable_areas:
                parts.append("0 Walkable Areas")
            parts.append(f"{exits_count} {'Exit' if exits_count == 1 else 'Exits'}")
            parts.append(f"{doorways_count} {'Doorway' if doorways_count == 1 else 'Doorways'}")
            parts.append(f"{obstacles_count} {'Obstacle' if obstacles_count == 1 else 'Obstacles'}")
            if spawns_count:
                parts.append(f"{spawns_count} Spawn {'Region' if spawns_count == 1 else 'Regions'}")
            parts.append(f"Scale: 1 m = {viewport.scale:.1f} px")

            sub_text = " | ".join(parts)
            sub = self.font_small.render(sub_text, True, self.COLOR_TEXT_MUTED)
            surface.blit(sub, (24, 38))

    def _draw_scale_bar(self, surface: pygame.Surface, viewport: Viewport) -> None:
        """Render a 10-meter physical scale bar in the lower left."""
        bar_m = 10.0
        bar_px = viewport.world_to_screen_dim(bar_m)
        x = 24
        y = surface.get_height() - 32

        # Draw ruler bar
        pygame.draw.line(surface, self.COLOR_TEXT_TITLE, (x, y), (x + bar_px, y), width=3)
        pygame.draw.line(surface, self.COLOR_TEXT_TITLE, (x, y - 4), (x, y + 4), width=2)
        pygame.draw.line(
            surface, self.COLOR_TEXT_TITLE, (x + bar_px, y - 4), (x + bar_px, y + 4), width=2
        )

        label = self.font_small.render(f"{bar_m:.0f} m", True, self.COLOR_TEXT_TITLE)
        surface.blit(label, (x + bar_px / 2.0 - label.get_width() / 2.0, y - 16))

    def _draw_legend(
        self,
        surface: pygame.Surface,
        viewport: Viewport,
        show_pedestrians: bool = False,
        has_spawn_regions: bool = False,
        show_debug: bool = False,
    ) -> None:
        """Render color-coded visual legend along the bottom edge."""
        legend_items: list[tuple[str, tuple[int, int, int], Optional[tuple[int, int, int]]]] = [
            ("Floor", self.COLOR_ROOM_FLOOR, self.COLOR_FLOOR_BORDER),
            ("Wall", self.COLOR_WALL_EXTERIOR, self.COLOR_WALL_OUTLINE),
            ("Doorway", self.COLOR_DOORWAY, None),
            ("Obstacle", self.COLOR_OBSTACLE, self.COLOR_OBSTACLE_BORDER),
            ("Exit", self.COLOR_EXIT, None),
        ]
        if has_spawn_regions:
            legend_items.append(("Spawn", self.COLOR_SPAWN_REGION, self.COLOR_SPAWN_REGION_BORDER))
        if show_debug:
            legend_items.append(("Buffer", self.COLOR_DEBUG_BUFFER_BORDER, None))

        if show_pedestrians:
            legend_items.extend([
                ("Active", self.COLOR_PED_ACTIVE, None),
                ("Evacuated", self.COLOR_PED_EVACUATED, None),
                ("Blocked", self.COLOR_PED_BLOCKED, None),
            ])

        # Render items from right margin
        total_w = 0
        rendered_items = []
        for label, color, border in legend_items:
            text_surf = self.font_small.render(label, True, self.COLOR_TEXT_MUTED)
            item_w = 14 + 6 + text_surf.get_width() + 16
            total_w += item_w
            rendered_items.append((label, color, border, text_surf))

        curr_x = max(24, surface.get_width() - total_w - 12)
        y = surface.get_height() - 28

        for label, color, border, text_surf in rendered_items:
            # Swatch
            swatch_rect = pygame.Rect(curr_x, y + 2, 14, 10)
            pygame.draw.rect(surface, color, swatch_rect)
            if border:
                pygame.draw.rect(surface, border, swatch_rect, width=1)

            surface.blit(text_surf, (curr_x + 18, y))
            curr_x += 18 + text_surf.get_width() + 14


def draw_building(
    surface: pygame.Surface,
    building: Building,
    viewport: Viewport,
    renderer: Optional[EnvironmentRenderer] = None,
    engine: Optional[SimulationEngine] = None,
    registry: Optional[PedestrianRegistry] = None,
    show_debug: bool = False,
) -> None:
    """Convenience functional API to render a building using an EnvironmentRenderer."""
    if renderer is None:
        renderer = EnvironmentRenderer()
    renderer.draw(
        surface=surface,
        building=building,
        viewport=viewport,
        engine=engine,
        registry=registry,
        show_debug=show_debug,
    )


def export_building_render(
    building: Building,
    output_path: str | Path,
    width: int = 1200,
    height: int = 800,
    engine: Optional[SimulationEngine] = None,
    registry: Optional[PedestrianRegistry] = None,
    show_debug: bool = False,
    overwrite: bool = False,
) -> Path:
    """Export a 2D rendering of a Building to an image file (PNG, JPG, BMP).

    Args:
        building: The Building model to render.
        output_path: Target path for the image file.
        width: Width of the rendered image in pixels (default: 1200). Must be strictly positive.
        height: Height of the rendered image in pixels (default: 800). Must be strictly positive.
        engine: Optional SimulationEngine for live simulation state.
        registry: Optional PedestrianRegistry for pedestrian markers.
        show_debug: If True, render debug overlays.
        overwrite: If False, raise FileExistsError if output_path exists.

    Returns:
        Path: The resolved absolute path of the written file.

    Raises:
        ValueError: If width/height are <= 0 or image format is unsupported.
        FileExistsError: If output_path exists and overwrite is False.
    """
    out = Path(output_path).resolve()
    if width <= 0 or height <= 0:
        raise ValueError(
            f"Image dimensions must be strictly positive (> 0), got width={width}, height={height}"
        )

    valid_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tga"}
    if out.suffix.lower() not in valid_extensions:
        raise ValueError(
            f"Unsupported image extension '{out.suffix}'. Supported extensions: {', '.join(sorted(valid_extensions))}"
        )

    if out.exists() and not overwrite:
        raise FileExistsError(f"Target image path already exists and overwrite=False: {out}")

    out.parent.mkdir(parents=True, exist_ok=True)

    if not pygame.get_init():
        pygame.init()

    surface = pygame.Surface((width, height))
    viewport = Viewport(
        world_width=building.width,
        world_height=building.height,
        screen_width=width,
        screen_height=height,
    )
    renderer = EnvironmentRenderer()
    renderer.draw(
        surface=surface,
        building=building,
        viewport=viewport,
        engine=engine,
        registry=registry,
        show_debug=show_debug,
    )

    # Atomic write to temporary file preserving extension so Pygame selects the intended encoder
    tmp_out = out.with_name(f".{out.stem}.{os.getpid()}.tmp{out.suffix}")
    try:
        pygame.image.save(surface, str(tmp_out))
        tmp_out.replace(out)
    finally:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass

    return out
