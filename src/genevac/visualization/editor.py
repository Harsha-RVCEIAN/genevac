"""Phase 1–3 Pygame Layout Editor controller, toolbar, properties panel, and drawing tools.

Provides Editor Mode inside the existing SimulationApp window without duplicating
Building models, Viewport coordinate transformations, or EnvironmentRenderer logic.

Phase 1:
- Editor Mode, toolbar, clipped central canvas, grid, snap-to-grid, zoom/pan, fit-to-layout.
Phase 2:
- Loading existing generated layouts (OpenHall, Bottleneck, CorridorNetwork, MultiRoom) and JSON files
- Isolated in-memory working copy with unsaved-changes confirmation and failure rollback
- Extended selection across all Building component types with overlapping click-cycling
- Safe Move, 90-degree Rotate, and corner-handle Resize for independent rectangular components
Phase 3:
- Manual drawing tools for Rooms, Corridors (horizontal/vertical), Walls (horizontal/vertical),
  and Obstacles directly into the canonical Building model
- Live world-space dimension previews, configurable corridor width, minimum-size enforcement,
  unique ID generation, and Building.validate() + LayoutValidator rollback
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
from typing import Callable, Optional
import pygame

from genevac.environment.generation import (
    BottleneckConfig,
    BottleneckGenerator,
    CorridorNetworkConfig,
    CorridorNetworkGenerator,
    LayoutValidator,
    MultiRoomConfig,
    MultiRoomGenerator,
    OpenHallConfig,
    OpenHallGenerator,
)
from genevac.environment.geometry import LineSegment, Point, Rectangle, Wall, WallAlignment, WallType
from genevac.environment.models import Building, Doorway, Exit, Obstacle, SpawnRegion, WalkableArea
from genevac.environment.serialization import load_building
from genevac.visualization.auto_walls import (
    AUTO_WALL_PREFIX,
    regenerate_auto_walls as auto_walls_regenerate,
    regenerate_auto_walls_for_staged_group,
)
from genevac.visualization.composition import (
    PALETTE_ITEMS,
    CompositionGroup,
    PaletteItem,
    StagedGroup,
    all_used_ids,
    compose_group_into_building,
    extract_structural_group,
    group_from_palette_item,
    remap_group_ids_for_staging,
    rotate_group_cw90,
    scale_building_layout,
    scale_composition_group,
    translate_group,
    validate_staged_group,
)
from genevac.visualization.connection import (
    ConnectEndpoint,
    ConnectionPlan,
    execute_connection,
    find_connect_endpoint_at,
    list_all_connect_endpoints,
    plan_connection,
)
from genevac.visualization.coordinates import Viewport
from genevac.visualization.layout_io import load_editor_layout, save_editor_layout
from genevac.visualization.portals import (
    add_doorway_at as portal_add_doorway,
    add_exit_at as portal_add_exit,
    delete_doorway as portal_delete_doorway,
    move_doorway as portal_move_doorway,
    move_exit as portal_move_exit,
    plan_doorway_placement,
    plan_exit_placement,
    resize_doorway as portal_resize_doorway,
    resize_exit as portal_resize_exit,
    toggle_exit_open as portal_toggle_exit_open,
)
from genevac.visualization.renderer import EnvironmentRenderer


class AppMode(str, Enum):
    """Top-level operating mode for the Pygame application."""

    SIMULATION = "simulation"
    EDITOR = "editor"


class EditorTool(str, Enum):
    """Active Phase 1–3 canvas interaction tool."""

    SELECT = "select"
    MOVE = "move"
    DRAW_ROOM = "draw_room"
    DRAW_CORRIDOR = "draw_corridor"
    DRAW_WALL = "draw_wall"
    DRAW_OBSTACLE = "draw_obstacle"
    DRAW_EXIT = "draw_exit"
    DRAW_DOORWAY = "draw_doorway"
    CONNECT = "connect"
    PAN = "pan"


@dataclass(frozen=True)
class SelectedEntity:
    """Read-only descriptor of the currently selected Building component."""

    kind: str  # "obstacle", "exit", "doorway", "wall", "spawn_region", "walkable_area"
    id: str
    subkind: str = ""
    bounds: Optional[Rectangle] = None
    segment: Optional[LineSegment] = None

    @property
    def is_manipulable(self) -> bool:
        """Return True if this component type can be safely moved/rotated/resized independently."""
        return self.kind in ("obstacle", "spawn_region")

    @property
    def is_resizable(self) -> bool:
        """Return True if this component type supports Phase 4 resize handles and scaling."""
        return self.kind in ("obstacle", "spawn_region", "walkable_area", "wall")


@dataclass
class ToolbarButton:
    """Clickable UI button with bounding rect and active/toggle/disabled state."""

    action_id: str
    label: str
    shortcut: str
    rect: pygame.Rect
    is_active: bool = False
    is_toggle: bool = False
    is_disabled: bool = False


def _point_to_segment_distance(pt: Point, seg: LineSegment) -> float:
    """Compute Euclidean distance in metres from a Point to a LineSegment."""
    vx = seg.end.x - seg.start.x
    vy = seg.end.y - seg.start.y
    wx = pt.x - seg.start.x
    wy = pt.y - seg.start.y
    seg_len_sq = vx * vx + vy * vy
    if seg_len_sq <= 1e-12:
        return pt.distance_to(seg.start)
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / seg_len_sq))
    proj = Point(seg.start.x + t * vx, seg.start.y + t * vy)
    return pt.distance_to(proj)


class EditorController:
    """Manages Editor Mode UI, layout loading, selection, manipulation, and manual drawing."""

    TOOLBAR_WIDTH = 156
    PROPS_WIDTH = 236
    TOP_BAR_HEIGHT = 44
    STATUS_BAR_HEIGHT = 28

    MIN_ROOM_SIZE_M = 1.0
    MIN_CORRIDOR_LENGTH_M = 1.0
    MIN_CORRIDOR_WIDTH_M = 0.8
    MAX_CORRIDOR_WIDTH_M = 10.0
    CORRIDOR_EDGE_TOLERANCE_M = 0.45
    MIN_WALL_LENGTH_M = 0.5
    MIN_OBSTACLE_SIZE_M = 0.3
    DEFAULT_WALL_THICKNESS_M = 0.2

    COLOR_PANEL_BG = (15, 23, 42)
    COLOR_PANEL_BORDER = (51, 65, 85)
    COLOR_BTN_BG = (30, 41, 59)
    COLOR_BTN_HOVER = (51, 65, 85)
    COLOR_BTN_ACTIVE = (37, 99, 235)
    COLOR_BTN_TOGGLE_ON = (16, 185, 129)
    COLOR_BTN_DISABLED = (22, 30, 46)
    COLOR_BTN_TEXT = (241, 245, 249)
    COLOR_BTN_MUTED = (148, 163, 184)
    COLOR_BTN_DISABLED_TEXT = (82, 96, 118)
    COLOR_GRID_MINOR = (26, 36, 56)
    COLOR_GRID_MAJOR = (42, 56, 82)
    COLOR_SNAP_MARKER = (250, 204, 21)
    COLOR_SELECTION = (250, 204, 21)
    COLOR_PREVIEW_VALID = (56, 189, 248)
    COLOR_PREVIEW_INVALID = (239, 68, 68)
    COLOR_HANDLE = (250, 204, 21)
    COLOR_ERROR = (248, 113, 113)
    COLOR_OK = (74, 222, 128)

    SUPPORTED_FAMILIES = ("OpenHall", "Bottleneck", "CorridorNetwork", "MultiRoom")

    def __init__(
        self,
        screen_width: int = 1200,
        screen_height: int = 800,
        on_switch_to_simulation: Optional[Callable[[], None]] = None,
        on_building_loaded: Optional[Callable[[Building], None]] = None,
    ) -> None:
        if not pygame.font.get_init():
            pygame.font.init()

        self._screen_width = screen_width
        self._screen_height = screen_height
        self._on_switch_to_simulation = on_switch_to_simulation
        self._on_building_loaded = on_building_loaded

        self.active_tool: EditorTool = EditorTool.SELECT
        self.grid_visible: bool = True
        self.snap_to_grid: bool = False
        self.grid_spacing_m: float = 1.0
        self.corridor_width_m: float = 3.0
        self.selected_entity: Optional[SelectedEntity] = None

        # Phase 2 state
        self.has_unsaved_changes: bool = False
        self.current_file_path: Optional[Path] = None
        self.status_message: str = "Ready"
        self.status_is_error: bool = False
        self.load_menu_open: bool = False
        self._pending_load_action: Optional[Callable[[], None]] = None
        self._pending_load_label: str = ""
        self._pending_delete_action: Optional[Callable[[], None]] = None
        self._pending_delete_label: str = ""

        # Selection cycling
        self._last_click_pos: Optional[tuple[int, int]] = None
        self._cycle_index: int = 0

        # Active manipulation / drawing state
        self._is_panning: bool = False
        self._last_pan_pos: Optional[tuple[int, int]] = None
        self._drag_mode: Optional[str] = None  # "move", "resize", or "draw"
        self._drag_handle: Optional[str] = None
        self._drag_start_world: Optional[Point] = None
        self._drag_orig_bounds: Optional[Rectangle] = None
        self._drag_preview_bounds: Optional[Rectangle] = None
        self._drag_preview_segment: Optional[LineSegment] = None
        self._drag_preview_label: str = ""
        self._drag_is_horizontal: Optional[bool] = None
        self.corridor_edge_tolerance_m: float = self.CORRIDOR_EDGE_TOLERANCE_M

        # Phase 4 Composition & Universal Scaling state
        self.palette_open: bool = False
        self.selected_palette_item: Optional[PaletteItem] = None
        self.staged_groups: list[StagedGroup] = []
        self.selected_staged_group_id: Optional[str] = None
        self.uniform_scale: bool = True
        self._original_building_snapshot: Optional[Building] = None
        self._compose_group: Optional[CompositionGroup] = None
        self._compose_top_left: Optional[Point] = None
        self._compose_preview_valid: bool = True
        self._compose_preview_reason: str = ""
        self._palette_buttons: list[tuple[PaletteItem, pygame.Rect]] = []
        self._connect_source: Optional[ConnectEndpoint] = None
        self._connect_hover: Optional[ConnectEndpoint] = None
        self._connect_plan: Optional[ConnectionPlan] = None
        self.portal_width_m: float = 2.0
        self._portal_preview_segment: Optional[LineSegment] = None
        self._portal_preview_valid: bool = True
        self._portal_preview_label: str = ""
        self.auto_walls_enabled: bool = True

        self._mouse_screen_pos: Optional[tuple[int, int]] = None
        self._mouse_world_pos: Optional[Point] = None

        self.font_title = pygame.font.Font(None, 22)
        self.font_btn = pygame.font.Font(None, 18)
        self.font_small = pygame.font.Font(None, 16)

        self._buttons: list[ToolbarButton] = []
        self._prop_buttons: list[ToolbarButton] = []
        self._load_buttons: list[tuple[str, str, pygame.Rect]] = []
        self._rebuild_layout()

    @property
    def toolbar_rect(self) -> pygame.Rect:
        """Bounding rectangle of the left vertical toolbar."""
        h = max(100, self._screen_height - self.TOP_BAR_HEIGHT - self.STATUS_BAR_HEIGHT)
        return pygame.Rect(0, self.TOP_BAR_HEIGHT, self.TOOLBAR_WIDTH, h)

    @property
    def props_rect(self) -> pygame.Rect:
        """Bounding rectangle of the right-hand properties panel."""
        h = max(100, self._screen_height - self.TOP_BAR_HEIGHT - self.STATUS_BAR_HEIGHT)
        return pygame.Rect(
            max(self.TOOLBAR_WIDTH, self._screen_width - self.PROPS_WIDTH),
            self.TOP_BAR_HEIGHT,
            self.PROPS_WIDTH,
            h,
        )

    @property
    def top_bar_rect(self) -> pygame.Rect:
        """Bounding rectangle of the top editor header bar."""
        return pygame.Rect(0, 0, self._screen_width, self.TOP_BAR_HEIGHT)

    @property
    def status_bar_rect(self) -> pygame.Rect:
        """Bounding rectangle of the bottom status bar."""
        return pygame.Rect(
            0,
            max(0, self._screen_height - self.STATUS_BAR_HEIGHT),
            self._screen_width,
            self.STATUS_BAR_HEIGHT,
        )

    @property
    def canvas_rect(self) -> pygame.Rect:
        """Dedicated central canvas area excluding toolbar, properties panel, header, and status bar."""
        w = max(50, self._screen_width - self.TOOLBAR_WIDTH - self.PROPS_WIDTH)
        h = max(50, self._screen_height - self.TOP_BAR_HEIGHT - self.STATUS_BAR_HEIGHT)
        return pygame.Rect(self.TOOLBAR_WIDTH, self.TOP_BAR_HEIGHT, w, h)

    @property
    def buttons(self) -> list[ToolbarButton]:
        """Return current toolbar buttons with synchronized active states."""
        self._sync_button_states()
        return list(self._buttons)

    @property
    def prop_buttons(self) -> list[ToolbarButton]:
        """Return current properties-panel action buttons."""
        self._sync_button_states()
        return list(self._prop_buttons)

    def resize(self, screen_width: int, screen_height: int) -> None:
        """Update layout rectangles when the window is resized."""
        self._screen_width = max(100, int(screen_width))
        self._screen_height = max(100, int(screen_height))
        self._rebuild_layout()

    def _rebuild_layout(self) -> None:
        """Compute toolbar and properties-panel button positions."""
        x = 12
        w = self.TOOLBAR_WIDTH - 24
        y = self.TOP_BAR_HEIGHT + 10
        specs = [
            ("load_menu", "Load / File", "L", False),
            ("save_layout", "Save", "Ctrl+S", False),
            ("palette", "Palette", "P", True),
            ("select", "Select", "V", False),
            ("move", "Move", "M", False),
            ("draw_room", "Draw Room", "1", False),
            ("draw_corridor", "Draw Corridor", "2", False),
            ("draw_wall", "Draw Wall", "3", False),
            ("draw_obstacle", "Draw Obstacle", "4", False),
            ("draw_exit", "Add Exit", "5", False),
            ("draw_doorway", "Add Doorway", "6", False),
            ("connect", "Connect", "C", False),
            ("pan", "Pan", "H", False),
            ("zoom_in", "Zoom In", "+", False),
            ("zoom_out", "Zoom Out", "-", False),
            ("fit", "Fit Layout", "F", False),
            ("grid", "Grid", "G", True),
            ("snap", "Snap Grid", "Shift+G", True),
            ("auto_walls", "Auto Walls", "A", True),
            ("sim_mode", "Sim Mode", "S", False),
        ]

        # Adapt button height and gap so all buttons always fit inside toolbar_rect
        group_breaks = (3, 5, 12, 16, 19)
        avail_h = max(120, self.toolbar_rect.height - 24 - 6 * len(group_breaks))
        step = min(33, avail_h // len(specs))
        gap = max(2, min(5, step // 6))
        btn_h = max(16, step - gap)

        self._buttons = []
        for idx, (action_id, label, shortcut, is_toggle) in enumerate(specs):
            if idx in group_breaks:
                y += 6
            rect = pygame.Rect(x, y, w, btn_h)
            self._buttons.append(
                ToolbarButton(
                    action_id=action_id,
                    label=label,
                    shortcut=shortcut,
                    rect=rect,
                    is_toggle=is_toggle,
                )
            )
            y += btn_h + gap

        # Properties panel & drawing/scaling settings buttons
        px = self.props_rect.x + 14
        pw = self.PROPS_WIDTH - 28
        py = self.TOP_BAR_HEIGHT + 204
        half_w = (pw - 8) // 2
        self._prop_buttons = [
            ToolbarButton("rotate", "Rotate 90 deg", "R", pygame.Rect(px, py, pw, 25)),
            ToolbarButton("clear_sel", "Clear Selection", "Esc", pygame.Rect(px, py + 28, pw, 25)),
            ToolbarButton("duplicate", "Duplicate", "D", pygame.Rect(px, py + 56, half_w, 25)),
            ToolbarButton("delete", "Delete", "Del", pygame.Rect(px + half_w + 8, py + 56, half_w, 25)),
            ToolbarButton("corr_w_dec", "Corridor -", "[", pygame.Rect(px, py + 116, half_w, 24)),
            ToolbarButton("corr_w_inc", "Corridor +", "]", pygame.Rect(px + half_w + 8, py + 116, half_w, 24)),
            ToolbarButton("uniform_scale", "Uniform: ON", "U", pygame.Rect(px, py + 162, pw, 24), is_toggle=True),
            ToolbarButton("scale_down", "Scale -10%", "", pygame.Rect(px, py + 190, half_w, 24)),
            ToolbarButton("scale_up", "Scale +10%", "", pygame.Rect(px + half_w + 8, py + 190, half_w, 24)),
            ToolbarButton("width_dec", "W -1m", "", pygame.Rect(px, py + 218, half_w, 24)),
            ToolbarButton("width_inc", "W +1m", "", pygame.Rect(px + half_w + 8, py + 218, half_w, 24)),
            ToolbarButton("height_dec", "H -1m", "", pygame.Rect(px, py + 246, half_w, 24)),
            ToolbarButton("height_inc", "H +1m", "", pygame.Rect(px + half_w + 8, py + 246, half_w, 24)),
            ToolbarButton("reset_scale", "Reset Size", "", pygame.Rect(px, py + 274, half_w, 24)),
            ToolbarButton("toggle_exit", "Open/Close", "O", pygame.Rect(px + half_w + 8, py + 274, half_w, 24)),
        ]

        self._rebuild_load_menu_buttons()
        self._rebuild_palette_buttons()
        self._sync_button_states()

    def _rebuild_load_menu_buttons(self) -> None:
        """Build buttons for the Load Layout overlay."""
        menu_x = self.canvas_rect.x + 24
        menu_y = self.TOP_BAR_HEIGHT + 24
        btn_w = 240
        btn_h = 28
        gap = 7

        entries: list[tuple[str, str]] = [
            ("save_as", "Save As (maps/custom_layout.json)"),
            ("blank_canvas", "New Blank Canvas (40x30m)"),
            ("family:OpenHall", "Generate: OpenHall"),
            ("family:Bottleneck", "Generate: Bottleneck"),
            ("family:CorridorNetwork", "Generate: CorridorNetwork"),
            ("family:MultiRoom", "Generate: MultiRoom"),
        ]

        maps_dir = Path("maps")
        if maps_dir.is_dir():
            for jfile in sorted(maps_dir.glob("*.json"))[:4]:
                entries.append((f"json:{jfile}", f"JSON: {jfile.as_posix()}"))

        entries.append(("cancel_load", "Cancel"))

        self._load_buttons = []
        cy = menu_y + 38
        for action, label in entries:
            self._load_buttons.append((action, label, pygame.Rect(menu_x + 16, cy, btn_w, btn_h)))
            cy += btn_h + gap

    @property
    def palette_rect(self) -> pygame.Rect:
        """Bounding rectangle of the Phase 4 Composition Palette drawer."""
        return pygame.Rect(self.TOOLBAR_WIDTH + 10, self.TOP_BAR_HEIGHT + 10, 224, 392)

    def _rebuild_palette_buttons(self) -> None:
        """Build clickable/draggable item buttons inside the Composition Palette."""
        pr = self.palette_rect
        x = pr.x + 12
        w = pr.width - 24
        btn_h = 26
        gap = 5
        y = pr.y + 50
        self._palette_buttons = []
        last_cat = None
        for item in PALETTE_ITEMS:
            if last_cat is not None and item.category != last_cat:
                y += 22
            self._palette_buttons.append((item, pygame.Rect(x, y, w, btn_h)))
            y += btn_h + gap
            last_cat = item.category

    def _sync_button_states(self) -> None:
        """Synchronize button active/disabled flags with current editor state."""
        can_manipulate = self.selected_entity is not None and self.selected_entity.is_manipulable
        tool_map = {
            "select": EditorTool.SELECT,
            "move": EditorTool.MOVE,
            "draw_room": EditorTool.DRAW_ROOM,
            "draw_corridor": EditorTool.DRAW_CORRIDOR,
            "draw_wall": EditorTool.DRAW_WALL,
            "draw_obstacle": EditorTool.DRAW_OBSTACLE,
            "draw_exit": EditorTool.DRAW_EXIT,
            "draw_doorway": EditorTool.DRAW_DOORWAY,
            "connect": EditorTool.CONNECT,
            "pan": EditorTool.PAN,
        }
        for btn in self._buttons:
            if btn.action_id == "load_menu":
                btn.is_active = self.load_menu_open
            elif btn.action_id == "palette":
                btn.is_active = self.palette_open
            elif btn.action_id in tool_map:
                btn.is_active = self.active_tool == tool_map[btn.action_id]
            elif btn.action_id == "grid":
                btn.is_active = self.grid_visible
            elif btn.action_id == "snap":
                btn.is_active = self.snap_to_grid
            elif btn.action_id == "auto_walls":
                btn.is_active = self.auto_walls_enabled
            else:
                btn.is_active = False

        has_staged = self.selected_staged_group_id is not None
        for btn in self._prop_buttons:
            if btn.action_id == "rotate":
                btn.is_disabled = not (can_manipulate or self._drag_mode == "compose" or has_staged)
            elif btn.action_id == "clear_sel":
                btn.is_disabled = self.selected_entity is None and not has_staged
            elif btn.action_id == "duplicate":
                btn.is_disabled = (
                    not has_staged
                    and (
                        self.selected_entity is None
                        or self.selected_entity.kind not in ("obstacle", "spawn_region", "wall", "walkable_area")
                    )
                )
            elif btn.action_id == "delete":
                btn.is_disabled = (
                    not has_staged
                    and (
                        self.selected_entity is None
                        or self.selected_entity.kind
                        not in ("obstacle", "spawn_region", "wall", "walkable_area", "exit", "doorway")
                    )
                )
            elif btn.action_id == "toggle_exit":
                btn.is_disabled = self.selected_entity is None or self.selected_entity.kind != "exit"
            elif btn.action_id == "uniform_scale":
                btn.is_active = self.uniform_scale
                btn.label = "Uniform: ON" if self.uniform_scale else "Uniform: OFF"

    def set_status(self, message: str, is_error: bool = False) -> None:
        """Update status feedback text shown in the properties panel and status bar."""
        self.status_message = message
        self.status_is_error = is_error

    # -----------------------------------------------------------------------
    # Phase 2/3 Layout Loading (Isolated Working Copy & Rollback)
    # -----------------------------------------------------------------------

    def _commit_loaded_building(
        self,
        new_building: Building,
        label: str,
        staged_groups: Optional[list[StagedGroup]] = None,
        auto_walls_enabled: Optional[bool] = None,
        file_path: Optional[Path] = None,
    ) -> None:
        """Install a deep-copied Building (and optional staged groups) as the isolated working copy."""
        working_copy = copy.deepcopy(new_building)
        self.selected_entity = None
        self.staged_groups = copy.deepcopy(staged_groups) if staged_groups else []
        self.selected_staged_group_id = None
        if auto_walls_enabled is not None:
            self.auto_walls_enabled = auto_walls_enabled
        self._original_building_snapshot = copy.deepcopy(working_copy)
        self._cancel_drag()
        self.has_unsaved_changes = False
        self.current_file_path = file_path
        self.load_menu_open = False
        self._pending_load_action = None
        self._pending_load_label = ""
        self.set_status(f"Loaded {label}", is_error=False)
        if self._on_building_loaded is not None:
            self._on_building_loaded(working_copy)

    def load_blank_canvas(
        self, width: float = 40.0, height: float = 30.0, confirm: bool = False
    ) -> bool:
        """Load an empty Building canvas for manual layout drawing from scratch."""
        if self.has_unsaved_changes and not confirm:
            self._pending_load_label = f"blank canvas ({width:.0f}x{height:.0f}m)"
            self._pending_load_action = lambda: self.load_blank_canvas(width, height, confirm=True)
            self.set_status("Unsaved changes: confirm replace or cancel", is_error=True)
            return False
        blank = Building(id="editor_blank", width=width, height=height)
        self._commit_loaded_building(blank, f"blank ({width:.0f}x{height:.0f}m)")
        return True

    def load_generated_family(
        self,
        family_name: str,
        seed: int = 42,
        confirm: bool = False,
    ) -> bool:
        """Load one of the 4 existing procedural layout families into an isolated working copy."""
        if self.has_unsaved_changes and not confirm:
            self._pending_load_label = f"family '{family_name}'"
            self._pending_load_action = lambda: self.load_generated_family(
                family_name, seed=seed, confirm=True
            )
            self.set_status("Unsaved changes: confirm replace or cancel", is_error=True)
            return False

        norm = family_name.strip().lower().replace("_", "")
        try:
            if norm == "openhall":
                res = OpenHallGenerator().generate(OpenHallConfig(building_id="editor_open_hall"), seed=seed)
            elif norm == "bottleneck":
                res = BottleneckGenerator().generate(BottleneckConfig(building_id="editor_bottleneck"), seed=seed)
            elif norm == "corridornetwork":
                res = CorridorNetworkGenerator().generate(
                    CorridorNetworkConfig(building_id="editor_corridor_network"), seed=seed
                )
            elif norm == "multiroom":
                res = MultiRoomGenerator().generate(MultiRoomConfig(building_id="editor_multi_room"), seed=seed)
            else:
                self.set_status(f"Unknown layout family: {family_name}", is_error=True)
                return False

            if not res.success or res.building is None:
                self.set_status(f"Generation failed: {'; '.join(res.errors)}", is_error=True)
                return False

            self._commit_loaded_building(res.building, family_name)
            return True
        except Exception as exc:
            self.set_status(f"Load failed: {exc}", is_error=True)
            return False

    def save_layout(self, building: Building, path: Optional[str | Path] = None) -> bool:
        """Save current Building and staged groups to `path` or `self.current_file_path`."""
        target = Path(path) if path is not None else (
            self.current_file_path if self.current_file_path is not None else Path("maps/custom_layout.json")
        )
        return self.save_layout_as(building, target)

    def save_layout_as(self, building: Building, path: Optional[str | Path] = None) -> bool:
        """Save current Building and staged groups to a specific JSON path."""
        target = Path(path) if path is not None else Path("maps/custom_layout.json")
        try:
            saved_path = save_editor_layout(
                building,
                self.staged_groups,
                target,
                auto_walls_enabled=self.auto_walls_enabled,
            )
            self.current_file_path = saved_path
            self.has_unsaved_changes = False
            self.load_menu_open = False
            self._rebuild_load_menu_buttons()
            self.set_status(f"Saved {saved_path.name}", is_error=False)
            return True
        except Exception as exc:
            self.set_status(f"Save failed: {exc}", is_error=True)
            return False

    def load_custom_layout(self, path: str | Path, confirm: bool = False) -> bool:
        """Load a custom or canonical Building JSON file with validation and unsaved guard."""
        return self.load_json_file(path, confirm=confirm)

    def load_json_file(self, path: str | Path, confirm: bool = False) -> bool:
        """Load an existing Building JSON file safely, preserving current layout on failure."""
        if self.has_unsaved_changes and not confirm:
            p_str = str(path)
            self._pending_load_label = Path(p_str).name
            self._pending_load_action = lambda: self.load_json_file(p_str, confirm=True)
            self.set_status("Unsaved changes: Save, Discard, or Cancel", is_error=True)
            return False

        try:
            loaded, staged, auto_walls = load_editor_layout(
                path, validate_fn=self._validate_building_state
            )
            p = Path(path)
            self._commit_loaded_building(
                loaded,
                p.name,
                staged_groups=staged,
                auto_walls_enabled=auto_walls,
                file_path=p,
            )
            return True
        except Exception as exc:
            self.set_status(f"JSON load error: {exc}", is_error=True)
            return False

    def save_and_confirm_pending_load(self, building: Building) -> bool:
        """Save current layout first, then execute deferred load."""
        if self._pending_load_action is None:
            return False
        if not self.save_layout(building):
            return False
        return self.confirm_pending_load()

    def confirm_pending_load(self) -> bool:
        """Execute a deferred load waiting on unsaved-changes confirmation."""
        if self._pending_load_action is None:
            return False
        action = self._pending_load_action
        self._pending_load_action = None
        self._pending_load_label = ""
        action()
        return True

    def cancel_pending_load(self) -> None:
        """Cancel a deferred load waiting on unsaved-changes confirmation."""
        self._pending_load_action = None
        self._pending_load_label = ""
        self.set_status("Load cancelled", is_error=False)

    def confirm_pending_delete(self) -> bool:
        """Execute a deferred delete waiting on confirmation."""
        if self._pending_delete_action is None:
            return False
        action = self._pending_delete_action
        self._pending_delete_action = None
        self._pending_delete_label = ""
        action()
        return True

    def cancel_pending_delete(self) -> None:
        """Cancel a deferred delete without modifying Building or staged groups."""
        self._pending_delete_action = None
        self._pending_delete_label = ""
        self.set_status("Delete cancelled", is_error=False)

    # -----------------------------------------------------------------------
    # Grid, Snap, Corridor Width, Tools, Viewport Helpers
    # -----------------------------------------------------------------------

    def set_corridor_width(self, width_m: float) -> float:
        """Set corridor drawing width clamped to valid [0.8, 10.0] m range."""
        self.corridor_width_m = round(
            max(self.MIN_CORRIDOR_WIDTH_M, min(self.MAX_CORRIDOR_WIDTH_M, float(width_m))), 2
        )
        return self.corridor_width_m

    def snap_point(self, world_pt: Point) -> Point:
        """Snap a world Point to the active grid spacing if snap_to_grid is enabled."""
        if not self.snap_to_grid or self.grid_spacing_m <= 0.0:
            return world_pt
        s = self.grid_spacing_m
        return Point(
            x=round(world_pt.x / s) * s,
            y=round(world_pt.y / s) * s,
        )

    def toggle_grid(self) -> None:
        """Toggle grid visibility."""
        self.grid_visible = not self.grid_visible

    def toggle_snap(self) -> None:
        """Toggle snap-to-grid mode."""
        self.snap_to_grid = not self.snap_to_grid

    def set_tool(self, tool: EditorTool) -> None:
        """Set active editor tool and cancel any active drag/drawing preview."""
        self.active_tool = tool
        self._cancel_drag()
        if self.status_is_error:
            self.set_status(f"Tool: {tool.value.replace('_', ' ').title()}", is_error=False)

    def clear_selection(self) -> None:
        """Clear the currently selected component or staged group."""
        self.selected_entity = None
        self.selected_staged_group_id = None
        self._cancel_drag()
        if self.status_is_error:
            self.set_status("Ready", is_error=False)

    def get_selected_staged_group(self) -> Optional[StagedGroup]:
        """Return the currently selected StagedGroup, if any."""
        if self.selected_staged_group_id is None:
            return None
        return next((sg for sg in self.staged_groups if sg.group_id == self.selected_staged_group_id), None)

    def toggle_uniform_scale(self) -> None:
        """Toggle uniform aspect-ratio lock for universal scaling/resizing."""
        self.uniform_scale = not self.uniform_scale
        self.set_status(
            f"Uniform scaling: {'ON' if self.uniform_scale else 'OFF'}", is_error=False
        )

    def _cancel_drag(self) -> None:
        """Cancel any in-progress pan, move, resize, or draw preview without modifying Building."""
        self._is_panning = False
        self._last_pan_pos = None
        self._drag_mode = None
        self._drag_handle = None
        self._drag_start_world = None
        self._drag_orig_bounds = None
        self._drag_preview_bounds = None
        self._drag_preview_segment = None
        self._drag_preview_label = ""
        self._drag_is_horizontal = None
        self._compose_group = None
        self._compose_top_left = None
        self._compose_preview_valid = True
        self._compose_preview_reason = ""
        self._connect_source = None
        self._connect_hover = None
        self._connect_plan = None
        self._portal_preview_segment = None
        self._portal_preview_valid = True
        self._portal_preview_label = ""

    def fit_to_canvas(self, viewport: Viewport) -> None:
        """Reset zoom and pan so the layout fits cleanly inside the editor canvas."""
        viewport.reset_view()

    def zoom_in(self, viewport: Viewport) -> None:
        """Zoom in around the center of the editor canvas."""
        viewport.zoom_at(1.25, self.canvas_rect.center)

    def zoom_out(self, viewport: Viewport) -> None:
        """Zoom out around the center of the editor canvas."""
        viewport.zoom_at(1.0 / 1.25, self.canvas_rect.center)

    # -----------------------------------------------------------------------
    # Component Selection & Hit Testing
    # -----------------------------------------------------------------------

    def collect_hits_at_world_point(
        self, building: Building, world_pt: Point, viewport: Viewport
    ) -> list[SelectedEntity]:
        """Collect all selectable components intersecting `world_pt` in priority order."""
        tol_m = max(0.35, 9.0 / max(1.0, viewport.scale))
        hits: list[SelectedEntity] = []

        for obs in building.obstacles:
            if obs.bounds.contains_point(world_pt):
                hits.append(SelectedEntity("obstacle", obs.id, bounds=obs.bounds))

        for ex in building.exits:
            if ex.segment is not None and _point_to_segment_distance(world_pt, ex.segment) <= tol_m:
                sub = "open" if ex.is_open else "closed"
                hits.append(SelectedEntity("exit", ex.id, subkind=sub, segment=ex.segment))

        for door in building.doorways:
            if _point_to_segment_distance(world_pt, door.segment) <= tol_m:
                hits.append(SelectedEntity("doorway", door.id, segment=door.segment))

        for wall in building.walls:
            if wall.footprint.contains_point(world_pt) or _point_to_segment_distance(world_pt, wall.segment) <= tol_m:
                hits.append(SelectedEntity("wall", wall.id, subkind=wall.wall_type.value, segment=wall.segment))

        for sr in building.spawn_regions:
            if sr.bounds.contains_point(world_pt):
                hits.append(SelectedEntity("spawn_region", sr.id, subkind=sr.walkable_area_id, bounds=sr.bounds))

        for area in building.walkable_areas:
            if area.bounds.contains_point(world_pt):
                hits.append(SelectedEntity("walkable_area", area.id, subkind=area.area_type, bounds=area.bounds))

        return hits

    def select_at_world_point(
        self,
        building: Building,
        world_pt: Point,
        viewport: Viewport,
        screen_pos: Optional[tuple[int, int]] = None,
    ) -> Optional[SelectedEntity]:
        """Select component at `world_pt`, cycling overlapping hits on repeated clicks."""
        hits = self.collect_hits_at_world_point(building, world_pt, viewport)
        if not hits:
            self.selected_entity = None
            self._last_click_pos = None
            self._cycle_index = 0
            return None

        if (
            screen_pos is not None
            and self._last_click_pos is not None
            and math.hypot(screen_pos[0] - self._last_click_pos[0], screen_pos[1] - self._last_click_pos[1]) <= 4.0
        ):
            self._cycle_index = (self._cycle_index + 1) % len(hits)
        else:
            self._cycle_index = 0

        self._last_click_pos = screen_pos
        self.selected_entity = hits[self._cycle_index]
        return self.selected_entity

    def _refresh_selected_entity(self, building: Building) -> None:
        """Sync selected_entity snapshot after a committed geometry update."""
        if self.selected_entity is None:
            return
        sel = self.selected_entity
        if sel.kind == "obstacle":
            obs = next((o for o in building.obstacles if o.id == sel.id), None)
            self.selected_entity = SelectedEntity("obstacle", obs.id, bounds=obs.bounds) if obs else None
        elif sel.kind == "spawn_region":
            sr = next((s for s in building.spawn_regions if s.id == sel.id), None)
            self.selected_entity = (
                SelectedEntity("spawn_region", sr.id, subkind=sr.walkable_area_id, bounds=sr.bounds) if sr else None
            )
        elif sel.kind == "walkable_area":
            area = building.get_walkable_area(sel.id)
            self.selected_entity = (
                SelectedEntity("walkable_area", area.id, subkind=area.area_type, bounds=area.bounds) if area else None
            )

    # -----------------------------------------------------------------------
    # Validated Move, Rotate, Resize Operations (Phase 2)
    # -----------------------------------------------------------------------

    def _get_resize_handles(self, rect: Rectangle, viewport: Viewport) -> dict[str, pygame.Rect]:
        """Compute screen-space corner and side resize handle rects for a Rectangle."""
        sx, sy, sw, sh = viewport.world_to_screen_rect(rect)
        hs = 10
        half = hs // 2
        cx = int(round(sx + sw / 2.0))
        cy = int(round(sy + sh / 2.0))
        return {
            "nw": pygame.Rect(int(round(sx)) - half, int(round(sy)) - half, hs, hs),
            "ne": pygame.Rect(int(round(sx + sw)) - half, int(round(sy)) - half, hs, hs),
            "sw": pygame.Rect(int(round(sx)) - half, int(round(sy + sh)) - half, hs, hs),
            "se": pygame.Rect(int(round(sx + sw)) - half, int(round(sy + sh)) - half, hs, hs),
            "n": pygame.Rect(cx - half, int(round(sy)) - half, hs, hs),
            "s": pygame.Rect(cx - half, int(round(sy + sh)) - half, hs, hs),
            "w": pygame.Rect(int(round(sx)) - half, cy - half, hs, hs),
            "e": pygame.Rect(int(round(sx + sw)) - half, cy - half, hs, hs),
        }

    def _validate_building_state(self, building: Building) -> Optional[str]:
        """Run Building.validate() and LayoutValidator; return error string or None if valid."""
        try:
            building.validate()
            has_exits = bool(building.exits)
            val_report = LayoutValidator.validate_layout(
                building,
                require_exits=has_exits,
                check_reachability=has_exits,
            )
            if not val_report.is_valid:
                return val_report.errors[0]
        except Exception as exc:
            return str(exc)
        return None

    def _apply_validated_bounds(
        self, building: Building, sel: SelectedEntity, new_bounds: Rectangle, action_name: str
    ) -> bool:
        """Validate `new_bounds` via Building.validate() and LayoutValidator; rollback on failure."""
        if sel.kind == "obstacle":
            target = next((o for o in building.obstacles if o.id == sel.id), None)
            if target is None:
                return False
            old_bounds = target.bounds
            target.bounds = new_bounds
        elif sel.kind == "spawn_region":
            target = next((s for s in building.spawn_regions if s.id == sel.id), None)
            if target is None:
                return False
            old_bounds = target.bounds
            target.bounds = new_bounds
        else:
            self.set_status(
                f"Cannot {action_name} {sel.kind}: structural/connected component is locked",
                is_error=True,
            )
            return False

        err = self._validate_building_state(building)
        if err is not None:
            target.bounds = old_bounds
            self.set_status(f"Rejected {action_name}: {err}", is_error=True)
            return False

        self.has_unsaved_changes = True
        self._refresh_selected_entity(building)
        self.set_status(f"{action_name.title()} {sel.id} OK", is_error=False)
        return True

    def move_selected(self, building: Building, dx: float, dy: float) -> bool:
        """Move the currently selected manipulable component by (dx, dy) metres."""
        if self.selected_entity is None:
            self.set_status("No component selected", is_error=True)
            return False
        sel = self.selected_entity
        if not sel.is_manipulable or sel.bounds is None:
            self.set_status(f"Cannot move {sel.kind}: structural/connected component is locked", is_error=True)
            return False

        b = sel.bounds
        new_pos = self.snap_point(Point(b.x + dx, b.y + dy))
        new_bounds = Rectangle(new_pos.x, new_pos.y, b.width, b.height)
        return self._apply_validated_bounds(building, sel, new_bounds, "move")

    def rotate_selected(self, building: Building) -> bool:
        """Rotate the currently selected manipulable component or staged group by 90 degrees."""
        sg = self.get_selected_staged_group()
        if sg is not None:
            return self.rotate_staged_group(building, sg.group_id)
        if self.selected_entity is None:
            self.set_status("No component selected", is_error=True)
            return False
        sel = self.selected_entity
        if not sel.is_manipulable or sel.bounds is None:
            self.set_status(f"Cannot rotate {sel.kind}: structural/connected component is locked", is_error=True)
            return False

        b = sel.bounds
        cx = b.x + b.width / 2.0
        cy = b.y + b.height / 2.0
        new_w, new_h = b.height, b.width
        new_bounds = Rectangle(cx - new_w / 2.0, cy - new_h / 2.0, new_w, new_h)
        return self._apply_validated_bounds(building, sel, new_bounds, "rotate")

    def resize_selected(self, building: Building, new_bounds: Rectangle) -> bool:
        """Resize the currently selected manipulable component to `new_bounds`."""
        if self.selected_entity is None:
            self.set_status("No component selected", is_error=True)
            return False
        sel = self.selected_entity
        if not sel.is_manipulable or sel.bounds is None:
            self.set_status(f"Cannot resize {sel.kind}: structural/connected component is locked", is_error=True)
            return False

        min_dim = 0.5 if sel.kind == "spawn_region" else self.MIN_OBSTACLE_SIZE_M
        if new_bounds.width < min_dim or new_bounds.height < min_dim:
            self.set_status(f"Resize rejected: min dimension for {sel.kind} is {min_dim:.1f}m", is_error=True)
            return False

        return self._apply_validated_bounds(building, sel, new_bounds, "resize")

    def _compute_resized_rect(
        self,
        orig: Rectangle,
        handle: str,
        world_pt: Point,
        min_w: float,
        min_h: Optional[float] = None,
        uniform: bool = False,
    ) -> Optional[Rectangle]:
        """Compute resized Rectangle from corner or side handle drag, enforcing minimum dimensions."""
        mh = min_w if min_h is None else min_h
        pt = self.snap_point(world_pt)
        left, top, right, bottom = orig.left, orig.top, orig.right, orig.bottom
        if "w" in handle:
            left = min(pt.x, right - min_w)
        if "e" in handle:
            right = max(pt.x, left + min_w)
        if "n" in handle:
            top = min(pt.y, bottom - mh)
        if "s" in handle:
            bottom = max(pt.y, top + mh)
        w = right - left
        h = bottom - top
        if uniform and orig.width > 1e-6 and orig.height > 1e-6:
            aspect = orig.width / orig.height
            if handle in ("n", "s"):
                w = max(min_w, h * aspect)
                right = left + w
            else:
                h = max(mh, w / aspect)
                if "n" in handle:
                    top = bottom - h
                else:
                    bottom = top + h
        if w < min_w - 1e-6 or h < mh - 1e-6:
            return None
        return Rectangle(left, top, w, h)

    # -----------------------------------------------------------------------
    # Universal Resizing & Scaling System (Components, Staged Groups, Layouts)
    # -----------------------------------------------------------------------

    def resize_component(
        self,
        building: Building,
        sel: SelectedEntity,
        new_bounds: Rectangle,
        wall_thickness: Optional[float] = None,
    ) -> bool:
        """Resize an individual Building component (obstacle, spawn_region, room, corridor, wall) with rollback."""
        if sel.kind in ("obstacle", "spawn_region"):
            min_dim = 0.5 if sel.kind == "spawn_region" else self.MIN_OBSTACLE_SIZE_M
            if new_bounds.width < min_dim - 1e-6 or new_bounds.height < min_dim - 1e-6:
                self.set_status(f"Resize rejected: min dimension for {sel.kind} is {min_dim:.1f}m", is_error=True)
                return False
            return self._apply_validated_bounds(building, sel, new_bounds, "resize")

        if sel.kind == "walkable_area":
            area = building.get_walkable_area(sel.id)
            if area is None:
                return False
            if area.area_type == "corridor":
                length = max(new_bounds.width, new_bounds.height)
                width = min(new_bounds.width, new_bounds.height)
                if length < self.MIN_CORRIDOR_LENGTH_M - 1e-6 or width < self.MIN_CORRIDOR_WIDTH_M - 1e-6:
                    self.set_status(
                        f"Resize rejected: corridor min {self.MIN_CORRIDOR_LENGTH_M:.1f}x{self.MIN_CORRIDOR_WIDTH_M:.1f}m",
                        is_error=True,
                    )
                    return False
            else:
                if new_bounds.width < self.MIN_ROOM_SIZE_M - 1e-6 or new_bounds.height < self.MIN_ROOM_SIZE_M - 1e-6:
                    self.set_status(
                        f"Resize rejected: room min {self.MIN_ROOM_SIZE_M:.1f}x{self.MIN_ROOM_SIZE_M:.1f}m",
                        is_error=True,
                    )
                    return False
            old_bounds = area.bounds
            area.bounds = new_bounds
            err = self._validate_building_state(building)
            if err is not None:
                area.bounds = old_bounds
                self.set_status(f"Resize rejected: {err}", is_error=True)
                return False
            self.has_unsaved_changes = True
            self._sync_auto_walls(building)
            self.selected_entity = SelectedEntity(
                "walkable_area", area.id, subkind=area.area_type, bounds=area.bounds
            )
            self.set_status(f"Resized {area.id} ({new_bounds.width:.1f}x{new_bounds.height:.1f}m)", is_error=False)
            return True

        if sel.kind == "wall":
            wall = building.get_wall(sel.id)
            if wall is None:
                return False
            old_start, old_end, old_thick = wall.start, wall.end, wall.thickness
            is_horiz = abs(wall.end.x - wall.start.x) >= abs(wall.end.y - wall.start.y)
            if is_horiz:
                new_start = Point(new_bounds.left, wall.start.y)
                new_end = Point(new_bounds.right, wall.end.y)
            else:
                new_start = Point(wall.start.x, new_bounds.top)
                new_end = Point(wall.end.x, new_bounds.bottom)
            new_seg = LineSegment(new_start, new_end)
            if new_seg.length < self.MIN_WALL_LENGTH_M - 1e-6:
                self.set_status(
                    f"Resize rejected: wall min length is {self.MIN_WALL_LENGTH_M:.1f}m", is_error=True
                )
                return False
            new_thick = old_thick if wall_thickness is None else max(0.05, min(1.0, float(wall_thickness)))
            wall.start = new_start
            wall.end = new_end
            wall.thickness = new_thick
            err = self._validate_building_state(building)
            if err is not None:
                wall.start, wall.end, wall.thickness = old_start, old_end, old_thick
                self.set_status(f"Resize rejected: {err}", is_error=True)
                return False
            self.has_unsaved_changes = True
            self.selected_entity = SelectedEntity(
                "wall", wall.id, subkind=wall.wall_type.value, segment=wall.segment
            )
            self.set_status(f"Resized {wall.id} (L={wall.segment.length:.1f}m, T={wall.thickness:.2f}m)", is_error=False)
            return True

        self.set_status(f"Resize unsupported for {sel.kind}", is_error=True)
        return False

    def move_staged_group(self, building: Building, group_id: str, dx: float, dy: float) -> bool:
        """Move a staged group by (dx, dy) with snap-to-grid and validation rollback."""
        sg = next((g for g in self.staged_groups if g.group_id == group_id), None)
        if sg is None:
            return False
        old_pos = sg.top_left
        sg.top_left = self.snap_point(Point(old_pos.x + dx, old_pos.y + dy))
        err = validate_staged_group(
            building, self.staged_groups, sg, self._validate_building_state, exclude_group_id=sg.group_id
        )
        if err is not None:
            sg.top_left = old_pos
            self.set_status(f"Move group rejected: {err}", is_error=True)
            return False
        self.has_unsaved_changes = True
        self.set_status(f"Moved {sg.group_id} ({sg.status})", is_error=False)
        return True

    def rotate_staged_group(self, building: Building, group_id: str) -> bool:
        """Rotate a staged group 90 degrees clockwise with validation rollback."""
        sg = next((g for g in self.staged_groups if g.group_id == group_id), None)
        if sg is None:
            return False
        old_group = sg.group
        sg.group = rotate_group_cw90(sg.group)
        err = validate_staged_group(
            building, self.staged_groups, sg, self._validate_building_state, exclude_group_id=sg.group_id
        )
        if err is not None:
            sg.group = old_group
            self.set_status(f"Rotate group rejected: {err}", is_error=True)
            return False
        self.has_unsaved_changes = True
        self.set_status(f"Rotated {sg.group_id} 90 deg", is_error=False)
        return True

    def scale_staged_group(
        self,
        building: Building,
        group_id: str,
        scale_x: float,
        scale_y: float,
        uniform: Optional[bool] = None,
    ) -> bool:
        """Scale a staged group uniformly or non-uniformly with validation rollback."""
        sg = next((g for g in self.staged_groups if g.group_id == group_id), None)
        if sg is None:
            return False
        use_uniform = self.uniform_scale if uniform is None else uniform
        old_group = sg.group
        try:
            sg.group = scale_composition_group(old_group, scale_x, scale_y, uniform=use_uniform)
        except Exception as exc:
            sg.group = old_group
            self.set_status(f"Scale rejected: {exc}", is_error=True)
            return False
        err = validate_staged_group(
            building, self.staged_groups, sg, self._validate_building_state, exclude_group_id=sg.group_id
        )
        if err is not None:
            sg.group = old_group
            self.set_status(f"Scale rejected: {err}", is_error=True)
            return False
        self.has_unsaved_changes = True
        self.set_status(
            f"Scaled {sg.group_id} to {sg.group.width:.1f}x{sg.group.height:.1f}m", is_error=False
        )
        return True

    def scale_selected(
        self,
        building: Building,
        scale_x: Optional[float] = None,
        scale_y: Optional[float] = None,
        scale_pct: Optional[float] = None,
        target_width: Optional[float] = None,
        target_height: Optional[float] = None,
        uniform: Optional[bool] = None,
    ) -> bool:
        """Universal scaling entry point for staged groups, individual components, or full Building."""
        use_uniform = self.uniform_scale if uniform is None else uniform

        def _resolve_factors(cur_w: float, cur_h: float) -> Optional[tuple[float, float]]:
            if scale_pct is not None:
                f = float(scale_pct) / 100.0
                return (f, f)
            sx = (float(target_width) / cur_w) if (target_width is not None and cur_w > 1e-6) else (
                float(scale_x) if scale_x is not None else 1.0
            )
            sy = (float(target_height) / cur_h) if (target_height is not None and cur_h > 1e-6) else (
                float(scale_y) if scale_y is not None else (sx if use_uniform else 1.0)
            )
            if use_uniform:
                if target_height is not None and target_width is None and scale_x is None:
                    sx = sy
                else:
                    sy = sx
            return (sx, sy)

        sg = self.get_selected_staged_group()
        if sg is not None:
            factors = _resolve_factors(sg.group.width, sg.group.height)
            if factors is None or factors[0] <= 0 or factors[1] <= 0:
                self.set_status("Scale rejected: dimensions must be positive", is_error=True)
                return False
            return self.scale_staged_group(building, sg.group_id, factors[0], factors[1], uniform=use_uniform)

        if self.selected_entity is not None:
            sel = self.selected_entity
            if sel.bounds is not None:
                cur = sel.bounds
                factors = _resolve_factors(cur.width, cur.height)
                if factors is None or factors[0] <= 0 or factors[1] <= 0:
                    self.set_status("Scale rejected: dimensions must be positive", is_error=True)
                    return False
                new_b = Rectangle(cur.x, cur.y, cur.width * factors[0], cur.height * factors[1])
                # For a walkable_area in a generated layout with portals/exterior walls, scale the whole layout
                if sel.kind == "walkable_area" and (
                    building.doorways
                    or building.exits
                    or new_b.right > building.width + 1e-4
                    or new_b.bottom > building.height + 1e-4
                ):
                    ok, msg = scale_building_layout(
                        building, factors[0], factors[1], uniform=use_uniform, validate_fn=self._validate_building_state
                    )
                    self.set_status(msg, is_error=not ok)
                    if ok:
                        self.has_unsaved_changes = True
                        self._refresh_selected_entity(building)
                    return ok
                return self.resize_component(building, sel, new_b)
            if sel.kind == "wall" and sel.segment is not None:
                wall = building.get_wall(sel.id)
                if wall is None:
                    return False
                is_horiz = abs(wall.end.x - wall.start.x) >= abs(wall.end.y - wall.start.y)
                cur_w = wall.segment.length if is_horiz else wall.thickness
                cur_h = wall.thickness if is_horiz else wall.segment.length
                factors = _resolve_factors(cur_w, cur_h)
                if factors is None or factors[0] <= 0 or factors[1] <= 0:
                    self.set_status("Scale rejected: dimensions must be positive", is_error=True)
                    return False
                if is_horiz:
                    new_b = Rectangle(
                        min(wall.start.x, wall.end.x), wall.start.y, cur_w * factors[0], wall.thickness
                    )
                    new_t = wall.thickness * factors[1]
                else:
                    new_b = Rectangle(
                        wall.start.x, min(wall.start.y, wall.end.y), wall.thickness, cur_h * factors[1]
                    )
                    new_t = wall.thickness * factors[0]
                return self.resize_component(building, sel, new_b, wall_thickness=new_t)

        # No single component/staged group selected -> scale full Building layout
        factors = _resolve_factors(building.width, building.height)
        if factors is None or factors[0] <= 0 or factors[1] <= 0:
            self.set_status("Scale rejected: dimensions must be positive", is_error=True)
            return False
        ok, msg = scale_building_layout(
            building, factors[0], factors[1], uniform=use_uniform, validate_fn=self._validate_building_state
        )
        self.set_status(msg, is_error=not ok)
        if ok:
            self.has_unsaved_changes = True
        return ok

    def reset_selected_scale(self, building: Building) -> bool:
        """Reset selected staged group or full Building layout to its original dimensions."""
        sg = self.get_selected_staged_group()
        if sg is not None:
            old_group = sg.group
            sg.group = copy.deepcopy(sg.original_group)
            err = validate_staged_group(
                building, self.staged_groups, sg, self._validate_building_state, exclude_group_id=sg.group_id
            )
            if err is not None:
                sg.group = old_group
                self.set_status(f"Reset rejected: {err}", is_error=True)
                return False
            self.set_status(
                f"Reset {sg.group_id} to {sg.group.width:.1f}x{sg.group.height:.1f}m", is_error=False
            )
            return True

        if self._original_building_snapshot is not None:
            snap = copy.deepcopy(self._original_building_snapshot)
            building.width = snap.width
            building.height = snap.height
            building.walkable_areas = snap.walkable_areas
            building.walls = snap.walls
            building.obstacles = snap.obstacles
            building.exits = snap.exits
            building.doorways = snap.doorways
            building.spawn_regions = snap.spawn_regions
            self.selected_entity = None
            self.set_status(f"Reset layout to {building.width:.1f}x{building.height:.1f}m", is_error=False)
            return True

        self.set_status("Nothing to reset", is_error=True)
        return False

    def delete_selected(self, building: Building, confirm: bool = False) -> bool:
        """Delete the selected staged group (with confirmation) or committed component safely."""
        sg = self.get_selected_staged_group()
        if sg is not None:
            if not confirm:
                gid = sg.group_id
                self._pending_delete_label = f"group '{gid}' ({sg.group.name})"
                self._pending_delete_action = lambda: self.delete_selected(building, confirm=True)
                self.set_status(f"Confirm delete {gid}?", is_error=True)
                return False
            self.staged_groups = [g for g in self.staged_groups if g.group_id != sg.group_id]
            self.selected_staged_group_id = None
            self._cancel_drag()
            self.has_unsaved_changes = True
            self.set_status(f"Deleted {sg.group_id} ({sg.group.name})", is_error=False)
            return True

        if self.selected_entity is None:
            self.set_status("Select a component or group to delete", is_error=True)
            return False

        sel = self.selected_entity
        if sel.kind == "obstacle":
            idx = next((i for i, o in enumerate(building.obstacles) if o.id == sel.id), None)
            if idx is None:
                return False
            removed = building.obstacles.pop(idx)
            err = self._validate_building_state(building)
            if err is not None:
                building.obstacles.insert(idx, removed)
                self.set_status(f"Delete rejected: {err}", is_error=True)
                return False
        elif sel.kind == "spawn_region":
            idx = next((i for i, s in enumerate(building.spawn_regions) if s.id == sel.id), None)
            if idx is None:
                return False
            removed = building.spawn_regions.pop(idx)
            err = self._validate_building_state(building)
            if err is not None:
                building.spawn_regions.insert(idx, removed)
                self.set_status(f"Delete rejected: {err}", is_error=True)
                return False
        elif sel.kind == "wall":
            idx = next((i for i, w in enumerate(building.walls) if w.id == sel.id), None)
            if idx is None:
                return False
            removed = building.walls.pop(idx)
            err = self._validate_building_state(building)
            if err is not None:
                building.walls.insert(idx, removed)
                self.set_status(f"Delete rejected: {err}", is_error=True)
                return False
        elif sel.kind == "walkable_area":
            if len(building.walkable_areas) <= 1 and not confirm:
                self._pending_delete_label = f"layout area '{sel.id}'"
                self._pending_delete_action = lambda: self.delete_selected(building, confirm=True)
                self.set_status(f"Confirm delete {sel.id}?", is_error=True)
                return False
            area = building.get_walkable_area(sel.id)
            if area is None:
                return False
            # Snapshot for transactional rollback
            orig_areas = copy.deepcopy(building.walkable_areas)
            orig_obs = copy.deepcopy(building.obstacles)
            orig_doors = copy.deepcopy(building.doorways)
            orig_exits = copy.deepcopy(building.exits)
            orig_spawns = copy.deepcopy(building.spawn_regions)

            building.walkable_areas = [a for a in building.walkable_areas if a.id != area.id]
            for a in building.walkable_areas:
                if area.id in a.connected_area_ids:
                    a.connected_area_ids.remove(area.id)
            building.doorways = [d for d in building.doorways if area.id not in d.connected_area_ids]
            building.exits = [e for e in building.exits if e.connected_area_id != area.id]
            building.spawn_regions = [s for s in building.spawn_regions if s.walkable_area_id != area.id]
            building.obstacles = [o for o in building.obstacles if not area.bounds.contains_rect(o.bounds)]

            if building.walkable_areas:
                err = self._validate_building_state(building)
                if err is not None:
                    building.walkable_areas = orig_areas
                    building.obstacles = orig_obs
                    building.doorways = orig_doors
                    building.exits = orig_exits
                    building.spawn_regions = orig_spawns
                    self.set_status(f"Delete rejected: {err}", is_error=True)
                    return False
        elif sel.kind == "exit":
            if not confirm:
                self._pending_delete_label = f"exit '{sel.id}'"
                self._pending_delete_action = lambda: self.delete_selected(building, confirm=True)
                self.set_status(f"Confirm delete {sel.id}?", is_error=True)
                return False
            idx = next((i for i, e in enumerate(building.exits) if e.id == sel.id), None)
            if idx is None:
                return False
            removed = building.exits.pop(idx)
            err = self._validate_building_state(building)
            if err is not None:
                building.exits.insert(idx, removed)
                self.set_status(f"Delete rejected: {err}", is_error=True)
                return False
        elif sel.kind == "doorway":
            if not confirm:
                self._pending_delete_label = f"doorway '{sel.id}'"
                self._pending_delete_action = lambda: self.delete_selected(building, confirm=True)
                self.set_status(f"Confirm delete {sel.id}?", is_error=True)
                return False
            ok, msg = portal_delete_doorway(building, sel.id, self._validate_building_state)
            if not ok:
                self.set_status(msg, is_error=True)
                return False
        else:
            self.set_status(f"Cannot delete {sel.kind}: structural portal", is_error=True)
            return False

        self.selected_entity = None
        self._cancel_drag()
        self.has_unsaved_changes = True
        if sel.kind in ("walkable_area", "exit", "doorway"):
            self._sync_auto_walls(building)
        self.set_status(f"Deleted {sel.id}", is_error=False)
        return True

    # -----------------------------------------------------------------------
    # Phase 5 Component Connection & Validation
    # -----------------------------------------------------------------------

    def _sync_auto_walls(self, building: Building) -> None:
        """Recalculate auto-generated perimeter walls on Building and staged groups if enabled."""
        if not self.auto_walls_enabled:
            return
        auto_walls_regenerate(building, validate_fn=self._validate_building_state)
        for sg in self.staged_groups:
            regenerate_auto_walls_for_staged_group(sg)

    def toggle_auto_walls(self, building: Building) -> bool:
        """Toggle automatic perimeter wall generation and immediately update or clear auto walls."""
        self.auto_walls_enabled = not self.auto_walls_enabled
        if self.auto_walls_enabled:
            ok, msg, _ = auto_walls_regenerate(building, validate_fn=self._validate_building_state)
            for sg in self.staged_groups:
                regenerate_auto_walls_for_staged_group(sg)
            self.set_status(msg, is_error=not ok)
            return ok
        building.walls = [w for w in building.walls if not w.id.startswith(AUTO_WALL_PREFIX)]
        for sg in self.staged_groups:
            sg.group.walls = [w for w in sg.group.walls if not w.id.startswith(AUTO_WALL_PREFIX)]
        self.set_status("Auto walls: OFF", is_error=False)
        return True

    def regenerate_auto_walls(self, building: Building) -> tuple[bool, str, int]:
        """Explicitly regenerate automatic perimeter walls with validation and rollback."""
        ok, msg, count = auto_walls_regenerate(building, validate_fn=self._validate_building_state)
        for sg in self.staged_groups:
            regenerate_auto_walls_for_staged_group(sg)
        self.set_status(msg, is_error=not ok)
        return (ok, msg, count)

    def connect_components(
        self, building: Building, src: ConnectEndpoint, dst: ConnectEndpoint
    ) -> bool:
        """Connect two WalkableArea endpoints (committed or staged) with validation and rollback."""
        ok, msg = execute_connection(
            building,
            self.staged_groups,
            src,
            dst,
            self._validate_building_state,
            corridor_width_m=self.corridor_width_m,
        )
        self._connect_source = None
        self._connect_hover = None
        self._connect_plan = None
        self._portal_preview_segment = None
        self._portal_preview_valid = True
        self._portal_preview_label = ""
        self.set_status(msg, is_error=not ok)
        if ok:
            self.has_unsaved_changes = True
            self._sync_auto_walls(building)
            self.selected_staged_group_id = None
            area = building.get_walkable_area(dst.area_id)
            if area is not None:
                self.selected_entity = SelectedEntity(
                    "walkable_area", area.id, subkind=area.area_type, bounds=area.bounds
                )
        return ok

    # -----------------------------------------------------------------------
    # Phase 6 Interactive Exit & Doorway Controls
    # -----------------------------------------------------------------------

    def add_exit(self, building: Building, world_pt: Point, width: Optional[float] = None) -> Optional[Exit]:
        """Add an Exit at `world_pt` along a valid exterior boundary."""
        w = self.portal_width_m if width is None else width
        ok, msg, ex = portal_add_exit(building, world_pt, self._validate_building_state, width=w)
        self.set_status(msg, is_error=not ok)
        if ok and ex is not None:
            self.has_unsaved_changes = True
            self._sync_auto_walls(building)
            self.selected_entity = SelectedEntity(
                "exit", ex.id, subkind="open" if ex.is_open else "closed", segment=ex.segment
            )
            return ex
        return None

    def move_exit(self, building: Building, exit_id: str, target_pt: Point) -> bool:
        """Move an existing Exit along a valid exterior boundary."""
        ok, msg = portal_move_exit(building, exit_id, target_pt, self._validate_building_state)
        self.set_status(msg, is_error=not ok)
        if ok:
            self.has_unsaved_changes = True
            self._sync_auto_walls(building)
            ex = building.get_exit(exit_id)
            if ex is not None:
                self.selected_entity = SelectedEntity(
                    "exit", ex.id, subkind="open" if ex.is_open else "closed", segment=ex.segment
                )
        return ok

    def resize_exit(self, building: Building, exit_id: str, new_width: float) -> bool:
        """Resize an existing Exit opening width."""
        ok, msg = portal_resize_exit(building, exit_id, new_width, self._validate_building_state)
        self.set_status(msg, is_error=not ok)
        if ok:
            self.has_unsaved_changes = True
            self._sync_auto_walls(building)
            ex = building.get_exit(exit_id)
            if ex is not None:
                self.selected_entity = SelectedEntity(
                    "exit", ex.id, subkind="open" if ex.is_open else "closed", segment=ex.segment
                )
        return ok

    def toggle_exit_open(self, building: Building, exit_id: str) -> bool:
        """Toggle an Exit between OPEN and CLOSED."""
        ok, msg = portal_toggle_exit_open(building, exit_id, self._validate_building_state)
        self.set_status(msg, is_error=not ok)
        if ok:
            self.has_unsaved_changes = True
            ex = building.get_exit(exit_id)
            if ex is not None:
                self.selected_entity = SelectedEntity(
                    "exit", ex.id, subkind="open" if ex.is_open else "closed", segment=ex.segment
                )
        return ok

    def add_doorway(self, building: Building, world_pt: Point, width: Optional[float] = None) -> Optional[Doorway]:
        """Add a Doorway at `world_pt` along a valid shared area boundary."""
        w = min(1.5, self.portal_width_m) if width is None else width
        ok, msg, door = portal_add_doorway(building, world_pt, self._validate_building_state, width=w)
        self.set_status(msg, is_error=not ok)
        if ok and door is not None:
            self.has_unsaved_changes = True
            self._sync_auto_walls(building)
            self.selected_entity = SelectedEntity("doorway", door.id, segment=door.segment)
            return door
        return None

    def move_doorway(self, building: Building, doorway_id: str, target_pt: Point) -> bool:
        """Slide an existing Doorway along its shared area boundary."""
        ok, msg = portal_move_doorway(building, doorway_id, target_pt, self._validate_building_state)
        self.set_status(msg, is_error=not ok)
        if ok:
            self.has_unsaved_changes = True
            self._sync_auto_walls(building)
            door = building.get_doorway(doorway_id)
            if door is not None:
                self.selected_entity = SelectedEntity("doorway", door.id, segment=door.segment)
        return ok

    def resize_doorway(self, building: Building, doorway_id: str, new_width: float) -> bool:
        """Resize an existing Doorway opening width."""
        ok, msg = portal_resize_doorway(building, doorway_id, new_width, self._validate_building_state)
        self.set_status(msg, is_error=not ok)
        if ok:
            self.has_unsaved_changes = True
            self._sync_auto_walls(building)
            door = building.get_doorway(doorway_id)
            if door is not None:
                self.selected_entity = SelectedEntity("doorway", door.id, segment=door.segment)
        return ok

    # -----------------------------------------------------------------------
    # Phase 3 Drawing Tools (Room, Corridor, Wall, Obstacle)
    # -----------------------------------------------------------------------

    @staticmethod
    def _all_building_ids(building: Building) -> set[str]:
        return (
            {a.id for a in building.walkable_areas}
            | {w.id for w in building.walls}
            | {d.id for d in building.doorways}
            | {e.id for e in building.exits}
            | {o.id for o in building.obstacles}
            | {s.id for s in building.spawn_regions}
        )

    @classmethod
    def _next_unique_id(cls, building: Building, prefix: str) -> str:
        existing = cls._all_building_ids(building)
        idx = 1
        while f"{prefix}_{idx}" in existing:
            idx += 1
        return f"{prefix}_{idx}"

    def _compute_drawn_rect(self, p1: Point, p2: Point) -> Optional[Rectangle]:
        """Build a positive-dimension Rectangle from two world points, or None if zero-area."""
        min_x = min(p1.x, p2.x)
        max_x = max(p1.x, p2.x)
        min_y = min(p1.y, p2.y)
        max_y = max(p1.y, p2.y)
        w = max_x - min_x
        h = max_y - min_y
        if w <= 1e-6 or h <= 1e-6:
            return None
        return Rectangle(min_x, min_y, w, h)

    def _compute_drawn_corridor_rect(self, p1: Point, p2: Point) -> Optional[Rectangle]:
        """Build an axis-aligned corridor Rectangle with width `self.corridor_width_m`."""
        dx = abs(p2.x - p1.x)
        dy = abs(p2.y - p1.y)
        if dx <= 1e-6 and dy <= 1e-6:
            return None
        cw = self.corridor_width_m
        if dx >= dy:
            # Horizontal corridor
            min_x = min(p1.x, p2.x)
            length = max(p1.x, p2.x) - min_x
            if length <= 1e-6:
                return None
            return Rectangle(min_x, p1.y - cw / 2.0, length, cw)
        # Vertical corridor
        min_y = min(p1.y, p2.y)
        length = max(p1.y, p2.y) - min_y
        if length <= 1e-6:
            return None
        return Rectangle(p1.x - cw / 2.0, min_y, cw, length)

    def _compute_drawn_wall_segment(self, p1: Point, p2: Point) -> Optional[LineSegment]:
        """Build an axis-aligned (horizontal or vertical) LineSegment from p1 to p2."""
        dx = abs(p2.x - p1.x)
        dy = abs(p2.y - p1.y)
        if dx <= 1e-6 and dy <= 1e-6:
            return None
        if dx >= dy:
            end_pt = Point(p2.x, p1.y)
        else:
            end_pt = Point(p1.x, p2.y)
        if p1.distance_to(end_pt) <= 1e-6:
            return None
        return LineSegment(p1, end_pt)

    def add_room(self, building: Building, bounds: Rectangle) -> Optional[WalkableArea]:
        """Create and validate a new WalkableArea (room) in the canonical Building."""
        if bounds.width < self.MIN_ROOM_SIZE_M or bounds.height < self.MIN_ROOM_SIZE_M:
            self.set_status(
                f"Room rejected: min size is {self.MIN_ROOM_SIZE_M:.1f}x{self.MIN_ROOM_SIZE_M:.1f}m",
                is_error=True,
            )
            return None

        room_id = self._next_unique_id(building, "room")
        room = WalkableArea(id=room_id, bounds=bounds, connected_area_ids=[], area_type="room")
        building.walkable_areas.append(room)
        err = self._validate_building_state(building)
        if err is not None:
            building.walkable_areas.pop()
            self.set_status(f"Room rejected: {err}", is_error=True)
            return None

        self.has_unsaved_changes = True
        self._sync_auto_walls(building)
        self.selected_entity = SelectedEntity("walkable_area", room.id, subkind="room", bounds=room.bounds)
        self.set_status(f"Added {room.id} ({bounds.width:.1f}x{bounds.height:.1f}m)", is_error=False)
        return room

    @staticmethod
    def _align_corridor_to_adjacent_edges(
        building: Building,
        bounds: Rectangle,
        is_horizontal: Optional[bool] = None,
        tol: float = CORRIDOR_EDGE_TOLERANCE_M,
    ) -> Rectangle:
        """Align corridor endpoints/edges to nearby walkable-area boundaries within `tol` metres
        to tolerate slightly imprecise mouse placement without creating overlaps or false links.
        """
        left, top, right, bottom = bounds.left, bounds.top, bounds.right, bounds.bottom
        is_horiz = (bounds.width >= bounds.height) if is_horizontal is None else is_horizontal

        for area in building.walkable_areas:
            ab = area.bounds
            if is_horiz:
                aligned_end = False
                # End-to-end touching along horizontal axis (left/right edges)
                if min(bottom, ab.bottom) - max(top, ab.top) > 1e-4:
                    if abs(left - ab.right) <= tol and right > ab.right + 1e-4:
                        left = ab.right
                        aligned_end = True
                    if abs(right - ab.left) <= tol and left < ab.left - 1e-4:
                        right = ab.left
                        aligned_end = True
                # Parallel side touching along top/bottom edges (shift whole corridor to preserve width)
                if not aligned_end and min(right, ab.right) - max(left, ab.left) > 1e-4:
                    if abs(top - ab.bottom) <= tol and bottom > ab.bottom + 1e-4:
                        dy = ab.bottom - top
                        top += dy
                        bottom += dy
                    elif abs(bottom - ab.top) <= tol and top < ab.top - 1e-4:
                        dy = ab.top - bottom
                        top += dy
                        bottom += dy
            else:
                aligned_end = False
                # End-to-end touching along vertical axis (top/bottom edges)
                if min(right, ab.right) - max(left, ab.left) > 1e-4:
                    if abs(top - ab.bottom) <= tol and bottom > ab.bottom + 1e-4:
                        top = ab.bottom
                        aligned_end = True
                    if abs(bottom - ab.top) <= tol and top < ab.top - 1e-4:
                        bottom = ab.top
                        aligned_end = True
                # Parallel side touching along left/right edges (shift whole corridor to preserve width)
                if not aligned_end and min(bottom, ab.bottom) - max(top, ab.top) > 1e-4:
                    if abs(left - ab.right) <= tol and right > ab.right + 1e-4:
                        dx = ab.right - left
                        left += dx
                        right += dx
                    elif abs(right - ab.left) <= tol and left < ab.left - 1e-4:
                        dx = ab.left - right
                        left += dx
                        right += dx

        w = right - left
        h = bottom - top
        if w <= 1e-6 or h <= 1e-6:
            return bounds
        return Rectangle(left, top, w, h)

    @staticmethod
    def _find_adjacent_walkable_areas(
        building: Building, bounds: Rectangle, eps: float = 1e-4
    ) -> list[WalkableArea]:
        """Return existing walkable areas that share a touching boundary segment with `bounds`."""
        adjacent: list[WalkableArea] = []
        for area in building.walkable_areas:
            ab = area.bounds
            # Vertical shared boundary (left/right touching with positive Y overlap)
            if math.isclose(bounds.left, ab.right, abs_tol=eps) or math.isclose(
                bounds.right, ab.left, abs_tol=eps
            ):
                if min(bounds.bottom, ab.bottom) - max(bounds.top, ab.top) > eps:
                    adjacent.append(area)
                    continue
            # Horizontal shared boundary (top/bottom touching with positive X overlap)
            if math.isclose(bounds.top, ab.bottom, abs_tol=eps) or math.isclose(
                bounds.bottom, ab.top, abs_tol=eps
            ):
                if min(bounds.right, ab.right) - max(bounds.left, ab.left) > eps:
                    adjacent.append(area)
        return adjacent

    def add_corridor(
        self,
        building: Building,
        bounds: Rectangle,
        is_horizontal: Optional[bool] = None,
    ) -> Optional[WalkableArea]:
        """Create and validate a new WalkableArea (corridor) in the canonical Building."""
        bounds = self._align_corridor_to_adjacent_edges(
            building,
            bounds,
            is_horizontal=is_horizontal,
            tol=self.corridor_edge_tolerance_m,
        )
        if is_horizontal is True:
            length, width = bounds.width, bounds.height
        elif is_horizontal is False:
            length, width = bounds.height, bounds.width
        else:
            length = max(bounds.width, bounds.height)
            width = min(bounds.width, bounds.height)
        if length < self.MIN_CORRIDOR_LENGTH_M or width < self.MIN_CORRIDOR_WIDTH_M:
            self.set_status(
                f"Corridor rejected: min length {self.MIN_CORRIDOR_LENGTH_M:.1f}m, width {self.MIN_CORRIDOR_WIDTH_M:.1f}m",
                is_error=True,
            )
            return None

        corr_id = self._next_unique_id(building, "corridor")
        adjacent = self._find_adjacent_walkable_areas(building, bounds)
        corr = WalkableArea(
            id=corr_id,
            bounds=bounds,
            connected_area_ids=[a.id for a in adjacent],
            area_type="corridor",
        )
        building.walkable_areas.append(corr)
        for area in adjacent:
            area.connected_area_ids.append(corr_id)

        err = self._validate_building_state(building)
        if err is not None:
            building.walkable_areas.pop()
            for area in adjacent:
                if corr_id in area.connected_area_ids:
                    area.connected_area_ids.remove(corr_id)
            self.set_status(f"Corridor rejected: {err}", is_error=True)
            return None

        self.has_unsaved_changes = True
        self._sync_auto_walls(building)
        self.selected_entity = SelectedEntity("walkable_area", corr.id, subkind="corridor", bounds=corr.bounds)
        self.set_status(f"Added {corr.id} ({bounds.width:.1f}x{bounds.height:.1f}m)", is_error=False)
        return corr

    def add_wall(self, building: Building, segment: LineSegment) -> Optional[Wall]:
        """Create and validate a new axis-aligned Wall in the canonical Building."""
        if segment.length < self.MIN_WALL_LENGTH_M:
            self.set_status(f"Wall rejected: min length is {self.MIN_WALL_LENGTH_M:.1f}m", is_error=True)
            return None

        is_horiz = math.isclose(segment.start.y, segment.end.y, abs_tol=1e-6)
        is_vert = math.isclose(segment.start.x, segment.end.x, abs_tol=1e-6)
        if not (is_horiz or is_vert):
            self.set_status("Wall rejected: only horizontal/vertical walls supported", is_error=True)
            return None

        wall_id = self._next_unique_id(building, "wall")
        wall = Wall(
            id=wall_id,
            start=segment.start,
            end=segment.end,
            thickness=self.DEFAULT_WALL_THICKNESS_M,
            wall_type=WallType.INTERIOR,
            alignment=WallAlignment.CENTER,
        )
        building.walls.append(wall)
        err = self._validate_building_state(building)
        if err is not None:
            building.walls.pop()
            self.set_status(f"Wall rejected: {err}", is_error=True)
            return None

        self.has_unsaved_changes = True
        self.selected_entity = SelectedEntity("wall", wall.id, subkind=wall.wall_type.value, segment=wall.segment)
        self.set_status(f"Added {wall.id} ({segment.length:.2f}m)", is_error=False)
        return wall

    def add_obstacle(self, building: Building, bounds: Rectangle) -> Optional[Obstacle]:
        """Create and validate a new Obstacle inside walkable space of the canonical Building."""
        if bounds.width < self.MIN_OBSTACLE_SIZE_M or bounds.height < self.MIN_OBSTACLE_SIZE_M:
            self.set_status(
                f"Obstacle rejected: min size is {self.MIN_OBSTACLE_SIZE_M:.1f}x{self.MIN_OBSTACLE_SIZE_M:.1f}m",
                is_error=True,
            )
            return None

        if building.walkable_areas and not any(area.bounds.contains_rect(bounds) for area in building.walkable_areas):
            self.set_status("Obstacle rejected: must lie inside a walkable area", is_error=True)
            return None

        obs_id = self._next_unique_id(building, "obstacle")
        obs = Obstacle(id=obs_id, bounds=bounds)
        building.obstacles.append(obs)
        err = self._validate_building_state(building)
        if err is not None:
            building.obstacles.pop()
            self.set_status(f"Obstacle rejected: {err}", is_error=True)
            return None

        self.has_unsaved_changes = True
        self.selected_entity = SelectedEntity("obstacle", obs.id, bounds=obs.bounds)
        self.set_status(f"Added {obs.id} ({bounds.width:.1f}x{bounds.height:.1f}m)", is_error=False)
        return obs

    def _update_draw_preview(self, cur_world: Point) -> None:
        """Update live drawing preview rectangle/segment and dimension label."""
        if self._drag_start_world is None:
            return
        p1 = self._drag_start_world
        p2 = self.snap_point(cur_world)

        if self.active_tool in (EditorTool.DRAW_ROOM, EditorTool.DRAW_OBSTACLE):
            rect = self._compute_drawn_rect(p1, p2)
            self._drag_preview_bounds = rect
            self._drag_preview_segment = None
            self._drag_preview_label = f"{rect.width:.1f} x {rect.height:.1f} m" if rect else "0.0 x 0.0 m"
        elif self.active_tool == EditorTool.DRAW_CORRIDOR:
            is_horiz = abs(p2.x - p1.x) >= abs(p2.y - p1.y)
            rect = self._compute_drawn_corridor_rect(p1, p2)
            self._drag_preview_bounds = rect
            self._drag_preview_segment = None
            self._drag_is_horizontal = is_horiz
            if rect:
                orient = "H" if is_horiz else "V"
                self._drag_preview_label = f"{orient}: {rect.width:.1f} x {rect.height:.1f} m"
            else:
                self._drag_preview_label = "0.0 m"
        elif self.active_tool == EditorTool.DRAW_WALL:
            seg = self._compute_drawn_wall_segment(p1, p2)
            self._drag_preview_bounds = None
            self._drag_preview_segment = seg
            self._drag_preview_label = f"W: {seg.length:.2f} m" if seg else "0.00 m"

    # -----------------------------------------------------------------------
    # Phase 4 Drag-and-Drop Composition & Duplication
    # -----------------------------------------------------------------------

    def toggle_palette(self) -> None:
        """Toggle the Phase 4 Composition Palette drawer."""
        self.palette_open = not self.palette_open
        if not self.palette_open and self._drag_mode == "compose":
            self._cancel_drag()

    def select_palette_item(self, item_id: str) -> Optional[PaletteItem]:
        """Select a palette item by ID."""
        item = next((p for p in PALETTE_ITEMS if p.item_id == item_id), None)
        if item is None:
            self.set_status(f"Unknown palette item: {item_id}", is_error=True)
            return None
        self.selected_palette_item = item
        self.set_status(f"Selected palette: {item.label}", is_error=False)
        return item

    def start_palette_drag(
        self,
        item_id: str,
        building: Building,
        world_pt: Optional[Point] = None,
    ) -> bool:
        """Initiate a drag-and-drop placement from a palette item."""
        item = self.select_palette_item(item_id)
        if item is None:
            return False
        try:
            group = group_from_palette_item(item_id, corridor_width_m=self.corridor_width_m)
        except Exception as exc:
            self.set_status(f"Palette error: {exc}", is_error=True)
            return False
        self._cancel_drag()
        self._drag_mode = "compose"
        self._compose_group = group
        center_pt = world_pt if world_pt is not None else Point(building.width / 2.0, building.height / 2.0)
        self.update_compose_preview(building, center_pt)
        return True

    def update_compose_preview(self, building: Building, world_pt: Point) -> None:
        """Update live placement position and valid/invalid preview feedback."""
        if self._compose_group is None:
            return
        snapped = self.snap_point(
            Point(
                world_pt.x - self._compose_group.width / 2.0,
                world_pt.y - self._compose_group.height / 2.0,
            )
        )
        self._compose_top_left = snapped
        preview_group = translate_group(self._compose_group, snapped.x, snapped.y)

        # Check bounds and obvious structural/overlap validity without mutating Building
        eps = 1e-4
        if (
            snapped.x < -eps
            or snapped.y < -eps
            or snapped.x + self._compose_group.width > building.width + eps
            or snapped.y + self._compose_group.height > building.height + eps
        ):
            self._compose_preview_valid = False
            self._compose_preview_reason = "Outside building bounds"
            return

        # For generated layouts when Building already has areas, check staging directly
        if building.walkable_areas and self._compose_group.source_kind == "layout":
            probe = StagedGroup(
                group_id="__probe__",
                group=self._compose_group,
                top_left=snapped,
                original_group=self._compose_group,
            )
            st_err = validate_staged_group(
                building, self.staged_groups, probe, self._validate_building_state
            )
            self._compose_preview_valid = st_err is None
            self._compose_preview_reason = "Pending Connection" if st_err is None else st_err
            return

        # Test against a shallow transactional check via compose_group_into_building on a copy
        test_bld = copy.deepcopy(building)
        ok, msg, _ = compose_group_into_building(
            test_bld,
            self._compose_group,
            snapped,
            self._validate_building_state,
            edge_tol=self.corridor_edge_tolerance_m,
        )
        if ok:
            self._compose_preview_valid = True
            self._compose_preview_reason = ""
            return

        # If disconnected from existing Building areas, allow temporary composition staging
        if building.walkable_areas and self._compose_group.walkable_areas and "disconnected" in msg.lower():
            probe = StagedGroup(
                group_id="__probe__",
                group=self._compose_group,
                top_left=snapped,
                original_group=self._compose_group,
            )
            st_err = validate_staged_group(
                building, self.staged_groups, probe, self._validate_building_state
            )
            self._compose_preview_valid = st_err is None
            self._compose_preview_reason = "Pending Connection" if st_err is None else st_err
            return

        self._compose_preview_valid = False
        self._compose_preview_reason = msg
        _ = preview_group  # kept for clarity

    def rotate_compose_preview(self, building: Building) -> bool:
        """Rotate the active compose group 90 degrees clockwise."""
        if self._drag_mode != "compose" or self._compose_group is None:
            return False
        self._compose_group = rotate_group_cw90(self._compose_group)
        if self._compose_top_left is not None:
            center = Point(
                self._compose_top_left.x + self._compose_group.height / 2.0,
                self._compose_top_left.y + self._compose_group.width / 2.0,
            )
            self.update_compose_preview(building, center)
        self.set_status(f"Rotated {self._compose_group.name} 90 deg", is_error=False)
        return True

    def _stage_group(self, building: Building, group: CompositionGroup, top_left: Point) -> bool:
        """Stage `group` as a Pending Connection StagedGroup with unique IDs."""
        used = all_used_ids(building, self.staged_groups)
        remapped = remap_group_ids_for_staging(group, used)
        idx = 1
        existing_gids = {sg.group_id for sg in self.staged_groups}
        while f"group_{idx}" in existing_gids:
            idx += 1
        gid = f"group_{idx}"
        sg = StagedGroup(
            group_id=gid,
            group=remapped,
            top_left=top_left,
            original_group=copy.deepcopy(remapped),
            status="Pending Connection",
        )
        st_err = validate_staged_group(
            building, self.staged_groups, sg, self._validate_building_state
        )
        self._cancel_drag()
        if st_err is not None:
            self.set_status(f"Staging rejected: {st_err}", is_error=True)
            return False
        self.staged_groups.append(sg)
        self.selected_entity = None
        self.selected_staged_group_id = gid
        self.has_unsaved_changes = True
        self.set_status(f"Staged {remapped.name} ({gid}: Pending Connection)", is_error=False)
        return True

    def commit_compose(self, building: Building) -> bool:
        """Commit the active compose group into Building, or stage it if disconnected."""
        if self._compose_group is None or self._compose_top_left is None:
            return False
        group = self._compose_group
        top_left = self._compose_top_left

        # When Building already has areas, stage additional generated layouts independently
        if building.walkable_areas and group.source_kind == "layout":
            return self._stage_group(building, group, top_left)

        ok, msg, primary = compose_group_into_building(
            building,
            group,
            top_left,
            self._validate_building_state,
            edge_tol=self.corridor_edge_tolerance_m,
        )
        if ok:
            self._cancel_drag()
            self.has_unsaved_changes = True
            self.selected_staged_group_id = None
            if primary is not None:
                p_kind, p_id, p_bounds = primary
                self.selected_entity = SelectedEntity(p_kind, p_id, bounds=p_bounds)
            self.set_status(msg, is_error=False)
            return True

        # Stage disconnected layout / group in temporary composition staging
        if building.walkable_areas and group.walkable_areas and "disconnected" in msg.lower():
            return self._stage_group(building, group, top_left)

        self._cancel_drag()
        self.set_status(msg, is_error=True)
        return False

    def duplicate_selected(self, building: Building, offset: Optional[Point] = None) -> bool:
        """Duplicate the selected component, structural group, or staged group."""
        sg = self.get_selected_staged_group()
        if sg is not None:
            used = all_used_ids(building, self.staged_groups)
            group = remap_group_ids_for_staging(sg.group, used)
            self._cancel_drag()
            self._drag_mode = "compose"
            self._compose_group = group
            center = (
                offset
                if offset is not None
                else Point(sg.top_left.x + group.width / 2.0 + 2.0, sg.top_left.y + group.height / 2.0 + 2.0)
            )
            self.update_compose_preview(building, center)
            self.set_status(f"Duplicating {sg.group_id}: drag to place", is_error=False)
            return True

        if self.selected_entity is None:
            self.set_status("Select a component to duplicate", is_error=True)
            return False
        sel = self.selected_entity
        group = extract_structural_group(building, sel.kind, sel.id)
        if group is None:
            self.set_status(f"Cannot duplicate {sel.kind}", is_error=True)
            return False

        self._cancel_drag()
        self._drag_mode = "compose"
        self._compose_group = group
        if offset is not None:
            center = offset
        elif sel.bounds is not None:
            center = Point(
                sel.bounds.x + sel.bounds.width / 2.0 + 1.0,
                sel.bounds.y + sel.bounds.height / 2.0 + 1.0,
            )
        else:
            center = Point(building.width / 2.0, building.height / 2.0)
        self.update_compose_preview(building, center)
        self.set_status(f"Duplicating {group.name}: drag to place", is_error=False)
        return True

    # -----------------------------------------------------------------------
    # Event Handling
    # -----------------------------------------------------------------------

    def _trigger_button(self, action_id: str, building: Building, viewport: Viewport) -> None:
        """Execute a toolbar or properties-panel button action."""
        if action_id == "load_menu":
            self.load_menu_open = not self.load_menu_open
            if self.load_menu_open:
                self._rebuild_load_menu_buttons()
        elif action_id == "save_layout":
            self.save_layout(building)
        elif action_id == "palette":
            self.toggle_palette()
        elif action_id == "select":
            self.set_tool(EditorTool.SELECT)
        elif action_id == "move":
            self.set_tool(EditorTool.MOVE)
        elif action_id == "draw_room":
            self.set_tool(EditorTool.DRAW_ROOM)
        elif action_id == "draw_corridor":
            self.set_tool(EditorTool.DRAW_CORRIDOR)
        elif action_id == "draw_wall":
            self.set_tool(EditorTool.DRAW_WALL)
        elif action_id == "draw_obstacle":
            self.set_tool(EditorTool.DRAW_OBSTACLE)
        elif action_id == "draw_exit":
            self.set_tool(EditorTool.DRAW_EXIT)
        elif action_id == "draw_doorway":
            self.set_tool(EditorTool.DRAW_DOORWAY)
        elif action_id == "connect":
            self.set_tool(EditorTool.CONNECT)
        elif action_id == "pan":
            self.set_tool(EditorTool.PAN)
        elif action_id == "zoom_in":
            self.zoom_in(viewport)
        elif action_id == "zoom_out":
            self.zoom_out(viewport)
        elif action_id == "fit":
            self.fit_to_canvas(viewport)
        elif action_id == "grid":
            self.toggle_grid()
        elif action_id == "snap":
            self.toggle_snap()
        elif action_id == "auto_walls":
            self.toggle_auto_walls(building)
        elif action_id == "rotate":
            if self.active_tool in (EditorTool.DRAW_EXIT, EditorTool.DRAW_DOORWAY) and self.is_in_canvas(event.pos):
                cur = self.snap_point(viewport.screen_to_world_point(event.pos))
                if self.active_tool == EditorTool.DRAW_EXIT:
                    ep = plan_exit_placement(building, cur, width=self.portal_width_m, adaptive=True)
                    self._portal_preview_segment = ep.segment
                    self._portal_preview_valid = ep.is_valid
                    self._portal_preview_label = ep.reason
                else:
                    dp = plan_doorway_placement(building, cur, width=min(1.5, self.portal_width_m), adaptive=True)
                    self._portal_preview_segment = dp.segment
                    self._portal_preview_valid = dp.is_valid
                    self._portal_preview_label = dp.reason
                return True

            if self._drag_mode == "move_portal" and self.selected_entity is not None:
                cur = self.snap_point(viewport.screen_to_world_point(event.pos))
                sel = self.selected_entity
                if sel.kind == "exit":
                    ex = building.get_exit(sel.id)
                    if ex is not None:
                        ep = plan_exit_placement(building, cur, width=ex.width, exclude_exit_id=ex.id)
                        self._portal_preview_segment = ep.segment
                        self._portal_preview_valid = ep.is_valid
                        self._portal_preview_label = ep.reason
                elif sel.kind == "doorway":
                    door = building.get_doorway(sel.id)
                    if door is not None:
                        dp = plan_doorway_placement(
                            building,
                            cur,
                            width=door.width,
                            exclude_doorway_id=door.id,
                            restrict_areas=door.connected_area_ids,
                        )
                        self._portal_preview_segment = dp.segment
                        self._portal_preview_valid = dp.is_valid
                        self._portal_preview_label = dp.reason
                return True

            if self.active_tool == EditorTool.CONNECT and self._connect_source is not None and self.is_in_canvas(event.pos):
                cur = viewport.screen_to_world_point(event.pos)
                hover = find_connect_endpoint_at(building, self.staged_groups, cur)
                self._connect_hover = hover
                if hover is not None:
                    self._connect_plan = plan_connection(
                        building,
                        self.staged_groups,
                        self._connect_source,
                        hover,
                        corridor_width_m=self.corridor_width_m,
                    )
                else:
                    self._connect_plan = None
                return True

            if self._drag_mode == "compose":
                self.rotate_compose_preview(building)
            else:
                self.rotate_selected(building)
        elif action_id == "clear_sel":
            self.clear_selection()
        elif action_id == "duplicate":
            self.duplicate_selected(building)
        elif action_id == "delete":
            self.delete_selected(building)
        elif action_id == "corr_w_dec":
            self.set_corridor_width(self.corridor_width_m - 0.5)
        elif action_id == "corr_w_inc":
            self.set_corridor_width(self.corridor_width_m + 0.5)
        elif action_id == "uniform_scale":
            self.toggle_uniform_scale()
        elif action_id == "scale_down":
            self.scale_selected(building, scale_pct=90.0)
        elif action_id == "scale_up":
            self.scale_selected(building, scale_pct=110.0)
        elif action_id == "width_dec":
            if self.selected_entity and self.selected_entity.kind == "exit":
                ex = building.get_exit(self.selected_entity.id)
                if ex is not None:
                    self.resize_exit(building, ex.id, ex.width - 0.5)
                return
            if self.selected_entity and self.selected_entity.kind == "doorway":
                door = building.get_doorway(self.selected_entity.id)
                if door is not None:
                    self.resize_doorway(building, door.id, door.width - 0.5)
                return
            sg = self.get_selected_staged_group()
            if sg is not None:
                self.scale_selected(building, target_width=max(1.0, sg.group.width - 1.0))
            elif self.selected_entity and self.selected_entity.bounds is not None:
                self.scale_selected(building, target_width=max(0.3, self.selected_entity.bounds.width - 1.0))
            else:
                self.scale_selected(building, target_width=max(2.0, building.width - 1.0))
        elif action_id == "width_inc":
            if self.selected_entity and self.selected_entity.kind == "exit":
                ex = building.get_exit(self.selected_entity.id)
                if ex is not None:
                    self.resize_exit(building, ex.id, ex.width + 0.5)
                return
            if self.selected_entity and self.selected_entity.kind == "doorway":
                door = building.get_doorway(self.selected_entity.id)
                if door is not None:
                    self.resize_doorway(building, door.id, door.width + 0.5)
                return
            sg = self.get_selected_staged_group()
            if sg is not None:
                self.scale_selected(building, target_width=sg.group.width + 1.0)
            elif self.selected_entity and self.selected_entity.bounds is not None:
                self.scale_selected(building, target_width=self.selected_entity.bounds.width + 1.0)
            else:
                self.scale_selected(building, target_width=building.width + 1.0)
        elif action_id == "height_dec":
            sg = self.get_selected_staged_group()
            if sg is not None:
                self.scale_selected(building, target_height=max(1.0, sg.group.height - 1.0))
            elif self.selected_entity and self.selected_entity.bounds is not None:
                self.scale_selected(building, target_height=max(0.3, self.selected_entity.bounds.height - 1.0))
            else:
                self.scale_selected(building, target_height=max(2.0, building.height - 1.0))
        elif action_id == "height_inc":
            sg = self.get_selected_staged_group()
            if sg is not None:
                self.scale_selected(building, target_height=sg.group.height + 1.0)
            elif self.selected_entity and self.selected_entity.bounds is not None:
                self.scale_selected(building, target_height=self.selected_entity.bounds.height + 1.0)
            else:
                self.scale_selected(building, target_height=building.height + 1.0)
        elif action_id == "reset_scale":
            self.reset_selected_scale(building)
        elif action_id == "toggle_exit":
            if self.selected_entity and self.selected_entity.kind == "exit":
                self.toggle_exit_open(building, self.selected_entity.id)
        elif action_id == "sim_mode" and self._on_switch_to_simulation is not None:
            self._on_switch_to_simulation()

    def is_in_canvas(self, pos: tuple[int, int]) -> bool:
        """Return True if screen position `pos` lies inside the central canvas area."""
        return bool(self.canvas_rect.collidepoint(pos))

    def handle_event(
        self, event: pygame.event.Event, building: Building, viewport: Viewport
    ) -> bool:
        """Process an event in Editor Mode. Returns True if handled by editor UI."""
        if event.type == pygame.KEYDOWN:
            mods = getattr(event, "mod", 0)
            is_cmd_or_ctrl = bool(mods & (pygame.KMOD_CTRL | pygame.KMOD_META))
            if is_cmd_or_ctrl and event.key == pygame.K_s:
                if mods & pygame.KMOD_SHIFT:
                    self.save_layout_as(building)
                else:
                    self.save_layout(building)
                return True
            if is_cmd_or_ctrl and event.key == pygame.K_o:
                self.load_menu_open = not self.load_menu_open
                if self.load_menu_open:
                    self._rebuild_load_menu_buttons()
                return True
            if event.key == pygame.K_l:
                self.load_menu_open = not self.load_menu_open
                if self.load_menu_open:
                    self._rebuild_load_menu_buttons()
                return True
            if event.key == pygame.K_p:
                self.toggle_palette()
                return True
            if event.key == pygame.K_d:
                self.duplicate_selected(building)
                return True
            if event.key == pygame.K_u:
                self.toggle_uniform_scale()
                return True
            if event.key in (pygame.K_DELETE, pygame.K_BACKSPACE):
                self.delete_selected(building)
                return True
            if event.key == pygame.K_v:
                self.set_tool(EditorTool.SELECT)
                return True
            if event.key == pygame.K_m:
                self.set_tool(EditorTool.MOVE)
                return True
            if event.key == pygame.K_1:
                self.set_tool(EditorTool.DRAW_ROOM)
                return True
            if event.key == pygame.K_2:
                self.set_tool(EditorTool.DRAW_CORRIDOR)
                return True
            if event.key == pygame.K_3:
                self.set_tool(EditorTool.DRAW_WALL)
                return True
            if event.key == pygame.K_4:
                self.set_tool(EditorTool.DRAW_OBSTACLE)
                return True
            if event.key == pygame.K_5:
                self.set_tool(EditorTool.DRAW_EXIT)
                return True
            if event.key == pygame.K_6:
                self.set_tool(EditorTool.DRAW_DOORWAY)
                return True
            if event.key == pygame.K_o:
                if self.selected_entity and self.selected_entity.kind == "exit":
                    self.toggle_exit_open(building, self.selected_entity.id)
                return True
            if event.key == pygame.K_a:
                self.toggle_auto_walls(building)
                return True
            if event.key == pygame.K_c:
                self.set_tool(EditorTool.CONNECT)
                return True
            if event.key == pygame.K_h:
                self.set_tool(EditorTool.PAN)
                return True
            if event.key == pygame.K_r:
                if self._drag_mode == "compose":
                    self.rotate_compose_preview(building)
                else:
                    self.rotate_selected(building)
                return True
            if event.key == pygame.K_LEFTBRACKET:
                self.set_corridor_width(self.corridor_width_m - 0.5)
                return True
            if event.key == pygame.K_RIGHTBRACKET:
                self.set_corridor_width(self.corridor_width_m + 0.5)
                return True
            if event.key == pygame.K_g:
                if mods & pygame.KMOD_SHIFT:
                    self.toggle_snap()
                else:
                    self.toggle_grid()
                return True
            if event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                self.zoom_in(viewport)
                return True
            if event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                self.zoom_out(viewport)
                return True
            if event.key in (pygame.K_f, pygame.K_0):
                self.fit_to_canvas(viewport)
                return True
            if event.key == pygame.K_ESCAPE:
                if self.load_menu_open:
                    self.load_menu_open = False
                elif self._connect_source is not None:
                    self._connect_source = None
                    self._connect_hover = None
                    self._connect_plan = None
                    self.set_status("Connection cancelled", is_error=False)
                elif self._drag_mode is not None:
                    self._cancel_drag()
                    self.set_status("Operation cancelled", is_error=False)
                elif self.palette_open:
                    self.palette_open = False
                else:
                    self.clear_selection()
                    self.set_tool(EditorTool.SELECT)
                return True
            return False

        if event.type == pygame.MOUSEMOTION:
            self._mouse_screen_pos = event.pos
            if self.is_in_canvas(event.pos):
                raw_world = viewport.screen_to_world_point(event.pos)
                self._mouse_world_pos = self.snap_point(raw_world)
            else:
                self._mouse_world_pos = None

            if self._is_panning and self._last_pan_pos is not None:
                dx = event.pos[0] - self._last_pan_pos[0]
                dy = event.pos[1] - self._last_pan_pos[1]
                viewport.pan_by(dx, dy)
                self._last_pan_pos = event.pos
                return True

            if self.active_tool in (EditorTool.DRAW_EXIT, EditorTool.DRAW_DOORWAY) and self.is_in_canvas(event.pos):
                cur = self.snap_point(viewport.screen_to_world_point(event.pos))
                if self.active_tool == EditorTool.DRAW_EXIT:
                    ep = plan_exit_placement(building, cur, width=self.portal_width_m, adaptive=True)
                    self._portal_preview_segment = ep.segment
                    self._portal_preview_valid = ep.is_valid
                    self._portal_preview_label = ep.reason
                else:
                    dp = plan_doorway_placement(building, cur, width=min(1.5, self.portal_width_m), adaptive=True)
                    self._portal_preview_segment = dp.segment
                    self._portal_preview_valid = dp.is_valid
                    self._portal_preview_label = dp.reason
                return True

            if self._drag_mode == "move_portal" and self.selected_entity is not None:
                cur = self.snap_point(viewport.screen_to_world_point(event.pos))
                sel = self.selected_entity
                if sel.kind == "exit":
                    ex = building.get_exit(sel.id)
                    if ex is not None:
                        ep = plan_exit_placement(building, cur, width=ex.width, exclude_exit_id=ex.id)
                        self._portal_preview_segment = ep.segment
                        self._portal_preview_valid = ep.is_valid
                        self._portal_preview_label = ep.reason
                elif sel.kind == "doorway":
                    door = building.get_doorway(sel.id)
                    if door is not None:
                        dp = plan_doorway_placement(
                            building,
                            cur,
                            width=door.width,
                            exclude_doorway_id=door.id,
                            restrict_areas=door.connected_area_ids,
                        )
                        self._portal_preview_segment = dp.segment
                        self._portal_preview_valid = dp.is_valid
                        self._portal_preview_label = dp.reason
                return True

            if self.active_tool == EditorTool.CONNECT and self._connect_source is not None and self.is_in_canvas(event.pos):
                cur = viewport.screen_to_world_point(event.pos)
                hover = find_connect_endpoint_at(building, self.staged_groups, cur)
                self._connect_hover = hover
                if hover is not None:
                    self._connect_plan = plan_connection(
                        building,
                        self.staged_groups,
                        self._connect_source,
                        hover,
                        corridor_width_m=self.corridor_width_m,
                    )
                else:
                    self._connect_plan = None
                return True

            if self._drag_mode == "compose":
                cur = viewport.screen_to_world_point(event.pos)
                self.update_compose_preview(building, cur)
                return True

            if self._drag_mode == "draw":
                cur = viewport.screen_to_world_point(event.pos)
                self._update_draw_preview(cur)
                return True

            if self._drag_mode in ("move", "move_group") and self._drag_start_world is not None and self._drag_orig_bounds is not None:
                cur = viewport.screen_to_world_point(event.pos)
                dx = cur.x - self._drag_start_world.x
                dy = cur.y - self._drag_start_world.y
                new_origin = self.snap_point(Point(self._drag_orig_bounds.x + dx, self._drag_orig_bounds.y + dy))
                self._drag_preview_bounds = Rectangle(
                    new_origin.x, new_origin.y, self._drag_orig_bounds.width, self._drag_orig_bounds.height
                )
                return True

            if self._drag_mode in ("resize", "resize_group") and self._drag_handle is not None and self._drag_orig_bounds is not None:
                cur = viewport.screen_to_world_point(event.pos)
                if self._drag_mode == "resize_group":
                    preview = self._compute_resized_rect(
                        self._drag_orig_bounds, self._drag_handle, cur, 1.0, 1.0, uniform=self.uniform_scale
                    )
                else:
                    min_w, min_h = self.MIN_OBSTACLE_SIZE_M, self.MIN_OBSTACLE_SIZE_M
                    if self.selected_entity:
                        if self.selected_entity.kind == "spawn_region":
                            min_w, min_h = 0.5, 0.5
                        elif self.selected_entity.kind == "walkable_area":
                            if self.selected_entity.subkind == "corridor":
                                min_w, min_h = self.MIN_CORRIDOR_WIDTH_M, self.MIN_CORRIDOR_WIDTH_M
                            else:
                                min_w, min_h = self.MIN_ROOM_SIZE_M, self.MIN_ROOM_SIZE_M
                        elif self.selected_entity.kind == "wall":
                            min_w, min_h = 0.2, 0.2
                    preview = self._compute_resized_rect(self._drag_orig_bounds, self._drag_handle, cur, min_w, min_h)
                if preview is not None:
                    self._drag_preview_bounds = preview
                return True

            return False

        if event.type == pygame.MOUSEBUTTONDOWN:
            pos = event.pos

            if self.load_menu_open and event.button == 1:
                for action, _, rect in self._load_buttons:
                    if rect.collidepoint(pos):
                        if action == "cancel_load":
                            self.load_menu_open = False
                        elif action == "save_as":
                            self.save_layout_as(building)
                        elif action == "blank_canvas":
                            self.load_blank_canvas()
                        elif action.startswith("family:"):
                            self.load_generated_family(action.split(":", 1)[1])
                        elif action.startswith("json:"):
                            self.load_json_file(action.split(":", 1)[1])
                        return True

            if self._pending_load_action is not None and event.button == 1:
                save_rect, discard_rect, cancel_rect = self._load_confirmation_button_rects()
                if save_rect.collidepoint(pos):
                    self.save_and_confirm_pending_load(building)
                    return True
                if discard_rect.collidepoint(pos):
                    self.confirm_pending_load()
                    return True
                if cancel_rect.collidepoint(pos):
                    self.cancel_pending_load()
                    return True

            if self._pending_delete_action is not None and event.button == 1:
                confirm_rect, cancel_rect = self._confirmation_button_rects()
                if confirm_rect.collidepoint(pos):
                    self.confirm_pending_delete()
                    return True
                if cancel_rect.collidepoint(pos):
                    self.cancel_pending_delete()
                    return True

            if self.palette_open and event.button == 1 and self.palette_rect.collidepoint(pos):
                for item, rect in self._palette_buttons:
                    if rect.collidepoint(pos):
                        self.start_palette_drag(item.item_id, building, viewport.screen_to_world_point(pos))
                        break
                return True

            if self.toolbar_rect.collidepoint(pos):
                if event.button == 1:
                    for btn in self._buttons:
                        if btn.rect.collidepoint(pos) and not btn.is_disabled:
                            self._trigger_button(btn.action_id, building, viewport)
                            break
                return True

            if self.props_rect.collidepoint(pos):
                if event.button == 1:
                    for btn in self._prop_buttons:
                        if btn.rect.collidepoint(pos) and not btn.is_disabled:
                            self._trigger_button(btn.action_id, building, viewport)
                            break
                return True

            if not self.is_in_canvas(pos):
                return True

            if event.button in (2, 3) or (event.button == 1 and self.active_tool == EditorTool.PAN):
                self._is_panning = True
                self._last_pan_pos = pos
                return True

            if event.button == 1:
                world_pt = viewport.screen_to_world_point(pos)

                # Phase 6 Exit / Doorway placement tools
                if self.active_tool == EditorTool.DRAW_EXIT:
                    self.add_exit(building, self.snap_point(world_pt))
                    return True
                if self.active_tool == EditorTool.DRAW_DOORWAY:
                    self.add_doorway(building, self.snap_point(world_pt))
                    return True

                # Phase 5 Connect tool
                if self.active_tool == EditorTool.CONNECT:
                    ep = find_connect_endpoint_at(building, self.staged_groups, world_pt)
                    if self._connect_source is None:
                        if ep is None:
                            self.set_status("Click a room, corridor, or staged layout to start connection", is_error=True)
                        else:
                            self._connect_source = ep
                            self._connect_hover = None
                            self._connect_plan = None
                            self.set_status(f"Connect source: {ep.label} — click target", is_error=False)
                    else:
                        if ep is None:
                            self.set_status("Connection cancelled: no target selected", is_error=True)
                            self._connect_source = None
                            self._connect_hover = None
                            self._connect_plan = None
                        else:
                            self.connect_components(building, self._connect_source, ep)
                    return True

                # Phase 3 drawing tools
                if self.active_tool in (
                    EditorTool.DRAW_ROOM,
                    EditorTool.DRAW_CORRIDOR,
                    EditorTool.DRAW_WALL,
                    EditorTool.DRAW_OBSTACLE,
                ):
                    self._drag_mode = "draw"
                    self._drag_start_world = self.snap_point(world_pt)
                    self._drag_preview_bounds = None
                    self._drag_preview_segment = None
                    self._drag_preview_label = ""
                    return True

                # Resize handles on selected staged group
                sel_sg = self.get_selected_staged_group()
                if sel_sg is not None:
                    handles = self._get_resize_handles(sel_sg.bounds, viewport)
                    for h_name, h_rect in handles.items():
                        if h_rect.inflate(4, 4).collidepoint(pos):
                            self._drag_mode = "resize_group"
                            self._drag_handle = h_name
                            self._drag_orig_bounds = sel_sg.bounds
                            self._drag_preview_bounds = sel_sg.bounds
                            return True

                # Resize handles on selected resizable component (obstacle, spawn_region, room, corridor, wall)
                if self.selected_entity is not None and self.selected_entity.is_resizable:
                    sel_bounds = self.selected_entity.bounds
                    if sel_bounds is None and self.selected_entity.kind == "wall":
                        w_obj = building.get_wall(self.selected_entity.id)
                        sel_bounds = w_obj.footprint if w_obj is not None else None
                    if sel_bounds is not None:
                        handles = self._get_resize_handles(sel_bounds, viewport)
                        for h_name, h_rect in handles.items():
                            if h_rect.inflate(6, 6).collidepoint(pos):
                                self._drag_mode = "resize"
                                self._drag_handle = h_name
                                self._drag_orig_bounds = sel_bounds
                                self._drag_preview_bounds = sel_bounds
                                return True

                if self.active_tool == EditorTool.MOVE:
                    hit_sg = next((sg for sg in reversed(self.staged_groups) if sg.bounds.contains_point(world_pt)), None)
                    if hit_sg is not None:
                        self.selected_staged_group_id = hit_sg.group_id
                        self.selected_entity = None
                        self._drag_mode = "move_group"
                        self._drag_start_world = world_pt
                        self._drag_orig_bounds = hit_sg.bounds
                        self._drag_preview_bounds = hit_sg.bounds
                        return True
                    if (
                        self.selected_entity is not None
                        and self.selected_entity.bounds is not None
                        and self.selected_entity.bounds.contains_point(world_pt)
                    ):
                        if not self.selected_entity.is_manipulable:
                            self.set_status(
                                f"Cannot move {self.selected_entity.kind}: structural component locked",
                                is_error=True,
                            )
                            return True
                        self._drag_mode = "move"
                        self._drag_start_world = world_pt
                        self._drag_orig_bounds = self.selected_entity.bounds
                        self._drag_preview_bounds = self.selected_entity.bounds
                        return True

                    sel = self.select_at_world_point(building, world_pt, viewport, screen_pos=pos)
                    if sel is not None and sel.is_manipulable and sel.bounds is not None:
                        self._drag_mode = "move"
                        self._drag_start_world = world_pt
                        self._drag_orig_bounds = sel.bounds
                        self._drag_preview_bounds = sel.bounds
                    elif sel is not None and sel.kind in ("exit", "doorway"):
                        self._drag_mode = "move_portal"
                        self._drag_start_world = world_pt
                        self._portal_preview_segment = sel.segment
                        self._portal_preview_valid = True
                        self._portal_preview_label = f"Move {sel.id}"
                    elif sel is not None and not sel.is_manipulable:
                        self.set_status(
                            f"Selected {sel.id} ({sel.kind}) — structural component locked",
                            is_error=False,
                        )
                    return True

                if self.active_tool == EditorTool.SELECT:
                    hit_sg = next((sg for sg in reversed(self.staged_groups) if sg.bounds.contains_point(world_pt)), None)
                    sel = self.select_at_world_point(building, world_pt, viewport, screen_pos=pos)
                    if sel is not None:
                        self.selected_staged_group_id = None
                        self.set_status(f"Selected {sel.id} ({sel.kind})", is_error=False)
                    elif hit_sg is not None:
                        self.selected_staged_group_id = hit_sg.group_id
                        self.selected_entity = None
                        self.set_status(f"Selected {hit_sg.group_id} ({hit_sg.status})", is_error=False)
                    else:
                        self.selected_staged_group_id = None
                        self.set_status("Selection cleared", is_error=False)
                    return True

            return True

        if event.type == pygame.MOUSEBUTTONUP:
            if event.button in (1, 2, 3) and self._is_panning:
                self._is_panning = False
                self._last_pan_pos = None
                return True

            if event.button == 1 and self._drag_mode is not None:
                mode = self._drag_mode
                if mode == "move_portal":
                    sel = self.selected_entity
                    self._cancel_drag()
                    if sel is not None and hasattr(event, "pos"):
                        target_pt = self.snap_point(viewport.screen_to_world_point(event.pos))
                        if sel.kind == "exit":
                            self.move_exit(building, sel.id, target_pt)
                        elif sel.kind == "doorway":
                            self.move_doorway(building, sel.id, target_pt)
                    return True
                if mode == "compose":
                    if self.is_in_canvas(event.pos) and not (self.palette_open and self.palette_rect.collidepoint(event.pos)):
                        self.update_compose_preview(building, viewport.screen_to_world_point(event.pos))
                        self.commit_compose(building)
                    else:
                        self._cancel_drag()
                        self.set_status("Placement cancelled", is_error=False)
                    return True
                if mode == "draw" and hasattr(event, "pos"):
                    self._update_draw_preview(viewport.screen_to_world_point(event.pos))
                preview_rect = self._drag_preview_bounds
                preview_seg = self._drag_preview_segment
                drag_is_horiz = self._drag_is_horizontal
                sel = self.selected_entity
                tool = self.active_tool
                self._cancel_drag()

                if mode == "draw":
                    if tool == EditorTool.DRAW_ROOM:
                        if preview_rect is None:
                            self.set_status("Room rejected: zero-size geometry", is_error=True)
                        else:
                            self.add_room(building, preview_rect)
                    elif tool == EditorTool.DRAW_CORRIDOR:
                        if preview_rect is None:
                            self.set_status("Corridor rejected: zero-length geometry", is_error=True)
                        else:
                            self.add_corridor(building, preview_rect, is_horizontal=drag_is_horiz)
                    elif tool == EditorTool.DRAW_WALL:
                        if preview_seg is None:
                            self.set_status("Wall rejected: zero-length wall", is_error=True)
                        else:
                            self.add_wall(building, preview_seg)
                    elif tool == EditorTool.DRAW_OBSTACLE:
                        if preview_rect is None:
                            self.set_status("Obstacle rejected: zero-size geometry", is_error=True)
                        else:
                            self.add_obstacle(building, preview_rect)
                    return True

                if preview_rect is not None and mode in ("move_group", "resize_group"):
                    sg = self.get_selected_staged_group()
                    if sg is not None:
                        if mode == "move_group":
                            self.move_staged_group(
                                building,
                                sg.group_id,
                                preview_rect.x - sg.top_left.x,
                                preview_rect.y - sg.top_left.y,
                            )
                        else:
                            old_pos = sg.top_left
                            sg.top_left = Point(preview_rect.x, preview_rect.y)
                            sx = preview_rect.width / max(1e-6, sg.group.width)
                            sy = preview_rect.height / max(1e-6, sg.group.height)
                            if not self.scale_staged_group(building, sg.group_id, sx, sy, uniform=self.uniform_scale):
                                sg.top_left = old_pos
                    return True

                if preview_rect is not None and sel is not None:
                    if mode == "move":
                        self._apply_validated_bounds(building, sel, preview_rect, "move")
                    elif mode == "resize":
                        if sel.is_manipulable:
                            self.resize_selected(building, preview_rect)
                        else:
                            self.resize_component(building, sel, preview_rect)
                return True
            return False

        if event.type == pygame.MOUSEWHEEL:
            if event.y == 0:
                return False
            cursor_pos = pygame.mouse.get_pos()
            if not self.is_in_canvas(cursor_pos):
                return True
            factor = 1.15 ** float(event.y)
            viewport.zoom_at(factor, cursor_pos)
            return True

        return False

    # -----------------------------------------------------------------------
    # Rendering
    # -----------------------------------------------------------------------

    def _confirmation_button_rects(self) -> tuple[pygame.Rect, pygame.Rect]:
        cx = self.canvas_rect.centerx
        cy = self.TOP_BAR_HEIGHT + 24
        return (
            pygame.Rect(cx - 110, cy + 28, 100, 26),
            pygame.Rect(cx + 10, cy + 28, 100, 26),
        )

    def _load_confirmation_button_rects(self) -> tuple[pygame.Rect, pygame.Rect, pygame.Rect]:
        cx = self.canvas_rect.centerx
        cy = self.TOP_BAR_HEIGHT + 24
        return (
            pygame.Rect(cx - 160, cy + 28, 96, 26),
            pygame.Rect(cx - 48, cy + 28, 96, 26),
            pygame.Rect(cx + 64, cy + 28, 96, 26),
        )

    def render(
        self,
        surface: pygame.Surface,
        building: Building,
        viewport: Viewport,
        renderer: EnvironmentRenderer,
        show_debug: bool = False,
    ) -> None:
        """Render Editor Mode workspace: clipped canvas, grid, selection, preview, toolbar, properties, status."""
        surface.fill(self.COLOR_PANEL_BG)

        # 1. Render layout inside clipped central canvas
        canvas = self.canvas_rect
        surface.set_clip(canvas)
        renderer._draw_walkable_areas(surface, building, viewport, show_debug=show_debug)
        if self.grid_visible:
            self._draw_grid(surface, viewport, canvas)
        renderer._draw_spawn_regions(surface, building, viewport, show_debug=show_debug)
        renderer._draw_doorways(surface, building, viewport, show_debug=show_debug)
        renderer._draw_exits(surface, building, viewport)
        renderer._draw_walls(surface, building, viewport)
        renderer._draw_obstacles(surface, building, viewport, show_debug=show_debug)
        self._draw_staged_groups(surface, viewport, renderer, show_debug=show_debug)
        if show_debug:
            renderer._draw_debug_overlays(surface, building, viewport)

        if self.selected_entity is not None:
            self._draw_selection(surface, viewport, self.selected_entity)

        # Live preview (move / resize / draw)
        if self._drag_preview_bounds is not None:
            sx, sy, sw, sh = viewport.world_to_screen_rect(self._drag_preview_bounds)
            prect = pygame.Rect(int(sx), int(sy), max(4, int(sw)), max(4, int(sh)))
            pygame.draw.rect(surface, self.COLOR_PREVIEW_VALID, prect, width=2)
            if self._drag_preview_label:
                lbl = self.font_small.render(self._drag_preview_label, True, self.COLOR_PREVIEW_VALID)
                surface.blit(lbl, (prect.x + 4, max(canvas.top + 4, prect.y - 16)))
        elif self._drag_preview_segment is not None:
            p1 = viewport.world_to_screen_point(self._drag_preview_segment.start)
            p2 = viewport.world_to_screen_point(self._drag_preview_segment.end)
            pygame.draw.line(surface, self.COLOR_PREVIEW_VALID, p1, p2, width=4)
            if self._drag_preview_label:
                lbl = self.font_small.render(self._drag_preview_label, True, self.COLOR_PREVIEW_VALID)
                surface.blit(lbl, (int((p1[0] + p2[0]) / 2.0) + 6, int((p1[1] + p2[1]) / 2.0) - 14))

        if self._drag_mode == "compose" and self._compose_group is not None and self._compose_top_left is not None:
            self._draw_compose_preview(surface, viewport, canvas)
        if self.active_tool == EditorTool.CONNECT:
            self._draw_connect_overlay(surface, building, viewport, canvas)
        if self._portal_preview_segment is not None:
            p_col = self.COLOR_OK if self._portal_preview_valid else self.COLOR_PREVIEW_INVALID
            p1 = viewport.world_to_screen_point(self._portal_preview_segment.start)
            p2 = viewport.world_to_screen_point(self._portal_preview_segment.end)
            pygame.draw.line(surface, p_col, p1, p2, width=6)
            if self._portal_preview_label:
                tag = "VALID" if self._portal_preview_valid else "INVALID"
                lbl = self.font_small.render(f"[{tag}] {self._portal_preview_label}", True, p_col)
                surface.blit(lbl, (int((p1[0] + p2[0]) / 2.0) - lbl.get_width() // 2, max(canvas.top + 4, int((p1[1] + p2[1]) / 2.0) - 18)))

        if self.snap_to_grid and self._mouse_world_pos is not None and self._mouse_screen_pos is not None:
            if canvas.collidepoint(self._mouse_screen_pos):
                sx, sy = viewport.world_to_screen_point(self._mouse_world_pos)
                pygame.draw.circle(surface, self.COLOR_SNAP_MARKER, (int(round(sx)), int(round(sy))), 4, width=1)

        if self.palette_open:
            self._draw_palette(surface)
        if self.load_menu_open:
            self._draw_load_menu(surface)
        if self._pending_load_action is not None or self._pending_delete_action is not None:
            self._draw_confirmation_banner(surface)

        surface.set_clip(None)

        # 2. Draw Editor Chrome
        self._draw_top_bar(surface, building)
        self._draw_toolbar(surface)
        self._draw_properties_panel(surface, building)
        self._draw_status_bar(surface, viewport)

    def _draw_grid(self, surface: pygame.Surface, viewport: Viewport, canvas: pygame.Rect) -> None:
        """Draw adaptive world-space coordinate grid across the canvas."""
        step = self.grid_spacing_m
        while step * viewport.scale < 10.0:
            step *= 5.0

        top_left = viewport.screen_to_world_point((canvas.left, canvas.top))
        bot_right = viewport.screen_to_world_point((canvas.right, canvas.bottom))

        start_x = math.floor(top_left.x / step) * step
        end_x = math.ceil(bot_right.x / step) * step
        start_y = math.floor(top_left.y / step) * step
        end_y = math.ceil(bot_right.y / step) * step

        x = start_x
        while x <= end_x + 1e-6:
            sx = int(round(viewport.world_to_screen_x(x)))
            is_major = abs(round(x / (5.0 * step)) * (5.0 * step) - x) < 1e-4
            color = self.COLOR_GRID_MAJOR if is_major else self.COLOR_GRID_MINOR
            pygame.draw.line(surface, color, (sx, canvas.top), (sx, canvas.bottom), width=1)
            x += step

        y = start_y
        while y <= end_y + 1e-6:
            sy = int(round(viewport.world_to_screen_y(y)))
            is_major = abs(round(y / (5.0 * step)) * (5.0 * step) - y) < 1e-4
            color = self.COLOR_GRID_MAJOR if is_major else self.COLOR_GRID_MINOR
            pygame.draw.line(surface, color, (canvas.left, sy), (canvas.right, sy), width=1)
            y += step

    def _draw_selection(
        self, surface: pygame.Surface, viewport: Viewport, sel: SelectedEntity
    ) -> None:
        """Draw highlight and 8 resize handles (when resizable) around selected component."""
        if sel.bounds is not None:
            sx, sy, sw, sh = viewport.world_to_screen_rect(sel.bounds)
            rect = pygame.Rect(int(sx) - 2, int(sy) - 2, max(4, int(sw) + 4), max(4, int(sh) + 4))
            pygame.draw.rect(surface, self.COLOR_SELECTION, rect, width=2)
            if sel.is_resizable:
                for h_rect in self._get_resize_handles(sel.bounds, viewport).values():
                    pygame.draw.rect(surface, self.COLOR_HANDLE, h_rect)
                    pygame.draw.rect(surface, self.COLOR_PANEL_BG, h_rect, width=1)
        elif sel.segment is not None:
            p1 = viewport.world_to_screen_point(sel.segment.start)
            p2 = viewport.world_to_screen_point(sel.segment.end)
            pygame.draw.line(surface, self.COLOR_SELECTION, p1, p2, width=4)
            if sel.is_resizable:
                x1, y1 = min(sel.segment.start.x, sel.segment.end.x), min(sel.segment.start.y, sel.segment.end.y)
                w_box = Rectangle(x1 - 0.1, y1 - 0.1, max(0.2, abs(sel.segment.end.x - sel.segment.start.x) + 0.2), max(0.2, abs(sel.segment.end.y - sel.segment.start.y) + 0.2))
                for h_rect in self._get_resize_handles(w_box, viewport).values():
                    pygame.draw.rect(surface, self.COLOR_HANDLE, h_rect)
                    pygame.draw.rect(surface, self.COLOR_PANEL_BG, h_rect, width=1)

    def _draw_staged_groups(
        self,
        surface: pygame.Surface,
        viewport: Viewport,
        renderer: EnvironmentRenderer,
        show_debug: bool = False,
    ) -> None:
        """Render temporarily staged composition groups with Pending Connection badges and handles."""
        for sg in self.staged_groups:
            wg = sg.world_group
            tmp_bld = Building(
                id=f"render_{sg.group_id}",
                width=max(wg.width + sg.top_left.x + 1.0, 1.0),
                height=max(wg.height + sg.top_left.y + 1.0, 1.0),
                walkable_areas=list(wg.walkable_areas),
                walls=list(wg.walls),
                obstacles=list(wg.obstacles),
                doorways=list(wg.doorways),
                spawn_regions=list(wg.spawn_regions),
            )
            renderer._draw_walkable_areas(surface, tmp_bld, viewport, show_debug=show_debug)
            renderer._draw_spawn_regions(surface, tmp_bld, viewport, show_debug=show_debug)
            renderer._draw_doorways(surface, tmp_bld, viewport, show_debug=show_debug)
            renderer._draw_walls(surface, tmp_bld, viewport)
            renderer._draw_obstacles(surface, tmp_bld, viewport, show_debug=show_debug)

            is_sel = sg.group_id == self.selected_staged_group_id
            border_color = self.COLOR_SELECTION if is_sel else (245, 158, 11)
            sx, sy, sw, sh = viewport.world_to_screen_rect(sg.bounds)
            brect = pygame.Rect(int(sx) - 2, int(sy) - 2, max(4, int(sw) + 4), max(4, int(sh) + 4))
            pygame.draw.rect(surface, border_color, brect, width=2)
            badge = self.font_small.render(f"{sg.group.name} [{sg.status}]", True, border_color)
            surface.blit(badge, (brect.x + 4, max(self.canvas_rect.top + 4, brect.y - 16)))

            if is_sel:
                for h_rect in self._get_resize_handles(sg.bounds, viewport).values():
                    pygame.draw.rect(surface, self.COLOR_HANDLE, h_rect)
                    pygame.draw.rect(surface, self.COLOR_PANEL_BG, h_rect, width=1)

    def _draw_connect_overlay(
        self,
        surface: pygame.Surface,
        building: Building,
        viewport: Viewport,
        canvas: pygame.Rect,
    ) -> None:
        """Render Phase 5 Connect source, valid/invalid target highlights, and live preview."""
        if self._connect_source is None:
            return
        src = self._connect_source
        # Highlight source
        sx, sy, sw, sh = viewport.world_to_screen_rect(src.bounds)
        srect = pygame.Rect(int(sx) - 2, int(sy) - 2, max(4, int(sw) + 4), max(4, int(sh) + 4))
        pygame.draw.rect(surface, self.COLOR_PREVIEW_VALID, srect, width=3)
        slbl = self.font_small.render(f"SRC: {src.label}", True, self.COLOR_PREVIEW_VALID)
        surface.blit(slbl, (srect.x + 4, max(canvas.top + 4, srect.y - 16)))

        # Highlight potential valid vs invalid targets
        for ep in list_all_connect_endpoints(building, self.staged_groups):
            if ep.area_id == src.area_id and ep.staged_group_id == src.staged_group_id:
                continue
            p = plan_connection(building, self.staged_groups, src, ep, corridor_width_m=self.corridor_width_m)
            t_col = self.COLOR_OK if p.is_valid else (120, 55, 55)
            tx, ty, tw, th = viewport.world_to_screen_rect(ep.bounds)
            pygame.draw.rect(
                surface, t_col, pygame.Rect(int(tx), int(ty), max(4, int(tw)), max(4, int(th))), width=1
            )

        # Live preview to hovered target
        if self._connect_hover is not None and self._connect_plan is not None:
            plan = self._connect_plan
            col = self.COLOR_OK if plan.is_valid else self.COLOR_PREVIEW_INVALID
            if plan.bridge_rect is not None:
                bx, by, bw, bh = viewport.world_to_screen_rect(plan.bridge_rect)
                pygame.draw.rect(surface, col, pygame.Rect(int(bx), int(by), max(4, int(bw)), max(4, int(bh))), width=2)
            elif plan.shared_segment is not None:
                p1 = viewport.world_to_screen_point(plan.shared_segment.start)
                p2 = viewport.world_to_screen_point(plan.shared_segment.end)
                pygame.draw.line(surface, col, p1, p2, width=5)

            sb = src.bounds
            db = self._connect_hover.bounds
            sc = viewport.world_to_screen_point(Point(sb.x + sb.width / 2.0, sb.y + sb.height / 2.0))
            dc = viewport.world_to_screen_point(Point(db.x + db.width / 2.0, db.y + db.height / 2.0))
            pygame.draw.line(surface, col, sc, dc, width=2)
            mid_x = int((sc[0] + dc[0]) / 2.0)
            mid_y = int((sc[1] + dc[1]) / 2.0) - 16
            tag = "VALID" if plan.is_valid else "INVALID"
            lbl = self.font_small.render(f"[{tag}] {plan.reason}", True, col)
            surface.blit(lbl, (mid_x - lbl.get_width() // 2, max(canvas.top + 4, mid_y)))

    def _draw_compose_preview(
        self, surface: pygame.Surface, viewport: Viewport, canvas: pygame.Rect
    ) -> None:
        """Draw live valid/invalid placement preview for the active CompositionGroup."""
        if self._compose_group is None or self._compose_top_left is None:
            return
        placed = translate_group(self._compose_group, self._compose_top_left.x, self._compose_top_left.y)
        color = self.COLOR_PREVIEW_VALID if self._compose_preview_valid else self.COLOR_PREVIEW_INVALID

        # Draw internal areas, obstacles, spawn regions, and walls
        for area in placed.walkable_areas:
            sx, sy, sw, sh = viewport.world_to_screen_rect(area.bounds)
            pygame.draw.rect(surface, color, pygame.Rect(int(sx), int(sy), max(3, int(sw)), max(3, int(sh))), width=2)
        for obs in placed.obstacles:
            sx, sy, sw, sh = viewport.world_to_screen_rect(obs.bounds)
            pygame.draw.rect(surface, color, pygame.Rect(int(sx), int(sy), max(3, int(sw)), max(3, int(sh))), width=2)
        for sr in placed.spawn_regions:
            sx, sy, sw, sh = viewport.world_to_screen_rect(sr.bounds)
            pygame.draw.rect(surface, color, pygame.Rect(int(sx), int(sy), max(3, int(sw)), max(3, int(sh))), width=1)
        for wall in placed.walls:
            p1 = viewport.world_to_screen_point(wall.segment.start)
            p2 = viewport.world_to_screen_point(wall.segment.end)
            pygame.draw.line(surface, color, p1, p2, width=3)

        # Outer bounding box
        outer = Rectangle(self._compose_top_left.x, self._compose_top_left.y, placed.width, placed.height)
        osx, osy, osw, osh = viewport.world_to_screen_rect(outer)
        orect = pygame.Rect(int(osx), int(osy), max(4, int(osw)), max(4, int(osh)))
        pygame.draw.rect(surface, color, orect, width=2)
        state_txt = "VALID" if self._compose_preview_valid else "INVALID"
        lbl = self.font_small.render(
            f"{placed.name} ({placed.width:.1f}x{placed.height:.1f}m) [{state_txt}]", True, color
        )
        surface.blit(lbl, (orect.x + 4, max(canvas.top + 4, orect.y - 16)))

    def _draw_palette(self, surface: pygame.Surface) -> None:
        """Render the Phase 4 Composition Palette drawer inside the canvas."""
        pr = self.palette_rect
        pygame.draw.rect(surface, self.COLOR_PANEL_BG, pr, border_radius=6)
        pygame.draw.rect(surface, self.COLOR_BTN_ACTIVE, pr, width=1, border_radius=6)

        hdr = self.font_btn.render("Composition Palette", True, self.COLOR_BTN_TEXT)
        surface.blit(hdr, (pr.x + 12, pr.y + 10))
        sub1 = self.font_small.render("Generated Layouts:", True, self.COLOR_BTN_MUTED)
        surface.blit(sub1, (pr.x + 12, pr.y + 32))

        mouse_pos = pygame.mouse.get_pos()
        drawn_comp_hdr = False
        for item, rect in self._palette_buttons:
            if item.category == "component" and not drawn_comp_hdr:
                sub2 = self.font_small.render("Components:", True, self.COLOR_BTN_MUTED)
                surface.blit(sub2, (pr.x + 12, rect.y - 18))
                drawn_comp_hdr = True

            is_sel = self.selected_palette_item is not None and self.selected_palette_item.item_id == item.item_id
            if is_sel:
                bg = self.COLOR_BTN_ACTIVE
            elif rect.collidepoint(mouse_pos):
                bg = self.COLOR_BTN_HOVER
            else:
                bg = self.COLOR_BTN_BG
            pygame.draw.rect(surface, bg, rect, border_radius=4)
            pygame.draw.rect(surface, self.COLOR_PANEL_BORDER, rect, width=1, border_radius=4)

            lbl = self.font_small.render(item.label, True, self.COLOR_BTN_TEXT)
            surface.blit(lbl, (rect.x + 8, rect.y + (rect.height - lbl.get_height()) // 2))
            if item.badge:
                b_col = self.COLOR_ERROR if item.requires_parent else self.COLOR_BTN_MUTED
                bsurf = self.font_small.render(item.badge, True, b_col)
                surface.blit(bsurf, (rect.right - bsurf.get_width() - 8, rect.y + (rect.height - bsurf.get_height()) // 2))

        hint = self.font_small.render("Drag to canvas | R: Rot | Esc", True, self.COLOR_BTN_MUTED)
        surface.blit(hint, (pr.x + 12, pr.bottom - 20))

    def _draw_load_menu(self, surface: pygame.Surface) -> None:
        """Render Load Layout menu overlay inside the canvas."""
        if not self._load_buttons:
            return
        panel_x = self.canvas_rect.x + 24
        panel_y = self.TOP_BAR_HEIGHT + 24
        panel_w = 272
        last_btn = self._load_buttons[-1][2]
        panel_h = (last_btn.bottom - panel_y) + 16
        panel = pygame.Rect(panel_x, panel_y, panel_w, panel_h)
        pygame.draw.rect(surface, self.COLOR_PANEL_BG, panel, border_radius=6)
        pygame.draw.rect(surface, self.COLOR_BTN_ACTIVE, panel, width=1, border_radius=6)

        hdr = self.font_btn.render("Load Layout (Blank / Family / JSON)", True, self.COLOR_BTN_TEXT)
        surface.blit(hdr, (panel_x + 16, panel_y + 12))

        mouse_pos = pygame.mouse.get_pos()
        for action, label, rect in self._load_buttons:
            bg = self.COLOR_BTN_HOVER if rect.collidepoint(mouse_pos) else self.COLOR_BTN_BG
            pygame.draw.rect(surface, bg, rect, border_radius=4)
            pygame.draw.rect(surface, self.COLOR_PANEL_BORDER, rect, width=1, border_radius=4)
            txt = self.font_small.render(label, True, self.COLOR_BTN_TEXT)
            surface.blit(txt, (rect.x + 10, rect.y + (rect.height - txt.get_height()) // 2))

    def _draw_confirmation_banner(self, surface: pygame.Surface) -> None:
        """Render unsaved-changes (Save/Discard/Cancel) or delete confirmation prompt."""
        cx = self.canvas_rect.centerx
        cy = self.TOP_BAR_HEIGHT + 24
        banner = pygame.Rect(cx - 190, cy, 380, 66)
        pygame.draw.rect(surface, self.COLOR_PANEL_BG, banner, border_radius=6)
        pygame.draw.rect(surface, self.COLOR_ERROR, banner, width=1, border_radius=6)
        if self._pending_delete_action is not None:
            prompt = f"Delete {self._pending_delete_label}?"
            msg = self.font_small.render(prompt, True, self.COLOR_BTN_TEXT)
            surface.blit(msg, (cx - msg.get_width() // 2, cy + 8))
            confirm_rect, cancel_rect = self._confirmation_button_rects()
            pygame.draw.rect(surface, self.COLOR_PREVIEW_INVALID, confirm_rect, border_radius=4)
            pygame.draw.rect(surface, self.COLOR_BTN_BG, cancel_rect, border_radius=4)
            c_txt = self.font_small.render("Delete", True, self.COLOR_BTN_TEXT)
            x_txt = self.font_small.render("Cancel", True, self.COLOR_BTN_TEXT)
            surface.blit(c_txt, c_txt.get_rect(center=confirm_rect.center))
            surface.blit(x_txt, x_txt.get_rect(center=cancel_rect.center))
            return

        prompt = f"Unsaved edits! Load {self._pending_load_label}?"
        msg = self.font_small.render(prompt, True, self.COLOR_BTN_TEXT)
        surface.blit(msg, (cx - msg.get_width() // 2, cy + 8))
        save_rect, discard_rect, cancel_rect = self._load_confirmation_button_rects()
        pygame.draw.rect(surface, self.COLOR_BTN_TOGGLE_ON, save_rect, border_radius=4)
        pygame.draw.rect(surface, self.COLOR_PREVIEW_INVALID, discard_rect, border_radius=4)
        pygame.draw.rect(surface, self.COLOR_BTN_BG, cancel_rect, border_radius=4)
        s_txt = self.font_small.render("Save", True, self.COLOR_BTN_TEXT)
        d_txt = self.font_small.render("Discard", True, self.COLOR_BTN_TEXT)
        x_txt = self.font_small.render("Cancel", True, self.COLOR_BTN_TEXT)
        surface.blit(s_txt, s_txt.get_rect(center=save_rect.center))
        surface.blit(d_txt, d_txt.get_rect(center=discard_rect.center))
        surface.blit(x_txt, x_txt.get_rect(center=cancel_rect.center))

    def _draw_top_bar(self, surface: pygame.Surface, building: Building) -> None:
        """Draw editor top bar with building title and unsaved indicator."""
        rect = self.top_bar_rect
        pygame.draw.rect(surface, self.COLOR_PANEL_BG, rect)
        pygame.draw.line(
            surface, self.COLOR_PANEL_BORDER, (rect.left, rect.bottom - 1), (rect.right, rect.bottom - 1)
        )

        dirty_tag = " *" if self.has_unsaved_changes else ""
        file_tag = f" [{self.current_file_path.name}]" if self.current_file_path is not None else ""
        title = self.font_title.render(
            f"GenEvac-Sentinel [EDITOR MODE] — {building.id}{file_tag}{dirty_tag} ({building.width:.1f} m x {building.height:.1f} m)",
            True,
            self.COLOR_BTN_TEXT,
        )
        surface.blit(title, (16, 13))

        hint = self.font_small.render("[S] Sim Mode  |  [L] Load  |  [ESC] Cancel/Clear", True, self.COLOR_BTN_MUTED)
        surface.blit(hint, (self._screen_width - hint.get_width() - 16, 15))

    def _draw_toolbar(self, surface: pygame.Surface) -> None:
        """Draw left vertical toolbar with tools, viewport controls, and toggles."""
        rect = self.toolbar_rect
        pygame.draw.rect(surface, self.COLOR_PANEL_BG, rect)
        pygame.draw.line(
            surface, self.COLOR_PANEL_BORDER, (rect.right - 1, rect.top), (rect.right - 1, rect.bottom)
        )

        self._sync_button_states()
        mouse_pos = pygame.mouse.get_pos()

        for btn in self._buttons:
            self._draw_button(surface, btn, mouse_pos)

    def _draw_properties_panel(self, surface: pygame.Surface, building: Building) -> None:
        """Draw right-hand properties panel with selected component details and drawing settings."""
        rect = self.props_rect
        pygame.draw.rect(surface, self.COLOR_PANEL_BG, rect)
        pygame.draw.line(
            surface, self.COLOR_PANEL_BORDER, (rect.left, rect.top), (rect.left, rect.bottom)
        )

        x = rect.x + 14
        y = rect.y + 14
        hdr = self.font_btn.render("Component Properties", True, self.COLOR_BTN_TEXT)
        surface.blit(hdr, (x, y))
        y += 24

        lines: list[tuple[str, tuple[int, int, int]]] = []
        sel_sg = self.get_selected_staged_group()
        if sel_sg is not None:
            b = sel_sg.bounds
            pct = (sel_sg.group.width / max(1e-6, sel_sg.original_group.width)) * 100.0
            lines.append((f"Group: {sel_sg.group.name}", self.COLOR_BTN_TEXT))
            lines.append((f"ID: {sel_sg.group_id}", self.COLOR_SELECTION))
            lines.append((f"Pos: ({b.x:.2f}, {b.y:.2f}) m", self.COLOR_BTN_TEXT))
            lines.append((f"Size: {b.width:.2f} x {b.height:.2f} m", self.COLOR_BTN_TEXT))
            lines.append((f"Scale: {pct:.0f}% | {sel_sg.status}", (245, 158, 11)))
        elif self.selected_entity is None:
            lines.append(("No component selected.", self.COLOR_BTN_MUTED))
            lines.append(("Use Select/Move or Draw.", self.COLOR_BTN_MUTED))
        else:
            sel = self.selected_entity
            lines.append((f"Type: {sel.kind} ({sel.subkind})" if sel.subkind else f"Type: {sel.kind}", self.COLOR_BTN_TEXT))
            lines.append((f"ID: {sel.id}", self.COLOR_SELECTION))
            if sel.bounds is not None:
                b = sel.bounds
                lines.append((f"Pos: ({b.x:.2f}, {b.y:.2f}) m", self.COLOR_BTN_TEXT))
                lines.append((f"Size: {b.width:.2f} x {b.height:.2f} m", self.COLOR_BTN_TEXT))
            elif sel.segment is not None:
                s = sel.segment
                lines.append((f"Start: ({s.start.x:.2f}, {s.start.y:.2f})", self.COLOR_BTN_TEXT))
                lines.append((f"End: ({s.end.x:.2f}, {s.end.y:.2f})", self.COLOR_BTN_TEXT))
                lines.append((f"Length: {s.length:.2f} m", self.COLOR_BTN_TEXT))

            if sel.is_manipulable:
                lines.append(("Editable: Move/Rotate/Resize", self.COLOR_OK))
            elif sel.is_resizable:
                lines.append(("Resizable: Handles / Scale", self.COLOR_PREVIEW_VALID))
            elif sel.kind == "exit":
                lines.append(("Editable: Move/Resize/Toggle", self.COLOR_OK))
            elif sel.kind == "doorway":
                lines.append(("Editable: Move/Resize/Delete", self.COLOR_OK))
            else:
                lines.append(("Locked: Structural portal", self.COLOR_ERROR))

        for text, color in lines:
            surf = self.font_small.render(text, True, color)
            surface.blit(surf, (x, y))
            y += 19

        # Drawing Settings section label (cleanly above Corridor -/+ buttons)
        set_hdr = self.font_btn.render(
            f"Drawing (Corr W: {self.corridor_width_m:.1f} m)", True, self.COLOR_BTN_TEXT
        )
        surface.blit(set_hdr, (x, self.TOP_BAR_HEIGHT + 296))

        self._sync_button_states()
        mouse_pos = pygame.mouse.get_pos()
        for btn in self._prop_buttons:
            self._draw_button(surface, btn, mouse_pos)

        # Validation & status feedback box (2-line wrap)
        fy = rect.y + 518
        f_hdr = self.font_small.render("Validation / Status:", True, self.COLOR_BTN_MUTED)
        surface.blit(f_hdr, (x, fy))
        msg_color = self.COLOR_ERROR if self.status_is_error else self.COLOR_OK
        line1 = self.status_message[:32]
        line2 = self.status_message[32:64]
        surface.blit(self.font_small.render(line1, True, msg_color), (x, fy + 18))
        if line2:
            surface.blit(self.font_small.render(line2, True, msg_color), (x, fy + 34))

    def _draw_button(
        self, surface: pygame.Surface, btn: ToolbarButton, mouse_pos: tuple[int, int]
    ) -> None:
        if btn.is_disabled:
            bg = self.COLOR_BTN_DISABLED
            fg = self.COLOR_BTN_DISABLED_TEXT
            sc_fg = self.COLOR_BTN_DISABLED_TEXT
        elif btn.is_active:
            bg = self.COLOR_BTN_TOGGLE_ON if btn.is_toggle else self.COLOR_BTN_ACTIVE
            fg = self.COLOR_BTN_TEXT
            sc_fg = self.COLOR_BTN_TEXT
        elif btn.rect.collidepoint(mouse_pos):
            bg = self.COLOR_BTN_HOVER
            fg = self.COLOR_BTN_TEXT
            sc_fg = self.COLOR_BTN_MUTED
        else:
            bg = self.COLOR_BTN_BG
            fg = self.COLOR_BTN_TEXT
            sc_fg = self.COLOR_BTN_MUTED

        pygame.draw.rect(surface, bg, btn.rect, border_radius=4)
        pygame.draw.rect(surface, self.COLOR_PANEL_BORDER, btn.rect, width=1, border_radius=4)
        lbl = self.font_btn.render(btn.label, True, fg)
        sc = self.font_small.render(btn.shortcut, True, sc_fg)
        surface.blit(lbl, (btn.rect.x + 8, btn.rect.y + (btn.rect.height - lbl.get_height()) // 2))
        surface.blit(sc, (btn.rect.right - sc.get_width() - 8, btn.rect.y + (btn.rect.height - sc.get_height()) // 2))

    def _draw_status_bar(self, surface: pygame.Surface, viewport: Viewport) -> None:
        """Draw bottom status bar with mode, tool, zoom, mouse world coords, grid/snap, and selection."""
        rect = self.status_bar_rect
        pygame.draw.rect(surface, self.COLOR_PANEL_BG, rect)
        pygame.draw.line(
            surface, self.COLOR_PANEL_BORDER, (rect.left, rect.top), (rect.right, rect.top)
        )

        coord_str = (
            f"({self._mouse_world_pos.x:.2f}, {self._mouse_world_pos.y:.2f}) m"
            if self._mouse_world_pos is not None
            else "(--, --)"
        )
        sel_str = (
            f"{self.selected_entity.id} [{self.selected_entity.kind}]"
            if self.selected_entity is not None
            else "None"
        )
        status_text = (
            f"Mode: EDITOR  |  Tool: {self.active_tool.value.replace('_', ' ').title()}  |  "
            f"Zoom: {viewport.zoom * 100:.0f}%  |  Cursor: {coord_str}  |  "
            f"Grid: {'ON' if self.grid_visible else 'OFF'}  |  "
            f"Snap: {'ON' if self.snap_to_grid else 'OFF'}  |  "
            f"Selected: {sel_str}"
        )
        surf = self.font_small.render(status_text, True, self.COLOR_BTN_TEXT)
        surface.blit(surf, (14, rect.y + (rect.height - surf.get_height()) // 2))
