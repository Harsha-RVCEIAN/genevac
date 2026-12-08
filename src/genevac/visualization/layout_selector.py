"""Interactive Pygame Layout Selection & Live Geometry Preview Screen.

Keeps layout configuration cleanly separated from the live simulation HUD.
Allows users to independently choose, configure, preview (using the actual
generated & validated ``Building`` rendered by Part 1's ``EnvironmentRenderer``),
and launch simulations across:
1. Open Hall
2. Bottleneck
3. Corridor Network
4. Multi-Room
5. Existing JSON Map

Layout-generation inputs (family, dimensions, topology, exits, obstacles,
geometry seed) are strictly separated from simulation inputs (population count,
simulation seed).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import pygame

from genevac.environment.generation.config import (
    BottleneckConfig,
    CorridorNetworkConfig,
    MultiRoomConfig,
    ObstacleArrangement,
    ObstacleConfig,
    OpenHallConfig,
)
from genevac.environment.generation.factory import (
    LayoutFamily,
    ValidatedLayoutOutcome,
    generate_layout,
    is_pavan_default_config,
    list_available_json_maps,
)
from genevac.environment.generation.validation import LayoutValidationReport, LayoutValidator
from genevac.environment.models import Building
from genevac.environment.serialization import building_to_dict, load_building


JSON_MAP_CHOICE = "json_map"

CHOICE_ORDER: Tuple[str, ...] = (
    LayoutFamily.OPEN_HALL.value,
    LayoutFamily.BOTTLENECK.value,
    LayoutFamily.CORRIDOR_NETWORK.value,
    LayoutFamily.MULTI_ROOM.value,
    JSON_MAP_CHOICE,
)

CHOICE_LABELS: Dict[str, str] = {
    LayoutFamily.OPEN_HALL.value: "1. Open Hall",
    LayoutFamily.BOTTLENECK.value: "2. Bottleneck",
    LayoutFamily.CORRIDOR_NETWORK.value: "3. Corridor Network",
    LayoutFamily.MULTI_ROOM.value: "4. Multi-Room",
    JSON_MAP_CHOICE: "5. Existing JSON Map",
}

OPEN_HALL_EXIT_PRESETS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("left + right (Default)", ("left", "right")),
    ("all 4 sides", ("left", "right", "top", "bottom")),
    ("top + bottom", ("top", "bottom")),
    ("right only", ("right",)),
    ("left + bottom", ("left", "bottom")),
)

MULTI_ROOM_EXIT_PRESETS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("left + right (Default)", ("left", "right")),
    ("left only", ("left",)),
    ("right only", ("right",)),
)


@dataclass(frozen=True)
class LayoutSelectionRequest:
    """Validated user selection emitted when 'Start Simulation' is clicked."""

    source: str  # "procedural" or "json_map"
    layout_family: Optional[LayoutFamily] = None
    layout_overrides: Dict[str, Any] = field(default_factory=dict)
    geometry_seed: int = 42
    map_path: Optional[Path] = None
    population_count: Optional[int] = None
    simulation_seed: int = 42


def _default_ui_params_for_family(family: LayoutFamily) -> Dict[str, Any]:
    """Return Pavan's exact default parameters for each family as UI-editable values."""
    if family == LayoutFamily.OPEN_HALL:
        d = OpenHallConfig(building_id="preview_open_hall", seed=42)
        return {
            "width": float(d.width),
            "height": float(d.height),
            "pillar_rows": int(d.pillar_rows),
            "pillar_cols": int(d.pillar_cols),
            "pillar_jitter": float(d.pillar_jitter),
            "exit_boundaries": tuple(d.exit_boundaries),
            "exit_width": float(d.exit_width),
            "obstacle_count": 0,
        }
    if family == LayoutFamily.BOTTLENECK:
        d = BottleneckConfig(building_id="preview_bottleneck", seed=42)
        return {
            "room_width": float(d.room_width),
            "room_height": float(d.room_height),
            "num_chambers": int(d.num_chambers),
            "orientation": str(d.orientation),
            "constriction_width": float(d.constriction_width),
            "constriction_count": int(d.constriction_count),
            "exit_width": float(d.exit_width),
            "obstacle_count": 0,
        }
    if family == LayoutFamily.CORRIDOR_NETWORK:
        d = CorridorNetworkConfig(building_id="preview_corridor", seed=42)
        return {
            "junction_type": str(d.junction_type),
            "spine_length": float(d.spine_length),
            "spine_width": float(d.spine_width),
            "branch_length": float(d.branch_length),
            "branch_width": float(d.branch_width),
            "branch_offset": float(d.branch_offset),
            "branch_side": str(d.branch_side),
            "exit_width": float(d.exit_width),
        }
    if family == LayoutFamily.MULTI_ROOM:
        d = MultiRoomConfig(building_id="preview_multi_room", seed=42)
        return {
            "num_rooms": int(d.num_rooms),
            "arrangement": str(d.arrangement),
            "room_width": float(d.room_width),
            "room_height": float(d.room_height),
            "corridor_width": float(d.corridor_width),
            "door_width": float(d.door_width),
            "exit_boundaries": tuple(d.exit_boundaries),
            "create_spawn_regions": bool(d.create_spawn_regions),
            "obstacle_count": 0,
        }
    raise ValueError(f"Unsupported family: {family!r}")


def _ui_params_to_overrides(family: LayoutFamily, params: Dict[str, Any], geometry_seed: int) -> Dict[str, Any]:
    """Convert UI parameter dict into exact Pavan config overrides."""
    overrides: Dict[str, Any] = {}
    if family == LayoutFamily.OPEN_HALL:
        for k in ("width", "height", "pillar_rows", "pillar_cols", "pillar_jitter", "exit_boundaries", "exit_width"):
            overrides[k] = params[k]
        obs_cnt = int(params.get("obstacle_count", 0))
        if obs_cnt > 0:
            overrides["obstacle_config"] = ObstacleConfig(
                arrangement=ObstacleArrangement.GRID,
                count=obs_cnt,
                size=(1.5, 1.5),
                min_clearance=0.8,
                seed=geometry_seed,
            )
    elif family == LayoutFamily.BOTTLENECK:
        for k in ("room_width", "room_height", "num_chambers", "orientation", "constriction_width", "constriction_count", "exit_width"):
            overrides[k] = params[k]
        c_cnt = int(params["constriction_count"])
        if c_cnt > 1:
            div_len = float(params["room_height"]) if params["orientation"] == "horizontal" else float(params["room_width"])
            step = div_len / (c_cnt + 1)
            offsets = tuple(round((i + 1) * step - div_len / 2.0, 2) for i in range(c_cnt))
            overrides["constriction_offsets"] = offsets
        obs_cnt = int(params.get("obstacle_count", 0))
        if obs_cnt > 0:
            overrides["obstacle_config"] = ObstacleConfig(
                arrangement=ObstacleArrangement.GRID,
                count=obs_cnt,
                size=(1.5, 1.5),
                min_clearance=0.8,
                seed=geometry_seed,
            )
    elif family == LayoutFamily.CORRIDOR_NETWORK:
        for k in ("junction_type", "spine_length", "spine_width", "branch_length", "branch_width", "branch_offset", "branch_side", "exit_width"):
            overrides[k] = params[k]
    elif family == LayoutFamily.MULTI_ROOM:
        for k in ("num_rooms", "arrangement", "room_width", "room_height", "corridor_width", "door_width", "exit_boundaries", "create_spawn_regions"):
            overrides[k] = params[k]
        obs_cnt = int(params.get("obstacle_count", 0))
        if obs_cnt > 0:
            overrides["obstacle_config"] = ObstacleConfig(
                arrangement=ObstacleArrangement.GRID,
                count=obs_cnt,
                size=(1.2, 1.2),
                min_clearance=0.8,
                seed=geometry_seed,
            )
    return overrides


class LayoutSelectorScreen:
    """Graphical startup & layout-switching configuration screen with real geometry preview."""

    def __init__(
        self,
        *,
        project_root: Path,
        pavan_bridge: Dict[str, Any],
        initial_choice: str = LayoutFamily.OPEN_HALL.value,
        initial_map_path: Optional[Path] = None,
        initial_population: Optional[int] = 10,
        initial_sim_seed: int = 42,
        initial_geo_seed: int = 42,
        allow_cancel: bool = False,
    ) -> None:
        self.project_root = Path(project_root)
        self._pavan = pavan_bridge
        self.allow_cancel = bool(allow_cancel)

        self.available_maps: List[Path] = list_available_json_maps(self.project_root)
        if initial_map_path is not None and Path(initial_map_path).is_file():
            resolved = Path(initial_map_path).resolve()
            if all(m.resolve() != resolved for m in self.available_maps):
                self.available_maps.insert(0, Path(initial_map_path))
        self.selected_map_idx: int = 0
        if initial_map_path is not None and self.available_maps:
            for idx, mp in enumerate(self.available_maps):
                if mp.resolve() == Path(initial_map_path).resolve():
                    self.selected_map_idx = idx
                    break

        self.selected_choice: str = initial_choice if initial_choice in CHOICE_ORDER else LayoutFamily.OPEN_HALL.value
        self.params_by_family: Dict[str, Dict[str, Any]] = {
            fam.value: _default_ui_params_for_family(fam) for fam in LayoutFamily
        }

        # Simulation inputs (strictly independent from layout geometry)
        self.population_count: int = int(initial_population) if initial_population is not None else 10
        self.simulation_seed: int = int(initial_sim_seed)
        self.geometry_seed: int = int(initial_geo_seed)

        # Live preview state (real generated/loaded Building + validation result)
        self.preview_outcome: Optional[ValidatedLayoutOutcome] = None
        self.preview_canonical_building: Optional[Building] = None
        self.preview_pavan_building: Any = None
        self.preview_validation_report: Optional[LayoutValidationReport] = None
        self.preview_errors: List[str] = []
        self.preview_is_valid: bool = False
        self.preview_is_pavan_default: Optional[bool] = None

        # Interactive hitboxes populated during render()
        self._click_handlers: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        self.pending_request: Optional[LayoutSelectionRequest] = None
        self.cancelled: bool = False

        # Preview renderer (real Part 1 EnvironmentRenderer)
        self._preview_renderer = self._pavan["EnvironmentRenderer"]()
        self._preview_renderer.draw_labels = False
        self._preview_renderer._draw_header = lambda *args, **kwargs: None
        self._preview_renderer._draw_scale_bar = lambda *args, **kwargs: None
        self._preview_renderer._draw_legend = lambda *args, **kwargs: None

        # Fonts (initialized lazily when pygame is ready)
        self._font_title: Any = None
        self._font_h2: Any = None
        self._font_body: Any = None
        self._font_small: Any = None

        self.generate_preview()

    def _ensure_fonts(self) -> None:
        if not pygame.get_init():
            pygame.init()
        if not pygame.font.get_init():
            pygame.font.init()
        if self._font_title is None:
            self._font_title = pygame.font.Font(None, 28)
        if self._font_h2 is None:
            self._font_h2 = pygame.font.Font(None, 22)
        if self._font_body is None:
            self._font_body = pygame.font.Font(None, 18)
        if self._font_small is None:
            self._font_small = pygame.font.Font(None, 16)

    def select_choice(self, choice: str) -> None:
        """Select one of the 5 layout choices and immediately refresh the live preview."""
        if choice not in CHOICE_ORDER:
            raise ValueError(f"Unknown layout selector choice: {choice!r}")
        self.selected_choice = choice
        self.generate_preview()

    def set_param(self, key: str, value: Any) -> None:
        """Update a family-specific parameter for the currently selected procedural family."""
        if self.selected_choice == JSON_MAP_CHOICE:
            raise ValueError("Cannot set procedural layout parameters when Existing JSON Map is selected.")
        self.params_by_family[self.selected_choice][key] = value
        # Keep Multi-Room num_rooms even when arrangement is flanking
        if self.selected_choice == LayoutFamily.MULTI_ROOM.value:
            p = self.params_by_family[self.selected_choice]
            if p["arrangement"] == "flanking" and int(p["num_rooms"]) % 2 != 0:
                p["num_rooms"] = max(2, int(p["num_rooms"]) + 1)
        self.generate_preview()

    def reset_to_defaults(self) -> None:
        """Reset current family's layout parameters back to Pavan's exact defaults."""
        if self.selected_choice != JSON_MAP_CHOICE:
            fam = LayoutFamily(self.selected_choice)
            self.params_by_family[self.selected_choice] = _default_ui_params_for_family(fam)
        self.geometry_seed = 42
        self.generate_preview()

    def generate_preview(self) -> bool:
        """Generate (or load) and validate the actual Building for the live preview."""
        self.preview_outcome = None
        self.preview_canonical_building = None
        self.preview_pavan_building = None
        self.preview_validation_report = None
        self.preview_errors = []
        self.preview_is_valid = False
        self.preview_is_pavan_default = None

        if self.selected_choice == JSON_MAP_CHOICE:
            if not self.available_maps:
                self.preview_errors = ["No JSON building maps found in standard map directories."]
                return False
            map_path = self.available_maps[self.selected_map_idx]
            try:
                bldg = load_building(map_path)
                report = LayoutValidator().validate_layout(bldg)
                self.preview_canonical_building = bldg
                self.preview_validation_report = report
                if report.is_valid:
                    self.preview_pavan_building = self._pavan["building_from_dict"](building_to_dict(bldg))
                    self.preview_is_valid = True
                else:
                    self.preview_errors = list(report.errors)
            except Exception as exc:
                self.preview_errors = [f"Failed to load JSON map '{map_path.name}': {exc}"]
            return self.preview_is_valid

        fam = LayoutFamily(self.selected_choice)
        params = self.params_by_family[self.selected_choice]
        overrides = _ui_params_to_overrides(fam, params, self.geometry_seed)
        outcome = generate_layout(
            fam,
            overrides=overrides,
            seed=self.geometry_seed,
            validate=True,
            raise_on_error=False,
        )
        self.preview_outcome = outcome
        self.preview_validation_report = outcome.validation_report
        self.preview_errors = list(outcome.errors)
        self.preview_is_pavan_default = (
            is_pavan_default_config(fam, outcome.config) if outcome.config is not None else False
        )
        if outcome.is_valid and outcome.building is not None:
            try:
                self.preview_canonical_building = outcome.building
                self.preview_pavan_building = self._pavan["building_from_dict"](building_to_dict(outcome.building))
                self.preview_is_valid = True
            except Exception as exc:
                self.preview_errors.append(f"Part 1 simulation adapter error: {exc}")
                self.preview_is_valid = False
        return self.preview_is_valid

    def build_selection_request(self) -> LayoutSelectionRequest:
        """Build a validated :class:`LayoutSelectionRequest` from the current screen state."""
        if not self.preview_is_valid:
            raise ValueError("Cannot start simulation with an invalid layout: " + "; ".join(self.preview_errors))
        if self.selected_choice == JSON_MAP_CHOICE:
            return LayoutSelectionRequest(
                source="json_map",
                map_path=self.available_maps[self.selected_map_idx],
                population_count=self.population_count,
                simulation_seed=self.simulation_seed,
                geometry_seed=self.geometry_seed,
            )
        fam = LayoutFamily(self.selected_choice)
        overrides = _ui_params_to_overrides(fam, self.params_by_family[self.selected_choice], self.geometry_seed)
        return LayoutSelectionRequest(
            source="procedural",
            layout_family=fam,
            layout_overrides=overrides,
            geometry_seed=self.geometry_seed,
            population_count=self.population_count,
            simulation_seed=self.simulation_seed,
        )

    def _trigger_start(self) -> None:
        if self.preview_is_valid:
            self.pending_request = self.build_selection_request()

    def _trigger_cancel(self) -> None:
        if self.allow_cancel:
            self.cancelled = True

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Handle mouse and keyboard events. Returns False only on pygame.QUIT."""
        if event.type == pygame.QUIT:
            return False
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                if self.allow_cancel:
                    self.cancelled = True
                else:
                    return False
            elif event.key == pygame.K_RETURN and self.preview_is_valid:
                self._trigger_start()
            elif event.key == pygame.K_1:
                self.select_choice(CHOICE_ORDER[0])
            elif event.key == pygame.K_2:
                self.select_choice(CHOICE_ORDER[1])
            elif event.key == pygame.K_3:
                self.select_choice(CHOICE_ORDER[2])
            elif event.key == pygame.K_4:
                self.select_choice(CHOICE_ORDER[3])
            elif event.key == pygame.K_5:
                self.select_choice(CHOICE_ORDER[4])
            elif event.key == pygame.K_r:
                self.reset_to_defaults()
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            mx, my = event.pos
            for rect, callback in self._click_handlers:
                if rect.collidepoint(mx, my):
                    callback()
                    break
        return True

    def _draw_button(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        label: str,
        callback: Optional[Callable[[], None]],
        *,
        bg: Tuple[int, int, int] = (30, 41, 59),
        border: Tuple[int, int, int] = (71, 85, 105),
        fg: Tuple[int, int, int] = (241, 245, 249),
        enabled: bool = True,
    ) -> None:
        fill = bg if enabled else (24, 30, 44)
        bcol = border if enabled else (51, 65, 85)
        tcol = fg if enabled else (100, 116, 139)
        pygame.draw.rect(surface, fill, rect, border_radius=5)
        pygame.draw.rect(surface, bcol, rect, width=1, border_radius=5)
        txt = self._font_body.render(label, True, tcol)
        tx = rect.x + (rect.width - txt.get_width()) // 2
        ty = rect.y + (rect.height - txt.get_height()) // 2
        surface.blit(txt, (tx, ty))
        if enabled and callback is not None:
            self._click_handlers.append((rect, callback))

    def _draw_stepper_row(
        self,
        surface: pygame.Surface,
        x: int,
        y: int,
        width: int,
        label: str,
        value_str: str,
        on_dec: Callable[[], None],
        on_inc: Callable[[], None],
    ) -> int:
        lbl = self._font_body.render(label, True, (203, 213, 225))
        surface.blit(lbl, (x, y + 6))
        btn_w = 28
        btn_h = 26
        val_w = 104
        inc_rect = pygame.Rect(x + width - btn_w, y, btn_w, btn_h)
        val_rect = pygame.Rect(inc_rect.x - val_w - 4, y, val_w, btn_h)
        dec_rect = pygame.Rect(val_rect.x - btn_w - 4, y, btn_w, btn_h)
        self._draw_button(surface, dec_rect, "-", on_dec, bg=(30, 41, 59))
        pygame.draw.rect(surface, (15, 23, 42), val_rect, border_radius=4)
        pygame.draw.rect(surface, (51, 65, 85), val_rect, width=1, border_radius=4)
        vtxt = self._font_body.render(value_str, True, (248, 250, 252))
        surface.blit(vtxt, (val_rect.x + (val_rect.width - vtxt.get_width()) // 2, val_rect.y + 6))
        self._draw_button(surface, inc_rect, "+", on_inc, bg=(30, 41, 59))
        return y + 34

    def _draw_cycle_row(
        self,
        surface: pygame.Surface,
        x: int,
        y: int,
        width: int,
        label: str,
        value_str: str,
        on_cycle: Callable[[], None],
    ) -> int:
        lbl = self._font_body.render(label, True, (203, 213, 225))
        surface.blit(lbl, (x, y + 6))
        btn_w = 168
        btn_rect = pygame.Rect(x + width - btn_w, y, btn_w, 26)
        self._draw_button(surface, btn_rect, value_str, on_cycle, bg=(30, 41, 59), border=(56, 189, 248))
        return y + 34

    def _step_param(self, key: str, delta: float, lo: float, hi: float, is_int: bool = False) -> None:
        p = self.params_by_family[self.selected_choice]
        nxt = max(lo, min(hi, float(p[key]) + delta))
        p[key] = int(round(nxt)) if is_int else round(nxt, 2)
        self.generate_preview()

    def _cycle_param(self, key: str, options: Sequence[Any]) -> None:
        p = self.params_by_family[self.selected_choice]
        cur = p[key]
        try:
            idx = list(options).index(cur)
        except ValueError:
            idx = -1
        p[key] = options[(idx + 1) % len(options)]
        if self.selected_choice == LayoutFamily.MULTI_ROOM.value and p["arrangement"] == "flanking":
            if int(p["num_rooms"]) % 2 != 0:
                p["num_rooms"] = max(2, int(p["num_rooms"]) + 1)
        self.generate_preview()

    def render(self, surface: pygame.Surface) -> None:
        """Draw the complete 3-column layout selector and live real-geometry preview."""
        self._ensure_fonts()
        self._click_handlers.clear()
        w, h = surface.get_size()
        surface.fill((11, 15, 25))

        # Top banner
        pygame.draw.rect(surface, (15, 23, 42), pygame.Rect(0, 0, w, 54))
        pygame.draw.line(surface, (51, 65, 85), (0, 54), (w, 54), 1)
        title = self._font_title.render(
            "GenEvac-Sentinel — Procedural Layout Selector & Live Geometry Preview", True, (248, 250, 252)
        )
        surface.blit(title, (20, 14))
        hint = self._font_small.render(
            "[1-5] Select Family   [R] Reset Defaults   [ENTER] Start Simulation   [ESC] Cancel/Quit",
            True,
            (148, 163, 184),
        )
        surface.blit(hint, (w - hint.get_width() - 20, 20))

        # Column geometry
        col1_x, col1_w = 18, 220
        col2_x, col2_w = col1_x + col1_w + 16, 360
        col3_x = col2_x + col2_w + 16
        col3_w = max(320, w - col3_x - 18)
        panel_y = 68
        panel_h = h - panel_y - 18

        # Column 1: 5 Layout Family Tabs
        pygame.draw.rect(surface, (15, 23, 42), pygame.Rect(col1_x, panel_y, col1_w, panel_h), border_radius=8)
        pygame.draw.rect(surface, (51, 65, 85), pygame.Rect(col1_x, panel_y, col1_w, panel_h), width=1, border_radius=8)
        c1_hdr = self._font_h2.render("LAYOUT FAMILY", True, (56, 189, 248))
        surface.blit(c1_hdr, (col1_x + 14, panel_y + 14))
        ty = panel_y + 48
        for choice in CHOICE_ORDER:
            is_sel = choice == self.selected_choice
            rect = pygame.Rect(col1_x + 12, ty, col1_w - 24, 42)
            self._draw_button(
                surface,
                rect,
                CHOICE_LABELS[choice],
                lambda c=choice: self.select_choice(c),
                bg=(29, 78, 216) if is_sel else (30, 41, 59),
                border=(96, 165, 250) if is_sel else (51, 65, 85),
                fg=(255, 255, 255) if is_sel else (203, 213, 225),
            )
            ty += 52

        # Column 2: Family-Specific Controls + Independent Simulation Inputs + Action Buttons
        pygame.draw.rect(surface, (15, 23, 42), pygame.Rect(col2_x, panel_y, col2_w, panel_h), border_radius=8)
        pygame.draw.rect(surface, (51, 65, 85), pygame.Rect(col2_x, panel_y, col2_w, panel_h), width=1, border_radius=8)
        cx = col2_x + 14
        cw = col2_w - 28
        cy = panel_y + 14

        sec1 = self._font_h2.render(f"LAYOUT INPUTS — {CHOICE_LABELS[self.selected_choice]}", True, (56, 189, 248))
        surface.blit(sec1, (cx, cy))
        cy += 34

        if self.selected_choice == LayoutFamily.OPEN_HALL.value:
            p = self.params_by_family[self.selected_choice]
            cy = self._draw_stepper_row(surface, cx, cy, cw, "Width (m)", f"{p['width']:.1f}",
                                        lambda: self._step_param("width", -2.0, 12.0, 80.0),
                                        lambda: self._step_param("width", 2.0, 12.0, 80.0))
            cy = self._draw_stepper_row(surface, cx, cy, cw, "Height (m)", f"{p['height']:.1f}",
                                        lambda: self._step_param("height", -2.0, 12.0, 60.0),
                                        lambda: self._step_param("height", 2.0, 12.0, 60.0))
            cy = self._draw_stepper_row(surface, cx, cy, cw, "Pillar Rows", str(p["pillar_rows"]),
                                        lambda: self._step_param("pillar_rows", -1, 0, 6, is_int=True),
                                        lambda: self._step_param("pillar_rows", 1, 0, 6, is_int=True))
            cy = self._draw_stepper_row(surface, cx, cy, cw, "Pillar Cols", str(p["pillar_cols"]),
                                        lambda: self._step_param("pillar_cols", -1, 0, 8, is_int=True),
                                        lambda: self._step_param("pillar_cols", 1, 0, 8, is_int=True))
            cy = self._draw_stepper_row(surface, cx, cy, cw, "Pillar Jitter (m)", f"{p['pillar_jitter']:.2f}",
                                        lambda: self._step_param("pillar_jitter", -0.25, 0.0, 2.0),
                                        lambda: self._step_param("pillar_jitter", 0.25, 0.0, 2.0))
            exit_vals = [vals for _, vals in OPEN_HALL_EXIT_PRESETS]
            exit_lbl = next((lbl for lbl, vals in OPEN_HALL_EXIT_PRESETS if vals == p["exit_boundaries"]), str(p["exit_boundaries"]))
            cy = self._draw_cycle_row(surface, cx, cy, cw, "Exits", exit_lbl,
                                      lambda: self._cycle_param("exit_boundaries", exit_vals))
            cy = self._draw_stepper_row(surface, cx, cy, cw, "Exit Width (m)", f"{p['exit_width']:.1f}",
                                        lambda: self._step_param("exit_width", -0.5, 1.0, 5.0),
                                        lambda: self._step_param("exit_width", 0.5, 1.0, 5.0))
            cy = self._draw_stepper_row(surface, cx, cy, cw, "Extra Obstacles", str(p["obstacle_count"]),
                                        lambda: self._step_param("obstacle_count", -1, 0, 12, is_int=True),
                                        lambda: self._step_param("obstacle_count", 1, 0, 12, is_int=True))

        elif self.selected_choice == LayoutFamily.BOTTLENECK.value:
            p = self.params_by_family[self.selected_choice]
            cy = self._draw_stepper_row(surface, cx, cy, cw, "Room Width (m)", f"{p['room_width']:.1f}",
                                        lambda: self._step_param("room_width", -2.0, 8.0, 40.0),
                                        lambda: self._step_param("room_width", 2.0, 8.0, 40.0))
            cy = self._draw_stepper_row(surface, cx, cy, cw, "Room Height (m)", f"{p['room_height']:.1f}",
                                        lambda: self._step_param("room_height", -2.0, 8.0, 40.0),
                                        lambda: self._step_param("room_height", 2.0, 8.0, 40.0))
            cy = self._draw_stepper_row(surface, cx, cy, cw, "Chambers", str(p["num_chambers"]),
                                        lambda: self._step_param("num_chambers", -1, 2, 4, is_int=True),
                                        lambda: self._step_param("num_chambers", 1, 2, 4, is_int=True))
            cy = self._draw_cycle_row(surface, cx, cy, cw, "Orientation", str(p["orientation"]),
                                      lambda: self._cycle_param("orientation", ("horizontal", "vertical")))
            cy = self._draw_stepper_row(surface, cx, cy, cw, "Constriction W (m)", f"{p['constriction_width']:.1f}",
                                        lambda: self._step_param("constriction_width", -0.2, 0.8, 6.0),
                                        lambda: self._step_param("constriction_width", 0.2, 0.8, 6.0))
            cy = self._draw_stepper_row(surface, cx, cy, cw, "Constrictions", str(p["constriction_count"]),
                                        lambda: self._step_param("constriction_count", -1, 1, 3, is_int=True),
                                        lambda: self._step_param("constriction_count", 1, 1, 3, is_int=True))
            cy = self._draw_stepper_row(surface, cx, cy, cw, "Exit Width (m)", f"{p['exit_width']:.1f}",
                                        lambda: self._step_param("exit_width", -0.5, 1.0, 5.0),
                                        lambda: self._step_param("exit_width", 0.5, 1.0, 5.0))
            cy = self._draw_stepper_row(surface, cx, cy, cw, "Obstacles", str(p["obstacle_count"]),
                                        lambda: self._step_param("obstacle_count", -1, 0, 8, is_int=True),
                                        lambda: self._step_param("obstacle_count", 1, 0, 8, is_int=True))

        elif self.selected_choice == LayoutFamily.CORRIDOR_NETWORK.value:
            p = self.params_by_family[self.selected_choice]
            cy = self._draw_cycle_row(surface, cx, cy, cw, "Junction Type", str(p["junction_type"]),
                                      lambda: self._cycle_param("junction_type", ("T_JUNCTION", "STRAIGHT", "L_JUNCTION")))
            cy = self._draw_stepper_row(surface, cx, cy, cw, "Spine Length (m)", f"{p['spine_length']:.1f}",
                                        lambda: self._step_param("spine_length", -4.0, 12.0, 80.0),
                                        lambda: self._step_param("spine_length", 4.0, 12.0, 80.0))
            cy = self._draw_stepper_row(surface, cx, cy, cw, "Spine Width (m)", f"{p['spine_width']:.1f}",
                                        lambda: self._step_param("spine_width", -0.5, 1.5, 8.0),
                                        lambda: self._step_param("spine_width", 0.5, 1.5, 8.0))
            if p["junction_type"] in ("T_JUNCTION", "L_JUNCTION"):
                cy = self._draw_stepper_row(surface, cx, cy, cw, "Branch Length (m)", f"{p['branch_length']:.1f}",
                                            lambda: self._step_param("branch_length", -2.0, 6.0, 40.0),
                                            lambda: self._step_param("branch_length", 2.0, 6.0, 40.0))
                cy = self._draw_stepper_row(surface, cx, cy, cw, "Branch Width (m)", f"{p['branch_width']:.1f}",
                                            lambda: self._step_param("branch_width", -0.5, 1.5, 8.0),
                                            lambda: self._step_param("branch_width", 0.5, 1.5, 8.0))
                cy = self._draw_stepper_row(surface, cx, cy, cw, "Branch Offset (m)", f"{p['branch_offset']:.1f}",
                                            lambda: self._step_param("branch_offset", -2.0, 2.0, p["spine_length"] - 2.0),
                                            lambda: self._step_param("branch_offset", 2.0, 2.0, p["spine_length"] - 2.0))
                cy = self._draw_cycle_row(surface, cx, cy, cw, "Branch Side", str(p["branch_side"]),
                                          lambda: self._cycle_param("branch_side", ("south", "north")))
            cy = self._draw_stepper_row(surface, cx, cy, cw, "Exit Width (m)", f"{p['exit_width']:.1f}",
                                        lambda: self._step_param("exit_width", -0.5, 1.0, 4.0),
                                        lambda: self._step_param("exit_width", 0.5, 1.0, 4.0))

        elif self.selected_choice == LayoutFamily.MULTI_ROOM.value:
            p = self.params_by_family[self.selected_choice]
            step_r = 2 if p["arrangement"] == "flanking" else 1
            cy = self._draw_stepper_row(surface, cx, cy, cw, "Room Count", str(p["num_rooms"]),
                                        lambda s=step_r: self._step_param("num_rooms", -s, 2, 10, is_int=True),
                                        lambda s=step_r: self._step_param("num_rooms", s, 2, 10, is_int=True))
            cy = self._draw_cycle_row(surface, cx, cy, cw, "Arrangement", str(p["arrangement"]),
                                      lambda: self._cycle_param("arrangement", ("flanking", "single_sided")))
            cy = self._draw_stepper_row(surface, cx, cy, cw, "Room Width (m)", f"{p['room_width']:.1f}",
                                        lambda: self._step_param("room_width", -1.0, 5.0, 25.0),
                                        lambda: self._step_param("room_width", 1.0, 5.0, 25.0))
            cy = self._draw_stepper_row(surface, cx, cy, cw, "Room Height (m)", f"{p['room_height']:.1f}",
                                        lambda: self._step_param("room_height", -1.0, 5.0, 20.0),
                                        lambda: self._step_param("room_height", 1.0, 5.0, 20.0))
            cy = self._draw_stepper_row(surface, cx, cy, cw, "Corridor Width (m)", f"{p['corridor_width']:.1f}",
                                        lambda: self._step_param("corridor_width", -0.5, 1.5, 8.0),
                                        lambda: self._step_param("corridor_width", 0.5, 1.5, 8.0))
            cy = self._draw_stepper_row(surface, cx, cy, cw, "Door Width (m)", f"{p['door_width']:.2f}",
                                        lambda: self._step_param("door_width", -0.25, 1.0, 4.0),
                                        lambda: self._step_param("door_width", 0.25, 1.0, 4.0))
            mr_vals = [vals for _, vals in MULTI_ROOM_EXIT_PRESETS]
            mr_lbl = next((lbl for lbl, vals in MULTI_ROOM_EXIT_PRESETS if vals == p["exit_boundaries"]), str(p["exit_boundaries"]))
            cy = self._draw_cycle_row(surface, cx, cy, cw, "Exits", mr_lbl,
                                      lambda: self._cycle_param("exit_boundaries", mr_vals))
            cy = self._draw_cycle_row(surface, cx, cy, cw, "Spawn Regions", "ON" if p["create_spawn_regions"] else "OFF",
                                      lambda: self._cycle_param("create_spawn_regions", (True, False)))
            cy = self._draw_stepper_row(surface, cx, cy, cw, "Obstacles", str(p["obstacle_count"]),
                                        lambda: self._step_param("obstacle_count", -1, 0, 8, is_int=True),
                                        lambda: self._step_param("obstacle_count", 1, 0, 8, is_int=True))

        else:  # JSON_MAP_CHOICE
            if self.available_maps:
                cur_map = self.available_maps[self.selected_map_idx]
                def _next_map() -> None:
                    self.selected_map_idx = (self.selected_map_idx + 1) % len(self.available_maps)
                    self.generate_preview()
                cy = self._draw_cycle_row(surface, cx, cy, cw, "JSON Map", cur_map.name, _next_map)
                path_txt = self._font_small.render(f"Path: {cur_map.parent.name}/{cur_map.name}", True, (148, 163, 184))
                surface.blit(path_txt, (cx, cy + 4))
                cy += 28
            else:
                no_txt = self._font_body.render("No JSON maps discovered.", True, (248, 113, 113))
                surface.blit(no_txt, (cx, cy))
                cy += 28

        # Geometry Seed (procedural only)
        if self.selected_choice != JSON_MAP_CHOICE:
            def _step_gseed(d: int) -> None:
                self.geometry_seed = max(0, self.geometry_seed + d)
                self.generate_preview()
            cy = self._draw_stepper_row(surface, cx, cy, cw, "Geometry Seed", str(self.geometry_seed),
                                        lambda: _step_gseed(-1), lambda: _step_gseed(1))

        # Divider + Independent Simulation Inputs
        cy += 8
        pygame.draw.line(surface, (51, 65, 85), (cx, cy), (cx + cw, cy), 1)
        cy += 12
        sec2 = self._font_h2.render("SIMULATION INPUTS (Independent)", True, (52, 211, 153))
        surface.blit(sec2, (cx, cy))
        cy += 30

        def _step_pop(d: int) -> None:
            self.population_count = max(1, min(60, self.population_count + d))

        def _step_sseed(d: int) -> None:
            self.simulation_seed = max(0, self.simulation_seed + d)

        cy = self._draw_stepper_row(surface, cx, cy, cw, "Population Count", str(self.population_count),
                                    lambda: _step_pop(-1), lambda: _step_pop(1))
        cy = self._draw_stepper_row(surface, cx, cy, cw, "Simulation Seed", str(self.simulation_seed),
                                    lambda: _step_sseed(-1), lambda: _step_sseed(1))

        # Action Buttons anchored near bottom of Column 2
        btn_y = panel_y + panel_h - 102
        half_w = (cw - 8) // 2
        self._draw_button(
            surface,
            pygame.Rect(cx, btn_y, half_w, 38),
            "Generate Preview",
            self.generate_preview,
            bg=(30, 64, 175),
            border=(96, 165, 250),
        )
        self._draw_button(
            surface,
            pygame.Rect(cx + half_w + 8, btn_y, half_w, 38),
            "Reset Defaults",
            self.reset_to_defaults,
            bg=(51, 65, 85),
            border=(100, 116, 139),
        )
        start_y = btn_y + 48
        if self.allow_cancel:
            self._draw_button(
                surface,
                pygame.Rect(cx, start_y, half_w, 40),
                "Start Simulation",
                self._trigger_start,
                bg=(21, 128, 61),
                border=(74, 222, 128),
                enabled=self.preview_is_valid,
            )
            self._draw_button(
                surface,
                pygame.Rect(cx + half_w + 8, start_y, half_w, 40),
                "Back to Sim",
                self._trigger_cancel,
                bg=(71, 85, 105),
                border=(148, 163, 184),
            )
        else:
            self._draw_button(
                surface,
                pygame.Rect(cx, start_y, cw, 40),
                "Start Simulation",
                self._trigger_start,
                bg=(21, 128, 61),
                border=(74, 222, 128),
                enabled=self.preview_is_valid,
            )

        # Column 3: LIVE REAL-GEOMETRY PREVIEW
        prev_panel = pygame.Rect(col3_x, panel_y, col3_w, panel_h)
        pygame.draw.rect(surface, (15, 23, 42), prev_panel, border_radius=8)
        pygame.draw.rect(surface, (51, 65, 85), prev_panel, width=1, border_radius=8)

        # Header & validation status badge
        if self.preview_is_valid and self.preview_canonical_building is not None:
            b = self.preview_canonical_building
            tag = ""
            if self.selected_choice != JSON_MAP_CHOICE:
                tag = " [Pavan Exact Default]" if self.preview_is_pavan_default else " [Customized]"
            badge_txt = f"VALID GEOMETRY{tag}  |  {b.width:.1f}m × {b.height:.1f}m"
            badge_col = (74, 222, 128)
        else:
            badge_txt = "INVALID CONFIGURATION — FIX ERRORS BELOW"
            badge_col = (248, 113, 113)
        surface.blit(self._font_h2.render(badge_txt, True, badge_col), (col3_x + 14, panel_y + 14))

        canvas_rect = pygame.Rect(col3_x + 12, panel_y + 46, col3_w - 24, panel_h - 130)
        pygame.draw.rect(surface, (18, 22, 33), canvas_rect, border_radius=6)
        pygame.draw.rect(surface, (51, 65, 85), canvas_rect, width=1, border_radius=6)

        if self.preview_is_valid and self.preview_pavan_building is not None and self.preview_canonical_building is not None:
            sub = surface.subsurface(canvas_rect)
            vp = self._pavan["Viewport"](
                world_width=self.preview_pavan_building.width,
                world_height=self.preview_pavan_building.height,
                screen_width=canvas_rect.width,
                screen_height=canvas_rect.height,
                margin=28.0,
                top_offset=20.0,
                bottom_offset=20.0,
            )
            self._preview_renderer.draw(sub, self.preview_pavan_building, vp, engine=None)
            # Draw spawn regions if present on canonical Building (e.g. MultiRoom)
            for sr in self.preview_canonical_building.spawn_regions:
                p_tl = vp.world_to_screen_point(self._pavan["Point"](sr.bounds.left, sr.bounds.top))
                p_br = vp.world_to_screen_point(self._pavan["Point"](sr.bounds.right, sr.bounds.bottom))
                rx, ry = int(min(p_tl[0], p_br[0])), int(min(p_tl[1], p_br[1]))
                rw, rh = max(2, int(abs(p_br[0] - p_tl[0]))), max(2, int(abs(p_br[1] - p_tl[1])))
                sr_surf = pygame.Surface((rw, rh), pygame.SRCALPHA)
                sr_surf.fill((56, 189, 248, 36))
                sub.blit(sr_surf, (rx, ry))
                pygame.draw.rect(sub, (56, 189, 248), pygame.Rect(rx, ry, rw, rh), width=1)

            # Summary footer under preview
            b = self.preview_canonical_building
            fy = canvas_rect.bottom + 10
            stats = (
                f"ID: {b.id}   |   Areas: {len(b.walkable_areas)}   |   Walls: {len(b.walls)}   |   "
                f"Doors: {len(b.doorways)}   |   Exits: {len(b.exits)}   |   "
                f"Obstacles: {len(b.obstacles)}   |   Spawn Regions: {len(b.spawn_regions)}"
            )
            surface.blit(self._font_small.render(stats, True, (226, 232, 240)), (col3_x + 14, fy))
            if self.preview_validation_report is not None:
                details = self.preview_validation_report.details or {}
                reach_ok = bool(details.get("is_reachable", self.preview_validation_report.is_valid))
                comp = b.metadata.get("complexity_score", None)
                comp_str = f"{float(comp):.3f}" if isinstance(comp, (int, float)) else "N/A"
                vline = (
                    f"Validation: PASS   |   Exit Reachability: {'ALL REACHABLE' if reach_ok else 'FAIL'}   |   "
                    f"Complexity: {comp_str}   |   Pop: {self.population_count} (Sim Seed: {self.simulation_seed})"
                )
                surface.blit(self._font_small.render(vline, True, (134, 239, 172)), (col3_x + 14, fy + 22))
        else:
            ey = canvas_rect.y + 20
            surface.blit(
                self._font_h2.render("Layout Generation / Validation Errors:", True, (248, 113, 113)),
                (canvas_rect.x + 16, ey),
            )
            ey += 32
            for err in self.preview_errors[:8]:
                surface.blit(self._font_body.render(f"• {err[:95]}", True, (254, 202, 202)), (canvas_rect.x + 16, ey))
                ey += 24
