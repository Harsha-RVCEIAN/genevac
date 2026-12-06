"""Interactive Pygame application for GenEvac-Sentinel simulation visualization.

Integrates authoritative SimulationEngine with EnvironmentRenderer:
- Renders building geometry, obstacles, doorways, exits, and spawn regions
- Displays pedestrians at true physical simulation positions with status indicators and ID badges
- Shows live simulation HUD (time, step, counts, pause status, control hints)
- Supports interactive controls: [SPACE] pause/resume, [R] deterministic reset, [D] toggle debug, [Q/ESC] quit
- Manages fixed-timestep simulation updates decoupled from frame rate via an accumulator
  with a 5-step catch-up ceiling and wall-clock frame delta clamping.
- Safe fallback population initialization for arbitrary procedural Building models.
- Static headless image export option (--export).
"""

from __future__ import annotations

import argparse
import copy
from collections.abc import Callable
from pathlib import Path
import sys
from typing import Optional
import pygame

from genevac.environment.builder import create_initial_building
from genevac.environment.geometry import Point
from genevac.environment.models import Building
from genevac.environment.serialization import load_building
from genevac.pedestrian.models import PedestrianState, PedestrianStatus
from genevac.pedestrian.registry import PedestrianRegistry
from genevac.simulation.engine import SimulationEngine
from genevac.visualization.coordinates import Viewport
from genevac.visualization.editor import AppMode, EditorController
from genevac.visualization.renderer import EnvironmentRenderer, export_building_render


def _is_canonical_building(building: Building) -> bool:
    """Return True only if the building strictly matches the canonical 4-room educational layout structure."""
    required_areas = {"room_1", "room_2", "room_3", "room_4", "main_corridor"}
    required_exits = {"exit_left", "exit_right", "exit_bottom"}
    area_ids = {a.id for a in building.walkable_areas}
    exit_ids = {e.id for e in building.exits}

    if not required_areas.issubset(area_ids):
        return False
    if not required_exits.issubset(exit_ids):
        return False

    # Check that dimensions match the canonical 40m x 30m educational facility
    if abs(building.width - 40.0) > 1.0 or abs(building.height - 30.0) > 1.0:
        return False

    return True


def create_default_pedestrian_cohort() -> list[PedestrianState]:
    """Create a deterministic initial cohort of 8 pedestrians for the default building."""
    return [
        PedestrianState(
            id="ped_1",
            position=Point(8.0, 6.0),
            target_exit_id="exit_left",
            current_area_id="room_1",
            preferred_speed=1.3,
            radius=0.3,
        ),
        PedestrianState(
            id="ped_2",
            position=Point(14.0, 8.0),
            target_exit_id="exit_left",
            current_area_id="room_1",
            preferred_speed=1.2,
            radius=0.3,
        ),
        PedestrianState(
            id="ped_3",
            position=Point(28.0, 6.0),
            target_exit_id="exit_right",
            current_area_id="room_2",
            preferred_speed=1.4,
            radius=0.3,
        ),
        PedestrianState(
            id="ped_4",
            position=Point(35.0, 8.0),
            target_exit_id="exit_right",
            current_area_id="room_2",
            preferred_speed=1.2,
            radius=0.3,
        ),
        PedestrianState(
            id="ped_5",
            position=Point(20.0, 15.0),
            target_exit_id="exit_left",
            current_area_id="main_corridor",
            preferred_speed=1.5,
            radius=0.3,
        ),
        PedestrianState(
            id="ped_6",
            position=Point(12.0, 24.0),
            target_exit_id="exit_bottom",
            current_area_id="room_3",
            preferred_speed=1.3,
            radius=0.3,
        ),
        PedestrianState(
            id="ped_7",
            position=Point(28.0, 24.0),
            target_exit_id="exit_right",
            current_area_id="room_4",
            preferred_speed=1.3,
            radius=0.3,
        ),
        PedestrianState(
            id="ped_8",
            position=Point(35.0, 22.0),
            target_exit_id="exit_right",
            current_area_id="room_4",
            preferred_speed=1.4,
            radius=0.3,
        ),
    ]


class SimulationApp:
    """Interactive Pygame application managing SimulationEngine and EnvironmentRenderer.

    Authoritative simulation state is completely owned by SimulationEngine.
    The renderer is strictly read-only.
    Time accumulation ensures decoupled fixed-timestep simulation stepping with
    catch-up clamping (max 5 steps per frame) and residual time retention.
    Deterministic reset creates fresh, unmutated pedestrian instances via population_factory.
    """

    def __init__(
        self,
        building: Optional[Building] = None,
        engine: Optional[SimulationEngine] = None,
        population_factory: Optional[Callable[[], list[PedestrianState]]] = None,
        dt: float = 0.1,
        observation_interval: float = 0.4,
        width: int = 1200,
        height: int = 800,
        fps: int = 30,
        show_debug: bool = False,
        initial_mode: AppMode | str = AppMode.SIMULATION,
    ) -> None:
        self._dt = dt
        self._observation_interval = observation_interval
        self._width = width
        self._height = height
        self._fps = fps
        self._sim_accumulator: float = 0.0
        self._max_catchup_steps: int = 5
        self._max_dt_wall: float = 0.25
        self._show_debug: bool = show_debug
        self._is_panning: bool = False
        self._last_pan_pos: Optional[tuple[int, int]] = None
        self._mode: AppMode = AppMode(initial_mode)

        # Resolve building and authoritative engine
        if engine is not None:
            self._engine = engine
            self._building = engine.building
            self._dt = engine.clock.dt
            self._observation_interval = engine.clock.observation_interval
            self._population_factory = (
                population_factory if population_factory is not None else (lambda: [])
            )
        else:
            self._building = (
                building if building is not None else create_initial_building()
            )
            # Safe population factory fallback:
            # If explicit factory provided, use it.
            # Else if building is the canonical layout, use default cohort.
            # Otherwise (procedural layout), safely default to empty cohort to prevent startup crash.
            if population_factory is not None:
                self._population_factory = population_factory
            elif _is_canonical_building(self._building):
                self._population_factory = create_default_pedestrian_cohort
            else:
                self._population_factory = lambda: []

            initial_cohort = self._population_factory()
            registry = PedestrianRegistry()
            for ped in initial_cohort:
                registry.register(ped)
            self._engine = SimulationEngine(
                building=self._building,
                registry=registry,
                dt=self._dt,
                observation_interval=self._observation_interval,
            )

        # Setup coordinate viewport and renderer
        if self._mode == AppMode.EDITOR:
            self._building = copy.deepcopy(self._building)
        self._viewport = Viewport(
            world_width=self._building.width,
            world_height=self._building.height,
            screen_width=self._width,
            screen_height=self._height,
        )
        self._renderer = EnvironmentRenderer()
        self._editor = EditorController(
            screen_width=self._width,
            screen_height=self._height,
            on_switch_to_simulation=lambda: self.set_mode(AppMode.SIMULATION),
            on_building_loaded=self._on_editor_building_loaded,
        )
        self._apply_viewport_mode_margins()
        self._screen: Optional[pygame.Surface] = None
        self._clock: Optional[pygame.time.Clock] = None

    def _on_editor_building_loaded(self, new_building: Building) -> None:
        """Update working Building, Viewport, and Engine safely when editor loads a layout."""
        self._building = new_building
        self._viewport.world_width = new_building.width
        self._viewport.world_height = new_building.height
        self._viewport.reset_view()
        self._engine = SimulationEngine(
            building=new_building,
            registry=PedestrianRegistry(),
            dt=self._dt,
            observation_interval=self._observation_interval,
        )
        self._sim_accumulator = 0.0

    def _apply_viewport_mode_margins(self) -> None:
        """Configure shared Viewport margins for Simulation Mode vs Editor Mode."""
        if self._mode == AppMode.EDITOR:
            self._viewport.left_offset = float(EditorController.TOOLBAR_WIDTH)
            self._viewport.right_offset = float(EditorController.PROPS_WIDTH)
            self._viewport.top_offset = float(EditorController.TOP_BAR_HEIGHT)
            self._viewport.bottom_offset = float(EditorController.STATUS_BAR_HEIGHT)
            self._viewport.margin = 36.0
        else:
            self._viewport.left_offset = 0.0
            self._viewport.right_offset = 0.0
            self._viewport.top_offset = 60.0
            self._viewport.bottom_offset = 50.0
            self._viewport.margin = 50.0
        self._viewport.recalculate()

    @property
    def mode(self) -> AppMode:
        """Current application mode (SIMULATION or EDITOR)."""
        return self._mode

    @property
    def editor(self) -> EditorController:
        """The Phase 1 layout editor controller."""
        return self._editor

    def set_mode(self, mode: AppMode | str) -> None:
        """Switch between Simulation Mode and Editor Mode inside the same window."""
        target = AppMode(mode)
        if target == self._mode:
            return
        self._mode = target
        if target == AppMode.EDITOR and self._engine.building is self._building:
            # Isolate editor working copy from initial engine/caller Building reference
            self._building = copy.deepcopy(self._building)
        self._is_panning = False
        self._last_pan_pos = None
        self._editor._cancel_drag()
        self._apply_viewport_mode_margins()

    @property
    def engine(self) -> SimulationEngine:
        """The authoritative simulation engine."""
        return self._engine

    @property
    def building(self) -> Building:
        """The underlying building model."""
        return self._building

    @property
    def registry(self) -> PedestrianRegistry:
        """The active pedestrian registry."""
        return self._engine.registry

    @property
    def viewport(self) -> Viewport:
        """The coordinate conversion viewport."""
        return self._viewport

    @property
    def renderer(self) -> EnvironmentRenderer:
        """The read-only environment renderer."""
        return self._renderer

    @property
    def is_paused(self) -> bool:
        """Return True if simulation stepping is paused."""
        return self._engine.is_paused

    @property
    def sim_accumulator(self) -> float:
        """The current unprocessed simulation time remainder in seconds."""
        return self._sim_accumulator

    @property
    def show_debug(self) -> bool:
        """Return True if debug overlay is active."""
        return self._show_debug

    def toggle_debug(self) -> None:
        """Toggle debug overlay visibility."""
        self._show_debug = not self._show_debug

    def pause(self) -> None:
        """Pause simulation physics updates."""
        self._engine.pause()

    def resume(self) -> None:
        """Resume simulation physics updates."""
        self._engine.resume()

    def toggle_pause(self) -> None:
        """Toggle simulation pause/resume state."""
        if self._engine.is_paused:
            self.resume()
        else:
            self.pause()

    def reset(self) -> None:
        """Deterministically reset simulation state using fresh population factory instances."""
        fresh_cohort = self._population_factory()
        fresh_registry = PedestrianRegistry()
        for ped in fresh_cohort:
            fresh_registry.register(ped)
        was_paused = self._engine.is_paused

        self._engine = SimulationEngine(
            building=self._building,
            registry=fresh_registry,
            dt=self._dt,
            observation_interval=self._observation_interval,
        )
        if was_paused:
            self._engine.pause()

        self._sim_accumulator = 0.0

    def update(self, dt_wall: float) -> int:
        """Advance simulation using decoupled fixed-timestep accumulator.

        Clamps dt_wall to a maximum of 0.25 seconds.
        If paused, does not step simulation and does not accumulate time.
        Executes up to 5 steps per frame. Retains unprocessed remainder.

        Args:
            dt_wall: Elapsed wall-clock time in seconds.

        Returns:
            The number of simulation steps executed in this update (0 to 5).
        """
        if self._mode == AppMode.EDITOR or self._engine.is_paused:
            return 0

        clamped_dt = max(0.0, min(dt_wall, self._max_dt_wall))
        self._sim_accumulator += clamped_dt

        steps_taken = 0
        while self._sim_accumulator >= self._dt and steps_taken < self._max_catchup_steps:
            self._engine.step()
            self._sim_accumulator -= self._dt
            steps_taken += 1

        return steps_taken

    def resize(self, width: int, height: int) -> None:
        """Handle window resizing while preserving building aspect ratio."""
        self._width = max(100, width)
        self._height = max(100, height)
        if pygame.display.get_surface() is not None:
            self._screen = pygame.display.set_mode(
                (self._width, self._height), pygame.RESIZABLE
            )
        self._viewport.update_screen_size(self._width, self._height)
        self._editor.resize(self._width, self._height)

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Handle an individual Pygame event. Returns False if application should quit."""
        if event.type == pygame.QUIT:
            return False
        elif event.type == pygame.VIDEORESIZE:
            self.resize(event.w, event.h)
            return True
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_q:
                return False
            elif event.key == pygame.K_e:
                self.set_mode(AppMode.EDITOR)
                return True
            elif event.key == pygame.K_s and not (
                getattr(event, "mod", 0) & (pygame.KMOD_CTRL | pygame.KMOD_META)
            ):
                self.set_mode(AppMode.SIMULATION)
                return True
            elif event.key == pygame.K_d and self._mode != AppMode.EDITOR:
                self.toggle_debug()
                return True

        if self._mode == AppMode.EDITOR:
            self._editor.handle_event(event, self._building, self._viewport)
            return True

        # Simulation Mode event handling
        if event.type == pygame.MOUSEWHEEL:
            if event.y != 0:
                cursor_pos = pygame.mouse.get_pos()
                factor = 1.15 ** float(event.y)
                self._viewport.zoom_at(factor, cursor_pos)
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button in (1, 2, 3):
                self._is_panning = True
                self._last_pan_pos = event.pos
        elif event.type == pygame.MOUSEMOTION:
            if self._is_panning and self._last_pan_pos is not None:
                dx = event.pos[0] - self._last_pan_pos[0]
                dy = event.pos[1] - self._last_pan_pos[1]
                self._viewport.pan_by(dx, dy)
                self._last_pan_pos = event.pos
        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button in (1, 2, 3):
                self._is_panning = False
                self._last_pan_pos = None
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return False
            elif event.key == pygame.K_SPACE:
                self.toggle_pause()
            elif event.key == pygame.K_r:
                self.reset()
        return True

    def render(self, surface: Optional[pygame.Surface] = None) -> None:
        """Render the current environment and simulation/editor state onto the given surface."""
        target = surface if surface is not None else self._screen
        if target is None:
            raise RuntimeError("Cannot render without a target surface or initialized display")
        if self._mode == AppMode.EDITOR:
            self._viewport.world_width = self._building.width
            self._viewport.world_height = self._building.height
            self._editor.render(
                target,
                self._building,
                self._viewport,
                self._renderer,
                show_debug=self._show_debug,
            )
            return
        self._renderer.draw(
            target,
            self._building,
            self._viewport,
            engine=self._engine,
            show_debug=self._show_debug,
        )

    def run(self, max_frames: Optional[int] = None) -> None:
        """Execute the Pygame application main loop."""
        if not pygame.get_init():
            pygame.init()
        if not pygame.display.get_init():
            pygame.display.init()

        pygame.display.set_caption(
            f"GenEvac-Sentinel — {self._building.id} ({self._building.width:.0f}m x {self._building.height:.0f}m)"
        )

        self._screen = pygame.display.set_mode(
            (self._width, self._height), pygame.RESIZABLE
        )
        self._clock = pygame.time.Clock()

        running = True
        frames = 0
        while running:
            dt_millis = self._clock.tick(self._fps)
            dt_wall = dt_millis / 1000.0

            for event in pygame.event.get():
                if not self.handle_event(event):
                    running = False
                    break

            if not running:
                break

            self.update(dt_wall)
            self.render(self._screen)
            pygame.display.flip()

            frames += 1
            if max_frames is not None and frames >= max_frames:
                break


def run_app(
    building: Optional[Building] = None,
    json_path: Optional[str | Path] = None,
    population_factory: Optional[Callable[[], list[PedestrianState]]] = None,
    width: int = 1200,
    height: int = 800,
    dt: float = 0.1,
    max_frames: Optional[int] = None,
    show_debug: bool = False,
    export_path: Optional[str | Path] = None,
    mode: str = "simulation",
) -> Optional[Path]:
    """Run the Pygame visualization window for a Building environment with simulation integration.

    If export_path is provided, renders a single frame to the specified image file and returns its Path
    without initializing a display window or running the main loop.
    """
    # Resolve building model
    if building is None:
        if json_path is not None:
            building = load_building(json_path)
        else:
            building = create_initial_building()

    if export_path is not None:
        registry = None
        if population_factory is not None:
            registry = PedestrianRegistry()
            for ped in population_factory():
                registry.register(ped)
        return export_building_render(
            building=building,
            output_path=export_path,
            width=width,
            height=height,
            registry=registry,
            show_debug=show_debug,
            overwrite=True,
        )

    app = SimulationApp(
        building=building,
        population_factory=population_factory,
        width=width,
        height=height,
        dt=dt,
        show_debug=show_debug,
        initial_mode=mode,
    )

    try:
        app.run(max_frames=max_frames)
    finally:
        if pygame.get_init():
            pygame.quit()
    return None


def main() -> None:
    """CLI entry point for the visualization application."""
    parser = argparse.ArgumentParser(
        description="GenEvac-Sentinel: 2D Pygame Simulation Visualization"
    )
    parser.add_argument(
        "--json",
        type=str,
        default=None,
        help="Optional path to a building JSON file to visualize. If omitted, the default 40x30m initial building is displayed.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1200,
        help="Initial window width in pixels (default: 1200).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=800,
        help="Initial window height in pixels (default: 800).",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=0.1,
        help="Simulation physics timestep in seconds (default: 0.1).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug overlay showing exit clearance buffers, obstacle IDs, and route waypoints.",
    )
    parser.add_argument(
        "--export",
        type=str,
        default=None,
        help="Export a static 2D image render to the specified file path (e.g., render.png) and exit.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["simulation", "editor"],
        default="simulation",
        help="Initial application mode: 'simulation' (default) or 'editor'.",
    )

    args = parser.parse_args()

    try:
        run_app(
            json_path=args.json,
            width=args.width,
            height=args.height,
            dt=args.dt,
            show_debug=args.debug,
            export_path=args.export,
            mode=args.mode,
        )
    except Exception as err:
        print(f"Error launching visualization: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
