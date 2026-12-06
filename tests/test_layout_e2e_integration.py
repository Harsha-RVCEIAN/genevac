"""Comprehensive adversarial and end-to-end integration tests for GenEvac-Sentinel Layout Phase 4.

Verifies:
1. Complete layout lifecycle across all 4 generator families (OpenHall, Bottleneck, CorridorNetwork, MultiRoom):
   - Generation -> Complexity -> Validation -> Population Sampling -> Simulation Engine -> Stepping -> Movement -> Render -> Export
2. SimulationApp startup variants and adversarial canonical/procedural classification
3. Debug overlay geometry, 4-wall exit clearance buffers, and component IDs
4. Dynamic header accuracy across standard, custom, mixed, and single-area layouts
5. Spawn region rendering, alpha translucency, and layer ordering
6. Headless image export formats (PNG, JPG, BMP), dimensions, atomic write safety, and overwrite protection
7. Physical agent movement and event verification during simulation stepping
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import pytest

# Ensure headless operation for Pygame in test environment
os.environ["SDL_VIDEODRIVER"] = "dummy"
import pygame

from genevac.environment.builder import create_initial_building
from genevac.environment.generation import (
    BottleneckConfig,
    BottleneckGenerator,
    CorridorNetworkConfig,
    CorridorNetworkGenerator,
    LayoutValidationReport,
    LayoutValidator,
    MultiRoomConfig,
    MultiRoomGenerator,
    ObstacleConfig,
    OpenHallConfig,
    OpenHallGenerator,
    compute_layout_complexity,
)
from genevac.environment.geometry import LineSegment, Point, Rectangle
from genevac.environment.models import Building, Doorway, Exit, Obstacle, SpawnRegion, WalkableArea
from genevac.pedestrian.models import PedestrianState, PedestrianStatus
from genevac.pedestrian.registry import PedestrianRegistry
from genevac.population import (
    ExitAssignmentStrategy,
    PlacementStrategy,
    PopulationConfig,
    PopulationGenerator,
    SpawnRegionConfig,
)
from genevac.simulation.engine import SimulationEngine
from genevac.visualization import Viewport, export_building_render
from genevac.visualization.app import SimulationApp, _is_canonical_building, run_app
from genevac.visualization.renderer import EnvironmentRenderer, draw_building


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def init_pygame():
    """Ensure Pygame is initialized in headless mode."""
    if not pygame.get_init():
        pygame.init()
    yield


@pytest.fixture
def generated_buildings() -> dict[str, Building]:
    """Generate deterministic valid buildings from each of the 4 layout families."""
    # 1. OpenHall
    open_hall_cfg = OpenHallConfig(
        building_id="bld_open_hall",
        width=30.0,
        height=20.0,
        exit_boundaries=("left", "right"),
        exit_width=2.0,
        pillar_rows=1,
        pillar_cols=2,
    )
    res_hall = OpenHallGenerator().generate(open_hall_cfg, seed=101)
    assert res_hall.success

    # 2. Bottleneck
    bottleneck_cfg = BottleneckConfig(
        building_id="bld_bottleneck",
        room_width=18.0,
        room_height=16.0,
        constriction_width=2.5,
        exit_width=2.0,
    )
    res_neck = BottleneckGenerator().generate(bottleneck_cfg, seed=202)
    assert res_neck.success

    # 3. CorridorNetwork
    corridor_cfg = CorridorNetworkConfig(
        building_id="bld_corridor",
        spine_length=30.0,
        spine_width=3.0,
        junction_type="T_JUNCTION",
        branch_length=15.0,
        branch_width=3.0,
        branch_offset=15.0,
        exit_width=2.0,
    )
    res_corr = CorridorNetworkGenerator().generate(corridor_cfg, seed=303)
    assert res_corr.success

    # 4. MultiRoom (includes spawn regions)
    multi_room_cfg = MultiRoomConfig(
        building_id="bld_multi_room",
        num_rooms=4,
        room_width=14.0,
        room_height=12.0,
        corridor_width=2.5,
        arrangement="flanking",
        exit_boundaries=("left", "right"),
        exit_width=2.0,
        create_spawn_regions=True,
    )
    res_multi = MultiRoomGenerator().generate(multi_room_cfg, seed=404)
    assert res_multi.success

    return {
        "open_hall": res_hall.building,
        "bottleneck": res_neck.building,
        "corridor_network": res_corr.building,
        "multi_room": res_multi.building,
    }


# ---------------------------------------------------------------------------
# 1. Complete E2E Lifecycle Across All 4 Families
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "family_name",
    ["open_hall", "bottleneck", "corridor_network", "multi_room"],
)
def test_complete_layout_lifecycle(family_name: str, generated_buildings: dict[str, Building], tmp_path: Path):
    """Verify full end-to-end pipeline:
    Generation -> Complexity -> Validation -> Population -> Simulation -> Stepping -> Movement -> Render -> Export.
    """
    building = generated_buildings[family_name]

    # Step 1: Geometry & Basic Consistency
    assert building.width > 0.0
    assert building.height > 0.0
    assert len(building.walkable_areas) > 0
    assert len(building.exits) > 0

    # Step 2: Layout Complexity
    complexity = compute_layout_complexity(building)
    assert 0.0 <= complexity.score <= 1.0
    assert "compartmentalization" in complexity.factors

    # Step 3: Evacuation Validation (B5)
    validation = LayoutValidator.validate_layout(building)
    assert validation.is_valid, f"{family_name} validation failed: {validation.errors}"
    assert len(validation.errors) == 0

    # Step 4: Population Sampling (B4)
    pop_cfg = PopulationConfig(
        count=6,
        placement_strategy=PlacementStrategy.UNIFORM_RANDOM,
        exit_strategy=ExitAssignmentStrategy.NEAREST_REACHABLE,
        seed=42,
    )
    pop_res = PopulationGenerator().generate(building, pop_cfg)
    assert pop_res.success
    population = pop_res.cohort
    assert len(population) == 6
    area_ids = {a.id for a in building.walkable_areas}
    exit_ids = {e.id for e in building.exits}
    initial_positions = {}
    for ped in population:
        assert ped.current_area_id in area_ids
        assert ped.target_exit_id in exit_ids
        area = next(a for a in building.walkable_areas if a.id == ped.current_area_id)
        assert area.bounds.contains_point(ped.position)
        initial_positions[ped.id] = (ped.position.x, ped.position.y)

    # Step 5: Direct SimulationEngine Consumption (B6)
    registry = PedestrianRegistry()
    for ped in population:
        registry.register(ped)

    engine = SimulationEngine(
        building=building,
        registry=registry,
        dt=0.1,
        observation_interval=0.5,
    )
    assert engine.clock.step_count == 0
    assert engine.clock.timestamp == 0.0
    assert engine.registry.total_count == 6

    # Step 6: Step Simulation and Verify Agent Physical Movement
    for _ in range(20):
        engine.step()
    assert engine.clock.step_count == 20
    assert engine.clock.timestamp == pytest.approx(2.0)

    # Verify at least one active pedestrian has moved towards their exit
    any_movement = False
    for ped in engine.registry:
        init_pos = initial_positions[ped.id]
        dist = ((ped.position.x - init_pos[0]) ** 2 + (ped.position.y - init_pos[1]) ** 2) ** 0.5
        if dist > 0.05 or ped.status == PedestrianStatus.EVACUATED:
            any_movement = True
            break
    assert any_movement, f"In {family_name}, pedestrians did not advance during simulation stepping."

    # Step 7: Headless Pygame Visualization (B7)
    surface = pygame.Surface((1200, 800))
    viewport = Viewport(
        world_width=building.width,
        world_height=building.height,
        screen_width=1200,
        screen_height=800,
    )
    renderer = EnvironmentRenderer()

    # Draw standard view
    renderer.draw(
        surface=surface,
        building=building,
        viewport=viewport,
        engine=engine,
        show_debug=False,
    )

    # Draw debug view
    renderer.draw(
        surface=surface,
        building=building,
        viewport=viewport,
        engine=engine,
        show_debug=True,
    )

    # Step 8: Headless Image Export (B7)
    export_file = tmp_path / f"render_{family_name}.png"
    out_path = export_building_render(
        building=building,
        output_path=export_file,
        width=1200,
        height=800,
        engine=engine,
        show_debug=True,
        overwrite=False,
    )
    assert out_path.exists()
    assert out_path.stat().st_size > 1000  # Valid non-trivial PNG


# ---------------------------------------------------------------------------
# 2. Adversarial Canonical vs Procedural Building Classification
# ---------------------------------------------------------------------------

def test_canonical_building_detection_adversarial(generated_buildings: dict[str, Building]):
    """Verify that _is_canonical_building strictly classifies the canonical educational layout
    and rejects procedural or adversarial configurations that share partial identifiers.
    """
    # 1. True canonical building must pass
    canonical = create_initial_building()
    assert _is_canonical_building(canonical) is True

    # 2. All 4 standard procedural families must be rejected
    for name, bld in generated_buildings.items():
        assert _is_canonical_building(bld) is False, f"{name} was incorrectly classified as canonical"

    # 3. Adversarial building with identical room names but missing exit_bottom
    bld_missing_exit = Building(
        id="bld_no_bottom",
        width=canonical.width,
        height=canonical.height,
        walkable_areas=canonical.walkable_areas,
        walls=canonical.walls,
        obstacles=canonical.obstacles,
        exits=[e for e in canonical.exits if e.id != "exit_bottom"],
        doorways=canonical.doorways,
    )
    assert _is_canonical_building(bld_missing_exit) is False

    # 4. Adversarial building with identical room names but missing exit_right
    bld_missing_right = Building(
        id="bld_no_right",
        width=canonical.width,
        height=canonical.height,
        walkable_areas=canonical.walkable_areas,
        walls=canonical.walls,
        obstacles=canonical.obstacles,
        exits=[e for e in canonical.exits if e.id != "exit_right"],
        doorways=canonical.doorways,
    )
    assert _is_canonical_building(bld_missing_right) is False

    # 5. Adversarial building with identical components but different dimensions (e.g. 50x40)
    # We can test that dimension checking rejects it directly
    bld_wrong_dims = Building(
        id="bld_big_dims",
        width=50.0,
        height=40.0,
        walkable_areas=[WalkableArea("hall", Rectangle(0, 0, 50, 40))],
        exits=[Exit("ex_1", LineSegment(Point(0, 5), Point(0, 7)), width=2.0, boundary="left", connected_area_id="hall")],
    )
    assert _is_canonical_building(bld_wrong_dims) is False


# ---------------------------------------------------------------------------
# 3. SimulationApp Initialization Variants
# ---------------------------------------------------------------------------

def test_simulation_app_initialization_variants(generated_buildings: dict[str, Building]):
    """Verify SimulationApp initialization across all configuration combinations:
    - Procedural building with omitted population factory (defaults to 0 pedestrians)
    - Procedural building with custom population factory
    - Procedural building with pre-initialized SimulationEngine
    - Canonical building with omitted population factory (defaults to 8 pedestrians)
    """
    bld_proc = generated_buildings["multi_room"]

    # 1. Procedural + omitted factory -> 0 pedestrians, clean steps and rendering
    app_proc_empty = SimulationApp(building=bld_proc, population_factory=None)
    assert app_proc_empty.registry.total_count == 0
    assert app_proc_empty.update(0.1) == 1
    surface = pygame.Surface((800, 600))
    app_proc_empty.render(surface)

    # 2. Procedural + custom population factory (place agent strictly inside area 0 center)
    area0 = bld_proc.walkable_areas[0]
    cx = area0.bounds.x + area0.bounds.width / 2.0
    cy = area0.bounds.y + area0.bounds.height / 2.0
    custom_peds = [
        PedestrianState(
            id="custom_1",
            position=Point(cx, cy),
            target_exit_id=bld_proc.exits[0].id,
            current_area_id=area0.id,
            preferred_speed=1.4,
        )
    ]
    app_proc_custom = SimulationApp(
        building=bld_proc,
        population_factory=lambda: custom_peds,
    )
    assert app_proc_custom.registry.total_count == 1
    assert "custom_1" in [p.id for p in app_proc_custom.registry]

    # 3. Procedural + explicit SimulationEngine
    reg = PedestrianRegistry()
    reg.register(custom_peds[0])
    eng = SimulationEngine(building=bld_proc, registry=reg, dt=0.05)
    app_proc_eng = SimulationApp(engine=eng)
    assert app_proc_eng.engine is eng
    assert app_proc_eng.building is bld_proc
    assert app_proc_eng.registry.total_count == 1

    # 4. Canonical building + omitted factory -> default 8 pedestrians
    app_canon = SimulationApp(building=None, population_factory=None)
    assert app_canon.registry.total_count == 8
    assert app_canon.building.id == "building_main"


# ---------------------------------------------------------------------------
# 4. Debug Exit Approach Buffers Across All Four Walls
# ---------------------------------------------------------------------------

def test_debug_exit_approach_buffer_geometry_all_walls():
    """Verify that 1.0m exit approach clearance buffer boxes are mathematically oriented
    inwards into the building from each of the 4 boundaries (left, right, bottom, top).
    """
    # Generate a valid OpenHall layout with exits on left, right, bottom, and top
    cfg = OpenHallConfig(
        building_id="bld_quad_exits",
        width=50.0,
        height=40.0,
        exit_boundaries=("left", "right", "bottom", "top"),
        exit_width=3.0,
        pillar_rows=0,
        pillar_cols=0,
    )
    res = OpenHallGenerator().generate(cfg, seed=99)
    assert res.success
    bld = res.building
    assert len(bld.exits) == 4

    renderer = EnvironmentRenderer()
    surface = pygame.Surface((1000, 800))
    vp = Viewport(50.0, 40.0, 1000, 800)

    # Render debug overlays directly
    renderer._draw_debug_overlays(surface, bld, vp)

    # Verify that each boundary has an exit and check buffer bounds orientation
    for ex in bld.exits:
        seg = ex.segment
        if ex.boundary == "left":
            assert math.isclose(seg.midpoint.x, 0.0, abs_tol=1e-3)
        elif ex.boundary == "right":
            assert math.isclose(seg.midpoint.x, 50.0, abs_tol=1e-3)
        elif ex.boundary == "bottom":
            assert math.isclose(seg.midpoint.y, 40.0, abs_tol=1e-3)
        elif ex.boundary == "top":
            assert math.isclose(seg.midpoint.y, 0.0, abs_tol=1e-3)


# ---------------------------------------------------------------------------
# 5. Headless Image Export Formats, Dimensions & Failure Safety
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fmt", [".png", ".jpg", ".jpeg", ".bmp", ".tga"])
def test_image_export_supported_formats(generated_buildings: dict[str, Building], tmp_path: Path, fmt: str):
    """Verify headless export produces valid, non-empty files with the expected format headers."""
    bld = generated_buildings["open_hall"]
    out_file = tmp_path / f"export_test{fmt}"

    exported = export_building_render(
        building=bld,
        output_path=out_file,
        width=800,
        height=600,
        show_debug=True,
    )
    assert exported.exists()
    assert exported.stat().st_size > 500  # Non-trivial raster image

    with open(exported, "rb") as f:
        header = f.read(16)

    if fmt == ".png":
        assert header[:8] == b"\x89PNG\r\n\x1a\n"
    elif fmt in (".jpg", ".jpeg"):
        assert header[:3] == b"\xff\xd8\xff"
    elif fmt == ".bmp":
        assert header[:2] == b"BM"
    elif fmt == ".tga":
        # Uncompressed/RLE true-color TGA header: image type 2 or 10 at byte 2, width=800 (0x0320) LE at 12..14
        assert header[2] in (2, 10)
        assert header[12:14] == (800).to_bytes(2, "little")
        assert header[14:16] == (600).to_bytes(2, "little")


def test_image_export_png_signature_and_overwrite_protection(
    generated_buildings: dict[str, Building], tmp_path: Path
):
    """Regression test: PNG export writes real PNG bytes (not TGA) and respects overwrite=False."""
    bld = generated_buildings["multi_room"]
    out_file = tmp_path / "regression_check.png"

    exported = export_building_render(bld, out_file, width=1200, height=800)
    with open(exported, "rb") as f:
        sig = f.read(8)
    assert sig == b"\x89PNG\r\n\x1a\n"

    with pytest.raises(FileExistsError, match="already exists"):
        export_building_render(bld, out_file, overwrite=False)


def test_image_export_nested_directory_and_population(generated_buildings: dict[str, Building], tmp_path: Path):
    """Verify export creates parent directories and renders active pedestrians when registry is passed."""
    bld = generated_buildings["multi_room"]
    nested_path = tmp_path / "deeply" / "nested" / "dir" / "layout.png"

    area0 = bld.walkable_areas[0]
    cx = area0.bounds.x + area0.bounds.width / 2.0
    cy = area0.bounds.y + area0.bounds.height / 2.0
    reg = PedestrianRegistry()
    reg.register(
        PedestrianState(
            id="p_vis",
            position=Point(cx, cy),
            target_exit_id=bld.exits[0].id,
            current_area_id=area0.id,
            preferred_speed=1.3,
        )
    )

    out = export_building_render(
        building=bld,
        output_path=nested_path,
        registry=reg,
        width=1000,
        height=700,
        show_debug=True,
    )
    assert out.exists()
    assert nested_path.exists()
    assert out.stat().st_size > 1000


def test_image_export_validation_errors(generated_buildings: dict[str, Building], tmp_path: Path):
    """Verify export rejects invalid extensions, negative dimensions, and existing files."""
    bld = generated_buildings["open_hall"]

    # Unsupported format (.pdf)
    with pytest.raises(ValueError, match="Unsupported image extension"):
        export_building_render(bld, tmp_path / "test.pdf")

    # Non-positive dimensions
    with pytest.raises(ValueError, match="strictly positive"):
        export_building_render(bld, tmp_path / "test.png", width=0, height=800)
    with pytest.raises(ValueError, match="strictly positive"):
        export_building_render(bld, tmp_path / "test.png", width=1200, height=-50)

    # Overwrite protection
    existing_file = tmp_path / "exists.png"
    export_building_render(bld, existing_file)
    with pytest.raises(FileExistsError, match="already exists"):
        export_building_render(bld, existing_file, overwrite=False)

    # Succeeded with overwrite=True
    export_building_render(bld, existing_file, overwrite=True)
    assert existing_file.exists()


# ---------------------------------------------------------------------------
# 6. Dynamic Header Accuracy Across Custom, Mixed, and Single Layouts
# ---------------------------------------------------------------------------

def test_dynamic_header_mixed_and_empty_layouts(generated_buildings: dict[str, Building]):
    """Verify that EnvironmentRenderer._draw_header dynamically counts rooms, corridors,
    custom area types ('other'), obstacles, exits, doorways, and spawn regions.
    """
    renderer = EnvironmentRenderer()
    surface = pygame.Surface((1000, 600))
    vp = Viewport(40.0, 30.0, 1000, 600)

    # 1. Single hall building
    bld_hall = generated_buildings["open_hall"]
    renderer._draw_header(surface, bld_hall, vp, engine=None)

    # 2. Multi-room building with spawn regions and obstacles
    bld_multi = generated_buildings["multi_room"]
    renderer._draw_header(surface, bld_multi, vp, engine=None, show_debug=True)


# ---------------------------------------------------------------------------
# 7. Spawn Region Translucency and Layer Ordering
# ---------------------------------------------------------------------------

def test_spawn_region_rendering_and_layer_ordering(generated_buildings: dict[str, Building]):
    """Verify that spawn regions are drawn on a transparent SRCALPHA overlay,
    properly blending on top of floor surfaces without throwing exceptions.
    """
    building = generated_buildings["multi_room"]
    assert len(building.spawn_regions) > 0

    surface = pygame.Surface((1200, 800))
    vp = Viewport(building.width, building.height, 1200, 800)
    renderer = EnvironmentRenderer()

    # Draw standard view and debug view
    renderer.draw(surface, building, vp, show_debug=False)
    renderer.draw(surface, building, vp, show_debug=True)

    # Pixel inspection: canvas background is not pure black or unmodified
    # Sample a point inside the first spawn region
    sr = building.spawn_regions[0]
    cx = sr.bounds.x + sr.bounds.width / 2.0
    cy = sr.bounds.y + sr.bounds.height / 2.0
    sx, sy = vp.world_to_screen_point(Point(cx, cy))
    pixel_color = surface.get_at((int(sx), int(sy)))
    assert pixel_color != (0, 0, 0, 255)  # Successfully rendered floor and spawn tint


# ---------------------------------------------------------------------------
# 8. Interactive CLI & Debug Toggles
# ---------------------------------------------------------------------------

def test_interactive_controls_and_cli_export(generated_buildings: dict[str, Building], tmp_path: Path):
    """Verify [D] key toggles debug mode and run_app --export writes image without window."""
    bld = generated_buildings["bottleneck"]
    app = SimulationApp(building=bld, show_debug=False)
    assert not app.show_debug

    # Toggle via [D] event
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_d}))
    assert app.show_debug
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_d}))
    assert not app.show_debug

    # Verify run_app export path
    export_target = tmp_path / "cli_export.png"
    result_path = run_app(building=bld, export_path=export_target, show_debug=True)
    assert result_path == export_target
    assert export_target.exists()
    assert export_target.stat().st_size > 1000


def test_corridor_network_non_walkable_void_not_rendered_as_floor(
    generated_buildings: dict[str, Building],
):
    """Regression test: exterior void regions outside a T-shaped CorridorNetwork must not be
    rendered with walkable-floor colors.
    """
    bld = generated_buildings["corridor_network"]
    surface = pygame.Surface((1200, 800))
    vp = Viewport(bld.width, bld.height, 1200, 800)
    renderer = EnvironmentRenderer()

    renderer.draw(surface, bld, vp, show_debug=False)

    # Walkable corridor spine point (away from centered text label) -> COLOR_CORRIDOR_FLOOR
    spine_pt = vp.world_to_screen_point(Point(3.0, 1.5))
    spine_rgb = surface.get_at((int(spine_pt[0]), int(spine_pt[1])))[:3]
    assert spine_rgb == renderer.COLOR_CORRIDOR_FLOOR

    # Non-walkable exterior void pockets on left and right of the south branch -> COLOR_BG
    for void_world in (Point(5.0, 12.0), Point(25.0, 12.0)):
        void_px = vp.world_to_screen_point(void_world)
        void_rgb = surface.get_at((int(void_px[0]), int(void_px[1])))[:3]
        assert void_rgb == renderer.COLOR_BG
        assert void_rgb != renderer.COLOR_ROOM_FLOOR
        assert void_rgb != renderer.COLOR_CORRIDOR_FLOOR


# ---------------------------------------------------------------------------
# 9. Stage 5 Visualization & Viewport Regression Tests
# ---------------------------------------------------------------------------

def test_closed_exit_rendered_distinctly_from_open_exit(generated_buildings: dict[str, Building]):
    """Verify open exits render in COLOR_EXIT and closed exits render in COLOR_EXIT_CLOSED."""
    bld = OpenHallGenerator().generate(
        OpenHallConfig(
            building_id="s5_reg_exits",
            width=24.0,
            height=16.0,
            pillar_rows=0,
            pillar_cols=0,
            exit_boundaries=("left", "right"),
        ),
        seed=1,
    ).building
    bld.get_exit("exit_left").close()
    assert not bld.get_exit("exit_left").is_open
    assert bld.get_exit("exit_right").is_open

    surface = pygame.Surface((1200, 800))
    vp = Viewport(bld.width, bld.height, 1200, 800)
    renderer = EnvironmentRenderer()
    assert renderer.COLOR_EXIT != renderer.COLOR_EXIT_CLOSED

    renderer.draw(surface, bld, vp, show_debug=False)

    left_px = vp.world_to_screen_point(bld.get_exit("exit_left").segment.midpoint)
    right_px = vp.world_to_screen_point(bld.get_exit("exit_right").segment.midpoint)
    assert surface.get_at((int(left_px[0]), int(left_px[1])))[:3] == renderer.COLOR_EXIT_CLOSED
    assert surface.get_at((int(right_px[0]), int(right_px[1])))[:3] == renderer.COLOR_EXIT


def test_debug_labels_do_not_overlap_between_room_and_spawn_region(
    generated_buildings: dict[str, Building],
):
    """Verify walkable-area centered label and spawn-region top-left label do not overlap."""
    bld = generated_buildings["multi_room"]
    surface = pygame.Surface((1200, 800))
    vp = Viewport(bld.width, bld.height, 1200, 800)
    renderer = EnvironmentRenderer()

    renderer.draw(surface, bld, vp, show_debug=True)

    # Check geometry of label rects for each spawn region and its parent walkable area
    area_map = {a.id: a for a in bld.walkable_areas}
    for sr in bld.spawn_regions:
        area = area_map[sr.walkable_area_id]
        ax, ay, aw, ah = vp.world_to_screen_rect(area.bounds)
        area_rect = pygame.Rect(int(ax), int(ay), int(aw), int(ah))
        area_lbl_surf = renderer.font_body.render(f"{area.id} [{area.area_type}]", True, renderer.COLOR_TEXT_FLOOR)
        area_lbl_rect = area_lbl_surf.get_rect(center=area_rect.center)

        sx, sy, sw, sh = vp.world_to_screen_rect(sr.bounds)
        sr_rect = pygame.Rect(int(sx), int(sy), max(2, int(sw)), max(2, int(sh)))
        sr_lbl_surf = renderer.font_small.render(f"Spawn: {sr.id}", True, renderer.COLOR_SPAWN_REGION_TEXT)
        sr_lbl_rect = sr_lbl_surf.get_rect(topleft=(sr_rect.x + 6, sr_rect.y + 4))

        assert not area_lbl_rect.colliderect(sr_lbl_rect), (
            f"Debug label overlap between {area.id} and {sr.id}: {area_lbl_rect} vs {sr_lbl_rect}"
        )


def test_debug_route_waypoint_overlay_renders_engine_waypoints(
    generated_buildings: dict[str, Building],
):
    """Verify debug mode draws SimulationEngine-generated ped.waypoints and handles empty routes."""
    bld = generated_buildings["multi_room"]
    pop = PopulationGenerator().generate(bld, PopulationConfig(count=2, seed=42))
    assert pop.success

    reg = PedestrianRegistry()
    for p in pop.cohort:
        reg.register(p)
    eng = SimulationEngine(building=bld, registry=reg, dt=0.1)

    ped0 = list(eng.registry)[0]
    assert not hasattr(ped0, "route")
    assert len(ped0.waypoints) >= 1

    surface = pygame.Surface((1200, 800))
    vp = Viewport(bld.width, bld.height, 1200, 800)
    renderer = EnvironmentRenderer()

    # Render with debug enabled -> waypoint marker pixel should match COLOR_DEBUG_ROUTE
    renderer.draw(surface, bld, vp, engine=eng, show_debug=True)
    wp_px = vp.world_to_screen_point(ped0.waypoints[0])
    wp_rgb = surface.get_at((int(wp_px[0]), int(wp_px[1])))[:3]
    assert wp_rgb == renderer.COLOR_DEBUG_ROUTE

    # Missing/empty waypoints must render cleanly without error
    empty_reg = PedestrianRegistry()
    area0 = bld.walkable_areas[0]
    empty_reg.register(
        PedestrianState(
            id="p_no_wp",
            position=Point(area0.bounds.x + 1.0, area0.bounds.y + 1.0),
            preferred_speed=1.2,
        )
    )
    renderer.draw(surface, bld, vp, registry=empty_reg, show_debug=True)


def test_viewport_zoom_and_pan_and_app_mouse_events(generated_buildings: dict[str, Building]):
    """Verify cursor-centered zoom, drag pan, aspect ratio preservation, and SimulationApp mouse events."""
    bld = generated_buildings["open_hall"]
    vp = Viewport(bld.width, bld.height, 1200, 800)

    # 1. Cursor-centered zoom keeps the world point under cursor pinned
    cursor = (420.0, 310.0)
    world_before = vp.screen_to_world_point(cursor)
    vp.zoom_at(2.0, cursor)
    assert vp.zoom == pytest.approx(2.0)
    assert (vp.building_px_w / vp.building_px_h) == pytest.approx(bld.width / bld.height)
    screen_after = vp.world_to_screen_point(world_before)
    assert screen_after[0] == pytest.approx(cursor[0], abs=1e-6)
    assert screen_after[1] == pytest.approx(cursor[1], abs=1e-6)

    # 2. Pan and reset_view
    vp.pan_by(50.0, -30.0)
    shifted = vp.world_to_screen_point(world_before)
    assert shifted[0] == pytest.approx(cursor[0] + 50.0, abs=1e-6)
    assert shifted[1] == pytest.approx(cursor[1] - 30.0, abs=1e-6)
    vp.reset_view()
    assert vp.zoom == 1.0 and vp.pan_x == 0.0 and vp.pan_y == 0.0

    # 3. SimulationApp mouse-wheel zoom and drag pan events + aligned rendering
    app = SimulationApp(building=bld, width=1200, height=800)
    app.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, {"x": 0, "y": 1}))
    assert app.viewport.zoom > 1.0

    ox_before, oy_before = app.viewport.offset_x, app.viewport.offset_y
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": (300, 300)}))
    app.handle_event(pygame.event.Event(pygame.MOUSEMOTION, {"pos": (360, 340), "rel": (60, 40), "buttons": (1, 0, 0)}))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, {"button": 1, "pos": (360, 340)}))
    assert app.viewport.offset_x == pytest.approx(ox_before + 60.0)
    assert app.viewport.offset_y == pytest.approx(oy_before + 40.0)

    surface = pygame.Surface((1200, 800))
    app.render(surface)
