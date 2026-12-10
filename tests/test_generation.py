"""Comprehensive test suite for the procedural layout generation framework.

Covers:
- Configuration parameter validation and boundary constraints
- GeometryComposer shared boundaries, wall splitting, and perimeter assembly
- Bottleneck layout generation (horizontal and vertical)
- OpenHall layout generation (pillar grids, margins, jitter, multi-exit placement)
- CorridorNetwork layout generation (straight, T-junction, L-junction)
- Deterministic seed reproducibility and different-seed variation
- JSON Schema v1.0 serialization and deserialization round-trips
- Evacuation reachability validation using public simulation routing APIs
- End-to-end SimulationEngine execution and stepping
"""

import json
from pathlib import Path
import pytest

from genevac.environment.geometry import LineSegment, Point, Rectangle, WallAlignment, WallType
from genevac.environment.models import Building, WalkableArea, Wall, Exit
from genevac.environment.serialization import (
    building_from_dict,
    building_to_dict,
    load_building,
    save_building,
)
from genevac.environment.generation import (
    BaseLayoutConfig,
    BottleneckConfig,
    BottleneckGenerator,
    CorridorNetworkConfig,
    CorridorNetworkGenerator,
    EvacuationReachabilityValidator,
    GeometryComposer,
    MultiRoomConfig,
    MultiRoomGenerator,
    OpenHallConfig,
    OpenHallGenerator,
)
from genevac.pedestrian.models import PedestrianState
from genevac.simulation import SimulationEngine


# ---------------------------------------------------------------------------
# 1. Configuration Validation Tests
# ---------------------------------------------------------------------------


def test_base_config_validation():
    """Verify base configuration validation constraints."""
    valid_cfg = BaseLayoutConfig(building_id="test_bld")
    assert valid_cfg.validate() == []

    # Invalid wall thickness
    bad_wall = BaseLayoutConfig(building_id="test_bld", wall_thickness=0.01)
    assert len(bad_wall.validate()) > 0

    # Invalid exit width
    bad_exit = BaseLayoutConfig(building_id="test_bld", default_exit_width=0.5)
    assert len(bad_exit.validate()) > 0


def test_bottleneck_config_validation():
    """Verify bottleneck configuration parameters."""
    cfg = BottleneckConfig(building_id="b_valid", room_width=20.0, room_height=20.0, constriction_width=1.2)
    assert cfg.validate() == []

    # Constriction width < 0.8m
    bad_w = BottleneckConfig(building_id="b_invalid", constriction_width=0.5)
    assert any("below minimum clearance" in err for err in bad_w.validate())

    # Invalid orientation
    bad_orient = BottleneckConfig(building_id="b_invalid", orientation="diagonal")
    assert any("orientation" in err for err in bad_orient.validate())

    # Excessive offset
    bad_offset = BottleneckConfig(building_id="b_invalid", room_height=20.0, constriction_offset=15.0)
    assert any("constriction_offset" in err for err in bad_offset.validate())


def test_open_hall_config_validation():
    """Verify open hall configuration parameters."""
    cfg = OpenHallConfig(building_id="hall_valid", width=40.0, height=30.0, pillar_rows=2, pillar_cols=3)
    assert cfg.validate() == []

    # Pillar margins exceeding hall width
    bad_margin = OpenHallConfig(building_id="hall_bad", width=10.0, height=10.0, pillar_margin=6.0)
    assert any("Pillar margins" in err for err in bad_margin.validate())

    # Invalid exit boundary
    bad_boundary = OpenHallConfig(building_id="hall_bad", exit_boundaries=("invalid_side",))
    assert any("Invalid exit boundary" in err for err in bad_boundary.validate())


def test_corridor_network_config_validation():
    """Verify corridor network configuration parameters."""
    cfg = CorridorNetworkConfig(building_id="corr_valid", spine_length=40.0, spine_width=3.0)
    assert cfg.validate() == []

    # Spine length too short
    bad_len = CorridorNetworkConfig(building_id="corr_bad", spine_length=5.0)
    assert any("spine_length" in err for err in bad_len.validate())

    # Invalid junction type
    bad_junc = CorridorNetworkConfig(building_id="corr_bad", junction_type="STAR_JUNCTION")
    assert any("junction_type" in err for err in bad_junc.validate())

    # Branch offset outside spine
    bad_off = CorridorNetworkConfig(building_id="corr_bad", spine_length=40.0, branch_offset=45.0)
    assert any("branch_offset" in err for err in bad_off.validate())


# ---------------------------------------------------------------------------
# 2. GeometryComposer Unit Tests
# ---------------------------------------------------------------------------


def test_geometry_composer_shared_boundary():
    """Verify mathematical detection of shared rectangle boundaries."""
    # Vertical adjacency: A is left of B
    ra = Rectangle(0.0, 0.0, 20.0, 30.0)
    rb = Rectangle(20.0, 0.0, 20.0, 30.0)
    shared_v = GeometryComposer.compute_shared_boundary(ra, rb)
    assert shared_v is not None
    assert shared_v.start == Point(20.0, 0.0)
    assert shared_v.end == Point(20.0, 30.0)

    # Horizontal adjacency: A is above B
    rc = Rectangle(0.0, 30.0, 20.0, 10.0)
    shared_h = GeometryComposer.compute_shared_boundary(ra, rc)
    assert shared_h is not None
    assert shared_h.start == Point(0.0, 30.0)
    assert shared_h.end == Point(20.0, 30.0)

    # Disconnected rectangles
    rd = Rectangle(50.0, 50.0, 10.0, 10.0)
    assert GeometryComposer.compute_shared_boundary(ra, rd) is None


def test_geometry_composer_split_intervals():
    """Verify interval splitting around openings."""
    # Split [0, 40] with opening at [14, 16]
    intervals = GeometryComposer.split_segment_by_intervals(0.0, 40.0, [(14.0, 16.0)])
    assert intervals == [(0.0, 14.0), (16.0, 40.0)]

    # Opening at start [0, 5]
    intervals_start = GeometryComposer.split_segment_by_intervals(0.0, 40.0, [(0.0, 5.0)])
    assert intervals_start == [(5.0, 40.0)]

    # Opening at end [35, 40]
    intervals_end = GeometryComposer.split_segment_by_intervals(0.0, 40.0, [(35.0, 40.0)])
    assert intervals_end == [(0.0, 35.0)]

    # Multiple openings
    multi = GeometryComposer.split_segment_by_intervals(0.0, 50.0, [(10.0, 15.0), (30.0, 35.0)])
    assert multi == [(0.0, 10.0), (15.0, 30.0), (35.0, 50.0)]


# ---------------------------------------------------------------------------
# 3. Layout Family Generation Tests
# ---------------------------------------------------------------------------


def test_bottleneck_generator_horizontal():
    """Verify horizontal Bottleneck generation."""
    generator = BottleneckGenerator()
    cfg = BottleneckConfig(
        building_id="bottleneck_h",
        room_width=25.0,
        room_height=18.0,
        constriction_width=1.4,
        constriction_offset=1.0,
        orientation="horizontal",
        exit_width=2.2,
    )
    result = generator.generate(cfg, seed=101)
    assert result.success is True
    assert result.building is not None
    bld = result.building

    assert bld.width == 50.0
    assert bld.height == 18.0
    assert len(bld.walkable_areas) == 2
    assert len(bld.doorways) == 1
    assert len(bld.exits) == 1
    assert bld.doorways[0].width == 1.4
    assert bld.exits[0].boundary == "right"
    # Core Building validation
    bld.validate()


def test_bottleneck_generator_vertical():
    """Verify vertical Bottleneck generation."""
    generator = BottleneckGenerator()
    cfg = BottleneckConfig(
        building_id="bottleneck_v",
        room_width=15.0,
        room_height=22.0,
        constriction_width=1.0,
        orientation="vertical",
        exit_width=2.0,
    )
    result = generator.generate(cfg, seed=102)
    assert result.success is True
    bld = result.building
    assert bld.width == 15.0
    assert bld.height == 44.0
    assert len(bld.walkable_areas) == 2
    assert bld.exits[0].boundary == "bottom"
    bld.validate()


def test_open_hall_generator():
    """Verify OpenHall layout generation with pillar grids and multi-exits."""
    generator = OpenHallGenerator()
    cfg = OpenHallConfig(
        building_id="open_hall_test",
        width=50.0,
        height=35.0,
        pillar_rows=2,
        pillar_cols=3,
        pillar_size=(2.0, 2.0),
        pillar_margin=4.0,
        pillar_jitter=0.5,
        exit_boundaries=("left", "right", "bottom"),
        exit_width=3.0,
    )
    result = generator.generate(cfg, seed=42)
    assert result.success is True
    bld = result.building
    assert bld.width == 50.0
    assert bld.height == 35.0
    assert len(bld.walkable_areas) == 1
    assert len(bld.obstacles) == 6
    assert len(bld.exits) == 3

    # Verify all pillars are within margin bounds
    for obs in bld.obstacles:
        assert obs.bounds.left >= 4.0 - 0.5
        assert obs.bounds.right <= 50.0 - 4.0 + 0.5
        assert obs.bounds.top >= 4.0 - 0.5
        assert obs.bounds.bottom <= 35.0 - 4.0 + 0.5

    bld.validate()


def test_corridor_generator_straight():
    """Verify straight corridor layout generation."""
    generator = CorridorNetworkGenerator()
    cfg = CorridorNetworkConfig(
        building_id="corr_straight",
        spine_length=45.0,
        spine_width=3.5,
        junction_type="STRAIGHT",
        exit_width=2.5,
    )
    result = generator.generate(cfg, seed=77)
    assert result.success is True
    bld = result.building
    assert bld.width == 45.0
    assert bld.height == 3.5
    assert len(bld.walkable_areas) == 1
    assert len(bld.exits) == 2
    bld.validate()


def test_corridor_generator_t_junction():
    """Verify T-junction corridor layout generation."""
    generator = CorridorNetworkGenerator()
    cfg = CorridorNetworkConfig(
        building_id="corr_t_junction",
        spine_length=50.0,
        spine_width=3.0,
        junction_type="T_JUNCTION",
        branch_length=25.0,
        branch_width=3.0,
        branch_offset=25.0,
        exit_width=2.0,
    )
    result = generator.generate(cfg, seed=88)
    assert result.success is True
    bld = result.building
    assert bld.width == 50.0
    assert bld.height == 28.0
    assert len(bld.walkable_areas) == 2
    assert len(bld.doorways) == 1
    assert len(bld.exits) == 3
    bld.validate()


def test_corridor_generator_l_junction():
    """Verify L-junction corridor layout generation."""
    generator = CorridorNetworkGenerator()
    cfg = CorridorNetworkConfig(
        building_id="corr_l_junction",
        spine_length=35.0,
        spine_width=3.0,
        junction_type="L_JUNCTION",
        branch_length=20.0,
        branch_width=3.0,
        branch_offset=30.0,
        exit_width=2.0,
    )
    result = generator.generate(cfg, seed=99)
    assert result.success is True
    bld = result.building
    assert bld.width == 31.5  # b_x_end = 30.0 + 1.5
    assert bld.height == 23.0
    assert len(bld.walkable_areas) == 2
    assert len(bld.doorways) == 1
    assert len(bld.exits) == 2
    bld.validate()


# ---------------------------------------------------------------------------
# 4. Deterministic Seed & Reproducibility Tests
# ---------------------------------------------------------------------------


def test_seed_reproducibility_identical():
    """Assert identical seeds produce byte-for-byte identical building geometry."""
    generator = OpenHallGenerator()
    cfg = OpenHallConfig(
        building_id="seed_test",
        width=40.0,
        height=30.0,
        pillar_rows=2,
        pillar_cols=2,
        pillar_jitter=1.0,
    )
    res1 = generator.generate(cfg, seed=12345)
    res2 = generator.generate(cfg, seed=12345)

    dict1 = building_to_dict(res1.building)
    dict2 = building_to_dict(res2.building)

    assert json.dumps(dict1, sort_keys=True) == json.dumps(dict2, sort_keys=True)


def test_seed_variation_produces_distinct_geometry():
    """Assert different seeds produce distinct obstacle coordinates."""
    generator = OpenHallGenerator()
    cfg = OpenHallConfig(
        building_id="seed_diff",
        width=40.0,
        height=30.0,
        pillar_rows=2,
        pillar_cols=2,
        pillar_jitter=1.0,
    )
    res1 = generator.generate(cfg, seed=111)
    res2 = generator.generate(cfg, seed=999)

    obs1_coords = [(o.bounds.x, o.bounds.y) for o in res1.building.obstacles]
    obs2_coords = [(o.bounds.x, o.bounds.y) for o in res2.building.obstacles]

    assert obs1_coords != obs2_coords


# ---------------------------------------------------------------------------
# 5. Serialization Round-Trip Tests
# ---------------------------------------------------------------------------


def test_serialization_round_trip(tmp_path: Path):
    """Verify that generated buildings serialize and deserialize with full round-trip fidelity."""
    generators = [
        BottleneckGenerator().generate(BottleneckConfig("b_ser")),
        OpenHallGenerator().generate(OpenHallConfig("h_ser")),
        CorridorNetworkGenerator().generate(CorridorNetworkConfig("c_ser")),
    ]

    for res in generators:
        assert res.success is True
        orig = res.building
        file_path = tmp_path / f"{orig.id}.json"

        save_building(orig, file_path)
        reloaded = load_building(file_path)

        assert reloaded.id == orig.id
        assert reloaded.width == orig.width
        assert reloaded.height == orig.height
        assert len(reloaded.walkable_areas) == len(orig.walkable_areas)
        assert len(reloaded.walls) == len(orig.walls)
        assert len(reloaded.doorways) == len(orig.doorways)
        assert len(reloaded.exits) == len(orig.exits)
        assert len(reloaded.obstacles) == len(orig.obstacles)
        reloaded.validate()


# ---------------------------------------------------------------------------
# 6. Evacuation Reachability Validation Tests
# ---------------------------------------------------------------------------


def test_reachability_validator_all_families():
    """Verify that reachability validator passes on all generated layout families."""
    b_res = BottleneckGenerator().generate(BottleneckConfig("b_reach", constriction_width=1.5))
    h_res = OpenHallGenerator().generate(OpenHallConfig("h_reach"))
    c_res = CorridorNetworkGenerator().generate(CorridorNetworkConfig("c_reach"))

    for res in (b_res, h_res, c_res):
        report = EvacuationReachabilityValidator.validate_building(res.building, pedestrian_radius=0.25)
        assert report.is_reachable is True
        assert len(report.unreachable_areas) == 0
        assert len(report.errors) == 0


def test_reachability_validator_unreachable_case():
    """Verify that reachability validator detects an unreachable area when exits are closed."""
    b_res = BottleneckGenerator().generate(BottleneckConfig("b_blocked"))
    bld = b_res.building
    # Close all exits
    for ex in bld.exits:
        ex.is_open = False

    report = EvacuationReachabilityValidator.validate_building(bld)
    assert report.is_reachable is False
    assert len(report.errors) > 0


# ---------------------------------------------------------------------------
# 7. Simulation Integration Tests
# ---------------------------------------------------------------------------


def test_simulation_integration_bottleneck():
    """Instantiate SimulationEngine with generated Bottleneck and advance steps."""
    gen = BottleneckGenerator()
    cfg = BottleneckConfig("sim_bottleneck", room_width=15.0, room_height=15.0, constriction_width=1.2)
    res = gen.generate(cfg, seed=50)
    assert res.success is True

    # Place agent in origin room headed for exit_egress
    agent = PedestrianState(
        id="ped_001",
        position=Point(5.0, 7.5),
        current_area_id="room_origin",
        target_exit_id="exit_egress",
        preferred_speed=1.3,
        radius=0.25,
    )

    engine = SimulationEngine(
        building=res.building,
        registry=[agent],
        dt=0.1,
    )

    # Run for 50 steps
    engine.run_steps(50)
    assert engine.clock.step_count == 50
    snap = engine.latest_snapshot
    assert snap is not None
    assert snap.step_count == 48  # Observation interval = 0.4s (every 4 steps)
    # Pedestrian should have moved towards the doorway
    active_ped = next(p for p in snap.pedestrians if p.pedestrian_id == "ped_001")
    assert active_ped.x > 5.0  # Moved eastward


def test_simulation_integration_open_hall():
    """Instantiate SimulationEngine with generated OpenHall and advance steps."""
    gen = OpenHallGenerator()
    cfg = OpenHallConfig("sim_hall", width=30.0, height=20.0, pillar_rows=1, pillar_cols=2, exit_boundaries=("right",))
    res = gen.generate(cfg, seed=51)
    assert res.success is True

    agent = PedestrianState(
        id="ped_hall_1",
        position=Point(5.0, 10.0),
        current_area_id="hall_main",
        target_exit_id="exit_right",
        preferred_speed=1.2,
        radius=0.25,
    )

    engine = SimulationEngine(
        building=res.building,
        registry=[agent],
        dt=0.1,
    )

    engine.run_steps(40)
    snap = engine.latest_snapshot
    assert snap is not None
    assert snap.step_count == 40


def test_simulation_integration_corridor_t_junction():
    """Instantiate SimulationEngine with generated T-junction corridor and advance steps."""
    gen = CorridorNetworkGenerator()
    cfg = CorridorNetworkConfig("sim_corr", spine_length=30.0, spine_width=3.0, junction_type="T_JUNCTION", branch_offset=15.0)
    res = gen.generate(cfg, seed=52)
    assert res.success is True

    agent = PedestrianState(
        id="ped_corr_1",
        position=Point(5.0, 1.5),
        current_area_id="corridor_spine",
        target_exit_id="exit_east",
        preferred_speed=1.3,
        radius=0.25,
    )

    engine = SimulationEngine(
        building=res.building,
        registry=[agent],
        dt=0.1,
    )

    engine.run_steps(40)
    assert engine.clock.step_count == 40
    snap = engine.latest_snapshot
    assert snap is not None
    assert snap.step_count == 40


def test_bottleneck_invalid_exit_boundary_orientation():
    """Verify that exit_boundary is constrained by room orientation."""
    bad_cfg = BottleneckConfig("b_bad_exit", orientation="horizontal", exit_boundary="left")
    errors = bad_cfg.validate()
    assert any("invalid for horizontal orientation" in err for err in errors)


def test_open_hall_duplicate_exit_boundaries():
    """Verify that duplicate exit boundaries are detected and rejected."""
    bad_cfg = OpenHallConfig("h_dup", exit_boundaries=("left", "left"))
    errors = bad_cfg.validate()
    assert any("duplicate boundaries" in err for err in errors)


def test_edge_case_minimal_constriction():
    """Verify minimal valid 0.8m constriction passes validation and is navigable."""
    gen = BottleneckGenerator()
    cfg = BottleneckConfig("b_min", constriction_width=0.8, room_width=15.0, room_height=15.0)
    res = gen.generate(cfg)
    assert res.success is True
    res.building.validate()

    # Verify routing through 0.8m constriction
    report = EvacuationReachabilityValidator.validate_building(res.building, pedestrian_radius=0.25)
    assert report.is_reachable is True


def test_corridor_l_junction_turning_navigation():
    """Verify agent navigates around a 90-degree corner in an L-junction corridor."""
    gen = CorridorNetworkGenerator()
    cfg = CorridorNetworkConfig(
        "sim_l_turn",
        spine_length=30.0,
        spine_width=3.0,
        junction_type="L_JUNCTION",
        branch_length=15.0,
        branch_width=3.0,
        branch_offset=25.0,
    )
    res = gen.generate(cfg, seed=60)
    assert res.success is True

    # Place agent in branch moving towards West exit on spine
    agent = PedestrianState(
        id="ped_turn_1",
        position=Point(25.0, 10.0),
        current_area_id="corridor_branch",
        target_exit_id="exit_west",
        preferred_speed=1.3,
        radius=0.25,
    )

    engine = SimulationEngine(building=res.building, registry=[agent], dt=0.1)
    # Step simulation 60 ticks (6.0s)
    engine.run_steps(60)
    snap = engine.latest_snapshot
    ped = next(p for p in snap.pedestrians if p.pedestrian_id == "ped_turn_1")
    # Agent should have moved northward into spine (y < 10.0) and turned westward (x < 25.0)
    assert ped.y < 10.0
    assert ped.x < 25.0


def test_open_hall_dense_pillar_navigation():
    """Verify navigation in a dense pillar field avoids obstacles."""
    gen = OpenHallGenerator()
    cfg = OpenHallConfig(
        "dense_hall",
        width=40.0,
        height=30.0,
        pillar_rows=3,
        pillar_cols=3,
        pillar_size=(1.5, 1.5),
        pillar_margin=3.0,
        exit_boundaries=("right",),
    )
    res = gen.generate(cfg, seed=77)
    assert res.success is True
    assert len(res.building.obstacles) == 9

    # Agent navigates from left side to right exit
    agent = PedestrianState(
        id="ped_dense_1",
        position=Point(4.0, 15.0),
        current_area_id="hall_main",
        target_exit_id="exit_right",
        preferred_speed=1.3,
        radius=0.25,
    )

    engine = SimulationEngine(building=res.building, registry=[agent], dt=0.1)
    engine.run_steps(40)
    snap = engine.latest_snapshot
    ped = next(p for p in snap.pedestrians if p.pedestrian_id == "ped_dense_1")
    assert ped.x > 4.0  # Advanced towards exit without colliding


def test_invalid_configuration_generate_returns_failure_result():
    """Verify generator returns success=False and errors without raising unhandled exceptions."""
    gen = BottleneckGenerator()
    bad_cfg = BottleneckConfig("b_fail", constriction_width=0.4)  # Below 0.8m limit
    res = gen.generate(bad_cfg)
    assert res.success is False
    assert res.building is None
    assert len(res.errors) > 0
    assert any("below minimum clearance" in err for err in res.errors)


# ---------------------------------------------------------------------------
# 8. Multi-Room Layout Generation Tests
# ---------------------------------------------------------------------------


def test_multi_room_config_validation():
    """Verify MultiRoomConfig validation rules and constraints."""
    cfg = MultiRoomConfig(building_id="mr_valid", num_rooms=4, room_width=15.0, room_height=12.0)
    assert cfg.validate() == []

    # Flanking with odd room count must be rejected
    bad_odd = MultiRoomConfig(building_id="mr_bad", num_rooms=3, arrangement="flanking")
    assert any("must be an even positive integer" in err for err in bad_odd.validate())

    # Single-sided with odd room count is allowed
    valid_single_odd = MultiRoomConfig(building_id="mr_ok", num_rooms=3, arrangement="single_sided")
    assert valid_single_odd.validate() == []

    # Invalid arrangement
    bad_arr = MultiRoomConfig(building_id="mr_bad", arrangement="circular")
    assert any("arrangement" in err for err in bad_arr.validate())

    # Door width too small
    bad_door = MultiRoomConfig(building_id="mr_bad", door_width=0.5)
    assert any("below minimum clearance" in err for err in bad_door.validate())

    # Excessive door offset
    bad_offset = MultiRoomConfig(building_id="mr_bad", room_width=10.0, door_width=2.0, door_offset=10.0)
    assert any("door_offset" in err for err in bad_offset.validate())


def test_multi_room_generator_flanking_4_rooms():
    """Verify generation of 4-room flanking corridor layout."""
    gen = MultiRoomGenerator()
    cfg = MultiRoomConfig(
        building_id="mr_flank_4",
        num_rooms=4,
        room_width=20.0,
        room_height=14.0,
        corridor_width=3.0,
        arrangement="flanking",
        exit_boundaries=("left", "right"),
    )
    res = gen.generate(cfg, seed=123)
    assert res.success is True
    assert res.building is not None
    bld = res.building

    # Dimensions: 2 rooms wide (40m) x (14 + 3 + 14 = 31m)
    assert bld.width == 40.0
    assert bld.height == 31.0
    # Walkable areas: 4 rooms + 1 corridor = 5 areas
    assert len(bld.walkable_areas) == 5
    area_ids = {a.id for a in bld.walkable_areas}
    assert area_ids == {"room_n_1", "room_n_2", "room_s_1", "room_s_2", "corridor_main"}

    # 4 doorways connecting each room to corridor_main
    assert len(bld.doorways) == 4
    for door in bld.doorways:
        assert "corridor_main" in door.connected_area_ids

    # 2 corridor exits on left and right
    assert len(bld.exits) == 2
    for ex in bld.exits:
        assert ex.connected_area_id == "corridor_main"

    # Spawn regions present for all 4 rooms
    assert len(bld.spawn_regions) == 4
    sr_area_ids = {sr.walkable_area_id for sr in bld.spawn_regions}
    assert sr_area_ids == {"room_n_1", "room_n_2", "room_s_1", "room_s_2"}

    # Metadata attached to building
    assert bld.metadata["family_name"] == "MultiRoom"
    assert bld.metadata["parameters"]["num_rooms"] == 4

    bld.validate()


def test_multi_room_generator_flanking_6_rooms():
    """Verify generation of 6-room flanking layout (3 north, 3 south)."""
    gen = MultiRoomGenerator()
    cfg = MultiRoomConfig(
        building_id="mr_flank_6",
        num_rooms=6,
        room_width=15.0,
        room_height=10.0,
        corridor_width=3.0,
        arrangement="flanking",
    )
    res = gen.generate(cfg, seed=234)
    assert res.success is True
    bld = res.building

    # Width: 3 * 15 = 45m. Height: 10 + 3 + 10 = 23m
    assert bld.width == 45.0
    assert bld.height == 23.0
    assert len(bld.walkable_areas) == 7  # 6 rooms + 1 corridor
    assert len(bld.doorways) == 6
    assert len(bld.spawn_regions) == 6
    bld.validate()


def test_multi_room_generator_single_sided_3_rooms():
    """Verify single-sided arrangement with 3 rooms along a corridor."""
    gen = MultiRoomGenerator()
    cfg = MultiRoomConfig(
        building_id="mr_single_3",
        num_rooms=3,
        room_width=12.0,
        room_height=10.0,
        corridor_width=2.5,
        arrangement="single_sided",
        exit_boundaries=("left", "right", "bottom"),
    )
    res = gen.generate(cfg, seed=345)
    assert res.success is True
    bld = res.building

    # Width: 3 * 12 = 36m. Height: 10 + 2.5 = 12.5m
    assert bld.width == 36.0
    assert bld.height == 12.5
    assert len(bld.walkable_areas) == 4  # 3 rooms + 1 corridor
    assert len(bld.doorways) == 3
    assert len(bld.exits) == 3  # left, right, bottom
    bld.validate()


def test_multi_room_reachability_validator():
    """Verify EvacuationReachabilityValidator passes across flanking and single-sided multi-room layouts."""
    gen = MultiRoomGenerator()
    flank_cfg = MultiRoomConfig("mr_reach_flank", num_rooms=4, room_width=15.0, room_height=12.0)
    single_cfg = MultiRoomConfig("mr_reach_single", num_rooms=3, arrangement="single_sided")

    for cfg in (flank_cfg, single_cfg):
        res = gen.generate(cfg)
        assert res.success is True
        report = EvacuationReachabilityValidator.validate_building(res.building, pedestrian_radius=0.25)
        assert report.is_reachable is True
        assert len(report.unreachable_areas) == 0
        assert len(report.errors) == 0


def test_multi_room_seed_reproducibility():
    """Verify identical seeds produce byte-identical building JSON."""
    gen = MultiRoomGenerator()
    cfg = MultiRoomConfig("mr_seed", num_rooms=4, seed=42)

    res1 = gen.generate(cfg, seed=42)
    res2 = gen.generate(cfg, seed=42)

    dict1 = building_to_dict(res1.building)
    dict2 = building_to_dict(res2.building)

    # Exclude generated_at timestamp from metadata comparison
    dict1["metadata"].pop("generated_at", None)
    dict2["metadata"].pop("generated_at", None)
    assert json.dumps(dict1, sort_keys=True) == json.dumps(dict2, sort_keys=True)


def test_multi_room_simulation_stepping():
    """Verify SimulationEngine executes in generated MultiRoom layout with agent routing through doorway and corridor."""
    gen = MultiRoomGenerator()
    cfg = MultiRoomConfig("mr_sim", num_rooms=4, room_width=15.0, room_height=12.0, exit_boundaries=("right",))
    res = gen.generate(cfg, seed=777)
    assert res.success is True

    # Place agent in room_n_1 targeting exit_right
    agent = PedestrianState(
        id="ped_mr_1",
        position=Point(5.0, 5.0),
        current_area_id="room_n_1",
        target_exit_id="exit_right",
        preferred_speed=1.3,
        radius=0.25,
    )

    engine = SimulationEngine(building=res.building, registry=[agent], dt=0.1)
    # Advance 40 steps
    engine.run_steps(40)
    assert engine.clock.step_count == 40
    snap = engine.latest_snapshot
    assert snap is not None
    ped = next(p for p in snap.pedestrians if p.pedestrian_id == "ped_mr_1")
    # Agent should have moved southward towards doorway into corridor
    assert ped.y > 5.0


def test_multi_room_config_exit_boundaries_validation():
    """Verify MultiRoomConfig validates exit_boundaries per arrangement and catches invalid/duplicate boundaries."""
    # Flanking only allows left and right
    bad_flank_top = MultiRoomConfig("mr_bad", num_rooms=4, arrangement="flanking", exit_boundaries=("top",))
    assert any("invalid for flanking arrangement" in err for err in bad_flank_top.validate())

    bad_flank_bot = MultiRoomConfig("mr_bad", num_rooms=4, arrangement="flanking", exit_boundaries=("bottom",))
    assert any("invalid for flanking arrangement" in err for err in bad_flank_bot.validate())

    # Single-sided allows left, right, bottom, but rejects top
    bad_single_top = MultiRoomConfig("mr_bad", num_rooms=3, arrangement="single_sided", exit_boundaries=("top",))
    assert any("invalid for single_sided arrangement" in err for err in bad_single_top.validate())

    ok_single_bot = MultiRoomConfig("mr_ok", num_rooms=3, arrangement="single_sided", exit_boundaries=("bottom", "right"))
    assert ok_single_bot.validate() == []

    # Duplicate boundaries rejected
    dup_b = MultiRoomConfig("mr_dup", num_rooms=4, arrangement="flanking", exit_boundaries=("left", "left"))
    assert any("duplicate boundaries" in err for err in dup_b.validate())

    # Empty boundaries rejected
    empty_b = MultiRoomConfig("mr_emp", num_rooms=4, exit_boundaries=())
    assert any("cannot be empty" in err for err in empty_b.validate())


def test_multi_room_generator_minimum_counts():
    """Verify minimum room counts: 2 rooms in flanking, 1 room in single-sided."""
    gen = MultiRoomGenerator()

    # Minimum flanking: 2 rooms (1 north, 1 south)
    res_flank = gen.generate(MultiRoomConfig("mr_min_flank", num_rooms=2, room_width=15.0, room_height=12.0))
    assert res_flank.success is True
    b_flank = res_flank.building
    assert b_flank.width == 15.0
    assert b_flank.height == 27.0
    assert len(b_flank.walkable_areas) == 3  # 1 north + 1 south + 1 corridor
    assert len(b_flank.doorways) == 2
    assert len(b_flank.exits) == 2
    b_flank.validate()

    # Minimum single-sided: 1 room
    res_single = gen.generate(MultiRoomConfig("mr_min_single", num_rooms=1, room_width=12.0, room_height=10.0, arrangement="single_sided"))
    assert res_single.success is True
    b_single = res_single.building
    assert b_single.width == 12.0
    assert b_single.height == 13.0
    assert len(b_single.walkable_areas) == 2  # 1 room + 1 corridor
    assert len(b_single.doorways) == 1
    b_single.validate()


def test_multi_room_generator_flanking_8_rooms():
    """Verify practical larger count: 8-room flanking layout (4 north, 4 south)."""
    gen = MultiRoomGenerator()
    cfg = MultiRoomConfig("mr_flank_8", num_rooms=8, room_width=10.0, room_height=8.0, corridor_width=2.5)
    res = gen.generate(cfg, seed=888)
    assert res.success is True
    b = res.building
    assert b.width == 40.0  # 4 * 10
    assert b.height == 18.5  # 8 + 2.5 + 8
    assert len(b.walkable_areas) == 9  # 8 rooms + 1 corridor
    assert len(b.doorways) == 8
    assert len(b.spawn_regions) == 8
    assert len(b.exits) == 2
    b.validate()


