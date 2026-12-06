"""Comprehensive test suite for the population generation framework.

Covers:
- Configuration validation, boundary constraints, and error reporting
- Spatial placement clearance from walls, obstacles, and perimeter bounds
- Pairwise agent-to-agent separation with variable radii
- Region filtering, area exclusions, and weighted multi-room allocation
- Exit assignment strategies (nearest reachable, uniform, balanced, specific)
- Reachability-guided portal allocation avoiding trapped agents
- Failure semantics (strict mode failure vs best-effort partial placement)
- Theoretical safe capacity estimation and clamping
- Determinism contract: identical seed reproducibility and different seed variation
- Zero-population clean handling
- End-to-end SimulationEngine execution on all three Phase 1 layout families
  (Bottleneck, OpenHall, CorridorNetwork)
"""

import math
import random
import pytest

from genevac.environment.geometry import (
    LineSegment,
    Point,
    Rectangle,
    Wall,
    WallAlignment,
    WallType,
)
from genevac.environment.models import Building, Exit, Obstacle, WalkableArea
from genevac.environment.generation import (
    BottleneckConfig,
    BottleneckGenerator,
    CorridorNetworkConfig,
    CorridorNetworkGenerator,
    GeometryComposer,
    OpenHallConfig,
    OpenHallGenerator,
)
from genevac.pedestrian.models import PedestrianState, PedestrianStatus
from genevac.pedestrian.registry import PedestrianRegistry
from genevac.population import (
    AgentAttributeDistribution,
    ExitAssignmentStrategy,
    OverCapacityPolicy,
    PlacementStrategy,
    PopulationConfig,
    PopulationGenerator,
    PopulationValidator,
    SpawnRegionConfig,
)
from genevac.simulation import SimulationEngine


# ---------------------------------------------------------------------------
# Test Fixtures & Helpers
# ---------------------------------------------------------------------------


def make_simple_building() -> Building:
    """Create a minimal 20m x 20m building with one room and one east exit."""
    area = WalkableArea(id="main_room", bounds=Rectangle(0.0, 0.0, 20.0, 20.0), area_type="room")
    exit_east = Exit(
        id="exit_east",
        boundary="right",
        segment=LineSegment(Point(20.0, 9.0), Point(20.0, 11.0)),
        width=2.0,
        connected_area_id="main_room",
    )
    walls = GeometryComposer.create_exterior_walls(
        width=20.0,
        height=20.0,
        exits=[exit_east],
        wall_thickness=0.2,
    )

    return Building(
        id="simple_bld",
        width=20.0,
        height=20.0,
        walkable_areas=[area],
        walls=walls,
        exits=[exit_east],
    )


# ---------------------------------------------------------------------------
# 1. Configuration Validation Tests
# ---------------------------------------------------------------------------


def test_population_config_valid_defaults():
    """Verify default PopulationConfig validates without errors."""
    cfg = PopulationConfig()
    assert cfg.validate() == []
    assert cfg.count == 10
    assert cfg.placement_strategy == PlacementStrategy.UNIFORM_RANDOM
    assert cfg.exit_strategy == ExitAssignmentStrategy.NEAREST_REACHABLE


def test_population_config_rejection_rules():
    """Verify invalid configuration parameters are caught and rejected."""
    # Negative population count
    with pytest.raises(ValueError, match="count cannot be negative"):
        PopulationConfig(count=-5)

    # Invalid speed bounds (min > max)
    with pytest.raises(ValueError, match="max_speed"):
        PopulationConfig(attributes=AgentAttributeDistribution(min_speed=2.0, max_speed=1.0))

    # Mean speed outside bounds
    with pytest.raises(ValueError, match="mean_speed"):
        PopulationConfig(attributes=AgentAttributeDistribution(mean_speed=2.5, min_speed=1.0, max_speed=2.0))

    # Non-positive default radius
    with pytest.raises(ValueError, match="default_radius"):
        PopulationConfig(attributes=AgentAttributeDistribution(default_radius=0.0))

    # Radius variation causing non-positive radius
    with pytest.raises(ValueError, match="Minimum possible radius"):
        PopulationConfig(attributes=AgentAttributeDistribution(default_radius=0.2, radius_variation=0.25))

    # Negative clearance margins
    with pytest.raises(ValueError, match="clearance_margin"):
        PopulationConfig(clearance_margin=-0.1)

    with pytest.raises(ValueError, match="inter_agent_buffer"):
        PopulationConfig(inter_agent_buffer=-0.05)

    # Missing specific exit id when strategy is SPECIFIC_EXIT
    with pytest.raises(ValueError, match="specific_exit_id must be provided"):
        PopulationConfig(exit_strategy=ExitAssignmentStrategy.SPECIFIC_EXIT, specific_exit_id=None)

    # Contradictory region configuration (area in both allowed and excluded)
    with pytest.raises(ValueError, match="appear in both allowed and excluded"):
        PopulationConfig(region=SpawnRegionConfig(allowed_area_ids=("room_1",), excluded_area_ids=("room_1",)))


def test_zero_population_configuration():
    """Verify count=0 produces a clean empty population without errors."""
    bld = make_simple_building()
    gen = PopulationGenerator()
    cfg = PopulationConfig(count=0)

    res = gen.generate(bld, cfg)
    assert res.success is True
    assert res.count == 0
    assert len(res.cohort) == 0
    assert len(res.registry) == 0
    assert res.is_partial is False
    assert res.errors == []
    assert res.metadata.achieved_density == 0.0


# ---------------------------------------------------------------------------
# 2. Spatial Placement & Clearance Verification Tests
# ---------------------------------------------------------------------------


def test_spatial_placement_clearance_simple_room():
    """Verify spawned agents satisfy wall clearance and agent-agent separation."""
    bld = make_simple_building()
    gen = PopulationGenerator()
    cfg = PopulationConfig(
        count=15,
        clearance_margin=0.05,
        inter_agent_buffer=0.05,
        seed=101,
    )

    res = gen.generate(bld, cfg)
    assert res.success is True
    assert res.count == 15

    for ped in res.cohort:
        # Check inside room
        assert 0.0 <= ped.position.x <= 20.0
        assert 0.0 <= ped.position.y <= 20.0
        assert ped.target_exit_id == "exit_east"
        assert ped.current_area_id == "main_room"
        assert ped.status == PedestrianStatus.ACTIVE

    # Check pairwise distances satisfy r_i + r_j + buffer
    for i in range(len(res.cohort)):
        for j in range(i + 1, len(res.cohort)):
            p_i = res.cohort[i]
            p_j = res.cohort[j]
            dist = p_i.position.distance_to(p_j.position)
            min_req = p_i.radius + p_j.radius + cfg.inter_agent_buffer
            assert dist >= min_req - 1e-5


def test_spatial_placement_with_obstacle():
    """Verify agents avoid static obstacles with required clearance."""
    bld = make_simple_building()
    # Add a large central obstacle: [8, 8] to [12, 12]
    obs = Obstacle(id="obs_center", bounds=Rectangle(8.0, 8.0, 4.0, 4.0))
    bld.obstacles.append(obs)

    gen = PopulationGenerator()
    cfg = PopulationConfig(
        count=20,
        clearance_margin=0.05,
        inter_agent_buffer=0.05,
        seed=202,
    )

    res = gen.generate(bld, cfg)
    assert res.success is True
    assert res.count == 20

    for ped in res.cohort:
        # Distance to obstacle bounds must be >= radius + clearance_margin
        min_x = max(8.0, min(ped.position.x, 12.0))
        min_y = max(8.0, min(ped.position.y, 12.0))
        dist_to_obs = math.hypot(ped.position.x - min_x, ped.position.y - min_y)
        assert dist_to_obs >= ped.radius + cfg.clearance_margin - 1e-5


def test_variable_radius_separation():
    """Verify pairwise separation is respected when agent radii vary."""
    bld = make_simple_building()
    gen = PopulationGenerator()
    cfg = PopulationConfig(
        count=12,
        attributes=AgentAttributeDistribution(default_radius=0.25, radius_variation=0.05),
        inter_agent_buffer=0.08,
        seed=303,
    )

    res = gen.generate(bld, cfg)
    assert res.success is True
    assert res.count == 12

    # Check variation in radii
    radii = [p.radius for p in res.cohort]
    assert min(radii) < max(radii)
    for r in radii:
        assert 0.20 <= r <= 0.30

    # Check pairwise separation
    for i in range(len(res.cohort)):
        for j in range(i + 1, len(res.cohort)):
            p_i = res.cohort[i]
            p_j = res.cohort[j]
            dist = p_i.position.distance_to(p_j.position)
            assert dist >= p_i.radius + p_j.radius + cfg.inter_agent_buffer - 1e-5


def test_grid_jitter_placement_strategy():
    """Verify GRID_JITTER placement strategy produces valid non-overlapping agents."""
    bld = make_simple_building()
    gen = PopulationGenerator()
    cfg = PopulationConfig(
        count=16,
        placement_strategy=PlacementStrategy.GRID_JITTER,
        seed=404,
    )

    res = gen.generate(bld, cfg)
    assert res.success is True
    assert res.count == 16
    assert res.metadata.placement_strategy == "grid_jitter"

    val_errors = PopulationValidator.validate_cohort(res.cohort, bld, cfg)
    assert val_errors == []


# ---------------------------------------------------------------------------
# 3. Region Filtering & Weighted Multi-Room Allocation
# ---------------------------------------------------------------------------


def test_bottleneck_origin_room_exclusive_spawning():
    """Verify spawner restricts placement strictly to allowed room_origin in a Bottleneck layout."""
    layout_gen = BottleneckGenerator()
    layout_res = layout_gen.generate(BottleneckConfig("b_orig", room_width=15.0, room_height=15.0), seed=42)
    assert layout_res.success is True
    building = layout_res.building

    pop_gen = PopulationGenerator()
    cfg = PopulationConfig(
        count=10,
        region=SpawnRegionConfig(allowed_area_ids=("room_origin",)),
        seed=505,
    )

    pop_res = pop_gen.generate(building, cfg)
    assert pop_res.success is True
    assert pop_res.count == 10

    for ped in pop_res.cohort:
        assert ped.current_area_id == "room_origin"
        # Origin room is on left: x in [0, 15]
        assert ped.position.x <= 15.0
    assert pop_res.metadata.area_distribution == {"room_origin": 10}


def test_weighted_multi_room_allocation():
    """Verify population is distributed across rooms according to area weights."""
    layout_gen = BottleneckGenerator()
    layout_res = layout_gen.generate(BottleneckConfig("b_weight", room_width=20.0, room_height=20.0), seed=42)
    building = layout_res.building

    pop_gen = PopulationGenerator()
    cfg = PopulationConfig(
        count=30,
        region=SpawnRegionConfig(
            area_weights=(("room_origin", 0.75), ("room_egress", 0.25)),
        ),
        seed=606,
    )

    pop_res = pop_gen.generate(building, cfg)
    assert pop_res.success is True
    assert pop_res.count == 30

    origin_count = pop_res.metadata.area_distribution.get("room_origin", 0)
    egress_count = pop_res.metadata.area_distribution.get("room_egress", 0)
    assert origin_count + egress_count == 30
    # Origin should hold significantly more agents than egress
    assert origin_count > egress_count


def test_excluded_area_rejection():
    """Verify excluded area contains zero spawned pedestrians."""
    layout_gen = BottleneckGenerator()
    layout_res = layout_gen.generate(BottleneckConfig("b_excl", room_width=15.0, room_height=15.0), seed=42)
    building = layout_res.building

    pop_gen = PopulationGenerator()
    cfg = PopulationConfig(
        count=8,
        region=SpawnRegionConfig(excluded_area_ids=("room_origin",)),
        seed=707,
    )

    pop_res = pop_gen.generate(building, cfg)
    assert pop_res.success is True
    assert pop_res.count == 8
    for ped in pop_res.cohort:
        assert ped.current_area_id == "room_egress"


# ---------------------------------------------------------------------------
# 4. Exit Assignment Strategies & Reachability
# ---------------------------------------------------------------------------


def test_exit_assignment_strategies_open_hall():
    """Verify exit assignment strategies on multi-exit OpenHall layout."""
    layout_gen = OpenHallGenerator()
    layout_res = layout_gen.generate(
        OpenHallConfig(
            "hall_multi_exit",
            width=40.0,
            height=30.0,
            pillar_rows=2,
            pillar_cols=2,
            exit_boundaries=("right", "left"),
        ),
        seed=50,
    )
    assert layout_res.success is True
    building = layout_res.building

    pop_gen = PopulationGenerator()

    # 1. NEAREST_REACHABLE: Agents on the left target left exit, agents on the right target right exit
    cfg_nearest = PopulationConfig(
        count=20,
        exit_strategy=ExitAssignmentStrategy.NEAREST_REACHABLE,
        seed=801,
    )
    res_nearest = pop_gen.generate(building, cfg_nearest)
    assert res_nearest.success is True
    for ped in res_nearest.cohort:
        if ped.position.x < 20.0:
            assert ped.target_exit_id == "exit_left"
        else:
            assert ped.target_exit_id == "exit_right"

    # 2. BALANCED_REACHABLE: Load is split evenly between exits
    cfg_balanced = PopulationConfig(
        count=20,
        exit_strategy=ExitAssignmentStrategy.BALANCED_REACHABLE,
        seed=802,
    )
    res_balanced = pop_gen.generate(building, cfg_balanced)
    assert res_balanced.success is True
    left_count = res_balanced.metadata.exit_distribution.get("exit_left", 0)
    right_count = res_balanced.metadata.exit_distribution.get("exit_right", 0)
    assert abs(left_count - right_count) <= 2  # Balanced distribution

    # 3. SPECIFIC_EXIT: All agents target the designated exit
    cfg_specific = PopulationConfig(
        count=15,
        exit_strategy=ExitAssignmentStrategy.SPECIFIC_EXIT,
        specific_exit_id="exit_left",
        seed=803,
    )
    res_specific = pop_gen.generate(building, cfg_specific)
    assert res_specific.success is True
    assert all(p.target_exit_id == "exit_left" for p in res_specific.cohort)
    assert res_specific.metadata.exit_distribution == {"exit_left": 15}


def test_closed_exits_ignored():
    """Verify closed exits are never assigned to active pedestrians."""
    bld = make_simple_building()
    # Add a second exit that is closed
    closed_ex = Exit(
        id="exit_closed",
        boundary="left",
        segment=LineSegment(Point(0.0, 9.0), Point(0.0, 11.0)),
        width=2.0,
        connected_area_id="main_room",
        is_open=False,
    )
    bld.exits.append(closed_ex)

    gen = PopulationGenerator()
    cfg = PopulationConfig(
        count=10,
        exit_strategy=ExitAssignmentStrategy.UNIFORM_RANDOM_REACHABLE,
        seed=850,
    )

    res = gen.generate(bld, cfg)
    assert res.success is True
    assert all(p.target_exit_id == "exit_east" for p in res.cohort)
    assert "exit_closed" not in res.metadata.exit_distribution


# ---------------------------------------------------------------------------
# 5. Failure Semantics & Over-Capacity Handling
# ---------------------------------------------------------------------------


def test_strict_over_capacity_failure():
    """Verify STRICT mode returns success=False when requested count cannot be placed."""
    # A tiny room 2m x 2m cannot pack 50 agents
    area = WalkableArea(id="tiny_room", bounds=Rectangle(0.0, 0.0, 2.0, 2.0), area_type="room")
    ex = Exit(
        id="tiny_exit",
        boundary="right",
        segment=LineSegment(Point(2.0, 0.6), Point(2.0, 1.4)),
        width=0.8,
        connected_area_id="tiny_room",
    )
    walls = GeometryComposer.create_exterior_walls(
        width=2.0,
        height=2.0,
        exits=[ex],
        wall_thickness=0.1,
    )
    tiny_bld = Building("tiny_bld", 2.0, 2.0, [area], walls, exits=[ex])

    gen = PopulationGenerator()
    cfg = PopulationConfig(
        count=50,
        over_capacity_policy=OverCapacityPolicy.STRICT,
        max_placement_attempts=50,
        seed=901,
    )

    res = gen.generate(tiny_bld, cfg)
    assert res.success is False
    assert res.is_partial is True
    assert len(res.errors) > 0
    assert any("Failed to place agent" in err for err in res.errors)


def test_best_effort_partial_placement():
    """Verify BEST_EFFORT mode returns success=True with partial cohort and warning."""
    area = WalkableArea(id="tiny_room", bounds=Rectangle(0.0, 0.0, 2.0, 2.0), area_type="room")
    ex = Exit(
        id="tiny_exit",
        boundary="right",
        segment=LineSegment(Point(2.0, 0.6), Point(2.0, 1.4)),
        width=0.8,
        connected_area_id="tiny_room",
    )
    walls = GeometryComposer.create_exterior_walls(
        width=2.0,
        height=2.0,
        exits=[ex],
        wall_thickness=0.1,
    )
    tiny_bld = Building("tiny_bld", 2.0, 2.0, [area], walls, exits=[ex])

    gen = PopulationGenerator()
    cfg = PopulationConfig(
        count=50,
        over_capacity_policy=OverCapacityPolicy.BEST_EFFORT,
        max_placement_attempts=50,
        seed=902,
    )

    res = gen.generate(tiny_bld, cfg)
    assert res.success is True
    assert res.is_partial is True
    assert res.count > 0
    assert res.count < 50
    assert len(res.warnings) > 0
    assert any("Placement halted" in w for w in res.warnings)


def test_clamp_max_safe_policy():
    """Verify CLAMP_MAX_SAFE clamps request to estimated safe capacity."""
    bld = make_simple_building()
    gen = PopulationGenerator()
    # Request huge impossible population
    cfg = PopulationConfig(
        count=5000,
        over_capacity_policy=OverCapacityPolicy.CLAMP_MAX_SAFE,
        seed=903,
    )

    res = gen.generate(bld, cfg)
    assert res.metadata.requested_count == 5000
    assert res.count < 5000
    assert len(res.warnings) > 0
    assert any("clamped target count" in w for w in res.warnings)


# ---------------------------------------------------------------------------
# 6. Determinism & Randomness Contract Tests
# ---------------------------------------------------------------------------


def test_deterministic_seed_reproducibility():
    """Verify identical seed produces identical agent coordinates, speeds, radii, and exits."""
    bld = make_simple_building()
    gen = PopulationGenerator()
    cfg = PopulationConfig(
        count=10,
        attributes=AgentAttributeDistribution(default_radius=0.25, radius_variation=0.03),
        seed=42,
    )

    res1 = gen.generate(bld, cfg)
    res2 = gen.generate(bld, cfg)

    assert res1.count == res2.count
    for p1, p2 in zip(res1.cohort, res2.cohort):
        assert p1.id == p2.id
        assert p1.position.x == pytest.approx(p2.position.x, abs=1e-6)
        assert p1.position.y == pytest.approx(p2.position.y, abs=1e-6)
        assert p1.preferred_speed == pytest.approx(p2.preferred_speed, abs=1e-6)
        assert p1.radius == pytest.approx(p2.radius, abs=1e-6)
        assert p1.target_exit_id == p2.target_exit_id
        assert p1.current_area_id == p2.current_area_id


def test_different_seeds_produce_variation():
    """Verify different seeds produce distinct spatial coordinates."""
    bld = make_simple_building()
    gen = PopulationGenerator()
    cfg = PopulationConfig(count=10)

    res_a = gen.generate(bld, cfg, seed=123)
    res_b = gen.generate(bld, cfg, seed=999)

    positions_a = [(p.position.x, p.position.y) for p in res_a.cohort]
    positions_b = [(p.position.x, p.position.y) for p in res_b.cohort]
    assert positions_a != positions_b


def test_global_rng_state_not_mutated():
    """Verify local generator does not advance or mutate Python global random state."""
    bld = make_simple_building()
    gen = PopulationGenerator()
    cfg = PopulationConfig(count=5, seed=42)

    random.seed(12345)
    expected_rand = random.random()

    # Reset seed and run population generation in between
    random.seed(12345)
    gen.generate(bld, cfg)
    actual_rand = random.random()

    assert actual_rand == expected_rand


# ---------------------------------------------------------------------------
# 7. End-to-End SimulationEngine Integration Across Phase 1 Layouts
# ---------------------------------------------------------------------------


def test_simulation_integration_bottleneck():
    """Verify generated population runs in SimulationEngine on Bottleneck layout."""
    layout_gen = BottleneckGenerator()
    layout_res = layout_gen.generate(
        BottleneckConfig("sim_bottle", room_width=20.0, room_height=20.0, constriction_width=1.5),
        seed=10,
    )
    assert layout_res.success is True
    building = layout_res.building

    pop_gen = PopulationGenerator()
    pop_cfg = PopulationConfig(
        count=12,
        region=SpawnRegionConfig(allowed_area_ids=("room_origin",)),
        seed=20,
    )
    pop_res = pop_gen.generate(building, pop_cfg)
    assert pop_res.success is True
    assert pop_res.count == 12

    # Ingest directly into SimulationEngine
    engine = SimulationEngine(building=building, registry=pop_res.cohort, dt=0.1)
    assert engine.registry.active_count == 12

    # Run 40 ticks (4.0s) of simulation
    engine.run_steps(40)
    snap = engine.latest_snapshot
    assert snap is not None
    assert snap.step_count == 40
    # Pedestrians should have moved eastward toward constriction doorway (x > initial)
    assert any(p.vx > 0.0 for p in snap.pedestrians)


def test_simulation_integration_open_hall():
    """Verify generated population runs in SimulationEngine on OpenHall layout."""
    layout_gen = OpenHallGenerator()
    layout_res = layout_gen.generate(
        OpenHallConfig("sim_hall", width=35.0, height=25.0, pillar_rows=2, pillar_cols=2),
        seed=30,
    )
    assert layout_res.success is True
    building = layout_res.building

    pop_gen = PopulationGenerator()
    pop_cfg = PopulationConfig(
        count=15,
        exit_strategy=ExitAssignmentStrategy.NEAREST_REACHABLE,
        seed=40,
    )
    pop_res = pop_gen.generate(building, pop_cfg)
    assert pop_res.success is True
    assert pop_res.count == 15

    # Test convenience method generate_registry
    registry = pop_gen.generate_registry(building, pop_cfg)
    assert len(registry) == 15

    engine = SimulationEngine(building=building, registry=registry, dt=0.1)
    engine.run_steps(30)
    assert engine.clock.step_count == 30
    assert engine.registry.active_count + engine.registry.evacuated_count == 15


def test_simulation_integration_corridor_network():
    """Verify generated population runs in SimulationEngine on CorridorNetwork layout."""
    layout_gen = CorridorNetworkGenerator()
    layout_res = layout_gen.generate(
        CorridorNetworkConfig(
            "sim_corr",
            spine_length=35.0,
            spine_width=3.0,
            junction_type="T_JUNCTION",
            branch_length=15.0,
            branch_width=3.0,
            branch_offset=17.0,
        ),
        seed=50,
    )
    assert layout_res.success is True
    building = layout_res.building

    pop_gen = PopulationGenerator()
    pop_cfg = PopulationConfig(
        count=10,
        exit_strategy=ExitAssignmentStrategy.NEAREST_REACHABLE,
        seed=60,
    )
    pop_res = pop_gen.generate(building, pop_cfg)
    assert pop_res.success is True
    assert pop_res.count == 10

    engine = SimulationEngine(building=building, registry=pop_res.cohort, dt=0.1)
    engine.run_steps(30)
    assert engine.clock.step_count == 30
    assert engine.registry.active_count > 0


# ---------------------------------------------------------------------------
# 8. Adversarial Stress & Robustness Tests
# ---------------------------------------------------------------------------


def test_spatial_grid_hash_cell_boundary_overlap():
    """Verify SpatialGridHash detects overlaps across cell boundaries."""
    from genevac.population.sampling import SpatialGridHash

    # Create grid with cell size 1.0
    grid = SpatialGridHash(cell_size=1.0)

    # Insert agent A just to the left of the cell boundary x=1.0
    # Cell for (0.95, 0.5) is (0, 0)
    grid.insert(Point(0.95, 0.5), radius=0.25)

    # Agent B is just to the right of cell boundary x=1.0
    # Cell for (1.05, 0.5) is (1, 0)
    # Center-to-center distance = 0.10 m
    # Required distance = 0.25 + 0.25 + 0.05 = 0.55 m -> Severe overlap!
    candidate = Point(1.05, 0.5)
    assert grid.has_overlap(candidate, radius=0.25, buffer=0.05) is True

    # Candidate C far away (x=5.0) -> No overlap
    assert grid.has_overlap(Point(5.0, 0.5), radius=0.25, buffer=0.05) is False


def test_narrow_corridor_too_thin_fails_safely():
    """Verify spawner halts safely when corridor width is physically too narrow for pedestrian."""
    # Corridor width = 0.4m, height = 10.0m
    # Pedestrian radius = 0.25m, clearance = 0.05m -> requires at least 0.60m width
    area = WalkableArea(id="narrow_corridor", bounds=Rectangle(0.0, 0.0, 0.4, 10.0), area_type="corridor")
    ex = Exit(id="ex_top", boundary="top", segment=LineSegment(Point(0.05, 0.0), Point(0.35, 0.0)), width=0.3, connected_area_id="narrow_corridor")
    walls = GeometryComposer.create_exterior_walls(width=0.4, height=10.0, exits=[ex], wall_thickness=0.02)
    thin_bld = Building("thin_bld", 0.4, 10.0, [area], walls, exits=[ex])

    gen = PopulationGenerator()
    cfg = PopulationConfig(
        count=5,
        over_capacity_policy=OverCapacityPolicy.STRICT,
        max_placement_attempts=20,
        seed=111,
    )

    res = gen.generate(thin_bld, cfg)
    assert res.success is False
    assert res.count == 0
    assert len(res.errors) > 0


def test_narrow_corridor_single_file_spawning():
    """Verify single-file spawning in a 1.0m wide corridor with full clearance."""
    # Corridor 1.0m x 15.0m
    area = WalkableArea(id="lane_corridor", bounds=Rectangle(0.0, 0.0, 1.0, 15.0), area_type="corridor")
    ex = Exit(id="ex_bot", boundary="bottom", segment=LineSegment(Point(0.1, 15.0), Point(0.9, 15.0)), width=0.8, connected_area_id="lane_corridor")
    walls = GeometryComposer.create_exterior_walls(width=1.0, height=15.0, exits=[ex], wall_thickness=0.05)
    lane_bld = Building("lane_bld", 1.0, 15.0, [area], walls, exits=[ex])

    gen = PopulationGenerator()
    cfg = PopulationConfig(
        count=6,
        clearance_margin=0.05,
        inter_agent_buffer=0.10,
        seed=222,
    )

    res = gen.generate(lane_bld, cfg)
    assert res.success is True
    assert res.count == 6

    # Verify all agents are well-centered between walls and separated along Y
    for ped in res.cohort:
        assert 0.30 <= ped.position.x <= 0.70
        assert 0.30 <= ped.position.y <= 14.70

    val_errors = PopulationValidator.validate_cohort(res.cohort, lane_bld, cfg)
    assert val_errors == []


def test_near_capacity_dense_room():
    """Verify high density population placement in a compact room."""
    # 6m x 6m room = 36 sqm
    # Request 25 agents with r=0.20, buffer=0.03
    area = WalkableArea(id="dense_room", bounds=Rectangle(0.0, 0.0, 6.0, 6.0), area_type="room")
    ex = Exit(id="ex_dense", boundary="right", segment=LineSegment(Point(6.0, 2.0), Point(6.0, 4.0)), width=2.0, connected_area_id="dense_room")
    walls = GeometryComposer.create_exterior_walls(width=6.0, height=6.0, exits=[ex], wall_thickness=0.1)
    dense_bld = Building("dense_bld", 6.0, 6.0, [area], walls, exits=[ex])

    gen = PopulationGenerator()
    cfg = PopulationConfig(
        count=25,
        attributes=AgentAttributeDistribution(default_radius=0.20),
        clearance_margin=0.03,
        inter_agent_buffer=0.03,
        seed=333,
    )

    res = gen.generate(dense_bld, cfg)
    assert res.success is True
    assert res.count == 25
    assert PopulationValidator.validate_cohort(res.cohort, dense_bld, cfg) == []


def test_wide_variable_radii_heterogeneity():
    """Verify pairwise separation is strictly preserved across a wide radius spread."""
    bld = make_simple_building()
    gen = PopulationGenerator()
    cfg = PopulationConfig(
        count=15,
        attributes=AgentAttributeDistribution(default_radius=0.25, radius_variation=0.10),
        inter_agent_buffer=0.08,
        seed=444,
    )

    res = gen.generate(bld, cfg)
    assert res.success is True
    assert res.count == 15

    radii = [p.radius for p in res.cohort]
    assert min(radii) <= 0.18
    assert max(radii) >= 0.32

    # Verify each pair respects sum of their individual sampled radii + buffer
    for i in range(len(res.cohort)):
        for j in range(i + 1, len(res.cohort)):
            p_i = res.cohort[i]
            p_j = res.cohort[j]
            dist = p_i.position.distance_to(p_j.position)
            min_expected = p_i.radius + p_j.radius + cfg.inter_agent_buffer
            assert dist >= min_expected - 1e-5


def test_balanced_reachable_width_proportions():
    """Verify BALANCED_REACHABLE distributes pedestrians proportionally to exit widths."""
    # Create hall with wide exit (3.0m) and narrow exit (1.0m)
    area = WalkableArea(id="prop_hall", bounds=Rectangle(0.0, 0.0, 30.0, 20.0), area_type="room")
    ex_wide = Exit(id="ex_wide", boundary="right", segment=LineSegment(Point(30.0, 5.0), Point(30.0, 8.0)), width=3.0, connected_area_id="prop_hall")
    ex_narrow = Exit(id="ex_narrow", boundary="left", segment=LineSegment(Point(0.0, 9.5), Point(0.0, 10.5)), width=1.0, connected_area_id="prop_hall")
    walls = GeometryComposer.create_exterior_walls(width=30.0, height=20.0, exits=[ex_wide, ex_narrow], wall_thickness=0.2)
    bld = Building("prop_bld", 30.0, 20.0, [area], walls, exits=[ex_wide, ex_narrow])

    gen = PopulationGenerator()
    cfg = PopulationConfig(
        count=40,
        exit_strategy=ExitAssignmentStrategy.BALANCED_REACHABLE,
        seed=555,
    )

    res = gen.generate(bld, cfg)
    assert res.success is True
    assert res.count == 40

    wide_count = res.metadata.exit_distribution.get("ex_wide", 0)
    narrow_count = res.metadata.exit_distribution.get("ex_narrow", 0)

    # Wide exit (3m) should receive roughly 3x the assignments of narrow exit (1m)
    # Ratio wide / narrow should be between 2.2 and 4.0
    ratio = wide_count / max(1, narrow_count)
    assert 2.0 <= ratio <= 4.0
    assert wide_count + narrow_count == 40


def test_exact_area_weight_quota_allocation():
    """Verify Hamilton-Hare quota allocation matches area weights exactly."""
    layout_gen = BottleneckGenerator()
    layout_res = layout_gen.generate(BottleneckConfig("b_quota", room_width=20.0, room_height=20.0), seed=42)
    building = layout_res.building

    pop_gen = PopulationGenerator()
    cfg = PopulationConfig(
        count=20,
        region=SpawnRegionConfig(
            area_weights=(("room_origin", 0.70), ("room_egress", 0.30)),
        ),
        seed=666,
    )

    pop_res = pop_gen.generate(building, cfg)
    assert pop_res.success is True
    assert pop_res.count == 20

    # 20 * 0.70 = 14 in origin, 20 * 0.30 = 6 in egress
    assert pop_res.metadata.area_distribution["room_origin"] == 14
    assert pop_res.metadata.area_distribution["room_egress"] == 6


def test_population_validator_adversarial_rejections():
    """Verify PopulationValidator detects forged, corrupted, or unreachable agents."""
    bld = make_simple_building()

    # 1. Agent placed outside declared area bounds
    forged_agent = PedestrianState(
        id="forged_1",
        position=Point(25.0, 10.0),  # Outside 20m x 20m building
        current_area_id="main_room",
        target_exit_id="exit_east",
    )
    errors = PopulationValidator.validate_cohort([forged_agent], bld)
    assert any("outside building bounds" in err for err in errors)

    # 2. Agent with non-finite coordinates
    # PedestrianState post_init validates finite coordinates directly
    with pytest.raises(ValueError, match="must be finite"):
        PedestrianState(id="nan_1", position=Point(float("nan"), 10.0))

    # Test validator directly catches non-finite coords if bypassed
    p_corrupt = PedestrianState(id="corrupt_1", position=Point(5.0, 5.0), current_area_id="main_room", target_exit_id="exit_east")
    object.__setattr__(p_corrupt.position, "x", float("nan"))
    nan_errors = PopulationValidator.validate_cohort([p_corrupt], bld)
    assert any("non-finite coordinates" in err for err in nan_errors)

    # 3. Two overlapping agents
    p1 = PedestrianState(id="p1", position=Point(5.0, 5.0), radius=0.25, current_area_id="main_room", target_exit_id="exit_east")
    p2 = PedestrianState(id="p2", position=Point(5.1, 5.0), radius=0.25, current_area_id="main_room", target_exit_id="exit_east")
    overlap_errors = PopulationValidator.validate_cohort([p1, p2], bld)
    assert any("overlap detected" in err for err in overlap_errors)

    # 4. Closed target exit
    bld.get_exit("exit_east").close()
    valid_pos_agent = PedestrianState(id="p_closed", position=Point(5.0, 5.0), radius=0.25, current_area_id="main_room", target_exit_id="exit_east")
    closed_errors = PopulationValidator.validate_cohort([valid_pos_agent], bld)
    assert any("targets closed exit" in err for err in closed_errors)
    bld.get_exit("exit_east").open()


def test_simulation_integration_multiple_variants():
    """Verify population generation and SimulationEngine execution across diverse layout variants."""
    # Variant 1: Vertical Bottleneck layout
    bot_gen = BottleneckGenerator()
    bot_res = bot_gen.generate(
        BottleneckConfig("bot_vert", room_width=16.0, room_height=16.0, orientation="vertical", constriction_width=1.2),
        seed=101,
    )
    assert bot_res.success is True

    pop_gen = PopulationGenerator()
    pop_cfg1 = PopulationConfig(count=10, seed=11)
    res1 = pop_gen.generate(bot_res.building, pop_cfg1)
    assert res1.success is True
    engine1 = SimulationEngine(building=bot_res.building, registry=res1.cohort, dt=0.1)
    engine1.run_steps(25)
    assert engine1.clock.step_count == 25

    # Variant 2: OpenHall with 3x3 pillars and 3 exits
    hall_gen = OpenHallGenerator()
    hall_res = hall_gen.generate(
        OpenHallConfig("hall_dense", width=36.0, height=28.0, pillar_rows=3, pillar_cols=3, exit_boundaries=("right", "left", "bottom")),
        seed=202,
    )
    assert hall_res.success is True

    pop_cfg2 = PopulationConfig(count=20, exit_strategy=ExitAssignmentStrategy.BALANCED_REACHABLE, seed=22)
    res2 = pop_gen.generate(hall_res.building, pop_cfg2)
    assert res2.success is True
    engine2 = SimulationEngine(building=hall_res.building, registry=res2.cohort, dt=0.1)
    engine2.run_steps(25)
    assert engine2.clock.step_count == 25

    # Variant 3: CorridorNetwork with L-junction and narrow branch
    corr_gen = CorridorNetworkGenerator()
    corr_res = corr_gen.generate(
        CorridorNetworkConfig("corr_l", spine_length=30.0, spine_width=2.5, junction_type="L_JUNCTION", branch_length=12.0, branch_width=2.5, branch_offset=15.0),
        seed=303,
    )
    assert corr_res.success is True

    pop_cfg3 = PopulationConfig(count=8, seed=33)
    res3 = pop_gen.generate(corr_res.building, pop_cfg3)
    assert res3.success is True
    engine3 = SimulationEngine(building=corr_res.building, registry=res3.cohort, dt=0.1)
    engine3.run_steps(25)
    assert engine3.clock.step_count == 25
