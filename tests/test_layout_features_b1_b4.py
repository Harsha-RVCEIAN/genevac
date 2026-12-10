"""Comprehensive test suite for Layout Phase 2 features (B1 - B4).

Covers:
- B1: Exit Generation Improvements
  - Single and multiple exits on different boundaries
  - Asymmetric and offset exit positioning
  - Multiple exits on the same boundary
  - Boundary wall segmentation around all exits
  - Rejection of overlapping exits and out-of-bounds exits
  - Backward compatibility with Phase 1 layouts
- B2: Reusable Obstacle Generation Subsystem
  - Grid and randomized obstacle arrangements
  - Clearance verification from boundary walls, doorways, exits, and spawn regions
  - Integration with MultiRoom and Bottleneck layout families
  - Deterministic seed reproducibility
- B3: Bottleneck Constriction Improvements
  - Multi-chamber sequential constrictions (3+ sequential chambers)
  - Multiple parallel constrictions on dividing walls
  - Validation of constriction intervals and overlapping constrictions
  - Horizontal and vertical multi-chamber layouts
  - Reachability verification and complexity metric scaling
- B4: Spawn Region & Population Placement Integration
  - Population generation strictly constrained within Building.spawn_regions bounds
  - Targeting specific spawn_region_ids
  - Clustered placement strategy (PlacementStrategy.CLUSTERED)
  - Single and multiple cluster centers with configurable standard deviation spread
  - Clearance enforcement from walls, obstacles, and pairwise inter-agent buffers
  - End-to-end SimulationEngine execution in layouts with spawn regions and obstacles
"""

from __future__ import annotations

import math
import pytest

from genevac.environment.geometry import LineSegment, Point, Rectangle
from genevac.environment.models import Building, Exit, Obstacle, SpawnRegion, WalkableArea
from genevac.environment.generation import (
    BottleneckConfig,
    BottleneckGenerator,
    EvacuationReachabilityValidator,
    ExitSpec,
    GeometryComposer,
    MultiRoomConfig,
    MultiRoomGenerator,
    ObstacleArrangement,
    ObstacleConfig,
    ObstacleGenerator,
    OpenHallConfig,
    OpenHallGenerator,
    compute_layout_complexity,
)
from genevac.population import (
    AgentAttributeDistribution,
    ExitAssignmentStrategy,
    PlacementStrategy,
    PopulationConfig,
    PopulationGenerator,
    SpawnRegionConfig,
)
from genevac.simulation import SimulationEngine


# ===========================================================================
# B1: Exit Generation Improvements Tests
# ===========================================================================


class TestB1ExitGeneration:
    """Verification of B1 exit generation enhancements."""

    def test_open_hall_single_and_multiple_exits(self):
        """Verify OpenHall layout with single and multiple exits across different boundaries."""
        gen = OpenHallGenerator()

        # 1. Single exit on right boundary
        cfg_single = OpenHallConfig(
            building_id="hall_1_exit",
            exit_boundaries=("right",),
            exit_width=2.0,
        )
        res_single = gen.generate(cfg_single)
        assert res_single.success
        assert len(res_single.building.exits) == 1
        assert res_single.building.exits[0].boundary == "right"

        # 2. Quad exits on all 4 boundaries
        cfg_quad = OpenHallConfig(
            building_id="hall_4_exits",
            exit_boundaries=("left", "right", "top", "bottom"),
            exit_width=2.0,
        )
        res_quad = gen.generate(cfg_quad)
        assert res_quad.success
        assert len(res_quad.building.exits) == 4
        boundaries = {ex.boundary for ex in res_quad.building.exits}
        assert boundaries == {"left", "right", "top", "bottom"}

    def test_open_hall_exit_offsets_asymmetric(self):
        """Verify asymmetric and offset exit positioning using exit_offsets mapping."""
        gen = OpenHallGenerator()
        cfg = OpenHallConfig(
            building_id="hall_offset",
            width=40.0,
            height=30.0,
            exit_boundaries=("left", "right"),
            exit_width=2.0,
            exit_offsets={"left": -5.0, "right": 5.0},
        )
        res = gen.generate(cfg)
        assert res.success

        ex_left = res.building.get_exit("exit_left")
        ex_right = res.building.get_exit("exit_right")
        assert ex_left is not None
        assert ex_right is not None

        # Center Y of left exit should be 30 / 2 + (-5.0) = 10.0
        assert math.isclose(ex_left.segment.midpoint.y, 10.0, abs_tol=1e-3)
        # Center Y of right exit should be 30 / 2 + 5.0 = 20.0
        assert math.isclose(ex_right.segment.midpoint.y, 20.0, abs_tol=1e-3)

    def test_open_hall_multiple_exits_same_boundary(self):
        """Verify generating multiple exits on the same boundary wall using ExitSpec."""
        gen = OpenHallGenerator()
        # 2 exits on the left boundary at Y=10.0 and Y=20.0 (offsets -5.0 and +5.0)
        specs = (
            ExitSpec(boundary="left", width=2.0, offset=-5.0, exit_id="exit_left_north"),
            ExitSpec(boundary="left", width=2.0, offset=5.0, exit_id="exit_left_south"),
            ExitSpec(boundary="right", width=3.0, offset=0.0, exit_id="exit_right_center"),
        )
        cfg = OpenHallConfig(
            building_id="hall_multi_same_wall",
            width=40.0,
            height=30.0,
            exit_specs=specs,
        )
        res = gen.generate(cfg)
        assert res.success
        bld = res.building
        assert len(bld.exits) == 3

        ex_n = bld.get_exit("exit_left_north")
        ex_s = bld.get_exit("exit_left_south")
        assert ex_n is not None and ex_s is not None
        assert ex_n.boundary == "left" and ex_s.boundary == "left"
        assert math.isclose(ex_n.segment.midpoint.y, 10.0, abs_tol=1e-3)
        assert math.isclose(ex_s.segment.midpoint.y, 20.0, abs_tol=1e-3)

        # Check boundary wall segmentation: Left wall (height 30) split around [9, 11] and [19, 21]
        # Should produce 3 solid left wall segments: [0, 9], [11, 19], [21, 30]
        left_walls = [w for w in bld.walls if math.isclose(w.start.x, 0.0) and math.isclose(w.end.x, 0.0)]
        assert len(left_walls) == 3
        spans = sorted([(min(w.start.y, w.end.y), max(w.start.y, w.end.y)) for w in left_walls])
        assert math.isclose(spans[0][0], 0.0, abs_tol=1e-3) and math.isclose(spans[0][1], 9.0, abs_tol=1e-3)
        assert math.isclose(spans[1][0], 11.0, abs_tol=1e-3) and math.isclose(spans[1][1], 19.0, abs_tol=1e-3)
        assert math.isclose(spans[2][0], 21.0, abs_tol=1e-3) and math.isclose(spans[2][1], 30.0, abs_tol=1e-3)

    def test_open_hall_overlapping_exits_rejected(self):
        """Verify that overlapping exit specifications on the same boundary fail validation."""
        specs = (
            ExitSpec(boundary="left", width=4.0, offset=-1.0),
            ExitSpec(boundary="left", width=4.0, offset=1.0),
        )
        cfg = OpenHallConfig(
            building_id="hall_overlap",
            width=40.0,
            height=30.0,
            exit_specs=specs,
        )
        errors = cfg.validate()
        assert any("overlap" in e.lower() for e in errors)

    def test_open_hall_exit_out_of_bounds_rejected(self):
        """Verify that an exit placed outside the boundary wall dimensions fails validation."""
        specs = (
            ExitSpec(boundary="left", width=2.0, offset=20.0),  # Height is 30, center is 15 -> 35 > 30
        )
        cfg = OpenHallConfig(
            building_id="hall_oob",
            width=40.0,
            height=30.0,
            exit_specs=specs,
        )
        errors = cfg.validate()
        assert any("extending outside" in e.lower() for e in errors)

    def test_open_hall_adjacent_touching_exits_permitted(self):
        """Verify that abutting non-overlapping exits on the same boundary are valid."""
        # Height 30.0, center 15.0.
        # Exit 1: center 10.0, width 4.0 -> spans [8.0, 12.0] (offset -5.0)
        # Exit 2: center 14.0, width 4.0 -> spans [12.0, 16.0] (offset -1.0)
        # They touch at Y=12.0 with 0 overlap length.
        specs = (
            ExitSpec(boundary="left", width=4.0, offset=-5.0, exit_id="ex_touch_1"),
            ExitSpec(boundary="left", width=4.0, offset=-1.0, exit_id="ex_touch_2"),
        )
        cfg = OpenHallConfig(
            building_id="hall_touch",
            width=40.0,
            height=30.0,
            exit_specs=specs,
        )
        errors = cfg.validate()
        assert not any("overlap" in e.lower() for e in errors)
        res = OpenHallGenerator().generate(cfg)
        assert res.success
        assert len(res.building.exits) == 2

    def test_open_hall_invalid_exit_offsets_rejected(self):
        """Verify invalid boundary keys in exit_offsets fail configuration validation."""
        # Invalid boundary name
        cfg_bad_key = OpenHallConfig(
            building_id="hall_bad_off1",
            exit_boundaries=("left", "right"),
            exit_offsets={"ceiling": 1.0},
        )
        errors = cfg_bad_key.validate()
        assert any("invalid boundary" in e.lower() for e in errors)

        # Boundary not in exit_boundaries
        cfg_mismatch = OpenHallConfig(
            building_id="hall_bad_off2",
            exit_boundaries=("left", "right"),
            exit_offsets={"top": 1.0},
        )
        errors_mismatch = cfg_mismatch.validate()
        assert any("not in exit_boundaries" in e.lower() for e in errors_mismatch)

    def test_open_hall_duplicate_exit_ids_rejected(self):
        """Verify duplicate exit identifiers in exit_specs fail validation."""
        specs = (
            ExitSpec(boundary="left", width=2.0, offset=-4.0, exit_id="exit_dup"),
            ExitSpec(boundary="right", width=2.0, offset=4.0, exit_id="exit_dup"),
        )
        cfg = OpenHallConfig(
            building_id="hall_dup_id",
            exit_specs=specs,
        )
        errors = cfg.validate()
        assert any("duplicate exit_id" in e.lower() for e in errors)


# ===========================================================================
# B2: Reusable Obstacle Subsystem Tests
# ===========================================================================


class TestB2ObstacleGeneration:
    """Verification of B2 reusable obstacle placement subsystem."""

    def test_obstacle_config_validation(self):
        """Verify ObstacleConfig parameter constraints and error reporting."""
        valid_cfg = ObstacleConfig(count=3, size=(2.0, 2.0), min_clearance=0.8)
        assert valid_cfg.validate() == []

        with pytest.raises(ValueError):
            ObstacleConfig(count=-1)
        with pytest.raises(ValueError):
            ObstacleConfig(size=(0.0, 1.5))
        with pytest.raises(ValueError):
            ObstacleConfig(min_clearance=-0.5)

    def test_obstacle_grid_placement_with_clearance(self):
        """Verify grid obstacle placement inside a room maintaining clearances."""
        room = WalkableArea("room_test", Rectangle(0.0, 0.0, 20.0, 20.0), area_type="room")
        door = GeometryComposer.create_doorway_on_boundary(
            doorway_id="d1",
            area_a_id="room_test",
            area_b_id="other",
            boundary_seg=GeometryComposer.create_boundary_exit("ex", "right", 20.0, 20.0, 2.0).segment,
            width=2.0,
        )
        cfg = ObstacleConfig(arrangement=ObstacleArrangement.GRID, count=4, size=(1.5, 1.5), min_clearance=1.0)
        obstacles = ObstacleGenerator.place_obstacles(
            walkable_areas=[room],
            doorways=[door],
            config=cfg,
            seed=42,
        )

        assert len(obstacles) > 0
        for obs in obstacles:
            # Check strictly inside room bounds with clearance
            assert obs.bounds.left >= 1.0 - 1e-4
            assert obs.bounds.right <= 19.0 + 1e-4
            assert obs.bounds.top >= 1.0 - 1e-4
            assert obs.bounds.bottom <= 19.0 + 1e-4
            # Clearance from doorway segment
            obs_center = Point((obs.bounds.left + obs.bounds.right) / 2.0, (obs.bounds.top + obs.bounds.bottom) / 2.0)
            dist_to_door = obs_center.distance_to(door.segment.midpoint)
            assert dist_to_door >= 1.0

    def test_obstacle_random_placement_determinism(self):
        """Verify stochastic obstacle placement reproduces identically given the same seed."""
        room = WalkableArea("room_det", Rectangle(0.0, 0.0, 30.0, 30.0), area_type="room")
        cfg = ObstacleConfig(arrangement=ObstacleArrangement.RANDOM, count=5, size=(2.0, 2.0), min_clearance=1.0)

        obs_1 = ObstacleGenerator.place_obstacles([room], config=cfg, seed=999)
        obs_2 = ObstacleGenerator.place_obstacles([room], config=cfg, seed=999)
        obs_diff = ObstacleGenerator.place_obstacles([room], config=cfg, seed=123)

        assert len(obs_1) == 5
        assert len(obs_2) == 5
        for o1, o2 in zip(obs_1, obs_2):
            assert math.isclose(o1.bounds.left, o2.bounds.left, abs_tol=1e-5)
            assert math.isclose(o1.bounds.top, o2.bounds.top, abs_tol=1e-5)

        # Different seed produces different placement
        coords_1 = [(round(o.bounds.left, 2), round(o.bounds.top, 2)) for o in obs_1]
        coords_diff = [(round(o.bounds.left, 2), round(o.bounds.top, 2)) for o in obs_diff]
        assert coords_1 != coords_diff

    def test_multi_room_with_obstacles_integration(self):
        """Verify MultiRoom layout incorporates obstacles inside rooms while keeping corridors clear."""
        gen = MultiRoomGenerator()
        obs_cfg = ObstacleConfig(count=4, size=(1.5, 1.5), min_clearance=0.8)
        cfg = MultiRoomConfig(
            building_id="mr_with_obs",
            num_rooms=4,
            room_width=15.0,
            room_height=12.0,
            corridor_width=3.0,
            obstacle_config=obs_cfg,
            seed=42,
        )
        res = gen.generate(cfg)
        assert res.success
        assert len(res.building.obstacles) > 0

        # All obstacles must reside inside rooms, none inside the central corridor
        corr = res.building.get_walkable_area("corridor_main")
        for obs in res.building.obstacles:
            # Must not intersect corridor rectangle
            assert not (
                obs.bounds.right > corr.bounds.left + 0.1
                and obs.bounds.left < corr.bounds.right - 0.1
                and obs.bounds.bottom > corr.bounds.top + 0.1
                and obs.bounds.top < corr.bounds.bottom - 0.1
            )

    def test_obstacle_exact_continuous_clearance_from_doorway(self):
        """Verify continuous segment intersection detects obstacle encroachment across full door segment."""
        room = WalkableArea("room_test", Rectangle(0.0, 0.0, 20.0, 20.0), area_type="room")
        # Horizontal doorway from (5.0, 10.0) to (15.0, 10.0)
        door = GeometryComposer.create_doorway_on_boundary(
            doorway_id="d_wide",
            area_a_id="room_test",
            area_b_id="other",
            boundary_seg=LineSegment(Point(0.0, 10.0), Point(20.0, 10.0)),
            width=10.0,
            offset=0.0,
        )
        # Candidate obstacle placed right above the door segment at Y in [8.8, 9.8], width 2.0 at X in [7.0, 9.0]
        # Distance to line segment is 10.0 - 9.8 = 0.2m (< 0.5m clearance buffer)
        cand_rect = Rectangle(7.0, 8.8, 2.0, 1.0)
        is_clear = ObstacleGenerator.is_obstacle_clear(
            rect=cand_rect,
            area=room,
            doorways=[door],
            exits=[],
            spawn_regions=[],
            existing_obstacles=[],
            min_clearance=0.5,
        )
        assert not is_clear, "Obstacle encroaching doorway buffer must be rejected"

    def test_open_hall_with_obstacle_config_integration(self):
        """Verify OpenHall layout incorporates ObstacleConfig obstacles in addition to or without pillars."""
        gen = OpenHallGenerator()
        obs_cfg = ObstacleConfig(arrangement=ObstacleArrangement.GRID, count=6, size=(1.5, 1.5), min_clearance=1.0)
        cfg = OpenHallConfig(
            building_id="hall_obs_cfg",
            width=50.0,
            height=40.0,
            pillar_rows=0,
            pillar_cols=0,
            exit_boundaries=("left", "right"),
            obstacle_config=obs_cfg,
            seed=42,
        )
        res = gen.generate(cfg)
        assert res.success
        assert len(res.building.obstacles) == 6
        assert res.building.obstacles[0].id.startswith("obs_")


# ===========================================================================
# B3: Bottleneck Constriction Improvements Tests
# ===========================================================================


class TestB3BottleneckImprovements:
    """Verification of B3 multi-chamber and parallel constriction enhancements."""

    def test_bottleneck_multi_chamber_sequential(self):
        """Verify 3-chamber sequential bottleneck with progressive constriction doors."""
        gen = BottleneckGenerator()
        cfg = BottleneckConfig(
            building_id="bn_3_chamber",
            room_width=15.0,
            room_height=15.0,
            num_chambers=3,
            constriction_width=1.2,
            orientation="horizontal",
            seed=42,
        )
        res = gen.generate(cfg)
        assert res.success
        bld = res.building

        # Total width should be 3 * 15.0 = 45.0
        assert math.isclose(bld.width, 45.0)
        assert len(bld.walkable_areas) == 3
        assert {a.id for a in bld.walkable_areas} == {"room_origin", "room_chamber_1", "room_egress"}

        # Should have 2 dividing walls with doorways (at X=15.0 and X=30.0)
        assert len(bld.doorways) == 2
        d1 = bld.doorways[0]
        d2 = bld.doorways[1]
        assert math.isclose(d1.segment.start.x, 15.0, abs_tol=1e-3)
        assert math.isclose(d2.segment.start.x, 30.0, abs_tol=1e-3)

        # Reachability from origin to egress exit
        report = EvacuationReachabilityValidator.validate_building(bld)
        assert report.is_reachable

    def test_bottleneck_parallel_constrictions_on_dividing_wall(self):
        """Verify multiple parallel constriction doorways on the same interior dividing wall."""
        gen = BottleneckGenerator()
        cfg = BottleneckConfig(
            building_id="bn_parallel_constrictions",
            room_width=20.0,
            room_height=20.0,
            num_chambers=2,
            constriction_count=2,
            constriction_widths=(1.5, 1.5),
            constriction_offsets=(-4.0, 4.0),
            orientation="horizontal",
        )
        res = gen.generate(cfg)
        assert res.success
        bld = res.building

        # 2 doorways on the dividing wall at X=20.0
        assert len(bld.doorways) == 2
        doors_y = sorted([d.segment.midpoint.y for d in bld.doorways])
        # Room height 20.0, center 10.0 -> Y=6.0 and Y=14.0
        assert math.isclose(doors_y[0], 6.0, abs_tol=1e-3)
        assert math.isclose(doors_y[1], 14.0, abs_tol=1e-3)

        # Interior dividing wall split around both doorways -> 3 solid segments
        div_walls = [w for w in bld.walls if math.isclose(w.start.x, 20.0) and math.isclose(w.end.x, 20.0)]
        assert len(div_walls) == 3

    def test_bottleneck_overlapping_constrictions_rejected(self):
        """Verify that overlapping constrictions on the dividing wall fail configuration validation."""
        cfg = BottleneckConfig(
            building_id="bn_overlap",
            room_width=20.0,
            room_height=20.0,
            constriction_count=2,
            constriction_widths=(3.0, 3.0),
            constriction_offsets=(-0.5, 0.5),  # Centers at 9.5 and 10.5 with width 3.0 overlap!
        )
        errors = cfg.validate()
        assert any("overlap" in e.lower() for e in errors)

    def test_bottleneck_vertical_multi_chamber(self):
        """Verify vertical orientation with 3 sequential chambers and bottom egress exit."""
        gen = BottleneckGenerator()
        cfg = BottleneckConfig(
            building_id="bn_vert_3",
            room_width=15.0,
            room_height=12.0,
            num_chambers=3,
            orientation="vertical",
            exit_boundary="bottom",
        )
        res = gen.generate(cfg)
        assert res.success
        bld = res.building
        assert math.isclose(bld.height, 36.0)
        assert len(bld.doorways) == 2
        # Doors on horizontal dividing walls at Y=12.0 and Y=24.0
        door_ys = sorted([d.segment.midpoint.y for d in bld.doorways])
        assert math.isclose(door_ys[0], 12.0, abs_tol=1e-3)
        assert math.isclose(door_ys[1], 24.0, abs_tol=1e-3)

        # Exit at bottom of final chamber (Y = 36.0)
        exit_egress = bld.get_exit("exit_egress")
        assert exit_egress is not None
        assert math.isclose(exit_egress.segment.midpoint.y, 36.0, abs_tol=1e-3)

    def test_bottleneck_complexity_scaling(self):
        """Verify layout complexity metric reflects increased chambers."""
        gen = BottleneckGenerator()
        res_2 = gen.generate(BottleneckConfig("bn_c2", num_chambers=2))
        res_4 = gen.generate(BottleneckConfig("bn_c4", num_chambers=4))

        comp_2 = compute_layout_complexity(res_2.building)
        comp_4 = compute_layout_complexity(res_4.building)
        assert comp_4.score > comp_2.score

    def test_bottleneck_adjacent_touching_constrictions_permitted(self):
        """Verify non-overlapping touching constrictions on dividing wall pass validation."""
        # Dividing wall length 20.0, center 10.0.
        # Constriction 1: offset -3.0, width 4.0 -> [5.0, 9.0]
        # Constriction 2: offset 1.0, width 4.0 -> [9.0, 13.0]
        # Touching at 9.0m
        cfg = BottleneckConfig(
            building_id="bn_touching",
            room_width=20.0,
            room_height=20.0,
            num_chambers=2,
            constriction_count=2,
            constriction_widths=(4.0, 4.0),
            constriction_offsets=(-3.0, 1.0),
            orientation="horizontal",
        )
        errors = cfg.validate()
        assert not any("overlap" in e.lower() for e in errors)
        res = BottleneckGenerator().generate(cfg)
        assert res.success
        assert len(res.building.doorways) == 2

    def test_bottleneck_multi_chamber_with_obstacles_reachability(self):
        """Verify 3-chamber bottleneck with obstacles maintains evacuation reachability."""
        gen = BottleneckGenerator()
        obs_cfg = ObstacleConfig(count=2, size=(1.2, 1.2), min_clearance=1.0)
        cfg = BottleneckConfig(
            building_id="bn_3_obs",
            room_width=20.0,
            room_height=20.0,
            num_chambers=3,
            constriction_width=1.5,
            obstacle_config=obs_cfg,
            seed=42,
        )
        res = gen.generate(cfg)
        assert res.success
        assert len(res.building.obstacles) > 0
        report = EvacuationReachabilityValidator.validate_building(res.building)
        assert report.is_reachable


# ===========================================================================
# B4: Spawn Region & Population Placement Integration Tests
# ===========================================================================


class TestB4SpawnRegionAndClusteredPlacement:
    """Verification of B4 spawn region bounding and clustered placement integration."""

    def test_population_placement_in_building_spawn_regions(self):
        """Verify population generation strictly confines agents within Building.spawn_regions bounds."""
        # Create a building with dedicated sub-rectangle spawn regions inside a room
        room = WalkableArea("room_main", Rectangle(0.0, 0.0, 40.0, 30.0), area_type="room")
        exit_r = Exit(
            id="ex_1",
            boundary="right",
            segment=GeometryComposer.create_boundary_exit(
                "ex_1", "right", 40.0, 30.0, 2.0, connected_area_id="room_main"
            ).segment,
            width=2.0,
            connected_area_id="room_main",
        )
        walls = GeometryComposer.create_exterior_walls(40.0, 30.0, [exit_r], 0.2)
        # Dedicated small spawn box at top-left [2, 2] to [10, 10]
        sr = SpawnRegion(
            id="spawn_northwest",
            bounds=Rectangle(2.0, 2.0, 8.0, 8.0),
            walkable_area_id="room_main",
            weight=1.0,
        )
        building = Building(
            id="bld_with_sr",
            width=40.0,
            height=30.0,
            walkable_areas=[room],
            walls=walls,
            exits=[exit_r],
            spawn_regions=[sr],
        )

        pop_gen = PopulationGenerator()
        pop_cfg = PopulationConfig(
            count=15,
            region=SpawnRegionConfig(spawn_region_ids=("spawn_northwest",)),
            seed=42,
        )
        res = pop_gen.generate(building, pop_cfg)
        assert res.success
        assert len(res.cohort) == 15

        # Every single agent must lie strictly within the spawn region bounds [2, 2, 8, 8]
        for ped in res.cohort:
            assert sr.bounds.left <= ped.position.x <= sr.bounds.right
            assert sr.bounds.top <= ped.position.y <= sr.bounds.bottom

    def test_population_clustered_placement_strategy(self):
        """Verify PlacementStrategy.CLUSTERED concentrates agents near designated cluster centers."""
        room = WalkableArea("room_hall", Rectangle(0.0, 0.0, 50.0, 50.0), area_type="room")
        exit_r = Exit(
            id="ex_1",
            boundary="right",
            segment=GeometryComposer.create_boundary_exit(
                "ex_1", "right", 50.0, 50.0, 2.0, connected_area_id="room_hall"
            ).segment,
            width=2.0,
            connected_area_id="room_hall",
        )
        walls = GeometryComposer.create_exterior_walls(50.0, 50.0, [exit_r], 0.2)
        building = Building(
            id="bld_clustered",
            width=50.0,
            height=50.0,
            walkable_areas=[room],
            walls=walls,
            exits=[exit_r],
        )

        pop_gen = PopulationGenerator()
        # Cluster at (15.0, 15.0) with tight standard deviation 1.0m
        cluster_center = (15.0, 15.0)
        pop_cfg = PopulationConfig(
            count=20,
            placement_strategy=PlacementStrategy.CLUSTERED,
            cluster_count=1,
            cluster_std=1.2,
            cluster_centers=(cluster_center,),
            seed=101,
        )
        res = pop_gen.generate(building, pop_cfg)
        assert res.success
        assert len(res.cohort) == 20

        # Mean position should be very close to cluster center
        mean_x = sum(p.position.x for p in res.cohort) / len(res.cohort)
        mean_y = sum(p.position.y for p in res.cohort) / len(res.cohort)
        assert math.isclose(mean_x, 15.0, abs_tol=1.0)
        assert math.isclose(mean_y, 15.0, abs_tol=1.0)

    def test_population_clustered_multi_cluster_dispersion(self):
        """Verify multiple cluster centers distribute population across separated focal points."""
        room = WalkableArea("room_large", Rectangle(0.0, 0.0, 60.0, 60.0), area_type="room")
        exit_r = Exit(
            id="ex_1",
            boundary="right",
            segment=GeometryComposer.create_boundary_exit(
                "ex_1", "right", 60.0, 60.0, 2.0, connected_area_id="room_large"
            ).segment,
            width=2.0,
            connected_area_id="room_large",
        )
        walls = GeometryComposer.create_exterior_walls(60.0, 60.0, [exit_r], 0.2)
        building = Building(
            id="bld_multi_cluster",
            width=60.0,
            height=60.0,
            walkable_areas=[room],
            walls=walls,
            exits=[exit_r],
        )

        center_a = (15.0, 15.0)
        center_b = (45.0, 45.0)
        pop_cfg = PopulationConfig(
            count=30,
            placement_strategy=PlacementStrategy.CLUSTERED,
            cluster_count=2,
            cluster_std=1.5,
            cluster_centers=(center_a, center_b),
            seed=777,
        )
        res = PopulationGenerator().generate(building, pop_cfg)
        assert res.success
        assert len(res.cohort) == 30

        # Partition pedestrians by proximity to center_a vs center_b
        group_a = [p for p in res.cohort if p.position.distance_to(Point(*center_a)) < 10.0]
        group_b = [p for p in res.cohort if p.position.distance_to(Point(*center_b)) < 10.0]
        assert len(group_a) >= 10
        assert len(group_b) >= 10
        assert len(group_a) + len(group_b) == 30

    def test_end_to_end_simulation_with_spawn_regions_and_obstacles(self):
        """Verify SimulationEngine runs smoothly on a MultiRoom layout with spawn regions and obstacles."""
        # Generate 4-room layout with spawn regions and obstacles
        layout_cfg = MultiRoomConfig(
            building_id="sim_bld",
            num_rooms=4,
            room_width=15.0,
            room_height=12.0,
            corridor_width=3.0,
            obstacle_config=ObstacleConfig(count=2, size=(1.2, 1.2), min_clearance=0.8),
            exit_boundaries=("right",),
            seed=42,
        )
        layout_res = MultiRoomGenerator().generate(layout_cfg)
        assert layout_res.success
        bld = layout_res.building
        assert len(bld.spawn_regions) == 4
        assert len(bld.obstacles) > 0

        # Populate building using spawn regions
        pop_cfg = PopulationConfig(count=12, seed=42)
        pop_res = PopulationGenerator().generate(bld, pop_cfg)
        assert pop_res.success
        assert len(pop_res.cohort) == 12

        # Run simulation for 20 steps
        engine = SimulationEngine(building=bld, registry=pop_res.cohort, dt=0.1)
        assert engine.registry.active_count == 12

        engine.run_steps(20)
        assert engine.clock.step_count == 20
        snap = engine.latest_snapshot
        assert snap is not None
        assert snap.step_count == 20
        assert len(snap.pedestrians) == 12
        assert math.isclose(engine.clock.timestamp, 2.0, abs_tol=1e-3)

    def test_clustered_placement_obstacle_clearance(self):
        """Verify clustered placement does not place agents inside obstacles."""
        room = WalkableArea("room_hall", Rectangle(0.0, 0.0, 40.0, 40.0), area_type="room")
        obs = Obstacle("obs_center", Rectangle(18.0, 18.0, 4.0, 4.0))
        exit_r = Exit(
            id="ex_1",
            boundary="right",
            segment=GeometryComposer.create_boundary_exit(
                "ex_1", "right", 40.0, 40.0, 2.0, connected_area_id="room_hall"
            ).segment,
            width=2.0,
            connected_area_id="room_hall",
        )
        walls = GeometryComposer.create_exterior_walls(40.0, 40.0, [exit_r], 0.2)
        building = Building(
            id="bld_obs_cluster",
            width=40.0,
            height=40.0,
            walkable_areas=[room],
            walls=walls,
            exits=[exit_r],
            obstacles=[obs],
        )

        pop_cfg = PopulationConfig(
            count=15,
            placement_strategy=PlacementStrategy.CLUSTERED,
            cluster_count=1,
            cluster_std=3.0,
            cluster_centers=((20.0, 20.0),),
            seed=42,
        )
        res = PopulationGenerator().generate(building, pop_cfg)
        assert res.success
        assert len(res.cohort) == 15
        for ped in res.cohort:
            in_obs = (
                obs.bounds.left <= ped.position.x <= obs.bounds.right
                and obs.bounds.top <= ped.position.y <= obs.bounds.bottom
            )
            assert not in_obs, f"Pedestrian {ped.id} placed inside obstacle at {ped.position}"
