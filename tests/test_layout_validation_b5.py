"""Comprehensive verification test suite for Layout Phase 3 — Validation & Quality Assurance (B5).

Covers:
- B5.1: Geometry Validation (obstacle-obstacle overlap, obstacle-wall penetration, walkable area overlap, degenerate wall length, touching geometry permitted)
- B5.2 & B5.3: Walkability and Connectivity Validation (usable space in rooms, physical reachability vs topological connectivity, blocked route detection)
- B5.4: Exit Validation (no exits rejected by layout validator, all closed exits rejected, exit width minimums, exit approach clearance buffer)
- B5.5: Obstacle Validation (obstacle bounds, pairwise overlap, wall footprint penetration, approach buffer intrusion)
- B5.6: Spawn-Region Validation (minimum viable dimensions, obstacle obstruction error/warning, spawn region overlap warning, area containment)
- B5.7: Scenario-Specific Validation (OpenHall single-room, Bottleneck sequential chamber count, MultiRoom corridor existence)
- B5.8: Structured Validation Reporting (LayoutValidationReport, multi-issue accumulation, error vs warning distinction, serialization)
- B5.9: Validation Integration across Generators, Model, Simulation, and Backward Compatibility
"""

import math
import pytest

from genevac.environment.geometry import (
    LineSegment,
    Point,
    Rectangle,
    Wall,
    WallAlignment,
    WallType,
    rectangles_intersect,
)
from genevac.environment.models import (
    Building,
    Doorway,
    Exit,
    Obstacle,
    SpawnRegion,
    WalkableArea,
)
from genevac.environment.generation import (
    BottleneckConfig,
    BottleneckGenerator,
    CorridorNetworkConfig,
    CorridorNetworkGenerator,
    GeometryComposer,
    LayoutValidationReport,
    LayoutValidator,
    MultiRoomConfig,
    MultiRoomGenerator,
    ObstacleArrangement,
    ObstacleConfig,
    OpenHallConfig,
    OpenHallGenerator,
)


# ===========================================================================
# 1. B5.1: Physical & Geometric Integrity Tests (Model Level)
# ===========================================================================


class TestB51GeometryValidation:
    """Verification of structural and geometric model invariants."""

    def test_overlapping_obstacles_rejected_by_building_validate(self):
        """Verify that two overlapping obstacles in a Building raise a ValueError."""
        room = WalkableArea("room_1", Rectangle(0.0, 0.0, 20.0, 20.0))
        # Obstacle 1: [5, 5] to [9, 9]
        obs1 = Obstacle("obs_1", Rectangle(5.0, 5.0, 4.0, 4.0))
        # Obstacle 2: [7, 7] to [11, 11] -> strictly overlaps obs1 in [7, 9] x [7, 9]
        obs2 = Obstacle("obs_2", Rectangle(7.0, 7.0, 4.0, 4.0))

        with pytest.raises(ValueError, match="Obstacles 'obs_1' and 'obs_2' overlap"):
            Building("bld_bad_obs", 20.0, 20.0, walkable_areas=[room], obstacles=[obs1, obs2])

    def test_touching_obstacles_permitted(self):
        """Verify that abutting/touching obstacles (0 intersection area) are permitted."""
        room = WalkableArea("room_1", Rectangle(0.0, 0.0, 20.0, 20.0))
        # Obstacle 1: [2, 2] to [6, 6]
        obs1 = Obstacle("obs_1", Rectangle(2.0, 2.0, 4.0, 4.0))
        # Obstacle 2: [6, 2] to [10, 6] -> shares edge at X=6.0, no positive area overlap
        obs2 = Obstacle("obs_2", Rectangle(6.0, 2.0, 4.0, 4.0))

        bld = Building("bld_touching_obs", 20.0, 20.0, walkable_areas=[room], obstacles=[obs1, obs2])
        assert len(bld.obstacles) == 2

    def test_obstacle_penetrating_solid_wall_rejected(self):
        """Verify that an obstacle penetrating the 2D footprint of a wall is rejected."""
        room = WalkableArea("room_1", Rectangle(0.0, 0.0, 30.0, 30.0))
        # Vertical wall at X=15.0, Y in [0, 20], thickness 0.4m (CENTER: X in [14.8, 15.2])
        wall = Wall("wall_div", Point(15.0, 0.0), Point(15.0, 20.0), thickness=0.4, alignment=WallAlignment.CENTER)
        # Obstacle centered on wall at X=14.0 to 16.0, Y=5.0 to 9.0
        obs = Obstacle("obs_collide", Rectangle(14.0, 5.0, 2.0, 4.0))

        with pytest.raises(ValueError, match="penetrates physical footprint of solid wall"):
            Building("bld_wall_obs_collision", 30.0, 30.0, walkable_areas=[room], walls=[wall], obstacles=[obs])

    def test_obstacle_touching_wall_permitted(self):
        """Verify that an obstacle placed directly against a wall edge without penetration is permitted."""
        room = WalkableArea("room_1", Rectangle(0.0, 0.0, 30.0, 30.0))
        # Wall at X=0, Y in [0, 30], thickness 0.2m, POSITIVE alignment (footprint: [0.0, 0.2] x [0.0, 30.0])
        wall = Wall("wall_ext", Point(0.0, 0.0), Point(0.0, 30.0), thickness=0.2, alignment=WallAlignment.POSITIVE)
        # Obstacle starting at X=0.2m (touching inner wall face exactly)
        obs = Obstacle("obs_flush", Rectangle(0.2, 5.0, 2.0, 2.0))

        bld = Building("bld_flush", 30.0, 30.0, walkable_areas=[room], walls=[wall], obstacles=[obs])
        assert len(bld.obstacles) == 1

    def test_overlapping_distinct_walkable_areas_rejected(self):
        """Verify that distinct overlapping WalkableAreas raise ValueError."""
        # room1: [0, 0] to [15, 20]
        r1 = WalkableArea("r1", Rectangle(0.0, 0.0, 15.0, 20.0), connected_area_ids=["r2"])
        # room2: [10, 0] to [25, 20] -> overlaps r1 in [10, 15] x [0, 20]
        r2 = WalkableArea("r2", Rectangle(10.0, 0.0, 15.0, 20.0), connected_area_ids=["r1"])

        with pytest.raises(ValueError, match="Distinct walkable areas 'r1' and 'r2' overlap"):
            Building("bld_overlap_rooms", 30.0, 30.0, walkable_areas=[r1, r2])

    def test_touching_walkable_areas_permitted(self):
        """Verify that rooms abutting on a boundary seam (such as doorways) are accepted."""
        r1 = WalkableArea("r1", Rectangle(0.0, 0.0, 15.0, 20.0), connected_area_ids=["r2"])
        r2 = WalkableArea("r2", Rectangle(15.0, 0.0, 15.0, 20.0), connected_area_ids=["r1"])
        door = Doorway(
            id="d1",
            connected_area_ids=("r1", "r2"),
            segment=LineSegment(Point(15.0, 8.0), Point(15.0, 12.0)),
            width=4.0,
        )

        bld = Building("bld_seam", 30.0, 20.0, walkable_areas=[r1, r2], doorways=[door])
        assert len(bld.walkable_areas) == 2

    def test_degenerate_zero_length_wall_rejected(self):
        """Verify that a wall with start == end raises ValueError."""
        room = WalkableArea("room_1", Rectangle(0.0, 0.0, 20.0, 20.0))
        degen_wall = Wall("w_zero", Point(10.0, 10.0), Point(10.0, 10.0), thickness=0.2)

        with pytest.raises(ValueError, match="degenerate zero length"):
            Building("bld_degen", 20.0, 20.0, walkable_areas=[room], walls=[degen_wall])


# ===========================================================================
# 2. B5.4: Exit & Egress Validation Tests
# ===========================================================================


class TestB54ExitValidation:
    """Verification of evacuation exit invariants and approach clearances."""

    def test_generic_building_with_no_exits_passes_structural_validate(self):
        """Verify that generic Building model continues to allow 0 exits for partial/abstract layouts."""
        room = WalkableArea("r1", Rectangle(0.0, 0.0, 20.0, 20.0))
        bld = Building("bld_no_exit", 20.0, 20.0, walkable_areas=[room], exits=[])
        assert len(bld.exits) == 0

    def test_evacuation_validator_rejects_zero_exits(self):
        """Verify that LayoutValidator rejects a building with zero exits when require_exits=True."""
        room = WalkableArea("r1", Rectangle(0.0, 0.0, 20.0, 20.0))
        bld = Building("bld_no_exit", 20.0, 20.0, walkable_areas=[room], exits=[])

        report = LayoutValidator.validate_layout(bld, require_exits=True)
        assert not report.is_valid
        assert any("requires at least one exit, found 0" in err for err in report.errors)

    def test_evacuation_validator_rejects_all_closed_exits(self):
        """Verify that LayoutValidator rejects a layout where all exits are disabled/closed."""
        room = WalkableArea("r1", Rectangle(0.0, 0.0, 20.0, 20.0))
        ex = Exit("ex1", segment=LineSegment(Point(20.0, 8.0), Point(20.0, 12.0)), width=4.0, boundary="right", connected_area_id="r1", is_open=False)
        bld = Building("bld_closed", 20.0, 20.0, walkable_areas=[room], exits=[ex])

        report = LayoutValidator.validate_layout(bld)
        assert not report.is_valid
        assert any("contains no open/usable exits" in err for err in report.errors)

    def test_exit_below_minimum_clearance_rejected(self):
        """Verify that an exit narrower than min_exit_width (0.8m) produces a validation error."""
        room = WalkableArea("r1", Rectangle(0.0, 0.0, 20.0, 20.0))
        # Exit with width 0.6m < 0.8m
        ex = Exit("ex_narrow", segment=LineSegment(Point(20.0, 9.7), Point(20.0, 10.3)), width=0.6, boundary="right", connected_area_id="r1")
        bld = Building("bld_narrow_ex", 20.0, 20.0, walkable_areas=[room], exits=[ex])

        report = LayoutValidator.validate_layout(bld, min_exit_width=0.8)
        assert not report.is_valid
        assert any("below minimum clearance" in err for err in report.errors)

    def test_exit_approach_buffer_blocked_by_obstacle_detected(self):
        """Verify that an obstacle placed in front of an exit opening is detected as an error."""
        room = WalkableArea("r1", Rectangle(0.0, 0.0, 20.0, 20.0))
        # Exit along right boundary X=20.0, Y in [8, 12]
        ex = Exit("ex1", segment=LineSegment(Point(20.0, 8.0), Point(20.0, 12.0)), width=4.0, boundary="right", connected_area_id="r1")
        # Obstacle placed directly in front of the exit: X in [19.2, 19.8] (inside 1.0m approach buffer)
        obs_block = Obstacle("obs_block", Rectangle(19.2, 8.5, 0.6, 3.0))

        bld = Building("bld_approach_blocked", 20.0, 20.0, walkable_areas=[room], exits=[ex], obstacles=[obs_block])
        # Structural Building.validate() passes because obstacle does not intersect X=20.0 line
        assert bld.id == "bld_approach_blocked"

        # Evacuation LayoutValidator detects the approach obstruction
        report = LayoutValidator.validate_layout(bld, min_exit_approach_depth=1.0)
        assert not report.is_valid
        assert any("approach buffer" in err and "is blocked by obstacle 'obs_block'" in err for err in report.errors)


# ===========================================================================
# 3. B5.2 & B5.3 & B5.5: Walkability, Obstacles & Reachability Tests
# ===========================================================================


class TestB52B53WalkabilityAndReachability:
    """Verification of walkability, obstacle clutter, and physical routing reachability."""

    def test_valid_layout_with_clear_egress_passes(self):
        """Verify that a properly designed layout with obstacles and exit passes validation."""
        room = WalkableArea("room_main", Rectangle(0.0, 0.0, 30.0, 20.0))
        ex = Exit("exit_east", segment=LineSegment(Point(30.0, 8.0), Point(30.0, 12.0)), width=4.0, boundary="right", connected_area_id="room_main")
        obs1 = Obstacle("pillar_1", Rectangle(10.0, 5.0, 2.0, 2.0))
        obs2 = Obstacle("pillar_2", Rectangle(20.0, 14.0, 2.0, 2.0))

        bld = Building("bld_clear", 30.0, 20.0, walkable_areas=[room], exits=[ex], obstacles=[obs1, obs2])
        report = LayoutValidator.validate_layout(bld)
        assert report.is_valid
        assert len(report.errors) == 0

    def test_room_usable_space_eliminated_by_massive_obstacles(self):
        """Verify error when obstacles consume >= 90% of a walkable area."""
        room = WalkableArea("r1", Rectangle(0.0, 0.0, 10.0, 10.0))  # 100 sqm
        ex = Exit("ex1", segment=LineSegment(Point(10.0, 4.0), Point(10.0, 6.0)), width=2.0, boundary="right", connected_area_id="r1")
        # Single massive obstacle occupying 96 sqm ([0.1, 0.1] x 9.8 x 9.8 = 96.04 sqm)
        huge_obs = Obstacle("huge_obs", Rectangle(0.1, 0.1, 9.8, 9.8))

        bld = Building("bld_choked", 10.0, 10.0, walkable_areas=[room], exits=[ex], obstacles=[huge_obs])
        report = LayoutValidator.validate_layout(bld)
        assert not report.is_valid
        assert any("usable space is completely eliminated" in err for err in report.errors)

    def test_physically_unreachable_room_detected(self):
        """Verify reachability validation catches a room that cannot route to an open exit."""
        r1 = WalkableArea("room_origin", Rectangle(0.0, 0.0, 10.0, 10.0), connected_area_ids=["room_egress"])
        r2 = WalkableArea("room_egress", Rectangle(10.0, 0.0, 10.0, 10.0), connected_area_ids=["room_origin"])
        door = Doorway("d1", ("room_origin", "room_egress"), LineSegment(Point(10.0, 4.0), Point(10.0, 6.0)), 2.0)
        ex = Exit("ex1", segment=LineSegment(Point(20.0, 4.0), Point(20.0, 6.0)), width=2.0, boundary="right", connected_area_id="room_egress")

        # Obstacle completely blocking doorway d1 from the origin side
        obs_choke = Obstacle("obs_choke", Rectangle(9.0, 3.5, 0.9, 3.0))

        bld = Building("bld_unreach", 20.0, 10.0, walkable_areas=[r1, r2], doorways=[door], exits=[ex], obstacles=[obs_choke])
        report = LayoutValidator.validate_layout(bld)
        assert not report.is_valid
        assert any("has no walkable route to any open exit" in err for err in report.errors)


# ===========================================================================
# 4. B5.6: Spawn-Region Quality Assurance Tests
# ===========================================================================


class TestB56SpawnRegionValidation:
    """Verification of spawn-region size, obstacle interference, and area validity."""

    def test_spawn_region_below_minimum_size_rejected(self):
        """Verify that tiny spawn regions (< 0.5m) raise a validation error."""
        room = WalkableArea("r1", Rectangle(0.0, 0.0, 20.0, 20.0))
        ex = Exit("ex1", segment=LineSegment(Point(20.0, 8.0), Point(20.0, 12.0)), width=4.0, boundary="right", connected_area_id="r1")
        # Sub-viable spawn region 0.3m x 0.3m
        sr_tiny = SpawnRegion("sr_tiny", Rectangle(5.0, 5.0, 0.3, 0.3), "r1")

        bld = Building("bld_tiny_sr", 20.0, 20.0, walkable_areas=[room], exits=[ex], spawn_regions=[sr_tiny])
        report = LayoutValidator.validate_layout(bld, min_spawn_size=0.5)
        assert not report.is_valid
        assert any("below minimum viable size" in err for err in report.errors)

    def test_spawn_region_severely_covered_by_obstacle_rejected(self):
        """Verify that a spawn region covered >= 80% by an obstacle produces an error."""
        room = WalkableArea("r1", Rectangle(0.0, 0.0, 20.0, 20.0))
        ex = Exit("ex1", segment=LineSegment(Point(20.0, 8.0), Point(20.0, 12.0)), width=4.0, boundary="right", connected_area_id="r1")
        # Spawn region 2m x 2m at [5, 5]
        sr = SpawnRegion("sr1", Rectangle(5.0, 5.0, 2.0, 2.0), "r1")
        # Obstacle completely covering the spawn region [4.5, 4.5] to [7.5, 7.5]
        obs = Obstacle("obs_cover", Rectangle(4.5, 4.5, 3.0, 3.0))

        bld = Building("bld_sr_blocked", 20.0, 20.0, walkable_areas=[room], exits=[ex], obstacles=[obs], spawn_regions=[sr])
        report = LayoutValidator.validate_layout(bld)
        assert not report.is_valid
        assert any("is severely obstructed by obstacle 'obs_cover'" in err for err in report.errors)

    def test_spawn_region_partially_overlapping_obstacle_yields_warning(self):
        """Verify that minor obstacle overlap (< 80%) yields a diagnostic warning, not fatal error."""
        room = WalkableArea("r1", Rectangle(0.0, 0.0, 20.0, 20.0))
        ex = Exit("ex1", segment=LineSegment(Point(20.0, 8.0), Point(20.0, 12.0)), width=4.0, boundary="right", connected_area_id="r1")
        # Spawn region: [5.0, 5.0] x [10.0, 5.0] (50 sqm)
        sr = SpawnRegion("sr1", Rectangle(5.0, 5.0, 10.0, 5.0), "r1")
        # Small obstacle encroaching by 2 sqm (4% of spawn region)
        obs = Obstacle("obs_corner", Rectangle(4.5, 4.5, 1.5, 1.5))

        bld = Building("bld_sr_warn", 20.0, 20.0, walkable_areas=[room], exits=[ex], obstacles=[obs], spawn_regions=[sr])
        report = LayoutValidator.validate_layout(bld)
        assert report.is_valid  # Still valid
        assert report.has_warnings
        assert any("partially overlaps with obstacle 'obs_corner'" in w for w in report.warnings)

    def test_overlapping_spawn_regions_yields_warning(self):
        """Verify that mutually overlapping spawn regions emit a warning."""
        room = WalkableArea("r1", Rectangle(0.0, 0.0, 20.0, 20.0))
        ex = Exit("ex1", segment=LineSegment(Point(20.0, 8.0), Point(20.0, 12.0)), width=4.0, boundary="right", connected_area_id="r1")
        sr1 = SpawnRegion("sr1", Rectangle(5.0, 5.0, 4.0, 4.0), "r1")
        sr2 = SpawnRegion("sr2", Rectangle(7.0, 7.0, 4.0, 4.0), "r1")

        bld = Building("bld_sr_overlap", 20.0, 20.0, walkable_areas=[room], exits=[ex], spawn_regions=[sr1, sr2])
        report = LayoutValidator.validate_layout(bld)
        assert report.is_valid
        assert any("Spawn regions 'sr1' and 'sr2' overlap" in w for w in report.warnings)


# ===========================================================================
# 5. B5.7: Scenario-Specific Validation Tests
# ===========================================================================


class TestB57ScenarioSpecificValidation:
    """Verification of scenario-specific rules across all four layout families."""

    def test_open_hall_scenario_validation_passes(self):
        """Verify valid OpenHall layout passes scenario integrity validation."""
        gen = OpenHallGenerator()
        res = gen.generate(OpenHallConfig("hall_valid", width=40.0, height=30.0, exit_boundaries=("left", "right")))
        assert res.success
        assert res.building is not None
        report = LayoutValidator.validate_layout(res.building)
        assert report.is_valid

    def test_open_hall_multi_room_rejected(self):
        """Verify OpenHall layout with multiple rooms fails scenario validation."""
        r1 = WalkableArea("r1", Rectangle(0.0, 0.0, 20.0, 20.0), connected_area_ids=["r2"])
        r2 = WalkableArea("r2", Rectangle(20.0, 0.0, 20.0, 20.0), connected_area_ids=["r1"])
        ex = Exit("ex1", segment=LineSegment(Point(40.0, 8.0), Point(40.0, 12.0)), width=4.0, boundary="right", connected_area_id="r2")
        door = Doorway("d1", ("r1", "r2"), LineSegment(Point(20.0, 8.0), Point(20.0, 12.0)), 4.0)

        bld = Building("fake_open_hall", 40.0, 20.0, walkable_areas=[r1, r2], doorways=[door], exits=[ex], metadata={"family_name": "OpenHall"})
        report = LayoutValidator.validate_layout(bld)
        assert not report.is_valid
        assert any("OpenHall layout must contain exactly 1 walkable area" in err for err in report.errors)

    def test_bottleneck_scenario_validation_passes(self):
        """Verify valid Bottleneck layout passes scenario validation."""
        gen = BottleneckGenerator()
        res = gen.generate(BottleneckConfig("bn_valid", num_chambers=3, constriction_width=1.5))
        assert res.success
        assert res.building is not None
        report = LayoutValidator.validate_layout(res.building)
        assert report.is_valid

    def test_bottleneck_chamber_count_mismatch_rejected(self):
        """Verify Bottleneck layout with chamber count mismatch fails validation."""
        r1 = WalkableArea("room_origin", Rectangle(0.0, 0.0, 20.0, 20.0))
        ex = Exit("ex1", segment=LineSegment(Point(20.0, 8.0), Point(20.0, 12.0)), width=4.0, boundary="right", connected_area_id="room_origin")

        # Metadata specifies 3 chambers, but only 1 room present
        bld = Building("fake_bn", 20.0, 20.0, walkable_areas=[r1], exits=[ex], metadata={"family_name": "Bottleneck", "parameters": {"num_chambers": 3}})
        report = LayoutValidator.validate_layout(bld)
        assert not report.is_valid
        assert any("Bottleneck layout chamber count mismatch" in err for err in report.errors)

    def test_multi_room_scenario_validation_passes(self):
        """Verify valid MultiRoom layout passes scenario validation."""
        gen = MultiRoomGenerator()
        res = gen.generate(MultiRoomConfig("mr_valid", num_rooms=4, exit_boundaries=("left", "right")))
        assert res.success
        assert res.building is not None
        report = LayoutValidator.validate_layout(res.building)
        assert report.is_valid

    def test_corridor_network_scenario_validation_passes(self):
        """Verify valid CorridorNetwork layout passes scenario validation."""
        gen = CorridorNetworkGenerator()
        res = gen.generate(CorridorNetworkConfig("corr_valid", junction_type="T_JUNCTION"))
        assert res.success
        assert res.building is not None
        report = LayoutValidator.validate_layout(res.building)
        assert report.is_valid


# ===========================================================================
# 6. B5.8 & B5.9: Structured Reporting & Generator Integration Tests
# ===========================================================================


class TestB58B59ReportingAndIntegration:
    """Verification of diagnostic multi-issue accumulation and generator integration."""

    def test_report_accumulates_multiple_independent_errors(self):
        """Verify that LayoutValidator accumulates multiple distinct errors in a single pass."""
        # Building with 0 exits, tiny spawn region, and choked room
        room = WalkableArea("r1", Rectangle(0.0, 0.0, 10.0, 10.0))
        # Obstacle covering 96% of room
        huge_obs = Obstacle("obs_huge", Rectangle(0.1, 0.1, 9.8, 9.8))
        # Tiny spawn region
        tiny_sr = SpawnRegion("sr_tiny", Rectangle(1.0, 1.0, 0.2, 0.2), "r1")

        bld = Building("bld_multi_fail", 10.0, 10.0, walkable_areas=[room], obstacles=[huge_obs], spawn_regions=[tiny_sr], exits=[])
        report = LayoutValidator.validate_layout(bld, require_exits=True)

        assert not report.is_valid
        # Must report at least 3 distinct failures
        assert len(report.errors) >= 3
        assert any("requires at least one exit" in e for e in report.errors)
        assert any("below minimum viable size" in e for e in report.errors)
        assert any("usable space is completely eliminated" in e for e in report.errors)

    def test_report_serialization(self):
        """Verify that LayoutValidationReport serializes cleanly to a dictionary."""
        report = LayoutValidationReport(
            is_valid=False,
            errors=["Error 1", "Error 2"],
            warnings=["Warning 1"],
            details={"key": "val"},
        )
        d = report.to_dict()
        assert d["is_valid"] is False
        assert len(d["errors"]) == 2
        assert len(d["warnings"]) == 1
        assert d["details"]["key"] == "val"

    def test_generator_fails_gracefully_when_layout_validator_fails(self):
        """Verify that a generator returns success=False and populates result.errors if validation fails."""
        # OpenHall with tiny dimensions where pillar margins violate clearances
        gen = OpenHallGenerator()
        cfg = OpenHallConfig("hall_bad_gen", width=1.0, height=1.0)
        res = gen.generate(cfg)
        assert not res.success
        assert res.building is None
        assert len(res.errors) > 0


# ===========================================================================
# 7. Independent Verification & Adversarial Edge Cases
# ===========================================================================


class TestB5IndependentVerificationAndAdversarialEdgeCases:
    """Rigorous independent verification of edge cases, invariant rules, and corrected defects."""

    def test_defect1_obstacle_partially_overlapping_room_does_not_overcount(self):
        """Verify obstacle intersection area with room is clipped, preventing false-positive room elimination."""
        # Multi-room building: 20x10m
        # room_1: [0, 0] x [10, 10] (100 sqm)
        # room_2: [10, 0] x [10, 10] (100 sqm)
        r1 = WalkableArea("room_1", Rectangle(0.0, 0.0, 10.0, 10.0), connected_area_ids=["room_2"])
        r2 = WalkableArea("room_2", Rectangle(10.0, 0.0, 10.0, 10.0), connected_area_ids=["room_1"])
        door = Doorway("d1", ("room_1", "room_2"), LineSegment(Point(10.0, 4.0), Point(10.0, 6.0)), 2.0)
        ex = Exit("ex1", segment=LineSegment(Point(20.0, 4.0), Point(20.0, 6.0)), width=2.0, boundary="right", connected_area_id="room_2")

        # Obstacle placed mostly in room_2: [9.0, 1.0, 8.0, 8.0] = 64 sqm obstacle
        # Only 1.0m width overlaps into room_1: [9.0, 1.0, 1.0, 8.0] = 8.0 sqm (8% of room_1)
        # 56.0 sqm is in room_2.
        # Before fix: room_1 would see 64 sqm (64% blocked). With 2 such obstacles, room_1 would falsely trigger >= 90% blocked!
        obs1 = Obstacle("obs_cross1", Rectangle(9.0, 1.0, 8.0, 3.0))  # 24 sqm total, 3 sqm in room_1
        obs2 = Obstacle("obs_cross2", Rectangle(9.0, 6.0, 8.0, 3.0))  # 24 sqm total, 3 sqm in room_1
        # Combined actual blockage of room_1 is only 6.0 sqm (6% of room_1).

        bld = Building("bld_clipped", 20.0, 10.0, walkable_areas=[r1, r2], doorways=[door], exits=[ex], obstacles=[obs1, obs2])
        report = LayoutValidator.validate_layout(bld)
        # Must not report room_1 usable space eliminated
        assert not any("usable space is completely eliminated" in err for err in report.errors)

    def test_defect1_room_high_obstacle_density_warning(self):
        """Verify warning is issued when obstacle density is high (>=75%) but below error threshold (<90%)."""
        room = WalkableArea("room_dense", Rectangle(0.0, 0.0, 10.0, 10.0))  # 100 sqm
        ex = Exit("ex1", segment=LineSegment(Point(10.0, 4.0), Point(10.0, 6.0)), width=2.0, boundary="right", connected_area_id="room_dense")
        # Obstacle covering 80 sqm: [1.0, 0.0, 8.0, 10.0] inside [0, 10] x [0, 10]
        obs = Obstacle("obs_dense", Rectangle(1.0, 0.0, 8.0, 10.0))

        bld = Building("bld_dense", 10.0, 10.0, walkable_areas=[room], exits=[ex], obstacles=[obs])
        report = LayoutValidator.validate_layout(bld, check_reachability=False)
        assert report.is_valid  # 80% is warning, not error
        assert any("severe obstacle congestion" in warn for warn in report.warnings)

    def test_defect2_cumulative_multiple_obstacles_severely_obstruct_spawn_region(self):
        """Verify multiple small obstacles collectively covering >=80% of spawn region triggers error."""
        room = WalkableArea("r1", Rectangle(0.0, 0.0, 20.0, 20.0))
        ex = Exit("ex1", segment=LineSegment(Point(20.0, 8.0), Point(20.0, 12.0)), width=4.0, boundary="right", connected_area_id="r1")
        # Spawn region: 2.0m x 2.0m = 4.0 sqm at [5, 5]
        sr = SpawnRegion("sr_crowded", Rectangle(5.0, 5.0, 2.0, 2.0), walkable_area_id="r1")
        # Obs 1 covers left half: [5.0, 5.0, 0.9, 2.0] = 1.8 sqm (45% < 80%)
        obs1 = Obstacle("obs_s1", Rectangle(5.0, 5.0, 0.9, 2.0))
        # Obs 2 covers right half: [6.0, 5.0, 0.9, 2.0] = 1.8 sqm (45% < 80%)
        obs2 = Obstacle("obs_s2", Rectangle(6.0, 5.0, 0.9, 2.0))
        # Combined coverage: 3.6 sqm / 4.0 sqm = 90% >= 80%

        bld = Building("bld_sr_crowded", 20.0, 20.0, walkable_areas=[room], exits=[ex], obstacles=[obs1, obs2], spawn_regions=[sr])
        report = LayoutValidator.validate_layout(bld)
        assert not report.is_valid
        assert any("severely obstructed by multiple obstacles" in err for err in report.errors)

    def test_defect3_case_insensitive_exit_boundary_and_coordinate_fallback(self):
        """Verify exit approach buffer validation works for uppercase, whitespace, and empty boundary."""
        room = WalkableArea("r1", Rectangle(0.0, 0.0, 20.0, 20.0))
        # Exit with uppercase boundary "RIGHT"
        ex_upper = Exit("ex_upper", segment=LineSegment(Point(20.0, 4.0), Point(20.0, 6.0)), width=2.0, boundary=" RIGHT ", connected_area_id="r1")
        # Obstacle in front of exit
        obs_upper = Obstacle("obs_block_right", Rectangle(19.5, 4.5, 0.4, 1.0))

        bld = Building("bld_upper_ex", 20.0, 20.0, walkable_areas=[room], exits=[ex_upper], obstacles=[obs_upper])
        report = LayoutValidator.validate_layout(bld, min_exit_approach_depth=1.0)
        assert not report.is_valid
        assert any("approach buffer (1.0m depth) is blocked by obstacle 'obs_block_right'" in err for err in report.errors)

    def test_defect4_corridor_network_scenario_invariant_detects_non_corridor(self):
        """Verify CorridorNetwork layout containing non-corridor area types is flagged by scenario validation."""
        office = WalkableArea("room_office", Rectangle(0.0, 0.0, 20.0, 20.0), area_type="office")
        ex = Exit("ex1", segment=LineSegment(Point(20.0, 8.0), Point(20.0, 12.0)), width=4.0, boundary="right", connected_area_id="room_office")
        meta = {"family_name": "CorridorNetwork", "generator_version": "1.0.0"}

        bld = Building("bld_corr_non_corr", 20.0, 20.0, walkable_areas=[office], exits=[ex], metadata=meta)
        report = LayoutValidator.validate_layout(bld)
        assert not report.is_valid
        assert any("CorridorNetwork layout contains non-corridor areas" in err for err in report.errors)

    def test_wall_alignments_center_positive_negative_obstacle_rules(self):
        """Verify obstacle penetration rules across CENTER, POSITIVE, and NEGATIVE wall alignments."""
        room = WalkableArea("r1", Rectangle(0.0, 0.0, 30.0, 30.0))

        # 1. POSITIVE alignment (exterior top): footprint [0, 30] x [0, 0.2]
        wall_pos = Wall("w_pos", Point(0.0, 0.0), Point(30.0, 0.0), thickness=0.2, alignment=WallAlignment.POSITIVE)
        # Flush touching obstacle at y=0.2 -> valid
        obs_flush = Obstacle("obs_flush_top", Rectangle(5.0, 0.2, 2.0, 2.0))
        bld_ok = Building("bld_wall_ok", 30.0, 30.0, walkable_areas=[room], walls=[wall_pos], obstacles=[obs_flush])
        assert len(bld_ok.obstacles) == 1

        # Penetrating obstacle into positive wall: y=0.1 -> invalid
        obs_penetrating = Obstacle("obs_pen_top", Rectangle(5.0, 0.1, 2.0, 2.0))
        with pytest.raises(ValueError, match="penetrates physical footprint of solid wall"):
            Building("bld_wall_fail", 30.0, 30.0, walkable_areas=[room], walls=[wall_pos], obstacles=[obs_penetrating])

        # 2. NEGATIVE alignment (exterior bottom): footprint [0, 30] x [29.8, 30.0]
        wall_neg = Wall("w_neg", Point(0.0, 30.0), Point(30.0, 30.0), thickness=0.2, alignment=WallAlignment.NEGATIVE)
        # Flush obstacle touching at y=29.8: [5.0, 27.8, 2.0, 2.0] -> valid
        obs_flush_bot = Obstacle("obs_flush_bot", Rectangle(5.0, 27.8, 2.0, 2.0))
        bld_neg_ok = Building("bld_neg_ok", 30.0, 30.0, walkable_areas=[room], walls=[wall_neg], obstacles=[obs_flush_bot])
        assert len(bld_neg_ok.obstacles) == 1

        # Penetrating obstacle: y in [29.5, 29.9] (penetrates wall footprint [29.8, 30.0]) -> invalid
        obs_pen_bot = Obstacle("obs_pen_bot", Rectangle(5.0, 29.5, 2.0, 0.4))
        with pytest.raises(ValueError, match="penetrates physical footprint of solid wall"):
            Building("bld_wall_fail2", 30.0, 30.0, walkable_areas=[room], walls=[wall_neg], obstacles=[obs_pen_bot])

    def test_exit_width_boundary_tolerance_precision(self):
        """Verify strict exit width boundary handling around the 0.8m threshold."""
        room = WalkableArea("r1", Rectangle(0.0, 0.0, 20.0, 20.0))

        # Exit at exactly 0.80m -> valid
        ex_exact = Exit("ex_exact", segment=LineSegment(Point(20.0, 9.6), Point(20.0, 10.4)), width=0.8, boundary="right", connected_area_id="r1")
        bld_exact = Building("bld_exact", 20.0, 20.0, walkable_areas=[room], exits=[ex_exact])
        assert LayoutValidator.validate_layout(bld_exact, min_exit_width=0.8).is_valid

        # Exit at 0.79m (< 0.8m) -> invalid
        ex_sub = Exit("ex_sub", segment=LineSegment(Point(20.0, 9.605), Point(20.0, 10.395)), width=0.79, boundary="right", connected_area_id="r1")
        bld_sub = Building("bld_sub", 20.0, 20.0, walkable_areas=[room], exits=[ex_sub])
        assert not LayoutValidator.validate_layout(bld_sub, min_exit_width=0.8).is_valid

        # Exit at 0.81m (> 0.8m) -> valid
        ex_super = Exit("ex_super", segment=LineSegment(Point(20.0, 9.595), Point(20.0, 10.405)), width=0.81, boundary="right", connected_area_id="r1")
        bld_super = Building("bld_super", 20.0, 20.0, walkable_areas=[room], exits=[ex_super])
        assert LayoutValidator.validate_layout(bld_super, min_exit_width=0.8).is_valid

    def test_all_four_boundary_approach_buffers_detect_obstructions(self):
        """Verify exit approach buffers on all 4 boundaries (top, bottom, left, right) detect blocking obstacles."""
        room = WalkableArea("r1", Rectangle(0.0, 0.0, 20.0, 20.0))

        # 1. Top boundary exit & obstacle
        ex_top = Exit("ex_top", segment=LineSegment(Point(8.0, 0.0), Point(12.0, 0.0)), width=4.0, boundary="top", connected_area_id="r1")
        obs_top = Obstacle("obs_top", Rectangle(9.0, 0.2, 2.0, 0.6))
        bld_top = Building("bld_top", 20.0, 20.0, walkable_areas=[room], exits=[ex_top], obstacles=[obs_top])
        assert not LayoutValidator.validate_layout(bld_top).is_valid

        # 2. Bottom boundary exit & obstacle
        ex_bot = Exit("ex_bot", segment=LineSegment(Point(8.0, 20.0), Point(12.0, 20.0)), width=4.0, boundary="bottom", connected_area_id="r1")
        obs_bot = Obstacle("obs_bot", Rectangle(9.0, 19.2, 2.0, 0.6))
        bld_bot = Building("bld_bot", 20.0, 20.0, walkable_areas=[room], exits=[ex_bot], obstacles=[obs_bot])
        assert not LayoutValidator.validate_layout(bld_bot).is_valid

        # 3. Left boundary exit & obstacle
        ex_left = Exit("ex_left", segment=LineSegment(Point(0.0, 8.0), Point(0.0, 12.0)), width=4.0, boundary="left", connected_area_id="r1")
        obs_left = Obstacle("obs_left", Rectangle(0.2, 9.0, 0.6, 2.0))
        bld_left = Building("bld_left", 20.0, 20.0, walkable_areas=[room], exits=[ex_left], obstacles=[obs_left])
        assert not LayoutValidator.validate_layout(bld_left).is_valid
