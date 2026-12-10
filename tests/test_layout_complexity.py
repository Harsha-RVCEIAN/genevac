"""Unit and integration tests for layout complexity metric calculation."""

from __future__ import annotations

import pytest

from genevac.environment.generation import (
    BottleneckConfig,
    BottleneckGenerator,
    CorridorNetworkConfig,
    CorridorNetworkGenerator,
    MultiRoomConfig,
    MultiRoomGenerator,
    OpenHallConfig,
    OpenHallGenerator,
    compute_layout_complexity,
)
from genevac.environment.serialization import (
    building_from_dict,
    building_to_dict,
    load_building,
    save_building,
)


class TestLayoutComplexityMetric:
    """Tests for layout complexity calculation across all layout families."""

    def test_complexity_for_all_four_layout_families(self):
        """Verify complexity calculation succeeds for Bottleneck, OpenHall, Corridor, and MultiRoom."""
        # 1. Bottleneck
        b_res = BottleneckGenerator().generate(BottleneckConfig("b_test", room_width=20.0, room_height=15.0))
        assert b_res.success is True
        c_b = compute_layout_complexity(b_res.building)
        assert 0.0 <= c_b.score <= 1.0
        assert b_res.metadata.complexity_score == c_b.score
        assert b_res.building.complexity_score == c_b.score
        assert "bottleneck_severity" in c_b.factors

        # 2. Open Hall
        o_res = OpenHallGenerator().generate(OpenHallConfig("o_test", width=30.0, height=20.0, pillar_rows=2, pillar_cols=2))
        assert o_res.success is True
        c_o = compute_layout_complexity(o_res.building)
        assert 0.0 <= c_o.score <= 1.0
        assert o_res.metadata.complexity_score == c_o.score
        assert o_res.building.complexity_score == c_o.score
        assert "obstacle_density" in c_o.factors

        # 3. Corridor Network
        c_res = CorridorNetworkGenerator().generate(CorridorNetworkConfig("c_test", spine_length=30.0, junction_type="T_JUNCTION"))
        assert c_res.success is True
        c_c = compute_layout_complexity(c_res.building)
        assert 0.0 <= c_c.score <= 1.0
        assert c_res.metadata.complexity_score == c_c.score
        assert c_res.building.complexity_score == c_c.score

        # 4. MultiRoom
        m_res = MultiRoomGenerator().generate(MultiRoomConfig("m_test", num_rooms=4))
        assert m_res.success is True
        c_m = compute_layout_complexity(m_res.building)
        assert 0.0 <= c_m.score <= 1.0
        assert m_res.metadata.complexity_score == c_m.score
        assert m_res.building.complexity_score == c_m.score
        assert "compartmentalization" in c_m.factors

    def test_empty_open_hall_baseline_complexity_is_zero(self):
        """An unobstructed single-room open hall with 2 exits has minimal complexity (0.00)."""
        res = OpenHallGenerator().generate(OpenHallConfig("o_empty", width=40.0, height=30.0, pillar_rows=0, pillar_cols=0, exit_boundaries=("left", "right")))
        assert res.success is True
        c = compute_layout_complexity(res.building)
        assert c.score == 0.0
        assert c.factors["compartmentalization"] == 0.0
        assert c.factors["topological_density"] == 0.0
        assert c.factors["obstacle_density"] == 0.0
        assert c.factors["bottleneck_severity"] == 0.0

    def test_adding_obstacles_increases_complexity(self):
        """Adding pillars to an open hall strictly increases its complexity score."""
        gen = OpenHallGenerator()
        empty = gen.generate(OpenHallConfig("o_0", width=40.0, height=30.0, pillar_rows=0, pillar_cols=0))
        pillars_small = gen.generate(OpenHallConfig("o_4", width=40.0, height=30.0, pillar_rows=2, pillar_cols=2))
        pillars_large = gen.generate(OpenHallConfig("o_9", width=40.0, height=30.0, pillar_rows=3, pillar_cols=3))

        score_0 = compute_layout_complexity(empty.building).score
        score_4 = compute_layout_complexity(pillars_small.building).score
        score_9 = compute_layout_complexity(pillars_large.building).score

        assert score_0 < score_4 < score_9
        assert pillars_large.building.complexity_score == score_9

    def test_room_count_monotonically_increases_multi_room_complexity(self):
        """Increasing room count in a multi-room layout strictly increases compartmentalization and score."""
        gen = MultiRoomGenerator()
        b_2 = gen.generate(MultiRoomConfig("mr_2", num_rooms=2))
        b_4 = gen.generate(MultiRoomConfig("mr_4", num_rooms=4))
        b_8 = gen.generate(MultiRoomConfig("mr_8", num_rooms=8))

        c_2 = compute_layout_complexity(b_2.building)
        c_4 = compute_layout_complexity(b_4.building)
        c_8 = compute_layout_complexity(b_8.building)

        assert c_2.factors["compartmentalization"] < c_4.factors["compartmentalization"] < c_8.factors["compartmentalization"]
        assert c_2.score < c_4.score < c_8.score

    def test_narrowing_doorway_increases_bottleneck_severity(self):
        """A narrow doorway (e.g. 0.9m) has strictly higher bottleneck severity than a wide doorway (1.8m)."""
        gen = MultiRoomGenerator()
        wide = gen.generate(MultiRoomConfig("mr_wide", num_rooms=4, room_width=15.0, door_width=1.8))
        narrow = gen.generate(MultiRoomConfig("mr_narrow", num_rooms=4, room_width=15.0, door_width=0.9))

        c_wide = compute_layout_complexity(wide.building)
        c_narrow = compute_layout_complexity(narrow.building)

        assert c_wide.factors["bottleneck_severity"] < c_narrow.factors["bottleneck_severity"]
        assert c_wide.score < c_narrow.score

    def test_calculation_does_not_mutate_building(self):
        """Complexity calculation is purely functional and does not mutate any building attributes."""
        gen = MultiRoomGenerator()
        res = gen.generate(MultiRoomConfig("mr_immut", num_rooms=4))
        bld = res.building

        areas_before = [(a.id, a.bounds.left, a.bounds.width) for a in bld.walkable_areas]
        walls_before = len(bld.walls)
        doors_before = len(bld.doorways)

        c1 = compute_layout_complexity(bld)
        c2 = compute_layout_complexity(bld)

        assert c1.score == c2.score
        assert c1.factors == c2.factors
        assert [(a.id, a.bounds.left, a.bounds.width) for a in bld.walkable_areas] == areas_before
        assert len(bld.walls) == walls_before
        assert len(bld.doorways) == doors_before

    def test_complexity_metadata_persists_through_serialization(self, tmp_path):
        """Verify complexity score and factors survive round-trip JSON serialization and disk saving."""
        gen = MultiRoomGenerator()
        res = gen.generate(MultiRoomConfig("mr_ser", num_rooms=4))
        orig = res.building

        # Dict round-trip
        d = building_to_dict(orig)
        assert "metadata" in d
        assert "complexity_score" in d["metadata"]
        assert "complexity_factors" in d["metadata"]
        assert d["metadata"]["complexity_score"] == orig.complexity_score

        recon = building_from_dict(d)
        assert recon.complexity_score == orig.complexity_score
        assert recon.metadata["complexity_score"] == orig.complexity_score

        # File round-trip
        fpath = tmp_path / "complex_bldg.json"
        save_building(orig, fpath)
        loaded = load_building(fpath)
        assert loaded.complexity_score == orig.complexity_score

