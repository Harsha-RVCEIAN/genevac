"""Phase 1 tests: Pavan Building layout compatibility for GenEvac-Sentinel MID.

Uses the actual canonical Pavan building layout (``building_main`` loaded from
``pavan-part1-reference/maps/building_main.json`` and ``create_initial_building()``)
to verify:
1. Layout conversion and direct-incompatibility proof vs MID environment contracts.
2. Building boundary preservation.
3. Wall and obstacle preservation (plus open doorway and exit portals).
4. Exit count and exact exit-ID preservation.
5. Coordinate origin, orientation, spatial units, and canonical spawn walkability.
6. Invalid or unsupported geometry rejection.
7. Deterministic conversion.

Does NOT invoke MID trajectory prediction or modify any MID source files.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from genevac.environment import EnvironmentMap
from genevac.environment.builder import create_initial_building
from genevac.environment.geometry import LineSegment, Point, Rectangle, Wall, WallAlignment, WallType
from genevac.environment.models import Building, Exit as BuildingExit, Obstacle as BuildingObstacle, WalkableArea
from genevac.environment.serialization import load_building
from genevac.prediction.interfaces import PredictionContext
from genevac.prediction.layout_raster import LAYOUT_CHANNEL_NAMES, SceneLayoutRaster
from genevac.prediction.mid import line_segment_intersects_box
from genevac.simulation.mid_layout_adapter import (
    AdaptedMIDLayout,
    MidLayoutCompatibilityError,
    building_to_environment_map,
    building_to_scene_layout_raster,
    convert_building_for_mid,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
BUILDING_MAIN_JSON = REPO_ROOT / "pavan-part1-reference" / "maps" / "building_main.json"

# Canonical 8-pedestrian spawn points from Pavan's create_default_pedestrian_cohort()
CANONICAL_SPAWN_POINTS = (
    ("ped_1", 8.0, 6.0, 0.3, "room_1", "exit_left"),
    ("ped_2", 14.0, 8.0, 0.3, "room_1", "exit_left"),
    ("ped_3", 28.0, 6.0, 0.3, "room_2", "exit_right"),
    ("ped_4", 35.0, 8.0, 0.3, "room_2", "exit_right"),
    ("ped_5", 20.0, 15.0, 0.3, "main_corridor", "exit_left"),
    ("ped_6", 12.0, 24.0, 0.3, "room_3", "exit_bottom"),
    ("ped_7", 28.0, 24.0, 0.3, "room_4", "exit_right"),
    ("ped_8", 35.0, 22.0, 0.3, "room_4", "exit_right"),
)


@pytest.fixture(scope="module")
def building_main() -> Building:
    assert BUILDING_MAIN_JSON.is_file(), f"Expected Pavan reference layout at {BUILDING_MAIN_JSON}"
    loaded = load_building(BUILDING_MAIN_JSON)
    built = create_initial_building()
    # Verify JSON and programmatic builder match identically
    assert loaded.id == built.id == "building_main"
    assert (loaded.width, loaded.height) == (built.width, built.height) == (40.0, 30.0)
    assert len(loaded.exits) == len(built.exits) == 3
    assert len(loaded.walls) == len(built.walls) == 17
    assert len(loaded.obstacles) == len(built.obstacles) == 4
    assert len(loaded.walkable_areas) == len(built.walkable_areas) == 5
    return loaded


class TestPhase1MidLayoutCompatibility:
    def test_1_direct_building_incompatible_and_adapter_produces_mid_contracts(self, building_main: Building) -> None:
        """Prove raw Building lacks EnvironmentMap interface while adapter produces exact MID targets."""
        assert not isinstance(building_main, EnvironmentMap)
        assert not hasattr(building_main, "is_walkable")
        assert not hasattr(building_main.exits[0], "position")
        with pytest.raises(TypeError):
            _a, _b, _c, _d = building_main.obstacles[0].bounds  # type: ignore[misc]

        adapted = convert_building_for_mid(building_main)
        assert isinstance(adapted, AdaptedMIDLayout)
        assert isinstance(adapted.environment_map, EnvironmentMap)
        assert isinstance(adapted.layout_raster, SceneLayoutRaster)
        assert adapted.layout_raster.has_valid_layout is True
        assert tuple(adapted.layout_raster.available_channels) == LAYOUT_CHANNEL_NAMES

        # PredictionContext accepts converted EnvironmentMap + SceneLayoutRaster metadata with exact exit IDs
        for ex_id in ("exit_left", "exit_right", "exit_bottom"):
            ctx = PredictionContext(
                environment=adapted.environment_map,
                target_exit_id=ex_id,
                metadata={"scene_layout": adapted.layout_raster},
            )
            assert ctx.target_exit_id == ex_id

    def test_2_building_boundary_preservation(self, building_main: Building) -> None:
        env = building_to_environment_map(building_main)
        raster = building_to_scene_layout_raster(building_main, resolution_m=0.25)

        assert env.width == pytest.approx(40.0)
        assert env.height == pytest.approx(30.0)
        assert raster.transform.bounds_m == (0.0, 0.0, 40.0, 30.0)
        assert raster.channels.shape == (4, 120, 160)

        # Out-of-bounds coordinates are strictly non-walkable
        assert env.is_walkable(-0.1, 15.0) is False
        assert env.is_walkable(40.1, 15.0) is False
        assert env.is_walkable(10.0, -0.1) is False
        assert env.is_walkable(10.0, 30.1) is False
        assert raster.sample_at_world_m(-1.0, 15.0)["walkable"] is None
        assert raster.sample_at_world_m(41.0, 15.0)["walkable"] is None

    def test_3_wall_and_obstacle_preservation_with_open_portals(self, building_main: Building) -> None:
        env = building_to_environment_map(building_main, include_walls=True)
        raster = building_to_scene_layout_raster(building_main, resolution_m=0.25)

        # 4 static obstacles + 17 physical wall footprints = 21 EnvironmentMap obstacles
        assert len(env.obstacles) == len(building_main.obstacles) + len(building_main.walls) == 21
        by_id = {obs.id: obs for obs in env.obstacles}

        # Static obstacles preserved identically
        for src_obs in building_main.obstacles:
            assert src_obs.id in by_id
            b = src_obs.bounds
            assert by_id[src_obs.id].bounds == pytest.approx((b.left, b.top, b.right, b.bottom))
            cx, cy = b.left + 0.5 * b.width, b.top + 0.5 * b.height
            assert env.is_walkable(cx, cy) is False
            q = raster.sample_at_world_m(cx, cy)
            assert q["obstacles"] == 1.0
            assert q["walkable"] == 0.0

        # All 17 physical walls preserved with exact footprint bounds
        for src_wall in building_main.walls:
            assert src_wall.id in by_id
            fp = src_wall.footprint
            assert by_id[src_wall.id].bounds == pytest.approx((fp.left, fp.top, fp.right, fp.bottom))

        # Interior divider wall between room_1 and room_2 (x=20, y in [0, 13.5]) blocks passage
        assert env.is_walkable(20.0, 6.0) is False
        assert any(
            line_segment_intersects_box((18.0, 6.0), (22.0, 6.0), obs.bounds)
            for obs in env.obstacles
        )
        # All 4 doorway midpoints remain walkable and unobstructed in EnvironmentMap & Raster
        for door in building_main.doorways:
            mx = 0.5 * (door.segment.start.x + door.segment.end.x)
            my = 0.5 * (door.segment.start.y + door.segment.end.y)
            assert env.is_walkable(mx, my, radius=0.3) is True
            q = raster.sample_at_world_m(mx, my)
            assert q["walkable"] == 1.0
            assert q["obstacles"] == 0.0

        # All 3 exit midpoints remain unobstructed by walls or obstacles
        for ex in building_main.exits:
            mx = 0.5 * (ex.segment.start.x + ex.segment.end.x)
            my = 0.5 * (ex.segment.start.y + ex.segment.end.y)
            assert env.is_walkable(mx, my, radius=0.0) is True
            # Step 0.5m inward from exit must be walkable with pedestrian radius 0.3m
            in_x = 0.5 if ex.boundary == "left" else (39.5 if ex.boundary == "right" else mx)
            in_y = 29.5 if ex.boundary == "bottom" else my
            assert env.is_walkable(in_x, in_y, radius=0.3) is True

    def test_4_exit_count_and_exact_exit_id_preservation(self, building_main: Building) -> None:
        env = building_to_environment_map(building_main)
        raster = building_to_scene_layout_raster(building_main, resolution_m=0.25)

        expected_exits = [
            ("exit_left", (0.0, 15.0), 2.0),
            ("exit_right", (40.0, 15.0), 2.0),
            ("exit_bottom", (10.0, 30.0), 2.0),
        ]
        assert len(env.exits) == 3
        assert [(ex.id, ex.position, ex.width) for ex in env.exits] == expected_exits
        assert raster.provenance["exit_ids"] == ["exit_left", "exit_right", "exit_bottom"]
        assert raster.annotated_exit_centers_m == ((0.0, 15.0), (40.0, 15.0), (10.0, 30.0))

        # Unknown exit ID rejected by PredictionContext
        with pytest.raises(Exception, match="not found in environment exits"):
            PredictionContext(environment=env, target_exit_id="exit_top_nonexistent")

    def test_5_coordinate_unit_consistency_and_canonical_spawn_walkability(self, building_main: Building) -> None:
        env = building_to_environment_map(building_main)
        raster = building_to_scene_layout_raster(building_main, resolution_m=0.25)

        assert raster.transform.dataset_units == "meters"
        assert raster.transform.meters_per_pixel == pytest.approx(1.0)
        assert raster.transform.resolution_xy_m == pytest.approx((0.25, 0.25))

        # Top-left origin (0, 0), +X right, +Y down: room_3 bottom-left obstacle is at x in [4,6], y in [20,21.5]
        # Verify row increases with +Y and col increases with +X
        r_north, c_west = raster.transform.world_m_to_raster(5.0, 4.75)
        r_south, c_east = raster.transform.world_m_to_raster(25.0, 20.75)
        assert c_east > c_west
        assert r_south > r_north

        # All 8 canonical Pavan spawn points are valid walkable positions in both MID representations
        for ped_id, px, py, radius, _area_id, exit_id in CANONICAL_SPAWN_POINTS:
            assert env.is_walkable(px, py, radius=radius) is True, f"Spawn {ped_id} not walkable in EnvironmentMap"
            q = raster.sample_at_world_m(px, py)
            assert q["walkable"] == 1.0, f"Spawn {ped_id} not walkable in SceneLayoutRaster"
            assert q["obstacles"] == 0.0
            assert q["signed_distance"] is not None and q["signed_distance"] > 0.0
            assert any(ex.id == exit_id for ex in env.exits)

    def test_6_invalid_or_unsupported_geometry_rejected(self) -> None:
        # 1. Non-Building input rejected
        with pytest.raises(TypeError, match="Building"):
            building_to_environment_map(EnvironmentMap(40.0, 30.0))  # type: ignore[arg-type]

        # 2. Missing exits rejected
        area_full = WalkableArea(id="hall", bounds=Rectangle(0.0, 0.0, 10.0, 10.0))
        b_no_exits = Building(id="no_exits", width=10.0, height=10.0, walkable_areas=[area_full])
        with pytest.raises(MidLayoutCompatibilityError, match="no exits"):
            building_to_environment_map(b_no_exits)

        # 3. Closed exit rejected by default
        closed_exit = BuildingExit(
            id="exit_closed",
            segment=LineSegment(Point(10.0, 4.0), Point(10.0, 6.0)),
            width=2.0,
            boundary="right",
            connected_area_id="hall",
            is_open=False,
        )
        b_closed = Building(id="closed_ex", width=10.0, height=10.0, walkable_areas=[area_full], exits=[closed_exit])
        with pytest.raises(MidLayoutCompatibilityError, match="closed"):
            building_to_environment_map(b_closed)

        # 4. Diagonal wall rejected (AABB footprint would distort diagonal wall)
        open_exit = BuildingExit(
            id="exit_open",
            segment=LineSegment(Point(10.0, 4.0), Point(10.0, 6.0)),
            width=2.0,
            boundary="right",
            connected_area_id="hall",
            is_open=True,
        )
        diag_wall = Wall(
            id="wall_diag",
            start=Point(2.0, 2.0),
            end=Point(6.0, 6.0),
            thickness=0.2,
            wall_type=WallType.INTERIOR,
            alignment=WallAlignment.CENTER,
        )
        b_diag = Building(
            id="diag_b",
            width=10.0,
            height=10.0,
            walkable_areas=[area_full],
            walls=[diag_wall],
            exits=[open_exit],
        )
        with pytest.raises(MidLayoutCompatibilityError, match="diagonal"):
            building_to_environment_map(b_diag)

        # 5. Partial walkable coverage (uncovered void corner) rejected for EnvironmentMap
        l_area = WalkableArea(id="partial_hall", bounds=Rectangle(0.0, 0.0, 10.0, 6.0))
        l_exit = BuildingExit(
            id="exit_r",
            segment=LineSegment(Point(10.0, 2.0), Point(10.0, 4.0)),
            width=2.0,
            boundary="right",
            connected_area_id="partial_hall",
            is_open=True,
        )
        b_void = Building(id="void_b", width=10.0, height=10.0, walkable_areas=[l_area], exits=[l_exit])
        with pytest.raises(MidLayoutCompatibilityError, match="uncovered void"):
            building_to_environment_map(b_void)

        # 6. Invalid raster resolution rejected
        with pytest.raises(MidLayoutCompatibilityError, match="resolution_m"):
            building_to_scene_layout_raster(b_void, resolution_m=0.0)

    def test_7_deterministic_conversion_and_read_only_source(self, building_main: Building) -> None:
        snapshot_before = (
            building_main.id,
            building_main.width,
            building_main.height,
            [(e.id, e.segment.as_tuple(), e.width, e.is_open) for e in building_main.exits],
            [(w.id, w.segment.as_tuple(), w.thickness) for w in building_main.walls],
            [(o.id, o.bounds) for o in building_main.obstacles],
        )

        a1 = convert_building_for_mid(building_main)
        a2 = convert_building_for_mid(building_main)

        assert a1.environment_map.width == a2.environment_map.width
        assert a1.environment_map.height == a2.environment_map.height
        assert a1.environment_map.exits == a2.environment_map.exits
        assert a1.environment_map.obstacles == a2.environment_map.obstacles
        assert np.array_equal(a1.layout_raster.channels, a2.layout_raster.channels)
        assert a1.layout_raster.annotated_exit_centers_m == a2.layout_raster.annotated_exit_centers_m
        assert a1.exit_ids == a2.exit_ids
        assert a1.wall_ids == a2.wall_ids
        assert a1.obstacle_ids == a2.obstacle_ids

        snapshot_after = (
            building_main.id,
            building_main.width,
            building_main.height,
            [(e.id, e.segment.as_tuple(), e.width, e.is_open) for e in building_main.exits],
            [(w.id, w.segment.as_tuple(), w.thickness) for w in building_main.walls],
            [(o.id, o.bounds) for o in building_main.obstacles],
        )
        assert snapshot_before == snapshot_after
