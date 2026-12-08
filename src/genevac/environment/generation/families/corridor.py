"""Corridor Network layout generator (straight corridors, T-junctions, L-junctions)."""

from __future__ import annotations

import datetime
from typing import List, Optional

from genevac.environment.geometry import (
    LineSegment,
    Point,
    Rectangle,
    Wall,
    WallAlignment,
    WallType,
)
from genevac.environment.models import Building, Doorway, Exit, WalkableArea
from genevac.environment.generation.base import (
    BaseLayoutGenerator,
    GenerationMetadata,
    GenerationResult,
)
from genevac.environment.generation.complexity import compute_layout_complexity
from genevac.environment.generation.composer import GeometryComposer
from genevac.environment.generation.config import CorridorNetworkConfig
from genevac.environment.generation.validation import LayoutValidator


class CorridorNetworkGenerator(BaseLayoutGenerator[CorridorNetworkConfig]):
    """Procedural generator for Corridor Network layouts."""

    @property
    def family_name(self) -> str:
        return "CorridorNetwork"

    @property
    def version(self) -> str:
        return "1.0.0"

    def validate_configuration(self, config: CorridorNetworkConfig) -> List[str]:
        return config.validate()

    def generate(self, config: CorridorNetworkConfig, seed: Optional[int] = None) -> GenerationResult:
        errors = self.validate_configuration(config)
        effective_seed = seed if seed is not None else config.seed

        metadata = GenerationMetadata(
            family_name=self.family_name,
            generator_version=self.version,
            seed=effective_seed,
            parameters={
                "spine_length": config.spine_length,
                "spine_width": config.spine_width,
                "junction_type": config.junction_type,
                "branch_length": config.branch_length,
                "branch_width": config.branch_width,
                "branch_offset": config.branch_offset,
                "branch_side": config.branch_side,
                "exit_width": config.exit_width,
                "wall_thickness": config.wall_thickness,
            },
            generated_at=datetime.datetime.utcnow().isoformat(),
        )

        if errors:
            return GenerationResult(building=None, metadata=metadata, success=False, errors=errors)

        try:
            if config.junction_type == "STRAIGHT":
                building = self._generate_straight(config)
            elif config.junction_type == "T_JUNCTION":
                building = self._generate_t_junction(config)
            else:  # "L_JUNCTION"
                building = self._generate_l_junction(config)

            total_area = sum(a.bounds.width * a.bounds.height for a in building.walkable_areas)
            complexity = compute_layout_complexity(building)
            populated_meta = GenerationMetadata(
                family_name=self.family_name,
                generator_version=self.version,
                seed=effective_seed,
                parameters=metadata.parameters,
                room_count=len(building.walkable_areas),
                obstacle_count=len(building.obstacles),
                exit_count=len(building.exits),
                total_walkable_area=total_area,
                complexity_score=complexity.score,
                complexity_factors=complexity.factors,
                generated_at=metadata.generated_at,
            )
            meta_dict = populated_meta.to_dict()
            meta_dict.pop("generated_at", None)
            building.metadata = meta_dict

            # Layout Validation & Quality Assurance (B5)
            val_report = LayoutValidator.validate_layout(building)
            if not val_report.is_valid:
                return GenerationResult(
                    building=None,
                    metadata=populated_meta,
                    success=False,
                    errors=val_report.errors,
                    warnings=val_report.warnings,
                )

            return GenerationResult(
                building=building,
                metadata=populated_meta,
                success=True,
                warnings=val_report.warnings,
            )
        except Exception as exc:
            return GenerationResult(
                building=None,
                metadata=metadata,
                success=False,
                errors=[f"Generation exception: {exc}"],
            )

    def _generate_straight(self, config: CorridorNetworkConfig) -> Building:
        total_w = config.spine_length
        total_h = config.spine_width

        corridor = WalkableArea(
            id="corridor_main",
            bounds=Rectangle(0.0, 0.0, total_w, total_h),
            connected_area_ids=[],
            area_type="corridor",
        )
        walkable_areas = [corridor]

        # Exits at West and East
        half_ex = min(config.exit_width, total_h) / 2.0
        mid_y = total_h / 2.0
        ex_west = Exit(
            id="exit_west",
            boundary="left",
            segment=LineSegment(Point(0.0, mid_y - half_ex), Point(0.0, mid_y + half_ex)),
            width=half_ex * 2.0,
            connected_area_id="corridor_main",
            is_open=True,
        )
        ex_east = Exit(
            id="exit_east",
            boundary="right",
            segment=LineSegment(Point(total_w, mid_y - half_ex), Point(total_w, mid_y + half_ex)),
            width=half_ex * 2.0,
            connected_area_id="corridor_main",
            is_open=True,
        )
        exits = [ex_west, ex_east]

        # Walls on North and South boundaries (and remaining segments on West/East)
        walls = GeometryComposer.create_exterior_walls(
            width=total_w,
            height=total_h,
            exits=exits,
            wall_thickness=config.wall_thickness,
            id_prefix="wall_ext",
        )

        return Building(
            id=config.building_id,
            width=total_w,
            height=total_h,
            walkable_areas=walkable_areas,
            walls=walls,
            doorways=[],
            exits=exits,
            obstacles=[],
        )

    def _generate_t_junction(self, config: CorridorNetworkConfig) -> Building:
        # Spine runs along X: [0, spine_length] x [0, spine_width]
        # Branch attaches at Y = spine_width, running down to Y = spine_width + branch_length
        b_x_start = config.branch_offset - config.branch_width / 2.0
        b_x_end = config.branch_offset + config.branch_width / 2.0
        total_w = config.spine_length
        total_h = config.spine_width + config.branch_length

        spine = WalkableArea(
            id="corridor_spine",
            bounds=Rectangle(0.0, 0.0, total_w, config.spine_width),
            connected_area_ids=["corridor_branch"],
            area_type="corridor",
        )
        branch = WalkableArea(
            id="corridor_branch",
            bounds=Rectangle(b_x_start, config.spine_width, config.branch_width, config.branch_length),
            connected_area_ids=["corridor_spine"],
            area_type="corridor",
        )
        walkable_areas = [spine, branch]

        # Doorway at the junction interface
        door_seg = LineSegment(Point(b_x_start, config.spine_width), Point(b_x_end, config.spine_width))
        door = Doorway(
            id="door_spine_branch",
            connected_area_ids=("corridor_spine", "corridor_branch"),
            segment=door_seg,
            width=config.branch_width,
        )
        doorways = [door]

        # Exits at West, East, and South (bottom of branch)
        half_ex_y = min(config.exit_width, config.spine_width) / 2.0
        mid_spine_y = config.spine_width / 2.0
        ex_west = Exit(
            id="exit_west",
            boundary="left",
            segment=LineSegment(Point(0.0, mid_spine_y - half_ex_y), Point(0.0, mid_spine_y + half_ex_y)),
            width=half_ex_y * 2.0,
            connected_area_id="corridor_spine",
            is_open=True,
        )
        ex_east = Exit(
            id="exit_east",
            boundary="right",
            segment=LineSegment(Point(total_w, mid_spine_y - half_ex_y), Point(total_w, mid_spine_y + half_ex_y)),
            width=half_ex_y * 2.0,
            connected_area_id="corridor_spine",
            is_open=True,
        )
        half_ex_x = min(config.exit_width, config.branch_width) / 2.0
        mid_branch_x = config.branch_offset
        ex_south = Exit(
            id="exit_south",
            boundary="bottom",
            segment=LineSegment(Point(mid_branch_x - half_ex_x, total_h), Point(mid_branch_x + half_ex_x, total_h)),
            width=half_ex_x * 2.0,
            connected_area_id="corridor_branch",
            is_open=True,
        )
        exits = [ex_west, ex_east, ex_south]

        # Walls:
        t = config.wall_thickness
        walls: List[Wall] = [
            # Spine top wall
            Wall("wall_spine_top", Point(0.0, 0.0), Point(total_w, 0.0), t, WallType.EXTERIOR, WallAlignment.POSITIVE),
            # Spine bottom walls flanking junction doorway (expanding downwards away from spine interior)
            Wall("wall_spine_bottom_west", Point(0.0, config.spine_width), Point(b_x_start, config.spine_width), t, WallType.EXTERIOR, WallAlignment.NEGATIVE),
            Wall("wall_spine_bottom_east", Point(b_x_end, config.spine_width), Point(total_w, config.spine_width), t, WallType.EXTERIOR, WallAlignment.NEGATIVE),
            # Branch vertical side walls (expanding outwards from branch)
            Wall("wall_branch_left", Point(b_x_start, config.spine_width), Point(b_x_start, total_h), t, WallType.EXTERIOR, WallAlignment.NEGATIVE),
            Wall("wall_branch_right", Point(b_x_end, config.spine_width), Point(b_x_end, total_h), t, WallType.EXTERIOR, WallAlignment.POSITIVE),
        ]

        # Spine West exit walls
        w_openings = [(mid_spine_y - half_ex_y, mid_spine_y + half_ex_y)]
        for idx, (s, e) in enumerate(GeometryComposer.split_segment_by_intervals(0.0, config.spine_width, w_openings)):
            walls.append(Wall(f"wall_west_{idx}", Point(0.0, s), Point(0.0, e), t, WallType.EXTERIOR, WallAlignment.POSITIVE))

        # Spine East exit walls
        for idx, (s, e) in enumerate(GeometryComposer.split_segment_by_intervals(0.0, config.spine_width, w_openings)):
            walls.append(Wall(f"wall_east_{idx}", Point(total_w, s), Point(total_w, e), t, WallType.EXTERIOR, WallAlignment.NEGATIVE))

        # Branch South exit walls
        s_openings = [(mid_branch_x - half_ex_x, mid_branch_x + half_ex_x)]
        for idx, (s, e) in enumerate(GeometryComposer.split_segment_by_intervals(b_x_start, b_x_end, s_openings)):
            walls.append(Wall(f"wall_south_{idx}", Point(s, total_h), Point(e, total_h), t, WallType.EXTERIOR, WallAlignment.NEGATIVE))

        return Building(
            id=config.building_id,
            width=total_w,
            height=total_h,
            walkable_areas=walkable_areas,
            walls=walls,
            doorways=doorways,
            exits=exits,
            obstacles=[],
        )

    def _generate_l_junction(self, config: CorridorNetworkConfig) -> Building:
        # L-junction: Spine from X=0 to X=b_x_end, branch running south
        b_x_start = config.branch_offset - config.branch_width / 2.0
        b_x_end = config.branch_offset + config.branch_width / 2.0
        total_w = b_x_end
        total_h = config.spine_width + config.branch_length
        t = config.wall_thickness

        spine = WalkableArea(
            id="corridor_spine",
            bounds=Rectangle(0.0, 0.0, total_w, config.spine_width),
            connected_area_ids=["corridor_branch"],
            area_type="corridor",
        )
        branch = WalkableArea(
            id="corridor_branch",
            bounds=Rectangle(b_x_start, config.spine_width, config.branch_width, config.branch_length),
            connected_area_ids=["corridor_spine"],
            area_type="corridor",
        )
        walkable_areas = [spine, branch]

        # Doorway stops t before the exterior wall to prevent wall footprint intersection
        door_width = config.branch_width - t
        door_seg = LineSegment(Point(b_x_start, config.spine_width), Point(b_x_end - t, config.spine_width))
        door = Doorway(
            id="door_spine_branch",
            connected_area_ids=("corridor_spine", "corridor_branch"),
            segment=door_seg,
            width=door_width,
        )
        doorways = [door]

        # Exits at West and South
        half_ex_y = min(config.exit_width, config.spine_width) / 2.0
        mid_spine_y = config.spine_width / 2.0
        ex_west = Exit(
            id="exit_west",
            boundary="left",
            segment=LineSegment(Point(0.0, mid_spine_y - half_ex_y), Point(0.0, mid_spine_y + half_ex_y)),
            width=half_ex_y * 2.0,
            connected_area_id="corridor_spine",
            is_open=True,
        )
        half_ex_x = min(config.exit_width, config.branch_width) / 2.0
        mid_branch_x = config.branch_offset
        ex_south = Exit(
            id="exit_south",
            boundary="bottom",
            segment=LineSegment(Point(mid_branch_x - half_ex_x, total_h), Point(mid_branch_x + half_ex_x, total_h)),
            width=half_ex_x * 2.0,
            connected_area_id="corridor_branch",
            is_open=True,
        )
        exits = [ex_west, ex_south]

        walls: List[Wall] = [
            # Spine top wall
            Wall("wall_spine_top", Point(0.0, 0.0), Point(total_w, 0.0), t, WallType.EXTERIOR, WallAlignment.POSITIVE),
            # Spine bottom wall (west of branch)
            Wall("wall_spine_bottom_west", Point(0.0, config.spine_width), Point(b_x_start, config.spine_width), t, WallType.EXTERIOR, WallAlignment.NEGATIVE),
            # East exterior wall running continuous from top to bottom
            Wall("wall_east_continuous", Point(total_w, 0.0), Point(total_w, total_h), t, WallType.EXTERIOR, WallAlignment.NEGATIVE),
            # Branch left wall
            Wall("wall_branch_left", Point(b_x_start, config.spine_width), Point(b_x_start, total_h), t, WallType.EXTERIOR, WallAlignment.NEGATIVE),
        ]

        # Spine West exit walls
        w_openings = [(mid_spine_y - half_ex_y, mid_spine_y + half_ex_y)]
        for idx, (s, e) in enumerate(GeometryComposer.split_segment_by_intervals(0.0, config.spine_width, w_openings)):
            walls.append(Wall(f"wall_west_{idx}", Point(0.0, s), Point(0.0, e), t, WallType.EXTERIOR, WallAlignment.POSITIVE))

        # Branch South exit walls
        s_openings = [(mid_branch_x - half_ex_x, mid_branch_x + half_ex_x)]
        for idx, (s, e) in enumerate(GeometryComposer.split_segment_by_intervals(b_x_start, b_x_end, s_openings)):
            walls.append(Wall(f"wall_south_{idx}", Point(s, total_h), Point(e, total_h), t, WallType.EXTERIOR, WallAlignment.NEGATIVE))

        return Building(
            id=config.building_id,
            width=total_w,
            height=total_h,
            walkable_areas=walkable_areas,
            walls=walls,
            doorways=doorways,
            exits=exits,
            obstacles=[],
        )
