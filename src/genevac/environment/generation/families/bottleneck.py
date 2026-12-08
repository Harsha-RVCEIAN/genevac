"""Bottleneck Constriction layout generator."""

from __future__ import annotations

import datetime
from typing import List, Optional
import random

from genevac.environment.geometry import LineSegment, Point, Rectangle
from genevac.environment.models import Building, Doorway, Exit, Obstacle, WalkableArea
from genevac.environment.generation.base import (
    BaseLayoutGenerator,
    GenerationMetadata,
    GenerationResult,
)
from genevac.environment.generation.complexity import compute_layout_complexity
from genevac.environment.generation.composer import GeometryComposer
from genevac.environment.generation.config import BottleneckConfig
from genevac.environment.generation.obstacles import ObstacleGenerator
from genevac.environment.generation.validation import LayoutValidator


class BottleneckGenerator(BaseLayoutGenerator[BottleneckConfig]):
    """Procedural generator for Bottleneck Constriction layouts."""

    @property
    def family_name(self) -> str:
        return "BottleneckConstriction"

    @property
    def version(self) -> str:
        return "1.0.0"

    def validate_configuration(self, config: BottleneckConfig) -> List[str]:
        return config.validate()

    def generate(self, config: BottleneckConfig, seed: Optional[int] = None) -> GenerationResult:
        errors = self.validate_configuration(config)
        effective_seed = seed if seed is not None else config.seed

        metadata = GenerationMetadata(
            family_name=self.family_name,
            generator_version=self.version,
            seed=effective_seed,
            parameters={
                "room_width": config.room_width,
                "room_height": config.room_height,
                "constriction_width": config.constriction_width,
                "constriction_offset": config.constriction_offset,
                "orientation": config.orientation,
                "exit_width": config.exit_width,
                "exit_boundary": config.exit_boundary,
                "wall_thickness": config.wall_thickness,
                "num_chambers": config.num_chambers,
                "constriction_count": config.constriction_count,
            },
            generated_at=datetime.datetime.utcnow().isoformat(),
        )

        if errors:
            return GenerationResult(building=None, metadata=metadata, success=False, errors=errors)

        try:
            if config.orientation == "horizontal":
                building = self._generate_horizontal(config, effective_seed)
            else:
                building = self._generate_vertical(config, effective_seed)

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

    def _generate_horizontal(self, config: BottleneckConfig, seed: Optional[int] = None) -> Building:
        k = config.num_chambers
        total_width = config.room_width * float(k)
        total_height = config.room_height

        # 1. Walkable Areas
        walkable_areas: List[WalkableArea] = []
        for i in range(k):
            if i == 0:
                r_id = "room_origin"
            elif i == k - 1:
                r_id = "room_egress"
            else:
                r_id = f"room_chamber_{i}"

            conn_ids: List[str] = []
            if i > 0:
                conn_ids.append("room_origin" if i - 1 == 0 else f"room_chamber_{i-1}")
            if i < k - 1:
                conn_ids.append("room_egress" if i + 1 == k - 1 else f"room_chamber_{i+1}")

            walkable_areas.append(
                WalkableArea(
                    id=r_id,
                    bounds=Rectangle(float(i) * config.room_width, 0.0, config.room_width, config.room_height),
                    connected_area_ids=conn_ids,
                    area_type="room",
                )
            )

        # 2. Constriction Doorways and interior dividing walls
        doorways: List[Doorway] = []
        int_walls: List[Any] = []

        c_widths = (
            list(config.constriction_widths)
            if config.constriction_widths is not None
            else [config.constriction_width] * config.constriction_count
        )
        c_offsets = (
            list(config.constriction_offsets)
            if config.constriction_offsets is not None
            else [config.constriction_offset] * config.constriction_count
        )

        for i in range(1, k):
            shared_x = float(i) * config.room_width
            shared_seg = LineSegment(Point(shared_x, 0.0), Point(shared_x, total_height))
            area_a_id = walkable_areas[i - 1].id
            area_b_id = walkable_areas[i].id

            wall_doorways: List[Doorway] = []
            for c_idx in range(config.constriction_count):
                if k == 2 and config.constriction_count == 1:
                    d_id = "door_constriction"
                else:
                    d_id = f"door_constriction_{i}_{c_idx}"

                door = GeometryComposer.create_doorway_on_boundary(
                    doorway_id=d_id,
                    area_a_id=area_a_id,
                    area_b_id=area_b_id,
                    boundary_seg=shared_seg,
                    width=c_widths[c_idx],
                    offset=c_offsets[c_idx],
                )
                wall_doorways.append(door)

            doorways.extend(wall_doorways)
            div_walls = GeometryComposer.create_interior_wall_with_doors(
                wall_seg=shared_seg,
                doorways=wall_doorways,
                wall_thickness=config.wall_thickness,
                id_prefix=f"wall_divider_{i}" if k > 2 else "wall_divider",
            )
            int_walls.extend(div_walls)

        # 3. Exterior Exit on egress boundary
        exit_b = config.exit_boundary if config.exit_boundary is not None else "right"
        if exit_b == "right":
            exit_mid_y = total_height / 2.0
            half_ex = config.exit_width / 2.0
            exit_seg = LineSegment(
                Point(total_width, exit_mid_y - half_ex),
                Point(total_width, exit_mid_y + half_ex),
            )
        elif exit_b == "bottom":
            exit_mid_x = float(k - 1) * config.room_width + config.room_width / 2.0
            half_ex = config.exit_width / 2.0
            exit_seg = LineSegment(
                Point(exit_mid_x - half_ex, total_height),
                Point(exit_mid_x + half_ex, total_height),
            )
        else:  # top
            exit_mid_x = float(k - 1) * config.room_width + config.room_width / 2.0
            half_ex = config.exit_width / 2.0
            exit_seg = LineSegment(
                Point(exit_mid_x - half_ex, 0.0),
                Point(exit_mid_x + half_ex, 0.0),
            )

        egress_exit = Exit(
            id="exit_egress",
            boundary=exit_b,
            segment=exit_seg,
            width=config.exit_width,
            connected_area_id="room_egress",
            is_open=True,
        )
        exits = [egress_exit]

        # 4. Exterior Walls split around exits
        walls = GeometryComposer.create_exterior_walls(
            width=total_width,
            height=total_height,
            exits=exits,
            wall_thickness=config.wall_thickness,
            id_prefix="wall_ext",
        )
        walls.extend(int_walls)

        # 5. Obstacles
        obstacles: List[Obstacle] = []
        if config.obstacle_config is not None:
            obstacles = ObstacleGenerator.place_obstacles(
                walkable_areas=walkable_areas,
                doorways=doorways,
                exits=exits,
                spawn_regions=[],
                config=config.obstacle_config,
                seed=seed,
                id_prefix="obs",
            )

        return Building(
            id=config.building_id,
            width=total_width,
            height=total_height,
            walkable_areas=walkable_areas,
            walls=walls,
            doorways=doorways,
            exits=exits,
            obstacles=obstacles,
        )

    def _generate_vertical(self, config: BottleneckConfig, seed: Optional[int] = None) -> Building:
        k = config.num_chambers
        total_width = config.room_width
        total_height = config.room_height * float(k)

        # 1. Walkable Areas
        walkable_areas: List[WalkableArea] = []
        for i in range(k):
            if i == 0:
                r_id = "room_origin"
            elif i == k - 1:
                r_id = "room_egress"
            else:
                r_id = f"room_chamber_{i}"

            conn_ids: List[str] = []
            if i > 0:
                conn_ids.append("room_origin" if i - 1 == 0 else f"room_chamber_{i-1}")
            if i < k - 1:
                conn_ids.append("room_egress" if i + 1 == k - 1 else f"room_chamber_{i+1}")

            walkable_areas.append(
                WalkableArea(
                    id=r_id,
                    bounds=Rectangle(0.0, float(i) * config.room_height, config.room_width, config.room_height),
                    connected_area_ids=conn_ids,
                    area_type="room",
                )
            )

        # 2. Constriction Doorways and interior dividing walls
        doorways: List[Doorway] = []
        int_walls: List[Any] = []

        c_widths = (
            list(config.constriction_widths)
            if config.constriction_widths is not None
            else [config.constriction_width] * config.constriction_count
        )
        c_offsets = (
            list(config.constriction_offsets)
            if config.constriction_offsets is not None
            else [config.constriction_offset] * config.constriction_count
        )

        for i in range(1, k):
            shared_y = float(i) * config.room_height
            shared_seg = LineSegment(Point(0.0, shared_y), Point(total_width, shared_y))
            area_a_id = walkable_areas[i - 1].id
            area_b_id = walkable_areas[i].id

            wall_doorways: List[Doorway] = []
            for c_idx in range(config.constriction_count):
                if k == 2 and config.constriction_count == 1:
                    d_id = "door_constriction"
                else:
                    d_id = f"door_constriction_{i}_{c_idx}"

                door = GeometryComposer.create_doorway_on_boundary(
                    doorway_id=d_id,
                    area_a_id=area_a_id,
                    area_b_id=area_b_id,
                    boundary_seg=shared_seg,
                    width=c_widths[c_idx],
                    offset=c_offsets[c_idx],
                )
                wall_doorways.append(door)

            doorways.extend(wall_doorways)
            div_walls = GeometryComposer.create_interior_wall_with_doors(
                wall_seg=shared_seg,
                doorways=wall_doorways,
                wall_thickness=config.wall_thickness,
                id_prefix=f"wall_divider_{i}" if k > 2 else "wall_divider",
            )
            int_walls.extend(div_walls)

        # 3. Exterior Exit on egress boundary
        exit_b = config.exit_boundary if config.exit_boundary is not None else "bottom"
        if exit_b == "bottom":
            exit_mid_x = total_width / 2.0
            half_ex = config.exit_width / 2.0
            exit_seg = LineSegment(
                Point(exit_mid_x - half_ex, total_height),
                Point(exit_mid_x + half_ex, total_height),
            )
        elif exit_b == "left":
            exit_mid_y = float(k - 1) * config.room_height + config.room_height / 2.0
            half_ex = config.exit_width / 2.0
            exit_seg = LineSegment(
                Point(0.0, exit_mid_y - half_ex),
                Point(0.0, exit_mid_y + half_ex),
            )
        else:  # right
            exit_mid_y = float(k - 1) * config.room_height + config.room_height / 2.0
            half_ex = config.exit_width / 2.0
            exit_seg = LineSegment(
                Point(total_width, exit_mid_y - half_ex),
                Point(total_width, exit_mid_y + half_ex),
            )

        egress_exit = Exit(
            id="exit_egress",
            boundary=exit_b,
            segment=exit_seg,
            width=config.exit_width,
            connected_area_id="room_egress",
            is_open=True,
        )
        exits = [egress_exit]

        # 4. Exterior Walls split around exits
        walls = GeometryComposer.create_exterior_walls(
            width=total_width,
            height=total_height,
            exits=exits,
            wall_thickness=config.wall_thickness,
            id_prefix="wall_ext",
        )
        walls.extend(int_walls)

        # 5. Obstacles
        obstacles: List[Obstacle] = []
        if config.obstacle_config is not None:
            obstacles = ObstacleGenerator.place_obstacles(
                walkable_areas=walkable_areas,
                doorways=doorways,
                exits=exits,
                spawn_regions=[],
                config=config.obstacle_config,
                seed=seed,
                id_prefix="obs",
            )

        return Building(
            id=config.building_id,
            width=total_width,
            height=total_height,
            walkable_areas=walkable_areas,
            walls=walls,
            doorways=doorways,
            exits=exits,
            obstacles=obstacles,
        )
