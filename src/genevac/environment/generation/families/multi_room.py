"""Procedural generator for Multi-Room layouts with corridor-connected rooms."""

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
from genevac.environment.models import (
    Building,
    Doorway,
    Exit,
    Obstacle,
    SpawnRegion,
    WalkableArea,
)
from genevac.environment.generation.base import (
    BaseLayoutGenerator,
    GenerationMetadata,
    GenerationResult,
)
from genevac.environment.generation.complexity import compute_layout_complexity
from genevac.environment.generation.composer import GeometryComposer
from genevac.environment.generation.config import MultiRoomConfig
from genevac.environment.generation.obstacles import ObstacleGenerator
from genevac.environment.generation.validation import LayoutValidator


class MultiRoomGenerator(BaseLayoutGenerator[MultiRoomConfig]):
    """Procedural generator for Multi-Room corridor layouts.

    Supports configurable room counts (2, 4, 6, 8, etc.) arranged either:
    - 'flanking': Rooms evenly flanking both sides (North and South) of a central corridor.
    - 'single_sided': Rooms aligned along one side (North) of a corridor.
    """

    @property
    def family_name(self) -> str:
        return "MultiRoom"

    @property
    def version(self) -> str:
        return "1.0.0"

    def validate_configuration(self, config: MultiRoomConfig) -> List[str]:
        return config.validate()

    def generate(self, config: MultiRoomConfig, seed: Optional[int] = None) -> GenerationResult:
        errors = self.validate_configuration(config)
        effective_seed = seed if seed is not None else config.seed

        metadata = GenerationMetadata(
            family_name=self.family_name,
            generator_version=self.version,
            seed=effective_seed,
            parameters={
                "num_rooms": config.num_rooms,
                "room_width": config.room_width,
                "room_height": config.room_height,
                "corridor_width": config.corridor_width,
                "arrangement": config.arrangement,
                "door_width": config.door_width,
                "door_offset": config.door_offset,
                "exit_width": config.exit_width,
                "exit_boundaries": list(config.exit_boundaries),
                "wall_thickness": config.wall_thickness,
                "create_spawn_regions": config.create_spawn_regions,
            },
            generated_at=datetime.datetime.utcnow().isoformat(),
        )

        if errors:
            return GenerationResult(building=None, metadata=metadata, success=False, errors=errors)

        try:
            if config.arrangement == "flanking":
                building = self._generate_flanking(config, effective_seed)
            else:
                building = self._generate_single_sided(config, effective_seed)

            total_area = sum(a.bounds.width * a.bounds.height for a in building.walkable_areas)
            complexity = compute_layout_complexity(building)
            final_metadata = GenerationMetadata(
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
            meta_dict = final_metadata.to_dict()
            meta_dict.pop("generated_at", None)
            building.metadata = meta_dict

            # Layout Validation & Quality Assurance (B5)
            val_report = LayoutValidator.validate_layout(building)
            if not val_report.is_valid:
                return GenerationResult(
                    building=None,
                    metadata=final_metadata,
                    success=False,
                    errors=val_report.errors,
                    warnings=val_report.warnings,
                )

            return GenerationResult(
                building=building,
                metadata=final_metadata,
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

    def _generate_flanking(self, config: MultiRoomConfig, seed: Optional[int]) -> Building:
        k = config.num_rooms // 2
        total_w = k * config.room_width
        corr_top = config.room_height
        corr_bottom = config.room_height + config.corridor_width
        total_h = 2.0 * config.room_height + config.corridor_width

        # 1. Walkable Areas
        corridor = WalkableArea(
            id="corridor_main",
            bounds=Rectangle(0.0, corr_top, total_w, config.corridor_width),
            connected_area_ids=[],
            area_type="corridor",
        )
        walkable_areas: List[WalkableArea] = [corridor]
        north_doorways: List[Doorway] = []
        south_doorways: List[Doorway] = []
        spawn_regions: List[SpawnRegion] = []

        # North rooms
        for c in range(k):
            r_id = f"room_n_{c+1}"
            rx = c * config.room_width
            bounds = Rectangle(rx, 0.0, config.room_width, config.room_height)
            room = WalkableArea(id=r_id, bounds=bounds, connected_area_ids=["corridor_main"], area_type="room")
            walkable_areas.append(room)
            corridor.connected_area_ids.append(r_id)

            boundary_seg = LineSegment(Point(rx, corr_top), Point(rx + config.room_width, corr_top))
            door = GeometryComposer.create_doorway_on_boundary(
                doorway_id=f"door_room_n_{c+1}",
                area_a_id=r_id,
                area_b_id="corridor_main",
                boundary_seg=boundary_seg,
                width=config.door_width,
                offset=config.door_offset,
            )
            north_doorways.append(door)

            if config.create_spawn_regions:
                margin = min(0.5, config.room_width * 0.1)
                sr_w = max(config.room_width - 2.0 * margin, 0.5)
                sr_h = max(config.room_height - 2.0 * margin, 0.5)
                spawn_regions.append(
                    SpawnRegion(
                        id=f"spawn_{r_id}",
                        bounds=Rectangle(rx + margin, margin, sr_w, sr_h),
                        walkable_area_id=r_id,
                        weight=1.0,
                    )
                )

        # South rooms
        for c in range(k):
            r_id = f"room_s_{c+1}"
            rx = c * config.room_width
            bounds = Rectangle(rx, corr_bottom, config.room_width, config.room_height)
            room = WalkableArea(id=r_id, bounds=bounds, connected_area_ids=["corridor_main"], area_type="room")
            walkable_areas.append(room)
            corridor.connected_area_ids.append(r_id)

            boundary_seg = LineSegment(Point(rx, corr_bottom), Point(rx + config.room_width, corr_bottom))
            door = GeometryComposer.create_doorway_on_boundary(
                doorway_id=f"door_room_s_{c+1}",
                area_a_id=r_id,
                area_b_id="corridor_main",
                boundary_seg=boundary_seg,
                width=config.door_width,
                offset=config.door_offset,
            )
            south_doorways.append(door)

            if config.create_spawn_regions:
                margin = min(0.5, config.room_width * 0.1)
                sr_w = max(config.room_width - 2.0 * margin, 0.5)
                sr_h = max(config.room_height - 2.0 * margin, 0.5)
                spawn_regions.append(
                    SpawnRegion(
                        id=f"spawn_{r_id}",
                        bounds=Rectangle(rx + margin, corr_bottom + margin, sr_w, sr_h),
                        walkable_area_id=r_id,
                        weight=1.0,
                    )
                )

        doorways = north_doorways + south_doorways

        # 2. Exits along corridor spine
        exits: List[Exit] = []
        ex_w = min(config.exit_width, config.corridor_width)
        corr_mid_y = corr_top + config.corridor_width / 2.0

        if "left" in config.exit_boundaries:
            ex_left = Exit(
                id="exit_left",
                boundary="left",
                segment=LineSegment(Point(0.0, corr_mid_y - ex_w / 2.0), Point(0.0, corr_mid_y + ex_w / 2.0)),
                width=ex_w,
                connected_area_id="corridor_main",
                is_open=True,
            )
            exits.append(ex_left)

        if "right" in config.exit_boundaries:
            ex_right = Exit(
                id="exit_right",
                boundary="right",
                segment=LineSegment(Point(total_w, corr_mid_y - ex_w / 2.0), Point(total_w, corr_mid_y + ex_w / 2.0)),
                width=ex_w,
                connected_area_id="corridor_main",
                is_open=True,
            )
            exits.append(ex_right)

        # 3. Walls
        walls: List[Wall] = []

        # Dividing walls between North rooms
        for c in range(1, k):
            div_x = c * config.room_width
            walls.append(
                Wall(
                    id=f"wall_int_div_n_{c}",
                    start=Point(div_x, 0.0),
                    end=Point(div_x, corr_top),
                    thickness=config.wall_thickness,
                    wall_type=WallType.INTERIOR,
                    alignment=WallAlignment.CENTER,
                )
            )

        # Dividing walls between South rooms
        for c in range(1, k):
            div_x = c * config.room_width
            walls.append(
                Wall(
                    id=f"wall_int_div_s_{c}",
                    start=Point(div_x, corr_bottom),
                    end=Point(div_x, total_h),
                    thickness=config.wall_thickness,
                    wall_type=WallType.INTERIOR,
                    alignment=WallAlignment.CENTER,
                )
            )

        # Corridor dividing walls with doorways
        corr_n_seg = LineSegment(Point(0.0, corr_top), Point(total_w, corr_top))
        walls.extend(
            GeometryComposer.create_interior_wall_with_doors(
                wall_seg=corr_n_seg,
                doorways=north_doorways,
                wall_thickness=config.wall_thickness,
                alignment=WallAlignment.CENTER,
                id_prefix="wall_int_corr_n",
            )
        )

        corr_s_seg = LineSegment(Point(0.0, corr_bottom), Point(total_w, corr_bottom))
        walls.extend(
            GeometryComposer.create_interior_wall_with_doors(
                wall_seg=corr_s_seg,
                doorways=south_doorways,
                wall_thickness=config.wall_thickness,
                alignment=WallAlignment.CENTER,
                id_prefix="wall_int_corr_s",
            )
        )

        # Exterior perimeter walls
        ext_walls = GeometryComposer.create_exterior_walls(
            width=total_w,
            height=total_h,
            exits=exits,
            wall_thickness=config.wall_thickness,
            id_prefix="wall_ext",
        )
        walls.extend(ext_walls)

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
            width=total_w,
            height=total_h,
            walkable_areas=walkable_areas,
            walls=walls,
            doorways=doorways,
            exits=exits,
            obstacles=obstacles,
            spawn_regions=spawn_regions,
        )

    def _generate_single_sided(self, config: MultiRoomConfig, seed: Optional[int]) -> Building:
        k = config.num_rooms
        total_w = k * config.room_width
        corr_top = config.room_height
        corr_bottom = config.room_height + config.corridor_width
        total_h = corr_bottom

        # 1. Walkable Areas
        corridor = WalkableArea(
            id="corridor_main",
            bounds=Rectangle(0.0, corr_top, total_w, config.corridor_width),
            connected_area_ids=[],
            area_type="corridor",
        )
        walkable_areas: List[WalkableArea] = [corridor]
        doorways: List[Doorway] = []
        spawn_regions: List[SpawnRegion] = []

        # North rooms
        for c in range(k):
            r_id = f"room_{c+1}"
            rx = c * config.room_width
            bounds = Rectangle(rx, 0.0, config.room_width, config.room_height)
            room = WalkableArea(id=r_id, bounds=bounds, connected_area_ids=["corridor_main"], area_type="room")
            walkable_areas.append(room)
            corridor.connected_area_ids.append(r_id)

            boundary_seg = LineSegment(Point(rx, corr_top), Point(rx + config.room_width, corr_top))
            door = GeometryComposer.create_doorway_on_boundary(
                doorway_id=f"door_room_{c+1}",
                area_a_id=r_id,
                area_b_id="corridor_main",
                boundary_seg=boundary_seg,
                width=config.door_width,
                offset=config.door_offset,
            )
            doorways.append(door)

            if config.create_spawn_regions:
                margin = min(0.5, config.room_width * 0.1)
                sr_w = max(config.room_width - 2.0 * margin, 0.5)
                sr_h = max(config.room_height - 2.0 * margin, 0.5)
                spawn_regions.append(
                    SpawnRegion(
                        id=f"spawn_{r_id}",
                        bounds=Rectangle(rx + margin, margin, sr_w, sr_h),
                        walkable_area_id=r_id,
                        weight=1.0,
                    )
                )

        # 2. Exits along corridor
        exits: List[Exit] = []
        ex_w = min(config.exit_width, config.corridor_width)
        corr_mid_y = corr_top + config.corridor_width / 2.0

        if "left" in config.exit_boundaries:
            ex_left = Exit(
                id="exit_left",
                boundary="left",
                segment=LineSegment(Point(0.0, corr_mid_y - ex_w / 2.0), Point(0.0, corr_mid_y + ex_w / 2.0)),
                width=ex_w,
                connected_area_id="corridor_main",
                is_open=True,
            )
            exits.append(ex_left)

        if "right" in config.exit_boundaries:
            ex_right = Exit(
                id="exit_right",
                boundary="right",
                segment=LineSegment(Point(total_w, corr_mid_y - ex_w / 2.0), Point(total_w, corr_mid_y + ex_w / 2.0)),
                width=ex_w,
                connected_area_id="corridor_main",
                is_open=True,
            )
            exits.append(ex_right)

        if "bottom" in config.exit_boundaries:
            ex_bottom = Exit(
                id="exit_bottom",
                boundary="bottom",
                segment=LineSegment(Point(total_w / 2.0 - ex_w / 2.0, total_h), Point(total_w / 2.0 + ex_w / 2.0, total_h)),
                width=ex_w,
                connected_area_id="corridor_main",
                is_open=True,
            )
            exits.append(ex_bottom)

        # 3. Walls
        walls: List[Wall] = []

        # Dividing walls between rooms
        for c in range(1, k):
            div_x = c * config.room_width
            walls.append(
                Wall(
                    id=f"wall_int_div_{c}",
                    start=Point(div_x, 0.0),
                    end=Point(div_x, corr_top),
                    thickness=config.wall_thickness,
                    wall_type=WallType.INTERIOR,
                    alignment=WallAlignment.CENTER,
                )
            )

        # Corridor dividing wall with doorways
        corr_n_seg = LineSegment(Point(0.0, corr_top), Point(total_w, corr_top))
        walls.extend(
            GeometryComposer.create_interior_wall_with_doors(
                wall_seg=corr_n_seg,
                doorways=doorways,
                wall_thickness=config.wall_thickness,
                alignment=WallAlignment.CENTER,
                id_prefix="wall_int_corr_n",
            )
        )

        # Exterior perimeter walls (covers top, left, right, and bottom of corridor)
        ext_walls = GeometryComposer.create_exterior_walls(
            width=total_w,
            height=total_h,
            exits=exits,
            wall_thickness=config.wall_thickness,
            id_prefix="wall_ext",
        )
        walls.extend(ext_walls)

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
            width=total_w,
            height=total_h,
            walkable_areas=walkable_areas,
            walls=walls,
            doorways=doorways,
            exits=exits,
            obstacles=obstacles,
            spawn_regions=spawn_regions,
        )

