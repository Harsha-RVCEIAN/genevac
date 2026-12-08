"""Open Hall layout generator with configurable pillars and perimeter exits."""

from __future__ import annotations

import datetime
from typing import List, Optional
import random

from genevac.environment.geometry import LineSegment, Point, Rectangle
from genevac.environment.models import Building, Exit, Obstacle, WalkableArea
from genevac.environment.generation.base import (
    BaseLayoutGenerator,
    GenerationMetadata,
    GenerationResult,
)
from genevac.environment.generation.complexity import compute_layout_complexity
from genevac.environment.generation.composer import GeometryComposer
from genevac.environment.generation.config import OpenHallConfig
from genevac.environment.generation.obstacles import ObstacleGenerator
from genevac.environment.generation.validation import LayoutValidator


class OpenHallGenerator(BaseLayoutGenerator[OpenHallConfig]):
    """Procedural generator for Open Hall layouts."""

    @property
    def family_name(self) -> str:
        return "OpenHall"

    @property
    def version(self) -> str:
        return "1.0.0"

    def validate_configuration(self, config: OpenHallConfig) -> List[str]:
        return config.validate()

    def generate(self, config: OpenHallConfig, seed: Optional[int] = None) -> GenerationResult:
        errors = self.validate_configuration(config)
        effective_seed = seed if seed is not None else config.seed

        metadata = GenerationMetadata(
            family_name=self.family_name,
            generator_version=self.version,
            seed=effective_seed,
            parameters={
                "width": config.width,
                "height": config.height,
                "pillar_rows": config.pillar_rows,
                "pillar_cols": config.pillar_cols,
                "pillar_size": config.pillar_size,
                "pillar_margin": config.pillar_margin,
                "pillar_jitter": config.pillar_jitter,
                "exit_boundaries": list(config.exit_boundaries),
                "exit_width": config.exit_width,
                "wall_thickness": config.wall_thickness,
            },
            generated_at=datetime.datetime.utcnow().isoformat(),
        )

        if errors:
            return GenerationResult(building=None, metadata=metadata, success=False, errors=errors)

        try:
            # Deterministic local RNG
            rng = random.Random(effective_seed)

            # 1. Walkable Area (Single contiguous hall)
            hall = WalkableArea(
                id="hall_main",
                bounds=Rectangle(0.0, 0.0, config.width, config.height),
                connected_area_ids=[],
                area_type="room",
            )
            walkable_areas = [hall]

            # 2. Exits on configured boundaries or explicit exit specifications
            exits: List[Exit] = []
            if config.exit_specs is not None:
                for idx, spec in enumerate(config.exit_specs):
                    ex_id = spec.exit_id if spec.exit_id else f"exit_{spec.boundary}_{idx}"
                    ex_conn = spec.connected_area_id if spec.connected_area_id else "hall_main"
                    ex = GeometryComposer.create_boundary_exit(
                        exit_id=ex_id,
                        boundary=spec.boundary,
                        building_width=config.width,
                        building_height=config.height,
                        width=spec.width,
                        offset=spec.offset,
                        connected_area_id=ex_conn,
                        is_open=spec.is_open,
                    )
                    exits.append(ex)
            else:
                for b in sorted(config.exit_boundaries):
                    offset = config.exit_offsets.get(b, 0.0)
                    ex = GeometryComposer.create_boundary_exit(
                        exit_id=f"exit_{b}",
                        boundary=b,
                        building_width=config.width,
                        building_height=config.height,
                        width=config.exit_width,
                        offset=offset,
                        connected_area_id="hall_main",
                        is_open=True,
                    )
                    exits.append(ex)

            # 3. Obstacles (Pillars) in grid arrangement with deterministic jitter
            obstacles: List[Obstacle] = []
            pw, ph = config.pillar_size

            if config.pillar_rows > 0 and config.pillar_cols > 0:
                avail_w = config.width - 2.0 * config.pillar_margin
                avail_h = config.height - 2.0 * config.pillar_margin
                cell_w = avail_w / config.pillar_cols
                cell_h = avail_h / config.pillar_rows

                obs_idx = 0
                for r in range(config.pillar_rows):
                    for c in range(config.pillar_cols):
                        base_x = config.pillar_margin + (c + 0.5) * cell_w
                        base_y = config.pillar_margin + (r + 0.5) * cell_h

                        # Controlled deterministic jitter
                        jitter_x = 0.0
                        jitter_y = 0.0
                        if config.pillar_jitter > 0.0:
                            jitter_x = rng.uniform(-config.pillar_jitter, config.pillar_jitter)
                            jitter_y = rng.uniform(-config.pillar_jitter, config.pillar_jitter)

                        # Enforce margins
                        center_x = max(
                            config.pillar_margin + pw / 2.0,
                            min(config.width - config.pillar_margin - pw / 2.0, base_x + jitter_x),
                        )
                        center_y = max(
                            config.pillar_margin + ph / 2.0,
                            min(config.height - config.pillar_margin - ph / 2.0, base_y + jitter_y),
                        )

                        obs_rect = Rectangle(
                            center_x - pw / 2.0,
                            center_y - ph / 2.0,
                            pw,
                            ph,
                        )
                        obstacles.append(
                            Obstacle(
                                id=f"pillar_{obs_idx}",
                                bounds=obs_rect,
                            )
                        )
                        obs_idx += 1

            if config.obstacle_config is not None:
                extra_obs = ObstacleGenerator.place_obstacles(
                    walkable_areas=walkable_areas,
                    doorways=[],
                    exits=exits,
                    spawn_regions=[],
                    config=config.obstacle_config,
                    seed=effective_seed,
                    id_prefix="obs",
                    existing_obstacles=obstacles,
                )
                obstacles.extend(extra_obs)

            # 4. Exterior Walls split around exits
            walls = GeometryComposer.create_exterior_walls(
                width=config.width,
                height=config.height,
                exits=exits,
                wall_thickness=config.wall_thickness,
                id_prefix="wall_ext",
            )

            building = Building(
                id=config.building_id,
                width=config.width,
                height=config.height,
                walkable_areas=walkable_areas,
                walls=walls,
                doorways=[],
                exits=exits,
                obstacles=obstacles,
            )

            total_area = config.width * config.height - sum(
                o.bounds.width * o.bounds.height for o in obstacles
            )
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
