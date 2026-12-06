"""Reusable rectangular obstacle generation subsystem for GenEvac-Sentinel layouts."""

from __future__ import annotations

import math
import random
from typing import List, Optional, Sequence, Tuple

from genevac.environment.geometry import Point, Rectangle, segment_intersects_rect
from genevac.environment.models import Doorway, Exit, Obstacle, SpawnRegion, WalkableArea
from genevac.environment.generation.config import ObstacleArrangement, ObstacleConfig
from genevac.simulation.movement import EPSILON, distance_point_to_rect


class ObstacleGenerator:
    """Generates and places rectangular obstacles in rooms/regions with clearance verification."""

    @classmethod
    def place_obstacles(
        cls,
        walkable_areas: Sequence[WalkableArea],
        doorways: Sequence[Doorway] = (),
        exits: Sequence[Exit] = (),
        spawn_regions: Sequence[SpawnRegion] = (),
        config: Optional[ObstacleConfig] = None,
        seed: Optional[int] = None,
        id_prefix: str = "obs",
        existing_obstacles: Sequence[Obstacle] = (),
    ) -> List[Obstacle]:
        """Place rectangular obstacles inside target walkable areas avoiding doorways, exits, and spawn regions.

        Args:
            walkable_areas: Sequence of WalkableAreas available in the building.
            doorways: Sequence of Doorways that must maintain clearance.
            exits: Sequence of perimeter Exits that must maintain clearance.
            spawn_regions: Sequence of SpawnRegions that must not be blocked.
            config: Obstacle placement configuration (dimensions, count, clearance).
            seed: Optional seed override for deterministic generation.
            id_prefix: Prefix for generated obstacle identifiers.
            existing_obstacles: Optional pre-existing obstacles to preserve and avoid overlapping.

        Returns:
            List of placed Obstacle instances satisfying all clearance constraints.
        """
        if config is None or config.count <= 0:
            return []

        effective_seed = seed if seed is not None else config.seed
        rng = random.Random(effective_seed)

        # Filter target walkable areas
        if config.target_area_ids is not None:
            target_areas = [a for a in walkable_areas if a.id in config.target_area_ids]
        else:
            # Default to room areas, avoiding dedicated corridors if distinguishable
            target_areas = [a for a in walkable_areas if getattr(a, "area_type", "room") == "room"]
            if not target_areas:
                target_areas = list(walkable_areas)

        if not target_areas:
            return []

        obstacles: List[Obstacle] = list(existing_obstacles)
        initial_count = len(obstacles)

        if config.arrangement == ObstacleArrangement.GRID:
            cls._place_grid(
                target_areas=target_areas,
                doorways=doorways,
                exits=exits,
                spawn_regions=spawn_regions,
                obstacles=obstacles,
                config=config,
                rng=rng,
                id_prefix=id_prefix,
            )
        else:
            cls._place_random(
                target_areas=target_areas,
                doorways=doorways,
                exits=exits,
                spawn_regions=spawn_regions,
                obstacles=obstacles,
                config=config,
                rng=rng,
                id_prefix=id_prefix,
            )

        return obstacles[initial_count:]

    @classmethod
    def is_obstacle_clear(
        cls,
        rect: Rectangle,
        area: WalkableArea,
        doorways: Sequence[Doorway],
        exits: Sequence[Exit],
        spawn_regions: Sequence[SpawnRegion],
        existing_obstacles: Sequence[Obstacle],
        min_clearance: float,
    ) -> bool:
        """Verify that candidate obstacle rectangle satisfies all spatial clearance constraints."""
        buffer = max(0.0, min_clearance)

        # 1. Must be entirely inside the target area's bounds with perimeter buffer
        if (
            rect.left < area.bounds.left + buffer - EPSILON
            or rect.right > area.bounds.right - buffer + EPSILON
            or rect.top < area.bounds.top + buffer - EPSILON
            or rect.bottom > area.bounds.bottom - buffer + EPSILON
        ):
            return False

        # Expanded rectangle for clearance testing against external geometry
        exp_rect = Rectangle(
            rect.left - buffer,
            rect.top - buffer,
            rect.width + 2.0 * buffer,
            rect.height + 2.0 * buffer,
        )

        # 2. Clearance from doorways (expanded obstacle must not overlap door segment)
        for door in doorways:
            if segment_intersects_rect(door.segment, exp_rect):
                return False
            if distance_point_to_rect(door.segment.start, rect) < buffer - EPSILON:
                return False
            if distance_point_to_rect(door.segment.end, rect) < buffer - EPSILON:
                return False

        # 3. Clearance from exits (expanded obstacle must not overlap exit segment)
        for ex in exits:
            if segment_intersects_rect(ex.segment, exp_rect):
                return False
            if distance_point_to_rect(ex.segment.start, rect) < buffer - EPSILON:
                return False
            if distance_point_to_rect(ex.segment.end, rect) < buffer - EPSILON:
                return False

        # 4. Clearance from spawn regions (no overlap with expanded obstacle)
        for sr in spawn_regions:
            if not (
                exp_rect.right <= sr.bounds.left + EPSILON
                or exp_rect.left >= sr.bounds.right - EPSILON
                or exp_rect.bottom <= sr.bounds.top + EPSILON
                or exp_rect.top >= sr.bounds.bottom - EPSILON
            ):
                return False

        # 5. Clearance from existing obstacles (no overlap with buffer)
        for existing in existing_obstacles:
            if not (
                exp_rect.right <= existing.bounds.left + EPSILON
                or exp_rect.left >= existing.bounds.right - EPSILON
                or exp_rect.bottom <= existing.bounds.top + EPSILON
                or exp_rect.top >= existing.bounds.bottom - EPSILON
            ):
                return False

        return True

    @classmethod
    def _place_grid(
        cls,
        target_areas: Sequence[WalkableArea],
        doorways: Sequence[Doorway],
        exits: Sequence[Exit],
        spawn_regions: Sequence[SpawnRegion],
        obstacles: List[Obstacle],
        config: ObstacleConfig,
        rng: random.Random,
        id_prefix: str,
    ) -> None:
        """Place obstacles in regular grid lattice with optional jitter across target areas."""
        pw, ph = config.size
        count_per_area = int(math.ceil(config.count / len(target_areas)))

        obs_idx = 0
        for area in target_areas:
            if obs_idx >= config.count:
                break

            margin = config.min_clearance + 0.5
            avail_w = area.bounds.width - 2.0 * margin
            avail_h = area.bounds.height - 2.0 * margin
            if avail_w <= pw or avail_h <= ph:
                continue

            # Determine grid dimensions for this room
            cols = int(math.ceil(math.sqrt(count_per_area * (avail_w / max(1.0, avail_h)))))
            cols = max(1, cols)
            rows = int(math.ceil(count_per_area / cols))

            cell_w = avail_w / cols
            cell_h = avail_h / max(1, rows)

            for r in range(rows):
                for c in range(cols):
                    if obs_idx >= config.count:
                        break

                    base_x = area.bounds.left + margin + (c + 0.5) * cell_w
                    base_y = area.bounds.top + margin + (r + 0.5) * cell_h

                    jitter_x = 0.0
                    jitter_y = 0.0
                    if config.jitter > 0.0:
                        jitter_x = rng.uniform(-config.jitter, config.jitter)
                        jitter_y = rng.uniform(-config.jitter, config.jitter)

                    cx = base_x + jitter_x
                    cy = base_y + jitter_y

                    cand_rect = Rectangle(cx - pw / 2.0, cy - ph / 2.0, pw, ph)

                    if cls.is_obstacle_clear(
                        cand_rect,
                        area,
                        doorways,
                        exits,
                        spawn_regions,
                        obstacles,
                        config.min_clearance,
                    ):
                        obstacles.append(
                            Obstacle(
                                id=f"{id_prefix}_{obs_idx}",
                                bounds=cand_rect,
                            )
                        )
                        obs_idx += 1

    @classmethod
    def _place_random(
        cls,
        target_areas: Sequence[WalkableArea],
        doorways: Sequence[Doorway],
        exits: Sequence[Exit],
        spawn_regions: Sequence[SpawnRegion],
        obstacles: List[Obstacle],
        config: ObstacleConfig,
        rng: random.Random,
        id_prefix: str,
    ) -> None:
        """Place obstacles via stochastic rejection sampling with clearance validation."""
        pw, ph = config.size
        obs_idx = 0
        max_attempts_per_obs = 300

        for _ in range(config.count):
            placed = False
            for _ in range(max_attempts_per_obs):
                area = rng.choice(target_areas)
                margin = config.min_clearance + 0.2
                min_x = area.bounds.left + margin
                max_x = area.bounds.right - margin - pw
                min_y = area.bounds.top + margin
                max_y = area.bounds.bottom - margin - ph

                if min_x > max_x or min_y > max_y:
                    continue

                ox = rng.uniform(min_x, max_x)
                oy = rng.uniform(min_y, max_y)
                cand_rect = Rectangle(ox, oy, pw, ph)

                if cls.is_obstacle_clear(
                    cand_rect,
                    area,
                    doorways,
                    exits,
                    spawn_regions,
                    obstacles,
                    config.min_clearance,
                ):
                    obstacles.append(
                        Obstacle(
                            id=f"{id_prefix}_{obs_idx}",
                            bounds=cand_rect,
                        )
                    )
                    obs_idx += 1
                    placed = True
                    break

            if not placed:
                break

