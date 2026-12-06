"""Master population generator coordinating spatial sampling, exit assignment, and validation."""

from __future__ import annotations

import datetime
import math
import random
import time
from typing import Dict, List, Optional

from genevac.environment.geometry import Point
from genevac.environment.models import Building
from genevac.pedestrian.models import PedestrianState, PedestrianStatus, Velocity2D
from genevac.pedestrian.registry import PedestrianRegistry
from genevac.population.assignment import assign_target_exit
from genevac.population.config import (
    ExitAssignmentStrategy,
    OverCapacityPolicy,
    PlacementStrategy,
    PopulationConfig,
)
from genevac.population.models import PopulationMetadata, PopulationResult
from genevac.population.sampling import (
    SpatialGridHash,
    SpawnTarget,
    calculate_usable_area,
    estimate_safe_capacity,
    is_candidate_clear_of_geometry,
    resolve_candidate_areas,
    resolve_spawn_targets,
    sample_candidate_position,
    sample_radius,
    sample_speed,
)
from genevac.population.validation import PopulationValidator


class PopulationGenerator:
    """Master generator producing simulation-ready pedestrian populations."""

    def __init__(self) -> None:
        pass

    def generate(
        self,
        building: Building,
        config: Optional[PopulationConfig] = None,
        seed: Optional[int] = None,
    ) -> PopulationResult:
        """Generate a validated pedestrian population for the given Building.

        Args:
            building: Authoritative Building environment model.
            config: Population configuration (defaults to PopulationConfig()).
            seed: Optional random seed override.

        Returns:
            PopulationResult with generated cohort, PedestrianRegistry, metadata,
            and diagnostic status.
        """
        start_time = time.perf_counter()

        if not isinstance(building, Building):
            raise TypeError(f"building must be a Building instance, got {type(building).__name__}")

        if config is None:
            config = PopulationConfig()
        elif not isinstance(config, PopulationConfig):
            raise TypeError(f"config must be a PopulationConfig instance, got {type(config).__name__}")

        # Check configuration validity
        config_errors = config.validate()
        if config_errors:
            meta = self._create_empty_metadata(config, seed, 0.0)
            return PopulationResult(
                cohort=[],
                registry=PedestrianRegistry(),
                metadata=meta,
                success=False,
                is_partial=False,
                errors=config_errors,
            )

        # Resolve random number generator
        effective_seed = seed if seed is not None else config.seed
        rng = random.Random(effective_seed)

        errors: List[str] = []
        warnings: List[str] = []

        # Validate building references in region config
        all_area_ids = {a.id for a in building.walkable_areas}
        all_spawn_ids = {sr.id for sr in building.spawn_regions}
        if config.region.allowed_area_ids is not None:
            unknown_allowed = [aid for aid in config.region.allowed_area_ids if aid not in all_area_ids]
            if unknown_allowed:
                errors.append(f"Configured allowed_area_ids contain unknown area IDs: {unknown_allowed}")

        if config.region.excluded_area_ids:
            unknown_excluded = [aid for aid in config.region.excluded_area_ids if aid not in all_area_ids]
            if unknown_excluded:
                errors.append(f"Configured excluded_area_ids contain unknown area IDs: {unknown_excluded}")

        if config.region.area_weights is not None:
            weight_areas = [aid for aid, _ in config.region.area_weights]
            unknown_weights = [aid for aid in weight_areas if aid not in all_area_ids]
            if unknown_weights:
                errors.append(f"Configured area_weights contain unknown area IDs: {unknown_weights}")

        if config.region.spawn_region_ids is not None:
            unknown_spawn = [srid for srid in config.region.spawn_region_ids if srid not in all_spawn_ids]
            if unknown_spawn:
                errors.append(f"Configured spawn_region_ids contain unknown region IDs: {unknown_spawn}")

        if config.exit_strategy == ExitAssignmentStrategy.SPECIFIC_EXIT:
            if not config.specific_exit_id:
                errors.append("specific_exit_id must be provided when exit_strategy is SPECIFIC_EXIT")
            else:
                target_ex = building.get_exit(config.specific_exit_id)
                if target_ex is None:
                    errors.append(f"Configured specific_exit_id '{config.specific_exit_id}' not found in building")
                elif not target_ex.is_open:
                    errors.append(f"Configured specific_exit_id '{config.specific_exit_id}' is closed")

        if errors:
            meta = self._create_empty_metadata(config, effective_seed, 0.0)
            return PopulationResult(
                cohort=[],
                registry=PedestrianRegistry(),
                metadata=meta,
                success=False,
                is_partial=False,
                errors=errors,
            )

        # Resolve candidate target regions (SpawnRegions or WalkableAreas)
        targets, norm_weights = resolve_spawn_targets(building, config.region)
        if not targets:
            meta = self._create_empty_metadata(config, effective_seed, 0.0)
            if config.count == 0:
                return PopulationResult(
                    cohort=[],
                    registry=PedestrianRegistry(),
                    metadata=meta,
                    success=True,
                    is_partial=False,
                )
            return PopulationResult(
                cohort=[],
                registry=PedestrianRegistry(),
                metadata=meta,
                success=False,
                is_partial=False,
                errors=["No valid candidate target regions available for spawning"],
            )

        valid_areas = [t.walkable_area for t in targets]

        # Calculate usable area and theoretical capacity estimate
        usable_area_sqm = calculate_usable_area(building, valid_areas)
        safe_capacity = estimate_safe_capacity(
            building=building,
            areas=valid_areas,
            default_radius=config.attributes.default_radius,
            radius_variation=config.attributes.radius_variation,
            clearance_margin=config.clearance_margin,
            inter_agent_buffer=config.inter_agent_buffer,
        )

        # Handle zero-count request cleanly
        if config.count == 0:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            meta = PopulationMetadata(
                requested_count=0,
                placed_count=0,
                seed=effective_seed,
                placement_strategy=config.placement_strategy.value,
                exit_strategy=config.exit_strategy.value,
                over_capacity_policy=config.over_capacity_policy.value,
                achieved_density=0.0,
                area_distribution={},
                exit_distribution={},
                generation_time_ms=round(elapsed_ms, 2),
                generated_at=datetime.datetime.now().isoformat(),
            )
            return PopulationResult(
                cohort=[],
                registry=PedestrianRegistry(),
                metadata=meta,
                success=True,
                is_partial=False,
            )

        # Determine target generation count based on policy
        target_count = config.count
        if config.over_capacity_policy == OverCapacityPolicy.CLAMP_MAX_SAFE:
            if target_count > safe_capacity:
                warnings.append(
                    f"Requested count {config.count} exceeds estimated safe capacity {safe_capacity}; "
                    f"clamped target count to {safe_capacity}"
                )
                target_count = safe_capacity

        # Spatial hash grid for O(1) agent distance checks
        max_possible_radius = config.attributes.default_radius + config.attributes.radius_variation
        cell_size = 2.0 * (max_possible_radius + config.inter_agent_buffer + 0.05)
        spatial_grid = SpatialGridHash(cell_size=cell_size)

        cohort: List[PedestrianState] = []
        area_distribution: Dict[str, int] = {}
        exit_distribution: Dict[str, int] = {}

        # Resolve cluster centers if using CLUSTERED strategy
        cluster_centers_pts: Optional[List[Point]] = None
        if config.placement_strategy == PlacementStrategy.CLUSTERED:
            if config.cluster_centers is not None:
                cluster_centers_pts = [Point(c[0], c[1]) for c in config.cluster_centers]
            else:
                cluster_centers_pts = []
                for c_idx in range(config.cluster_count):
                    target_rect = targets[c_idx % len(targets)].bounds
                    if config.cluster_count == 1:
                        cx = (target_rect.left + target_rect.right) / 2.0
                        cy = (target_rect.top + target_rect.bottom) / 2.0
                    else:
                        margin = config.clearance_margin + config.attributes.default_radius
                        mx = max(
                            target_rect.left + margin,
                            min(target_rect.right - margin, (target_rect.left + target_rect.right) / 2.0),
                        )
                        my = max(
                            target_rect.top + margin,
                            min(target_rect.bottom - margin, (target_rect.top + target_rect.bottom) / 2.0),
                        )
                        cx = rng.uniform(min(target_rect.left + margin, mx), max(target_rect.right - margin, mx))
                        cy = rng.uniform(min(target_rect.top + margin, my), max(target_rect.bottom - margin, my))
                    cluster_centers_pts.append(Point(round(cx, 4), round(cy, 4)))

        # Pre-calculate target schedule if area_weights provided (Hamilton-Hare method)
        if config.region.area_weights is not None and targets:
            raw_quotas = [target_count * w for w in norm_weights]
            base_quotas = [int(math.floor(q)) for q in raw_quotas]
            remainders = [(raw_quotas[i] - base_quotas[i], i) for i in range(len(targets))]
            remainders.sort(key=lambda item: item[0], reverse=True)
            leftover = target_count - sum(base_quotas)
            for k in range(leftover):
                base_quotas[remainders[k][1]] += 1

            target_schedule: Optional[List[SpawnTarget]] = []
            for t_idx, count_for_t in enumerate(base_quotas):
                target_schedule.extend([targets[t_idx]] * count_for_t)
        else:
            target_schedule = None

        # Generation loop
        for agent_idx in range(target_count):
            radius = sample_radius(config.attributes, rng)
            speed = sample_speed(config.attributes, rng)

            placed = False
            for _ in range(config.max_placement_attempts):
                if target_schedule is not None and agent_idx < len(target_schedule):
                    target = target_schedule[agent_idx]
                else:
                    target = rng.choices(targets, weights=norm_weights, k=1)[0]

                pt = sample_candidate_position(
                    area=target,
                    radius=radius,
                    clearance_margin=config.clearance_margin,
                    strategy=config.placement_strategy,
                    rng=rng,
                    grid_index=agent_idx,
                    total_grid_points=target_count,
                    cluster_centers=cluster_centers_pts,
                    cluster_std=config.cluster_std,
                    cluster_index=agent_idx,
                )

                if not is_candidate_clear_of_geometry(
                    pt=pt,
                    radius=radius,
                    clearance_margin=config.clearance_margin,
                    building=building,
                    target_area=target,
                ):
                    continue

                if spatial_grid.has_overlap(pt, radius, buffer=config.inter_agent_buffer):
                    continue

                preferred_exit = (
                    target.target_exit_id
                    if (target.is_spawn_region and target.target_exit_id)
                    else config.specific_exit_id
                )
                exit_strat = (
                    ExitAssignmentStrategy.SPECIFIC_EXIT
                    if (target.is_spawn_region and target.target_exit_id and config.exit_strategy == ExitAssignmentStrategy.NEAREST_REACHABLE)
                    else config.exit_strategy
                )

                exit_assignment = assign_target_exit(
                    building=building,
                    point=pt,
                    area_id=target.walkable_area.id,
                    radius=radius,
                    strategy=exit_strat,
                    specific_exit_id=preferred_exit,
                    rng=rng,
                    exit_counts=exit_distribution,
                )
                if exit_assignment is None:
                    continue

                target_ex, waypoints = exit_assignment

                ped_id = f"{config.id_prefix}_{len(cohort) + 1:04d}"
                ped = PedestrianState(
                    id=ped_id,
                    position=pt,
                    velocity=Velocity2D(0.0, 0.0),
                    status=PedestrianStatus.ACTIVE,
                    target_exit_id=target_ex.id,
                    current_area_id=target.walkable_area.id,
                    waypoints=waypoints,
                    radius=radius,
                    preferred_speed=speed,
                )

                cohort.append(ped)
                spatial_grid.insert(pt, radius)
                area_distribution[target.walkable_area.id] = area_distribution.get(target.walkable_area.id, 0) + 1
                exit_distribution[target_ex.id] = exit_distribution.get(target_ex.id, 0) + 1
                placed = True
                break

            if not placed:
                if config.over_capacity_policy == OverCapacityPolicy.STRICT:
                    errors.append(
                        f"Failed to place agent {len(cohort) + 1} of {target_count} "
                        f"after {config.max_placement_attempts} attempts. Space or route constrained."
                    )
                    break
                else:
                    # BEST_EFFORT or CLAMP_MAX_SAFE
                    warnings.append(
                        f"Placement halted at {len(cohort)} of {target_count} agents "
                        f"after exhausting {config.max_placement_attempts} attempts for agent {len(cohort) + 1}"
                    )
                    break

        # Register placed cohort into authoritative PedestrianRegistry
        registry = PedestrianRegistry()
        for ped in cohort:
            registry.register(ped)

        # Determine success status and partial flag
        is_partial = len(cohort) < config.count
        if config.over_capacity_policy == OverCapacityPolicy.STRICT:
            success = (len(cohort) == config.count) and (len(errors) == 0)
        else:
            # BEST_EFFORT or CLAMP_MAX_SAFE allows partial placement
            success = (len(cohort) > 0 or config.count == 0) and (len(errors) == 0)

        # Post-placement pre-simulation validation
        if cohort:
            validation_errors = PopulationValidator.validate_cohort(cohort, building, config)
            if validation_errors:
                errors.extend(validation_errors)
                success = False

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        achieved_density = round(len(cohort) / usable_area_sqm, 4) if usable_area_sqm > 0.0 else 0.0

        meta = PopulationMetadata(
            requested_count=config.count,
            placed_count=len(cohort),
            seed=effective_seed,
            placement_strategy=config.placement_strategy.value,
            exit_strategy=config.exit_strategy.value,
            over_capacity_policy=config.over_capacity_policy.value,
            achieved_density=achieved_density,
            area_distribution=area_distribution,
            exit_distribution=exit_distribution,
            generation_time_ms=round(elapsed_ms, 2),
            generated_at=datetime.datetime.now().isoformat(),
        )

        return PopulationResult(
            cohort=cohort,
            registry=registry,
            metadata=meta,
            success=success,
            is_partial=is_partial,
            errors=errors,
            warnings=warnings,
        )

    def generate_registry(
        self,
        building: Building,
        config: Optional[PopulationConfig] = None,
        seed: Optional[int] = None,
    ) -> PedestrianRegistry:
        """Convenience method returning a populated PedestrianRegistry directly."""
        res = self.generate(building=building, config=config, seed=seed)
        if not res.success:
            raise RuntimeError(f"Population generation failed: {'; '.join(res.errors)}")
        return res.registry

    def _create_empty_metadata(
        self,
        config: PopulationConfig,
        seed: Optional[int],
        elapsed_ms: float,
    ) -> PopulationMetadata:
        return PopulationMetadata(
            requested_count=config.count,
            placed_count=0,
            seed=seed,
            placement_strategy=getattr(config.placement_strategy, "value", str(config.placement_strategy)),
            exit_strategy=getattr(config.exit_strategy, "value", str(config.exit_strategy)),
            over_capacity_policy=getattr(config.over_capacity_policy, "value", str(config.over_capacity_policy)),
            achieved_density=0.0,
            area_distribution={},
            exit_distribution={},
            generation_time_ms=round(elapsed_ms, 2),
            generated_at=datetime.datetime.now().isoformat(),
        )

