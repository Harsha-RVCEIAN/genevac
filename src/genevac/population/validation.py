"""Validation pipeline enforcing simulation engine invariants and spatial safety."""

from __future__ import annotations

import math
from typing import List, Optional

from genevac.environment.models import Building
from genevac.pedestrian.models import PedestrianState, PedestrianStatus
from genevac.population.config import PopulationConfig
from genevac.simulation.exceptions import NoRouteError
from genevac.simulation.movement import (
    EPSILON,
    check_pedestrian_overlap,
    distance_point_to_rect,
    find_walkable_area_for_point,
    generate_deterministic_route,
    is_position_in_walkable_space,
)


class PopulationValidator:
    """Validates pedestrian cohorts against physical, geometric, and topological invariants."""

    @staticmethod
    def validate_cohort(
        cohort: List[PedestrianState],
        building: Building,
        config: Optional[PopulationConfig] = None,
    ) -> List[str]:
        """Perform comprehensive pre-simulation validation on a pedestrian cohort.

        Returns:
            A list of error strings. An empty list indicates complete compliance.
        """
        errors: List[str] = []

        # 1. Unique IDs verification
        seen_ids: set[str] = set()
        for ped in cohort:
            if not ped.id or not isinstance(ped.id, str):
                errors.append(f"Pedestrian with invalid or non-string ID encountered: {ped.id!r}")
            elif ped.id in seen_ids:
                errors.append(f"Duplicate pedestrian ID detected: {ped.id!r}")
            seen_ids.add(ped.id)

        # 2. Geometric bounds, containment, clearance, and attributes
        for ped in cohort:
            # Finite coordinates
            if not (math.isfinite(ped.position.x) and math.isfinite(ped.position.y)):
                errors.append(f"Pedestrian '{ped.id}' has non-finite coordinates: ({ped.position.x}, {ped.position.y})")
                continue

            # Building bounds containment
            if not (
                -EPSILON <= ped.position.x <= building.width + EPSILON
                and -EPSILON <= ped.position.y <= building.height + EPSILON
            ):
                errors.append(
                    f"Pedestrian '{ped.id}' position ({ped.position.x}, {ped.position.y}) "
                    f"is outside building bounds [0, {building.width}] x [0, {building.height}]"
                )

            # WalkableArea containment - independently verified
            inferred_area = find_walkable_area_for_point(building, ped.position, ped.velocity)
            if inferred_area is None:
                errors.append(
                    f"Pedestrian '{ped.id}' at ({ped.position.x}, {ped.position.y}) "
                    f"does not lie within any valid WalkableArea"
                )
                verified_area_id = None
            else:
                verified_area_id = inferred_area.id

            if ped.current_area_id is not None:
                declared_area = building.get_walkable_area(ped.current_area_id)
                if declared_area is None:
                    errors.append(f"Pedestrian '{ped.id}' references unknown walkable area '{ped.current_area_id}'")
                elif not declared_area.bounds.contains_point(ped.position):
                    errors.append(
                        f"Pedestrian '{ped.id}' at ({ped.position.x}, {ped.position.y}) "
                        f"is not within bounds of declared area '{ped.current_area_id}'"
                    )
                elif verified_area_id is not None and ped.current_area_id != verified_area_id:
                    # Point is geometrically in inferred_area but declared a different area
                    if not declared_area.bounds.contains_point(ped.position):
                        errors.append(
                            f"Pedestrian '{ped.id}' declared area '{ped.current_area_id}' "
                            f"does not match actual containing area '{verified_area_id}'"
                        )

            # Solid wall clearance
            for wall in building.walls:
                dist = distance_point_to_rect(ped.position, wall.footprint)
                if dist < ped.radius - EPSILON:
                    errors.append(
                        f"Pedestrian '{ped.id}' at ({ped.position.x}, {ped.position.y}) "
                        f"with radius {ped.radius} penetrates wall '{wall.id}' (distance={dist:.6f}m)"
                    )

            # Static obstacle clearance
            for obs in building.obstacles:
                dist = distance_point_to_rect(ped.position, obs.bounds)
                if dist < ped.radius - EPSILON:
                    errors.append(
                        f"Pedestrian '{ped.id}' at ({ped.position.x}, {ped.position.y}) "
                        f"with radius {ped.radius} penetrates obstacle '{obs.id}' (distance={dist:.6f}m)"
                    )

            # Walkable space verification
            target_ex = building.get_exit(ped.target_exit_id) if ped.target_exit_id else None
            if not is_position_in_walkable_space(ped.position, ped.radius, building, target_exit=target_ex):
                errors.append(
                    f"Pedestrian '{ped.id}' at ({ped.position.x}, {ped.position.y}) "
                    f"violates walkable space clearance (intersects perimeter or boundary)"
                )

            # Target exit validity and reachability
            if ped.status == PedestrianStatus.ACTIVE:
                if ped.target_exit_id is None:
                    errors.append(f"Active pedestrian '{ped.id}' has no assigned target exit")
                else:
                    exit_obj = building.get_exit(ped.target_exit_id)
                    if exit_obj is None:
                        errors.append(
                            f"Pedestrian '{ped.id}' targets unknown exit '{ped.target_exit_id}'"
                        )
                    elif not exit_obj.is_open:
                        errors.append(
                            f"Pedestrian '{ped.id}' targets closed exit '{ped.target_exit_id}'"
                        )
                    elif verified_area_id is not None:
                        # Verify actual topological and geometric reachability independently
                        try:
                            generate_deterministic_route(
                                building=building,
                                start_pos=ped.position,
                                start_area_id=verified_area_id,
                                target_exit_id=ped.target_exit_id,
                                radius=ped.radius,
                            )
                        except (NoRouteError, ValueError) as err:
                            errors.append(
                                f"Pedestrian '{ped.id}' cannot reach target exit '{ped.target_exit_id}': {err}"
                            )

            # Attribute bounds
            if ped.radius <= 0.0 or not math.isfinite(ped.radius):
                errors.append(f"Pedestrian '{ped.id}' has invalid radius: {ped.radius}")
            if ped.preferred_speed < 0.0 or not math.isfinite(ped.preferred_speed):
                errors.append(f"Pedestrian '{ped.id}' has invalid preferred_speed: {ped.preferred_speed}")

        # 3. Pairwise agent-to-agent separation
        buffer = config.inter_agent_buffer if config is not None else 0.0
        n_peds = len(cohort)
        for i in range(n_peds):
            p_i = cohort[i]
            for j in range(i + 1, n_peds):
                p_j = cohort[j]
                # Invariant 1: Strictly no physical disk overlap
                if check_pedestrian_overlap(p_i.position, p_i.radius, p_j.position, p_j.radius):
                    errors.append(
                        f"Pedestrian overlap detected between '{p_i.id}' at ({p_i.position.x}, {p_i.position.y}) "
                        f"(r={p_i.radius}) and '{p_j.id}' at ({p_j.position.x}, {p_j.position.y}) (r={p_j.radius})"
                    )
                # Invariant 2: Configured buffer clearance
                elif buffer > 0.0:
                    dist = p_i.position.distance_to(p_j.position)
                    if dist < p_i.radius + p_j.radius + buffer - EPSILON:
                        errors.append(
                            f"Buffer violation between '{p_i.id}' and '{p_j.id}': "
                            f"distance={dist:.4f}m < required={p_i.radius + p_j.radius + buffer:.4f}m"
                        )

        return errors
