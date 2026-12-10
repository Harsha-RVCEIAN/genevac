"""Exit assignment strategies and reachability-guided portal allocation."""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

from genevac.environment.geometry import Point
from genevac.environment.models import Building, Exit
from genevac.population.config import ExitAssignmentStrategy
from genevac.simulation.exceptions import NoRouteError
from genevac.simulation.movement import generate_deterministic_route


def compute_route_length(start: Point, waypoints: List[Point]) -> float:
    """Calculate the cumulative Euclidean distance of a waypoint sequence."""
    total = 0.0
    curr = start
    for wp in waypoints:
        total += curr.distance_to(wp)
        curr = wp
    return total


def find_reachable_open_exits(
    building: Building,
    point: Point,
    area_id: str,
    radius: float,
) -> List[Tuple[Exit, float, List[Point]]]:
    """Find all open building exits physically reachable from the start position.

    Uses the authoritative public routing API to evaluate actual navigability
    through doorways, corridors, and obstacle fields.

    Returns:
        List of 3-tuples (exit_object, route_length_meters, route_waypoints),
        sorted by route length in ascending order.
    """
    reachable: List[Tuple[Exit, float, List[Point]]] = []

    for ex in building.exits:
        if not ex.is_open:
            continue

        try:
            waypoints = generate_deterministic_route(
                building=building,
                start_pos=point,
                start_area_id=area_id,
                target_exit_id=ex.id,
                radius=radius,
            )
            length = compute_route_length(point, waypoints)
            reachable.append((ex, length, waypoints))
        except (NoRouteError, ValueError):
            # Exit is geometrically or topologically blocked/unreachable
            continue

    # Sort primarily by route distance, secondarily by exit ID for determinism
    reachable.sort(key=lambda item: (item[1], item[0].id))
    return reachable


def assign_target_exit(
    building: Building,
    point: Point,
    area_id: str,
    radius: float,
    strategy: ExitAssignmentStrategy,
    specific_exit_id: Optional[str],
    rng: random.Random,
    exit_counts: Dict[str, int],
) -> Optional[Tuple[Exit, List[Point]]]:
    """Assign a valid, reachable target exit to a candidate pedestrian.

    Returns:
        (Exit, waypoints) tuple if a valid reachable exit exists, or None
        if the candidate cannot reach any assigned exit.
    """
    if strategy == ExitAssignmentStrategy.SPECIFIC_EXIT:
        if not specific_exit_id:
            return None
        target_ex = building.get_exit(specific_exit_id)
        if target_ex is None or not target_ex.is_open:
            return None

        try:
            wps = generate_deterministic_route(
                building=building,
                start_pos=point,
                start_area_id=area_id,
                target_exit_id=specific_exit_id,
                radius=radius,
            )
            return (target_ex, wps)
        except (NoRouteError, ValueError):
            return None

    # Discover all reachable open exits for general strategies
    reachable = find_reachable_open_exits(building, point, area_id, radius)
    if not reachable:
        return None

    if strategy == ExitAssignmentStrategy.NEAREST_REACHABLE:
        # First entry has minimum route distance
        best_ex, _, best_wps = reachable[0]
        return (best_ex, best_wps)

    if strategy == ExitAssignmentStrategy.UNIFORM_RANDOM_REACHABLE:
        chosen_ex, _, chosen_wps = rng.choice(reachable)
        return (chosen_ex, chosen_wps)

    if strategy == ExitAssignmentStrategy.BALANCED_REACHABLE:
        # Balance assignment load across reachable exits proportionally to width
        def load_metric(item: Tuple[Exit, float, List[Point]]) -> Tuple[float, float, str]:
            ex, length, _ = item
            current_count = float(exit_counts.get(ex.id, 0))
            # Normalized load: agents per meter of exit width
            norm_load = current_count / max(0.5, ex.width)
            return (norm_load, length, ex.id)

        reachable_sorted_by_load = sorted(reachable, key=load_metric)
        best_ex, _, best_wps = reachable_sorted_by_load[0]
        return (best_ex, best_wps)

    # Fallback to nearest reachable
    best_ex, _, best_wps = reachable[0]
    return (best_ex, best_wps)

