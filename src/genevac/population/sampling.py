"""Spatial placement algorithms, clearance verification, and attribute sampling."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple, Union

from genevac.environment.geometry import Point, Rectangle
from genevac.environment.models import Building, WalkableArea
from genevac.population.config import (
    AgentAttributeDistribution,
    PlacementStrategy,
    PopulationConfig,
    SpawnRegionConfig,
)
from genevac.simulation.movement import (
    EPSILON,
    distance_point_to_rect,
    is_position_in_walkable_space,
)


def sample_speed(distribution: AgentAttributeDistribution, rng: random.Random) -> float:
    """Sample a preferred speed from a bounded normal distribution."""
    if distribution.std_speed <= 0.0:
        return distribution.mean_speed

    # Sample from Gaussian distribution and clamp to [min_speed, max_speed]
    raw_val = rng.gauss(distribution.mean_speed, distribution.std_speed)
    clamped = max(distribution.min_speed, min(distribution.max_speed, raw_val))
    return round(clamped, 4)


def sample_radius(distribution: AgentAttributeDistribution, rng: random.Random) -> float:
    """Sample a pedestrian radius from configured baseline and variation bounds."""
    if distribution.radius_variation <= 0.0:
        return distribution.default_radius

    min_r = distribution.default_radius - distribution.radius_variation
    max_r = distribution.default_radius + distribution.radius_variation
    val = rng.uniform(min_r, max_r)
    return round(val, 4)


class SpatialGridHash:
    """Lightweight 2D spatial hash grid for local-neighbor agent distance verification."""

    def __init__(self, cell_size: float = 1.0) -> None:
        self.cell_size = max(0.1, cell_size)
        self.grid: Dict[Tuple[int, int], List[Tuple[Point, float]]] = {}
        self.max_radius: float = 0.25

    def _cell_coords(self, pt: Point) -> Tuple[int, int]:
        cx = int(math.floor(pt.x / self.cell_size))
        cy = int(math.floor(pt.y / self.cell_size))
        return (cx, cy)

    def insert(self, pt: Point, radius: float) -> None:
        """Insert a placed agent position and radius into the spatial grid."""
        cell = self._cell_coords(pt)
        if cell not in self.grid:
            self.grid[cell] = []
        self.grid[cell].append((pt, radius))
        if radius > self.max_radius:
            self.max_radius = radius

    def has_overlap(self, pt: Point, radius: float, buffer: float = 0.0) -> bool:
        """Check if candidate (pt, radius) overlaps with any existing agent within (r1 + r2 + buffer).

        Dynamically calculates the required cell search neighborhood based on maximum
        possible interaction distance to eliminate false negatives across variable radii.
        """
        search_dist = radius + self.max_radius + buffer
        cell_range = max(1, int(math.ceil(search_dist / self.cell_size)))

        cx, cy = self._cell_coords(pt)
        for dx in range(-cell_range, cell_range + 1):
            for dy in range(-cell_range, cell_range + 1):
                neighbor_cell = (cx + dx, cy + dy)
                if neighbor_cell in self.grid:
                    for existing_pt, existing_r in self.grid[neighbor_cell]:
                        dist = pt.distance_to(existing_pt)
                        required_dist = radius + existing_r + buffer - EPSILON
                        if dist < required_dist:
                            return True
        return False

    def clear(self) -> None:
        """Clear the spatial grid."""
        self.grid.clear()
        self.max_radius = 0.25


def calculate_usable_area(
    building: Building,
    areas: Sequence[WalkableArea],
    clearance_margin: float = 0.0,
) -> float:
    """Calculate the approximate usable walkable surface area across given areas in m².

    If clearance_margin > 0, discounts boundary margins where agent centers cannot be placed.
    """
    total_area = 0.0
    unique_areas = list({a.id: a for a in areas}.values())
    for area in unique_areas:
        rect = area.bounds
        eff_w = max(0.0, rect.width - 2.0 * clearance_margin)
        eff_h = max(0.0, rect.height - 2.0 * clearance_margin)
        a = eff_w * eff_h
        if a <= 0.0:
            continue

        # Subtract obstacles overlapping this area
        for obs in building.obstacles:
            ox1 = max(rect.left + clearance_margin, obs.bounds.left - clearance_margin)
            oy1 = max(rect.top + clearance_margin, obs.bounds.top - clearance_margin)
            ox2 = min(rect.right - clearance_margin, obs.bounds.right + clearance_margin)
            oy2 = min(rect.bottom - clearance_margin, obs.bounds.bottom + clearance_margin)
            if ox2 > ox1 and oy2 > oy1:
                a -= (ox2 - ox1) * (oy2 - oy1)
        total_area += max(0.0, a)
    return total_area


def estimate_safe_capacity(
    building: Building,
    areas: Sequence[WalkableArea],
    default_radius: float = 0.25,
    radius_variation: float = 0.0,
    clearance_margin: float = 0.05,
    inter_agent_buffer: float = 0.05,
) -> int:
    """Estimate the theoretical upper-bound capacity based on hexagonal circle packing.

    Note: This is an advisory geometric upper-bound and does not guarantee that
    arbitrary irregular, obstacle-dense, or narrow corridor geometries can achieve
    this theoretical packing density during stochastic placement.

    Packing fraction eta_max = pi / (2 * sqrt(3)) approx 0.9069.
    Effective exclusion disk area = pi * R_eff^2.
    """
    margin = default_radius + clearance_margin
    usable_sqm = calculate_usable_area(building, areas, clearance_margin=margin)
    if usable_sqm <= 0.0:
        return 0

    r_eff = default_radius + radius_variation + clearance_margin + (inter_agent_buffer / 2.0)
    disk_area = math.pi * (r_eff**2)
    if disk_area <= 0.0:
        return 0

    eta_max = math.pi / (2.0 * math.sqrt(3.0))
    capacity = int(math.floor((eta_max * usable_sqm) / disk_area))
    return max(0, capacity)


@dataclass(frozen=True)
class SpawnTarget:
    """Unified target region for pedestrian generation, representing a WalkableArea or SpawnRegion."""

    id: str
    bounds: Rectangle
    weight: float
    walkable_area: WalkableArea
    target_exit_id: Optional[str] = None
    is_spawn_region: bool = False


def resolve_spawn_targets(
    building: Building,
    region: SpawnRegionConfig,
) -> Tuple[List[SpawnTarget], List[float]]:
    """Determine the valid target spawn domains (SpawnRegions or WalkableAreas) and their normalized selection weights."""
    use_spawn_regions = False
    if region.spawn_region_ids is not None:
        use_spawn_regions = True
    elif building.spawn_regions and region.allowed_area_ids is None:
        use_spawn_regions = True

    if use_spawn_regions and building.spawn_regions:
        all_srs = {sr.id: sr for sr in building.spawn_regions}
        if region.spawn_region_ids is not None:
            target_ids = [srid for srid in region.spawn_region_ids if srid in all_srs]
        else:
            target_ids = list(all_srs.keys())

        matched_srs = [all_srs[srid] for srid in target_ids]
        if not matched_srs:
            return ([], [])

        targets: List[SpawnTarget] = []
        weights: List[float] = []
        for sr in matched_srs:
            # Locate enclosing walkable area
            enclosing = (
                building.get_walkable_area(sr.walkable_area_id)
                if hasattr(sr, "walkable_area_id") and sr.walkable_area_id
                else None
            )
            if enclosing is None:
                center = Point((sr.bounds.left + sr.bounds.right) / 2.0, (sr.bounds.top + sr.bounds.bottom) / 2.0)
                enclosing = next(
                    (
                        a
                        for a in building.walkable_areas
                        if a.bounds.left - EPSILON <= center.x <= a.bounds.right + EPSILON
                        and a.bounds.top - EPSILON <= center.y <= a.bounds.bottom + EPSILON
                    ),
                    building.walkable_areas[0] if building.walkable_areas else None,
                )
            if enclosing is None:
                continue

            target = SpawnTarget(
                id=sr.id,
                bounds=sr.bounds,
                weight=sr.weight if sr.weight > 0.0 else 1.0,
                walkable_area=enclosing,
                target_exit_id=getattr(sr, "target_exit_id", None),
                is_spawn_region=True,
            )
            targets.append(target)
            weights.append(target.weight)

        total_w = sum(weights)
        if total_w <= 0.0:
            norm_w = [1.0 / len(targets)] * len(targets)
        else:
            norm_w = [w / total_w for w in weights]
        return (targets, norm_w)

    # Fallback / Default: use WalkableAreas
    valid_areas, norm_w = resolve_candidate_areas(building, region)
    targets = [
        SpawnTarget(
            id=a.id,
            bounds=a.bounds,
            weight=norm_w[idx],
            walkable_area=a,
            target_exit_id=None,
            is_spawn_region=False,
        )
        for idx, a in enumerate(valid_areas)
    ]
    return (targets, norm_w)


def resolve_candidate_areas(
    building: Building,
    region: SpawnRegionConfig,
) -> Tuple[List[WalkableArea], List[float]]:
    """Determine the valid target WalkableAreas and their sampling selection probabilities."""
    all_areas = {a.id: a for a in building.walkable_areas}

    if region.allowed_area_ids is not None:
        target_ids = [aid for aid in region.allowed_area_ids if aid in all_areas]
    else:
        target_ids = list(all_areas.keys())

    # Exclude prohibited areas
    excluded_set = set(region.excluded_area_ids)
    target_ids = [aid for aid in target_ids if aid not in excluded_set]

    valid_areas = [all_areas[aid] for aid in target_ids]
    if not valid_areas:
        return ([], [])

    # Calculate selection weights
    if region.area_weights is not None:
        weight_map = dict(region.area_weights)
        weights = [float(weight_map.get(a.id, 1.0)) for a in valid_areas]
    else:
        # Default weight proportional to area bounds size
        weights = [a.bounds.width * a.bounds.height for a in valid_areas]

    total_w = sum(weights)
    if total_w <= 0.0:
        weights = [1.0] * len(valid_areas)
        total_w = float(len(valid_areas))

    norm_weights = [w / total_w for w in weights]
    return (valid_areas, norm_weights)


def sample_candidate_position(
    area: Union[WalkableArea, SpawnTarget],
    radius: float,
    clearance_margin: float,
    strategy: PlacementStrategy,
    rng: random.Random,
    grid_index: int = 0,
    total_grid_points: int = 1,
    cluster_centers: Optional[Sequence[Point]] = None,
    cluster_std: float = 1.0,
    cluster_index: int = 0,
) -> Point:
    """Sample a 2D candidate point within a target region respecting boundary margins."""
    rect = area.bounds
    margin = radius + clearance_margin

    min_x = rect.left + margin
    max_x = rect.right - margin
    min_y = rect.top + margin
    max_y = rect.bottom - margin

    # If area is too narrow for full margin, fall back to center line
    if min_x > max_x:
        min_x = max_x = (rect.left + rect.right) / 2.0
    if min_y > max_y:
        min_y = max_y = (rect.top + rect.bottom) / 2.0

    if strategy == PlacementStrategy.CLUSTERED:
        if cluster_centers:
            center = cluster_centers[cluster_index % len(cluster_centers)]
        else:
            center = Point((rect.left + rect.right) / 2.0, (rect.top + rect.bottom) / 2.0)

        dx = rng.gauss(0.0, max(0.01, cluster_std))
        dy = rng.gauss(0.0, max(0.01, cluster_std))
        px = max(min_x, min(max_x, center.x + dx))
        py = max(min_y, min(max_y, center.y + dy))
        return Point(round(px, 4), round(py, 4))

    if strategy == PlacementStrategy.GRID_JITTER and total_grid_points > 1:
        # Deterministic regular lattice with randomized jitter
        cols = int(math.ceil(math.sqrt(total_grid_points * (rect.width / max(0.1, rect.height)))))
        cols = max(1, cols)
        rows = int(math.ceil(total_grid_points / cols))

        c = grid_index % cols
        r = (grid_index // cols) % rows

        step_x = (max_x - min_x) / max(1, cols - 1) if cols > 1 else 0.0
        step_y = (max_y - min_y) / max(1, rows - 1) if rows > 1 else 0.0

        base_x = min_x + c * step_x
        base_y = min_y + r * step_y

        jitter_x = rng.uniform(-0.25 * step_x, 0.25 * step_x) if step_x > 0 else 0.0
        jitter_y = rng.uniform(-0.25 * step_y, 0.25 * step_y) if step_y > 0 else 0.0

        px = max(min_x, min(max_x, base_x + jitter_x))
        py = max(min_y, min(max_y, base_y + jitter_y))
        return Point(round(px, 4), round(py, 4))

    # Standard UNIFORM_RANDOM rejection sampling
    px = rng.uniform(min_x, max_x)
    py = rng.uniform(min_y, max_y)
    return Point(round(px, 4), round(py, 4))


def is_candidate_clear_of_geometry(
    pt: Point,
    radius: float,
    clearance_margin: float,
    building: Building,
    target_area: Union[WalkableArea, SpawnTarget],
) -> bool:
    """Verify that a candidate point satisfies wall, obstacle, and walkable space clearances."""
    required_clearance = radius + clearance_margin

    # 1. Must be within the target region bounds
    rect = target_area.bounds
    if not (
        rect.left - EPSILON <= pt.x <= rect.right + EPSILON
        and rect.top - EPSILON <= pt.y <= rect.bottom + EPSILON
    ):
        return False

    # 2. Solid walls clearance
    for wall in building.walls:
        dist = distance_point_to_rect(pt, wall.footprint)
        if dist < required_clearance - EPSILON:
            return False

    # 3. Static obstacles clearance
    for obs in building.obstacles:
        dist = distance_point_to_rect(pt, obs.bounds)
        if dist < required_clearance - EPSILON:
            return False

    # 4. Walkable space verification using authoritative movement module
    if not is_position_in_walkable_space(pt, radius, building, target_exit=None):
        return False

    return True
