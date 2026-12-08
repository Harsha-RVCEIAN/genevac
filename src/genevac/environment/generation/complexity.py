"""Layout complexity metric calculation for GenEvac-Sentinel.

Defines a quantitative, deterministic measure of layout complexity for evacuation environments.
Normalized to [0.0, 1.0].
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

from genevac.environment.models import Building


@dataclass(frozen=True)
class LayoutComplexity:
    """Quantitative evaluation of evacuation layout complexity."""

    score: float
    factors: Dict[str, float]
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert complexity evaluation to a serializable dictionary."""
        return {
            "score": self.score,
            "factors": dict(self.factors),
            "details": dict(self.details),
        }


def compute_layout_complexity(building: Building) -> LayoutComplexity:
    """Compute the normalized layout complexity score [0.0, 1.0] for a building.

    The complexity metric is composed of 5 explainable factors:
    1. compartmentalization (weight: 0.25): Degree of spatial division (walkable area count).
    2. topological_density (weight: 0.25): Inter-area connectivity degree via doorways.
    3. obstacle_density (weight: 0.15): Interior obstacle clutter and area fraction.
    4. bottleneck_severity (weight: 0.20): Narrowness of internal openings relative to agent clearance.
    5. exit_distribution (weight: 0.15): Ratio of walkable areas to available exits.

    Formula:
        score = round(
            0.25 * compartmentalization +
            0.25 * topological_density +
            0.15 * obstacle_density +
            0.20 * bottleneck_severity +
            0.15 * exit_distribution,
            4
        )

    Returns:
        LayoutComplexity containing composite score, individual factors, and raw characteristics.
    """
    num_areas = len(building.walkable_areas)
    num_doors = len(building.doorways)
    num_exits = len(building.exits)
    num_obs = len(building.obstacles)

    # 1. Compartmentalization: normalized over [0, 10] additional areas beyond a single room
    # 1 area -> 0.0; 5 areas -> 0.40; 11+ areas -> 1.0
    c_comp = min(1.0, max(0.0, float(num_areas - 1)) / 10.0)

    # 2. Topological density: average doorway degree per area normalized to max expected degree 3.0
    avg_degree = (2.0 * float(num_doors)) / max(1.0, float(num_areas))
    c_topo = min(1.0, avg_degree / 3.0)

    # 3. Obstacle density: count (up to 10) and area fraction (up to 10% of building footprint)
    total_bldg_area = max(1.0, float(building.width * building.height))
    total_obs_area = sum(float(o.bounds.width * o.bounds.height) for o in building.obstacles)
    obs_frac = total_obs_area / total_bldg_area
    c_obs = min(1.0, 0.5 * min(float(num_obs), 10.0) / 10.0 + 0.5 * min(obs_frac, 0.10) / 0.10)

    # 4. Bottleneck severity: narrowest doorway opening relative to standard width (2.0m) and clearance (0.8m)
    if building.doorways:
        min_door_w = min(float(d.width) for d in building.doorways)
        # Linear ramp from 2.0m (0.0 severity) down to 0.8m (1.0 severity)
        if min_door_w >= 2.0:
            c_bottle = 0.0
        elif min_door_w <= 0.8:
            c_bottle = 1.0
        else:
            c_bottle = (2.0 - min_door_w) / (2.0 - 0.8)
    else:
        min_door_w = None
        c_bottle = 0.0

    # 5. Exit distribution: ratio of areas to available exits
    ratio = float(num_areas) / max(1.0, float(num_exits))
    # Baseline ratio is 1.0 (1 area per exit -> 0.0). Reaches 1.0 at 6 areas per exit.
    c_exit = min(1.0, max(0.0, ratio - 1.0) / 5.0)

    composite = (
        0.25 * c_comp +
        0.25 * c_topo +
        0.15 * c_obs +
        0.20 * c_bottle +
        0.15 * c_exit
    )
    score = round(max(0.0, min(1.0, composite)), 4)

    factors = {
        "compartmentalization": round(c_comp, 4),
        "topological_density": round(c_topo, 4),
        "obstacle_density": round(c_obs, 4),
        "bottleneck_severity": round(c_bottle, 4),
        "exit_distribution": round(c_exit, 4),
    }

    details = {
        "num_walkable_areas": num_areas,
        "num_doorways": num_doors,
        "num_obstacles": num_obs,
        "num_exits": num_exits,
        "min_doorway_width": min_door_w,
        "obstacle_area_fraction": round(obs_frac, 4),
    }

    return LayoutComplexity(score=score, factors=factors, details=details)

