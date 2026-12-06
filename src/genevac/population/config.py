"""Configuration models and enums for population generation in GenEvac-Sentinel."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import List, Optional, Tuple


class PlacementStrategy(str, Enum):
    """Spatial placement strategy for spawning pedestrians."""

    UNIFORM_RANDOM = "uniform_random"
    GRID_JITTER = "grid_jitter"
    CLUSTERED = "clustered"


class ExitAssignmentStrategy(str, Enum):
    """Exit assignment strategy for directing pedestrians toward evacuation portals."""

    NEAREST_REACHABLE = "nearest_reachable"
    UNIFORM_RANDOM_REACHABLE = "uniform_random_reachable"
    BALANCED_REACHABLE = "balanced_reachable"
    SPECIFIC_EXIT = "specific_exit"


class OverCapacityPolicy(str, Enum):
    """Behavior when the requested population exceeds spatial or attempt limits."""

    STRICT = "strict"
    BEST_EFFORT = "best_effort"
    CLAMP_MAX_SAFE = "clamp_max_safe"


@dataclass(frozen=True)
class AgentAttributeDistribution:
    """Distribution parameters for sampling individual pedestrian attributes.

    All physical attributes default to standard GenEvac-Sentinel specifications:
    - mean_speed: 1.3 m/s (standard walking velocity)
    - default_radius: 0.25 m (shoulder radius)
    """

    mean_speed: float = 1.3
    std_speed: float = 0.2
    min_speed: float = 0.8
    max_speed: float = 1.8
    default_radius: float = 0.25
    radius_variation: float = 0.0
    initial_status: str = "active"

    def __post_init__(self) -> None:
        """Validate attribute parameters upon instantiation."""
        errors = self.validate()
        if errors:
            raise ValueError(f"Invalid AgentAttributeDistribution: {'; '.join(errors)}")

    def validate(self) -> List[str]:
        """Validate attribute distribution constraints and return error messages."""
        errors: List[str] = []
        if not math.isfinite(self.mean_speed) or self.mean_speed < 0.0:
            errors.append(f"mean_speed must be non-negative and finite, got {self.mean_speed}")
        if not math.isfinite(self.std_speed) or self.std_speed < 0.0:
            errors.append(f"std_speed must be non-negative and finite, got {self.std_speed}")
        if not math.isfinite(self.min_speed) or self.min_speed < 0.0:
            errors.append(f"min_speed must be non-negative and finite, got {self.min_speed}")
        if not math.isfinite(self.max_speed) or self.max_speed < self.min_speed:
            errors.append(
                f"max_speed ({self.max_speed}) must be greater than or equal to min_speed ({self.min_speed})"
            )
        if self.mean_speed < self.min_speed or self.mean_speed > self.max_speed:
            errors.append(
                f"mean_speed ({self.mean_speed}) must lie within [min_speed, max_speed] = [{self.min_speed}, {self.max_speed}]"
            )

        if not math.isfinite(self.default_radius) or self.default_radius <= 0.0:
            errors.append(f"default_radius must be strictly positive (> 0), got {self.default_radius}")
        if not math.isfinite(self.radius_variation) or self.radius_variation < 0.0:
            errors.append(f"radius_variation must be non-negative, got {self.radius_variation}")
        if self.default_radius - self.radius_variation <= 0.0:
            errors.append(
                f"Minimum possible radius (default_radius - radius_variation = "
                f"{self.default_radius - self.radius_variation:.3f}m) must be strictly positive"
            )

        if self.initial_status != "active":
            errors.append(f"initial_status currently must be 'active', got {self.initial_status!r}")

        return errors


@dataclass(frozen=True)
class SpawnRegionConfig:
    """Target spatial region constraints for pedestrian spawning."""

    allowed_area_ids: Optional[Tuple[str, ...]] = None
    excluded_area_ids: Tuple[str, ...] = ()
    area_weights: Optional[Tuple[Tuple[str, float], ...]] = None
    spawn_region_ids: Optional[Tuple[str, ...]] = None

    def __post_init__(self) -> None:
        """Validate region parameters."""
        errors = self.validate()
        if errors:
            raise ValueError(f"Invalid SpawnRegionConfig: {'; '.join(errors)}")

    def validate(self) -> List[str]:
        """Validate region configuration and return error messages."""
        errors: List[str] = []
        if self.spawn_region_ids is not None:
            if not isinstance(self.spawn_region_ids, tuple):
                errors.append(f"spawn_region_ids must be a tuple of strings or None, got {type(self.spawn_region_ids)}")
            else:
                for srid in self.spawn_region_ids:
                    if not isinstance(srid, str) or not srid.strip():
                        errors.append(f"spawn_region_ids must contain non-empty strings, got {srid!r}")

        if self.allowed_area_ids is not None:
            if not isinstance(self.allowed_area_ids, tuple):
                errors.append(f"allowed_area_ids must be a tuple of strings or None, got {type(self.allowed_area_ids)}")
            else:
                for aid in self.allowed_area_ids:
                    if not isinstance(aid, str) or not aid.strip():
                        errors.append(f"allowed_area_ids must contain non-empty strings, got {aid!r}")

        if not isinstance(self.excluded_area_ids, tuple):
            errors.append(f"excluded_area_ids must be a tuple of strings, got {type(self.excluded_area_ids)}")
        else:
            for eid in self.excluded_area_ids:
                if not isinstance(eid, str) or not eid.strip():
                    errors.append(f"excluded_area_ids must contain non-empty strings, got {eid!r}")

        if self.allowed_area_ids is not None:
            overlap = set(self.allowed_area_ids).intersection(set(self.excluded_area_ids))
            if overlap:
                errors.append(f"Area IDs appear in both allowed and excluded sets: {sorted(overlap)}")

        if self.area_weights is not None:
            if not isinstance(self.area_weights, tuple):
                errors.append(f"area_weights must be a tuple of (area_id, weight) pairs, got {type(self.area_weights)}")
            else:
                total_w = 0.0
                for item in self.area_weights:
                    if not isinstance(item, tuple) or len(item) != 2:
                        errors.append(f"Each entry in area_weights must be a 2-tuple (area_id, weight), got {item!r}")
                        continue
                    aid, w = item
                    if not isinstance(aid, str) or not aid.strip():
                        errors.append(f"area_id in area_weights must be a non-empty string, got {aid!r}")
                    if not isinstance(w, (int, float)) or w < 0.0 or not math.isfinite(w):
                        errors.append(f"Weight for area '{aid}' must be non-negative and finite, got {w}")
                    else:
                        total_w += float(w)
                if total_w <= 0.0 and len(self.area_weights) > 0:
                    errors.append("Sum of weights in area_weights must be strictly positive")

        return errors


@dataclass(frozen=True)
class PopulationConfig:
    """Master configuration for generating a pedestrian population.

    Coordinates population size, placement strategy, exit assignment,
    attribute distribution, region restrictions, and safety clearances.
    """

    count: int = 10
    placement_strategy: PlacementStrategy = PlacementStrategy.UNIFORM_RANDOM
    exit_strategy: ExitAssignmentStrategy = ExitAssignmentStrategy.NEAREST_REACHABLE
    specific_exit_id: Optional[str] = None
    over_capacity_policy: OverCapacityPolicy = OverCapacityPolicy.STRICT
    attributes: AgentAttributeDistribution = field(default_factory=AgentAttributeDistribution)
    region: SpawnRegionConfig = field(default_factory=SpawnRegionConfig)
    clearance_margin: float = 0.05
    inter_agent_buffer: float = 0.05
    max_placement_attempts: int = 500
    cluster_count: int = 1
    cluster_std: float = 1.0
    cluster_centers: Optional[Tuple[Tuple[float, float], ...]] = None
    seed: Optional[int] = 42
    id_prefix: str = "ped"

    def __post_init__(self) -> None:
        """Validate master population configuration upon creation."""
        errors = self.validate()
        if errors:
            raise ValueError(f"Invalid PopulationConfig: {'; '.join(errors)}")

    def validate(self) -> List[str]:
        """Validate all parameters, returning a list of diagnostic error strings."""
        errors: List[str] = []

        if not isinstance(self.count, int) or isinstance(self.count, bool):
            errors.append(f"count must be an integer, got {type(self.count).__name__}")
        elif self.count < 0:
            errors.append(f"count cannot be negative, got {self.count}")

        if not isinstance(self.placement_strategy, PlacementStrategy):
            try:
                PlacementStrategy(self.placement_strategy)
            except ValueError:
                errors.append(f"Unknown placement_strategy: {self.placement_strategy!r}")

        if not isinstance(self.exit_strategy, ExitAssignmentStrategy):
            try:
                ExitAssignmentStrategy(self.exit_strategy)
            except ValueError:
                errors.append(f"Unknown exit_strategy: {self.exit_strategy!r}")

        if self.exit_strategy == ExitAssignmentStrategy.SPECIFIC_EXIT:
            if not self.specific_exit_id or not isinstance(self.specific_exit_id, str):
                errors.append("specific_exit_id must be provided when exit_strategy is SPECIFIC_EXIT")

        if not isinstance(self.over_capacity_policy, OverCapacityPolicy):
            try:
                OverCapacityPolicy(self.over_capacity_policy)
            except ValueError:
                errors.append(f"Unknown over_capacity_policy: {self.over_capacity_policy!r}")

        if not math.isfinite(self.clearance_margin) or self.clearance_margin < 0.0:
            errors.append(f"clearance_margin must be non-negative and finite, got {self.clearance_margin}")

        if not math.isfinite(self.inter_agent_buffer) or self.inter_agent_buffer < 0.0:
            errors.append(f"inter_agent_buffer must be non-negative and finite, got {self.inter_agent_buffer}")

        if not isinstance(self.max_placement_attempts, int) or self.max_placement_attempts < 1:
            errors.append(f"max_placement_attempts must be an integer >= 1, got {self.max_placement_attempts}")

        if not isinstance(self.cluster_count, int) or isinstance(self.cluster_count, bool) or self.cluster_count < 1:
            errors.append(f"cluster_count must be an integer >= 1, got {self.cluster_count!r}")

        if not math.isfinite(self.cluster_std) or self.cluster_std <= 0.0:
            errors.append(f"cluster_std must be strictly positive (> 0), got {self.cluster_std}")

        if self.cluster_centers is not None:
            if not isinstance(self.cluster_centers, tuple):
                errors.append(f"cluster_centers must be a tuple of (x, y) coordinates or None, got {type(self.cluster_centers)}")
            elif len(self.cluster_centers) != self.cluster_count:
                errors.append(
                    f"cluster_centers length ({len(self.cluster_centers)}) must match cluster_count ({self.cluster_count})"
                )
            else:
                for pt in self.cluster_centers:
                    if not isinstance(pt, tuple) or len(pt) != 2 or not all(isinstance(c, (int, float)) and math.isfinite(c) for c in pt):
                        errors.append(f"Each cluster center must be a 2-tuple of finite floats, got {pt!r}")

        if not self.id_prefix or not isinstance(self.id_prefix, str) or not self.id_prefix.strip():
            errors.append(f"id_prefix must be a non-empty string, got {self.id_prefix!r}")

        # Delegate validation to nested components
        if isinstance(self.attributes, AgentAttributeDistribution):
            errors.extend(self.attributes.validate())
        else:
            errors.append("attributes must be an instance of AgentAttributeDistribution")

        if isinstance(self.region, SpawnRegionConfig):
            errors.extend(self.region.validate())
        else:
            errors.append("region must be an instance of SpawnRegionConfig")

        return errors

