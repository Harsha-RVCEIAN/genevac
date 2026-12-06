"""Result containers and metadata representations for generated populations."""

from __future__ import annotations

from dataclasses import dataclass, field
import datetime
from typing import Any, Dict, List, Optional

from genevac.pedestrian.models import PedestrianState
from genevac.pedestrian.registry import PedestrianRegistry


@dataclass(frozen=True)
class PopulationMetadata:
    """Provenance and reproduction metadata for a generated pedestrian population."""

    requested_count: int
    placed_count: int
    seed: Optional[int]
    placement_strategy: str
    exit_strategy: str
    over_capacity_policy: str
    achieved_density: float
    area_distribution: Dict[str, int]
    exit_distribution: Dict[str, int]
    generation_time_ms: float = 0.0
    generated_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert metadata to a serializable dictionary."""
        return {
            "requested_count": self.requested_count,
            "placed_count": self.placed_count,
            "seed": self.seed,
            "placement_strategy": self.placement_strategy,
            "exit_strategy": self.exit_strategy,
            "over_capacity_policy": self.over_capacity_policy,
            "achieved_density": self.achieved_density,
            "area_distribution": dict(self.area_distribution),
            "exit_distribution": dict(self.exit_distribution),
            "generation_time_ms": self.generation_time_ms,
            "generated_at": self.generated_at,
        }


@dataclass
class PopulationResult:
    """Encapsulates the complete outcome of a population generation attempt.

    Contains the generated PedestrianState cohort, the populated PedestrianRegistry,
    provenance metadata, and diagnostic error or warning messages.
    """

    cohort: List[PedestrianState]
    registry: PedestrianRegistry
    metadata: PopulationMetadata
    success: bool
    is_partial: bool = False
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def count(self) -> int:
        """Return the number of pedestrians successfully placed."""
        return len(self.cohort)

    @property
    def has_errors(self) -> bool:
        """Return True if any diagnostic errors were encountered."""
        return len(self.errors) > 0

