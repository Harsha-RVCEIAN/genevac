"""Population and pedestrian spawn generation system for GenEvac-Sentinel.

Provides environment-aware, deterministic, and simulation-compatible population
generation across procedural layouts (Bottleneck, OpenHall, CorridorNetwork)
and arbitrary Building environments.
"""

from genevac.population.config import (
    AgentAttributeDistribution,
    ExitAssignmentStrategy,
    OverCapacityPolicy,
    PlacementStrategy,
    PopulationConfig,
    SpawnRegionConfig,
)
from genevac.population.generator import PopulationGenerator
from genevac.population.models import PopulationMetadata, PopulationResult
from genevac.population.sampling import SpawnTarget, resolve_spawn_targets
from genevac.population.validation import PopulationValidator

__all__ = [
    "AgentAttributeDistribution",
    "ExitAssignmentStrategy",
    "OverCapacityPolicy",
    "PlacementStrategy",
    "PopulationConfig",
    "PopulationGenerator",
    "PopulationMetadata",
    "PopulationResult",
    "PopulationValidator",
    "SpawnRegionConfig",
    "SpawnTarget",
    "resolve_spawn_targets",
]

