"""Procedural layout generation package for GenEvac-Sentinel.

Provides:
- BaseLayoutGenerator, GenerationResult, GenerationMetadata: Generator interface and contracts
- BaseLayoutConfig, BottleneckConfig, OpenHallConfig, CorridorNetworkConfig: Configuration models
- GeometryComposer: Boundary calculation, wall splitting, and perimeter assembly
- EvacuationReachabilityValidator, ReachabilityReport: Routing reachability verification
- BottleneckGenerator, OpenHallGenerator, CorridorNetworkGenerator: Initial layout families
"""

from genevac.environment.generation.base import (
    BaseLayoutGenerator,
    GenerationMetadata,
    GenerationResult,
)
from genevac.environment.generation.complexity import (
    LayoutComplexity,
    compute_layout_complexity,
)
from genevac.environment.generation.composer import GeometryComposer
from genevac.environment.generation.config import (
    BaseLayoutConfig,
    BottleneckConfig,
    CorridorNetworkConfig,
    ExitSpec,
    MultiRoomConfig,
    ObstacleArrangement,
    ObstacleConfig,
    OpenHallConfig,
)
from genevac.environment.generation.families import (
    BottleneckGenerator,
    CorridorNetworkGenerator,
    MultiRoomGenerator,
    OpenHallGenerator,
)
from genevac.environment.generation.obstacles import ObstacleGenerator
from genevac.environment.generation.randomization import (
    ChoiceRange,
    FloatRange,
    IntRange,
    LayoutParameterSampler,
    ParameterRange,
    is_range_spec,
    parse_range,
)
from genevac.environment.generation.validation import (
    EvacuationReachabilityValidator,
    LayoutValidationReport,
    LayoutValidator,
    ReachabilityReport,
)

__all__ = [
    "BaseLayoutGenerator",
    "GenerationResult",
    "GenerationMetadata",
    "BaseLayoutConfig",
    "BottleneckConfig",
    "OpenHallConfig",
    "CorridorNetworkConfig",
    "MultiRoomConfig",
    "ExitSpec",
    "ObstacleArrangement",
    "ObstacleConfig",
    "ObstacleGenerator",
    "GeometryComposer",
    "EvacuationReachabilityValidator",
    "ReachabilityReport",
    "LayoutValidator",
    "LayoutValidationReport",
    "BottleneckGenerator",
    "OpenHallGenerator",
    "CorridorNetworkGenerator",
    "MultiRoomGenerator",
    "LayoutComplexity",
    "compute_layout_complexity",
    "ParameterRange",
    "FloatRange",
    "IntRange",
    "ChoiceRange",
    "LayoutParameterSampler",
    "is_range_spec",
    "parse_range",
]

