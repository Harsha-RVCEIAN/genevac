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
from genevac.environment.generation.factory import (
    LayoutFamily,
    ValidatedLayoutOutcome,
    create_layout_config,
    generate_layout,
    get_layout_config_class,
    get_layout_generator,
    is_pavan_default_config,
    layout_config_to_dict,
    list_available_json_maps,
    load_layout_config_file,
    parse_cli_layout_params,
    parse_layout_family,
    resolve_building_map_path,
)

__all__ = [
    "LayoutFamily",
    "ValidatedLayoutOutcome",
    "parse_layout_family",
    "get_layout_generator",
    "get_layout_config_class",
    "create_layout_config",
    "is_pavan_default_config",
    "layout_config_to_dict",
    "parse_cli_layout_params",
    "load_layout_config_file",
    "generate_layout",
    "list_available_json_maps",
    "resolve_building_map_path",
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

