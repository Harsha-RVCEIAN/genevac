"""Environment module for GenEvac-Sentinel.

Defines geometry primitives, environment domain models, floor-plan builders,
JSON serialization / deserialization routines, and environment map abstractions.
"""

from genevac.environment.builder import create_initial_building
from genevac.environment.environment_map import EnvironmentMap
from genevac.environment.geometry import (
    LineSegment,
    Point,
    Rectangle,
    Wall,
    WallAlignment,
    WallType,
)
from genevac.environment.models import (
    Building,
    Doorway,
    Exit,
    Obstacle,
    SpawnRegion,
    WalkableArea,
)
from genevac.environment.serialization import (
    SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSIONS,
    building_from_dict,
    building_to_dict,
    load_building,
    save_building,
    spawn_region_from_dict,
    spawn_region_to_dict,
)

__all__ = [
    "Point",
    "Rectangle",
    "LineSegment",
    "Wall",
    "WallType",
    "WallAlignment",
    "WalkableArea",
    "Doorway",
    "Obstacle",
    "Exit",
    "SpawnRegion",
    "Building",
    "EnvironmentMap",
    "create_initial_building",
    "SCHEMA_VERSION",
    "SUPPORTED_SCHEMA_VERSIONS",
    "building_to_dict",
    "building_from_dict",
    "save_building",
    "load_building",
    "spawn_region_to_dict",
    "spawn_region_from_dict",
]
