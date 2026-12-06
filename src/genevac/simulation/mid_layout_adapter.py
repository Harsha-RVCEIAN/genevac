"""Pavan-side layout compatibility adapter for GenEvac-Sentinel MID (Phase 1).

Converts a validated Pavan ``genevac.environment.models.Building`` layout into
the environment representations consumed by the existing MID implementations
without modifying any MID model code, interfaces, data contracts, or weights:

1. ``building_to_environment_map(building)`` -> ``genevac.environment.EnvironmentMap``
   Consumed directly by ``EvacuationMIDPredictor`` (``src/genevac/prediction/mid.py``)
   and exit-ID goal lookup in ``LayoutConditionedMIDPredictor`` / ``PredictionContext``.
2. ``building_to_scene_layout_raster(building)`` -> ``SceneLayoutRaster``
   Consumed by ``LayoutConditionedMIDPredictor`` (``src/genevac/prediction/mid_layout.py``).
3. ``convert_building_for_mid(building)`` -> ``AdaptedMIDLayout``
   Bundles both converted representations with deterministic metadata and ID mappings.

Coordinate convention preserved strictly without scaling or axis flipping:
- Origin: top-left ``(0.0, 0.0)``
- ``+X``: right (east)
- ``+Y``: down (south)
- Spatial units: SI metres (``m``)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from genevac.environment import (
    EnvironmentMap,
    Exit as MidExit,
    Obstacle as MidObstacle,
)
from genevac.environment.geometry import Wall
from genevac.environment.models import Building
from genevac.prediction.layout_raster import (
    LAYOUT_CHANNEL_NAMES,
    SceneCoordinateTransform,
    SceneLayoutRaster,
    compute_signed_distance_channel,
)


EPSILON: float = 1e-6


class MidLayoutCompatibilityError(ValueError):
    """Raised when a Building layout is invalid, unsupported, or ambiguous for MID conversion."""


@dataclass(frozen=True)
class AdaptedMIDLayout:
    """Deterministic bundle of converted MID environment representations for a Pavan Building."""

    building_id: str
    environment_map: EnvironmentMap
    layout_raster: SceneLayoutRaster
    exit_ids: Tuple[str, ...]
    wall_ids: Tuple[str, ...]
    obstacle_ids: Tuple[str, ...]
    walkable_area_ids: Tuple[str, ...]
    doorway_ids: Tuple[str, ...]
    provenance: Mapping[str, Any]


def _is_finite_positive(value: Any) -> bool:
    return type(value) in (int, float) and not isinstance(value, bool) and math.isfinite(float(value)) and float(value) > 0.0


def _is_axis_aligned_wall(wall: Wall, eps: float = EPSILON) -> bool:
    """Return True if wall is strictly horizontal or strictly vertical with positive length."""
    dx = abs(wall.end.x - wall.start.x)
    dy = abs(wall.end.y - wall.start.y)
    is_horiz = dy <= eps and dx > eps
    is_vert = dx <= eps and dy > eps
    return is_horiz or is_vert


def _walkable_areas_cover_building_bounds(building: Building, eps: float = EPSILON) -> Tuple[bool, Optional[Tuple[float, float]]]:
    """Check whether union of building.walkable_areas tiles [0, width] x [0, height] completely.

    Uses exact elementary grid cells formed by the unique sorted X and Y edges of
    the building boundary and all walkable area rectangles. Returns ``(True, None)``
    if fully covered, otherwise ``(False, (sample_x, sample_y))`` pointing to an
    uncovered void cell center.
    """
    xs_raw = [0.0, float(building.width)]
    ys_raw = [0.0, float(building.height)]
    for area in building.walkable_areas:
        xs_raw.extend([float(area.bounds.left), float(area.bounds.right)])
        ys_raw.extend([float(area.bounds.top), float(area.bounds.bottom)])

    def _dedup_sorted(vals: Sequence[float]) -> List[float]:
        s = sorted(vals)
        out: List[float] = []
        for v in s:
            if not out or abs(v - out[-1]) > eps:
                out.append(v)
        return out

    xs = _dedup_sorted(xs_raw)
    ys = _dedup_sorted(ys_raw)

    for ix in range(len(xs) - 1):
        cx = 0.5 * (xs[ix] + xs[ix + 1])
        if cx < 0.0 or cx > building.width:
            continue
        for iy in range(len(ys) - 1):
            cy = 0.5 * (ys[iy] + ys[iy + 1])
            if cy < 0.0 or cy > building.height:
                continue
            covered = any(
                (area.bounds.left - eps <= cx <= area.bounds.right + eps)
                and (area.bounds.top - eps <= cy <= area.bounds.bottom + eps)
                for area in building.walkable_areas
            )
            if not covered:
                return False, (cx, cy)
    return True, None


def validate_building_for_mid(
    building: Building,
    *,
    allow_closed_exits: bool = False,
    require_full_walkable_coverage: bool = True,
) -> None:
    """Validate that a Pavan Building can be converted losslessly and unambiguously for MID.

    Raises:
        TypeError: If ``building`` is not a ``genevac.environment.models.Building``.
        MidLayoutCompatibilityError: If geometry is invalid, incomplete, or unsupported.
    """
    if not isinstance(building, Building):
        raise TypeError(
            f"Expected genevac.environment.models.Building, got {type(building).__name__}"
        )

    if not (_is_finite_positive(building.width) and _is_finite_positive(building.height)):
        raise MidLayoutCompatibilityError(
            f"Building '{building.id}' must have finite positive dimensions, "
            f"got width={building.width!r}, height={building.height!r}."
        )

    try:
        building.validate()
    except Exception as exc:
        raise MidLayoutCompatibilityError(
            f"Building '{building.id}' failed Pavan Building.validate(): {exc}"
        ) from exc

    if not building.walkable_areas:
        raise MidLayoutCompatibilityError(
            f"Building '{building.id}' has no walkable_areas; cannot represent navigable space for MID."
        )

    if not building.exits:
        raise MidLayoutCompatibilityError(
            f"Building '{building.id}' has no exits; MID evacuation layout requires at least one exit."
        )

    for ex in building.exits:
        coords = (ex.segment.start.x, ex.segment.start.y, ex.segment.end.x, ex.segment.end.y, ex.width)
        if not all(math.isfinite(float(v)) for v in coords):
            raise MidLayoutCompatibilityError(
                f"Exit '{ex.id}' contains non-finite geometry coordinates or width."
            )
        if not allow_closed_exits and not ex.is_open:
            raise MidLayoutCompatibilityError(
                f"Exit '{ex.id}' is closed (is_open=False). EnvironmentMap.Exit has no is_open field; "
                "refusing to silently expose a closed exit as open."
            )

    for wall in building.walls:
        vals = (wall.start.x, wall.start.y, wall.end.x, wall.end.y, wall.thickness)
        if not all(math.isfinite(float(v)) for v in vals):
            raise MidLayoutCompatibilityError(
                f"Wall '{wall.id}' contains non-finite geometry coordinates or thickness."
            )
        if not _is_axis_aligned_wall(wall):
            raise MidLayoutCompatibilityError(
                f"Wall '{wall.id}' from ({wall.start.x}, {wall.start.y}) to ({wall.end.x}, {wall.end.y}) "
                "is diagonal or zero-length; axis-aligned bounding-box conversion would distort geometry."
            )

    for obs in building.obstacles:
        vals = (obs.bounds.x, obs.bounds.y, obs.bounds.width, obs.bounds.height)
        if not all(math.isfinite(float(v)) for v in vals):
            raise MidLayoutCompatibilityError(
                f"Obstacle '{obs.id}' contains non-finite bounding box values."
            )

    if require_full_walkable_coverage:
        is_covered, void_pt = _walkable_areas_cover_building_bounds(building)
        if not is_covered:
            raise MidLayoutCompatibilityError(
                f"Building '{building.id}' walkable_areas do not cover full [0, {building.width}] x "
                f"[0, {building.height}] bounding box (uncovered void near {void_pt}). "
                "EnvironmentMap treats all uncovered space inside [0, width] x [0, height] as walkable."
            )


def building_to_environment_map(
    building: Building,
    *,
    include_walls: bool = True,
    allow_closed_exits: bool = False,
) -> EnvironmentMap:
    """Convert a validated Pavan ``Building`` to MID's ``EnvironmentMap``.

    Preserves:
    - Building outer bounds ``(width, height)`` in metres with top-left origin ``(0, 0)``.
    - All static ``building.obstacles`` as ``(min_x, min_y, max_x, max_y)`` tuples with exact IDs.
    - All axis-aligned ``building.walls`` (when ``include_walls=True``) via their exact physical
      2D ``wall.footprint`` rectangles with exact ``wall.id``s, leaving doorway and exit openings clear.
    - All ``building.exits`` in original order with exact ``ex.id``, segment midpoint ``position``,
      and exact ``width``.
    """
    validate_building_for_mid(
        building,
        allow_closed_exits=allow_closed_exits,
        require_full_walkable_coverage=True,
    )

    env = EnvironmentMap(width=float(building.width), height=float(building.height))

    for obs in building.obstacles:
        b = obs.bounds
        env.add_obstacle(
            MidObstacle(
                id=obs.id,
                bounds=(float(b.left), float(b.top), float(b.right), float(b.bottom)),
            )
        )

    if include_walls:
        for wall in building.walls:
            fp = wall.footprint
            env.add_obstacle(
                MidObstacle(
                    id=wall.id,
                    bounds=(float(fp.left), float(fp.top), float(fp.right), float(fp.bottom)),
                )
            )

    for ex in building.exits:
        mid_x = 0.5 * (float(ex.segment.start.x) + float(ex.segment.end.x))
        mid_y = 0.5 * (float(ex.segment.start.y) + float(ex.segment.end.y))
        env.add_exit(
            MidExit(
                id=ex.id,
                position=(mid_x, mid_y),
                width=float(ex.width),
            )
        )

    return env


def building_to_scene_layout_raster(
    building: Building,
    *,
    resolution_m: float = 0.25,
    sdf_clip_m: float = 5.0,
    allow_closed_exits: bool = False,
) -> SceneLayoutRaster:
    """Convert a validated Pavan ``Building`` to a 4-channel ``SceneLayoutRaster`` for ``mid_layout.py``.

    Channels (fixed ``LAYOUT_CHANNEL_NAMES`` order):
    - ``0: walkable``        — 1.0 inside walkable areas minus obstacles/walls, 0.0 elsewhere
    - ``1: obstacles``       — 1.0 inside static obstacles, wall footprints, or non-walkable regions
    - ``2: exits``           — 1.0 along exit opening segments (at least 1 cell thick)
    - ``3: signed_distance`` — normalized signed distance in [-1, 1] via ``compute_signed_distance_channel``
    """
    if not _is_finite_positive(resolution_m):
        raise MidLayoutCompatibilityError(
            f"resolution_m must be finite and positive, got {resolution_m!r}."
        )
    if not _is_finite_positive(sdf_clip_m):
        raise MidLayoutCompatibilityError(
            f"sdf_clip_m must be finite and positive, got {sdf_clip_m!r}."
        )

    validate_building_for_mid(
        building,
        allow_closed_exits=allow_closed_exits,
        require_full_walkable_coverage=False,
    )

    width_m = float(building.width)
    height_m = float(building.height)
    cols = max(2, int(round(width_m / float(resolution_m))))
    rows = max(2, int(round(height_m / float(resolution_m))))

    transform = SceneCoordinateTransform(
        dataset_units="meters",
        meters_per_pixel=1.0,
        world_offset_m=(0.0, 0.0),
        homography_world_to_image=None,
        bounds_m=(0.0, 0.0, width_m, height_m),
        raster_shape=(rows, cols),
        image_shape=None,
    )

    dx, dy = transform.resolution_xy_m
    cell_x = (np.arange(cols, dtype=np.float64) + 0.5) * dx  # (W,)
    cell_y = (np.arange(rows, dtype=np.float64) + 0.5) * dy  # (H,)

    walk_base = np.zeros((rows, cols), dtype=bool)
    for area in building.walkable_areas:
        b = area.bounds
        x_mask = (cell_x >= b.left - EPSILON) & (cell_x <= b.right + EPSILON)
        y_mask = (cell_y >= b.top - EPSILON) & (cell_y <= b.bottom + EPSILON)
        walk_base |= np.outer(y_mask, x_mask)

    obst_mask = ~walk_base
    for obs in building.obstacles:
        b = obs.bounds
        x_mask = (cell_x >= b.left - EPSILON) & (cell_x <= b.right + EPSILON)
        y_mask = (cell_y >= b.top - EPSILON) & (cell_y <= b.bottom + EPSILON)
        obst_mask |= np.outer(y_mask, x_mask)

    for wall in building.walls:
        fp = wall.footprint
        # Strict positive-area cell overlap with physical wall footprint preserves exact doorway/exit openings
        x_mask = (cell_x + 0.5 * dx > fp.left + EPSILON) & (cell_x - 0.5 * dx < fp.right - EPSILON)
        y_mask = (cell_y + 0.5 * dy > fp.top + EPSILON) & (cell_y - 0.5 * dy < fp.bottom - EPSILON)
        obst_mask |= np.outer(y_mask, x_mask)

    walk_mask = walk_base & (~obst_mask)

    exit_mask = np.zeros((rows, cols), dtype=bool)
    exit_centers: List[Tuple[float, float]] = []
    for ex in building.exits:
        x0 = min(float(ex.segment.start.x), float(ex.segment.end.x))
        x1 = max(float(ex.segment.start.x), float(ex.segment.end.x))
        y0 = min(float(ex.segment.start.y), float(ex.segment.end.y))
        y1 = max(float(ex.segment.start.y), float(ex.segment.end.y))
        if abs(x1 - x0) <= EPSILON:
            x_mask = (cell_x - 0.5 * dx <= x0 + EPSILON) & (cell_x + 0.5 * dx >= x0 - EPSILON)
        else:
            x_mask = (cell_x + 0.5 * dx > x0 + EPSILON) & (cell_x - 0.5 * dx < x1 - EPSILON)
        if abs(y1 - y0) <= EPSILON:
            y_mask = (cell_y - 0.5 * dy <= y0 + EPSILON) & (cell_y + 0.5 * dy >= y0 - EPSILON)
        else:
            y_mask = (cell_y + 0.5 * dy > y0 + EPSILON) & (cell_y - 0.5 * dy < y1 - EPSILON)
        exit_mask |= np.outer(y_mask, x_mask)
        exit_centers.append((0.5 * (x0 + x1), 0.5 * (y0 + y1)))

    # Keep exit portal cells walkable/unblocked
    obst_mask &= ~exit_mask
    walk_mask |= exit_mask

    sdf = compute_signed_distance_channel(
        walkable_mask=walk_mask,
        obstacle_mask=obst_mask,
        resolution_xy_m=(dx, dy),
        clip_distance_m=float(sdf_clip_m),
    )

    channels = np.stack(
        [
            walk_mask.astype(np.float32),
            obst_mask.astype(np.float32),
            exit_mask.astype(np.float32),
            sdf.astype(np.float32),
        ],
        axis=0,
    )

    return SceneLayoutRaster(
        scene_id=str(building.id),
        channels=channels,
        transform=transform,
        channel_availability={name: True for name in LAYOUT_CHANNEL_NAMES},
        provenance={
            "source": "pavan_building_mid_layout_adapter",
            "building_id": building.id,
            "origin": "top_left_0_0",
            "axes": "+X_right_+Y_down",
            "units": "meters",
            "resolution_m": float(resolution_m),
            "exit_ids": [ex.id for ex in building.exits],
            "wall_ids": [w.id for w in building.walls],
            "obstacle_ids": [o.id for o in building.obstacles],
            "walkable_area_ids": [a.id for a in building.walkable_areas],
            "doorway_ids": [d.id for d in building.doorways],
            "has_ground_truth_geometry": True,
        },
        unavailable_reason=None,
        annotated_exit_centers_m=tuple(exit_centers),
    )


def convert_building_for_mid(
    building: Building,
    *,
    include_walls: bool = True,
    resolution_m: float = 0.25,
    sdf_clip_m: float = 5.0,
    allow_closed_exits: bool = False,
) -> AdaptedMIDLayout:
    """Convert a Pavan ``Building`` into both MID environment representations deterministically."""
    env_map = building_to_environment_map(
        building,
        include_walls=include_walls,
        allow_closed_exits=allow_closed_exits,
    )
    raster = building_to_scene_layout_raster(
        building,
        resolution_m=resolution_m,
        sdf_clip_m=sdf_clip_m,
        allow_closed_exits=allow_closed_exits,
    )
    return AdaptedMIDLayout(
        building_id=building.id,
        environment_map=env_map,
        layout_raster=raster,
        exit_ids=tuple(ex.id for ex in building.exits),
        wall_ids=tuple(w.id for w in building.walls),
        obstacle_ids=tuple(o.id for o in building.obstacles),
        walkable_area_ids=tuple(a.id for a in building.walkable_areas),
        doorway_ids=tuple(d.id for d in building.doorways),
        provenance=MappingProxyType(
            {
                "adapter": "genevac.simulation.mid_layout_adapter",
                "origin": "(0.0, 0.0) top-left",
                "axes": "+X right, +Y down",
                "units": "meters",
                "include_walls_in_environment_map": bool(include_walls),
                "raster_resolution_m": float(resolution_m),
                "allow_closed_exits": bool(allow_closed_exits),
            }
        ),
    )


__all__ = [
    "AdaptedMIDLayout",
    "MidLayoutCompatibilityError",
    "building_to_environment_map",
    "building_to_scene_layout_raster",
    "convert_building_for_mid",
    "validate_building_for_mid",
]
