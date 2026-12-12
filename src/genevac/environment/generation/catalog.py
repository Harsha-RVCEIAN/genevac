"""Layout catalog: 10 base layouts x 5 feature settings (plus the 10 plain bases = 60 layouts).

Every catalog layout is a normal :class:`Building` produced by the existing procedural families
and then post-processed with two generic, validated operations:

* :func:`add_exit`      - cut an extra exterior exit into an existing exterior wall;
* :func:`add_obstacles` - add rectangular obstacles using the existing ``ObstacleGenerator``.

The five features applied to every base layout are

==============  ==========================================================================
``exit_near``   +1 exit on the same wall as the main exit (a nearby alternative exit)
``exit_far``    +1 exit placed as far as possible from all existing exits
``obstacles``   +2..3 interior obstacles
``wide``        exits and doors/constrictions ~1.5x wider
``narrow``      exits and doors/constrictions ~0.7x narrower (stress case)
==============  ==========================================================================

Names look like ``bottleneck_h`` (base) and ``bottleneck_h__exit_near`` (variant).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

from genevac.environment.geometry import LineSegment, Point, Rectangle, Wall, WallType
from genevac.environment.generation.composer import GeometryComposer
from genevac.environment.generation.config import ObstacleArrangement, ObstacleConfig
from genevac.environment.generation.factory import generate_layout
from genevac.environment.generation.obstacles import ObstacleGenerator
from genevac.environment.generation.validation import LayoutValidator
from genevac.environment.models import Building, Exit

EPS = 1e-6
EXIT_CLEARANCE = 0.4  # distance kept between a new exit opening and wall ends / other exits
MIN_EXIT_SEPARATION = 2.0  # minimum gap between the edges of two exits


FEATURES: Tuple[str, ...] = ("exit_near", "exit_far", "obstacles", "wide", "narrow")


@dataclass(frozen=True)
class BaseLayout:
    """A base layout: a procedural family plus overrides, and its per-feature settings."""

    name: str
    family: str
    description: str
    overrides: Mapping[str, Any]
    wide: Mapping[str, Any]
    narrow: Mapping[str, Any]
    extra_exit_width: float = 2.0
    obstacle_count: int = 3
    obstacle_size: Tuple[float, float] = (1.5, 1.5)
    obstacle_clearance: float = 0.9
    obstacle_areas: Optional[Tuple[str, ...]] = None


BASES: Tuple[BaseLayout, ...] = (
    BaseLayout(
        name="hall_empty",
        family="open_hall",
        description="Open hall with no pillars, two opposite exits (control case)",
        overrides={"pillar_rows": 0, "pillar_cols": 0},
        wide={"exit_width": 3.75},
        narrow={"exit_width": 1.7},
        extra_exit_width=2.5,
    ),
    BaseLayout(
        name="hall_pillars",
        family="open_hall",
        description="Open hall with a 2x3 pillar grid, two opposite exits",
        overrides={},
        wide={"exit_width": 3.75},
        narrow={"exit_width": 1.7},
        extra_exit_width=2.5,
        obstacle_count=2,
    ),
    BaseLayout(
        name="bottleneck_h",
        family="bottleneck",
        description="Two chambers joined by a 1.2 m door, single exit (horizontal)",
        overrides={},
        wide={"constriction_width": 1.8, "exit_width": 3.0},
        narrow={"constriction_width": 0.9, "exit_width": 1.4},
    ),
    BaseLayout(
        name="bottleneck_v",
        family="bottleneck",
        description="Two chambers joined by a 1.2 m door, single exit (vertical)",
        overrides={"orientation": "vertical"},
        wide={"constriction_width": 1.8, "exit_width": 3.0},
        narrow={"constriction_width": 0.9, "exit_width": 1.4},
    ),
    BaseLayout(
        name="bottleneck_multi",
        family="bottleneck",
        description="Two chambers joined by three parallel 1.2 m doors, single exit",
        overrides={
            "constriction_count": 3,
            "constriction_widths": (1.2, 1.2, 1.2),
            "constriction_offsets": (-5.0, 0.0, 5.0),
        },
        wide={"constriction_widths": (1.8, 1.8, 1.8), "exit_width": 3.0},
        narrow={"constriction_widths": (0.9, 0.9, 0.9), "exit_width": 1.4},
    ),
    BaseLayout(
        name="corridor_straight",
        family="corridor_network",
        description="Straight 40 m corridor with an exit at each end",
        overrides={"junction_type": "STRAIGHT"},
        wide={"spine_width": 4.0, "exit_width": 3.0},
        narrow={"exit_width": 1.2},
        obstacle_count=2,
        obstacle_size=(0.8, 0.8),
        obstacle_clearance=0.7,
    ),
    BaseLayout(
        name="corridor_t",
        family="corridor_network",
        description="Spine corridor with a south branch (T-junction), three exits",
        overrides={"junction_type": "T_JUNCTION"},
        wide={"spine_width": 4.0, "branch_width": 4.0, "exit_width": 3.0},
        narrow={"exit_width": 1.2},
        obstacle_count=2,
        obstacle_size=(0.8, 0.8),
        obstacle_clearance=0.7,
    ),
    BaseLayout(
        name="corridor_l",
        family="corridor_network",
        description="Spine corridor turning south (L-junction), two exits",
        overrides={"junction_type": "L_JUNCTION"},
        wide={"spine_width": 4.0, "branch_width": 4.0, "exit_width": 3.0},
        narrow={"exit_width": 1.2},
        obstacle_count=2,
        obstacle_size=(0.8, 0.8),
        obstacle_clearance=0.7,
    ),
    BaseLayout(
        name="rooms_4",
        family="multi_room",
        description="Four rooms flanking a central corridor, two end exits",
        overrides={},
        wide={"door_width": 2.2, "corridor_width": 4.0, "exit_width": 3.0},
        narrow={"door_width": 1.0, "exit_width": 1.4},
    ),
    BaseLayout(
        name="rooms_6_single",
        family="multi_room",
        description="Six rooms on one side of a long corridor, two end exits",
        overrides={"num_rooms": 6, "arrangement": "single_sided"},
        wide={"door_width": 2.2, "corridor_width": 4.0, "exit_width": 3.0},
        narrow={"door_width": 1.0, "exit_width": 1.4},
    ),
)


# --------------------------------------------------------------------------------------
# generic post-processing operations
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ExitCandidate:
    area_id: str
    boundary: str  # "left" | "right" | "top" | "bottom"
    center: float  # coordinate along the wall (x for top/bottom, y for left/right)
    wall_id: str
    line: float  # the fixed coordinate of the wall (y for top/bottom, x for left/right)


def _area_for_wall(building: Building, horizontal: bool, line: float, lo: float, hi: float):
    for a in building.walkable_areas:
        b = a.bounds
        if horizontal:
            if b.left - EPS <= lo and hi <= b.right + EPS:
                if math.isclose(b.top, line, abs_tol=1e-4):
                    return a, "top"
                if math.isclose(b.bottom, line, abs_tol=1e-4):
                    return a, "bottom"
        else:
            if b.top - EPS <= lo and hi <= b.bottom + EPS:
                if math.isclose(b.left, line, abs_tol=1e-4):
                    return a, "left"
                if math.isclose(b.right, line, abs_tol=1e-4):
                    return a, "right"
    return None, ""


def _exit_midpoint(ex: Exit) -> Tuple[float, float]:
    return (
        (ex.segment.start.x + ex.segment.end.x) / 2.0,
        (ex.segment.start.y + ex.segment.end.y) / 2.0,
    )


def exit_candidates(building: Building, width: float, step: float = 0.5) -> List[ExitCandidate]:
    """All positions where an exit of ``width`` fits into a solid exterior wall."""
    out: List[ExitCandidate] = []
    half = width / 2.0
    existing = [_exit_midpoint(e) for e in building.exits]
    ex_halves = [e.width / 2.0 for e in building.exits]
    for w in building.walls:
        if w.wall_type != WallType.EXTERIOR:
            continue
        horizontal = math.isclose(w.start.y, w.end.y, abs_tol=1e-6)
        vertical = math.isclose(w.start.x, w.end.x, abs_tol=1e-6)
        if not (horizontal or vertical):
            continue
        if horizontal:
            a, b, line = sorted((w.start.x, w.end.x)) + [w.start.y]
        else:
            a, b, line = sorted((w.start.y, w.end.y)) + [w.start.x]
        c = a + half + EXIT_CLEARANCE
        while c <= b - half - EXIT_CLEARANCE + 1e-9:
            lo, hi = c - half, c + half
            area, boundary = _area_for_wall(building, horizontal, line, lo, hi)
            if area is not None:
                ok = True
                for (mx, my), eh in zip(existing, ex_halves):
                    pos = mx if horizontal else my
                    other_line = my if horizontal else mx
                    if abs(other_line - line) < 1.0 and abs(pos - c) < half + eh + MIN_EXIT_SEPARATION:
                        ok = False
                        break
                if ok:
                    out.append(ExitCandidate(area.id, boundary, round(c, 4), w.id, line))
            c += step
    return out


def _candidate_xy(c: ExitCandidate) -> Tuple[float, float]:
    return (c.center, c.line) if c.boundary in ("top", "bottom") else (c.line, c.center)


def choose_near_exit(building: Building, width: float) -> ExitCandidate:
    """Closest valid position to the primary exit, on the same area (a nearby extra exit)."""
    ref = building.exits[0]
    rx, ry = _exit_midpoint(ref)
    allc = exit_candidates(building, width)
    cands = [c for c in allc if c.area_id == ref.connected_area_id] or allc
    if not cands:
        raise ValueError("no room for a nearby extra exit")
    # nearby but not adjacent: aim for ~ (ref half + new half + 4 m) from the reference exit
    target = ref.width / 2.0 + width / 2.0 + 4.0
    return min(cands, key=lambda c: abs(math.hypot(_candidate_xy(c)[0] - rx, _candidate_xy(c)[1] - ry) - target))


def choose_far_exit(building: Building, width: float) -> ExitCandidate:
    """Valid position that maximises the minimum distance to every existing exit."""
    cands = exit_candidates(building, width)
    if not cands:
        raise ValueError("no room for an extra exit")
    mids = [_exit_midpoint(e) for e in building.exits]

    def score(c: ExitCandidate) -> float:
        x, y = _candidate_xy(c)
        return min(math.hypot(x - mx, y - my) for mx, my in mids)

    return max(cands, key=lambda c: (round(score(c), 6), -c.center))


def add_exit(building: Building, cand: ExitCandidate, width: float, exit_id: str) -> Building:
    """Return a new Building with an extra exit cut into the exterior wall at ``cand``."""
    half = width / 2.0
    lo, hi = cand.center - half, cand.center + half
    horizontal = cand.boundary in ("top", "bottom")
    if horizontal:
        seg = LineSegment(Point(lo, cand.line), Point(hi, cand.line))
    else:
        seg = LineSegment(Point(cand.line, lo), Point(cand.line, hi))
    new_exit = Exit(
        id=exit_id,
        segment=seg,
        width=width,
        boundary=cand.boundary,
        connected_area_id=cand.area_id,
        is_open=True,
    )

    walls: List[Wall] = []
    for w in building.walls:
        if w.id != cand.wall_id:
            walls.append(w)
            continue
        if horizontal:
            a, b = sorted((w.start.x, w.end.x))
        else:
            a, b = sorted((w.start.y, w.end.y))
        for idx, (s, e) in enumerate(GeometryComposer.split_segment_by_intervals(a, b, [(lo, hi)])):
            if horizontal:
                p0, p1 = Point(s, w.start.y), Point(e, w.start.y)
            else:
                p0, p1 = Point(w.start.x, s), Point(w.start.x, e)
            walls.append(Wall(f"{w.id}_{exit_id}_{idx}", p0, p1, w.thickness, w.wall_type, w.alignment))

    return Building(
        id=building.id,
        width=building.width,
        height=building.height,
        walkable_areas=building.walkable_areas,
        walls=walls,
        obstacles=building.obstacles,
        exits=[*building.exits, new_exit],
        doorways=building.doorways,
        spawn_regions=building.spawn_regions,
        metadata=dict(building.metadata),
    )


def add_obstacles(
    building: Building,
    *,
    count: int,
    size: Tuple[float, float],
    min_clearance: float,
    seed: int,
    target_area_ids: Optional[Tuple[str, ...]] = None,
) -> Building:
    """Return a new Building with ``count`` extra obstacles placed by ``ObstacleGenerator``."""
    cfg = ObstacleConfig(
        arrangement=ObstacleArrangement.RANDOM,
        count=count,
        size=size,
        min_clearance=min_clearance,
        target_area_ids=target_area_ids,
        seed=seed,
    )
    placed = ObstacleGenerator.place_obstacles(
        walkable_areas=building.walkable_areas,
        doorways=building.doorways,
        exits=building.exits,
        spawn_regions=(),  # rooms are fully covered by spawn regions; spawning avoids obstacles
        config=cfg,
        seed=seed,
        id_prefix="obs_cat",
        existing_obstacles=building.obstacles,
    )
    if len(placed) < count:
        raise ValueError(f"could only place {len(placed)}/{count} obstacles")
    return Building(
        id=building.id,
        width=building.width,
        height=building.height,
        walkable_areas=building.walkable_areas,
        walls=building.walls,
        obstacles=[*building.obstacles, *placed],
        exits=building.exits,
        doorways=building.doorways,
        spawn_regions=building.spawn_regions,
        metadata=dict(building.metadata),
    )


# --------------------------------------------------------------------------------------
# catalog API
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CatalogEntry:
    name: str
    base: str
    feature: Optional[str]  # None for the plain base layout
    family: str
    description: str


_BASE_BY_NAME: Dict[str, BaseLayout] = {b.name: b for b in BASES}

_FEATURE_TEXT = {
    "exit_near": "one extra exit near the main exit",
    "exit_far": "one extra exit far from the existing exits",
    "obstacles": "extra interior obstacles",
    "wide": "wider exits and doors (~1.5x)",
    "narrow": "narrower exits and doors (~0.7x)",
}


def list_catalog() -> List[CatalogEntry]:
    entries: List[CatalogEntry] = []
    for b in BASES:
        entries.append(CatalogEntry(b.name, b.name, None, b.family, b.description))
        for f in FEATURES:
            entries.append(
                CatalogEntry(f"{b.name}__{f}", b.name, f, b.family, f"{b.description}; {_FEATURE_TEXT[f]}")
            )
    return entries


def is_catalog_name(name: str) -> bool:
    return any(e.name == name for e in list_catalog())


@dataclass
class CatalogBuild:
    entry: CatalogEntry
    building: Building
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.errors


def build_catalog_layout(name: str, seed: int = 42, validate: bool = True) -> CatalogBuild:
    """Generate (and validate) one catalog layout by name."""
    entry = next((e for e in list_catalog() if e.name == name), None)
    if entry is None:
        raise KeyError(f"unknown catalog layout {name!r}; see list_catalog()")
    base = _BASE_BY_NAME[entry.base]
    overrides: Dict[str, Any] = dict(base.overrides)
    if entry.feature == "wide":
        overrides.update(base.wide)
    elif entry.feature == "narrow":
        overrides.update(base.narrow)

    outcome = generate_layout(base.family, overrides=overrides, seed=seed, building_id=name, validate=False)
    if outcome.result is None or not outcome.result.success or outcome.result.building is None:
        return CatalogBuild(entry, building=None, errors=list(outcome.errors) or ["generation failed"])  # type: ignore[arg-type]
    building = outcome.result.building

    try:
        if entry.feature == "exit_near":
            c = choose_near_exit(building, base.extra_exit_width)
            building = add_exit(building, c, base.extra_exit_width, "exit_extra_near")
        elif entry.feature == "exit_far":
            c = choose_far_exit(building, base.extra_exit_width)
            building = add_exit(building, c, base.extra_exit_width, "exit_extra_far")
        elif entry.feature == "obstacles":
            building = add_obstacles(
                building,
                count=base.obstacle_count,
                size=base.obstacle_size,
                min_clearance=base.obstacle_clearance,
                seed=seed,
                target_area_ids=base.obstacle_areas,
            )
    except Exception as exc:  # noqa: BLE001 - report as a build error
        return CatalogBuild(entry, building=None, errors=[f"{type(exc).__name__}: {exc}"])  # type: ignore[arg-type]

    building.metadata.update(
        {
            "catalog_name": name,
            "catalog_base": entry.base,
            "catalog_feature": entry.feature,
            "layout_family": base.family,
            "exit_count": len(building.exits),
            "obstacle_count": len(building.obstacles),
        }
    )
    errors: List[str] = []
    warnings: List[str] = []
    if validate:
        report = LayoutValidator().validate_layout(building)
        errors = list(report.errors)
        warnings = list(report.warnings)
    return CatalogBuild(entry, building=building, errors=errors, warnings=warnings)


__all__ = [
    "BASES",
    "FEATURES",
    "BaseLayout",
    "CatalogEntry",
    "CatalogBuild",
    "list_catalog",
    "is_catalog_name",
    "build_catalog_layout",
    "add_exit",
    "add_obstacles",
    "exit_candidates",
    "choose_near_exit",
    "choose_far_exit",
]
