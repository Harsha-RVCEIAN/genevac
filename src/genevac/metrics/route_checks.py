"""Deterministic route and path validation checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple


class PathCheckStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class PathCheckResult:
    check_id: str
    status: PathCheckStatus
    reason: str
    details: Dict[str, Any] = field(default_factory=dict)
    is_static: bool = True


@dataclass(frozen=True)
class PathValidationSummary:
    path_length: float
    total_checks: int
    passed_checks: int
    failed_checks: int
    unknown_checks: int
    is_valid: bool
    results: Tuple[PathCheckResult, ...]


def calculate_geometric_path_length(path: Sequence[Tuple[float, float]]) -> float:
    """Compute total Euclidean path length L = sum ||q_{i+1} - q_i|| in meters."""
    if not path:
        return 0.0
    for idx, pt in enumerate(path):
        if len(pt) != 2 or not (math.isfinite(float(pt[0])) and math.isfinite(float(pt[1]))):
            raise ValueError(f"Non-finite or malformed coordinate at index {idx}: {pt!r}")
    if len(path) < 2:
        return 0.0
    total_l = 0.0
    for i in range(len(path) - 1):
        x1, y1 = float(path[i][0]), float(path[i][1])
        x2, y2 = float(path[i + 1][0]), float(path[i + 1][1])
        total_l += math.hypot(x2 - x1, y2 - y1)
    return total_l


def _line_segments_intersect(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    p4: Tuple[float, float],
) -> bool:
    """Check if 2D line segment p1-p2 strictly intersects segment p3-p4."""
    def ccw(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
        return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])

    d1 = ccw(p1, p2, p3)
    d2 = ccw(p1, p2, p4)
    d3 = ccw(p3, p4, p1)
    d4 = ccw(p3, p4, p2)

    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and \
           ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0))


def _point_in_aabb(pt: Tuple[float, float], box: Tuple[float, float, float, float], eps: float = 1e-9) -> bool:
    """Return True if point lies inside or on the boundary of axis-aligned box (x1, y1, x2, y2)."""
    x, y = pt
    ox1, oy1, ox2, oy2 = box
    return (ox1 - eps <= x <= ox2 + eps) and (oy1 - eps <= y <= oy2 + eps)


def _segment_intersects_aabb(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    box: Tuple[float, float, float, float],
) -> bool:
    """Exact Liang-Barsky continuous segment vs closed AABB intersection test.

    Catches interior segments, edge crossings, collinear boundary segments, and corner contacts.
    """
    min_x, min_y, max_x, max_y = box
    x1, y1 = p1
    x2, y2 = p2
    dx = x2 - x1
    dy = y2 - y1
    t0, t1 = 0.0, 1.0
    for p_val, q_val in (
        (-dx, x1 - min_x),
        (dx, max_x - x1),
        (-dy, y1 - min_y),
        (dy, max_y - y1),
    ):
        if abs(p_val) < 1e-12:
            if q_val < -1e-12:
                return False
        else:
            r = q_val / p_val
            if p_val < 0.0:
                if r > t1 + 1e-12:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0 - 1e-12:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1 + 1e-12


def _point_to_segment_distance(
    p: Tuple[float, float],
    a: Tuple[float, float],
    b: Tuple[float, float],
) -> float:
    vx, vy = b[0] - a[0], b[1] - a[1]
    l2 = vx * vx + vy * vy
    if l2 < 1e-12:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    t = max(0.0, min(1.0, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / l2))
    return math.hypot(p[0] - (a[0] + t * vx), p[1] - (a[1] + t * vy))


def _segment_to_aabb_distance(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    box: Tuple[float, float, float, float],
) -> float:
    """Exact continuous minimum Euclidean distance from segment p1-p2 to closed AABB."""
    if _segment_intersects_aabb(p1, p2, box):
        return 0.0
    ox1, oy1, ox2, oy2 = box
    corners = ((ox1, oy1), (ox2, oy1), (ox2, oy2), (ox1, oy2))
    edges = (
        (corners[0], corners[1]),
        (corners[1], corners[2]),
        (corners[2], corners[3]),
        (corners[3], corners[0]),
    )
    min_d = float("inf")
    for e1, e2 in edges:
        d = min(
            _point_to_segment_distance(p1, e1, e2),
            _point_to_segment_distance(p2, e1, e2),
            _point_to_segment_distance(e1, p1, p2),
            _point_to_segment_distance(e2, p1, p2),
        )
        if d < min_d:
            min_d = d
    return min_d


def _validate_box(box: Tuple[float, float, float, float], label: str) -> Tuple[float, float, float, float]:
    if len(box) != 4:
        raise ValueError(f"{label} must be a 4-tuple (min_x, min_y, max_x, max_y), got {box!r}")
    x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        raise ValueError(f"{label} contains non-finite values: {box!r}")
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"{label} must have positive width and height, got {box!r}")
    return (x1, y1, x2, y2)


def validate_evacuation_path(
    path: Sequence[Tuple[float, float]],
    world_bounds: Optional[Tuple[float, float, float, float]] = None,
    obstacles: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    target_exit: Optional[Tuple[float, float]] = None,
    exit_tolerance: float = 1.5,
    max_step_distance: float = 5.0,
    min_static_clearance: float = 0.3,
) -> PathValidationSummary:
    """Run 13 deterministic geometric, topological, and clearance checks on a route."""
    norm_bounds = _validate_box(world_bounds, "world_bounds") if world_bounds is not None else None
    norm_obstacles: Tuple[Tuple[float, float, float, float], ...] = tuple(
        _validate_box(obs, f"obstacles[{idx}]") for idx, obs in enumerate(obstacles or ())
    )

    checks: List[PathCheckResult] = []

    # RC01: Non-Empty Path
    if len(path) < 2:
        checks.append(PathCheckResult(
            check_id="RC01_NON_EMPTY",
            status=PathCheckStatus.FAIL,
            reason=f"Path has fewer than 2 points (got {len(path)}).",
            details={"point_count": len(path)},
        ))
        return PathValidationSummary(
            path_length=0.0,
            total_checks=1,
            passed_checks=0,
            failed_checks=1,
            unknown_checks=0,
            is_valid=False,
            results=tuple(checks),
        )
    checks.append(PathCheckResult("RC01_NON_EMPTY", PathCheckStatus.PASS, "Path contains >= 2 points."))

    # RC02: Finite Coordinates
    has_non_finite = False
    for idx, pt in enumerate(path):
        if len(pt) != 2 or not (math.isfinite(float(pt[0])) and math.isfinite(float(pt[1]))):
            has_non_finite = True
            checks.append(PathCheckResult(
                check_id="RC02_FINITE_COORDS",
                status=PathCheckStatus.FAIL,
                reason=f"Non-finite coordinates at index {idx}: {pt}",
                details={"index": idx, "point": pt},
            ))
            break
    if not has_non_finite:
        checks.append(PathCheckResult("RC02_FINITE_COORDS", PathCheckStatus.PASS, "All coordinates finite."))
    else:
        # Dependent geometric checks cannot be evaluated validly on non-finite coordinates
        for cid in (
            "RC03_WORLD_BOUNDS",
            "RC04_NO_CONSECUTIVE_DUPLICATES",
            "RC05_STEP_DISTANCE_LIMIT",
            "RC06_START_VALIDITY",
            "RC07_DESTINATION_VALIDITY",
            "RC08_OBSTACLE_INTERSECTION",
            "RC09_WALKABLE_SPACE",
            "RC10_ROUTE_LENGTH",
            "RC11_SELF_INTERSECTION",
            "RC12_STATIC_CLEARANCE",
        ):
            checks.append(
                PathCheckResult(cid, PathCheckStatus.UNKNOWN, "Skipped due to non-finite path coordinates.")
            )
        checks.append(
            PathCheckResult(
                "RC13_DYNAMIC_HAZARD_CLEARANCE",
                PathCheckStatus.UNKNOWN,
                "Dynamic hazard layer not provided.",
                is_static=False,
            )
        )
        failed = sum(1 for c in checks if c.status == PathCheckStatus.FAIL)
        passed = sum(1 for c in checks if c.status == PathCheckStatus.PASS)
        unknown = sum(1 for c in checks if c.status == PathCheckStatus.UNKNOWN)
        return PathValidationSummary(
            path_length=float("nan"),
            total_checks=len(checks),
            passed_checks=passed,
            failed_checks=failed,
            unknown_checks=unknown,
            is_valid=False,
            results=tuple(checks),
        )

    pts: Tuple[Tuple[float, float], ...] = tuple((float(p[0]), float(p[1])) for p in path)

    # RC03: World Bounds
    if norm_bounds is not None:
        min_x, min_y, max_x, max_y = norm_bounds
        out_of_bounds = []
        for idx, (x, y) in enumerate(pts):
            if not (min_x <= x <= max_x and min_y <= y <= max_y):
                out_of_bounds.append((idx, (x, y)))
        if out_of_bounds:
            checks.append(PathCheckResult(
                check_id="RC03_WORLD_BOUNDS",
                status=PathCheckStatus.FAIL,
                reason=f"{len(out_of_bounds)} points fall outside world bounds.",
                details={"out_of_bounds_points": out_of_bounds[:5]},
            ))
        else:
            checks.append(PathCheckResult("RC03_WORLD_BOUNDS", PathCheckStatus.PASS, "Inside world bounds."))
    else:
        checks.append(PathCheckResult("RC03_WORLD_BOUNDS", PathCheckStatus.UNKNOWN, "World bounds not supplied."))

    # RC04: No Consecutive Duplicates
    dup_segments = []
    for i in range(len(pts) - 1):
        if math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) < 1e-6:
            dup_segments.append(i)
    if dup_segments:
        checks.append(PathCheckResult(
            check_id="RC04_NO_CONSECUTIVE_DUPLICATES",
            status=PathCheckStatus.FAIL,
            reason=f"Zero-length consecutive duplicate segments at indices: {dup_segments}",
            details={"segment_indices": dup_segments},
        ))
    else:
        checks.append(PathCheckResult("RC04_NO_CONSECUTIVE_DUPLICATES", PathCheckStatus.PASS, "No duplicate points."))

    # RC05: Step Distance Limit
    large_steps = []
    for i in range(len(pts) - 1):
        step_len = math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        if step_len > max_step_distance:
            large_steps.append((i, step_len))
    if large_steps:
        checks.append(PathCheckResult(
            check_id="RC05_STEP_DISTANCE_LIMIT",
            status=PathCheckStatus.FAIL,
            reason=f"Step length exceeds limit {max_step_distance}m.",
            details={"large_steps": large_steps},
        ))
    else:
        checks.append(PathCheckResult("RC05_STEP_DISTANCE_LIMIT", PathCheckStatus.PASS, "Step lengths within limits."))

    # RC06: Start Point Validity (must lie within world_bounds and outside obstacles when supplied)
    start_pt = pts[0]
    start_fail_reasons: List[str] = []
    if norm_bounds is not None and not _point_in_aabb(start_pt, norm_bounds, eps=0.0):
        start_fail_reasons.append("Start point falls outside world bounds.")
    for obs_idx, box in enumerate(norm_obstacles):
        if _point_in_aabb(start_pt, box):
            start_fail_reasons.append(f"Start point lies inside obstacle {obs_idx}.")
            break
    if start_fail_reasons:
        checks.append(PathCheckResult(
            "RC06_START_VALIDITY",
            PathCheckStatus.FAIL,
            " ".join(start_fail_reasons),
            details={"start": start_pt},
        ))
    else:
        checks.append(PathCheckResult("RC06_START_VALIDITY", PathCheckStatus.PASS, "Start point valid.", details={"start": start_pt}))

    # RC07: Destination Validity
    if target_exit is not None:
        final_pt = pts[-1]
        dist_to_exit = math.hypot(final_pt[0] - float(target_exit[0]), final_pt[1] - float(target_exit[1]))
        if dist_to_exit <= exit_tolerance:
            checks.append(PathCheckResult(
                "RC07_DESTINATION_VALIDITY",
                PathCheckStatus.PASS,
                f"Destination within exit tolerance ({dist_to_exit:.3f}m <= {exit_tolerance}m).",
                details={"dist_to_exit": dist_to_exit},
            ))
        else:
            checks.append(PathCheckResult(
                "RC07_DESTINATION_VALIDITY",
                PathCheckStatus.FAIL,
                f"Path terminates {dist_to_exit:.3f}m away from target exit (tolerance: {exit_tolerance}m).",
                details={"dist_to_exit": dist_to_exit},
            ))
    else:
        checks.append(PathCheckResult("RC07_DESTINATION_VALIDITY", PathCheckStatus.UNKNOWN, "Target exit not provided."))

    # RC08: Static Obstacle Intersection (continuous Liang-Barsky segment-vs-AABB)
    if norm_obstacles:
        intersected = False
        for obs_idx, box in enumerate(norm_obstacles):
            for i in range(len(pts) - 1):
                if _segment_intersects_aabb(pts[i], pts[i + 1], box):
                    checks.append(PathCheckResult(
                        "RC08_OBSTACLE_INTERSECTION",
                        PathCheckStatus.FAIL,
                        f"Path segment {i} intersects obstacle {obs_idx}.",
                        details={"segment": i, "obstacle_idx": obs_idx},
                    ))
                    intersected = True
                    break
            if intersected:
                break
        if not intersected:
            checks.append(PathCheckResult("RC08_OBSTACLE_INTERSECTION", PathCheckStatus.PASS, "No obstacle intersections."))
    else:
        checks.append(PathCheckResult("RC08_OBSTACLE_INTERSECTION", PathCheckStatus.UNKNOWN, "No obstacles provided."))

    # RC09: Walkable Space Containment (never fabricates PASS without geometry)
    if norm_bounds is None and not norm_obstacles:
        checks.append(PathCheckResult("RC09_WALKABLE_SPACE", PathCheckStatus.UNKNOWN, "No world bounds or obstacles provided to verify walkable space."))
    else:
        unwalkable_indices: List[int] = []
        for idx, pt in enumerate(pts):
            if norm_bounds is not None and not _point_in_aabb(pt, norm_bounds, eps=0.0):
                unwalkable_indices.append(idx)
                continue
            if any(_point_in_aabb(pt, box) for box in norm_obstacles):
                unwalkable_indices.append(idx)
        if unwalkable_indices:
            checks.append(PathCheckResult(
                "RC09_WALKABLE_SPACE",
                PathCheckStatus.FAIL,
                f"{len(unwalkable_indices)} waypoint(s) lie outside walkable space.",
                details={"unwalkable_indices": unwalkable_indices[:10]},
            ))
        else:
            checks.append(PathCheckResult("RC09_WALKABLE_SPACE", PathCheckStatus.PASS, "All waypoints in walkable space."))

    # RC10: Route Length and Detour Ratio
    path_len = calculate_geometric_path_length(pts)
    euclid_dist = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
    detour = path_len / euclid_dist if euclid_dist > 1e-6 else 1.0
    checks.append(PathCheckResult(
        "RC10_ROUTE_LENGTH",
        PathCheckStatus.PASS,
        f"Length: {path_len:.3f}m, detour ratio: {detour:.2f}",
        details={"length_m": path_len, "detour_ratio": detour},
    ))

    # RC11: Loop and Self-Intersection Check
    self_intersecting = False
    for i in range(len(pts) - 2):
        for j in range(i + 2, len(pts) - 1):
            if _line_segments_intersect(pts[i], pts[i + 1], pts[j], pts[j + 1]):
                self_intersecting = True
                checks.append(PathCheckResult(
                    "RC11_SELF_INTERSECTION",
                    PathCheckStatus.FAIL,
                    f"Path self-intersects between segments {i} and {j}.",
                    details={"segments": (i, j)},
                ))
                break
        if self_intersecting:
            break
    if not self_intersecting:
        checks.append(PathCheckResult("RC11_SELF_INTERSECTION", PathCheckStatus.PASS, "Path does not self-intersect."))

    # RC12: Static Clearance (exact minimum continuous segment-to-obstacle distance)
    if norm_obstacles:
        min_obs_clearance = float("inf")
        closest_pair: Tuple[int, int] = (-1, -1)
        for obs_idx, box in enumerate(norm_obstacles):
            for seg_idx in range(len(pts) - 1):
                d = _segment_to_aabb_distance(pts[seg_idx], pts[seg_idx + 1], box)
                if d < min_obs_clearance:
                    min_obs_clearance = d
                    closest_pair = (seg_idx, obs_idx)
        if min_obs_clearance < min_static_clearance - 1e-9:
            checks.append(PathCheckResult(
                "RC12_STATIC_CLEARANCE",
                PathCheckStatus.FAIL,
                f"Minimum static clearance {min_obs_clearance:.3f}m is below threshold {min_static_clearance}m.",
                details={
                    "min_clearance_m": min_obs_clearance,
                    "required_clearance_m": min_static_clearance,
                    "segment": closest_pair[0],
                    "obstacle_idx": closest_pair[1],
                },
            ))
        else:
            checks.append(PathCheckResult(
                "RC12_STATIC_CLEARANCE",
                PathCheckStatus.PASS,
                f"Minimum static clearance {min_obs_clearance:.3f}m >= {min_static_clearance}m.",
                details={"min_clearance_m": min_obs_clearance, "required_clearance_m": min_static_clearance},
            ))
    else:
        checks.append(PathCheckResult(
            "RC12_STATIC_CLEARANCE",
            PathCheckStatus.UNKNOWN,
            "No obstacles provided to evaluate static clearance.",
        ))

    # RC13: Dynamic Hazard Clearance
    checks.append(PathCheckResult("RC13_DYNAMIC_HAZARD_CLEARANCE", PathCheckStatus.UNKNOWN, "Dynamic hazard layer not provided.", is_static=False))

    failed = sum(1 for c in checks if c.status == PathCheckStatus.FAIL)
    passed = sum(1 for c in checks if c.status == PathCheckStatus.PASS)
    unknown = sum(1 for c in checks if c.status == PathCheckStatus.UNKNOWN)

    return PathValidationSummary(
        path_length=path_len,
        total_checks=len(checks),
        passed_checks=passed,
        failed_checks=failed,
        unknown_checks=unknown,
        is_valid=(failed == 0),
        results=tuple(checks),
    )

