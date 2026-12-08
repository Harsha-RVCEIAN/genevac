"""Crowd spatial metrics, separation, and local density."""

from __future__ import annotations

import math
from typing import Sequence, Tuple


def _validate_positions(positions: Sequence[Tuple[float, float]]) -> list[Tuple[float, float]]:
    validated: list[Tuple[float, float]] = []
    for idx, pt in enumerate(positions):
        if len(pt) != 2:
            raise ValueError(f"Position at index {idx} must be a 2-tuple (x, y), got {pt!r}")
        x, y = float(pt[0]), float(pt[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"Non-finite position coordinates at index {idx}: {pt!r}")
        validated.append((x, y))
    return validated


def calculate_minimum_separation(
    positions: Sequence[Tuple[float, float]],
) -> float:
    """Compute the minimum Euclidean separation between any pair of agents.

    Args:
        positions: Sequence of finite (x, y) agent positions in meters at a given timestamp.

    Returns:
        Minimum distance in meters, or float('inf') if fewer than 2 agents exist.

    Raises:
        ValueError: If any coordinate is non-finite or not a 2-tuple.
    """
    pts = _validate_positions(positions)
    if len(pts) < 2:
        return float("inf")

    min_dist = float("inf")
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        for j in range(i + 1, n):
            x2, y2 = pts[j]
            d = math.hypot(x1 - x2, y1 - y2)
            if d < min_dist:
                min_dist = d
    return min_dist


def calculate_area_density(
    agent_positions: Sequence[Tuple[float, float]],
    bounds: Tuple[float, float, float, float],
) -> float:
    """Compute crowd density inside a closed rectangular region in agents / m^2.

    Region semantics: closed rectangle ``[min_x, max_x] x [min_y, max_y]`` (inclusive
    of all four boundary edges). Callers partitioning adjacent cells should account for
    shared boundary inclusion to avoid double-counting agents on shared edges.

    Args:
        agent_positions: Sequence of finite (x, y) coordinates in meters.
        bounds: Finite (min_x, min_y, max_x, max_y) in meters with max_x > min_x and max_y > min_y.

    Returns:
        Density in agents / m^2.

    Raises:
        ValueError: If bounds are non-finite/degenerate or any agent coordinate is non-finite.
    """
    if len(bounds) != 4:
        raise ValueError(f"bounds must be a 4-tuple (min_x, min_y, max_x, max_y), got {bounds!r}")
    min_x, min_y, max_x, max_y = (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))
    if not all(math.isfinite(v) for v in (min_x, min_y, max_x, max_y)):
        raise ValueError(f"Area bounds must be finite numbers, got {bounds!r}")
    width = max_x - min_x
    height = max_y - min_y
    if width <= 0.0 or height <= 0.0:
        raise ValueError(f"Area bounds must have positive dimensions: width={width}, height={height}")

    pts = _validate_positions(agent_positions)
    area = width * height
    count = 0
    for x, y in pts:
        if min_x <= x <= max_x and min_y <= y <= max_y:
            count += 1
    return count / area

