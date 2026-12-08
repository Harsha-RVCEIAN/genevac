"""Evacuation performance and exit dynamics metrics."""

from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Sequence, Tuple


def calculate_clearance_time(step_count: int, dt: float) -> float:
    """Compute total clearance / evacuation time in seconds.

    Args:
        step_count: Number of simulation steps executed until clearance.
        dt: Authoritative simulation timestep in seconds.

    Returns:
        Clearance time in seconds.
    """
    if isinstance(step_count, bool) or not isinstance(step_count, int) or step_count < 0:
        raise ValueError(f"step_count must be a non-negative int, got {step_count!r}")
    if isinstance(dt, bool) or not isinstance(dt, (int, float)) or float(dt) <= 0.0 or not math.isfinite(float(dt)):
        raise ValueError(f"dt must be positive finite float, got {dt!r}")
    return step_count * float(dt)


def calculate_agent_evacuation_times(
    exit_events: Sequence[Tuple[str, float]],
    *,
    spawn_times: Optional[Mapping[str, float]] = None,
) -> Dict[str, float]:
    """Compute per-agent evacuation timestamp or duration from authoritative exit events.

    Args:
        exit_events: Sequence of (agent_id, exit_timestamp) in seconds. When an agent
            appears multiple times, the earliest valid exit timestamp is retained
            deterministically regardless of input ordering.
        spawn_times: Optional mapping of agent_id -> spawn_timestamp (seconds).
            When omitted (default), returns absolute exit timestamps (seconds since t=0).
            When provided, returns true per-agent evacuation duration
            ``exit_timestamp - spawn_timestamp`` (seconds).

    Returns:
        Mapping of agent_id -> evacuation timestamp or duration in seconds.
    """
    evac_times: Dict[str, float] = {}
    for aid, ts in exit_events:
        if not aid or not str(aid).strip():
            continue
        if isinstance(ts, bool) or not isinstance(ts, (int, float)):
            raise ValueError(f"Invalid timestamp {ts!r} for agent '{aid}'")
        ts_f = float(ts)
        if not math.isfinite(ts_f) or ts_f < 0.0:
            raise ValueError(f"Invalid timestamp {ts!r} for agent '{aid}'")
        # Record earliest exit event deterministically regardless of input order
        if aid not in evac_times or ts_f < evac_times[aid]:
            evac_times[aid] = ts_f

    if spawn_times is None:
        return evac_times

    durations: Dict[str, float] = {}
    for aid, exit_ts in evac_times.items():
        if aid not in spawn_times:
            raise ValueError(f"Missing spawn_time for evacuated agent '{aid}'")
        raw_spawn = spawn_times[aid]
        if isinstance(raw_spawn, bool) or not isinstance(raw_spawn, (int, float)):
            raise ValueError(f"Invalid spawn_time {raw_spawn!r} for agent '{aid}'")
        spawn_ts = float(raw_spawn)
        if not math.isfinite(spawn_ts) or spawn_ts < 0.0:
            raise ValueError(f"Invalid spawn_time {raw_spawn!r} for agent '{aid}'")
        if exit_ts < spawn_ts:
            raise ValueError(
                f"Exit timestamp ({exit_ts}s) precedes spawn timestamp ({spawn_ts}s) for agent '{aid}'"
            )
        durations[aid] = exit_ts - spawn_ts
    return durations


def calculate_exit_throughput(
    exit_counts: int,
    time_window: float,
) -> float:
    """Compute throughput at an exit in pedestrians per second.

    Args:
        exit_counts: Number of agents crossing the exit during the window.
        time_window: Window duration in seconds.

    Returns:
        Throughput in agents/second.
    """
    if isinstance(exit_counts, bool) or not isinstance(exit_counts, int) or exit_counts < 0:
        raise ValueError(f"exit_counts must be a non-negative int, got {exit_counts!r}")
    if isinstance(time_window, bool) or not isinstance(time_window, (int, float)) or float(time_window) <= 0.0 or not math.isfinite(float(time_window)):
        raise ValueError(f"time_window must be positive finite number, got {time_window!r}")
    return exit_counts / float(time_window)


def calculate_evacuation_rate_series(
    evacuated_counts_by_step: Sequence[int],
    total_population: int,
) -> list[float]:
    """Compute monotonic cumulative evacuation proportion series in [0.0, 1.0].

    Args:
        evacuated_counts_by_step: Non-decreasing cumulative count of evacuated agents at each step.
        total_population: Total agent population count (must be > 0).

    Returns:
        List of proportions [0.0, 1.0] for each step.
    """
    if isinstance(total_population, bool) or not isinstance(total_population, int) or total_population <= 0:
        raise ValueError(f"total_population must be a positive int, got {total_population!r}")
    series: list[float] = []
    prev_count = 0
    for idx, count in enumerate(evacuated_counts_by_step):
        if isinstance(count, bool) or not isinstance(count, int):
            raise ValueError(f"Evacuated count at index {idx} must be an int, got {count!r}")
        if count < 0:
            raise ValueError(f"Evacuated count cannot be negative, got {count}")
        if count > total_population:
            raise ValueError(
                f"Evacuated count ({count}) at index {idx} exceeds total_population ({total_population})"
            )
        if idx > 0 and count < prev_count:
            raise ValueError(
                f"Cumulative evacuated count decreased from {prev_count} to {count} at index {idx}"
            )
        prev_count = count
        series.append(count / total_population)
    return series

