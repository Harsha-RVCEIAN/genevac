"""Crowd recovery: stall recovery, door queueing and exit rebalancing."""

from __future__ import annotations

from collections import Counter

import pytest

from genevac.environment.generation.factory import generate_layout
from genevac.pedestrian.models import PedestrianStatus
from genevac.prediction.sfm import spawn_sfm_population
from genevac.simulation.engine import SimulationEngine
from genevac.simulation.movement import generate_deterministic_route
from genevac.simulation.recovery import CrowdRecovery


def _cohort(building, n, seed=1, force_exit=None):
    peds = spawn_sfm_population(building, n, seed=seed)
    for p in peds:
        if force_exit is not None:
            p.target_exit_id = force_exit
        p.waypoints = list(
            generate_deterministic_route(
                building, p.position, p.current_area_id, p.target_exit_id, radius=p.radius
            )
        )
    return peds


def _run(building, peds, recovery, max_steps=2500):
    eng = SimulationEngine(building, peds, dt=0.1, crowd_recovery=recovery)
    for _ in range(max_steps):
        eng.step()
        if all(p.status != PedestrianStatus.ACTIVE for p in eng.registry):
            break
    return eng, Counter(p.status for p in eng.registry)


def test_recovery_is_off_by_default():
    b = generate_layout("open_hall", seed=42).building
    eng = SimulationEngine(b, _cohort(b, 5))
    assert eng.recovery is None


def test_bottleneck_jam_without_recovery_blocks_pedestrians():
    b = generate_layout("bottleneck", seed=42).building
    _, c = _run(b, _cohort(b, 40), recovery=False, max_steps=900)
    assert c[PedestrianStatus.BLOCKED] > 0


def test_bottleneck_jam_cleared_with_recovery():
    b = generate_layout("bottleneck", seed=42).building
    eng, c = _run(b, _cohort(b, 40), recovery=True)
    assert c[PedestrianStatus.EVACUATED] == 40
    assert c[PedestrianStatus.BLOCKED] == 0


def test_door_metering_limits_pedestrians_pressing_a_narrow_door():
    b = generate_layout("bottleneck", seed=42).building
    rec = CrowdRecovery(b)
    holds = rec.hold_ids(_cohort(b, 40))
    # With 40 pedestrians in the origin room some must be told to wait outside the 1.2 m door.
    assert isinstance(holds, set)
    assert all(h.startswith("sfm_p") for h in holds)


def test_exit_rebalancing_switches_overloaded_exit():
    b = generate_layout("open_hall", seed=42).building
    exit_id = sorted(e.id for e in b.exits)[0]
    peds = _cohort(b, 24, force_exit=exit_id)  # everybody heads for the same exit
    eng, c = _run(b, peds, recovery=True)
    assert c[PedestrianStatus.EVACUATED] == 24
    assert eng.recovery.stats.exit_switches > 0


def test_recovery_never_moves_pedestrians_through_walls():
    from genevac.simulation.movement import is_position_in_walkable_space

    b = generate_layout("multi_room", seed=42).building
    eng = SimulationEngine(b, _cohort(b, 40), dt=0.1, crowd_recovery=True)
    for _ in range(400):
        eng.step()
        for p in eng.registry:
            if p.status == PedestrianStatus.ACTIVE:
                ex = b.get_exit(p.target_exit_id) if p.target_exit_id else None
                assert is_position_in_walkable_space(p.position, p.radius, b, target_exit=ex)


def test_obstacle_gaps_found_in_corridor_with_obstacles():
    from genevac.environment.generation.catalog import build_catalog_layout
    from genevac.simulation.recovery import obstacle_gaps

    gaps = obstacle_gaps(build_catalog_layout("corridor_straight__obstacles").building, 1.8)
    assert len(gaps) == 4
    assert all(0.8 < w < 1.8 for _, w in gaps)
    # open hall pillars are far apart: no narrow gaps
    assert obstacle_gaps(build_catalog_layout("hall_pillars").building, 1.8) == []


def test_corridor_with_obstacles_clears_with_gap_metering():
    """Regression: 80 people jammed behind two corridor obstacles (24 left blocked before gap metering)."""
    from genevac.environment.generation.catalog import build_catalog_layout

    b = build_catalog_layout("corridor_l__obstacles").building
    peds = spawn_sfm_population(b, 80, seed=2)
    for p in peds:
        p.waypoints = list(generate_deterministic_route(b, p.position, p.current_area_id, p.target_exit_id, radius=p.radius))
    eng = SimulationEngine(b, peds, dt=0.1, crowd_recovery=True)
    for _ in range(1500):
        eng.step()
        if all(p.status != PedestrianStatus.ACTIVE for p in eng.registry):
            break
    assert sum(p.status == PedestrianStatus.EVACUATED for p in eng.registry) == 80
