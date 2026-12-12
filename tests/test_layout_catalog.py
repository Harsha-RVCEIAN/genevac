"""Tests for the 60-layout catalog (10 base layouts x 5 feature settings + the bases)."""
from __future__ import annotations

import pytest

from genevac.environment.generation.catalog import (
    BASES,
    FEATURES,
    build_catalog_layout,
    list_catalog,
)

NAMES = [e.name for e in list_catalog()]


def test_catalog_size_and_names_unique():
    assert len(BASES) == 10
    assert len(FEATURES) == 5
    assert len(NAMES) == 60 == len(set(NAMES))


@pytest.mark.parametrize("name", NAMES)
def test_every_layout_is_valid(name):
    r = build_catalog_layout(name)
    assert r.is_valid, r.errors
    assert r.building is not None
    assert r.building.metadata["catalog_name"] == name


def _count(name, attr):
    return len(getattr(build_catalog_layout(name).building, attr))


@pytest.mark.parametrize("base", [b.name for b in BASES])
def test_features_change_what_they_claim(base):
    n_exits = _count(base, "exits")
    n_obs = _count(base, "obstacles")
    assert _count(f"{base}__exit_near", "exits") == n_exits + 1
    assert _count(f"{base}__exit_far", "exits") == n_exits + 1
    assert _count(f"{base}__obstacles", "obstacles") > n_obs
    b = build_catalog_layout(base).building
    w = build_catalog_layout(f"{base}__wide").building
    nw = build_catalog_layout(f"{base}__narrow").building
    assert min(e.width for e in w.exits) > min(e.width for e in b.exits) - 1e-9
    assert max(e.width for e in nw.exits) < max(e.width for e in b.exits) + 1e-9
    assert sum(e.width for e in w.exits) > sum(e.width for e in nw.exits)


def test_near_exit_is_closer_than_far_exit():
    import math

    def dist(name, new_id):
        b = build_catalog_layout(name).building
        ref = b.exits[0]
        new = next(e for e in b.exits if e.id == new_id)
        mid = lambda e: ((e.segment.start.x + e.segment.end.x) / 2, (e.segment.start.y + e.segment.end.y) / 2)
        (ax, ay), (bx, by) = mid(ref), mid(new)
        return math.hypot(ax - bx, ay - by)

    assert dist("bottleneck_h__exit_near", "exit_extra_near") < dist("bottleneck_h__exit_far", "exit_extra_far")


def test_generation_is_deterministic():
    a = build_catalog_layout("hall_pillars__obstacles", seed=7).building
    b = build_catalog_layout("hall_pillars__obstacles", seed=7).building
    assert [(o.id, o.bounds) for o in a.obstacles] == [(o.id, o.bounds) for o in b.obstacles]


def test_unknown_name_raises():
    with pytest.raises(KeyError):
        build_catalog_layout("nope")


def test_extra_exit_is_usable_in_simulation():
    from genevac.prediction.sfm import spawn_sfm_population
    from genevac.simulation.engine import SimulationEngine
    from genevac.simulation.movement import generate_deterministic_route

    b = build_catalog_layout("bottleneck_h__exit_near").building
    peds = spawn_sfm_population(b, 12, seed=1)
    for p in peds:
        p.waypoints = list(generate_deterministic_route(b, p.position, p.current_area_id, p.target_exit_id, radius=p.radius))
    eng = SimulationEngine(b, peds, dt=0.1, crowd_recovery=True)
    for _ in range(1500):
        eng.step()
        if all(p.status.name != "ACTIVE" for p in eng.registry):
            break
    assert sum(p.status.name == "EVACUATED" for p in eng.registry) == 12
