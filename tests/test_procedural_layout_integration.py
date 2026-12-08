"""Comprehensive tests for Pavan procedural layout integration into Harsha's simulation.

Covers:
1. All four procedural layout generators (OpenHall, Bottleneck, CorridorNetwork, MultiRoom).
2. Automated exact geometry equivalence between Pavan's ``origin/pavan`` reference
   implementation and Harsha's integrated implementation (canonical & Part 1-adapted).
3. Simulation integration (pedestrian spawning, spawn regions, exit recognition,
   wall/obstacle clearance, multi-step advancement, population/seed independence).
4. CLI argument parsing, conflict handling, and JSON config overrides.
5. Graphical LayoutSelectorScreen (headless Pygame render & interaction for all 5 choices).
6. Safe runtime layout switching, state reset, and run metadata reproducibility.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Dict

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame
import pytest

from genevac.environment.generation import (
    BottleneckConfig,
    CorridorNetworkConfig,
    LayoutFamily,
    LayoutValidator,
    MultiRoomConfig,
    ObstacleArrangement,
    ObstacleConfig,
    OpenHallConfig,
    create_layout_config,
    generate_layout,
    is_pavan_default_config,
    parse_cli_layout_params,
)
from genevac.environment.serialization import building_to_dict
from genevac.prediction.mid import EvacuationMIDConfig, EvacuationMIDPredictor
from genevac.visualization.integrated_app import (
    IntegratedSimulationApp,
    OperatingMode,
    PAVAN,
    PROJECT_ROOT,
    build_cli_parser,
    resolve_cli_app_kwargs,
)
from genevac.visualization.layout_selector import (
    CHOICE_ORDER,
    JSON_MAP_CHOICE,
    LayoutSelectorScreen,
)


@pytest.fixture(scope="module")
def fast_mid_predictor() -> EvacuationMIDPredictor:
    """Lightweight predictor injected into IntegratedSimulationApp to keep tests fast."""
    cfg = EvacuationMIDConfig(horizon=6, k_samples=3, diffusion_steps=4, hidden_dim=32)
    return EvacuationMIDPredictor(config=cfg)


def _strip_volatile_fields(building_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Strip wall-clock timestamps from serialized Building dicts for exact geometry comparison."""
    cleaned = json.loads(json.dumps(building_dict))
    meta = cleaned.get("metadata")
    if isinstance(meta, dict):
        meta.pop("generated_at", None)
    return cleaned


def _generate_pavan_reference_dicts(seed: int = 42) -> Dict[str, Dict[str, Any]]:
    """Run Pavan's original generators directly from ``origin/pavan`` in an isolated subprocess."""
    with tempfile.TemporaryDirectory(prefix="pavan_ref_equiv_") as tmpdir:
        tmp_src = Path(tmpdir) / "src"
        # Extract Pavan's exact environment + simulation files from origin/pavan
        pavan_files = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", "origin/pavan", "src/genevac/environment", "src/genevac/simulation", "src/genevac/pedestrian"],
            cwd=PROJECT_ROOT,
            text=True,
        ).splitlines()
        for rel in pavan_files:
            if not rel.endswith(".py"):
                continue
            data = subprocess.check_output(["git", "show", f"origin/pavan:{rel}"], cwd=PROJECT_ROOT)
            dst = Path(tmpdir) / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
        # Ensure top-level package init exists
        init_py = tmp_src / "genevac" / "__init__.py"
        init_py.parent.mkdir(parents=True, exist_ok=True)
        if not init_py.exists():
            init_py.write_text("", encoding="utf-8")

        runner = f"""
import json, sys
sys.path.insert(0, {str(tmp_src)!r})
from genevac.environment.generation import (
    OpenHallGenerator, OpenHallConfig,
    BottleneckGenerator, BottleneckConfig,
    CorridorNetworkGenerator, CorridorNetworkConfig,
    MultiRoomGenerator, MultiRoomConfig,
)
from genevac.environment.serialization import building_to_dict

out = {{}}
cases = [
    ("open_hall", OpenHallGenerator(), OpenHallConfig(building_id="open_hall_seed{seed}", seed={seed})),
    ("bottleneck", BottleneckGenerator(), BottleneckConfig(building_id="bottleneck_seed{seed}", seed={seed})),
    ("corridor_network", CorridorNetworkGenerator(), CorridorNetworkConfig(building_id="corridor_network_seed{seed}", seed={seed})),
    ("multi_room", MultiRoomGenerator(), MultiRoomConfig(building_id="multi_room_seed{seed}", seed={seed})),
]
for key, gen, cfg in cases:
    res = gen.generate(cfg)
    assert res.success and res.building is not None, res.errors
    out[key] = building_to_dict(res.building)
print(json.dumps(out))
"""
        raw = subprocess.check_output([sys.executable, "-c", runner], text=True)
        return json.loads(raw)


# =============================================================================
# 1. Exact Pavan Reference vs. Harsha Integrated Geometry Equivalence
# =============================================================================


def test_exact_pavan_reference_geometry_equivalence_all_four_families() -> None:
    """All four integrated generators must match Pavan's origin/pavan geometry byte-for-byte."""
    ref_dicts = _generate_pavan_reference_dicts(seed=42)

    for family in LayoutFamily:
        outcome = generate_layout(family, seed=42, validate=True, raise_on_error=True)
        assert outcome.is_valid and outcome.building is not None
        assert outcome.config is not None
        assert is_pavan_default_config(family, outcome.config) is True

        harsha_dict = _strip_volatile_fields(building_to_dict(outcome.building))
        pavan_dict = _strip_volatile_fields(ref_dicts[family.value])

        # Exact structural equality on every geometric collection
        assert harsha_dict["width"] == pavan_dict["width"]
        assert harsha_dict["height"] == pavan_dict["height"]
        assert harsha_dict["walkable_areas"] == pavan_dict["walkable_areas"]
        assert harsha_dict["walls"] == pavan_dict["walls"]
        assert harsha_dict["doorways"] == pavan_dict["doorways"]
        assert harsha_dict["exits"] == pavan_dict["exits"]
        assert harsha_dict["obstacles"] == pavan_dict["obstacles"]
        assert harsha_dict["spawn_regions"] == pavan_dict["spawn_regions"]
        assert harsha_dict == pavan_dict

        # Also verify Part 1 simulation adapter introduces zero geometric distortion
        adapted = IntegratedSimulationApp._to_pavan_building(outcome.building)
        adapted_dict = PAVAN["building_to_dict"](adapted)
        assert adapted_dict["width"] == pavan_dict["width"]
        assert adapted_dict["height"] == pavan_dict["height"]
        assert adapted_dict["walkable_areas"] == pavan_dict["walkable_areas"]
        assert adapted_dict["walls"] == pavan_dict["walls"]
        assert adapted_dict["doorways"] == pavan_dict["doorways"]
        assert adapted_dict["exits"] == pavan_dict["exits"]
        assert adapted_dict["obstacles"] == pavan_dict["obstacles"]


# =============================================================================
# 2. Generator Unit Tests (Determinism, Variation, Customization, Validation)
# =============================================================================


@pytest.mark.parametrize("family", list(LayoutFamily))
def test_generator_determinism_identical_seeds(family: LayoutFamily) -> None:
    o1 = generate_layout(family, seed=123, validate=True, raise_on_error=True)
    o2 = generate_layout(family, seed=123, validate=True, raise_on_error=True)
    assert o1.building is not None and o2.building is not None
    assert _strip_volatile_fields(building_to_dict(o1.building)) == _strip_volatile_fields(
        building_to_dict(o2.building)
    )


def test_open_hall_seed_variation_and_customization() -> None:
    o1 = generate_layout(LayoutFamily.OPEN_HALL, overrides={"pillar_jitter": 0.8}, seed=11, validate=True, raise_on_error=True)
    o2 = generate_layout(LayoutFamily.OPEN_HALL, overrides={"pillar_jitter": 0.8}, seed=99, validate=True, raise_on_error=True)
    assert o1.building is not None and o2.building is not None
    assert o1.config is not None
    assert is_pavan_default_config(LayoutFamily.OPEN_HALL, o1.config) is False
    coords1 = [(round(o.bounds.x, 4), round(o.bounds.y, 4)) for o in o1.building.obstacles]
    coords2 = [(round(o.bounds.x, 4), round(o.bounds.y, 4)) for o in o2.building.obstacles]
    assert coords1 != coords2


def test_bottleneck_vertical_multi_chamber_and_obstacles() -> None:
    outcome = generate_layout(
        LayoutFamily.BOTTLENECK,
        overrides={
            "num_chambers": 3,
            "orientation": "vertical",
            "constriction_width": 1.6,
            "obstacle_config": {"arrangement": "grid", "count": 2, "size": [1.2, 1.2], "min_clearance": 0.8},
        },
        seed=42,
        validate=True,
        raise_on_error=True,
    )
    assert outcome.is_valid and outcome.building is not None
    assert len(outcome.building.walkable_areas) == 3
    assert len(outcome.building.doorways) == 2
    assert len(outcome.building.obstacles) >= 2


@pytest.mark.parametrize("jtype", ["STRAIGHT", "T_JUNCTION", "L_JUNCTION"])
def test_corridor_network_all_junction_types(jtype: str) -> None:
    outcome = generate_layout(
        LayoutFamily.CORRIDOR_NETWORK,
        overrides={"junction_type": jtype, "branch_side": "north"},
        seed=42,
        validate=True,
        raise_on_error=True,
    )
    assert outcome.is_valid and outcome.building is not None
    if jtype == "STRAIGHT":
        assert len(outcome.building.walkable_areas) == 1
        assert len(outcome.building.exits) == 2
    else:
        assert len(outcome.building.walkable_areas) == 2
        assert len(outcome.building.doorways) == 1


def test_multi_room_single_sided_and_spawn_regions() -> None:
    outcome = generate_layout(
        LayoutFamily.MULTI_ROOM,
        overrides={"num_rooms": 3, "arrangement": "single_sided", "create_spawn_regions": True},
        seed=42,
        validate=True,
        raise_on_error=True,
    )
    assert outcome.is_valid and outcome.building is not None
    assert len(outcome.building.walkable_areas) == 4  # 3 rooms + 1 corridor
    assert len(outcome.building.spawn_regions) == 3


@pytest.mark.parametrize(
    "family,bad_overrides",
    [
        (LayoutFamily.OPEN_HALL, {"width": -10.0}),
        (LayoutFamily.OPEN_HALL, {"exit_width": 0.3}),
        (LayoutFamily.BOTTLENECK, {"constriction_width": 0.4}),
        (LayoutFamily.BOTTLENECK, {"num_chambers": 1}),
        (LayoutFamily.CORRIDOR_NETWORK, {"junction_type": "INVALID_TYPE"}),
        (LayoutFamily.CORRIDOR_NETWORK, {"spine_length": 4.0}),
        (LayoutFamily.MULTI_ROOM, {"arrangement": "flanking", "num_rooms": 3}),
        (LayoutFamily.MULTI_ROOM, {"unknown_param": 123}),
    ],
)
def test_invalid_configurations_are_rejected(family: LayoutFamily, bad_overrides: Dict[str, Any]) -> None:
    outcome = generate_layout(family, overrides=bad_overrides, seed=42, validate=True, raise_on_error=False)
    assert outcome.is_valid is False
    assert outcome.building is None
    assert len(outcome.errors) > 0


# =============================================================================
# 3. Simulation Integration Tests (All Four Families)
# =============================================================================


@pytest.mark.parametrize("family", list(LayoutFamily))
def test_simulation_integration_all_four_families(
    family: LayoutFamily, fast_mid_predictor: EvacuationMIDPredictor
) -> None:
    app = IntegratedSimulationApp(
        layout_family=family,
        population_count=10,
        seed=77,
        geometry_seed=42,
        mid_predictor=fast_mid_predictor,
    )
    assert app.layout_source == "procedural"
    assert app.layout_family == family
    assert app.engine is not None
    assert len(list(app.engine.registry)) == 10
    assert len(app.building.exits) >= 1

    # Verify every spawned pedestrian is valid and inside spawn regions when defined
    spawn_regions = list(app.canonical_building.spawn_regions)
    for ped in app.engine.registry:
        assert math.isfinite(ped.position.x) and math.isfinite(ped.position.y)
        target_ex = app.building.get_exit(ped.target_exit_id)
        assert target_ex is not None
        assert PAVAN["is_position_in_walkable_space"](ped.position, ped.radius, app.building, target_exit=target_ex)
        if spawn_regions:
            assert any(
                sr.bounds.left - 1e-6 <= ped.position.x <= sr.bounds.right + 1e-6
                and sr.bounds.top - 1e-6 <= ped.position.y <= sr.bounds.bottom + 1e-6
                for sr in spawn_regions
            )

    # Advance simulation for 25 physics steps and verify valid coordinates & no crashes
    for _ in range(25):
        app.engine.step()
    assert app.engine.clock.step_count == 25
    for ped in app.engine.registry:
        assert math.isfinite(ped.position.x) and math.isfinite(ped.position.y)

    # Verify strict JSON run metadata
    meta = app.get_run_metadata()
    serialized = json.dumps(meta, allow_nan=False)
    assert serialized
    assert meta["layout_source"] == "procedural"
    assert meta["layout_family"] == family.value
    assert meta["is_pavan_default_config"] is True
    assert meta["geometry_seed"] == 42
    assert meta["simulation_seed"] == 77
    assert meta["requested_population"] == 10
    assert meta["actual_initial_population"] == 10
    assert meta["building_id"] == app.building.id
    assert meta["validation_result"]["is_valid"] is True


def test_population_and_sim_seed_independent_of_geometry(fast_mid_predictor: EvacuationMIDPredictor) -> None:
    app_a = IntegratedSimulationApp(
        layout_family=LayoutFamily.OPEN_HALL,
        population_count=6,
        seed=101,
        geometry_seed=42,
        mid_predictor=fast_mid_predictor,
    )
    app_b = IntegratedSimulationApp(
        layout_family=LayoutFamily.OPEN_HALL,
        population_count=14,
        seed=202,
        geometry_seed=42,
        mid_predictor=fast_mid_predictor,
    )
    assert _strip_volatile_fields(building_to_dict(app_a.canonical_building)) == _strip_volatile_fields(
        building_to_dict(app_b.canonical_building)
    )
    assert len(list(app_a.engine.registry)) == 6
    assert len(list(app_b.engine.registry)) == 14


# =============================================================================
# 4. Safe Layout Switching, Reset & Existing JSON Map Compatibility
# =============================================================================


def test_safe_layout_switching_resets_all_state_and_preserves_json_maps(
    fast_mid_predictor: EvacuationMIDPredictor,
) -> None:
    app = IntegratedSimulationApp(population_count=8, seed=42, mid_predictor=fast_mid_predictor)
    assert app.layout_source == "json_map"
    orig_building = app.building
    for _ in range(10):
        app.engine.step()
    assert app.engine.clock.step_count == 10

    # Switch through all 4 procedural layouts cleanly
    prev_engine = app.engine
    for fam in LayoutFamily:
        ok, errs = app.switch_layout(
            layout_family=fam,
            geometry_seed=42,
            population_count=9,
            simulation_seed=55,
            update_population=True,
        )
        assert ok is True, errs
        assert app.layout_source == "procedural"
        assert app.layout_family == fam
        assert app.engine is not prev_engine
        assert app.engine.clock.step_count == 0
        assert len(list(app.engine.registry)) == 9
        assert app._cached_mid_key is None
        assert len(app._mid_cache_map) == 0
        prev_engine = app.engine

    # Failed layout switch must NOT corrupt the currently active simulation
    active_bldg_before = app.building
    active_engine_before = app.engine
    ok_bad, errs_bad = app.switch_layout(
        layout_family=LayoutFamily.MULTI_ROOM,
        layout_overrides={"arrangement": "flanking", "num_rooms": 3},
    )
    assert ok_bad is False
    assert len(errs_bad) > 0
    assert app.building is active_bldg_before
    assert app.engine is active_engine_before

    # Switch back to existing JSON map
    default_map = PROJECT_ROOT / "pavan-part1-reference" / "maps" / "building_main.json"
    ok_json, errs_json = app.switch_layout(map_path=default_map, population_count=8, update_population=True)
    assert ok_json is True, errs_json
    assert app.layout_source == "json_map"
    assert app.building.id == orig_building.id
    assert app.engine.clock.step_count == 0


# =============================================================================
# 5. CLI & Graphical Layout Selector Tests
# =============================================================================


def test_cli_layout_options_and_conflict_detection(tmp_path: Path) -> None:
    parser = build_cli_parser()

    # Valid procedural layout with inline params
    args = parser.parse_args([
        "--layout", "multi_room",
        "--layout-param", "num_rooms=6",
        "--layout-param", "arrangement=flanking",
        "--geometry-seed", "99",
        "--population", "12",
        "--seed", "7",
        "--mode", "prediction",
    ])
    kw = resolve_cli_app_kwargs(args)
    assert kw["layout_family"] == "multi_room"
    assert kw["layout_overrides"] == {"num_rooms": 6, "arrangement": "flanking"}
    assert kw["geometry_seed"] == 99
    assert kw["population_count"] == 12
    assert kw["seed"] == 7

    # Valid JSON config file override
    cfg_file = tmp_path / "hall.json"
    cfg_file.write_text(json.dumps({"width": 50.0, "pillar_rows": 3}), encoding="utf-8")
    args_cfg = parser.parse_args(["--layout", "open_hall", "--layout-config", str(cfg_file)])
    kw_cfg = resolve_cli_app_kwargs(args_cfg)
    assert kw_cfg["layout_overrides"]["width"] == 50.0
    assert kw_cfg["layout_overrides"]["pillar_rows"] == 3

    # Conflicting --layout and --map must raise ValueError (not silently ignore!)
    args_conflict = parser.parse_args(["--layout", "open_hall", "--map", "some_map.json"])
    with pytest.raises(ValueError, match="Conflicting CLI arguments"):
        resolve_cli_app_kwargs(args_conflict)

    # --layout-param without --layout must raise ValueError
    args_orphan = parser.parse_args(["--layout-param", "width=30"])
    with pytest.raises(ValueError, match="require --layout"):
        resolve_cli_app_kwargs(args_orphan)


def test_graphical_layout_selector_preview_and_selection_headless() -> None:
    if not pygame.get_init():
        pygame.init()
    surface = pygame.Surface((1440, 860))
    selector = LayoutSelectorScreen(
        project_root=PROJECT_ROOT,
        pavan_bridge=PAVAN,
        initial_choice=LayoutFamily.OPEN_HALL.value,
        initial_population=12,
        initial_sim_seed=7,
        initial_geo_seed=42,
    )

    for choice in CHOICE_ORDER:
        selector.select_choice(choice)
        assert selector.preview_is_valid is True, selector.preview_errors
        assert selector.preview_canonical_building is not None
        assert selector.preview_pavan_building is not None
        selector.render(surface)
        req = selector.build_selection_request()
        assert req.population_count == 12
        assert req.simulation_seed == 7
        if choice == JSON_MAP_CHOICE:
            assert req.source == "json_map"
            assert req.map_path is not None
        else:
            assert req.source == "procedural"
            assert req.layout_family == LayoutFamily(choice)

    # Verify parameter customization marks layout as customized, and reset restores Pavan exact default
    selector.select_choice(LayoutFamily.BOTTLENECK.value)
    assert selector.preview_is_pavan_default is True
    selector.set_param("num_chambers", 3)
    assert selector.preview_is_valid is True
    assert selector.preview_is_pavan_default is False
    selector.reset_to_defaults()
    assert selector.preview_is_pavan_default is True
