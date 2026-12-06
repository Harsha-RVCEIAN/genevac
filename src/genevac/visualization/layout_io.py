"""Phase 7 Save & Load Custom Layouts using canonical Building JSON serialization.

Reuses `genevac.environment.serialization` (`schema_version: "1.0"`) so saved
layouts remain compatible with `load_building()`, while also preserving
optional Phase 4 `StagedGroup`s and `auto_walls_enabled` without transient UI state.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Optional, Union

from genevac.environment.geometry import Point
from genevac.environment.models import Building
from genevac.environment.serialization import (
    SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSIONS,
    building_from_dict,
    building_to_dict,
    doorway_from_dict,
    doorway_to_dict,
    exit_from_dict,
    exit_to_dict,
    obstacle_from_dict,
    obstacle_to_dict,
    point_from_dict,
    point_to_dict,
    spawn_region_from_dict,
    spawn_region_to_dict,
    walkable_area_from_dict,
    walkable_area_to_dict,
    wall_from_dict,
    wall_to_dict,
)
from genevac.visualization.composition import CompositionGroup, StagedGroup, validate_staged_group


def _staged_group_to_dict(sg: StagedGroup) -> dict[str, Any]:
    g = sg.group
    return {
        "group_id": sg.group_id,
        "name": g.name,
        "width": g.width,
        "height": g.height,
        "top_left": point_to_dict(sg.top_left),
        "status": sg.status,
        "source_kind": g.source_kind,
        "is_structural_group": g.is_structural_group,
        "walkable_areas": [walkable_area_to_dict(a) for a in g.walkable_areas],
        "walls": [wall_to_dict(w) for w in g.walls],
        "obstacles": [obstacle_to_dict(o) for o in g.obstacles],
        "exits": [exit_to_dict(e) for e in g.exits],
        "doorways": [doorway_to_dict(d) for d in g.doorways],
        "spawn_regions": [spawn_region_to_dict(s) for s in g.spawn_regions],
        "metadata": copy.deepcopy(g.metadata),
    }


def _staged_group_from_dict(data: Any) -> StagedGroup:
    if not isinstance(data, dict):
        raise TypeError(f"Expected dict for staged group, got {type(data).__name__}")
    for req in ("group_id", "name", "width", "height", "top_left"):
        if req not in data:
            raise ValueError(f"Staged group missing required field '{req}'")
    group_id = str(data["group_id"])
    top_left = point_from_dict(data["top_left"], context=f"staged_group '{group_id}'.top_left")
    comp = CompositionGroup(
        name=str(data["name"]),
        width=float(data["width"]),
        height=float(data["height"]),
        walkable_areas=[walkable_area_from_dict(a) for a in data.get("walkable_areas", [])],
        walls=[wall_from_dict(w) for w in data.get("walls", [])],
        obstacles=[obstacle_from_dict(o) for o in data.get("obstacles", [])],
        exits=[exit_from_dict(e) for e in data.get("exits", [])],
        doorways=[doorway_from_dict(d) for d in data.get("doorways", [])],
        spawn_regions=[spawn_region_from_dict(s) for s in data.get("spawn_regions", [])],
        metadata=dict(data.get("metadata", {})),
        source_kind=str(data.get("source_kind", "layout")),
        is_structural_group=bool(data.get("is_structural_group", True)),
    )
    return StagedGroup(
        group_id=group_id,
        group=comp,
        top_left=top_left,
        original_group=copy.deepcopy(comp),
        status=str(data.get("status", "Pending Connection")),
    )


def save_editor_layout(
    building: Building,
    staged_groups: list[StagedGroup],
    path: Union[str, Path],
    auto_walls_enabled: bool = True,
) -> Path:
    """Serialize `building` and optional `staged_groups` to a versioned JSON file."""
    if not isinstance(building, Building):
        raise TypeError(f"Expected Building instance, got {type(building).__name__}")

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = building_to_dict(building)
    payload["schema_version"] = SCHEMA_VERSION
    payload["editor_settings"] = {"auto_walls_enabled": bool(auto_walls_enabled)}
    if staged_groups:
        payload["staged_groups"] = [_staged_group_to_dict(sg) for sg in staged_groups]

    with open(p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return p


def load_editor_layout(
    path: Union[str, Path],
    validate_fn=None,
) -> tuple[Building, list[StagedGroup], bool]:
    """Load, reconstruct, and validate a Building and optional staged groups from JSON."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Layout file not found: {p}")

    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise TypeError("Root JSON payload must be an object")
    if "schema_version" not in data:
        raise ValueError("Missing required field 'schema_version'")
    schema_ver = str(data["schema_version"])
    if schema_ver not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(f"Unsupported schema_version {schema_ver!r}; supported: {sorted(SUPPORTED_SCHEMA_VERSIONS)}")

    # Reconstruct and validate canonical Building (runs Building.validate())
    building = building_from_dict(data)
    if validate_fn is not None:
        err = validate_fn(building)
        if err is not None:
            raise ValueError(err)

    editor_cfg = data.get("editor_settings", {})
    auto_walls_enabled = bool(editor_cfg.get("auto_walls_enabled", True)) if isinstance(editor_cfg, dict) else True

    raw_staged = data.get("staged_groups", [])
    if not isinstance(raw_staged, list):
        raise TypeError("Field 'staged_groups' must be a list")

    staged_groups: list[StagedGroup] = []
    seen_ids = (
        {a.id for a in building.walkable_areas}
        | {w.id for w in building.walls}
        | {o.id for o in building.obstacles}
        | {e.id for e in building.exits}
        | {d.id for d in building.doorways}
        | {s.id for s in building.spawn_regions}
    )
    for item in raw_staged:
        sg = _staged_group_from_dict(item)
        sg_ids = (
            {a.id for a in sg.group.walkable_areas}
            | {w.id for w in sg.group.walls}
            | {o.id for o in sg.group.obstacles}
            | {e.id for e in sg.group.exits}
            | {d.id for d in sg.group.doorways}
            | {s.id for s in sg.group.spawn_regions}
        )
        overlap_ids = seen_ids & sg_ids
        if overlap_ids:
            raise ValueError(f"Duplicate component IDs in staged group '{sg.group_id}': {sorted(overlap_ids)}")
        seen_ids.update(sg_ids)
        if validate_fn is not None:
            st_err = validate_staged_group(building, staged_groups, sg, validate_fn)
            if st_err is not None:
                raise ValueError(f"Staged group '{sg.group_id}' invalid: {st_err}")
        staged_groups.append(sg)

    return (building, staged_groups, auto_walls_enabled)
