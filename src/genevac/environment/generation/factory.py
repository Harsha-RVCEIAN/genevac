"""Unified factory and configuration facade for GenEvac-Sentinel procedural layout generators.

Provides a single, deterministic entry point for selecting, configuring,
generating, validating, and serializing all four procedural building-layout
families integrated from Pavan's generation subsystem:
- ``open_hall``        (OpenHallGenerator / OpenHallConfig)
- ``bottleneck``       (BottleneckGenerator / BottleneckConfig)
- ``corridor_network`` (CorridorNetworkGenerator / CorridorNetworkConfig)
- ``multi_room``       (MultiRoomGenerator / MultiRoomConfig)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, is_dataclass
from enum import Enum
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Type, Union

from genevac.environment.generation.base import (
    BaseLayoutGenerator,
    GenerationMetadata,
    GenerationResult,
)
from genevac.environment.generation.config import (
    BaseLayoutConfig,
    BottleneckConfig,
    CorridorNetworkConfig,
    ExitSpec,
    MultiRoomConfig,
    ObstacleArrangement,
    ObstacleConfig,
    OpenHallConfig,
)
from genevac.environment.generation.families import (
    BottleneckGenerator,
    CorridorNetworkGenerator,
    MultiRoomGenerator,
    OpenHallGenerator,
)
from genevac.environment.generation.validation import (
    LayoutValidationReport,
    LayoutValidator,
)
from genevac.environment.models import Building


class LayoutFamily(str, Enum):
    """Canonical identifiers for all supported procedural layout families."""

    OPEN_HALL = "open_hall"
    BOTTLENECK = "bottleneck"
    CORRIDOR_NETWORK = "corridor_network"
    MULTI_ROOM = "multi_room"

    @property
    def display_name(self) -> str:
        """Human-readable label for UI and reports."""
        return {
            LayoutFamily.OPEN_HALL: "Open Hall",
            LayoutFamily.BOTTLENECK: "Bottleneck",
            LayoutFamily.CORRIDOR_NETWORK: "Corridor Network",
            LayoutFamily.MULTI_ROOM: "Multi-Room",
        }[self]


_FAMILY_ALIASES: Dict[str, LayoutFamily] = {
    "open_hall": LayoutFamily.OPEN_HALL,
    "openhall": LayoutFamily.OPEN_HALL,
    "open-hall": LayoutFamily.OPEN_HALL,
    "bottleneck": LayoutFamily.BOTTLENECK,
    "bottleneck_constriction": LayoutFamily.BOTTLENECK,
    "bottleneckconstriction": LayoutFamily.BOTTLENECK,
    "corridor_network": LayoutFamily.CORRIDOR_NETWORK,
    "corridornetwork": LayoutFamily.CORRIDOR_NETWORK,
    "corridor-network": LayoutFamily.CORRIDOR_NETWORK,
    "corridor": LayoutFamily.CORRIDOR_NETWORK,
    "multi_room": LayoutFamily.MULTI_ROOM,
    "multiroom": LayoutFamily.MULTI_ROOM,
    "multi-room": LayoutFamily.MULTI_ROOM,
}

_GENERATOR_REGISTRY: Dict[LayoutFamily, Type[BaseLayoutGenerator[Any]]] = {
    LayoutFamily.OPEN_HALL: OpenHallGenerator,
    LayoutFamily.BOTTLENECK: BottleneckGenerator,
    LayoutFamily.CORRIDOR_NETWORK: CorridorNetworkGenerator,
    LayoutFamily.MULTI_ROOM: MultiRoomGenerator,
}

_CONFIG_REGISTRY: Dict[LayoutFamily, Type[BaseLayoutConfig]] = {
    LayoutFamily.OPEN_HALL: OpenHallConfig,
    LayoutFamily.BOTTLENECK: BottleneckConfig,
    LayoutFamily.CORRIDOR_NETWORK: CorridorNetworkConfig,
    LayoutFamily.MULTI_ROOM: MultiRoomConfig,
}


def parse_layout_family(value: Union[str, LayoutFamily]) -> LayoutFamily:
    """Resolve a layout family name or alias to its canonical :class:`LayoutFamily`."""
    if isinstance(value, LayoutFamily):
        return value
    if not isinstance(value, str):
        raise ValueError(f"Layout family must be a string or LayoutFamily, got {type(value).__name__}")
    key = value.strip().lower().replace(" ", "_")
    if key in _FAMILY_ALIASES:
        return _FAMILY_ALIASES[key]
    supported = ", ".join(f.value for f in LayoutFamily)
    raise ValueError(f"Unknown layout family {value!r}. Supported families: {supported}")


def get_layout_generator(family: Union[str, LayoutFamily]) -> BaseLayoutGenerator[Any]:
    """Instantiate the generator for *family*."""
    fam = parse_layout_family(family)
    return _GENERATOR_REGISTRY[fam]()


def get_layout_config_class(family: Union[str, LayoutFamily]) -> Type[BaseLayoutConfig]:
    """Return the typed configuration dataclass for *family*."""
    fam = parse_layout_family(family)
    return _CONFIG_REGISTRY[fam]


def _coerce_obstacle_config(raw: Any) -> Optional[ObstacleConfig]:
    if raw is None or isinstance(raw, ObstacleConfig):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError(f"obstacle_config must be a dict or ObstacleConfig, got {type(raw).__name__}")
    data = dict(raw)
    if "arrangement" in data and not isinstance(data["arrangement"], ObstacleArrangement):
        data["arrangement"] = ObstacleArrangement(str(data["arrangement"]).lower())
    if "size" in data and isinstance(data["size"], (list, tuple)):
        if len(data["size"]) != 2:
            raise ValueError(f"obstacle_config.size must have 2 elements, got {data['size']!r}")
        data["size"] = (float(data["size"][0]), float(data["size"][1]))
    if "target_area_ids" in data and data["target_area_ids"] is not None:
        data["target_area_ids"] = tuple(str(v) for v in data["target_area_ids"])
    if "count" in data:
        data["count"] = int(data["count"])
    if "min_clearance" in data:
        data["min_clearance"] = float(data["min_clearance"])
    if "jitter" in data:
        data["jitter"] = float(data["jitter"])
    if "seed" in data and data["seed"] is not None:
        data["seed"] = int(data["seed"])
    valid_keys = {f.name for f in fields(ObstacleConfig)}
    unknown = sorted(set(data.keys()) - valid_keys)
    if unknown:
        raise ValueError(f"Unknown obstacle_config parameters: {unknown}")
    return ObstacleConfig(**data)


def _coerce_exit_specs(raw: Any) -> Optional[Tuple[ExitSpec, ...]]:
    if raw is None:
        return None
    if isinstance(raw, tuple) and all(isinstance(x, ExitSpec) for x in raw):
        return raw
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ValueError(f"exit_specs must be a sequence of ExitSpec or dicts, got {type(raw).__name__}")
    specs: List[ExitSpec] = []
    valid_keys = {f.name for f in fields(ExitSpec)}
    for item in raw:
        if isinstance(item, ExitSpec):
            specs.append(item)
        elif isinstance(item, Mapping):
            d = dict(item)
            unknown = sorted(set(d.keys()) - valid_keys)
            if unknown:
                raise ValueError(f"Unknown ExitSpec parameters: {unknown}")
            specs.append(ExitSpec(**d))
        else:
            raise ValueError(f"Each entry in exit_specs must be ExitSpec or dict, got {type(item).__name__}")
    return tuple(specs)


def _coerce_family_kwargs(config_cls: Type[BaseLayoutConfig], raw: Mapping[str, Any]) -> Dict[str, Any]:
    valid_fields = {f.name for f in fields(config_cls)}
    unknown = sorted(set(raw.keys()) - valid_fields)
    if unknown:
        raise ValueError(
            f"Unknown configuration parameters for {config_cls.__name__}: {unknown}. "
            f"Allowed keys: {sorted(valid_fields)}"
        )

    coerced: Dict[str, Any] = dict(raw)
    if "obstacle_config" in coerced:
        coerced["obstacle_config"] = _coerce_obstacle_config(coerced["obstacle_config"])
    if "exit_specs" in coerced:
        coerced["exit_specs"] = _coerce_exit_specs(coerced["exit_specs"])
    if "pillar_size" in coerced and isinstance(coerced["pillar_size"], (list, tuple)):
        if len(coerced["pillar_size"]) != 2:
            raise ValueError(f"pillar_size must have 2 elements, got {coerced['pillar_size']!r}")
        coerced["pillar_size"] = (float(coerced["pillar_size"][0]), float(coerced["pillar_size"][1]))
    if "exit_boundaries" in coerced and isinstance(coerced["exit_boundaries"], (list, tuple)):
        coerced["exit_boundaries"] = tuple(str(b) for b in coerced["exit_boundaries"])
    if "constriction_widths" in coerced and coerced["constriction_widths"] is not None:
        coerced["constriction_widths"] = tuple(float(v) for v in coerced["constriction_widths"])
    if "constriction_offsets" in coerced and coerced["constriction_offsets"] is not None:
        coerced["constriction_offsets"] = tuple(float(v) for v in coerced["constriction_offsets"])
    if "exit_offsets" in coerced and isinstance(coerced["exit_offsets"], Mapping):
        coerced["exit_offsets"] = {str(k): float(v) for k, v in coerced["exit_offsets"].items()}
    if "junction_type" in coerced and isinstance(coerced["junction_type"], str):
        coerced["junction_type"] = coerced["junction_type"].strip().upper()
    if "arrangement" in coerced and isinstance(coerced["arrangement"], str):
        coerced["arrangement"] = coerced["arrangement"].strip().lower()
    if "orientation" in coerced and isinstance(coerced["orientation"], str):
        coerced["orientation"] = coerced["orientation"].strip().lower()
    if "branch_side" in coerced and isinstance(coerced["branch_side"], str):
        coerced["branch_side"] = coerced["branch_side"].strip().lower()
    return coerced


def create_layout_config(
    family: Union[str, LayoutFamily],
    overrides: Optional[Mapping[str, Any]] = None,
    *,
    seed: Optional[int] = 42,
    building_id: Optional[str] = None,
) -> BaseLayoutConfig:
    """Create a strongly-typed configuration dataclass for *family* with optional overrides."""
    fam = parse_layout_family(family)
    config_cls = _CONFIG_REGISTRY[fam]
    params: Dict[str, Any] = dict(overrides) if overrides is not None else {}

    if "building_id" not in params or not params["building_id"]:
        params["building_id"] = building_id or f"{fam.value}_seed{seed if seed is not None else 'none'}"
    if "seed" not in params:
        params["seed"] = seed

    coerced = _coerce_family_kwargs(config_cls, params)
    return config_cls(**coerced)


def _json_safe_value(val: Any) -> Any:
    if isinstance(val, Enum):
        return val.value
    if is_dataclass(val):
        return _json_safe_value(asdict(val))
    if isinstance(val, Mapping):
        return {str(k): _json_safe_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_json_safe_value(v) for v in val]
    return val


def is_pavan_default_config(family: Union[str, LayoutFamily], config: BaseLayoutConfig) -> bool:
    """Return True iff *config* matches Pavan's exact default geometry parameters for *family*.

    ``building_id``, ``building_name``, and ``seed`` are excluded from the default-vs-custom
    comparison because they are identifiers / RNG seeds rather than structural overrides.
    """
    fam = parse_layout_family(family)
    default_cfg = _CONFIG_REGISTRY[fam](building_id=config.building_id, building_name=config.building_name, seed=config.seed)
    return layout_config_to_dict(config) == layout_config_to_dict(default_cfg)


def layout_config_to_dict(config: BaseLayoutConfig) -> Dict[str, Any]:
    """Serialize any layout configuration dataclass to a strict JSON-compatible dict."""
    if not is_dataclass(config):
        raise TypeError(f"Expected a layout config dataclass, got {type(config).__name__}")
    return _json_safe_value(asdict(config))


def parse_cli_layout_params(raw_params: Sequence[str]) -> Dict[str, Any]:
    """Parse repeatable ``--layout-param key=value`` arguments into a nested dict.

    Supports JSON-typed values (numbers, booleans, arrays, objects) as well as
    plain strings and dotted nested paths (e.g. ``obstacle_config.count=3``).
    """
    parsed: Dict[str, Any] = {}
    for entry in raw_params:
        if "=" not in entry:
            raise ValueError(f"Invalid --layout-param {entry!r}; expected 'key=value' format.")
        key_path, raw_val = entry.split("=", 1)
        key_path = key_path.strip()
        raw_val = raw_val.strip()
        if not key_path:
            raise ValueError(f"Empty key in --layout-param {entry!r}.")
        try:
            value: Any = json.loads(raw_val)
        except json.JSONDecodeError:
            value = raw_val

        parts = [p.strip() for p in key_path.split(".") if p.strip()]
        cursor = parsed
        for part in parts[:-1]:
            existing = cursor.get(part)
            if not isinstance(existing, dict):
                existing = {}
                cursor[part] = existing
            cursor = existing
        cursor[parts[-1]] = value
    return parsed


def load_layout_config_file(path: Union[str, Path]) -> Dict[str, Any]:
    """Load family-specific layout parameters from a JSON file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Layout config file not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Layout config JSON must be an object, got {type(data).__name__}")
    return data


@dataclass
class ValidatedLayoutOutcome:
    """Complete outcome of generating and validating a procedural layout."""

    family: LayoutFamily
    config: Optional[BaseLayoutConfig]
    config_dict: Dict[str, Any]
    result: Optional[GenerationResult]
    validation_report: Optional[LayoutValidationReport]
    building: Optional[Building]
    is_valid: bool
    errors: List[str]
    warnings: List[str]

    def to_metadata_dict(self) -> Dict[str, Any]:
        """Return JSON-serializable provenance and validation metadata for run summaries."""
        val_dict: Optional[Dict[str, Any]] = (
            self.validation_report.to_dict() if self.validation_report is not None else None
        )
        return {
            "layout_family": self.family.value,
            "layout_display_name": self.family.display_name,
            "layout_config": dict(self.config_dict),
            "is_pavan_default_config": (
                is_pavan_default_config(self.family, self.config) if self.config is not None else False
            ),
            "geometry_seed": self.config.seed if self.config is not None else None,
            "building_id": self.building.id if self.building is not None else None,
            "is_valid": bool(self.is_valid),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "validation_result": val_dict,
            "generation_metadata": (
                self.result.metadata.to_dict() if (self.result is not None and self.result.metadata is not None) else None
            ),
        }


def generate_layout(
    family: Union[str, LayoutFamily],
    *,
    config: Optional[BaseLayoutConfig] = None,
    overrides: Optional[Mapping[str, Any]] = None,
    seed: Optional[int] = 42,
    building_id: Optional[str] = None,
    validate: bool = True,
    raise_on_error: bool = False,
) -> ValidatedLayoutOutcome:
    """Generate and validate a Building from any of the four procedural families.

    Parameters
    ----------
    family:
        Layout family identifier (e.g. ``"open_hall"``, ``LayoutFamily.MULTI_ROOM``).
    config:
        Optional pre-built typed configuration dataclass. If omitted, one is
        constructed from *overrides*, *seed*, and *building_id*.
    overrides:
        Optional mapping of family-specific parameters to override defaults.
    seed:
        Deterministic geometry seed (independent of simulation/population seed).
    building_id:
        Optional explicit building identifier.
    validate:
        When True (default), runs ``LayoutValidator().validate_layout(building)``
        covering geometry, clearances, obstacles, spawn regions, connectivity,
        and exit reachability.
    raise_on_error:
        When True, raises ``ValueError`` with all validation/generation errors if
        generation or validation fails.
    """
    fam = parse_layout_family(family)
    generator = get_layout_generator(fam)
    expected_cfg_cls = get_layout_config_class(fam)

    try:
        if config is not None:
            if not isinstance(config, expected_cfg_cls):
                raise TypeError(
                    f"Family {fam.value!r} requires {expected_cfg_cls.__name__}, "
                    f"got {type(config).__name__}"
                )
            cfg = config
        else:
            cfg = create_layout_config(fam, overrides=overrides, seed=seed, building_id=building_id)
    except Exception as exc:
        err_msg = f"Invalid {fam.display_name} configuration: {exc}"
        outcome = ValidatedLayoutOutcome(
            family=fam,
            config=None,
            config_dict=dict(overrides) if overrides is not None else {},
            result=None,
            validation_report=None,
            building=None,
            is_valid=False,
            errors=[err_msg],
            warnings=[],
        )
        if raise_on_error:
            raise ValueError(err_msg) from exc
        return outcome

    cfg_dict = layout_config_to_dict(cfg)
    gen_result = generator.generate(cfg)
    errors: List[str] = list(gen_result.errors)
    warnings: List[str] = list(gen_result.warnings)
    validation_report: Optional[LayoutValidationReport] = None
    building = gen_result.building

    if gen_result.success and building is not None and validate:
        validator = LayoutValidator()
        validation_report = validator.validate_layout(building)
        if not validation_report.is_valid:
            errors.extend(validation_report.errors)
        warnings.extend(validation_report.warnings)

    is_valid = bool(
        gen_result.success
        and building is not None
        and (not validate or (validation_report is not None and validation_report.is_valid))
    )

    outcome = ValidatedLayoutOutcome(
        family=fam,
        config=cfg,
        config_dict=cfg_dict,
        result=gen_result,
        validation_report=validation_report,
        building=building if is_valid else None,
        is_valid=is_valid,
        errors=errors,
        warnings=warnings,
    )
    if raise_on_error and not is_valid:
        raise ValueError(
            f"Layout generation/validation failed for {fam.value!r}: " + "; ".join(errors)
        )
    return outcome


def list_available_json_maps(project_root: Union[str, Path]) -> List[Path]:
    """Discover available JSON building map files in standard project map directories."""
    root = Path(project_root)
    candidates: List[Path] = []
    search_dirs = [
        root / "pavan-part1-reference" / "maps",
        root / "maps",
        root / "data" / "maps",
    ]
    seen: set[Path] = set()
    for d in search_dirs:
        if d.is_dir():
            for p in sorted(d.glob("*.json")):
                resolved = p.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    candidates.append(p)
    return candidates


def resolve_building_map_path(
    map_path: Union[str, Path],
    project_root: Union[str, Path],
    *,
    cwd: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve an explicit JSON building map path with deterministic rules and rich diagnostics.

    Resolution rules:
    - If *map_path* is absolute: validate ONLY that exact resolved path (never fall back).
    - If *map_path* is relative: check in strict order:
      1. ``(cwd / map_path).resolve()``
      2. ``(project_root / map_path).resolve()``
      3. ``(project_root / "pavan-part1-reference" / map_path).resolve()`` (if that directory exists)
      Never fabricates a file and never substitutes a different filename.

    Raises
    ------
    FileNotFoundError
        With the requested path, every resolved candidate path checked, whether
        ``pavan-part1-reference`` exists, discovered JSON maps, and suggested
        procedural layout / launcher commands.
    """
    raw = Path(map_path)
    root = Path(project_root).resolve()
    work_dir = Path(cwd).resolve() if cwd is not None else Path.cwd().resolve()
    pavan_ref_dir = (root / "pavan-part1-reference").resolve()
    pavan_ref_exists = pavan_ref_dir.is_dir()

    candidates: List[Path] = []
    seen: set[Path] = set()

    def _add_candidate(p: Path) -> None:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            candidates.append(rp)

    if raw.is_absolute():
        _add_candidate(raw)
    else:
        _add_candidate(work_dir / raw)
        _add_candidate(root / raw)
        if pavan_ref_exists:
            _add_candidate(pavan_ref_dir / raw)

    for cand in candidates:
        if cand.is_file():
            return cand

    discovered = list_available_json_maps(root)
    cand_lines = "\n".join(f"  - {c}" for c in candidates)
    if discovered:
        avail_lines = "\n".join(f"  - {p.resolve()}" for p in discovered)
    else:
        avail_lines = "  (none found)"

    msg = (
        f"Building map not found: {map_path}\n"
        f"Resolved candidate paths checked:\n{cand_lines}\n"
        f"Pavan reference directory ({pavan_ref_dir}): "
        f"{'EXISTS' if pavan_ref_exists else 'MISSING'}\n"
        f"Available JSON maps discovered:\n{avail_lines}\n"
        f"Suggested procedural layout or launcher commands:\n"
        f"  python -m genevac.visualization.integrated_app --launcher --population 50\n"
        f"  python -m genevac.visualization.integrated_app --layout open_hall --population 50\n"
        f"  python -m genevac.visualization.integrated_app --layout bottleneck --population 50\n"
        f"  python -m genevac.visualization.integrated_app --layout corridor_network --population 50\n"
        f"  python -m genevac.visualization.integrated_app --layout multi_room --population 50"
    )
    raise FileNotFoundError(msg)


__all__ = [
    "LayoutFamily",
    "ValidatedLayoutOutcome",
    "parse_layout_family",
    "get_layout_generator",
    "get_layout_config_class",
    "create_layout_config",
    "is_pavan_default_config",
    "layout_config_to_dict",
    "parse_cli_layout_params",
    "load_layout_config_file",
    "generate_layout",
    "list_available_json_maps",
    "resolve_building_map_path",
]
