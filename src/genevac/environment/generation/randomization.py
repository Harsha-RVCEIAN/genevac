"""Procedural layout parameter range specifications and deterministic sampling.

Enables continuous, stepped, and discrete parameter ranges for procedural layout generation,
with deterministic seed reproducibility and automatic constraint enforcement.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Type, Union

from genevac.environment.generation.config import (
    BaseLayoutConfig,
    BottleneckConfig,
    CorridorNetworkConfig,
    MultiRoomConfig,
    OpenHallConfig,
)


@dataclass(frozen=True)
class ParameterRange:
    """Continuous or stepped numeric parameter range [min_value, max_value]."""

    min_value: float
    max_value: float
    step: Optional[float] = None
    is_integer: bool = False

    def __post_init__(self) -> None:
        if self.min_value > self.max_value:
            raise ValueError(
                f"min_value ({self.min_value}) cannot exceed max_value ({self.max_value})"
            )
        if self.step is not None and self.step <= 0:
            raise ValueError(f"step must be strictly positive (> 0), got {self.step}")

    def sample(self, rng: random.Random) -> float | int:
        """Sample a value deterministically from this range using the provided RNG."""
        if self.is_integer:
            min_i = int(round(self.min_value))
            max_i = int(round(self.max_value))
            step_i = int(round(self.step)) if self.step is not None else 1
            choices = list(range(min_i, max_i + 1, step_i))
            if not choices:
                return min_i
            return rng.choice(choices)

        if self.step is not None and self.step > 0:
            num_steps = int(math.floor((self.max_value - self.min_value) / self.step))
            if num_steps <= 0:
                return round(self.min_value, 4)
            idx = rng.randint(0, num_steps)
            val = self.min_value + idx * self.step
            return round(val, 4)

        return round(rng.uniform(self.min_value, self.max_value), 4)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to serializable dictionary representation."""
        d: Dict[str, Any] = {
            "type": "range",
            "min": self.min_value,
            "max": self.max_value,
            "is_integer": self.is_integer,
        }
        if self.step is not None:
            d["step"] = self.step
        return d


@dataclass(frozen=True)
class ChoiceRange:
    """Discrete set of categorical or discrete values."""

    choices: Tuple[Any, ...]

    def __init__(self, choices: Sequence[Any]) -> None:
        t_choices = tuple(choices)
        if not t_choices:
            raise ValueError("choices cannot be empty")
        object.__setattr__(self, "choices", t_choices)

    def sample(self, rng: random.Random) -> Any:
        """Sample an item uniformly from choices."""
        return rng.choice(self.choices)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to serializable dictionary representation."""
        return {"type": "choices", "choices": list(self.choices)}


def FloatRange(min_value: float, max_value: float, step: Optional[float] = None) -> ParameterRange:
    """Create a continuous or stepped float range."""
    return ParameterRange(min_value=float(min_value), max_value=float(max_value), step=step, is_integer=False)


def IntRange(min_value: int, max_value: int, step: int = 1) -> ParameterRange:
    """Create an integer range with an optional step."""
    return ParameterRange(min_value=float(min_value), max_value=float(max_value), step=float(step), is_integer=True)


def is_range_spec(val: Any) -> bool:
    """Check whether a value is a valid range specification."""
    if isinstance(val, (ParameterRange, ChoiceRange)):
        return True
    if isinstance(val, (tuple, list)) and len(val) == 2:
        return isinstance(val[0], (int, float)) and isinstance(val[1], (int, float))
    return False


def parse_range(val: Any) -> Union[ParameterRange, ChoiceRange]:
    """Parse a range object, tuple, or choice list into a canonical range specification."""
    if isinstance(val, (ParameterRange, ChoiceRange)):
        return val
    if isinstance(val, (tuple, list)) and len(val) == 2 and isinstance(val[0], (int, float)) and isinstance(val[1], (int, float)):
        is_int = isinstance(val[0], int) and isinstance(val[1], int)
        return ParameterRange(min_value=float(val[0]), max_value=float(val[1]), is_integer=is_int)
    if isinstance(val, (tuple, list)):
        return ChoiceRange(val)
    raise TypeError(f"Cannot parse range specification from {type(val).__name__}: {val!r}")


class LayoutParameterSampler:
    """Deterministic parameter sampling and constraint enforcement for procedural layouts."""

    SUPPORTED_FAMILIES = {"bottleneck", "open_hall", "corridor_network", "multi_room", "multiroom"}

    SUPPORTED_PARAMETERS: Dict[str, Tuple[str, ...]] = {
        "multi_room": (
            "num_rooms",
            "room_width",
            "room_height",
            "corridor_width",
            "door_width",
            "door_offset",
            "exit_width",
            "arrangement",
        ),
        "bottleneck": (
            "room_width",
            "room_height",
            "constriction_width",
            "constriction_offset",
            "exit_width",
            "orientation",
        ),
        "open_hall": (
            "width",
            "height",
            "pillar_rows",
            "pillar_cols",
            "pillar_margin",
            "exit_width",
        ),
        "corridor_network": (
            "spine_length",
            "spine_width",
            "branch_length",
            "branch_width",
            "branch_offset",
            "exit_width",
            "junction_type",
        ),
    }

    @classmethod
    def sample(
        cls,
        family: str,
        params: Mapping[str, Any],
        seed: Optional[int] = None,
        max_attempts: int = 15,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Sample concrete parameter values for a layout family from parameters that may contain ranges.

        Args:
            family: Layout family name (e.g. 'multi_room', 'bottleneck', 'open_hall', 'corridor_network').
            params: Dictionary of parameters containing scalars, tuples, or ParameterRange instances.
            seed: Optional integer seed for deterministic pseudo-random sampling.
            max_attempts: Maximum number of resampling attempts for joint geometric constraints.

        Returns:
            Tuple of (resolved_scalar_parameters, configured_range_specifications).
        """
        norm_fam = family.lower().strip()
        if norm_fam == "multiroom":
            norm_fam = "multi_room"
        if norm_fam not in cls.SUPPORTED_FAMILIES:
            raise ValueError(
                f"Unsupported family '{family}' for parameter sampling. Supported: {sorted(cls.SUPPORTED_FAMILIES)}"
            )

        rng = random.Random(seed if seed is not None else 0)

        # Identify ranges vs scalars
        scalar_params: Dict[str, Any] = {}
        range_specs: Dict[str, Union[ParameterRange, ChoiceRange]] = {}

        for k, v in params.items():
            if is_range_spec(v):
                range_specs[k] = parse_range(v)
            else:
                scalar_params[k] = v

        if not range_specs:
            return dict(params), {}

        # Sample with constraint validation
        for attempt in range(max_attempts):
            resolved = dict(scalar_params)
            for k, r_spec in range_specs.items():
                resolved[k] = r_spec.sample(rng)

            # Domain constraints per family
            if cls._validate_sampled_combination(norm_fam, resolved):
                ranges_record = {k: v.to_dict() for k, v in range_specs.items()}
                return resolved, ranges_record

        # If bounded resampling exhausted, clamp and enforce domain constraints
        resolved = cls._enforce_safe_fallbacks(norm_fam, resolved)
        ranges_record = {k: v.to_dict() for k, v in range_specs.items()}
        return resolved, ranges_record

    @classmethod
    def sample_config(
        cls,
        family_or_cls: Union[str, Type[BaseLayoutConfig]],
        params: Mapping[str, Any],
        seed: Optional[int] = None,
    ) -> BaseLayoutConfig:
        """Sample concrete parameters and instantiate a validated configuration object."""
        if isinstance(family_or_cls, str):
            fam = family_or_cls.lower().strip()
            if fam in ("multi_room", "multiroom"):
                target_cls = MultiRoomConfig
            elif fam == "bottleneck":
                target_cls = BottleneckConfig
            elif fam == "open_hall":
                target_cls = OpenHallConfig
            elif fam == "corridor_network":
                target_cls = CorridorNetworkConfig
            else:
                raise ValueError(f"Unknown family: {family_or_cls!r}")
            fam_name = fam
        else:
            target_cls = family_or_cls
            if target_cls is MultiRoomConfig:
                fam_name = "multi_room"
            elif target_cls is BottleneckConfig:
                fam_name = "bottleneck"
            elif target_cls is OpenHallConfig:
                fam_name = "open_hall"
            elif target_cls is CorridorNetworkConfig:
                fam_name = "corridor_network"
            else:
                fam_name = "multi_room"

        resolved_params, _ = cls.sample(fam_name, params, seed=seed)
        if "building_id" not in resolved_params:
            resolved_params["building_id"] = f"bldg_{fam_name}_sampled_s{seed}"

        config = target_cls(**resolved_params)
        errors = config.validate()
        if errors:
            raise ValueError(f"Sampled configuration invalid for {fam_name}: {'; '.join(errors)}")
        return config

    @classmethod
    def _validate_sampled_combination(cls, family: str, p: Dict[str, Any]) -> bool:
        """Check whether sampled parameter combination satisfies geometric domain requirements."""
        if family == "multi_room":
            arr = p.get("arrangement", "flanking")
            num_rooms = p.get("num_rooms", 4)
            if arr == "flanking" and num_rooms % 2 != 0:
                return False
            rw = p.get("room_width", 15.0)
            dw = p.get("door_width", 1.5)
            if dw >= rw - 0.2:
                return False
            offset = p.get("door_offset", 0.0)
            half_door = dw / 2.0
            door_center = rw / 2.0 + offset
            if door_center - half_door < 0.1 or door_center + half_door > rw - 0.1:
                return False
            return True

        if family == "bottleneck":
            orientation = p.get("orientation", "horizontal")
            rw = p.get("room_width", 20.0)
            rh = p.get("room_height", 15.0)
            cw = p.get("constriction_width", 1.5)
            offset = p.get("constriction_offset", 0.0)
            div_len = rh if orientation == "horizontal" else rw
            if cw >= div_len:
                return False
            half_c = cw / 2.0
            c_center = div_len / 2.0 + offset
            if c_center - half_c < 0.1 or c_center + half_c > div_len - 0.1:
                return False
            return True

        if family == "open_hall":
            w = p.get("width", 40.0)
            h = p.get("height", 30.0)
            p_rows = p.get("pillar_rows", 2)
            p_cols = p.get("pillar_cols", 3)
            margin = p.get("pillar_margin", 4.0)
            avail_w = w - 2 * margin
            avail_h = h - 2 * margin
            if avail_w <= 0 or avail_h <= 0:
                return False
            p_size = p.get("pillar_size", (1.5, 1.5))
            if p_cols * p_size[0] >= avail_w or p_rows * p_size[1] >= avail_h:
                return False
            return True

        if family == "corridor_network":
            jtype = p.get("junction_type", "STRAIGHT")
            if jtype in ("T_JUNCTION", "L_JUNCTION"):
                sl = p.get("spine_length", 30.0)
                bw = p.get("branch_width", 2.5)
                bo = p.get("branch_offset", 15.0)
                half_b = bw / 2.0
                if bo - half_b < 0.0 or bo + half_b > sl:
                    return False
            return True

        return True

    @classmethod
    def _enforce_safe_fallbacks(cls, family: str, p: Dict[str, Any]) -> Dict[str, Any]:
        """Apply safe adjustments if resampling failed to find a valid combination."""
        out = dict(p)
        if family == "multi_room":
            arr = out.get("arrangement", "flanking")
            if arr == "flanking" and out.get("num_rooms", 4) % 2 != 0:
                out["num_rooms"] = max(2, int(out.get("num_rooms", 4)) + 1)
            rw = float(out.get("room_width", 15.0))
            if float(out.get("door_width", 1.5)) >= rw - 0.2:
                out["door_width"] = round(max(0.8, rw - 1.0), 2)
            out["door_offset"] = 0.0  # Center door safely
        elif family == "bottleneck":
            out["constriction_offset"] = 0.0
            orientation = out.get("orientation", "horizontal")
            div_len = float(out.get("room_height", 15.0)) if orientation == "horizontal" else float(out.get("room_width", 20.0))
            if float(out.get("constriction_width", 1.5)) >= div_len:
                out["constriction_width"] = round(max(0.8, div_len * 0.3), 2)
        elif family == "corridor_network":
            sl = float(out.get("spine_length", 30.0))
            out["branch_offset"] = sl / 2.0
        return out

