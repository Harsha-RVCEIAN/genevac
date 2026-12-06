"""Configuration dataclasses, enums, and data models for GenEvac-Sentinel datasets.

Provides verified contracts for:
- Matrix parameter grid specifications
- Planned run specifications with deterministic fingerprints
- Simulation stopping conditions and stall detectors
- Dataset filesystem and execution policies
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from genevac.experiments.scenario import RunStatus, TerminationReason


class FailurePolicy(str, Enum):
    """Policy when a single run in a matrix fails."""

    SKIP_AND_LOG = "SKIP_AND_LOG"
    FAIL_FAST = "FAIL_FAST"
    CLEANUP_ON_FAIL = "CLEANUP_ON_FAIL"


class ConflictResolution(str, Enum):
    """Policy when a destination run_id already exists on disk."""

    SKIP_EXISTING = "SKIP_EXISTING"
    OVERWRITE_EXISTING = "OVERWRITE_EXISTING"
    FAIL_ON_CONFLICT = "FAIL_ON_CONFLICT"


class DatasetError(Exception):
    """Base exception for dataset pipeline operations."""


class RunIdCollisionError(DatasetError):
    """Raised when an existing run ID matches a different specification fingerprint."""


class StagingError(DatasetError):
    """Raised when staging or committing a run directory fails."""


class DatasetValidationError(DatasetError):
    """Raised when validation of a run or dataset fails."""


@dataclass(frozen=True)
class SimulationStoppingCondition:
    """Stopping conditions for simulation execution."""

    max_steps: int = 2000
    max_duration_sec: float = 200.0
    enable_stall_detection: bool = False
    stall_window_sec: float = 30.0
    stall_displacement_threshold: float = 0.05  # 5 cm

    def __post_init__(self) -> None:
        if type(self.max_steps) is not int or self.max_steps <= 0:
            raise ValueError(f"max_steps must be a positive integer, got {self.max_steps!r}")
        if type(self.max_duration_sec) not in (float, int) or not math.isfinite(self.max_duration_sec) or self.max_duration_sec <= 0:
            raise ValueError(f"max_duration_sec must be a positive finite number, got {self.max_duration_sec!r}")
        if not isinstance(self.enable_stall_detection, bool):
            raise TypeError(f"enable_stall_detection must be bool, got {type(self.enable_stall_detection).__name__}")
        if type(self.stall_window_sec) not in (float, int) or not math.isfinite(self.stall_window_sec) or self.stall_window_sec <= 0:
            raise ValueError(f"stall_window_sec must be positive, got {self.stall_window_sec!r}")
        if type(self.stall_displacement_threshold) not in (float, int) or not math.isfinite(self.stall_displacement_threshold) or self.stall_displacement_threshold < 0:
            raise ValueError(f"stall_displacement_threshold must be non-negative, got {self.stall_displacement_threshold!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_steps": self.max_steps,
            "max_duration_sec": self.max_duration_sec,
            "enable_stall_detection": self.enable_stall_detection,
            "stall_window_sec": self.stall_window_sec,
            "stall_displacement_threshold": self.stall_displacement_threshold,
        }


@dataclass(frozen=True)
class LayoutVariantSpec:
    """Specification of a procedural layout variant."""

    family: str  # "bottleneck", "open_hall", "corridor_network"
    variant_name: str
    parameters: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.family or not isinstance(self.family, str):
            raise ValueError("family must be a non-empty string")
        norm_fam = self.family.strip().lower()
        if norm_fam == "multiroom":
            norm_fam = "multi_room"
        if norm_fam not in {"bottleneck", "open_hall", "corridor_network", "multi_room"}:
            raise ValueError(
                f"Unsupported layout family '{self.family}'. Must be bottleneck, open_hall, corridor_network, or multi_room."
            )
        object.__setattr__(self, "family", norm_fam)
        if not self.variant_name or not isinstance(self.variant_name, str):
            raise ValueError("variant_name must be a non-empty string")
        if not isinstance(self.parameters, dict):
            raise TypeError("parameters must be a dict")

    def to_dict(self) -> dict[str, Any]:
        def _ser(v: Any) -> Any:
            if hasattr(v, "to_dict"):
                return v.to_dict()
            if isinstance(v, tuple):
                return list(v)
            return v

        return {
            "family": self.family,
            "variant_name": self.variant_name,
            "parameters": {k: _ser(v) for k, v in sorted(self.parameters.items())},
        }


@dataclass(frozen=True)
class PopulationVariantSpec:
    """Specification of population parameters."""

    count: int
    placement_strategy: str = "uniform_random"
    exit_strategy: str = "nearest_reachable"
    specific_exit_id: Optional[str] = None
    attribute_profile: Optional[dict[str, Any]] = None
    spawn_region: Optional[dict[str, Any]] = None
    clearance_margin: float = 0.1
    inter_agent_buffer: float = 0.05
    id_prefix: str = "ped_"

    def __post_init__(self) -> None:
        if type(self.count) is not int or self.count < 0:
            raise ValueError(f"count must be a non-negative integer, got {self.count!r}")
        if self.placement_strategy not in {"uniform_random", "grid_jitter"}:
            raise ValueError(f"Unknown placement_strategy '{self.placement_strategy}'")
        if self.exit_strategy not in {"nearest_reachable", "uniform_random_reachable", "balanced_reachable", "specific_exit"}:
            raise ValueError(f"Unknown exit_strategy '{self.exit_strategy}'")
        if type(self.clearance_margin) not in (float, int) or not math.isfinite(self.clearance_margin) or self.clearance_margin < 0:
            raise ValueError(f"clearance_margin must be non-negative, got {self.clearance_margin!r}")
        if type(self.inter_agent_buffer) not in (float, int) or not math.isfinite(self.inter_agent_buffer) or self.inter_agent_buffer < 0:
            raise ValueError(f"inter_agent_buffer must be non-negative, got {self.inter_agent_buffer!r}")

    def to_dict(self) -> dict[str, Any]:
        res: dict[str, Any] = {
            "count": self.count,
            "placement_strategy": self.placement_strategy,
            "exit_strategy": self.exit_strategy,
            "clearance_margin": self.clearance_margin,
            "inter_agent_buffer": self.inter_agent_buffer,
            "id_prefix": self.id_prefix,
        }
        if self.specific_exit_id is not None:
            res["specific_exit_id"] = self.specific_exit_id
        if self.attribute_profile is not None:
            res["attribute_profile"] = dict(sorted(self.attribute_profile.items()))
        if self.spawn_region is not None:
            res["spawn_region"] = dict(sorted(self.spawn_region.items()))
        return res


@dataclass(frozen=True)
class PlannedRunSpec:
    """Fully resolved, deterministic specification of a single simulation run."""

    run_id: str
    full_spec_fingerprint: str
    layout: LayoutVariantSpec
    env_seed: int
    population: PopulationVariantSpec
    pop_seed: int
    dt: float = 0.1
    observation_interval: float = 0.4
    stopping_condition: SimulationStoppingCondition = field(default_factory=SimulationStoppingCondition)
    scenario_actions: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.run_id or not isinstance(self.run_id, str):
            raise ValueError("run_id must be a non-empty string")
        if not self.full_spec_fingerprint or len(self.full_spec_fingerprint) != 64:
            raise ValueError(f"full_spec_fingerprint must be a 64-char hex string, got {self.full_spec_fingerprint!r}")
        if type(self.env_seed) is not int:
            raise TypeError("env_seed must be an int")
        if type(self.pop_seed) is not int:
            raise TypeError("pop_seed must be an int")
        if type(self.dt) not in (float, int) or not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError(f"dt must be positive finite float, got {self.dt!r}")
        if type(self.observation_interval) not in (float, int) or not math.isfinite(self.observation_interval) or self.observation_interval <= 0:
            raise ValueError(f"observation_interval must be positive finite float, got {self.observation_interval!r}")
        if not isinstance(self.scenario_actions, tuple):
            object.__setattr__(self, "scenario_actions", tuple(self.scenario_actions))

    def to_dict(self) -> dict[str, Any]:
        """Convert specification to a canonically structured dictionary."""
        return {
            "run_id": self.run_id,
            "full_spec_fingerprint": self.full_spec_fingerprint,
            "layout": self.layout.to_dict(),
            "env_seed": self.env_seed,
            "population": self.population.to_dict(),
            "pop_seed": self.pop_seed,
            "dt": self.dt,
            "observation_interval": self.observation_interval,
            "stopping_condition": self.stopping_condition.to_dict(),
            "scenario_actions": list(self.scenario_actions),
        }


@dataclass(frozen=True)
class ExperimentMatrixConfig:
    """Configuration for a multi-dimensional experiment matrix sweep."""

    matrix_id: str
    name: str = ""
    description: str = ""
    layouts: Sequence[LayoutVariantSpec] = field(default_factory=list)
    env_seeds: Sequence[int] = field(default_factory=lambda: [42])
    populations: Sequence[PopulationVariantSpec] = field(default_factory=list)
    pop_seeds: Sequence[int] = field(default_factory=lambda: [101])
    dt: float = 0.1
    observation_interval: float = 0.4
    stopping_condition: SimulationStoppingCondition = field(default_factory=SimulationStoppingCondition)
    scenario_actions: Sequence[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.matrix_id or not isinstance(self.matrix_id, str):
            raise ValueError("matrix_id must be a non-empty string")
        if not self.layouts:
            raise ValueError("layouts sequence cannot be empty")
        if not self.env_seeds:
            raise ValueError("env_seeds sequence cannot be empty")
        if not self.populations:
            raise ValueError("populations sequence cannot be empty")
        if not self.pop_seeds:
            raise ValueError("pop_seeds sequence cannot be empty")


@dataclass(frozen=True)
class DatasetConfig:
    """Master configuration for the dataset pipeline output and policies."""

    dataset_name: str
    output_dir: Path
    conflict_resolution: ConflictResolution = ConflictResolution.SKIP_EXISTING
    failure_policy: FailurePolicy = FailurePolicy.SKIP_AND_LOG
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.dataset_name or not isinstance(self.dataset_name, str):
            raise ValueError("dataset_name must be a non-empty string")
        if isinstance(self.output_dir, str):
            object.__setattr__(self, "output_dir", Path(self.output_dir))
        elif not isinstance(self.output_dir, Path):
            raise TypeError(f"output_dir must be a Path or str, got {type(self.output_dir).__name__}")
        if not isinstance(self.conflict_resolution, ConflictResolution):
            object.__setattr__(self, "conflict_resolution", ConflictResolution(self.conflict_resolution))
        if not isinstance(self.failure_policy, FailurePolicy):
            object.__setattr__(self, "failure_policy", FailurePolicy(self.failure_policy))

