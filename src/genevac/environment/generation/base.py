"""Base generator interfaces, result containers, and metadata contracts for procedural generation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import datetime
from typing import Any, Dict, Generic, List, Optional, TypeVar

from genevac.environment.models import Building

TConfig = TypeVar("TConfig")


@dataclass(frozen=True)
class GenerationMetadata:
    """Provenance and reproduction metadata for a procedurally generated environment."""

    family_name: str
    generator_version: str
    seed: Optional[int]
    parameters: Dict[str, Any]
    room_count: int = 0
    obstacle_count: int = 0
    exit_count: int = 0
    total_walkable_area: float = 0.0
    complexity_score: float = 0.0
    complexity_factors: Dict[str, float] = field(default_factory=dict)
    generated_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert metadata to a dictionary."""
        return {
            "family_name": self.family_name,
            "generator_version": self.generator_version,
            "seed": self.seed,
            "parameters": self.parameters,
            "room_count": self.room_count,
            "obstacle_count": self.obstacle_count,
            "exit_count": self.exit_count,
            "total_walkable_area": self.total_walkable_area,
            "complexity_score": self.complexity_score,
            "complexity_factors": dict(self.complexity_factors),
            "generated_at": self.generated_at,
        }


@dataclass
class GenerationResult:
    """Encapsulates the complete outcome of a procedural generation attempt."""

    building: Optional[Building]
    metadata: GenerationMetadata
    success: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        """Return True if any errors occurred during generation."""
        return len(self.errors) > 0


class BaseLayoutGenerator(ABC, Generic[TConfig]):
    """Abstract base class for all layout family generators in GenEvac-Sentinel."""

    @property
    @abstractmethod
    def family_name(self) -> str:
        """Return the unique human-readable family name."""
        pass

    @property
    @abstractmethod
    def version(self) -> str:
        """Return the semantic version of this generator implementation."""
        pass

    @abstractmethod
    def validate_configuration(self, config: TConfig) -> List[str]:
        """Validate input configuration parameters.

        Returns:
            A list of error strings. Empty list indicates valid configuration.
        """
        pass

    @abstractmethod
    def generate(self, config: TConfig, seed: Optional[int] = None) -> GenerationResult:
        """Generate a validated Building environment from the given configuration.

        Args:
            config: Family-specific configuration object.
            seed: Optional integer random seed overriding or providing config.seed.

        Returns:
            GenerationResult containing the generated Building (if successful),
            associated metadata, and any diagnostic errors or warnings.
        """
        pass

