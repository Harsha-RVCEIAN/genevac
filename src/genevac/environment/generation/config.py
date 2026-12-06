"""Strongly-typed, validated configuration dataclasses for procedural layout generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class ExitSpec:
    """Specification for placing a perimeter exit with explicit position and properties."""

    boundary: str  # "left", "right", "top", "bottom"
    width: float = 2.0
    offset: float = 0.0  # lateral offset from boundary center in meters
    exit_id: Optional[str] = None
    connected_area_id: Optional[str] = None
    is_open: bool = True

    def __post_init__(self) -> None:
        if self.boundary not in ("left", "right", "top", "bottom"):
            raise ValueError(f"boundary must be 'left', 'right', 'top', or 'bottom', got {self.boundary!r}")
        if self.width <= 0:
            raise ValueError(f"width must be strictly positive, got {self.width}")


class ObstacleArrangement(str, Enum):
    """Arrangement pattern for procedural obstacle generation."""

    GRID = "grid"
    RANDOM = "random"


@dataclass(frozen=True)
class ObstacleConfig:
    """Configuration for placing interior rectangular obstacles."""

    arrangement: ObstacleArrangement = ObstacleArrangement.GRID
    count: int = 1
    size: Tuple[float, float] = (1.5, 1.5)
    min_clearance: float = 0.5
    jitter: float = 0.0
    target_area_ids: Optional[Tuple[str, ...]] = None
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if self.count < 0:
            raise ValueError(f"count cannot be negative, got {self.count}")
        if self.size[0] <= 0 or self.size[1] <= 0:
            raise ValueError(f"size dimensions must be strictly positive, got {self.size}")
        if self.min_clearance < 0:
            raise ValueError(f"min_clearance cannot be negative, got {self.min_clearance}")
        if self.jitter < 0:
            raise ValueError(f"jitter cannot be negative, got {self.jitter}")

    def validate(self) -> List[str]:
        errors: List[str] = []
        if self.count < 0:
            errors.append(f"count cannot be negative, got {self.count}")
        if self.size[0] <= 0 or self.size[1] <= 0:
            errors.append(f"size dimensions must be > 0, got {self.size}")
        if self.min_clearance < 0:
            errors.append(f"min_clearance cannot be negative, got {self.min_clearance}")
        if self.jitter < 0:
            errors.append(f"jitter cannot be negative, got {self.jitter}")
        return errors


@dataclass(frozen=True)
class BaseLayoutConfig:
    """Base configuration parameters shared across all procedural layout families."""

    building_id: str
    building_name: str = ""
    wall_thickness: float = 0.2
    default_exit_width: float = 2.0
    seed: Optional[int] = 42

    def __post_init__(self) -> None:
        if not self.building_id or not isinstance(self.building_id, str):
            raise ValueError(f"building_id must be a non-empty string, got {self.building_id!r}")
        if self.wall_thickness <= 0:
            raise ValueError(f"wall_thickness must be strictly positive (> 0), got {self.wall_thickness}")
        if self.default_exit_width <= 0:
            raise ValueError(f"default_exit_width must be strictly positive (> 0), got {self.default_exit_width}")

    def validate(self) -> List[str]:
        """Validate base parameters, returning error messages."""
        errors: List[str] = []
        if not self.building_id or not str(self.building_id).strip():
            errors.append("building_id cannot be blank")
        if self.wall_thickness < 0.05 or self.wall_thickness > 1.0:
            errors.append(f"wall_thickness {self.wall_thickness}m outside practical range [0.05, 1.0]")
        if self.default_exit_width < 0.8:
            errors.append(f"default_exit_width {self.default_exit_width}m violates minimum clearance 0.8m")
        return errors


@dataclass(frozen=True)
class BottleneckConfig(BaseLayoutConfig):
    """Configuration for Bottleneck Constriction layouts.

    Supports single-constriction (2-room) and multi-chamber sequential constriction layouts,
    with configurable constriction widths, offsets, and optional interior obstacles.
    """

    room_width: float = 20.0
    room_height: float = 20.0
    constriction_width: float = 1.2
    constriction_offset: float = 0.0
    orientation: str = "horizontal"  # "horizontal" (West->East) or "vertical" (North->South)
    exit_width: float = 2.0
    exit_boundary: Optional[str] = None  # Auto-selected based on orientation if None
    num_chambers: int = 2
    constriction_count: int = 1
    constriction_widths: Optional[Tuple[float, ...]] = None
    constriction_offsets: Optional[Tuple[float, ...]] = None
    obstacle_config: Optional[ObstacleConfig] = None

    def validate(self) -> List[str]:
        """Validate bottleneck layout parameters."""
        errors = super().validate()
        if self.room_width <= 0:
            errors.append(f"room_width must be > 0, got {self.room_width}")
        if self.room_height <= 0:
            errors.append(f"room_height must be > 0, got {self.room_height}")
        if self.num_chambers < 2:
            errors.append(f"num_chambers must be at least 2, got {self.num_chambers}")
        if self.constriction_count < 1:
            errors.append(f"constriction_count must be at least 1, got {self.constriction_count}")

        if self.orientation not in ("horizontal", "vertical"):
            errors.append(f"orientation must be 'horizontal' or 'vertical', got {self.orientation!r}")

        dividing_length = self.room_height if self.orientation == "horizontal" else self.room_width

        # Resolve widths and offsets for constrictions
        if self.constriction_widths is not None:
            if len(self.constriction_widths) != self.constriction_count:
                errors.append(
                    f"constriction_widths length ({len(self.constriction_widths)}) must match "
                    f"constriction_count ({self.constriction_count})"
                )
            for w in self.constriction_widths:
                if w < 0.8:
                    errors.append(f"constriction_width {w}m in constriction_widths is below minimum clearance (0.8m)")
            c_widths = list(self.constriction_widths)
        else:
            if self.constriction_width < 0.8:
                errors.append(
                    f"constriction_width {self.constriction_width}m is below minimum clearance (0.8m for agent navigation)"
                )
            c_widths = [self.constriction_width] * self.constriction_count

        if self.constriction_offsets is not None:
            if len(self.constriction_offsets) != self.constriction_count:
                errors.append(
                    f"constriction_offsets length ({len(self.constriction_offsets)}) must match "
                    f"constriction_count ({self.constriction_count})"
                )
            c_offsets = list(self.constriction_offsets)
        else:
            c_offsets = [self.constriction_offset] * self.constriction_count

        # Check each constriction fits on dividing wall
        intervals: List[Tuple[float, float]] = []
        for idx in range(min(len(c_widths), len(c_offsets))):
            w = c_widths[idx]
            off = c_offsets[idx]
            if w >= dividing_length:
                errors.append(
                    f"constriction width {w}m must be strictly smaller than dividing wall length {dividing_length}m"
                )
            door_center = dividing_length / 2.0 + off
            half_d = w / 2.0
            s = door_center - half_d
            e = door_center + half_d
            if s < 0.1 or e > dividing_length - 0.1:
                errors.append(
                    f"constriction_offset {off}m (constriction {idx}) places doorway [{s:.2f}, {e:.2f}] "
                    f"outside dividing wall bounds [0.1, {dividing_length - 0.1:.2f}]"
                )
            intervals.append((s, e))

        # Check for non-overlapping constrictions on the same dividing wall
        if len(intervals) > 1:
            sorted_intervals = sorted(intervals, key=lambda iv: iv[0])
            for i in range(len(sorted_intervals) - 1):
                if sorted_intervals[i][1] > sorted_intervals[i + 1][0] + 1e-6:
                    errors.append(
                        f"Constrictions on dividing wall overlap: [{sorted_intervals[i][0]:.2f}, {sorted_intervals[i][1]:.2f}] "
                        f"and [{sorted_intervals[i + 1][0]:.2f}, {sorted_intervals[i + 1][1]:.2f}]"
                    )

        if self.exit_width < 0.8:
            errors.append(f"exit_width {self.exit_width}m is below minimum clearance (0.8m)")

        if self.exit_boundary is not None:
            valid_boundaries = ("right", "top", "bottom") if self.orientation == "horizontal" else ("bottom", "left", "right")
            if self.exit_boundary not in valid_boundaries:
                errors.append(
                    f"exit_boundary {self.exit_boundary!r} is invalid for {self.orientation} orientation; "
                    f"must be one of {valid_boundaries}"
                )

        if self.obstacle_config is not None:
            errors.extend(self.obstacle_config.validate())

        return errors


@dataclass(frozen=True)
class OpenHallConfig(BaseLayoutConfig):
    """Configuration for Open Hall layouts with interior pillars and perimeter exits."""

    width: float = 40.0
    height: float = 30.0
    pillar_rows: int = 2
    pillar_cols: int = 3
    pillar_size: Tuple[float, float] = (1.5, 1.5)
    pillar_margin: float = 3.0
    pillar_jitter: float = 0.5
    exit_boundaries: Tuple[str, ...] = ("left", "right")
    exit_width: float = 2.5
    exit_offsets: Mapping[str, float] = field(default_factory=dict)
    exit_specs: Optional[Tuple[ExitSpec, ...]] = None
    obstacle_config: Optional[ObstacleConfig] = None

    def validate(self) -> List[str]:
        """Validate open hall parameters."""
        errors = super().validate()
        if self.width <= 0:
            errors.append(f"width must be > 0, got {self.width}")
        if self.height <= 0:
            errors.append(f"height must be > 0, got {self.height}")
        if self.pillar_rows < 0:
            errors.append(f"pillar_rows cannot be negative, got {self.pillar_rows}")
        if self.pillar_cols < 0:
            errors.append(f"pillar_cols cannot be negative, got {self.pillar_cols}")
        if self.pillar_size[0] <= 0 or self.pillar_size[1] <= 0:
            errors.append(f"pillar_size dimensions must be > 0, got {self.pillar_size}")
        if self.pillar_margin < 1.0:
            errors.append(f"pillar_margin {self.pillar_margin}m too small; must be at least 1.0m from exterior walls")
        if self.pillar_jitter < 0:
            errors.append(f"pillar_jitter cannot be negative, got {self.pillar_jitter}")

        # Check pillar grid fits inside the hall with margins
        if self.pillar_rows > 0 and self.pillar_cols > 0:
            avail_w = self.width - 2 * self.pillar_margin
            avail_h = self.height - 2 * self.pillar_margin
            if avail_w <= 0 or avail_h <= 0:
                errors.append(
                    f"Pillar margins ({self.pillar_margin}m) exceed hall dimensions ({self.width}x{self.height}m)"
                )
            else:
                total_pillar_w = self.pillar_cols * self.pillar_size[0]
                total_pillar_h = self.pillar_rows * self.pillar_size[1]
                if total_pillar_w >= avail_w:
                    errors.append(f"Pillar columns ({total_pillar_w}m) exceed available width ({avail_w}m)")
                if total_pillar_h >= avail_h:
                    errors.append(f"Pillar rows ({total_pillar_h}m) exceed available height ({avail_h}m)")

        if self.exit_specs is not None:
            if not self.exit_specs:
                errors.append("exit_specs cannot be empty when provided")
            boundary_intervals: Dict[str, List[Tuple[float, float]]] = {
                "left": [],
                "right": [],
                "top": [],
                "bottom": [],
            }
            seen_exit_ids: set[str] = set()
            for idx, spec in enumerate(self.exit_specs):
                if spec.exit_id:
                    if spec.exit_id in seen_exit_ids:
                        errors.append(f"Duplicate exit_id {spec.exit_id!r} in exit_specs")
                    seen_exit_ids.add(spec.exit_id)
                if spec.boundary not in ("left", "right", "top", "bottom"):
                    errors.append(f"Invalid exit boundary in spec {idx}: {spec.boundary!r}")
                    continue
                if spec.width < 0.8:
                    errors.append(f"exit_width {spec.width}m in spec {idx} is below minimum clearance (0.8m)")
                bound_len = self.height if spec.boundary in ("left", "right") else self.width
                center = bound_len / 2.0 + spec.offset
                half_w = spec.width / 2.0
                s = center - half_w
                e = center + half_w
                if s < -1e-6 or e > bound_len + 1e-6:
                    errors.append(
                        f"Exit spec {idx} on '{spec.boundary}' with offset {spec.offset}m and width {spec.width}m "
                        f"spans [{s:.2f}, {e:.2f}], extending outside boundary [0.0, {bound_len:.2f}]"
                    )
                boundary_intervals[spec.boundary].append((s, e))

            # Non-overlapping verification for exits on the same boundary
            for b_name, ivs in boundary_intervals.items():
                if len(ivs) > 1:
                    sorted_ivs = sorted(ivs, key=lambda x: x[0])
                    for k in range(len(sorted_ivs) - 1):
                        if sorted_ivs[k][1] > sorted_ivs[k + 1][0] + 1e-6:
                            errors.append(
                                f"Multiple exits on '{b_name}' boundary overlap: "
                                f"[{sorted_ivs[k][0]:.2f}, {sorted_ivs[k][1]:.2f}] and "
                                f"[{sorted_ivs[k + 1][0]:.2f}, {sorted_ivs[k + 1][1]:.2f}]"
                            )
        else:
            if not self.exit_boundaries:
                errors.append("exit_boundaries cannot be empty; at least one exit boundary must be specified")
            elif len(set(self.exit_boundaries)) != len(self.exit_boundaries):
                errors.append("exit_boundaries contains duplicate boundaries")
            for b in self.exit_boundaries:
                if b not in ("left", "right", "top", "bottom"):
                    errors.append(f"Invalid exit boundary: {b!r}")

            if self.exit_width < 0.8:
                errors.append(f"exit_width {self.exit_width}m is below minimum clearance (0.8m)")

            # Check exit_offsets fit on their boundary and are valid
            for b, off in self.exit_offsets.items():
                if b not in ("left", "right", "top", "bottom"):
                    errors.append(f"Invalid boundary '{b}' in exit_offsets")
                elif b not in self.exit_boundaries:
                    errors.append(f"Boundary '{b}' in exit_offsets is not in exit_boundaries")
                else:
                    bound_len = self.height if b in ("left", "right") else self.width
                    center = bound_len / 2.0 + off
                    half_w = self.exit_width / 2.0
                    s = center - half_w
                    e = center + half_w
                    if s < -1e-6 or e > bound_len + 1e-6:
                        errors.append(
                            f"Exit offset {off}m on '{b}' spans [{s:.2f}, {e:.2f}], "
                            f"extending outside boundary [0.0, {bound_len:.2f}]"
                        )

        if self.obstacle_config is not None:
            errors.extend(self.obstacle_config.validate())

        return errors


@dataclass(frozen=True)
class CorridorNetworkConfig(BaseLayoutConfig):
    """Configuration for Corridor Network layouts (straight, T-junction, L-junction)."""

    spine_length: float = 40.0
    spine_width: float = 3.0
    junction_type: str = "T_JUNCTION"  # "STRAIGHT", "T_JUNCTION", "L_JUNCTION"
    branch_length: float = 20.0
    branch_width: float = 3.0
    branch_offset: float = 20.0
    branch_side: str = "south"  # "north" or "south"
    exit_width: float = 2.0

    def validate(self) -> List[str]:
        """Validate corridor network parameters."""
        errors = super().validate()
        if self.spine_length < 10.0:
            errors.append(f"spine_length {self.spine_length}m must be at least 10.0m")
        if self.spine_width < 0.8:
            errors.append(f"spine_width {self.spine_width}m must be at least 0.8m (agent clearance)")

        if self.junction_type not in ("STRAIGHT", "T_JUNCTION", "L_JUNCTION"):
            errors.append(
                f"junction_type must be 'STRAIGHT', 'T_JUNCTION', or 'L_JUNCTION', got {self.junction_type!r}"
            )

        if self.junction_type in ("T_JUNCTION", "L_JUNCTION"):
            if self.branch_length < 5.0:
                errors.append(f"branch_length {self.branch_length}m must be at least 5.0m")
            if self.branch_width < 0.8:
                errors.append(f"branch_width {self.branch_width}m must be at least 0.8m")
            if self.branch_side not in ("north", "south"):
                errors.append(f"branch_side must be 'north' or 'south', got {self.branch_side!r}")

            half_branch = self.branch_width / 2.0
            if (
                self.branch_offset - half_branch < 0.0
                or self.branch_offset + half_branch > self.spine_length
            ):
                errors.append(
                    f"branch_offset {self.branch_offset}m with width {self.branch_width}m exceeds spine length {self.spine_length}m"
                )

        if self.exit_width < 0.8:
            errors.append(f"exit_width {self.exit_width}m is below minimum clearance (0.8m)")

        return errors


@dataclass(frozen=True)
class MultiRoomConfig(BaseLayoutConfig):
    """Configuration for Multi-Room layouts with rooms connected to a central or side corridor.

    Supports configurable room counts (e.g. 2, 4, 6, 8, etc.) and arrangements:
    - 'flanking': Rooms evenly flanking both sides (North and South) of a central corridor.
    - 'single_sided': Rooms arranged along one side (North) of a corridor.
    """

    num_rooms: int = 4
    room_width: float = 15.0
    room_height: float = 12.0
    corridor_width: float = 3.0
    arrangement: str = "flanking"  # "flanking" or "single_sided"
    door_width: float = 1.5
    door_offset: float = 0.0
    exit_width: float = 2.0
    exit_boundaries: Tuple[str, ...] = ("left", "right")
    create_spawn_regions: bool = True
    obstacle_config: Optional[ObstacleConfig] = None

    def validate(self) -> List[str]:
        """Validate multi-room layout parameters."""
        errors = super().validate()

        if not isinstance(self.num_rooms, int) or self.num_rooms <= 0:
            errors.append(f"num_rooms must be a positive integer, got {self.num_rooms!r}")
        elif self.arrangement == "flanking" and self.num_rooms % 2 != 0:
            errors.append(
                f"For 'flanking' arrangement, num_rooms must be an even positive integer, got {self.num_rooms}"
            )

        if self.room_width < 2.0:
            errors.append(f"room_width {self.room_width}m must be at least 2.0m")
        if self.room_height < 2.0:
            errors.append(f"room_height {self.room_height}m must be at least 2.0m")
        if self.corridor_width < 0.8:
            errors.append(f"corridor_width {self.corridor_width}m must be at least 0.8m (agent clearance)")

        if self.arrangement not in ("flanking", "single_sided"):
            errors.append(
                f"arrangement must be 'flanking' or 'single_sided', got {self.arrangement!r}"
            )

        if self.door_width < 0.8:
            errors.append(f"door_width {self.door_width}m is below minimum clearance (0.8m)")
        elif self.door_width >= self.room_width - 0.2:
            errors.append(
                f"door_width {self.door_width}m must be strictly less than room_width ({self.room_width}m)"
            )

        # Check door offset fits along the room boundary
        half_door = self.door_width / 2.0
        door_center = self.room_width / 2.0 + self.door_offset
        if door_center - half_door < 0.1 or door_center + half_door > self.room_width - 0.1:
            errors.append(
                f"door_offset {self.door_offset}m places doorway outside room boundary [0.1, {self.room_width - 0.1}]"
            )

        if self.exit_width < 0.8:
            errors.append(f"exit_width {self.exit_width}m is below minimum clearance (0.8m)")

        if not self.exit_boundaries:
            errors.append("exit_boundaries cannot be empty; at least one exit boundary must be specified")
        elif len(set(self.exit_boundaries)) != len(self.exit_boundaries):
            errors.append("exit_boundaries contains duplicate boundaries")
        elif self.arrangement in ("flanking", "single_sided"):
            valid_boundaries = ("left", "right") if self.arrangement == "flanking" else ("left", "right", "bottom")
            for b in self.exit_boundaries:
                if b not in valid_boundaries:
                    errors.append(
                        f"exit_boundary {b!r} is invalid for {self.arrangement} arrangement; must be one of {valid_boundaries}"
                    )
        else:
            for b in self.exit_boundaries:
                if b not in ("left", "right", "top", "bottom"):
                    errors.append(f"Invalid exit boundary: {b!r}")

        if self.obstacle_config is not None:
            errors.extend(self.obstacle_config.validate())

        return errors

