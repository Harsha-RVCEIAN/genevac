"""Evacuation layout validation and quality assurance subsystem."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional

from genevac.environment.geometry import Point, Rectangle, rectangles_intersect
from genevac.environment.models import Building, WalkableArea
from genevac.simulation.movement import generate_deterministic_route, is_position_in_walkable_space
from genevac.simulation.exceptions import NoRouteError


@dataclass
class ReachabilityReport:
    """Diagnostic report detailing evacuation reachability for a Building layout."""

    is_reachable: bool
    reachable_areas: List[str] = field(default_factory=list)
    unreachable_areas: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


@dataclass
class LayoutValidationReport:
    """Comprehensive diagnostic report detailing structural, egress, and routing quality assurance."""

    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def has_errors(self) -> bool:
        """Return True if any validation errors were recorded."""
        return len(self.errors) > 0

    @property
    def has_warnings(self) -> bool:
        """Return True if any diagnostic warnings were recorded."""
        return len(self.warnings) > 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert report to serializable dictionary."""
        return {
            "is_valid": self.is_valid,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "details": dict(self.details),
        }


class EvacuationReachabilityValidator:
    """Validates that evacuees can navigate from all walkable areas to at least one active exit.

    Uses exclusively the public Simulation routing API (`generate_deterministic_route`).
    """

    @classmethod
    def validate_building(
        cls,
        building: Building,
        pedestrian_radius: float = 0.25,
    ) -> ReachabilityReport:
        """Validate topological and physical reachability across all walkable areas."""
        open_exits = [ex for ex in building.exits if ex.is_open]
        if not open_exits:
            return ReachabilityReport(
                is_reachable=False,
                errors=["Building contains no open exits."],
            )

        reachable_areas: List[str] = []
        unreachable_areas: List[str] = []
        errors: List[str] = []

        for area in building.walkable_areas:
            test_pt = cls._find_walkable_test_point(building, area, pedestrian_radius)
            if test_pt is None:
                unreachable_areas.append(area.id)
                errors.append(
                    f"Area '{area.id}' contains no walkable positions with radius {pedestrian_radius}m clearance"
                )
                continue

            can_evacuate = False
            for ex in open_exits:
                try:
                    route = generate_deterministic_route(
                        building=building,
                        start_pos=test_pt,
                        start_area_id=area.id,
                        target_exit_id=ex.id,
                        radius=pedestrian_radius,
                    )
                    if route:
                        can_evacuate = True
                        break
                except (NoRouteError, ValueError):
                    continue

            if can_evacuate:
                reachable_areas.append(area.id)
            else:
                unreachable_areas.append(area.id)
                errors.append(
                    f"Area '{area.id}' has no walkable route to any open exit ({[e.id for e in open_exits]})"
                )

        is_all_reachable = len(unreachable_areas) == 0 and len(errors) == 0
        return ReachabilityReport(
            is_reachable=is_all_reachable,
            reachable_areas=reachable_areas,
            unreachable_areas=unreachable_areas,
            errors=errors,
        )

    @classmethod
    def _find_walkable_test_point(
        cls,
        building: Building,
        area: WalkableArea,
        radius: float,
    ) -> Optional[Point]:
        """Find an unobstructed candidate point inside the given area."""
        b = area.bounds
        # 1. Try geometric center
        cx = (b.left + b.right) / 2.0
        cy = (b.top + b.bottom) / 2.0
        center_pt = Point(cx, cy)
        if is_position_in_walkable_space(center_pt, radius, building):
            return center_pt

        # 2. Sample 3x3 internal grid offset by clearance
        margin = radius + 0.02
        if b.width < 2 * margin or b.height < 2 * margin:
            return None

        x_samples = [b.left + margin, cx, b.right - margin]
        y_samples = [b.top + margin, cy, b.bottom - margin]

        for sx in x_samples:
            for sy in y_samples:
                pt = Point(sx, sy)
                if is_position_in_walkable_space(pt, radius, building):
                    return pt

        return None


class LayoutValidator:
    """Performs comprehensive validation of evacuation environments and procedural layouts."""

    @classmethod
    def validate_layout(
        cls,
        building: Building,
        pedestrian_radius: float = 0.25,
        min_exit_width: float = 0.8,
        min_spawn_size: float = 0.5,
        min_exit_approach_depth: float = 1.0,
        require_exits: bool = True,
        check_reachability: bool = True,
    ) -> LayoutValidationReport:
        """Validate layout against physical, egress, reachability, and scenario quality invariants."""
        errors: List[str] = []
        warnings: List[str] = []
        details: Dict[str, Any] = {}

        # 1. Structural Walkable Area Checks
        if not building.walkable_areas:
            errors.append(f"Building '{building.id}' contains no walkable areas.")

        # 2. Exit & Egress Checks
        if require_exits:
            if not building.exits:
                errors.append(f"Evacuation layout '{building.id}' requires at least one exit, found 0.")
            else:
                open_exits = [ex for ex in building.exits if ex.is_open]
                if not open_exits:
                    errors.append(
                        f"Evacuation layout '{building.id}' contains no open/usable exits ({len(building.exits)} closed)."
                    )

                for ex in building.exits:
                    if ex.width < min_exit_width - 1e-6:
                        errors.append(
                            f"Exit '{ex.id}' width {ex.width:.2f}m is below minimum clearance ({min_exit_width:.2f}m)."
                        )

                # Exit approach clearance validation for open exits
                d = max(0.2, min_exit_approach_depth)
                for ex in open_exits:
                    seg = ex.segment
                    min_x = min(seg.start.x, seg.end.x)
                    max_x = max(seg.start.x, seg.end.x)
                    min_y = min(seg.start.y, seg.end.y)
                    max_y = max(seg.start.y, seg.end.y)
                    w = max(max_x - min_x, max_y - min_y)

                    boundary = (ex.boundary or "").strip().lower()
                    if not boundary:
                        if math.isclose(min_x, 0.0, abs_tol=1e-4) and math.isclose(max_x, 0.0, abs_tol=1e-4):
                            boundary = "left"
                        elif math.isclose(min_x, building.width, abs_tol=1e-4) and math.isclose(max_x, building.width, abs_tol=1e-4):
                            boundary = "right"
                        elif math.isclose(min_y, 0.0, abs_tol=1e-4) and math.isclose(max_y, 0.0, abs_tol=1e-4):
                            boundary = "top"
                        elif math.isclose(min_y, building.height, abs_tol=1e-4) and math.isclose(max_y, building.height, abs_tol=1e-4):
                            boundary = "bottom"

                    if boundary == "left":
                        app_box = Rectangle(0.0, min_y, d, w)
                    elif boundary == "right":
                        app_box = Rectangle(max(0.0, building.width - d), min_y, d, w)
                    elif boundary == "top":
                        app_box = Rectangle(min_x, 0.0, w, d)
                    elif boundary == "bottom":
                        app_box = Rectangle(min_x, max(0.0, building.height - d), w, d)
                    else:
                        app_box = None

                    if app_box is not None:
                        for obs in building.obstacles:
                            if rectangles_intersect(app_box, obs.bounds):
                                errors.append(
                                    f"Exit '{ex.id}' approach buffer ({d:.1f}m depth) is blocked by obstacle '{obs.id}'."
                                )

        # 3. Obstacle Usable Space & Clearance Checks
        for area in building.walkable_areas:
            area_sqm = area.bounds.width * area.bounds.height
            obs_in_area = [o for o in building.obstacles if rectangles_intersect(area.bounds, o.bounds)]
            total_obs_sqm = 0.0
            for o in obs_in_area:
                iw = min(area.bounds.right, o.bounds.right) - max(area.bounds.left, o.bounds.left)
                ih = min(area.bounds.bottom, o.bounds.bottom) - max(area.bounds.top, o.bounds.top)
                if iw > 0 and ih > 0:
                    total_obs_sqm += iw * ih

            if area_sqm > 0:
                block_pct = (total_obs_sqm / area_sqm) * 100.0
                if total_obs_sqm >= 0.90 * area_sqm:
                    errors.append(
                        f"Walkable area '{area.id}' usable space is completely eliminated by obstacles "
                        f"({total_obs_sqm:.1f}m² / {area_sqm:.1f}m² blocked, {block_pct:.1f}%)."
                    )
                elif total_obs_sqm >= 0.75 * area_sqm:
                    warnings.append(
                        f"Walkable area '{area.id}' has severe obstacle congestion "
                        f"({total_obs_sqm:.1f}m² / {area_sqm:.1f}m² blocked, {block_pct:.1f}%)."
                    )

        # 4. Spawn Region Quality Checks
        for sr in building.spawn_regions:
            # Minimum usable dimensions
            if sr.bounds.width < min_spawn_size - 1e-6 or sr.bounds.height < min_spawn_size - 1e-6:
                errors.append(
                    f"Spawn region '{sr.id}' dimensions ({sr.bounds.width:.2f}x{sr.bounds.height:.2f}m) "
                    f"are below minimum viable size ({min_spawn_size:.2f}m)."
                )

            # Obstacle obstruction
            sr_area = max(1e-6, sr.bounds.width * sr.bounds.height)
            total_sr_obs_coverage = 0.0
            for obs in building.obstacles:
                if rectangles_intersect(sr.bounds, obs.bounds):
                    iw = min(sr.bounds.right, obs.bounds.right) - max(sr.bounds.left, obs.bounds.left)
                    ih = min(sr.bounds.bottom, obs.bounds.bottom) - max(sr.bounds.top, obs.bounds.top)
                    if iw > 0 and ih > 0:
                        i_area = iw * ih
                        total_sr_obs_coverage += i_area
                        cov_pct = (i_area / sr_area) * 100.0
                        if i_area >= 0.8 * sr_area:
                            errors.append(
                                f"Spawn region '{sr.id}' is severely obstructed by obstacle '{obs.id}' ({cov_pct:.1f}% covered)."
                            )
                        else:
                            warnings.append(
                                f"Spawn region '{sr.id}' partially overlaps with obstacle '{obs.id}' ({cov_pct:.1f}% covered)."
                            )

            tot_cov_pct = (total_sr_obs_coverage / sr_area) * 100.0
            if total_sr_obs_coverage >= 0.8 * sr_area and not any(
                f"Spawn region '{sr.id}' is severely obstructed by obstacle" in err for err in errors
            ):
                errors.append(
                    f"Spawn region '{sr.id}' is severely obstructed by multiple obstacles ({tot_cov_pct:.1f}% total covered)."
                )

        # Spawn region pairwise overlap
        for i in range(len(building.spawn_regions)):
            for j in range(i + 1, len(building.spawn_regions)):
                sr1 = building.spawn_regions[i]
                sr2 = building.spawn_regions[j]
                if rectangles_intersect(sr1.bounds, sr2.bounds):
                    warnings.append(f"Spawn regions '{sr1.id}' and '{sr2.id}' overlap in 2D space.")

        # 5. Evacuation Reachability Routing Checks
        if check_reachability and building.walkable_areas:
            reach_report = EvacuationReachabilityValidator.validate_building(
                building=building,
                pedestrian_radius=pedestrian_radius,
            )
            details["reachability"] = {
                "is_reachable": reach_report.is_reachable,
                "reachable_areas": reach_report.reachable_areas,
                "unreachable_areas": reach_report.unreachable_areas,
            }
            if not reach_report.is_reachable:
                errors.extend(reach_report.errors)

            # Check if spawn regions are placed in unreachable areas
            unreach_set = set(reach_report.unreachable_areas)
            for sr in building.spawn_regions:
                if sr.walkable_area_id in unreach_set:
                    errors.append(
                        f"Spawn region '{sr.id}' is in unreachable area '{sr.walkable_area_id}'."
                    )

        # 6. Scenario-Specific Integrity Checks
        meta = building.metadata if isinstance(building.metadata, dict) else {}
        family = meta.get("family_name")
        if family == "OpenHall":
            if len(building.walkable_areas) != 1:
                errors.append(
                    f"OpenHall layout must contain exactly 1 walkable area, found {len(building.walkable_areas)}."
                )
        elif family == "Bottleneck":
            chambers = meta.get("parameters", {}).get("num_chambers")
            if chambers is not None and len(building.walkable_areas) != chambers:
                errors.append(
                    f"Bottleneck layout chamber count mismatch: expected {chambers}, found {len(building.walkable_areas)}."
                )
        elif family == "MultiRoom":
            if not building.get_walkable_area("corridor_main"):
                errors.append("MultiRoom layout missing required central corridor 'corridor_main'.")
        elif family == "CorridorNetwork":
            non_corridors = [
                a.id
                for a in building.walkable_areas
                if a.area_type not in ("corridor", "hallway") and not a.id.startswith("corridor")
            ]
            if non_corridors:
                errors.append(
                    f"CorridorNetwork layout contains non-corridor areas: {non_corridors}."
                )

        is_valid = len(errors) == 0
        return LayoutValidationReport(
            is_valid=is_valid,
            errors=errors,
            warnings=warnings,
            details=details,
        )

