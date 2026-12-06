"""Formal Social Force Model (SFM) evacuation baseline for GenEvac-Sentinel.

Implements a physics-inspired Helbing-Molnar style Social Force Model under the
Phase 1 ``SimulationEvacuationBaseline`` protocol (not ``TrajectoryPredictor``),
reusing the repository's authoritative ``Building`` geometry, routing, collision
checks, exit-crossing detection, and evacuation metrics.

Force components per active pedestrian i:
1. Driving force:
       F_drive = (v_desired * e_goal - v_i) / tau
2. Pedestrian-pedestrian repulsion:
       F_ped = sum_j [ A_ped * exp((r_ij - d_ij) / B_ped)
                       + k_body * max(0, r_ij - d_ij) ] * n_ij
3. Wall & obstacle repulsion:
       F_wall = sum_w [ A_wall * exp((r_i - d_iw) / B_wall)
                        + k_wall * max(0, r_i - d_iw) ] * n_iw

All parameters are explicitly configured with documented SI units in
``SFMConfig``. Nothing is hardcoded in the integration loop.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from genevac.metrics.crowd import calculate_area_density
from genevac.metrics.evacuation import (
    calculate_agent_evacuation_times,
    calculate_clearance_time,
    calculate_exit_throughput,
)
from genevac.prediction.data_contract import TrajectoryCategory, TrajectoryObservation


@dataclass(frozen=True)
class SFMConfig:
    """Validated Social Force Model parameter configuration (SI units).

    Attributes:
        desired_speed_mps: Free-flow desired walking speed in m/s (default 1.34 m/s).
        relaxation_time_s: Velocity relaxation time tau in seconds (default 0.5 s).
        ped_interaction_strength: Repulsive acceleration scale A_ped in m/s^2 (default 2.0).
        ped_interaction_range_m: Repulsive decay range B_ped in metres (default 0.08 m).
        ped_body_stiffness: Contact overlap repulsion stiffness in 1/s^2 (default 15.0).
        ped_cutoff_distance_m: Neighbor interaction cutoff in metres (default 3.0 m).
        wall_interaction_strength: Wall/obstacle repulsion scale A_wall in m/s^2 (default 2.0).
        wall_interaction_range_m: Wall/obstacle decay range B_wall in metres (default 0.08 m).
        wall_cutoff_distance_m: Wall/obstacle repulsion cutoff in metres (default 0.65 m).
        pedestrian_radius_m: Default pedestrian body radius in metres (default 0.30 m).
        max_speed_mps: Hard speed cap in m/s (default 2.2 m/s).
        max_accel_mps2: Hard acceleration cap in m/s^2 for numerical stability (default 12.0).
        dt_s: Semi-implicit Euler integration timestep in seconds (default 0.1 s).
        max_steps: Maximum simulation steps before timeout termination (default 1200).
        waypoint_reach_radius_m: Distance to advance to next route waypoint in metres (default 0.55 m).
    """

    desired_speed_mps: float = 1.34
    relaxation_time_s: float = 0.5
    ped_interaction_strength: float = 2.0
    ped_interaction_range_m: float = 0.08
    ped_body_stiffness: float = 15.0
    ped_cutoff_distance_m: float = 3.0
    wall_interaction_strength: float = 2.0
    wall_interaction_range_m: float = 0.08
    wall_cutoff_distance_m: float = 0.65
    pedestrian_radius_m: float = 0.30
    max_speed_mps: float = 2.2
    max_accel_mps2: float = 12.0
    dt_s: float = 0.1
    max_steps: int = 1200
    waypoint_reach_radius_m: float = 0.55

    def __post_init__(self) -> None:
        positive_floats = (
            "desired_speed_mps",
            "relaxation_time_s",
            "ped_interaction_range_m",
            "ped_cutoff_distance_m",
            "wall_interaction_range_m",
            "wall_cutoff_distance_m",
            "pedestrian_radius_m",
            "max_speed_mps",
            "max_accel_mps2",
            "dt_s",
            "waypoint_reach_radius_m",
        )
        for name in positive_floats:
            val = getattr(self, name)
            if type(val) not in (float, int) or isinstance(val, bool) or not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be a finite positive number, got {val!r}")
        for name in ("ped_interaction_strength", "ped_body_stiffness", "wall_interaction_strength"):
            val = getattr(self, name)
            if type(val) not in (float, int) or isinstance(val, bool) or not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be a finite non-negative number, got {val!r}")
        if type(self.max_steps) is not int or self.max_steps < 1:
            raise ValueError(f"max_steps must be an integer >= 1, got {self.max_steps!r}")


@dataclass(frozen=True)
class SFMEvacuationMetrics:
    """Structured evacuation metrics produced by one SFM baseline run."""

    layout_id: str
    seed: int
    population: int
    evacuated_count: int
    remaining_count: int
    total_steps: int
    total_evacuation_time_s: float
    individual_evacuation_times: Dict[str, float]
    mean_evacuation_time_s: Optional[float]
    throughput_ped_per_s: float
    average_density_ped_per_m2: float
    peak_density_ped_per_m2: float
    collision_events: int
    collision_rate_per_ped_step: float
    wall_obstacle_violations: int
    termination_reason: str
    config: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _closest_point_on_segment(px: float, py: float, seg: Any) -> Tuple[float, float, float]:
    ax, ay = float(seg.start.x), float(seg.start.y)
    bx, by = float(seg.end.x), float(seg.end.y)
    dx, dy = bx - ax, by - ay
    len_sq = dx * dx + dy * dy
    if len_sq <= 1e-12:
        return ax, ay, math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len_sq))
    cx, cy = ax + t * dx, ay + t * dy
    return cx, cy, math.hypot(px - cx, py - cy)


def _closest_point_on_rect(px: float, py: float, rect: Any) -> Tuple[float, float, float]:
    cx = max(rect.left, min(px, rect.right))
    cy = max(rect.top, min(py, rect.bottom))
    return cx, cy, math.hypot(px - cx, py - cy)


class SocialForceEvacuationBaseline:
    """Standalone Social Force Model evacuation simulator implementing ``SimulationEvacuationBaseline``."""

    def __init__(
        self,
        building: Any,
        pedestrians: Sequence[Any],
        config: Optional[SFMConfig] = None,
        *,
        seed: int = 42,
    ) -> None:
        if not (
            hasattr(building, "walkable_areas")
            and hasattr(building, "walls")
            and hasattr(building, "exits")
            and hasattr(building, "obstacles")
        ):
            raise TypeError(f"building must be a Building-compatible object, got {type(building).__name__}")
        from genevac.environment.geometry import Point
        from genevac.pedestrian.models import PedestrianState, Velocity2D

        self.building = building
        self.config = config if config is not None else SFMConfig()
        self.seed = int(seed)
        self._rng = random.Random(self.seed)

        # Deep-copy pedestrian states so caller inputs are never mutated
        self._pedestrians: List[Any] = [
            PedestrianState(
                id=p.id,
                position=Point(p.position.x, p.position.y),
                velocity=Velocity2D(p.velocity.vx, p.velocity.vy),
                preferred_speed=float(p.preferred_speed or self.config.desired_speed_mps),
                radius=float(p.radius or self.config.pedestrian_radius_m),
                target_exit_id=p.target_exit_id,
                status=p.status,
                current_area_id=p.current_area_id,
            )
            for p in pedestrians
        ]
        self._exit_map: Dict[str, Any] = {ex.id: ex for ex in self.building.exits}
        self._routes: Dict[str, List[Any]] = {}
        self._route_indices: Dict[str, int] = {}
        self._step_count: int = 0
        self._current_time: float = 0.0

        self._exit_events: List[Tuple[str, float]] = []
        self._collision_events: int = 0
        self._active_ped_steps: int = 0
        self._wall_obstacle_violations: int = 0
        self._density_series: List[float] = []
        self._trajectories: Dict[str, List[TrajectoryObservation]] = {
            p.id: [] for p in self._pedestrians
        }

        self._walkable_total_area: float = sum(
            wa.bounds.width * wa.bounds.height for wa in self.building.walkable_areas
        ) or (self.building.width * self.building.height)

        self._initialize_routes_and_step_zero()

    @staticmethod
    def _is_active(ped: Any) -> bool:
        status = getattr(ped, "status", None)
        return str(getattr(status, "value", status)).lower() == "active"

    @staticmethod
    def _is_evacuated(ped: Any) -> bool:
        status = getattr(ped, "status", None)
        return str(getattr(status, "value", status)).lower() == "evacuated"

    def _resolve_target_exit(self, ped: Any) -> Optional[Any]:
        from genevac.simulation.movement import get_exit_midpoint

        if ped.target_exit_id and ped.target_exit_id in self._exit_map:
            return self._exit_map[ped.target_exit_id]
        open_exits = [ex for ex in self.building.exits if ex.is_open]
        if not open_exits:
            return None
        nearest = min(
            open_exits,
            key=lambda ex: math.hypot(
                get_exit_midpoint(ex).x - ped.position.x,
                get_exit_midpoint(ex).y - ped.position.y,
            ),
        )
        ped.target_exit_id = nearest.id
        return nearest

    def _initialize_routes_and_step_zero(self) -> None:
        from genevac.simulation.movement import (
            find_walkable_area_for_point,
            generate_deterministic_route,
            get_exit_midpoint,
        )

        for ped in self._pedestrians:
            if ped.current_area_id is None:
                area = find_walkable_area_for_point(self.building, ped.position)
                if area is not None:
                    ped.current_area_id = area.id
            ex = self._resolve_target_exit(ped)
            if ex is not None and ped.current_area_id is not None:
                try:
                    self._routes[ped.id] = list(
                        generate_deterministic_route(
                            self.building,
                            ped.position,
                            ped.current_area_id,
                            ex.id,
                            radius=ped.radius,
                        )
                    )
                except Exception:  # noqa: BLE001
                    self._routes[ped.id] = [get_exit_midpoint(ex)]
            elif ex is not None:
                self._routes[ped.id] = [get_exit_midpoint(ex)]
            else:
                self._routes[ped.id] = []
            self._route_indices[ped.id] = 0
            self._record_observation(ped)
        self._record_density()

    def _record_observation(self, ped: Any) -> None:
        self._trajectories[ped.id].append(
            TrajectoryObservation(
                agent_id=ped.id,
                step_index=self._step_count,
                timestamp=round(self._current_time, 6),
                x=float(ped.position.x),
                y=float(ped.position.y),
                category=TrajectoryCategory.SIMULATED,
            )
        )

    def _record_density(self) -> None:
        active_pos = [
            (float(p.position.x), float(p.position.y))
            for p in self._pedestrians
            if self._is_active(p)
        ]
        if not active_pos:
            self._density_series.append(0.0)
            return
        # Use overall building bounds via calculate_area_density, scaled by walkable area
        raw_dens = calculate_area_density(
            active_pos, (0.0, 0.0, self.building.width, self.building.height)
        )
        scale = (self.building.width * self.building.height) / max(self._walkable_total_area, 1e-6)
        self._density_series.append(raw_dens * scale)

    def _current_goal_point(self, ped: Any) -> Optional[Any]:
        from genevac.simulation.movement import get_exit_midpoint

        route = self._routes.get(ped.id, [])
        idx = self._route_indices.get(ped.id, 0)
        while idx < len(route) - 1:
            wp = route[idx]
            if math.hypot(wp.x - ped.position.x, wp.y - ped.position.y) <= self.config.waypoint_reach_radius_m:
                idx += 1
            else:
                break
        self._route_indices[ped.id] = idx
        if idx < len(route):
            return route[idx]
        ex = self._resolve_target_exit(ped)
        return get_exit_midpoint(ex) if ex is not None else None

    def compute_driving_force(self, ped: PedestrianState, goal: Optional[Point]) -> Tuple[float, float]:
        """Compute Helbing driving force F_drive = (v_des * e_goal - v) / tau."""
        if goal is None:
            return (-ped.velocity.vx / self.config.relaxation_time_s,
                    -ped.velocity.vy / self.config.relaxation_time_s)
        dx = float(goal.x) - float(ped.position.x)
        dy = float(goal.y) - float(ped.position.y)
        dist = math.hypot(dx, dy)
        if dist <= 1e-9:
            return 0.0, 0.0
        v_des = float(ped.preferred_speed or self.config.desired_speed_mps)
        des_vx = v_des * (dx / dist)
        des_vy = v_des * (dy / dist)
        return (
            (des_vx - float(ped.velocity.vx)) / self.config.relaxation_time_s,
            (des_vy - float(ped.velocity.vy)) / self.config.relaxation_time_s,
        )

    def compute_pedestrian_repulsion(
        self,
        ped: PedestrianState,
        active_peds: Sequence[PedestrianState],
    ) -> Tuple[float, float]:
        """Compute repulsive social + contact force from nearby active pedestrians."""
        fx, fy = 0.0, 0.0
        px, py = float(ped.position.x), float(ped.position.y)
        r_i = float(ped.radius)
        a_ped = self.config.ped_interaction_strength
        b_ped = self.config.ped_interaction_range_m
        k_body = self.config.ped_body_stiffness
        cutoff = self.config.ped_cutoff_distance_m

        for other in active_peds:
            if other.id == ped.id:
                continue
            dx = px - float(other.position.x)
            dy = py - float(other.position.y)
            dist = math.hypot(dx, dy)
            if dist > cutoff:
                continue
            if dist <= 1e-6:
                angle = self._rng.uniform(0.0, 2.0 * math.pi)
                nx, ny = math.cos(angle), math.sin(angle)
                dist = 1e-6
            else:
                nx, ny = dx / dist, dy / dist
            r_ij = r_i + float(other.radius)
            overlap = r_ij - dist
            exp_arg = max(-30.0, min(10.0, overlap / b_ped))
            mag = a_ped * math.exp(exp_arg)
            if overlap > 0.0:
                mag += k_body * overlap
            fx += mag * nx
            fy += mag * ny
        return fx, fy

    def compute_wall_obstacle_repulsion(self, ped: PedestrianState) -> Tuple[float, float]:
        """Compute repulsive force away from building walls and static obstacles."""
        fx, fy = 0.0, 0.0
        px, py = float(ped.position.x), float(ped.position.y)
        r_i = float(ped.radius)
        a_wall = self.config.wall_interaction_strength
        b_wall = self.config.wall_interaction_range_m
        cutoff = self.config.wall_cutoff_distance_m

        for wall in self.building.walls:
            cx, cy, dist = _closest_point_on_segment(px, py, wall.segment)
            if dist > cutoff:
                continue
            dx, dy = px - cx, py - cy
            if dist <= 1e-6:
                continue
            nx, ny = dx / dist, dy / dist
            overlap = r_i - dist
            exp_arg = max(-30.0, min(10.0, overlap / b_wall))
            mag = a_wall * math.exp(exp_arg) + (self.config.ped_body_stiffness * max(0.0, overlap))
            fx += mag * nx
            fy += mag * ny

        for obs in self.building.obstacles:
            cx, cy, dist = _closest_point_on_rect(px, py, obs.bounds)
            if dist > cutoff:
                continue
            dx, dy = px - cx, py - cy
            if dist <= 1e-6:
                continue
            nx, ny = dx / dist, dy / dist
            overlap = r_i - dist
            exp_arg = max(-30.0, min(10.0, overlap / b_wall))
            mag = a_wall * math.exp(exp_arg) + (self.config.ped_body_stiffness * max(0.0, overlap))
            fx += mag * nx
            fy += mag * ny

        return fx, fy

    def is_finished(self) -> bool:
        """Return True when all pedestrians have evacuated or max_steps is reached."""
        if self._step_count >= self.config.max_steps:
            return True
        return all(not self._is_active(p) for p in self._pedestrians)

    def step(self) -> int:
        """Advance all active pedestrians by one SFM timestep. Returns count of active agents stepped."""
        if self.is_finished():
            return 0

        from genevac.environment.geometry import Point
        from genevac.pedestrian.models import PedestrianStatus, Velocity2D
        from genevac.simulation.movement import (
            check_collision,
            detect_exit_crossing,
            get_exit_midpoint,
            is_position_in_walkable_space,
        )

        dt = self.config.dt_s
        active_peds = [p for p in self._pedestrians if self._is_active(p)]
        if not active_peds:
            return 0

        # Compute forces synchronously from state at time t
        proposals: Dict[str, Tuple[Any, Any, Optional[Any]]] = {}
        for ped in active_peds:
            goal = self._current_goal_point(ped)
            f_dx, f_dy = self.compute_driving_force(ped, goal)
            f_px, f_py = self.compute_pedestrian_repulsion(ped, active_peds)
            f_wx, f_wy = self.compute_wall_obstacle_repulsion(ped)

            ax = f_dx + f_px + f_wx
            ay = f_dy + f_py + f_wy
            a_mag = math.hypot(ax, ay)
            if a_mag > self.config.max_accel_mps2 and a_mag > 1e-9:
                scale = self.config.max_accel_mps2 / a_mag
                ax *= scale
                ay *= scale

            vx = float(ped.velocity.vx) + ax * dt
            vy = float(ped.velocity.vy) + ay * dt
            speed = math.hypot(vx, vy)
            if speed > self.config.max_speed_mps and speed > 1e-9:
                scale = self.config.max_speed_mps / speed
                vx *= scale
                vy *= scale

            nx = float(ped.position.x) + vx * dt
            ny = float(ped.position.y) + vy * dt
            target_exit = self._resolve_target_exit(ped)
            proposals[ped.id] = (Point(nx, ny), Velocity2D(vx, vy), target_exit)

        self._step_count += 1
        self._current_time = round(self._step_count * dt, 6)

        # Apply proposals with authoritative exit-crossing and wall/obstacle collision guards
        for ped in active_peds:
            self._active_ped_steps += 1
            prev_pos = ped.position
            next_pos, next_vel, target_exit = proposals[ped.id]

            # 1. Check exit crossing first
            evacuated = False
            if target_exit is not None and target_exit.is_open:
                ex_mid = get_exit_midpoint(target_exit)
                crossed, cross_pt = detect_exit_crossing(prev_pos, next_pos, ped.radius, target_exit)
                if crossed or (
                    math.hypot(next_pos.x - ex_mid.x, next_pos.y - ex_mid.y) <= max(ped.radius + 0.25, 0.55)
                ):
                    ped.position = cross_pt if cross_pt is not None else ex_mid
                    ped.velocity = Velocity2D(0.0, 0.0)
                    ped.status = PedestrianStatus.EVACUATED
                    self._exit_events.append((ped.id, self._current_time))
                    evacuated = True

            if not evacuated:
                # 2. Enforce authoritative wall/obstacle/walkable constraints
                valid_move = (
                    is_position_in_walkable_space(next_pos, ped.radius, self.building, target_exit)
                    and not check_collision(prev_pos, next_pos, ped.radius, self.building, target_exit)
                )
                if valid_move:
                    ped.position = next_pos
                    ped.velocity = next_vel
                else:
                    self._wall_obstacle_violations += 1
                    # Try axis-aligned sliding along wall/obstacle before stopping
                    cand_x = Point(next_pos.x, prev_pos.y)
                    cand_y = Point(prev_pos.x, next_pos.y)
                    if is_position_in_walkable_space(cand_x, ped.radius, self.building, target_exit) and not check_collision(
                        prev_pos, cand_x, ped.radius, self.building, target_exit
                    ):
                        ped.position = cand_x
                        ped.velocity = Velocity2D(next_vel.vx, 0.0)
                    elif is_position_in_walkable_space(cand_y, ped.radius, self.building, target_exit) and not check_collision(
                        prev_pos, cand_y, ped.radius, self.building, target_exit
                    ):
                        ped.position = cand_y
                        ped.velocity = Velocity2D(0.0, next_vel.vy)
                    else:
                        ped.velocity = Velocity2D(0.0, 0.0)

            self._record_observation(ped)

        # Count pedestrian-pedestrian overlap collisions among remaining active agents
        still_active = [p for p in self._pedestrians if self._is_active(p)]
        for i in range(len(still_active)):
            pi = still_active[i]
            for j in range(i + 1, len(still_active)):
                pj = still_active[j]
                d = math.hypot(pi.position.x - pj.position.x, pi.position.y - pj.position.y)
                if d < (pi.radius + pj.radius) - 1e-3:
                    self._collision_events += 1

        self._record_density()
        return len(active_peds)

    def run(self) -> SFMEvacuationMetrics:
        """Run SFM simulation until all pedestrians evacuate or max_steps is reached."""
        while not self.is_finished():
            self.step()
        return self.get_metrics()

    @property
    def pedestrians(self) -> Tuple[Any, ...]:
        return tuple(self._pedestrians)

    @property
    def trajectories(self) -> Dict[str, Tuple[TrajectoryObservation, ...]]:
        return {aid: tuple(seq) for aid, seq in self._trajectories.items()}

    def get_metrics(self) -> SFMEvacuationMetrics:
        """Compute structured evacuation metrics using genevac.metrics utilities."""
        population = len(self._pedestrians)
        evac_times = calculate_agent_evacuation_times(self._exit_events)
        evacuated_count = sum(1 for p in self._pedestrians if self._is_evacuated(p))
        remaining_count = population - evacuated_count
        total_time = calculate_clearance_time(self._step_count, self.config.dt_s)
        mean_evac = (
            sum(evac_times.values()) / len(evac_times) if evac_times else None
        )
        throughput = (
            calculate_exit_throughput(evacuated_count, total_time)
            if total_time > 0.0
            else 0.0
        )
        avg_density = (
            sum(self._density_series) / len(self._density_series)
            if self._density_series
            else 0.0
        )
        peak_density = max(self._density_series) if self._density_series else 0.0
        collision_rate = (
            self._collision_events / self._active_ped_steps
            if self._active_ped_steps > 0
            else 0.0
        )
        if remaining_count == 0 and population > 0:
            term_reason = "evacuation_completed"
        elif self._step_count >= self.config.max_steps:
            term_reason = "max_steps_reached"
        else:
            term_reason = "stopped"

        return SFMEvacuationMetrics(
            layout_id=self.building.id,
            seed=self.seed,
            population=population,
            evacuated_count=evacuated_count,
            remaining_count=remaining_count,
            total_steps=self._step_count,
            total_evacuation_time_s=total_time,
            individual_evacuation_times=evac_times,
            mean_evacuation_time_s=mean_evac,
            throughput_ped_per_s=throughput,
            average_density_ped_per_m2=avg_density,
            peak_density_ped_per_m2=peak_density,
            collision_events=self._collision_events,
            collision_rate_per_ped_step=collision_rate,
            wall_obstacle_violations=self._wall_obstacle_violations,
            termination_reason=term_reason,
            config=asdict(self.config),
        )


def spawn_sfm_population(
    building: Any,
    count: int,
    *,
    seed: int = 42,
    config: Optional[SFMConfig] = None,
) -> List[Any]:
    """Deterministically spawn ``count`` valid, non-overlapping pedestrians inside ``building``."""
    from genevac.environment.geometry import Point
    from genevac.pedestrian.models import PedestrianState, Velocity2D
    from genevac.simulation.movement import get_exit_midpoint, is_position_in_walkable_space

    cfg = config if config is not None else SFMConfig()
    rng = random.Random(seed)
    open_exits = [ex for ex in building.exits if ex.is_open]
    if not open_exits:
        raise ValueError(f"Building '{building.id}' has no open exits")

    peds: List[PedestrianState] = []
    radius = cfg.pedestrian_radius_m
    margin = radius + 0.35
    max_attempts = max(200, count * 80)

    for attempt in range(max_attempts):
        if len(peds) >= count:
            break
        area = rng.choice(building.walkable_areas)
        b = area.bounds
        if b.width <= 2 * margin or b.height <= 2 * margin:
            continue
        x = rng.uniform(b.left + margin, b.right - margin)
        y = rng.uniform(b.top + margin, b.bottom - margin)
        pt = Point(x, y)
        if not is_position_in_walkable_space(pt, radius, building, None):
            continue
        if any(math.hypot(pt.x - other.position.x, pt.y - other.position.y) < 2.2 * radius for other in peds):
            continue
        nearest_exit = min(
            open_exits,
            key=lambda ex: math.hypot(get_exit_midpoint(ex).x - x, get_exit_midpoint(ex).y - y),
        )
        peds.append(
            PedestrianState(
                id=f"sfm_p{len(peds) + 1}",
                position=pt,
                velocity=Velocity2D(0.0, 0.0),
                preferred_speed=cfg.desired_speed_mps,
                radius=radius,
                target_exit_id=nearest_exit.id,
                current_area_id=area.id,
            )
        )

    if len(peds) < count:
        raise RuntimeError(
            f"Could only spawn {len(peds)}/{count} valid pedestrians in building '{building.id}'"
        )
    return peds


def run_sfm_benchmark(
    layouts: Sequence[Building],
    seeds: Sequence[int],
    *,
    population_size: int = 12,
    config: Optional[SFMConfig] = None,
    output_json: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Execute SFM across multiple Building layouts and population seeds and save structured JSON."""
    cfg = config if config is not None else SFMConfig()
    runs: List[Dict[str, Any]] = []
    for building in layouts:
        for seed in seeds:
            peds = spawn_sfm_population(building, population_size, seed=seed, config=cfg)
            sim = SocialForceEvacuationBaseline(building, peds, config=cfg, seed=seed)
            metrics = sim.run()
            runs.append(metrics.to_dict())

    report: Dict[str, Any] = {
        "baseline": "SocialForceEvacuationBaseline",
        "config": asdict(cfg),
        "population_size": population_size,
        "layout_ids": [b.id for b in layouts],
        "seeds": list(seeds),
        "total_runs": len(runs),
        "runs": runs,
    }
    if output_json is not None:
        dest = Path(output_json)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


__all__ = [
    "SFMConfig",
    "SFMEvacuationMetrics",
    "SocialForceEvacuationBaseline",
    "spawn_sfm_population",
    "run_sfm_benchmark",
]
