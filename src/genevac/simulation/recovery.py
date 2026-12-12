"""Crowd recovery: stall detection, side-stepping and dynamic exit rebalancing.

The base movement step (``advance_population_step``) assigns every pedestrian one exit and one
route at spawn time and, when a pedestrian cannot move, declares it permanently BLOCKED. In dense
crowds a single blocked pedestrian then acts as a wall and the jam spreads backwards.

``CrowdRecovery`` sits *around* that step (it never changes walls, exits or the kinematics) and:

1. Revives pedestrians that were blocked only by congestion (up to ``max_revives`` times).
2. Detects stalled pedestrians and alternately side-steps them or replans their route.
3. Periodically rebalances exit choice using straight-line distance plus the load (number of
   active pedestrians already heading there) of every open exit, so a nearby exit is used
   before a distant queue.
4. Gives up (permanent BLOCKED) only after a long stall with many failed recoveries.

It is deterministic: no random numbers, pedestrians are processed in ID order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from genevac.environment.geometry import Point
from genevac.environment.models import Building
from genevac.pedestrian.models import PedestrianState, PedestrianStatus, Velocity2D
from genevac.simulation.movement import (
    check_collision,
    generate_deterministic_route,
    get_exit_midpoint,
    is_position_in_walkable_space,
)


@dataclass(frozen=True)
class RecoveryConfig:
    """Tunable parameters of the crowd-recovery layer."""

    stall_steps: int = 10  # consecutive near-zero-motion steps before a recovery action
    stall_min_progress_m: float = 0.35  # net progress required per stall window
    action_cooldown_steps: int = 10  # minimum steps between two actions on one pedestrian
    sidestep_m: float = 0.9  # lateral side-step distance
    max_revives: int = 12  # congestion-blocked pedestrians revived at most this often
    give_up_stall_steps: int = 400  # long stall (40 s at dt=0.1) before permanent BLOCKED
    give_up_actions: int = 10  # ... and only after this many failed recovery actions
    rebalance_period_steps: int = 20  # each pedestrian reconsiders its exit this often
    rebalance_min_gain_m: float = 2.5  # cost gain needed to switch exit (hysteresis)
    rebalance_min_exit_dist_m: float = 3.0  # do not switch when already this close to exit
    load_weight_m: float = 0.35  # metres of "cost" per pedestrian already heading to an exit
    meter_doors: bool = True  # queue discipline: admit pedestrians to a narrow door a few at a time
    door_zone_radius_m: float = 1.3  # pedestrians inside this radius of a door count as "in the door"
    door_band_m: float = 3.2  # pedestrians between zone radius and this distance wait their turn
    door_abreast_m: float = 0.7  # lateral space per pedestrian when estimating door capacity
    meter_gaps: bool = True  # also meter narrow gaps between an obstacle and a wall or another obstacle
    gap_max_m: float = 1.8  # gaps narrower than this are metered like doors
    gap_body_m: float = 0.3  # width lost to body clearance when estimating gap capacity
    gap_path_m: float = 0.6  # a route passing this close to a gap's centre "uses" the gap
    gap_trigger_stall_steps: int = 10  # a gap is metered only after someone in it stalled this long
    gap_arm_steps: int = 150  # ... and stays metered this many steps after the last such stall


@dataclass
class _PedRecovery:
    last_pos: Optional[Point] = None
    stall: int = 0
    last_action_step: int = -10_000
    actions: int = 0
    revives: int = 0
    escape_pts: list = field(default_factory=list)
    anchor_pos: Optional[Point] = None
    anchor_step: int = 0


@dataclass
class RecoveryStats:
    revived: int = 0
    sidesteps: int = 0
    replans: int = 0
    exit_switches: int = 0
    gave_up: int = 0
    per_exit_switches: Dict[str, int] = field(default_factory=dict)


RouteFn = Callable[..., List[Point]]


class CrowdRecovery:
    """Stateful stall-recovery and exit-rebalancing layer for one simulation run."""

    def __init__(
        self,
        building: Building,
        config: Optional[RecoveryConfig] = None,
        route_fn: Optional[RouteFn] = None,
    ) -> None:
        self.building = building
        self.config = config or RecoveryConfig()
        self._route_fn: RouteFn = route_fn or generate_deterministic_route
        self._state: Dict[str, _PedRecovery] = {}
        self.stats = RecoveryStats()
        self._portals = self._build_portals()
        self._last_hold: set = set()
        self._step = 0
        self._gap_armed_until: Dict[int, int] = {}

    # ------------------------------------------------------------------ door metering
    def _build_portals(self):
        """(midpoint, capacity, is_gap) for every doorway, exit and narrow obstacle gap."""
        from genevac.simulation.movement import get_doorway_midpoint

        cfg = self.config
        portals = []
        for door in getattr(self.building, "doorways", []) or []:
            cap = max(1, int(door.width / cfg.door_abreast_m + 0.5))
            portals.append((get_doorway_midpoint(door), cap, False))
        for ex in self.building.exits:
            cap = max(1, int(ex.width / cfg.door_abreast_m + 0.5))
            portals.append((get_exit_midpoint(ex), cap, False))
        if cfg.meter_gaps:
            for mid, width in obstacle_gaps(self.building, cfg.gap_max_m):
                eff = max(0.0, width - cfg.gap_body_m)
                cap = max(1, int(eff / cfg.door_abreast_m + 0.5))
                portals.append((mid, cap, True))
        return portals

    def _uses_portal(self, p: PedestrianState, mid: Point, is_gap: bool) -> bool:
        if not is_gap:
            return any(math.hypot(w.x - mid.x, w.y - mid.y) < 0.8 for w in p.waypoints)
        pts = [p.position, *list(p.waypoints)[:2]]
        return any(
            _seg_point_dist(a, b, mid) < self.config.gap_path_m for a, b in zip(pts, pts[1:])
        )

    def hold_ids(self, pedestrians: Iterable[PedestrianState]) -> set:
        """Pedestrians that must wait this step so a narrow door is not pressed by a crowd."""
        cfg = self.config
        if not cfg.meter_doors or not self._portals:
            return set()
        active = [p for p in pedestrians if p.status == PedestrianStatus.ACTIVE]
        hold: set = set()
        for idx, (mid, cap, is_gap) in enumerate(self._portals):
            in_zone = 0
            band = []
            jammed = False
            for p in active:
                d = math.hypot(p.position.x - mid.x, p.position.y - mid.y)
                if d <= cfg.door_zone_radius_m:
                    in_zone += 1
                    st = self._state.get(p.id)
                    if st is not None and st.stall >= cfg.gap_trigger_stall_steps:
                        jammed = True
                elif d <= cfg.door_band_m and self._uses_portal(p, mid, is_gap):
                    band.append((d, p.id))
            if is_gap:
                # gaps are metered adaptively: only once a jam has formed in them
                if jammed:
                    self._gap_armed_until[idx] = self._step + cfg.gap_arm_steps
                if self._step > self._gap_armed_until.get(idx, -1):
                    continue
            band.sort()
            allowed = max(0, cap - in_zone)
            for _, pid in band[allowed:]:
                hold.add(pid)
        self._last_hold = hold
        return hold

    # ------------------------------------------------------------------ helpers
    def _open_exits(self):
        return [ex for ex in self.building.exits if ex.is_open]

    def _try_route(self, ped: PedestrianState, exit_id: str) -> Optional[List[Point]]:
        try:
            route = self._route_fn(
                self.building,
                ped.position,
                ped.current_area_id,
                exit_id,
                radius=ped.radius,
            )
        except Exception:
            return None
        return list(route) if route else None

    def _exit_costs(self, ped: PedestrianState, loads: Dict[str, int]) -> Dict[str, float]:
        costs: Dict[str, float] = {}
        for ex in self._open_exits():
            mid = get_exit_midpoint(ex)
            d = math.hypot(mid.x - ped.position.x, mid.y - ped.position.y)
            costs[ex.id] = d + self.config.load_weight_m * loads.get(ex.id, 0)
        return costs

    def _sidestep(self, ped: PedestrianState, st: _PedRecovery) -> bool:
        """Insert a lateral waypoint relative to the heading; alternate sides on repeats."""
        if ped.waypoints:
            tx, ty = ped.waypoints[0].x - ped.position.x, ped.waypoints[0].y - ped.position.y
        else:
            return False
        n = math.hypot(tx, ty)
        if n < 1e-6:
            return False
        ux, uy = tx / n, ty / n
        first_side = 1.0 if (st.actions // 2) % 2 == 0 else -1.0
        for side in (first_side, -first_side):
            for dist in (self.config.sidestep_m, self.config.sidestep_m * 0.5):
                cand = Point(
                    ped.position.x + (-uy) * side * dist + ux * 0.3,
                    ped.position.y + ux * side * dist + uy * 0.3,
                )
                if is_position_in_walkable_space(cand, ped.radius, self.building, None):
                    ped.waypoints.insert(0, cand)
                    self.stats.sidesteps += 1
                    return True
        return False

    def _escape(self, ped: PedestrianState) -> bool:
        """Step out of a pocket: pick the nearest nearby point from which the next waypoint is
        directly reachable (collision-free) and walk there first."""
        if not ped.waypoints:
            return False
        wp = ped.waypoints[0]
        ex = self.building.get_exit(ped.target_exit_id) if ped.target_exit_id else None
        for r in (0.5, 0.8, 1.2, 1.6, 2.2):
            best: Optional[Point] = None
            best_d = float("inf")
            for k in range(16):
                a = 2.0 * math.pi * k / 16.0
                cand = Point(ped.position.x + r * math.cos(a), ped.position.y + r * math.sin(a))
                if not is_position_in_walkable_space(cand, ped.radius, self.building, None):
                    continue
                if check_collision(ped.position, cand, ped.radius, self.building, target_exit=ex):
                    continue
                if check_collision(cand, wp, ped.radius, self.building, target_exit=ex):
                    continue
                d = math.hypot(wp.x - cand.x, wp.y - cand.y)
                if d < best_d:
                    best, best_d = cand, d
            if best is not None:
                st = self._state.setdefault(ped.id, _PedRecovery())
                for old in st.escape_pts:
                    if old in ped.waypoints:
                        ped.waypoints.remove(old)
                st.escape_pts = [best]
                ped.waypoints.insert(0, best)
                self.stats.sidesteps += 1
                return True
        return False

    def _replan(self, ped: PedestrianState, loads: Dict[str, int]) -> bool:
        """Replan to the cheapest reachable open exit (current exit included)."""
        costs = self._exit_costs(ped, loads)
        for ex_id in sorted(costs, key=costs.get):
            route = self._try_route(ped, ex_id)
            if route:
                if ex_id != ped.target_exit_id:
                    self._count_switch(ex_id)
                ped.target_exit_id = ex_id
                ped.waypoints = route
                self.stats.replans += 1
                return True
        return False

    def _count_switch(self, exit_id: str) -> None:
        self.stats.exit_switches += 1
        self.stats.per_exit_switches[exit_id] = self.stats.per_exit_switches.get(exit_id, 0) + 1

    # ------------------------------------------------------------------ main hook
    def after_step(
        self,
        pedestrians: Iterable[PedestrianState],
        step_index: int,
        newly_blocked: Iterable[PedestrianState] = (),
    ) -> None:
        cfg = self.config
        self._step = step_index
        peds = sorted(pedestrians, key=lambda p: p.id)
        open_ids = {ex.id for ex in self._open_exits()}

        # 1. revive pedestrians blocked only by congestion
        for ped in newly_blocked:
            st = self._state.setdefault(ped.id, _PedRecovery())
            if (
                ped.status == PedestrianStatus.BLOCKED
                and ped.target_exit_id in open_ids
                and st.revives < cfg.max_revives
            ):
                st.revives += 1
                st.stall = cfg.stall_steps  # force an action below
                st.last_action_step = -10_000
                ped.status = PedestrianStatus.ACTIVE
                self.stats.revived += 1

        active = [p for p in peds if p.status == PedestrianStatus.ACTIVE]
        loads: Dict[str, int] = {}
        for p in active:
            if p.target_exit_id:
                loads[p.target_exit_id] = loads.get(p.target_exit_id, 0) + 1

        for ped in active:
            st = self._state.setdefault(ped.id, _PedRecovery())

            # stall tracking (waiting in a door queue is not a stall)
            if ped.id in self._last_hold:
                st.stall = 0
                st.anchor_pos, st.anchor_step = ped.position, step_index
                continue
            # Net displacement over a window (not per step) so jitter back and forth still
            # counts as a stall.
            if st.anchor_pos is None:
                st.anchor_pos, st.anchor_step = ped.position, step_index
            elif step_index - st.anchor_step >= cfg.stall_steps:
                net = math.hypot(ped.position.x - st.anchor_pos.x, ped.position.y - st.anchor_pos.y)
                if net < cfg.stall_min_progress_m:
                    st.stall += cfg.stall_steps
                else:
                    st.stall = 0
                st.anchor_pos, st.anchor_step = ped.position, step_index

            if ped.target_exit_id not in open_ids and open_ids:
                # target closed or missing: choose a new one
                if self._replan(ped, loads):
                    st.stall = 0
                continue

            # 2. stall recovery
            if (
                st.stall >= cfg.stall_steps
                and step_index - st.last_action_step >= cfg.action_cooldown_steps
            ):
                st.last_action_step = step_index
                phase = st.actions % 3
                multi_exit = len(open_ids) > 1
                if phase == 0:
                    if not self._escape(ped):
                        self._sidestep(ped, st)
                elif phase == 1:
                    if not self._sidestep(ped, st):
                        self._escape(ped)
                else:
                    # replans are the most expensive action; same-exit replans only help rarely
                    if multi_exit or st.actions % 6 == 2:
                        self._replan(ped, loads)
                    else:
                        self._escape(ped)
                st.actions += 1
                if st.stall >= cfg.give_up_stall_steps and st.actions >= cfg.give_up_actions:
                    ped.status = PedestrianStatus.BLOCKED
                    ped.velocity = Velocity2D(0.0, 0.0)
                    self.stats.gave_up += 1
                continue

            # 3. exit rebalancing (staggered per pedestrian)
            if (
                len(open_ids) > 1
                and ped.target_exit_id
                and (step_index + _stagger(ped.id)) % cfg.rebalance_period_steps == 0
            ):
                cur_exit = self.building.get_exit(ped.target_exit_id)
                if cur_exit is None:
                    continue
                cur_mid = get_exit_midpoint(cur_exit)
                if math.hypot(cur_mid.x - ped.position.x, cur_mid.y - ped.position.y) < cfg.rebalance_min_exit_dist_m:
                    continue
                costs = self._exit_costs(ped, loads)
                # the pedestrian's own load should not count against its current exit
                costs[ped.target_exit_id] -= cfg.load_weight_m
                best = min(costs, key=costs.get)
                if best != ped.target_exit_id and costs[ped.target_exit_id] - costs[best] >= cfg.rebalance_min_gain_m:
                    route = self._try_route(ped, best)
                    if route:
                        loads[ped.target_exit_id] = max(0, loads.get(ped.target_exit_id, 1) - 1)
                        loads[best] = loads.get(best, 0) + 1
                        ped.target_exit_id = best
                        ped.waypoints = route
                        self._count_switch(best)


def _seg_point_dist(a: Point, b: Point, q: Point) -> float:
    dx, dy = b.x - a.x, b.y - a.y
    L2 = dx * dx + dy * dy
    if L2 < 1e-12:
        return math.hypot(q.x - a.x, q.y - a.y)
    t = max(0.0, min(1.0, ((q.x - a.x) * dx + (q.y - a.y) * dy) / L2))
    return math.hypot(q.x - (a.x + t * dx), q.y - (a.y + t * dy))


def _rect(o):
    b = o.bounds
    if isinstance(b, tuple):
        return b[0], b[1], b[0] + b[2], b[1] + b[3]
    return b.x, b.y, b.x + b.width, b.y + b.height


def obstacle_gaps(building: Building, max_width: float) -> List[Tuple[Point, float]]:
    """Narrow passages (< ``max_width``) beside obstacles: (gap centre, gap width).

    For each obstacle side, the clear distance to the enclosing walkable-area edge or to the facing
    side of another obstacle is measured. Sides that face an open exit or doorway are skipped, since
    that space is an opening and not a passage.
    """
    obs = [_rect(o) for o in (building.obstacles or [])]
    portals = []
    for ex in building.exits:
        portals.append((ex.segment.start, ex.segment.end))
    for d in getattr(building, "doorways", []) or []:
        portals.append((d.segment.start, d.segment.end))

    def edge_has_portal(vertical: bool, line: float, lo: float, hi: float) -> bool:
        for a, b in portals:
            if vertical and abs(a.x - line) < 1e-3 and abs(b.x - line) < 1e-3:
                if min(a.y, b.y) < hi and max(a.y, b.y) > lo:
                    return True
            if not vertical and abs(a.y - line) < 1e-3 and abs(b.y - line) < 1e-3:
                if min(a.x, b.x) < hi and max(a.x, b.x) > lo:
                    return True
        return False

    out: List[Tuple[Point, float]] = []
    for i, (x0, y0, x1, y1) in enumerate(obs):
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        area = next(
            (a for a in building.walkable_areas
             if a.bounds.left <= cx <= a.bounds.right and a.bounds.top <= cy <= a.bounds.bottom),
            None,
        )
        if area is None:
            continue
        ab = area.bounds
        others = [r for j, r in enumerate(obs) if j != i]
        # (direction, own edge, wall coordinate, span lo, span hi, vertical-edge?)
        sides = [
            ("left", x0, ab.left, y0, y1, True),
            ("right", x1, ab.right, y0, y1, True),
            ("up", y0, ab.top, x0, x1, False),
            ("down", y1, ab.bottom, x0, x1, False),
        ]
        for name, edge, wall, lo, hi, vertical in sides:
            sign = -1 if name in ("left", "up") else 1
            barrier, from_wall = wall, True
            for (ox0, oy0, ox1, oy1) in others:
                olo, ohi = (oy0, oy1) if vertical else (ox0, ox1)
                if olo >= hi or ohi <= lo:
                    continue
                face = (ox1 if sign < 0 else ox0) if vertical else (oy1 if sign < 0 else oy0)
                if sign * (face - edge) > 0 and sign * (face - barrier) < 0:
                    barrier, from_wall = face, False
            width = abs(barrier - edge)
            if width <= 1e-6 or width >= max_width:
                continue
            if from_wall and edge_has_portal(vertical, wall, lo, hi):
                continue
            mid_along = (lo + hi) / 2
            mid_across = (edge + barrier) / 2
            m = Point(mid_across, mid_along) if vertical else Point(mid_along, mid_across)
            if all(math.hypot(m.x - q.x, m.y - q.y) > 0.3 for q, _ in out):
                out.append((m, width))
    return out


def _stagger(ped_id: str) -> int:
    """Stable (process-independent) per-pedestrian offset for staggering periodic work."""
    return sum(ord(c) for c in ped_id)
