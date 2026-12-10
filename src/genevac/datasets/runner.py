"""Simulation run executor for GenEvac datasets.

Coordinates:
- Layout instantiation via Phase 1 generators
- Population generation via Phase 2 generator
- SimulationEngine execution loop with observation streaming
- Explicit termination classification distinguishing execution success from evacuation rate
- Synthesis of spawn and evacuation lifecycle events
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Optional

from genevac.datasets.config import PlannedRunSpec
from genevac.datasets.recorder import EventStreamWriter, TrajectoryStreamWriter
from genevac.environment.generation import (
    BottleneckConfig,
    BottleneckGenerator,
    CorridorNetworkConfig,
    CorridorNetworkGenerator,
    EvacuationReachabilityValidator,
    LayoutParameterSampler,
    MultiRoomConfig,
    MultiRoomGenerator,
    OpenHallConfig,
    OpenHallGenerator,
)
from genevac.environment.models import Building
from genevac.environment.serialization import building_to_dict
from genevac.experiments.scenario import RunStatus, TerminationReason
from genevac.pedestrian.models import PedestrianStatus
from genevac.population import (
    AgentAttributeDistribution,
    ExitAssignmentStrategy,
    PlacementStrategy,
    PopulationConfig,
    PopulationGenerator,
    PopulationValidator,
    SpawnRegionConfig,
)
from genevac.simulation.engine import SimulationEngine


def create_building_for_spec(spec: PlannedRunSpec) -> Building:
    """Generate a valid Building instance for the specified layout variant and seed."""
    family = spec.layout.family.lower()
    if family == "multiroom":
        family = "multi_room"

    params, configured_ranges = LayoutParameterSampler.sample(
        family=family,
        params=spec.layout.parameters,
        seed=spec.env_seed,
    )
    if "building_id" not in params:
        params["building_id"] = f"bldg_{family}_{spec.layout.variant_name}_s{spec.env_seed}"

    if family == "bottleneck":
        cfg = BottleneckConfig(**params)
        gen = BottleneckGenerator()
        res = gen.generate(cfg, seed=spec.env_seed)
    elif family == "open_hall":
        cfg = OpenHallConfig(**params)
        gen = OpenHallGenerator()
        res = gen.generate(cfg, seed=spec.env_seed)
    elif family == "corridor_network":
        cfg = CorridorNetworkConfig(**params)
        gen = CorridorNetworkGenerator()
        res = gen.generate(cfg, seed=spec.env_seed)
    elif family in ("multi_room", "multiroom"):
        cfg = MultiRoomConfig(**params)
        gen = MultiRoomGenerator()
        res = gen.generate(cfg, seed=spec.env_seed)
    else:
        raise ValueError(f"Unsupported layout family: '{family}'")

    if not res.success:
        raise ValueError(f"Environment generation invalid: {res.errors}")
    reach_report = EvacuationReachabilityValidator.validate_building(res.building)
    if not reach_report.is_reachable:
        raise ValueError(f"Building evacuation reachability validation failed: {reach_report.errors}")

    if configured_ranges and res.building is not None:
        res.building.metadata["_configured_ranges"] = {
            k: (v.to_dict() if hasattr(v, "to_dict") else list(v) if isinstance(v, (tuple, list)) else v)
            for k, v in configured_ranges.items()
        }

    return res.building


def create_population_for_spec(spec: PlannedRunSpec, building: Building):
    """Generate a valid pedestrian population for the specified building and seed."""
    pop_spec = spec.population

    # Build attribute distribution if specified
    attr_dist = None
    if pop_spec.attribute_profile:
        attr_dist = AgentAttributeDistribution(**pop_spec.attribute_profile)

    # Build spawn region config if specified (defaults to empty SpawnRegionConfig for whole building)
    region_cfg = SpawnRegionConfig(**pop_spec.spawn_region) if pop_spec.spawn_region else SpawnRegionConfig()

    pop_cfg = PopulationConfig(
        count=pop_spec.count,
        placement_strategy=PlacementStrategy(pop_spec.placement_strategy),
        exit_strategy=ExitAssignmentStrategy(pop_spec.exit_strategy),
        specific_exit_id=pop_spec.specific_exit_id,
        attributes=attr_dist or AgentAttributeDistribution(),
        region=region_cfg,
        clearance_margin=pop_spec.clearance_margin,
        inter_agent_buffer=pop_spec.inter_agent_buffer,
        id_prefix=pop_spec.id_prefix,
        seed=spec.pop_seed,
    )

    gen = PopulationGenerator()
    res = gen.generate(building=building, config=pop_cfg, seed=spec.pop_seed)
    if not res.success:
        raise ValueError(f"Population generation failed: {res.errors}")
    val_errors = PopulationValidator.validate_cohort(res.cohort, building, pop_cfg)
    if val_errors:
        raise ValueError(f"Population cohort validation failed: {val_errors}")
    return res.cohort


class SimulationRunExecutor:
    """Executes a single planned run, streaming trajectories and events into a staging directory."""

    @classmethod
    def execute(
        cls,
        spec: PlannedRunSpec,
        staging_dir: Path,
        building: Optional[Building] = None,
    ) -> dict[str, Any]:
        """Execute simulation run, writing trajectories.jsonl, events.jsonl, and summary.json."""
        start_wall_time = time.time()
        staging_dir.mkdir(parents=True, exist_ok=True)

        traj_file = staging_dir / "trajectories.jsonl"
        event_file = staging_dir / "events.jsonl"
        summary_file = staging_dir / "summary.json"

        # 1. Environment and population setup
        active_building = building or create_building_for_spec(spec)
        pedestrians = create_population_for_spec(spec, active_building)
        initial_count = len(pedestrians)

        # 2. Simulation engine setup
        engine = SimulationEngine(
            building=active_building,
            registry=pedestrians,
            dt=spec.dt,
            observation_interval=spec.observation_interval,
            block_unassigned_exits=True,
        )

        # 3. Stream initialization
        with open(traj_file, "w", encoding="utf-8") as f_traj, open(event_file, "w", encoding="utf-8") as f_evt:
            traj_writer = TrajectoryStreamWriter(f_traj, run_id=spec.run_id)
            evt_writer = EventStreamWriter(f_evt, run_id=spec.run_id)

            # Record initial t=0 state
            init_snapshot = engine.latest_snapshot or engine.get_snapshot()
            traj_writer.record_snapshot(init_snapshot)

            # Record initial spawn events for all agents
            for ped in engine.registry:
                evt_writer.record_synthesized_event(
                    step=0,
                    timestamp=0.0,
                    event_type="spawn",
                    pedestrian_id=ped.id,
                    details={
                        "initial_x": round(ped.position.x, 6),
                        "initial_y": round(ped.position.y, 6),
                        "radius": round(ped.radius, 4),
                        "preferred_speed": round(getattr(ped, "preferred_speed", 1.2), 4),
                        "target_exit_id": ped.target_exit_id,
                    },
                )

            # Track status transitions to synthesize evacuation boundary events
            prev_statuses: dict[str, PedestrianStatus] = {ped.id: ped.status for ped in engine.registry}
            first_evac_time: Optional[float] = None
            last_evac_time: Optional[float] = None
            evacuation_times: list[float] = []

            # Stall detector state
            stop_cond = spec.stopping_condition
            stall_active_positions: dict[str, tuple[float, float]] = {}
            stall_last_eval_time = 0.0
            stall_last_evac_count = 0

            execution_status = RunStatus.SUCCESS
            termination_reason = TerminationReason.COMPLETED
            termination_detail = "all_terminal"

            # Zero population fast-path
            if initial_count == 0:
                execution_status = RunStatus.SUCCESS
                termination_reason = TerminationReason.COMPLETED
                termination_detail = "all_terminal"
            else:
                # 4. Stepping loop
                try:
                    while True:
                        cur_step = engine.clock.step_count
                        cur_time = engine.clock.timestamp

                        # Check natural termination: no active agents remaining
                        if engine.registry.active_count == 0:
                            execution_status = RunStatus.SUCCESS
                            termination_reason = TerminationReason.COMPLETED
                            termination_detail = "all_terminal"
                            break

                        # Check max steps budget
                        if cur_step >= stop_cond.max_steps:
                            execution_status = RunStatus.PARTIAL
                            termination_reason = TerminationReason.MAX_STEPS_REACHED
                            termination_detail = "max_steps"
                            break

                        # Check max duration budget
                        if cur_time >= stop_cond.max_duration_sec:
                            execution_status = RunStatus.PARTIAL
                            termination_reason = TerminationReason.STOPPED_EARLY
                            termination_detail = "max_duration"
                            break

                        # Check stall detection (if enabled)
                        if stop_cond.enable_stall_detection:
                            if (cur_time - stall_last_eval_time) >= stop_cond.stall_window_sec:
                                # Evaluate stall over window
                                delta_evac = engine.registry.evacuated_count - stall_last_evac_count
                                max_disp = 0.0
                                for ped in engine.registry.get_active():
                                    prev_p = stall_active_positions.get(ped.id, (ped.position.x, ped.position.y))
                                    disp = math.hypot(ped.position.x - prev_p[0], ped.position.y - prev_p[1])
                                    if disp > max_disp:
                                        max_disp = disp

                                if delta_evac == 0 and max_disp < stop_cond.stall_displacement_threshold:
                                    execution_status = RunStatus.PARTIAL
                                    termination_reason = TerminationReason.STOPPED_EARLY
                                    termination_detail = "stall"
                                    break

                                # Reset stall evaluation window
                                stall_last_eval_time = cur_time
                                stall_last_evac_count = engine.registry.evacuated_count
                                stall_active_positions = {
                                    p.id: (p.position.x, p.position.y) for p in engine.registry.get_active()
                                }

                        # Execute scenario dynamic actions (e.g. exit closure)
                        for action in spec.scenario_actions:
                            act_type = action.get("type")
                            act_time = action.get("at_time", 0.0)
                            if act_type == "close_exit" and cur_time >= act_time:
                                ex_id = action.get("exit_id")
                                if ex_id:
                                    engine.close_exit(ex_id)

                        # Advance simulation step (dt)
                        snapshot = engine.step()

                        # Ingest native events emitted during step
                        for native_evt in engine.latest_events:
                            evt_writer.record_native_event(native_evt)

                        # Ingest status transitions
                        for ped in engine.registry:
                            old_st = prev_statuses[ped.id]
                            new_st = ped.status
                            if old_st != new_st:
                                prev_statuses[ped.id] = new_st
                                if new_st == PedestrianStatus.EVACUATED:
                                    evac_t = engine.clock.timestamp
                                    evacuation_times.append(evac_t)
                                    if first_evac_time is None:
                                        first_evac_time = evac_t
                                    last_evac_time = evac_t
                                    evt_writer.record_synthesized_event(
                                        step=engine.clock.step_count,
                                        timestamp=evac_t,
                                        event_type="evacuated",
                                        pedestrian_id=ped.id,
                                        details={"exit_id": ped.target_exit_id, "evacuation_time": evac_t},
                                    )

                        # Stream observation snapshot if observation tick
                        if snapshot is not None:
                            traj_writer.record_snapshot(snapshot)

                except Exception as sim_err:
                    execution_status = RunStatus.FAILED
                    termination_reason = TerminationReason.ERROR
                    termination_detail = f"simulation_error: {sim_err}"

                # 5. Record final observation snapshot if termination occurred between observation ticks
                if execution_status != RunStatus.FAILED and traj_writer.last_recorded_step < engine.clock.step_count:
                    final_snapshot = engine.get_snapshot()
                    traj_writer.record_snapshot(final_snapshot, is_final=True)

        # 6. Compute summary metrics and population breakdown
        final_evacuated = engine.registry.evacuated_count
        final_blocked = engine.registry.blocked_count
        final_active = engine.registry.active_count
        final_inactive = engine.registry.inactive_count

        evac_rate = (100.0 * final_evacuated / initial_count) if initial_count > 0 else 0.0
        is_full = (final_evacuated == initial_count) and (initial_count > 0)
        mean_evac_time = (sum(evacuation_times) / len(evacuation_times)) if evacuation_times else None

        wall_duration = time.time() - start_wall_time

        summary_dict = {
            "run_id": spec.run_id,
            "full_spec_fingerprint": spec.full_spec_fingerprint,
            "specification": spec.to_dict(),
            "execution": {
                "status": execution_status.value,
                "termination_reason": termination_reason.value,
                "termination_detail": termination_detail,
                "step_count": engine.clock.step_count,
                "sim_duration_sec": engine.clock.timestamp,
                "wall_clock_time_sec": round(wall_duration, 4),
            },
            "population_summary": {
                "initial_count": initial_count,
                "evacuated_count": final_evacuated,
                "blocked_count": final_blocked,
                "active_count": final_active,
                "inactive_count": final_inactive,
            },
            "evacuation_outcome": {
                "evacuation_rate_pct": round(evac_rate, 4),
                "is_full_evacuation": is_full,
                "first_evacuation_time_sec": round(first_evac_time, 4) if first_evac_time is not None else None,
                "last_evacuation_time_sec": round(last_evac_time, 4) if last_evac_time is not None else None,
                "mean_evacuation_time_sec": round(mean_evac_time, 4) if mean_evac_time is not None else None,
            },
            "artifacts": {
                "trajectories": "trajectories.jsonl",
                "events": "events.jsonl",
            },
        }

        with open(summary_file, "w", encoding="utf-8") as f_sum:
            json.dump(summary_dict, f_sum, indent=2, sort_keys=True)

        return summary_dict
