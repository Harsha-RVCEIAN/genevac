"""Streaming trajectory and event writers for GenEvac datasets.

Provides:
- TrajectoryStreamWriter: Streams validated TrajectoryObservation lines in JSONL format
  with zero in-memory accumulation, deterministic ordering, and duplicate snapshot prevention.
- EventStreamWriter: Streams native simulation events and clearly distinguished
  synthesized lifecycle events (spawn, evacuation).
"""

from __future__ import annotations

import json
from typing import Any, Optional, TextIO

from genevac.prediction.data_contract import TrajectoryCategory
from genevac.simulation.events import SimulationEvent
from genevac.simulation.observation import PedestrianObservation, SimulationObservationSnapshot


class TrajectoryStreamWriter:
    """Streams pedestrian trajectory observations to a JSONL file."""

    def __init__(self, stream: TextIO, run_id: str) -> None:
        self.stream = stream
        self.run_id = run_id
        self._last_recorded_step: int = -1
        self._recorded_snapshot_count: int = 0
        self._total_records_written: int = 0
        # agent_id -> last_step
        self._agent_last_step: dict[str, int] = {}
        # agent_id -> last_timestamp
        self._agent_last_time: dict[str, float] = {}

    @property
    def last_recorded_step(self) -> int:
        return self._last_recorded_step

    @property
    def recorded_snapshot_count(self) -> int:
        return self._recorded_snapshot_count

    @property
    def total_records_written(self) -> int:
        return self._total_records_written

    def record_snapshot(
        self,
        snapshot: SimulationObservationSnapshot,
        is_final: bool = False,
    ) -> int:
        """Write all pedestrian observations in the snapshot to the JSONL stream.

        Guarantees:
        - Rejects duplicate calls for the same step (e.g. if termination coincides with observation tick)
        - Sorts pedestrians deterministically by pedestrian_id
        - Formats floats cleanly and deterministically
        - Verifies per-agent step and time monotonicity

        Returns:
            Number of pedestrian records written in this snapshot (0 if duplicate step skipped).
        """
        step = snapshot.step_count
        timestamp = snapshot.timestamp

        # Duplicate step prevention
        if step <= self._last_recorded_step:
            return 0

        # Sort pedestrians deterministically by ID
        sorted_peds = sorted(snapshot.pedestrians, key=lambda p: p.pedestrian_id)
        records_written = 0

        for ped in sorted_peds:
            pid = ped.pedestrian_id

            # Verify per-agent monotonicity
            prev_step = self._agent_last_step.get(pid, -1)
            prev_time = self._agent_last_time.get(pid, -1.0)
            if prev_step >= 0 and step <= prev_step:
                raise ValueError(
                    f"Non-monotonic step for agent '{pid}' in run '{self.run_id}': "
                    f"step {step} <= previous {prev_step}"
                )
            if prev_time >= 0.0 and timestamp <= prev_time:
                raise ValueError(
                    f"Non-monotonic timestamp for agent '{pid}' in run '{self.run_id}': "
                    f"time {timestamp:.6f}s <= previous {prev_time:.6f}s"
                )

            record = {
                "run_id": self.run_id,
                "agent_id": pid,
                "step_index": step,
                "timestamp": round(timestamp, 9),
                "x": round(float(ped.x), 6),
                "y": round(float(ped.y), 6),
                "vx": round(float(ped.vx), 6),
                "vy": round(float(ped.vy), 6),
                "speed": round(float(ped.speed), 6),
                "status": ped.status,
                "target_exit_id": ped.target_exit_id,
                "category": TrajectoryCategory.SIMULATED.value,
            }
            if is_final:
                record["is_final"] = True

            line = json.dumps(record, separators=(",", ":"))
            self.stream.write(line + "\n")

            self._agent_last_step[pid] = step
            self._agent_last_time[pid] = timestamp
            records_written += 1

        self.stream.flush()
        self._last_recorded_step = step
        self._recorded_snapshot_count += 1
        self._total_records_written += records_written
        return records_written


class EventStreamWriter:
    """Streams native and synthesized simulation events to an events.jsonl file."""

    def __init__(self, stream: TextIO, run_id: str) -> None:
        self.stream = stream
        self.run_id = run_id
        self._event_counter: int = 0
        self._seen_native_event_ids: set[str] = set()

    def record_native_event(self, event: SimulationEvent) -> bool:
        """Write a native SimulationEvent emitted by SimulationEngine."""
        if event.event_id in self._seen_native_event_ids:
            return False

        record = {
            "event_id": event.event_id,
            "run_id": self.run_id,
            "step": event.step,
            "timestamp": round(float(event.timestamp), 9),
            "event_type": event.event_type,
            "pedestrian_id": event.pedestrian_id,
            "details": event.to_dict()["details"],
            "synthesized": False,
        }
        self.stream.write(json.dumps(record, separators=(",", ":")) + "\n")
        self.stream.flush()
        self._seen_native_event_ids.add(event.event_id)
        self._event_counter += 1
        return True

    def record_synthesized_event(
        self,
        step: int,
        timestamp: float,
        event_type: str,
        pedestrian_id: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> str:
        """Write a synthesized event (e.g. initial spawn or evacuation boundary crossing)."""
        self._event_counter += 1
        event_id = f"synth_{step:06d}_{self._event_counter:04d}"

        record = {
            "event_id": event_id,
            "run_id": self.run_id,
            "step": step,
            "timestamp": round(float(timestamp), 9),
            "event_type": event_type,
            "pedestrian_id": pedestrian_id,
            "details": details or {},
            "synthesized": True,
        }
        self.stream.write(json.dumps(record, separators=(",", ":")) + "\n")
        self.stream.flush()
        return event_id

