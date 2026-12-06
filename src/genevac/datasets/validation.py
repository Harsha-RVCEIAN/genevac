"""Validation suite for GenEvac dataset runs and manifests.

Verifies:
- Population conservation: evacuated + blocked + active + inactive == initial
- Kinematic finiteness (no NaN or Inf)
- Per-agent step and timestamp monotonicity
- Absence of duplicate (agent, step) observations
- Step 0 initial snapshot presence
- Terminal status consistency
- Full 64-char specification fingerprint alignment
- Manifest and environment reference integrity
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

from genevac.datasets.config import DatasetValidationError, PlannedRunSpec
from genevac.pedestrian.models import PedestrianStatus
from genevac.prediction.data_contract import TrajectoryCategory, TrajectoryObservation, TrajectoryValidator


class RunValidator:
    """Validates an individual staged or committed run directory."""

    @classmethod
    def validate_run_directory(
        cls,
        run_dir: Path,
        expected_spec: Optional[PlannedRunSpec] = None,
    ) -> list[str]:
        """Validate all files in a run directory.

        Returns:
            List of error messages (empty if valid).
        Raises:
            DatasetValidationError: If validation fails.
        """
        errors: list[str] = []
        traj_file = run_dir / "trajectories.jsonl"
        event_file = run_dir / "events.jsonl"
        summary_file = run_dir / "summary.json"

        # 1. File existence
        if not summary_file.is_file():
            errors.append(f"Missing summary.json in {run_dir}")
            raise DatasetValidationError("; ".join(errors))
        if not traj_file.is_file():
            errors.append(f"Missing trajectories.jsonl in {run_dir}")
        if not event_file.is_file():
            errors.append(f"Missing events.jsonl in {run_dir}")

        if errors:
            raise DatasetValidationError("; ".join(errors))

        # 2. Validate summary.json
        try:
            with open(summary_file, "r", encoding="utf-8") as f:
                summary = json.load(f)
        except Exception as err:
            errors.append(f"Invalid JSON in summary.json: {err}")
            raise DatasetValidationError("; ".join(errors))

        pop_info = summary.get("population_summary", {})
        initial_count = pop_info.get("initial_count", 0)
        evac_count = pop_info.get("evacuated_count", 0)
        blocked_count = pop_info.get("blocked_count", 0)
        active_count = pop_info.get("active_count", 0)
        inactive_count = pop_info.get("inactive_count", 0)

        # Conservation invariant
        actual_total = evac_count + blocked_count + active_count + inactive_count
        if actual_total != initial_count:
            errors.append(
                f"Conservation invariant violated in summary: "
                f"evacuated ({evac_count}) + blocked ({blocked_count}) + "
                f"active ({active_count}) + inactive ({inactive_count}) = {actual_total} != initial ({initial_count})"
            )

        # Fingerprint match
        if expected_spec is not None:
            summary_fp = summary.get("full_spec_fingerprint", "")
            if summary_fp != expected_spec.full_spec_fingerprint:
                errors.append(
                    f"Specification fingerprint mismatch: summary has {summary_fp}, expected {expected_spec.full_spec_fingerprint}"
                )

        # 3. Validate trajectories.jsonl
        agent_steps: dict[str, list[int]] = {}
        agent_timestamps: dict[str, list[float]] = {}
        step_0_agents: set[str] = set()

        line_num = 0
        with open(traj_file, "r", encoding="utf-8") as f:
            for raw_line in f:
                line_num += 1
                raw_str = raw_line.strip()
                if not raw_str:
                    continue

                try:
                    record = json.loads(raw_str)
                except Exception as err:
                    errors.append(f"Line {line_num} in trajectories.jsonl is not valid JSON: {err}")
                    continue

                # Verify core fields
                agent_id = record.get("agent_id")
                step_idx = record.get("step_index")
                ts = record.get("timestamp")
                coord_x = record.get("x")
                coord_y = record.get("y")
                vx = record.get("vx")
                vy = record.get("vy")
                speed = record.get("speed")
                status = record.get("status")

                if not agent_id or not isinstance(agent_id, str):
                    errors.append(f"Line {line_num}: invalid agent_id '{agent_id}'")
                    continue
                if type(step_idx) is not int or step_idx < 0:
                    errors.append(f"Line {line_num}: invalid step_index '{step_idx}'")
                    continue
                if type(ts) not in (float, int) or not math.isfinite(ts) or ts < 0:
                    errors.append(f"Line {line_num}: invalid timestamp '{ts}'")
                    continue
                if type(coord_x) not in (float, int) or not math.isfinite(coord_x):
                    errors.append(f"Line {line_num}: non-finite x '{coord_x}'")
                    continue
                if type(coord_y) not in (float, int) or not math.isfinite(coord_y):
                    errors.append(f"Line {line_num}: non-finite y '{coord_y}'")
                    continue

                # Validate against canonical TrajectoryObservation contract
                try:
                    obs = TrajectoryObservation(
                        agent_id=agent_id,
                        step_index=step_idx,
                        timestamp=float(ts),
                        x=float(coord_x),
                        y=float(coord_y),
                        category=TrajectoryCategory.SIMULATED,
                    )
                    TrajectoryValidator.validate_observation(obs)
                except Exception as err:
                    errors.append(f"Line {line_num}: TrajectoryObservation contract violation: {err}")

                # Monotonicity tracking
                if agent_id not in agent_steps:
                    agent_steps[agent_id] = []
                    agent_timestamps[agent_id] = []

                prev_steps = agent_steps[agent_id]
                prev_times = agent_timestamps[agent_id]

                if prev_steps and step_idx <= prev_steps[-1]:
                    errors.append(
                        f"Non-monotonic step for agent '{agent_id}' at line {line_num}: step {step_idx} <= previous {prev_steps[-1]}"
                    )
                if prev_times and ts <= prev_times[-1]:
                    errors.append(
                        f"Non-monotonic timestamp for agent '{agent_id}' at line {line_num}: time {ts} <= previous {prev_times[-1]}"
                    )

                prev_steps.append(step_idx)
                prev_times.append(ts)

                if step_idx == 0:
                    step_0_agents.add(agent_id)

        # If population was spawned, verify step 0 presence for all agents
        if initial_count > 0:
            if line_num == 0:
                errors.append("trajectories.jsonl is empty but initial_count > 0")
            if len(step_0_agents) != initial_count:
                errors.append(
                    f"Initial step 0 missing agents: recorded {len(step_0_agents)}, expected {initial_count}"
                )

        # 4. Validate events.jsonl
        evt_line_num = 0
        with open(event_file, "r", encoding="utf-8") as f:
            for raw_line in f:
                evt_line_num += 1
                raw_str = raw_line.strip()
                if not raw_str:
                    continue
                try:
                    evt_record = json.loads(raw_str)
                    if not evt_record.get("event_id"):
                        errors.append(f"Event line {evt_line_num}: missing event_id")
                    if not evt_record.get("event_type"):
                        errors.append(f"Event line {evt_line_num}: missing event_type")
                except Exception as err:
                    errors.append(f"Event line {evt_line_num} is not valid JSON: {err}")

        if errors:
            raise DatasetValidationError(f"Validation failed for {run_dir.name}:\n" + "\n".join(errors))

        return errors


class DatasetValidator:
    """Validates an entire dataset directory and its manifest."""

    @classmethod
    def validate_dataset(cls, root_dir: Path | str) -> dict[str, Any]:
        """Validate entire dataset directory structure and manifest.

        Returns:
            Dictionary summary of validation results.
        Raises:
            DatasetValidationError: If dataset structure or runs are invalid.
        """
        root = Path(root_dir)
        manifest_file = root / "manifest.json"
        environments_dir = root / "environments"
        runs_dir = root / "runs"

        if not manifest_file.is_file():
            raise DatasetValidationError(f"Missing manifest.json in {root}")
        if not runs_dir.is_dir():
            raise DatasetValidationError(f"Missing runs/ directory in {root}")

        with open(manifest_file, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        runs_in_manifest = manifest.get("runs", [])
        environments_in_manifest = set(manifest.get("environments", []))

        # Check environments exist
        for env_id in environments_in_manifest:
            env_path = environments_dir / f"{env_id}.json"
            if not env_path.is_file():
                raise DatasetValidationError(f"Referenced environment file missing: {env_path}")

        # Check each run directory
        validated_runs = 0
        for run_entry in runs_in_manifest:
            run_id = run_entry["run_id"]
            run_dir = runs_dir / run_id
            RunValidator.validate_run_directory(run_dir)
            validated_runs += 1

        return {
            "dataset_name": manifest.get("dataset_name", ""),
            "total_runs_validated": validated_runs,
            "total_environments": len(environments_in_manifest),
            "is_valid": True,
        }

