"""Dataset and simulation adapters for the GenEvac prediction evaluation subsystem.

Loads trajectory observations from:
1. ETH/UCY raw benchmark files (e.g. data/raw/eth/test/biwi_eth.txt)
2. GenEvac sample files (data/sample/sample_trajectories.json)
3. Running SimulationEngine instances
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from genevac.prediction.data_contract import TrajectoryCategory, TrajectoryObservation
from genevac.prediction.adapter import SimulationTrajectoryAdapter
from genevac.prediction.dataset_pipeline import DatasetWindow
from genevac.prediction.evaluation import EvaluationSample
from genevac.prediction.mid import EvacuationMIDConfig


class DatasetAdapter:
    """Utility to load external datasets and sample files into TrajectoryObservation sequences."""

    @staticmethod
    def load_eth_file(
        filepath: str | Path,
        sampling_stride: int = 1,
        time_per_frame: float = 0.04,
    ) -> dict[str, list[TrajectoryObservation]]:
        """Load ETH/UCY space/tab-separated dataset file.

        Format per line:
            frame_id   ped_id   x_coord   y_coord

        Args:
            filepath: Path to the dataset text file.
            sampling_stride: Subsample frame interval (default 1).
            time_per_frame: Source-frame duration in seconds (default 0.04s; 10-frame gaps equal 0.4s).

        Returns:
            Dictionary mapping agent_id -> sorted list of TrajectoryObservation instances.
        """
        p = Path(filepath)
        if not p.is_file():
            raise FileNotFoundError(f"Dataset file not found: {filepath}")

        raw_records: dict[str, list[tuple[int, float, float]]] = {}

        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 4:
                    continue
                try:
                    frame_idx = int(float(parts[0]))
                    ped_id = str(int(float(parts[1])))
                    x_val = float(parts[2])
                    y_val = float(parts[3])
                except (ValueError, IndexError):
                    continue

                raw_records.setdefault(ped_id, []).append((frame_idx, x_val, y_val))

        trajectories: dict[str, list[TrajectoryObservation]] = {}

        for ped_id, points in raw_records.items():
            # Sort by frame index
            points.sort(key=lambda pt: pt[0])

            # Apply sampling stride
            subsampled = points[::sampling_stride]
            if len(subsampled) < 2:
                continue

            obs_list: list[TrajectoryObservation] = []
            base_frame = subsampled[0][0]

            for idx, (f_idx, x, y) in enumerate(subsampled):
                # Calculate relative timestamp based on frame count
                ts = (f_idx - base_frame) * time_per_frame
                obs = TrajectoryObservation(
                    agent_id=ped_id,
                    step_index=idx,
                    timestamp=round(ts, 4),
                    x=x,
                    y=y,
                    category=TrajectoryCategory.OBSERVED,
                )
                obs_list.append(obs)

            trajectories[ped_id] = obs_list

        return trajectories

    @staticmethod
    def load_sample_json(filepath: str | Path) -> dict[str, list[TrajectoryObservation]]:
        """Load GenEvac sample_trajectories.json file into TrajectoryObservation sequences."""
        p = Path(filepath)
        if not p.is_file():
            raise FileNotFoundError(f"Sample JSON file not found: {filepath}")

        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)

        raw_obs = data.get("observations", [])
        trajectories: dict[str, list[TrajectoryObservation]] = {}

        for item in raw_obs:
            obs = TrajectoryObservation(
                agent_id=item["agent_id"],
                step_index=item["step_index"],
                timestamp=item["timestamp"],
                x=item["x"],
                y=item["y"],
                category=TrajectoryCategory.SIMULATED,
            )
            trajectories.setdefault(obs.agent_id, []).append(obs)

        for aid in trajectories:
            trajectories[aid].sort(key=lambda o: o.step_index)

        return trajectories


class SimulationEvaluationAdapter:
    """Records a complete simulation run for post-hoc prediction evaluation."""

    def __init__(self, observation_interval: float = 0.4) -> None:
        self.adapter = SimulationTrajectoryAdapter(
            observation_interval=observation_interval,
            max_observation_age=None,
        )
        self.cohort_map: dict[str, str] = {}

    def step(self, engine: Any) -> None:
        """Step the simulation engine and update observations."""
        self.adapter.update_from_simulation(engine)
        for aid in self.adapter.active_agents:
            self.cohort_map[aid] = "active"
        for aid in self.adapter.blocked_agents:
            self.cohort_map[aid] = "blocked"
        for aid in self.adapter.evacuated_agents:
            self.cohort_map[aid] = "evacuated"

    def get_trajectories(self) -> dict[str, tuple[TrajectoryObservation, ...]]:
        """Extract full observation histories for all recorded agents."""
        agent_ids = self.adapter.buffer.get_agent_ids()
        return {aid: self.adapter.buffer.get_observations(aid) for aid in agent_ids}


@dataclass(frozen=True)
class RealWorldWindowConversionReport:
    """Result of converting processed real-world windows into EvaluationSample objects."""

    samples: list[EvaluationSample]
    total_windows: int
    accepted_samples: int
    rejected_samples: int
    rejection_reasons: list[dict[str, Any]]
    observed_intervals: list[float]


def _extract_window_fields(window: DatasetWindow | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(window, DatasetWindow):
        return {
            "dataset": window.dataset,
            "scene": window.scene,
            "agent_id": window.agent_id,
            "split": window.split,
            "reference_timestamp": window.reference_timestamp,
            "history": window.history,
            "future": window.future,
        }
    if isinstance(window, Mapping):
        if "run_id" in window or "scenario_id" in window:
            raise ValueError("Simulation record rejected: real-world adapter only accepts observed real-world windows")
        category = window.get("category")
        if category is not None and str(category).lower() != TrajectoryCategory.OBSERVED.value:
            raise ValueError(f"Non-observed category rejected: {category!r}")
        return dict(window)
    raise TypeError(f"Expected DatasetWindow or Mapping, got {type(window).__name__}")


def window_to_evaluation_sample(
    window: DatasetWindow | Mapping[str, Any],
    *,
    expected_history_length: int | None = None,
    expected_horizon: int | None = None,
    expected_interval: float | None = None,
    interval_tolerance: float = 1e-3,
    require_regular_interval: bool = True,
) -> EvaluationSample:
    """Convert one real-world DatasetWindow into an EvaluationSample without resampling."""
    data = _extract_window_fields(window)
    agent_id = str(data["agent_id"]).strip()
    if not agent_id:
        raise ValueError("Empty agent_id in window")

    raw_history = data.get("history")
    raw_future = data.get("future")
    if not raw_history or len(raw_history) < 2:
        raise ValueError(f"Agent '{agent_id}': history requires at least 2 observations")
    if not raw_future or len(raw_future) < 1:
        raise ValueError(f"Agent '{agent_id}': future requires at least 1 observation")

    if expected_history_length is not None and len(raw_history) != expected_history_length:
        raise ValueError(
            f"Agent '{agent_id}': history length {len(raw_history)} != expected {expected_history_length}"
        )
    if expected_horizon is not None and len(raw_future) != expected_horizon:
        raise ValueError(
            f"Agent '{agent_id}': future horizon {len(raw_future)} != expected {expected_horizon}"
        )

    def _parse_points(points: Sequence[Any], start_step: int) -> list[TrajectoryObservation]:
        parsed: list[TrajectoryObservation] = []
        for offset, pt in enumerate(points):
            if not isinstance(pt, (list, tuple)) or len(pt) != 3:
                raise ValueError(f"Agent '{agent_id}': malformed (t, x, y) point {pt!r}")
            t, x, y = float(pt[0]), float(pt[1]), float(pt[2])
            if not (math.isfinite(t) and math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"Agent '{agent_id}': non-finite point {(t, x, y)!r}")
            parsed.append(
                TrajectoryObservation(
                    agent_id=agent_id,
                    step_index=start_step + offset,
                    timestamp=t,
                    x=x,
                    y=y,
                    category=TrajectoryCategory.OBSERVED,
                )
            )
        return parsed

    history_obs = _parse_points(raw_history, 0)
    future_obs = _parse_points(raw_future, len(history_obs))

    ref_ts = float(data["reference_timestamp"])
    if not math.isfinite(ref_ts) or abs(ref_ts - history_obs[-1].timestamp) > 1e-6:
        raise ValueError(
            f"Agent '{agent_id}': reference_timestamp {ref_ts} does not match last history timestamp {history_obs[-1].timestamp}"
        )

    all_obs = history_obs + future_obs
    dts: list[float] = []
    for idx in range(1, len(all_obs)):
        dt = all_obs[idx].timestamp - all_obs[idx - 1].timestamp
        if dt <= 0.0:
            raise ValueError(
                f"Agent '{agent_id}': non-increasing timestamp {all_obs[idx].timestamp} <= {all_obs[idx - 1].timestamp}"
            )
        dts.append(dt)

    for obs in future_obs:
        if obs.timestamp <= ref_ts:
            raise ValueError(
                f"Agent '{agent_id}': future timestamp {obs.timestamp} <= reference_timestamp {ref_ts}"
            )

    if require_regular_interval:
        target_dt = expected_interval if expected_interval is not None else dts[0]
        for dt in dts:
            if abs(dt - target_dt) > interval_tolerance:
                raise ValueError(
                    f"Agent '{agent_id}': irregular observation interval dt={dt:.6f}s "
                    f"(expected {target_dt:.6f}s +/- {interval_tolerance:.6f}s); "
                    "silent resampling is prohibited"
                )

    return EvaluationSample(
        agent_id=agent_id,
        reference_step=history_obs[-1].step_index,
        reference_timestamp=history_obs[-1].timestamp,
        history=tuple(history_obs),
        ground_truth_future=tuple(future_obs),
        cohort="observed",
        neighbor_trajectories=(),
    )


def validate_real_world_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Validate that a manifest describes genuine real-world observed data, not simulation."""
    p = Path(manifest_path)
    if not p.is_file():
        raise FileNotFoundError(f"Real-world manifest not found: {p}")
    manifest = json.loads(p.read_text(encoding="utf-8"))
    if manifest.get("data_origin") != "real_world_observed":
        raise ValueError(
            f"Rejected non-real-world manifest {p}: data_origin={manifest.get('data_origin')!r}"
        )
    if manifest.get("trajectory_category") != TrajectoryCategory.OBSERVED.value:
        raise ValueError(
            f"Rejected non-observed manifest {p}: trajectory_category={manifest.get('trajectory_category')!r}"
        )
    if "run_id" in manifest or "scenario_id" in manifest:
        raise ValueError(f"Rejected simulation manifest {p}: contains simulation run/scenario identifiers")
    return manifest


def load_real_world_partition_samples(
    jsonl_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
    expected_split: str | None = None,
    expected_history_length: int | None = None,
    expected_horizon: int | None = None,
    expected_interval: float | None = None,
    interval_tolerance: float = 1e-3,
    require_regular_interval: bool = True,
) -> RealWorldWindowConversionReport:
    """Load one processed real-world JSONL partition into EvaluationSample objects."""
    p = Path(jsonl_path)
    if not p.is_file():
        raise FileNotFoundError(f"Processed real-world partition not found: {p}")

    if manifest_path is not None:
        validate_real_world_manifest(manifest_path)
    else:
        for split_suffix in ("_train.jsonl", "_validation.jsonl", "_test.jsonl"):
            if p.name.endswith(split_suffix):
                candidate = p.with_name(p.name[: -len(split_suffix)] + "_manifest.json")
                if candidate.is_file():
                    validate_real_world_manifest(candidate)
                break

    samples: list[EvaluationSample] = []
    rejection_reasons: list[dict[str, Any]] = []
    observed_intervals: set[float] = set()
    total_windows = 0

    with p.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            total_windows += 1
            try:
                payload = json.loads(stripped)
                if expected_split is not None and payload.get("split") != expected_split:
                    raise ValueError(
                        f"Split mismatch at line {line_number}: expected {expected_split!r}, got {payload.get('split')!r}"
                    )
                sample = window_to_evaluation_sample(
                    payload,
                    expected_history_length=expected_history_length,
                    expected_horizon=expected_horizon,
                    expected_interval=expected_interval,
                    interval_tolerance=interval_tolerance,
                    require_regular_interval=require_regular_interval,
                )
                samples.append(sample)
                dt = round(sample.history[-1].timestamp - sample.history[-2].timestamp, 6)
                observed_intervals.add(dt)
            except Exception as exc:  # noqa: BLE001
                rejection_reasons.append(
                    {
                        "line": line_number,
                        "agent_id": payload.get("agent_id") if isinstance(locals().get("payload"), dict) else None,
                        "reason": str(exc),
                    }
                )

    return RealWorldWindowConversionReport(
        samples=samples,
        total_windows=total_windows,
        accepted_samples=len(samples),
        rejected_samples=len(rejection_reasons),
        rejection_reasons=rejection_reasons,
        observed_intervals=sorted(observed_intervals),
    )


def validate_mid_config_for_samples(
    config: EvacuationMIDConfig,
    samples: Sequence[EvaluationSample],
    *,
    interval_tolerance: float = 1e-3,
) -> None:
    """Verify MID horizon and prediction_interval align with real-world samples."""
    if not samples:
        raise ValueError("Cannot validate MID config against empty sample list")
    max_gt_len = max(len(s.ground_truth_future) for s in samples)
    if config.horizon < max_gt_len:
        raise ValueError(
            f"MID config horizon ({config.horizon}) is smaller than sample future length ({max_gt_len})"
        )
    for idx, sample in enumerate(samples):
        if len(sample.history) >= 2:
            dt = sample.history[-1].timestamp - sample.history[-2].timestamp
            if abs(dt - config.prediction_interval) > interval_tolerance:
                raise ValueError(
                    f"Sample {idx} (agent '{sample.agent_id}') has observation interval {dt:.6f}s, "
                    f"which does not match MID config prediction_interval={config.prediction_interval:.6f}s"
                )


@dataclass(frozen=True)
class DatasetQualityReport:
    """Structured quality report for preprocessed multi-agent EvaluationSample generation."""

    total_agents: int
    valid_agents: int
    rejected_agents: int
    accepted_samples: int
    skipped_samples: int
    rejected_samples: int
    rejection_reasons: list[dict[str, Any]]
    samples: list[EvaluationSample]


def build_multi_agent_samples(
    tracks: Mapping[str, Sequence[TrajectoryObservation]],
    *,
    history_length: int = 8,
    prediction_horizon: int = 12,
    stride: int = 1,
    neighbor_radius_m: float | None = None,
    max_neighbors: int | None = None,
    expected_dt: float | None = None,
    dt_tolerance: float = 1e-3,
    require_regular_dt: bool = False,
) -> DatasetQualityReport:
    """Validate tracks and build synchronized multi-agent EvaluationSample instances.

    For each target pedestrian window, attaches historical observations
    (strictly <= reference_timestamp) of co-present neighbors without ever
    exposing future neighbor observations.
    """
    from genevac.prediction.evaluation import SampleGenerator

    if history_length < 2 or prediction_horizon < 1 or stride < 1:
        raise ValueError("history_length >= 2, prediction_horizon >= 1, and stride >= 1 are required")
    if neighbor_radius_m is not None and (not math.isfinite(neighbor_radius_m) or neighbor_radius_m <= 0.0):
        raise ValueError(f"neighbor_radius_m must be finite positive, got {neighbor_radius_m!r}")
    if max_neighbors is not None and (type(max_neighbors) is not int or max_neighbors < 0):
        raise ValueError(f"max_neighbors must be a non-negative integer, got {max_neighbors!r}")

    valid_tracks: dict[str, list[TrajectoryObservation]] = {}
    rejection_reasons: list[dict[str, Any]] = []
    skipped_samples = 0

    for agent_id, seq in tracks.items():
        if not seq:
            rejection_reasons.append({"agent_id": agent_id, "reason": "Empty trajectory sequence"})
            continue
        bad_reason: str | None = None
        prev_ts: float | None = None
        for obs in seq:
            if obs.agent_id != agent_id:
                bad_reason = f"Agent ID mismatch: expected '{agent_id}', got '{obs.agent_id}'"
                break
            if not (math.isfinite(obs.timestamp) and math.isfinite(obs.x) and math.isfinite(obs.y)):
                bad_reason = "Non-finite timestamp or coordinate"
                break
            if prev_ts is not None:
                dt = obs.timestamp - prev_ts
                if dt <= 0.0:
                    bad_reason = f"Duplicate or non-increasing timestamp ({obs.timestamp} <= {prev_ts})"
                    break
                if require_regular_dt and expected_dt is not None and abs(dt - expected_dt) > dt_tolerance:
                    bad_reason = f"Irregular sampling interval dt={dt:.6f}s (expected {expected_dt:.6f}s)"
                    break
            prev_ts = obs.timestamp
        if bad_reason is not None:
            rejection_reasons.append({"agent_id": agent_id, "reason": bad_reason})
            continue
        if len(seq) < history_length + prediction_horizon:
            skipped_samples += 1
            rejection_reasons.append(
                {
                    "agent_id": agent_id,
                    "reason": (
                        f"Insufficient trajectory length {len(seq)} < "
                        f"history_length({history_length}) + prediction_horizon({prediction_horizon})"
                    ),
                }
            )
            continue
        valid_tracks[agent_id] = list(seq)

    generator = SampleGenerator(
        history_length=history_length,
        prediction_horizon=prediction_horizon,
        stride=stride,
        allow_partial_future=False,
    )
    raw_samples = generator.generate_samples(valid_tracks, include_neighbors=True)

    filtered_samples: list[EvaluationSample] = []
    for sample in raw_samples:
        if neighbor_radius_m is None and max_neighbors is None:
            filtered_samples.append(sample)
            continue
        ref_x = sample.history[-1].x
        ref_y = sample.history[-1].y
        scored_nbrs: list[tuple[float, str, tuple[TrajectoryObservation, ...]]] = []
        for nbr_id, nbr_seq in sample.neighbor_trajectories:
            if not nbr_seq:
                continue
            dist = math.hypot(nbr_seq[-1].x - ref_x, nbr_seq[-1].y - ref_y)
            if neighbor_radius_m is not None and dist > neighbor_radius_m:
                continue
            scored_nbrs.append((dist, nbr_id, nbr_seq))
        scored_nbrs.sort(key=lambda item: (item[0], item[1]))
        if max_neighbors is not None:
            scored_nbrs = scored_nbrs[:max_neighbors]
        filtered_samples.append(
            EvaluationSample(
                agent_id=sample.agent_id,
                reference_step=sample.reference_step,
                reference_timestamp=sample.reference_timestamp,
                history=sample.history,
                ground_truth_future=sample.ground_truth_future,
                cohort=sample.cohort,
                neighbor_trajectories=tuple((nid, nseq) for _, nid, nseq in scored_nbrs),
            )
        )

    return DatasetQualityReport(
        total_agents=len(tracks),
        valid_agents=len(valid_tracks),
        rejected_agents=len(tracks) - len(valid_tracks),
        accepted_samples=len(filtered_samples),
        skipped_samples=skipped_samples,
        rejected_samples=len(rejection_reasons) - skipped_samples,
        rejection_reasons=rejection_reasons,
        samples=filtered_samples,
    )


def load_simulation_samples_by_split(
    manifests_dir: str | Path,
    split_assignments: Mapping[str, str],
    *,
    history_length: int = 8,
    prediction_horizon: int = 12,
    stride: int = 1,
    neighbor_radius_m: float | None = None,
    max_neighbors: int | None = None,
) -> dict[str, list[EvaluationSample]]:
    """Load recorded GenEvac simulation runs into split-partitioned multi-agent EvaluationSamples.

    Preserves run-level and layout-level split boundaries so windows from the same
    run/layout never cross splits.
    """
    from genevac.data.simulation.manifest import list_manifests, load_manifest
    from genevac.prediction.simulation_preprocess import (
        filter_valid_records,
        group_by_pedestrian,
        load_run_records,
        to_trajectory_observation,
    )

    by_split: dict[str, list[EvaluationSample]] = {"train": [], "val": [], "test": []}
    for mfst_path in list_manifests(Path(manifests_dir)):
        manifest = load_manifest(mfst_path)
        run_id = manifest.get("run_id")
        if run_id not in split_assignments:
            continue
        split_name = split_assignments[run_id]
        traj_file = Path(manifest["trajectory_file"])
        if not traj_file.is_file():
            continue
        records = filter_valid_records(load_run_records(traj_file))
        grouped = group_by_pedestrian(records)
        tracks: dict[str, list[TrajectoryObservation]] = {}
        for ped_id, recs in grouped.items():
            # Keep active trajectory observations (and first evacuated point if present)
            obs_list: list[TrajectoryObservation] = []
            for idx, rec in enumerate(recs):
                obs_list.append(to_trajectory_observation(rec, idx))
            if len(obs_list) >= 2:
                tracks[ped_id] = obs_list
        quality = build_multi_agent_samples(
            tracks,
            history_length=history_length,
            prediction_horizon=prediction_horizon,
            stride=stride,
            neighbor_radius_m=neighbor_radius_m,
            max_neighbors=max_neighbors,
        )
        by_split.setdefault(split_name, []).extend(quality.samples)
    return by_split

