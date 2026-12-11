"""Real-world pedestrian trajectory ingestion and window preparation.

Supported sources:
- ETH/UCY: ETH, HOTEL, UNIV, ZARA1, ZARA2 text trajectories.
- SDD: a normalized CSV/TSV table whose x/y columns have already been
  transformed from image pixels into world coordinates in metres.

This module intentionally does not generate or ingest synthetic trajectories.
"""
from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from genevac.prediction.data_contract import TrajectoryCategory, TrajectoryObservation

SUPPORTED_DATASETS = ("ETH", "HOTEL", "UNIV", "ZARA1", "ZARA2", "SDD")
TABULAR_SUFFIXES = {".txt", ".csv", ".tsv"}


@dataclass(frozen=True)
class DatasetWindow:
    dataset: str
    scene: str
    agent_id: str
    split: str
    reference_timestamp: float
    history: tuple
    future: tuple


def identify_dataset(path: str | Path) -> str:
    """Infer ETH/UCY subset or SDD from explicit path/name markers."""
    p = Path(path)
    parts = {part.lower() for part in p.parts}
    name = p.name.lower()
    if any(token in parts or token in name for token in ("stanford", "sdd")):
        return "SDD"
    # Check filename markers before parent directory names so LOSO train/val files
    # inside e.g. data/raw/eth/train/crowds_zara01_train.txt keep their true scene subset.
    if "hotel" in name or "biwi_hotel" in name:
        return "HOTEL"
    if "univ" in name or "students" in name or "uni_examples" in name:
        return "UNIV"
    if "zara1" in name or "zara01" in name:
        return "ZARA1"
    if "zara2" in name or "zara02" in name:
        return "ZARA2"
    if "zara03" in name or "zara3" in name:
        return "UCY"
    if "biwi_eth" in name or "eth" in name:
        return "ETH"
    if "hotel" in parts:
        return "HOTEL"
    if "univ" in parts:
        return "UNIV"
    if "zara1" in parts:
        return "ZARA1"
    if "zara2" in parts:
        return "ZARA2"
    if "eth" in parts:
        return "ETH"
    return "UNKNOWN"


def inventory_datasets(root: str | Path) -> list[dict[str, Any]]:
    """List candidate real-world trajectory files; does not load or alter them."""
    base = Path(root)
    if not base.exists():
        return []
    rows: list[dict[str, Any]] = []
    for path in sorted(p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in TABULAR_SUFFIXES):
        parts = {part.lower() for part in path.parts}
        split = next((s for s in ("train", "validation", "val", "test") if s in parts), "unspecified")
        if split == "val":
            split = "validation"
        row: dict[str, Any] = {
            "path": path.as_posix(),
            "dataset": identify_dataset(path),
            "split": split,
            "format": path.suffix.lower().lstrip("."),
            "size_bytes": path.stat().st_size,
        }
        if path.suffix.lower() in {".txt", ".csv", ".tsv"}:
            with path.open(encoding="utf-8", errors="replace") as handle:
                row["nonempty_lines"] = sum(bool(line.strip()) for line in handle)
        rows.append(row)
    return rows


def _observation_tracks(records: Mapping[str, list[tuple[float, float, float]]]):
    """Convert sorted (time, x, y) records into observed trajectory contracts."""
    tracks: dict[str, list[TrajectoryObservation]] = {}
    for agent_id, points in records.items():
        points.sort(key=lambda item: item[0])
        if len(points) < 2:
            continue
        observations: list[TrajectoryObservation] = []
        previous_time = None
        for index, (timestamp, x, y) in enumerate(points):
            if not all(math.isfinite(float(value)) for value in (timestamp, x, y)):
                raise ValueError(f"non-finite value in trajectory for agent {agent_id}")
            if previous_time is not None and timestamp <= previous_time:
                raise ValueError(f"duplicate or non-increasing timestamp for agent {agent_id}")
            observations.append(
                TrajectoryObservation(
                    agent_id=str(agent_id),
                    step_index=index,
                    timestamp=float(timestamp),
                    x=float(x),
                    y=float(y),
                    category=TrajectoryCategory.OBSERVED,
                )
            )
            previous_time = timestamp
        tracks[str(agent_id)] = observations
    return tracks


def load_eth_ucy(
    filepath: str | Path,
    *,
    seconds_per_source_frame: float = 0.04,
    sampling_stride: int = 1,
) -> dict[str, list[TrajectoryObservation]]:
    """Load ETH/UCY rows formatted as frame_id, pedestrian_id, x, y.

    Timestamps are derived from source-frame indices. For a 25 FPS source,
    10-frame annotation gaps therefore become 0.4 seconds.
    """
    if not math.isfinite(seconds_per_source_frame) or seconds_per_source_frame <= 0:
        raise ValueError("seconds_per_source_frame must be a finite positive number")
    if type(sampling_stride) is not int or sampling_stride < 1:
        raise ValueError("sampling_stride must be a positive integer")
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(path)

    raw: dict[str, list[tuple[int, float, float]]] = {}
        # Handle escaped newline literals ("\\n") that may appear in malformed files
        # Convert them to a space so that split() yields proper fields.
        # This ensures legacy or test-generated files with inline escaped newlines are robustly parsed.

    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            fields = line.replace(",", " ").split()
            if not fields:
                continue
            if len(fields) < 4:
                raise ValueError(f"{path}:{line_number}: expected frame_id pedestrian_id x y")
            try:
                frame_raw = float(fields[0])
                ped_raw = float(fields[1])
                x, y = float(fields[2]), float(fields[3])
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: invalid numeric trajectory field") from error
            if not (math.isfinite(frame_raw) and math.isfinite(ped_raw) and math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"{path}:{line_number}: non-finite coordinate or identifier")
            if not frame_raw.is_integer() or frame_raw < 0:
                raise ValueError(f"{path}:{line_number}: frame_id must be a non-negative integer, got {fields[0]!r}")
            if not ped_raw.is_integer():
                raise ValueError(f"{path}:{line_number}: pedestrian_id must be an integer, got {fields[1]!r}")
            frame = int(frame_raw)
            agent_id = str(int(ped_raw))
            raw.setdefault(agent_id, []).append((frame, x, y))

    records: dict[str, list[tuple[float, float, float]]] = {}
    # Use one scene-wide frame origin. Per-agent zeroing would destroy
    # synchronization between pedestrians that enter the scene at different times.
    scene_first_frame = min((point[0] for points in raw.values() for point in points), default=0)
    for agent_id, points in raw.items():
        points.sort(key=lambda item: item[0])
        frames = [point[0] for point in points]
        if len(frames) != len(set(frames)):
            raise ValueError(f"{path}: duplicate frame for agent {agent_id}")
        points = points[::sampling_stride]
        if len(points) >= 2:
            records[agent_id] = [
                ((frame - scene_first_frame) * seconds_per_source_frame, x, y)
                for frame, x, y in points
            ]
    return _observation_tracks(records)


def load_sdd_table(
    filepath: str | Path,
    *,
    seconds_per_frame: float | None = None,
    coordinates_in_metres: bool = False,
) -> dict[str, list[TrajectoryObservation]]:
    """Load a normalized SDD CSV/TSV table.

    Required columns: track_id (or agent_id/ped_id), frame (or timestamp),
    x, y. x/y must already be transformed into world coordinates in metres.
    Raw SDD pixel coordinates are deliberately rejected: apply the scene's
    homography before creating this normalized table.
    """
    if not coordinates_in_metres:
        raise ValueError(
            "SDD x/y must be homography-transformed world coordinates in metres; "
            "pass coordinates_in_metres=True only after verifying that conversion"
        )
    if seconds_per_frame is not None and (
        not math.isfinite(seconds_per_frame) or seconds_per_frame <= 0
    ):
        raise ValueError("seconds_per_frame must be finite and positive")

    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(path)
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        if not reader.fieldnames:
            raise ValueError("SDD table must have a header row")
        columns = {name.strip().lower(): name for name in reader.fieldnames}
        def choose(*names: str):
            return next((columns[name] for name in names if name in columns), None)
        id_col = choose("track_id", "agent_id", "ped_id", "trackid")
        frame_col = choose("frame", "frame_id", "frameid")
        time_col = choose("timestamp", "time", "time_seconds")
        x_col, y_col = choose("x", "x_world"), choose("y", "y_world")
        if not id_col or not (frame_col or time_col) or not x_col or not y_col:
            raise ValueError(
                "SDD normalized table requires track_id, (frame or timestamp), x, y columns"
            )
        if frame_col and not time_col and seconds_per_frame is None:
            raise ValueError("provide seconds_per_frame when SDD table uses frame indices")

        records: dict[str, list[tuple[float, float, float]]] = {}
        for line_number, row in enumerate(reader, 2):
            try:
                agent_id = str(row[id_col]).strip()
                if not agent_id:
                    raise ValueError("empty track id")
                if time_col:
                    timestamp = float(row[time_col])
                else:
                    timestamp = float(row[frame_col]) * float(seconds_per_frame)
                x, y = float(row[x_col]), float(row[y_col])
            except (TypeError, ValueError, KeyError) as error:
                raise ValueError(f"{path}:{line_number}: invalid SDD row: {error}") from error
            records.setdefault(agent_id, []).append((timestamp, x, y))
    return _observation_tracks(records)


def validate_trajectories(
    tracks: Mapping[str, Sequence[TrajectoryObservation]],
) -> dict[str, Any]:
    errors: list[str] = []
    observations = 0
    for agent_id, sequence in tracks.items():
        previous = None
        for observation in sequence:
            observations += 1
            if observation.agent_id != agent_id:
                errors.append(f"{agent_id}: agent id mismatch")
            if observation.category != TrajectoryCategory.OBSERVED:
                errors.append(
                    f"{agent_id}: expected category 'observed', got {observation.category!r}"
                )
            if not all(
                math.isfinite(float(value))
                for value in (observation.timestamp, observation.x, observation.y)
            ):
                errors.append(f"{agent_id}: non-finite timestamp or coordinate")
            if previous is not None and (
                observation.timestamp <= previous.timestamp
                or observation.step_index <= previous.step_index
            ):
                errors.append(f"{agent_id}: non-increasing timestamp or step index")
            previous = observation
    return {
        "valid": not errors,
        "agents": len(tracks),
        "observations": observations,
        "errors": errors,
    }


def _summarize_sampling_interval(
    tracks: Mapping[str, Sequence[TrajectoryObservation]],
) -> dict[str, Any]:
    """Summarize actual inter-observation time deltas without assuming 0.4s."""
    deltas: list[float] = []
    for sequence in tracks.values():
        for idx in range(1, len(sequence)):
            dt = round(float(sequence[idx].timestamp) - float(sequence[idx - 1].timestamp), 6)
            if dt > 0.0 and math.isfinite(dt):
                deltas.append(dt)
    if not deltas:
        return {
            "median_dt_seconds": None,
            "min_dt_seconds": None,
            "max_dt_seconds": None,
            "unique_dt_count": 0,
        }
    deltas.sort()
    mid = len(deltas) // 2
    if len(deltas) % 2 == 1:
        median_dt = deltas[mid]
    else:
        median_dt = round((deltas[mid - 1] + deltas[mid]) / 2.0, 6)
    return {
        "median_dt_seconds": median_dt,
        "min_dt_seconds": deltas[0],
        "max_dt_seconds": deltas[-1],
        "unique_dt_count": len(set(deltas)),
    }


def split_by_agent(
    tracks: Mapping[str, Sequence[Any]],
    *,
    seed: int = 42,
    train: float = 0.7,
    validation: float = 0.15,
    test: float = 0.15,
) -> dict[str, list[str]]:
    ratios = (train, validation, test)
    if any(value < 0 for value in ratios) or not math.isclose(sum(ratios), 1.0, abs_tol=1e-8):
        raise ValueError("train/validation/test ratios must be non-negative and sum to 1")
    agent_ids = sorted(agent_id for agent_id, sequence in tracks.items() if len(sequence) >= 2)
    random.Random(seed).shuffle(agent_ids)
    train_end = int(len(agent_ids) * train)
    validation_end = train_end + int(len(agent_ids) * validation)
    return {
        "train": agent_ids[:train_end],
        "validation": agent_ids[train_end:validation_end],
        "test": agent_ids[validation_end:],
    }


def make_windows(
    tracks: Mapping[str, Sequence[TrajectoryObservation]],
    splits: Mapping[str, Sequence[str]],
    *,
    history_length: int = 8,
    prediction_horizon: int = 12,
    stride: int = 1,
    dataset: str = "unknown",
    scene: str = "unknown",
) -> list[DatasetWindow]:
    if min(history_length, prediction_horizon, stride) < 1:
        raise ValueError("history_length, prediction_horizon and stride must be positive")
    windows: list[DatasetWindow] = []
    total_length = history_length + prediction_horizon
    for split_name, agent_ids in splits.items():
        for agent_id in agent_ids:
            sequence = tracks[agent_id]
            for start in range(0, len(sequence) - total_length + 1, stride):
                history = sequence[start : start + history_length]
                future = sequence[start + history_length : start + total_length]
                windows.append(
                    DatasetWindow(
                        dataset=dataset,
                        scene=scene,
                        agent_id=agent_id,
                        split=split_name,
                        reference_timestamp=float(history[-1].timestamp),
                        history=tuple((o.timestamp, o.x, o.y) for o in history),
                        future=tuple((o.timestamp, o.x, o.y) for o in future),
                    )
                )
    return windows


def export_dataset(
    tracks: Mapping[str, Sequence[TrajectoryObservation]],
    output_dir: str | Path,
    *,
    dataset: str,
    scene: str,
    source: str | Path,
    seed: int = 42,
    history_length: int = 8,
    prediction_horizon: int = 12,
    stride: int = 1,
    fixed_split: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(f"dataset must be one of {SUPPORTED_DATASETS}")
    validation = validate_trajectories(tracks)
    if not validation["valid"]:
        raise ValueError("invalid trajectories: " + "; ".join(validation["errors"][:5]))
    dt_summary = _summarize_sampling_interval(tracks)
    if fixed_split is not None:
        if fixed_split not in {"train", "validation", "test"}:
            raise ValueError("fixed_split must be train, validation or test")
        splits = {
            "train": sorted(tracks) if fixed_split == "train" else [],
            "validation": sorted(tracks) if fixed_split == "validation" else [],
            "test": sorted(tracks) if fixed_split == "test" else [],
        }
        split_strategy = "preserved_source_partition"
        target_splits = (fixed_split,)
    else:
        splits = split_by_agent(tracks, seed=seed)
        split_strategy = "agent_disjoint_within_scene"
        target_splits = ("train", "validation", "test")

    windows = make_windows(
        tracks,
        splits,
        history_length=history_length,
        prediction_horizon=prediction_horizon,
        stride=stride,
        dataset=dataset,
        scene=scene,
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    # Guard against silently overwriting earlier partitions
    for split_name in target_splits:
        destination = output / f"{dataset.lower()}_{scene.lower()}_{split_name}.jsonl"
        if destination.exists() and not overwrite:
            raise FileExistsError(
                f"Partition file already exists: {destination}. "
                "Use a distinct scene/output_dir or pass overwrite=True."
            )

    for split_name in target_splits:
        destination = output / f"{dataset.lower()}_{scene.lower()}_{split_name}.jsonl"
        with destination.open("w", encoding="utf-8") as handle:
            for window in windows:
                if window.split == split_name:
                    handle.write(json.dumps(asdict(window), allow_nan=False) + "\n")

    window_counts = {
        name: sum(window.split == name for window in windows)
        for name in ("train", "validation", "test")
    }

    manifest_path = output / f"{dataset.lower()}_{scene.lower()}_manifest.json"
    if fixed_split is not None:
        partition_manifest = {
            "schema_version": "2.0",
            "data_origin": "real_world_observed",
            "dataset": dataset,
            "scene": scene,
            "source_file": str(source),
            "coordinate_units": "metres",
            "time_units": "seconds",
            "sampling_interval_seconds": dt_summary["median_dt_seconds"],
            "sampling_interval_summary": dt_summary,
            "trajectory_category": TrajectoryCategory.OBSERVED.value,
            "split_strategy": split_strategy,
            "source_split": fixed_split,
            "random_seed": None,
            "history_length_observations": history_length,
            "prediction_horizon_observations": prediction_horizon,
            "validation": validation,
            "agents": splits[fixed_split],
            "window_count": window_counts[fixed_split],
        }
        (output / f"{dataset.lower()}_{scene.lower()}_{fixed_split}_manifest.json").write_text(
            json.dumps(partition_manifest, indent=2, allow_nan=False), encoding="utf-8"
        )

        # Merge into combined scene manifest without discarding other partitions
        if manifest_path.exists():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            existing_counts = dict(existing.get("window_counts", {"train": 0, "validation": 0, "test": 0}))
            existing_agents = dict(existing.get("split_agents", {"train": [], "validation": [], "test": []}))
            existing_partitions = dict(existing.get("partitions", {}))
            if fixed_split in existing_partitions and not overwrite:
                raise FileExistsError(
                    f"Partition '{fixed_split}' already recorded in {manifest_path}. "
                    "Pass overwrite=True to replace it."
                )
            existing_counts[fixed_split] = window_counts[fixed_split]
            existing_agents[fixed_split] = splits[fixed_split]
            existing_partitions[fixed_split] = {
                "source_file": str(source),
                "sampling_interval_seconds": dt_summary["median_dt_seconds"],
                "validation": validation,
                "window_count": window_counts[fixed_split],
            }
            manifest = existing
            manifest["window_counts"] = existing_counts
            manifest["split_agents"] = existing_agents
            manifest["partitions"] = existing_partitions
            manifest["source_split"] = sorted(existing_partitions.keys())
        else:
            manifest = {
                "schema_version": "2.0",
                "data_origin": "real_world_observed",
                "dataset": dataset,
                "scene": scene,
                "source_file": str(source),
                "coordinate_units": "metres",
                "time_units": "seconds",
                "sampling_interval_seconds": dt_summary["median_dt_seconds"],
                "sampling_interval_summary": dt_summary,
                "trajectory_category": TrajectoryCategory.OBSERVED.value,
                "split_strategy": split_strategy,
                "source_split": fixed_split,
                "random_seed": None,
                "history_length_observations": history_length,
                "prediction_horizon_observations": prediction_horizon,
                "validation": validation,
                "split_agents": splits,
                "window_counts": window_counts,
                "partitions": {
                    fixed_split: {
                        "source_file": str(source),
                        "sampling_interval_seconds": dt_summary["median_dt_seconds"],
                        "validation": validation,
                        "window_count": window_counts[fixed_split],
                    }
                },
                "important_note": (
                    "ETH/UCY/SDD are real-world pedestrian-motion datasets, not emergency-evacuation "
                    "ground truth. Keep benchmark metrics separate from GenEvac evacuation metrics."
                ),
            }
    else:
        manifest = {
            "schema_version": "2.0",
            "data_origin": "real_world_observed",
            "dataset": dataset,
            "scene": scene,
            "source_file": str(source),
            "coordinate_units": "metres",
            "time_units": "seconds",
            "sampling_interval_seconds": dt_summary["median_dt_seconds"],
            "sampling_interval_summary": dt_summary,
            "trajectory_category": TrajectoryCategory.OBSERVED.value,
            "split_strategy": split_strategy,
            "source_split": None,
            "random_seed": seed,
            "history_length_observations": history_length,
            "prediction_horizon_observations": prediction_horizon,
            "validation": validation,
            "split_agents": splits,
            "window_counts": window_counts,
            "important_note": (
                "ETH/UCY/SDD are real-world pedestrian-motion datasets, not emergency-evacuation "
                "ground truth. Keep benchmark metrics separate from GenEvac evacuation metrics."
            ),
        }

    manifest_path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8"
    )
    return manifest


def export_eth_ucy_loso_subset(
    raw_subset_dir: str | Path,
    output_dir: str | Path,
    *,
    target_dataset: str,
    history_length: int = 8,
    prediction_horizon: int = 12,
    stride: int = 1,
    seconds_per_source_frame: float = 0.04,
    sampling_stride: int = 1,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export one ETH/UCY leave-one-scene-out subset preserving official train/val/test folders.

    Expects ``raw_subset_dir`` to contain ``train/``, ``val/`` (or ``validation/``), and ``test/``
    subdirectories with ETH/UCY ``.txt`` files. Windows are generated per source file so trajectories
    never cross scene or split boundaries.
    """
    if target_dataset not in {"ETH", "HOTEL", "UNIV", "ZARA1", "ZARA2"}:
        raise ValueError(f"target_dataset must be one of ETH, HOTEL, UNIV, ZARA1, ZARA2; got {target_dataset!r}")
    subset_root = Path(raw_subset_dir)
    if not subset_root.is_dir():
        raise FileNotFoundError(f"LOSO subset directory not found: {subset_root}")

    split_dirs = {
        "train": subset_root / "train",
        "validation": subset_root / "val" if (subset_root / "val").is_dir() else subset_root / "validation",
        "test": subset_root / "test",
    }
    for split_name, sdir in split_dirs.items():
        if not sdir.is_dir():
            raise FileNotFoundError(f"Missing '{split_name}' directory under {subset_root}")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    scene_tag = f"{target_dataset.lower()}_loso"

    for split_name in ("train", "validation", "test"):
        dest = output / f"{target_dataset.lower()}_{scene_tag}_{split_name}.jsonl"
        if dest.exists() and not overwrite:
            raise FileExistsError(f"LOSO output file already exists: {dest}. Pass overwrite=True to replace.")

    all_windows: dict[str, list[DatasetWindow]] = {"train": [], "validation": [], "test": []}
    source_files_meta: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    all_deltas: list[float] = []

    for split_name, sdir in split_dirs.items():
        txt_files = sorted(p for p in sdir.iterdir() if p.is_file() and p.suffix.lower() == ".txt")
        if not txt_files:
            raise ValueError(f"No .txt trajectory files found in {sdir}")
        for txt_path in txt_files:
            tracks = load_eth_ucy(
                txt_path,
                seconds_per_source_frame=seconds_per_source_frame,
                sampling_stride=sampling_stride,
            )
            validation = validate_trajectories(tracks)
            if not validation["valid"]:
                raise ValueError(f"Invalid trajectories in {txt_path}: {validation['errors'][:3]}")
            dt_info = _summarize_sampling_interval(tracks)
            if dt_info["median_dt_seconds"] is not None:
                all_deltas.append(float(dt_info["median_dt_seconds"]))
            file_scene = txt_path.stem
            file_splits = {split_name: sorted(tracks)}
            file_windows = make_windows(
                tracks,
                file_splits,
                history_length=history_length,
                prediction_horizon=prediction_horizon,
                stride=stride,
                dataset=target_dataset,
                scene=file_scene,
            )
            all_windows[split_name].extend(file_windows)
            source_files_meta[split_name].append({
                "file": str(txt_path),
                "source_dataset": identify_dataset(txt_path),
                "scene": file_scene,
                "agents": validation["agents"],
                "observations": validation["observations"],
                "sampling_interval_seconds": dt_info["median_dt_seconds"],
                "windows": len(file_windows),
            })

    for split_name in ("train", "validation", "test"):
        dest = output / f"{target_dataset.lower()}_{scene_tag}_{split_name}.jsonl"
        with dest.open("w", encoding="utf-8") as handle:
            for window in all_windows[split_name]:
                handle.write(json.dumps(asdict(window), allow_nan=False) + "\n")

    median_dt = sorted(all_deltas)[len(all_deltas) // 2] if all_deltas else None
    manifest = {
        "schema_version": "2.0",
        "data_origin": "real_world_observed",
        "dataset": target_dataset,
        "scene": scene_tag,
        "source_dir": str(subset_root),
        "coordinate_units": "metres",
        "time_units": "seconds",
        "sampling_interval_seconds": median_dt,
        "trajectory_category": TrajectoryCategory.OBSERVED.value,
        "split_strategy": "leave_one_scene_out",
        "source_split": ["train", "validation", "test"],
        "random_seed": None,
        "history_length_observations": history_length,
        "prediction_horizon_observations": prediction_horizon,
        "stride": stride,
        "source_files": source_files_meta,
        "window_counts": {k: len(v) for k, v in all_windows.items()},
        "important_note": (
            "ETH/UCY leave-one-scene-out real-world pedestrian-motion benchmark. "
            "Not emergency-evacuation ground truth; keep separate from GenEvac simulation metrics."
        ),
    }
    (output / f"{target_dataset.lower()}_{scene_tag}_manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8"
    )
    return manifest


# ---------------------------------------------------------------------------
# Coordinate normalization, temporal resampling with gap guard, scene splits
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoordinateTransform:
    """Invertible affine coordinate transform between source and internal metres.

    Internal convention: top-left origin (0, 0), +X right, +Y down, metres.
    ``to_internal(x, y)`` converts source coordinates into internal metres.
    ``to_source(x_int, y_int)`` converts internal predictions back to source
    coordinates for visualization and benchmark reporting.
    """

    source_units: str = "metres"
    target_units: str = "metres"
    scale_x: float = 1.0
    scale_y: float = 1.0
    offset_x: float = 0.0
    offset_y: float = 0.0
    flip_y: bool = False
    source_fps: float | None = None

    def __post_init__(self) -> None:
        for name, val in (
            ("scale_x", self.scale_x),
            ("scale_y", self.scale_y),
            ("offset_x", self.offset_x),
            ("offset_y", self.offset_y),
        ):
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val!r}")
        if self.scale_x == 0.0 or self.scale_y == 0.0:
            raise ValueError("scale_x and scale_y must be non-zero for invertibility")
        if self.source_fps is not None and (not math.isfinite(self.source_fps) or self.source_fps <= 0.0):
            raise ValueError(f"source_fps must be finite positive, got {self.source_fps!r}")

    def to_internal(self, x: float, y: float) -> tuple[float, float]:
        x_int = (float(x) - self.offset_x) * self.scale_x
        y_raw = (float(y) - self.offset_y) * self.scale_y
        y_int = -y_raw if self.flip_y else y_raw
        return x_int, y_int

    def to_source(self, x_int: float, y_int: float) -> tuple[float, float]:
        y_unflipped = -float(y_int) if self.flip_y else float(y_int)
        x_src = (float(x_int) / self.scale_x) + self.offset_x
        y_src = (y_unflipped / self.scale_y) + self.offset_y
        return x_src, y_src


def normalize_tracks(
    tracks: Mapping[str, Sequence[TrajectoryObservation]],
    transform: CoordinateTransform,
) -> dict[str, list[TrajectoryObservation]]:
    """Apply ``CoordinateTransform.to_internal`` to all tracks without mutating inputs."""
    normalized: dict[str, list[TrajectoryObservation]] = {}
    for agent_id, seq in tracks.items():
        out_seq: list[TrajectoryObservation] = []
        for obs in seq:
            x_int, y_int = transform.to_internal(obs.x, obs.y)
            out_seq.append(
                TrajectoryObservation(
                    agent_id=obs.agent_id,
                    step_index=obs.step_index,
                    timestamp=obs.timestamp,
                    x=x_int,
                    y=y_int,
                    category=obs.category,
                )
            )
        normalized[agent_id] = out_seq
    return normalized


def resample_track_with_gap_guard(
    observations: Sequence[TrajectoryObservation],
    *,
    target_dt: float,
    max_gap_seconds: float,
) -> list[list[TrajectoryObservation]]:
    """Linearly resample a track onto ``target_dt`` without bridging gaps > ``max_gap_seconds``.

    If a gap between consecutive observations exceeds ``max_gap_seconds``, the track
    is split into separate contiguous segments instead of silently interpolating
    across missing data. Duplicate or non-increasing timestamps raise ``ValueError``.
    """
    if not math.isfinite(target_dt) or target_dt <= 0.0:
        raise ValueError(f"target_dt must be finite positive, got {target_dt!r}")
    if not math.isfinite(max_gap_seconds) or max_gap_seconds <= 0.0:
        raise ValueError(f"max_gap_seconds must be finite positive, got {max_gap_seconds!r}")
    if len(observations) < 2:
        return []

    # Validate strict monotonic timestamps and split at large gaps
    segments: list[list[TrajectoryObservation]] = []
    current: list[TrajectoryObservation] = [observations[0]]
    for prev, curr in zip(observations, observations[1:]):
        dt = float(curr.timestamp) - float(prev.timestamp)
        if dt <= 0.0:
            raise ValueError(
                f"Duplicate or non-increasing timestamp for agent '{curr.agent_id}': "
                f"{curr.timestamp} <= {prev.timestamp}"
            )
        if dt > max_gap_seconds + 1e-9:
            if len(current) >= 2:
                segments.append(current)
            current = [curr]
        else:
            current.append(curr)
    if len(current) >= 2:
        segments.append(current)

    resampled_segments: list[list[TrajectoryObservation]] = []
    for seg in segments:
        t_start = float(seg[0].timestamp)
        t_end = float(seg[-1].timestamp)
        n_steps = int(math.floor((t_end - t_start + 1e-9) / target_dt)) + 1
        if n_steps < 2:
            continue
        out: list[TrajectoryObservation] = []
        src_idx = 0
        for step in range(n_steps):
            t_q = round(t_start + step * target_dt, 6)
            while src_idx + 1 < len(seg) - 1 and float(seg[src_idx + 1].timestamp) < t_q:
                src_idx += 1
            o0 = seg[src_idx]
            o1 = seg[min(src_idx + 1, len(seg) - 1)]
            dt_seg = float(o1.timestamp) - float(o0.timestamp)
            if dt_seg <= 1e-12:
                alpha = 0.0
            else:
                alpha = max(0.0, min(1.0, (t_q - float(o0.timestamp)) / dt_seg))
            x_q = float(o0.x) + alpha * (float(o1.x) - float(o0.x))
            y_q = float(o0.y) + alpha * (float(o1.y) - float(o0.y))
            out.append(
                TrajectoryObservation(
                    agent_id=o0.agent_id,
                    step_index=step,
                    timestamp=t_q,
                    x=x_q,
                    y=y_q,
                    category=o0.category,
                )
            )
        resampled_segments.append(out)
    return resampled_segments


def split_by_scene(
    scene_ids: Sequence[str],
    *,
    test_scenes: Sequence[str] | None = None,
    val_scenes: Sequence[str] | None = None,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Deterministic scene-level split ensuring no scene appears in multiple partitions.

    Supports explicit leave-one-scene-out (``test_scenes=['eth']``) or deterministic
    seeded assignment across ``train``, ``validation``, and ``test``.
    """
    unique = list(dict.fromkeys(scene_ids))
    if len(unique) != len(scene_ids):
        raise ValueError("Duplicate scene IDs provided to split_by_scene")
    if len(unique) < 2:
        raise ValueError(f"At least 2 scenes are required for scene-level splitting, got {len(unique)}")

    test_set = list(test_scenes) if test_scenes is not None else []
    val_set = list(val_scenes) if val_scenes is not None else []
    unknown = [s for s in test_set + val_set if s not in unique]
    if unknown:
        raise ValueError(f"Unknown scene IDs specified in split_by_scene: {unknown}")
    overlap = set(test_set) & set(val_set)
    if overlap:
        raise ValueError(f"Scenes cannot belong to both validation and test: {sorted(overlap)}")

    remaining = [s for s in unique if s not in set(test_set) and s not in set(val_set)]
    rng = random.Random(seed)
    rng.shuffle(remaining)

    if not test_set:
        test_set = [remaining.pop()]
    if not val_set and len(remaining) >= 2:
        val_set = [remaining.pop()]

    return {
        "train": sorted(remaining),
        "validation": sorted(val_set),
        "test": sorted(test_set),
    }


def check_scene_leakage(
    scene_splits: Mapping[str, Sequence[str]],
    *,
    windows_by_split: Mapping[str, Sequence[Any]] | None = None,
) -> list[str]:
    """Verify no scene appears in more than one split and no window crosses scene boundaries."""
    errors: list[str] = []
    seen: dict[str, str] = {}
    for split_name, scenes in scene_splits.items():
        for sc in scenes:
            prev = seen.get(sc)
            if prev is not None and prev != split_name:
                errors.append(f"scene '{sc}' leaked across splits '{prev}' and '{split_name}'")
            seen[sc] = split_name

    if windows_by_split is not None:
        for split_name, windows in windows_by_split.items():
            allowed = set(scene_splits.get(split_name, ()))
            for win in windows:
                sc = getattr(win, "scene", None)
                if sc is None and isinstance(win, Mapping):
                    sc = win.get("scene")
                if sc not in allowed:
                    errors.append(
                        f"window from scene '{sc}' found in split '{split_name}' (allowed={sorted(allowed)})"
                    )
    return errors


def write_scene_split_manifest(
    scene_splits: Mapping[str, Sequence[str]],
    dest: str | Path,
    *,
    strategy: str = "scene_level_split",
    seed: int | None = 42,
    extra_meta: Mapping[str, Any] | None = None,
) -> Path:
    """Persist a deterministic scene-level split manifest to JSON."""
    errors = check_scene_leakage(scene_splits)
    if errors:
        raise ValueError("Cannot write leaking scene split manifest: " + "; ".join(errors))
    payload: dict[str, Any] = {
        "schema_version": "2.0",
        "split_strategy": strategy,
        "seed": seed,
        "splits": {k: list(v) for k, v in scene_splits.items()},
    }
    if extra_meta:
        payload.update(dict(extra_meta))
    out = Path(dest)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out
