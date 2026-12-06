"""Filesystem storage manager and atomic commit handler for GenEvac datasets.

Handles:
- Co-located staging/ and runs/ directory hierarchies on the same filesystem
- Single atomic directory commit via os.replace()
- Deduplication and fingerprinting of reusable environments
- Full 64-char fingerprint conflict detection
- Safe retry handling (SKIP_EXISTING vs OVERWRITE_EXISTING)
- Manifest generation and automatic recovery/reconciliation
- Interrupted staging cleanup
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any, Optional, Tuple

from genevac.datasets.config import ConflictResolution, PlannedRunSpec, RunIdCollisionError, StagingError
from genevac.environment.models import Building
from genevac.environment.serialization import building_to_dict


class DatasetWriter:
    """Manages the local filesystem lifecycle of a dataset."""

    def __init__(self, root_dir: Path | str) -> None:
        self.root_dir = Path(root_dir)
        self.staging_dir = self.root_dir / "staging"
        self.runs_dir = self.root_dir / "runs"
        self.environments_dir = self.root_dir / "environments"
        self.manifest_file = self.root_dir / "manifest.json"

        # Ensure directory structure exists
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.environments_dir.mkdir(parents=True, exist_ok=True)

    def stage_run(self, run_id: str) -> Path:
        """Create an isolated temporary staging directory for a run."""
        run_staging = self.staging_dir / f".tmp_{run_id}"
        if run_staging.exists():
            shutil.rmtree(run_staging, ignore_errors=True)
        run_staging.mkdir(parents=True, exist_ok=True)
        return run_staging

    def save_environment(
        self,
        building: Building,
        layout_family: str,
        env_seed: int,
    ) -> Tuple[str, Path]:
        """Save a serialized Building JSON once and return its deterministic ID and path.

        Computes SHA-256 fingerprint of the canonical building dict representation.
        """
        bldg_dict = building_to_dict(building)
        canonical_bytes = json.dumps(
            bldg_dict,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")

        env_hash = hashlib.sha256(canonical_bytes).hexdigest()
        env_id = f"env_{layout_family.lower()}_s{env_seed}_{env_hash[:16]}"
        env_path = self.environments_dir / f"{env_id}.json"

        # Deduplication: if environment already exists on disk, reuse it
        if not env_path.exists():
            tmp_env_path = self.environments_dir / f".tmp_{env_id}.json"
            with open(tmp_env_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "env_id": env_id,
                        "layout_family": layout_family,
                        "env_seed": env_seed,
                        "fingerprint": env_hash,
                        "building": bldg_dict,
                    },
                    f,
                    indent=2,
                    sort_keys=True,
                )
            os.replace(tmp_env_path, env_path)

        return env_id, env_path

    def commit_run(
        self,
        run_staging: Path,
        run_id: str,
        spec: PlannedRunSpec,
        conflict_resolution: ConflictResolution = ConflictResolution.SKIP_EXISTING,
    ) -> Path:
        """Atomically commit a verified staged run directory to runs/{run_id}.

        Guarantees:
        - Detects fingerprint conflicts: raises RunIdCollisionError if target exists with different fingerprint
        - Respects SKIP_EXISTING and OVERWRITE_EXISTING policies
        - Performs single directory rename via os.replace
        """
        target_dir = self.runs_dir / run_id

        if target_dir.exists():
            summary_path = target_dir / "summary.json"
            if not summary_path.exists():
                # Corrupted target directory; remove it
                shutil.rmtree(target_dir, ignore_errors=True)
            else:
                try:
                    with open(summary_path, "r", encoding="utf-8") as f:
                        existing_summary = json.load(f)
                    existing_fp = existing_summary.get("full_spec_fingerprint", "")
                except Exception as err:
                    raise StagingError(f"Failed to read existing summary for '{run_id}': {err}") from err

                # Collision conflict check
                if existing_fp != spec.full_spec_fingerprint:
                    raise RunIdCollisionError(
                        f"Run ID conflict for '{run_id}': "
                        f"existing run has full fingerprint {existing_fp}, "
                        f"but planned specification has {spec.full_spec_fingerprint}. "
                        f"Aborting commit to prevent data corruption."
                    )

                # Identical fingerprint match
                if conflict_resolution == ConflictResolution.FAIL_ON_CONFLICT:
                    raise RunIdCollisionError(f"Run '{run_id}' already exists and conflict_resolution is FAIL_ON_CONFLICT.")
                elif conflict_resolution == ConflictResolution.SKIP_EXISTING:
                    # Clean up temporary staging directory and reuse existing committed run
                    shutil.rmtree(run_staging, ignore_errors=True)
                    return target_dir
                elif conflict_resolution == ConflictResolution.OVERWRITE_EXISTING:
                    shutil.rmtree(target_dir, ignore_errors=True)

        # Atomic commit via single directory rename on same filesystem
        try:
            os.replace(run_staging, target_dir)
        except Exception as err:
            raise StagingError(f"Atomic commit failed for '{run_id}': {err}") from err

        return target_dir

    def cleanup_staging(self) -> int:
        """Purge any uncommitted .tmp_* folders remaining in staging/."""
        purged = 0
        if not self.staging_dir.exists():
            return 0

        for item in self.staging_dir.iterdir():
            if item.is_dir() and item.name.startswith(".tmp_"):
                shutil.rmtree(item, ignore_errors=True)
                purged += 1
        return purged

    def reconcile_manifest(
        self,
        dataset_name: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Scan committed runs and update/reconcile manifest.json atomically.

        Recovers any committed run directories missing from the manifest.
        """
        runs_list: list[dict[str, Any]] = []
        environments_set: set[str] = set()

        # Iterate over all committed run directories in sorted order
        for run_dir in sorted(self.runs_dir.iterdir(), key=lambda p: p.name):
            if not run_dir.is_dir() or run_dir.name.startswith("."):
                continue

            summary_file = run_dir / "summary.json"
            if not summary_file.exists():
                continue

            try:
                with open(summary_file, "r", encoding="utf-8") as f:
                    summary = json.load(f)
                run_id = summary.get("run_id", run_dir.name)
                exec_info = summary.get("execution", {})
                pop_info = summary.get("population_summary", {})
                outcome_info = summary.get("evacuation_outcome", {})

                runs_list.append(
                    {
                        "run_id": run_id,
                        "full_spec_fingerprint": summary.get("full_spec_fingerprint", ""),
                        "status": exec_info.get("status", "UNKNOWN"),
                        "termination_reason": exec_info.get("termination_reason", "UNKNOWN"),
                        "termination_detail": exec_info.get("termination_detail", "unknown"),
                        "step_count": exec_info.get("step_count", 0),
                        "sim_duration_sec": exec_info.get("sim_duration_sec", 0.0),
                        "initial_count": pop_info.get("initial_count", 0),
                        "evacuated_count": pop_info.get("evacuated_count", 0),
                        "blocked_count": pop_info.get("blocked_count", 0),
                        "active_count": pop_info.get("active_count", 0),
                        "inactive_count": pop_info.get("inactive_count", 0),
                        "evacuation_rate_pct": outcome_info.get("evacuation_rate_pct", 0.0),
                        "is_full_evacuation": outcome_info.get("is_full_evacuation", False),
                        "trajectories_file": f"runs/{run_id}/trajectories.jsonl",
                        "events_file": f"runs/{run_id}/events.jsonl",
                        "summary_file": f"runs/{run_id}/summary.json",
                    }
                )
            except Exception:
                continue

        # Scan environments directory
        for env_file in sorted(self.environments_dir.iterdir(), key=lambda p: p.name):
            if env_file.is_file() and env_file.name.endswith(".json") and not env_file.name.startswith("."):
                environments_set.add(env_file.stem)

        manifest_data = {
            "dataset_name": dataset_name,
            "total_runs": len(runs_list),
            "total_environments": len(environments_set),
            "environments": sorted(environments_set),
            "runs": runs_list,
            "metadata": metadata or {},
        }

        # Write manifest atomically
        tmp_manifest = self.root_dir / ".tmp_manifest.json"
        with open(tmp_manifest, "w", encoding="utf-8") as f:
            json.dump(manifest_data, f, indent=2, sort_keys=True)
        os.replace(tmp_manifest, self.manifest_file)

        return manifest_data

