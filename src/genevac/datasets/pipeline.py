"""Master dataset pipeline orchestrator for GenEvac-Sentinel.

Coordinates:
- Experiment planning from matrix configurations
- Building caching and deduplication
- Staging and execution of simulation runs
- Run validation and atomic directory commit
- Manifest reconciliation and error handling
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

from genevac.datasets.config import (
    ConflictResolution,
    DatasetConfig,
    DatasetError,
    DatasetValidationError,
    ExperimentMatrixConfig,
    FailurePolicy,
    PlannedRunSpec,
    RunIdCollisionError,
)
from genevac.datasets.planner import ExperimentPlanner
from genevac.datasets.runner import SimulationRunExecutor, create_building_for_spec
from genevac.datasets.validation import DatasetValidator, RunValidator
from genevac.datasets.writer import DatasetWriter
from genevac.experiments.scenario import RunStatus
from genevac.environment.models import Building

logger = logging.getLogger(__name__)


class DatasetPipeline:
    """Master pipeline managing end-to-end dataset generation."""

    def __init__(self, config: DatasetConfig) -> None:
        self.config = config
        self.writer = DatasetWriter(root_dir=config.output_dir)

    def execute_single_run(
        self,
        spec: PlannedRunSpec,
        building: Optional[Building] = None,
    ) -> dict[str, Any]:
        """Execute and commit a single planned run specification."""
        # 1. Environment caching and deduplication
        active_bldg = building or create_building_for_spec(spec)
        env_id, _ = self.writer.save_environment(
            building=active_bldg,
            layout_family=spec.layout.family,
            env_seed=spec.env_seed,
        )

        # 2. Stage run in staging/.tmp_{run_id}
        staging_dir = self.writer.stage_run(spec.run_id)

        try:
            # 3. Execute simulation run
            summary = SimulationRunExecutor.execute(
                spec=spec,
                staging_dir=staging_dir,
                building=active_bldg,
            )

            # Check if simulation ended in failure/error
            if summary.get("execution", {}).get("status") == RunStatus.FAILED.value:
                raise DatasetError(
                    f"Simulation run '{spec.run_id}' failed: "
                    f"{summary.get('execution', {}).get('termination_detail')}"
                )

            # 4. Validate staged output before committing
            RunValidator.validate_run_directory(staging_dir, expected_spec=spec)

            # 5. Commit atomically to runs/{run_id}
            committed_dir = self.writer.commit_run(
                run_staging=staging_dir,
                run_id=spec.run_id,
                spec=spec,
                conflict_resolution=self.config.conflict_resolution,
            )

            # 6. Reconcile manifest
            self.writer.reconcile_manifest(
                dataset_name=self.config.dataset_name,
                metadata=self.config.metadata,
            )

            return summary

        except Exception as err:
            if self.config.failure_policy == FailurePolicy.CLEANUP_ON_FAIL:
                import shutil
                shutil.rmtree(staging_dir, ignore_errors=True)
            raise

    def execute_matrix(self, matrix: ExperimentMatrixConfig) -> dict[str, Any]:
        """Execute a full matrix parameter sweep into the configured dataset directory."""
        # 1. Clean up any stale staging folders from past interrupted runs
        self.writer.cleanup_staging()

        # 2. Plan all runs deterministically
        planned_runs = ExperimentPlanner.plan_matrix(matrix)

        # 3. Environment cache: (family, variant_name, canonical_params_json, env_seed) -> Building
        bldg_cache: dict[tuple[str, str, str, int], Building] = {}

        results: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []

        for spec in planned_runs:
            canonical_layout_params = json.dumps(
                spec.layout.parameters,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            )
            cache_key = (
                spec.layout.family.strip().lower(),
                spec.layout.variant_name,
                canonical_layout_params,
                spec.env_seed,
            )
            if cache_key not in bldg_cache:
                bldg = create_building_for_spec(spec)
                bldg_cache[cache_key] = bldg
                self.writer.save_environment(
                    building=bldg,
                    layout_family=spec.layout.family,
                    env_seed=spec.env_seed,
                )
            else:
                bldg = bldg_cache[cache_key]

            # Execute run with policy handling
            try:
                summary = self.execute_single_run(spec, building=bldg)
                results.append(summary)
            except RunIdCollisionError:
                # Fatal collision across genuinely different configurations
                raise
            except Exception as err:
                failures.append({
                    "run_id": spec.run_id,
                    "error": str(err),
                })
                if self.config.failure_policy == FailurePolicy.FAIL_FAST:
                    raise DatasetError(f"Matrix run failed fast on '{spec.run_id}': {err}") from err

        # 4. Final manifest reconciliation and dataset validation
        manifest = self.writer.reconcile_manifest(
            dataset_name=self.config.dataset_name,
            metadata=self.config.metadata,
        )

        validation_result = DatasetValidator.validate_dataset(self.config.output_dir)

        return {
            "dataset_name": self.config.dataset_name,
            "total_planned": len(planned_runs),
            "total_completed": len(results),
            "total_failed": len(failures),
            "runs": results,
            "failures": failures,
            "manifest": manifest,
            "validation": validation_result,
        }

