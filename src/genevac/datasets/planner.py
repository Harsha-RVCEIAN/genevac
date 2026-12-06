"""Experiment planner and deterministic run identity generator for GenEvac datasets.

Handles:
- Canonical JSON serialization of run specifications
- 64-character SHA-256 fingerprint generation
- 16-character hexadecimal fingerprint suffix generation
- Collision-proof deterministic run ID creation
- Cartesian parameter expansion for matrix sweeps
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from genevac.datasets.config import (
    ExperimentMatrixConfig,
    LayoutVariantSpec,
    PlannedRunSpec,
    PopulationVariantSpec,
    SimulationStoppingCondition,
)


def compute_run_specification_fingerprint(spec_dict: dict[str, Any]) -> tuple[str, str]:
    """Compute the deterministic full SHA-256 and 16-char suffix from a canonical spec dict.

    Guarantees:
    - Recursive key sorting
    - Compact separators (no extraneous whitespace)
    - Grisu3/Ryu IEEE 754 float formatting (deterministic in Python 3.8+)
    """
    canonical_bytes = json.dumps(
        spec_dict,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")

    full_fingerprint = hashlib.sha256(canonical_bytes).hexdigest()
    suffix = full_fingerprint[:16]
    return full_fingerprint, suffix


def build_run_id(
    layout_family: str,
    pop_count: int,
    env_seed: int,
    pop_seed: int,
    fingerprint_suffix: str,
) -> str:
    """Build a deterministic, collision-proof run identifier with a human-readable prefix."""
    fam = layout_family.strip().lower()
    return f"run_{fam}_c{pop_count}_e{env_seed}_p{pop_seed}_{fingerprint_suffix}"


class ExperimentPlanner:
    """Expands experiment matrices into deterministic sequences of PlannedRunSpec."""

    @staticmethod
    def create_planned_spec(
        layout: LayoutVariantSpec,
        env_seed: int,
        population: PopulationVariantSpec,
        pop_seed: int,
        dt: float = 0.1,
        observation_interval: float = 0.4,
        stopping_condition: SimulationStoppingCondition | None = None,
        scenario_actions: Sequence[dict[str, Any]] | None = None,
    ) -> PlannedRunSpec:
        """Create a single PlannedRunSpec with calculated canonical fingerprint and run ID."""
        stop_cond = stopping_condition or SimulationStoppingCondition()
        actions = tuple(scenario_actions or ())

        # Canonical dictionary containing all dimensions affecting simulation physics
        spec_content = {
            "layout": layout.to_dict(),
            "env_seed": env_seed,
            "population": population.to_dict(),
            "pop_seed": pop_seed,
            "dt": dt,
            "observation_interval": observation_interval,
            "stopping_condition": stop_cond.to_dict(),
            "scenario_actions": list(actions),
        }

        full_fp, suffix = compute_run_specification_fingerprint(spec_content)
        run_id = build_run_id(
            layout_family=layout.family,
            pop_count=population.count,
            env_seed=env_seed,
            pop_seed=pop_seed,
            fingerprint_suffix=suffix,
        )

        return PlannedRunSpec(
            run_id=run_id,
            full_spec_fingerprint=full_fp,
            layout=layout,
            env_seed=env_seed,
            population=population,
            pop_seed=pop_seed,
            dt=dt,
            observation_interval=observation_interval,
            stopping_condition=stop_cond,
            scenario_actions=actions,
        )

    @classmethod
    def plan_matrix(cls, matrix: ExperimentMatrixConfig) -> list[PlannedRunSpec]:
        """Expand a matrix configuration into an ordered list of planned run specifications.

        Cartesian expansion order is deterministic:
        layouts -> env_seeds -> populations -> pop_seeds
        """
        planned_runs: list[PlannedRunSpec] = []
        seen_run_ids: dict[str, str] = {}  # run_id -> full_fingerprint

        for layout in matrix.layouts:
            for env_seed in sorted(matrix.env_seeds):
                for pop in matrix.populations:
                    for pop_seed in sorted(matrix.pop_seeds):
                        spec = cls.create_planned_spec(
                            layout=layout,
                            env_seed=env_seed,
                            population=pop,
                            pop_seed=pop_seed,
                            dt=matrix.dt,
                            observation_interval=matrix.observation_interval,
                            stopping_condition=matrix.stopping_condition,
                            scenario_actions=matrix.scenario_actions,
                        )

                        # Validate that within this matrix sweep no contradictory runs collide
                        if spec.run_id in seen_run_ids:
                            existing_fp = seen_run_ids[spec.run_id]
                            if existing_fp != spec.full_spec_fingerprint:
                                raise ValueError(
                                    f"Run ID collision in matrix sweep for '{spec.run_id}': "
                                    f"two different specifications generated the same run ID."
                                )
                            # Identical specification in same matrix sweep: skip duplicate
                            continue

                        seen_run_ids[spec.run_id] = spec.full_spec_fingerprint
                        planned_runs.append(spec)

        return planned_runs

