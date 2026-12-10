# GenEvac-Sentinel: Dataset Generation Design & User Guide

## 1. Filesystem Layout

All generated files reside within the configured dataset output directory:

```text
datasets/{dataset_name}/
├── manifest.json                      # Master index, environment registry, and run summaries
├── environments/                      # Lossless serialized building JSONs (deduplicated by fingerprint)
│   ├── env_bottleneck_s42_1634c3d95df4b2e3.json
│   ├── env_open_hall_s42_89e410b2a7c5df11.json
│   └── env_corridor_network_s42_77ad90e4f2105cb9.json
├── staging/                           # Transient scratch workspace for active simulations
│   └── .tmp_{run_id}/                 # Purged automatically upon completion or recovery
└── runs/                              # Committed, fully validated simulation runs
    └── run_{family}_c{pop}_e{env}_p{pop}_{fingerprint_suffix}/
        ├── trajectories.jsonl         # Streaming JSONL trajectory records
        ├── events.jsonl               # Native and synthesized simulation events
        └── summary.json               # Run metadata, metrics, and execution status
```

---

## 2. Schemas and Record Formats

### Trajectory Stream: `trajectories.jsonl`
One compact JSON line per pedestrian observation at each observation tick:
```json
{"run_id":"run_bottleneck_c4_e42_p101_1634c3d95df4b2e3","agent_id":"ped_c4_0001","step_index":0,"timestamp":0.0,"x":12.352,"y":4.512,"vx":0.0,"vy":0.0,"speed":0.0,"status":"active","target_exit_id":"exit_egress","category":"simulated"}
{"run_id":"run_bottleneck_c4_e42_p101_1634c3d95df4b2e3","agent_id":"ped_c4_0001","step_index":4,"timestamp":0.4,"x":12.780,"y":4.514,"vx":1.07,"vy":0.01,"speed":1.07,"status":"active","target_exit_id":"exit_egress","category":"simulated"}
```

### Event Stream: `events.jsonl`
```json
{"event_id":"synth_000000_0001","run_id":"run_...","step":0,"timestamp":0.0,"event_type":"spawn","pedestrian_id":"ped_c4_0001","details":{"initial_x":12.352,"initial_y":4.512,"radius":0.25,"preferred_speed":1.2},"synthesized":true}
{"event_id":"evt_000048_0001","run_id":"run_...","step":48,"timestamp":4.8,"event_type":"blocked","pedestrian_id":"ped_c4_0002","details":{"position":[18.0,4.5]},"synthesized":false}
{"event_id":"synth_000072_0002","run_id":"run_...","step":72,"timestamp":7.2,"event_type":"evacuated","pedestrian_id":"ped_c4_0001","details":{"exit_id":"exit_egress","evacuation_time":7.2},"synthesized":true}
```

### Execution Summary: `summary.json`
```json
{
  "run_id": "run_bottleneck_c4_e42_p101_1634c3d95df4b2e3",
  "full_spec_fingerprint": "1634c3d95df4b2e30ce08912ef014a5b6c7d8e9f0123456789abcdef01234567",
  "execution": {
    "status": "SUCCESS",
    "termination_reason": "COMPLETED",
    "termination_detail": "all_terminal",
    "step_count": 84,
    "sim_duration_sec": 8.4,
    "wall_clock_time_sec": 0.045
  },
  "population_summary": {
    "initial_count": 4,
    "evacuated_count": 4,
    "blocked_count": 0,
    "active_count": 0,
    "inactive_count": 0
  },
  "evacuation_outcome": {
    "evacuation_rate_pct": 100.0,
    "is_full_evacuation": true,
    "first_evacuation_time_sec": 4.8,
    "last_evacuation_time_sec": 8.4,
    "mean_evacuation_time_sec": 6.72
  }
}
```

---

## 3. Termination Semantics & Population Classification

The pipeline strictly separates **simulation execution health** from **pedestrian evacuation outcome**:

- **Execution Health (`RunStatus`)**:
  - `RunStatus.SUCCESS`: The simulation ran cleanly to a valid terminal condition without exceptions or cutoffs.
  - `RunStatus.PARTIAL`: The simulation ran cleanly but was halted by a budget constraint (e.g. `max_steps`, `max_duration_sec`, or `stall_guard`).
  - `RunStatus.FAILED`: The simulation aborted due to an unhandled runtime error.
- **Evacuation Outcome**:
  - `evacuation_rate_pct`: Percentage of the initial cohort successfully crossing an exit.
  - `is_full_evacuation`: True if and only if $N_{\text{evacuated}} == N_{\text{initial}} > 0$.
- **Population Conservation Invariant**:
  $$N_{\text{evacuated}} + N_{\text{blocked}} + N_{\text{active}} + N_{\text{inactive}} \equiv N_{\text{initial}}$$

---

## 4. Reproducibility Boundaries

- **Trajectory Streams**: Bitwise and byte-identical across repeat runs under the same Python runtime. Zero wall-clock timestamps are written to `trajectories.jsonl`.
- **Environment Geometry**: 100% deterministic given `(family, parameters, env_seed)`.
- **Population Placement**: 100% deterministic given `(building, pop_config, pop_seed)`.
- **Simulation Kinematics**: Deterministic kinematic updates ordered by sorted `agent_id`.
- **Runtime Metadata**: Wall-clock timestamps (`wall_clock_time_sec`) are restricted to `summary.json`.

---

## 5. Quickstart Example

```python
from pathlib import Path
from genevac.datasets import (
    DatasetConfig,
    DatasetPipeline,
    ExperimentMatrixConfig,
    LayoutVariantSpec,
    PopulationVariantSpec,
    SimulationStoppingCondition,
)

# 1. Define output dataset configuration
config = DatasetConfig(
    dataset_name="evac_benchmark_v1",
    output_dir=Path("./data/evac_benchmark_v1"),
)

# 2. Define multi-dimensional experiment matrix
matrix = ExperimentMatrixConfig(
    matrix_id="benchmark_matrix",
    layouts=[
        LayoutVariantSpec(
            family="bottleneck",
            variant_name="narrow_choke",
            parameters={"room_width": 20.0, "room_height": 12.0, "constriction_width": 1.2},
        ),
        LayoutVariantSpec(
            family="open_hall",
            variant_name="pillars",
            parameters={"width": 25.0, "height": 18.0, "pillar_rows": 2, "pillar_cols": 2},
        ),
    ],
    env_seeds=[42, 43],
    populations=[
        PopulationVariantSpec(count=10, exit_strategy="nearest_reachable"),
        PopulationVariantSpec(count=25, exit_strategy="nearest_reachable"),
    ],
    pop_seeds=[101, 102],
    dt=0.1,
    observation_interval=0.4,
    stopping_condition=SimulationStoppingCondition(max_steps=500, max_duration_sec=50.0),
)

# 3. Instantiate and execute pipeline
pipeline = DatasetPipeline(config)
results = pipeline.execute_matrix(matrix)

print(f"Executed {results['total_completed']} runs cleanly!")
print(f"Dataset valid: {results['validation']['is_valid']}")
```

