# GenEvac-Sentinel: Dataset Generation Pipeline Architecture

## 1. System Overview

The **Dataset Generation Pipeline** (`genevac.datasets`) is the Phase 3 subsystem of GenEvac-Sentinel responsible for systematically generating, executing, recording, validating, and persisting simulation benchmark datasets. It bridges Phase 1 procedural layout generation and Phase 2 population spawning with the authoritative `SimulationEngine`, producing structured, research-grade datasets for downstream trajectory prediction, crowd safety evaluation, and spatial bottleneck analysis.

```mermaid
graph TD
    M[ExperimentMatrixConfig] -->|ExperimentPlanner| P[PlannedRunSpecs + SHA-256 Fingerprints]
    P --> Pipe[DatasetPipeline Orchestrator]
    Pipe -->|env_seed + layout_params| G[Phase 1 Layout Generators]
    G -->|Building instance| W1[DatasetWriter: Save deduplicated env to environments/]
    Pipe -->|pop_seed + population_params| Pop[Phase 2 PopulationGenerator]
    Pop -->|validated cohort| Engine[SimulationEngine]
    Engine -->|step ticks| Rec[TrajectoryStreamWriter: Stream to staging/.tmp_run/trajectories.jsonl]
    Engine -->|events & transitions| EvtRec[EventStreamWriter: Stream to staging/.tmp_run/events.jsonl]
    Engine -->|stopping condition met| Runner[SimulationRunExecutor: Final snapshot & summary.json]
    Runner --> Val[RunValidator: Assert conservation, monotonicity, kinematics]
    Val -->|Passed| Commit[DatasetWriter: Atomic os.replace to runs/run_id/]
    Commit --> Recon[DatasetWriter: Atomic manifest.json reconciliation]
    Recon --> FinalVal[DatasetValidator: Whole-dataset integrity check]
```

---

## 2. Architectural Principles & Boundaries

1. **Non-Invasive Ingestion Boundary**:
   - `SimulationEngine` is consumed strictly as a black box through its public interfaces (`step()`, `get_snapshot()`, `clock`, `registry`, `latest_events`, `building`).
   - The dataset pipeline does not mutate pedestrian state or inject synthetic physics.
2. **Authoritative Trajectory Contract**:
   - Streaming trajectory observations conform directly to the verified `TrajectoryObservation` contract in `genevac.prediction.data_contract`.
   - Trajectory records maintain high numeric precision without downsampling truncation.
3. **Bounded Memory & Streaming I/O ($O(1)$ Memory)**:
   - While `PedestrianState.trajectory_history` has a bounded FIFO buffer of 100 samples, `TrajectoryStreamWriter` intercepts observations at every observation tick and writes them to disk in real time.
   - Simulations of arbitrary length execute within constant working RAM.
4. **Collision-Proof Identity**:
   - Every run specification is canonicalized into a 64-character SHA-256 fingerprint.
   - Run IDs feature a 16-hex-character fingerprint suffix ($2^{64}$ states). Run ID collisions against different configurations are detected and aborted safely.
5. **Crash-Safe Atomic Lifecycle**:
   - Simulation artifacts are generated in isolated staging directories (`staging/.tmp_{run_id}/`).
   - Only validated, uncorrupted runs are committed to `runs/{run_id}/` via a single atomic POSIX directory rename (`os.replace`).

---

## 3. Core Subsystems and Modules

| Module | Primary Class / Functions | Architectural Responsibility |
|---|---|---|
| `config.py` | `DatasetConfig`, `ExperimentMatrixConfig`, `PlannedRunSpec`, `SimulationStoppingCondition` | Master dataclasses, execution policies, and stopping budgets. |
| `planner.py` | `ExperimentPlanner`, `compute_run_specification_fingerprint`, `build_run_id` | Canonical JSON serialization, SHA-256 identity hashing, and Cartesian parameter expansion. |
| `recorder.py` | `TrajectoryStreamWriter`, `EventStreamWriter` | Non-invasive streaming writers for JSONL trajectory and event logs. Prevents duplicate snapshots. |
| `runner.py` | `SimulationRunExecutor`, `create_building_for_spec`, `create_population_for_spec` | Single-run executor integrating Phase 1, Phase 2, and SimulationEngine with stopping condition monitors. |
| `writer.py` | `DatasetWriter` | Directory lifecycle manager: staging, atomic directory commit, environment deduplication, and manifest reconciliation. |
| `validation.py` | `RunValidator`, `DatasetValidator` | Multi-tier validator asserting population conservation, coordinate finiteness, and per-agent monotonicity. |
| `pipeline.py` | `DatasetPipeline` | Top-level orchestrator executing matrix sweeps, caching buildings, and validating output datasets. |

---

## 4. Lifecycle & Failure State Machine

```mermaid
stateDiagram-v2
    [*] --> Planned: ExperimentPlanner.plan_matrix()
    Planned --> Staged: Writer creates staging/.tmp_{run_id}/
    Staged --> Running: SimulationEngine stepping loop
    Running --> Flushed: Termination predicate met
    Flushed --> Validating: RunValidator inspects staged files
    Validating --> Committed: Validation passed -> os.replace() to runs/{run_id}/
    Validating --> Discarded: Validation failed -> purged or marked corrupted
    Committed --> ManifestReconciled: Updated manifest.json atomically
    ManifestReconciled --> [*]
```

### Manifest Recovery
If a system crash or process interruption occurs after directory commit (`runs/{run_id}`) but before `manifest.json` is updated:
- The next invocation of `DatasetPipeline` or `DatasetWriter.reconcile_manifest()` scans `runs/`.
- Every valid run directory containing a valid `summary.json` is automatically incorporated into `manifest.json`.
- Incomplete runs remaining in `staging/.tmp_*` are safely purged on startup via `cleanup_staging()`.

