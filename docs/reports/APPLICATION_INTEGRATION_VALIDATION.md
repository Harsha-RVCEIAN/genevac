# Module B — End-to-End Application Integration Validation Report

**Branch:** Local `harsha` (base commit `3c7162f`, zero remote operations, `stash@{0}` preserved)  
**Verdict:** **`INTEGRATION_PARTIALLY_VERIFIED`**

---

## 1. Verified End-to-End Application Workflow

Validated the full runtime pipeline across all implemented Module B subsystems without altering Pavan's authoritative simulation physics:

```text
Building JSON load/save & MID layout adaptation
  -> SimulationEngine initialization & reproducible pedestrian spawning
  -> Authoritative stepping, movement, doorway/exit detection, evacuation completion
  -> SimulationRecorder JSONL trajectory & manifest recording (strict JSON validated)
  -> MIDSimulationBridge (real EvacuationMIDPredictor checkpoint + CollisionAvoidanceSafetyLayer)
  -> Metrics collection (clearance, per-agent duration, completion series, throughput, separation, density)
  -> SpatialHeatmapEngine grid aggregation
  -> ScenarioComparisonRunner + CSV/JSON/Markdown artifact export (strict JSON validated)
  -> Offscreen Pygame EnvironmentRenderer + headless IntegratedSimulationApp rendering
```

---

## 2. Layouts, Populations, Seeds & Scenario Matrix

Two distinct validated building layouts were tested:

1. **`building_main`** (`pavan-part1-reference/maps/building_main.json`): `40.0 m x 30.0 m`, 5 walkable areas (`room_1`–`room_4`, `main_corridor`), 4 doorways, 3 open exits, 17 walls, 4 static obstacles.
2. **`two_room_dual_exit`** (newly constructed, serialized via `save_building`, reloaded via `load_building`, and adapted via `convert_building_for_mid`): `24.0 m x 14.0 m`, 2 walkable rooms (`west_hall`, `east_hall`), 1 central doorway (`2.0 m`), 2 open exits (`exit_west`, `exit_east`), 8 walls, 2 static obstacles (`10` adapted MID obstacle boxes).

### End-to-End Execution Results (7 Scenarios)

| # | Layout | Pop (`N`) | Seed | Max Steps | MID + Safety | Completed? | Evacuated | Clearance Time (s) | Mean Evac Dur (s) | Throughput (ped/s) | Dup Exit Events | Bit-Identical Non-Mutation | Pred OK Recs (Ticks) | Min-Sep `<2` Excluded | Heatmap Pts (Rej) | Recorder JSONL Rows (Strict JSON) | Pygame Non-Blank | Wall Time (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `building_main` | 4 | 42 | 600 | ON | **YES** (`step 342`) | 4 / 4 (100%) | **34.2** | 21.60 | 0.1170 | 0 | **PASS** | 213 (85) | 139 / 342 | 860 (0) | 1,372 (**OK**) | **PASS** | 27.56 |
| 2 | `building_main` | 4 | 43 | 600 | OFF | **YES** (`step 155`) | 4 / 4 (100%) | **15.5** | 10.80 | 0.2581 | 0 | **PASS** | — | 35 / 155 | 428 (0) | 624 (**OK**) | **PASS** | 1.15 |
| 3 | `building_main` | 12 | 42 | 600 | OFF | **NO** (stalled) | 8 / 12 (66.7%) | **`null` (UNAVAILABLE)** | 12.88* | **`null`** | 0 | **PASS** | — | 0 / 600 | 3,422 (0) | 7,212 (**OK**) | **PASS** | 70.35 |
| 4 | `building_main` | 8 | 42 | 40 | ON | **NO** (short run) | 0 / 8 (0.0%) | **`null` (UNAVAILABLE)** | `null` | **`null`** | 0 | **PASS** | 80 (10) | 0 / 40 | 320 (0) | 328 (**OK**) | **PASS** | 4.86 |
| 5 | `two_room_dual_exit` | 4 | 42 | 400 | ON | **YES** (`step 98`) | 4 / 4 (100%) | **9.8** | 6.30 | 0.4082 | 0 | **PASS** | 60 (24) | 20 / 98 | 248 (0) | 396 (**OK**) | **PASS** | 3.47 |
| 6 | `two_room_dual_exit` | 10 | 42 | 400 | OFF | **YES** (`step 98`) | 10 / 10 (100%) | **9.8** | 6.29 | 1.0204 | 0 | **PASS** | — | 9 / 98 | 619 (0) | 990 (**OK**) | **PASS** | 1.16 |
| 7 | `two_room_dual_exit` | 10 | 43 | 400 | OFF | **YES** (`step 76`) | 10 / 10 (100%) | **7.6** | 4.57 | 1.3158 | 0 | **PASS** | — | 10 / 76 | 447 (0) | 770 (**OK**) | **PASS** | 0.58 |

*\*Scenario 3 mean evacuation duration (`12.875 s`) reflects only the 8 evacuated pedestrians; overall clearance time and full-run throughput are explicitly `null` (`UNAVAILABLE_INCOMPLETE`).*

---

## 3. Fault Isolation, Analytics Export & Headless GUI Verification

### A. Prediction Fault Injection (`MIDSimulationBridge` + Raising Predictor)
- Attached a deliberately crashing predictor (`RuntimeError`) inside `MIDSimulationBridge` on `building_main` (`N = 4`, `40` steps):
  - **Simulation survived without crashing:** `bridge_isolated_predictor_crash = true`
  - **Authoritative simulator state bit-identical to predictor-free baseline:** `authoritative_sim_bit_identical = true`
  - **Failure accounting:** `148` per-agent tick failures recorded cleanly as `BridgePredictionStatus.PREDICTION_FAILED`

### B. Experiment Runner & Strict Export Verification
- Executed `ScenarioComparisonRunner.execute_comparison` (`app_integration_study`, `2` scenarios × `2` repetitions = `4` runs) + `export_all_experiment_artifacts`:
  - Exported all 5 expected files: `aggregate_comparison.csv`, `experiment_report.md` (`11,657` bytes), `experiment_result.json`, `per_run_metrics.csv`, `scenario_inventory.csv`.
  - `experiment_result.json` passed strict `parse_constant` JSON validation (zero bare `NaN`/`Infinity` tokens).

### C. Headless `IntegratedSimulationApp` Verification
- Instantiated `IntegratedSimulationApp` on `building_main.json` (`1280 x 760`, dummy SDL drivers, shared `EvacuationMIDPredictor` checkpoint):
  - Mode: `MID PREDICTION ONLY`, `show_heatmap = True`, `12` physics steps executed (`8` pedestrians), rendered map + heatmap + pedestrians + predictions + HUD to surface.
  - Verified non-blank rendered frame (`rendered_nonblank = true`), wall time `2.44 s`.
  - Confirmed the Step C `sys.modules` cleanup fix in `src/genevac/visualization/integrated_app.py` prevents polluting downstream imports.

---

## 4. Integration Limitations & Observed Constraints

1. **Part 1 Doorway Congestion / Stalling at `N = 12` (`building_main`, `seed = 42`):** Over `600` steps (`60.0 s`), `8/12` pedestrians evacuated while `4` remained stalled in a doorway bottleneck (`min_val = 0.6000 m`, `heatmap_max_cell_count = 982`). This reflects Pavan's deterministic Part 1 local-avoidance movement physics (protected/unchanged in this task); Module B metrics and exporters transparently recorded `completed = false`, `clearance_time_s = null`, and `clearance_status = UNAVAILABLE_INCOMPLETE`.
2. **Not Claiming Real-Time CPU Throughput Under Full MID+Safety:** Measured CPU latency for `EvacuationMIDPredictor` (`K = 20`) is `~42–59 ms` per agent per prediction tick (`27.56 s` wall time for `342` steps / `85` prediction ticks at `N = 4`), so high-population real-time rendering on CPU requires either reduced prediction frequency or GPU execution.
3. **SimulationEngine Direct Service Hook:** `MIDSimulationBridge` isolates predictor exceptions cleanly; any custom `prediction_service` passed directly to `SimulationEngine` is expected to handle its own internal exceptions, as `SimulationEngine.step()` invokes `self._prediction_service.on_snapshot(...)` directly.
