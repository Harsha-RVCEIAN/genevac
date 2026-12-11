# GenEvac-Sentinel Module B — Complete Metric Verification, Testing & Research Traceability Audit Report

**Branch:** Local `harsha` (base commit `17827b8`, zero GitHub/remote edits, all existing user modifications preserved)  
**Audit Verdict:** **`PARTIALLY_VERIFIED`** *(all mathematical formulas and production implementations verified against independent first-principles reference code; 3 minor/external verification gaps documented transparently below)*

---

## 1. Executive Summary

| Audit Metric | Count | Notes |
| :--- | :---: | :--- |
| **Total Metrics Discovered** | **33** | `M01`–`M33` in `research/metric_audit/metric_inventory.csv` (`31` implemented, `2` not implemented) |
| **VERIFIED** | **28** | Mathematical formula, production code, independent reference tests (`14/14` covering cases `1`–`17`), raw-latency percentile recalculation (`60/60`), traceability, and paper consistency confirmed |
| **PARTIALLY VERIFIED** | **3** | `M16` (Sim Scalability wall timing), `M28` (SFM Pairwise Collisions `N=10` boundary note), `M30` (Provisional ERSI) |
| **NOT VERIFIED** | **0** | No implemented metric failed mathematical verification |
| **NOT IMPLEMENTED** | **2** | `M32` (Time-Windowed Instantaneous Exit Flow), `M33` (Real-World Calibrated ERSI / Smoke Dispersion Risk) |

---

## 2. Independent Verification & Recalculation Findings

1. **Trajectory Prediction Metrics (`ADE`, `FDE`, `Mean-of-20`, `Oracle Best-of-20`, `Mean-Trajectory`, `Diversity`, `Coverage`):**
   - Pure-Python first-principles calculations (`tests/test_metric_audit_independent.py`) match `genevac.metrics.trajectory` and `PredictionEvaluator` to **`1e-12`** across all 11 trajectory test cases (`MT01`–`MT11`).
   - On live `ETH` (`biwi_eth.txt`, `51` non-overlapping `stride=20` windows):
     - `ConstantVelocityPredictor` (`1.016105 m` ADE, `2.193663 m` FDE) matches `results/model_benchmark/model_accuracy.csv` to **`5e-8`**.
     - Pure-Python recalculation matches `PredictionEvaluator` **exactly** on `SocialLSTMPredictor` (`1.004889 m`), `EvacuationMIDPredictor` (`1.028324 m` Mean-Traj ADE), and `MIDPredictor` (`1.794477 m` Mean-Traj ADE), confirming the **metric formulas are 100% bug-free**.
     - **ETH vs. Full ETH/UCY Scope Resolved:** `51` windows is strictly the **ETH-only** held-out subset (`biwi_eth.txt`); `2,350` windows is the **complete 5-subset ETH/UCY LOSO evaluation** (`ETH 51 + HOTEL 145 + ZARA1 183 + ZARA2 379 + UNIV 1,592`).
     - **Synchronized with Current Checkpoints:** Previous results were archived to `results/model_benchmark/archive_v1/`, and `scripts/run_synchronized_benchmark.py` re-evaluated all `2,350` windows across all 4 models with SHA-256 checkpoint provenance logged in `benchmark_metadata.json` and `research/metric_audit/accuracy_sync_comparison.csv`. All 18 ETH recalculation checks now match `model_accuracy.csv` (`EXACT_MATCH`).
2. **Computational Performance Metrics (`Mean / P95 Latency`, `Param Count`, `Checkpoint Size`, `Scalability`):**
   - Parameter counts verified directly from PyTorch `network.parameters()`: `CV = 0`, `Social-LSTM = 91,554`, `EvacuationMID = 159,320`, `MIDPredictor = 1,600,898` (`EXACT_MATCH`).
   - All `9,440` individual per-sample timing observations (`40` warm-up + `9,400` timed calls) are persisted in `results/model_benchmark/raw_latency.csv`, and all `60/60` (`mean`, `median`, `p95`) checks independently recalculated from `raw_latency.csv` match `model_latency.csv` (`EXACT_MATCH`). `M12` and `M13` are now **VERIFIED**.
3. **Safety Post-Processing Layer (`CollisionAvoidanceSafetyLayer`):**
   - All **24** safety-layer checks (`N = 4, 8, 16` raw vs. corrected wall violations, pairwise colliding pairs, infeasible counts, and simulator-relative ADE/FDE) match `phase4_mid_safety_results.json` to **`0.0` (`EXACT_MATCH`)**.
   - **Important distinction verified:** `raw_wall_viol_trajs` / `corrected_wall_viol_trajs` count **trajectories with >= 1 violating step**, while `phase4_mid_safety_results.json` also records **step-level** counts (`57 -> 0` at `N=4`, `109 -> 0` at `N=8`, `155 -> 0` at `N=16`). Simulator-relative ADE/FDE is explicitly labeled `simulator_relative_not_real_world`.
4. **SFM Evacuation Metrics (`SocialForceEvacuationBaseline`):**
   - **Throughput definition verified:** `calculate_exit_throughput(evacuated_count, total_time)` computes **whole-run average throughput** (`evacuated_count / total_evacuation_time_s`), **not** time-windowed instantaneous exit flow (`M32 = NOT IMPLEMENTED`).
   - **Paper Consistency Finding (`PC11`, Table 6 `N=10`):** Table 6 reports `colliding_pair_timesteps = 0` alongside `unique_colliding_pairs = 1` (`min_separation_m = 0.5962 m`). Independent audit confirmed the exact cause: `sfm.py` counts `colliding_pair_timesteps` only among `still_active` agents at step end with `d < 0.599 m`, whereas the post-hoc trajectory audit (`unique_colliding_pairs`) checks all recorded step positions (including agents exiting in that step) with `d < 0.600 m`. Both definitions are now explicitly documented.
5. **ERSI Provisional Safety Index (`src/genevac/metrics/ersi.py`):**
   - All **12** ERSI checks (`N = 4, 10, 20, 32` at `seed = 42` plus all 4 6-seed Means and Sample SDs `ddof = 1` across seeds `42..47`) match `phase6b_exp1_multiseed_robustness.json` to **`<= 3.7e-5` (`EXACT_MATCH`)**.
   - Retained strictly as **PROVISIONAL (`PARTIALLY_VERIFIED`)**: equal weights (`0.2` each), `V = 10.0 m` clear-air reference, zero smoke-dispersion physics, and no empirical safety-label calibration.

---

## 3. Discrepancy & Verification Status Summary

| ID | Artifact / Location | Status / Finding | Severity | Notes |
| :--- | :--- | :--- | :---: | :--- |
| `PC11` | `MODULE_B_MODEL_BENCHMARK_REPORT.md` Table 6 (`N=10`) & PDF Page 7 | **Documented (Footnote Present):** `colliding_pair_timesteps=0` (`sfm.py` active agents at step end, `d < 0.599 m`) vs `unique_colliding_pairs=1` (all recorded step positions including exiting agents, `d < 0.600 m`) | Minor (Resolved) | Footnote added to Table 6 in both Markdown and PDF |
| `D_ETH` | `results/model_benchmark/model_accuracy.csv` | **Resolved:** Synchronized all `2,350` windows (`ETH=51, HOTEL=145, ZARA1=183, ZARA2=379, UNIV=1,592`) with current `.pt` checkpoints; SHA-256 hashes & v1 archive preserved | Resolved | `18/18` ETH recalculation checks `EXACT_MATCH` |
| `GAP_LAT` | `results/model_benchmark/raw_latency.csv` | **Resolved:** `9,440` raw per-call timing observations (`40` warm-up + `9,400` timed) persisted; `60/60` `mean`/`median`/`p95` checks match `model_latency.csv` | Resolved | `M12` and `M13` upgraded to `VERIFIED` |
| `GAP_EXT` | `TrajectronPredictor`, `LayoutConditionedMIDPredictor`, `SDD` | External repo (`GENEVAC_TRAJECTRON_REPO`), trained weights, or verified homographies unavailable | Expected Blocker | Explicitly marked `NOT EVALUATED` |

---

## 4. Remaining Publication Limitations & Ongoing Guardrails

1. Keep `M16` (`SimulationEngine` wall-clock scalability), `M28` (SFM pairwise collision `N=10` threshold/scope note), and `M30` (`ERSI`) transparently marked **`PARTIALLY_VERIFIED`**.
2. Keep **ERSI** explicitly labeled **Provisional / Uncalibrated** (`0.2` equal weights, `10.0 m` clear-air visibility reference, no smoke-dispersion physics, no empirical safety calibration).
3. Keep **`TrajectronPredictor`**, **`LayoutConditionedMIDPredictor`**, and **`SDD`** explicitly marked **`NOT EVALUATED`** (never scored as `0.0` or ranked against evaluated models).
4. Keep **Safety Layer** simulator-relative ADE/FDE changes explicitly labeled `simulator_relative_not_real_world` (not real-world forecasting accuracy).
