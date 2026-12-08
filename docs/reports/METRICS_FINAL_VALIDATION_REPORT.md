# GenEvac-Sentinel Metrics Final Validation Report

**Workstream:** Module B Part 2 — Metrics Completion (Prompt 1 Audit/Fixes + Prompt 2 Output-Level Validation, Consolidation & Freeze)  
**Owner:** Harsha (Module B Part 2)  
**Repository / Branch:** Local `harsha` (base commit `88627d6`, strictly local — zero GitHub/remote actions, `stash@{0}` preserved)  
**Final Verdict:** **`METRICS_PARTIALLY_VERIFIED`**

---

## 1. Executive Summary and Final Verdict

### Verdict: **`METRICS_PARTIALLY_VERIFIED`**

The GenEvac-Sentinel metrics infrastructure—spanning trajectory error/coverage, evacuation performance, crowd spatial metrics, statistical aggregation, geometric route feasibility checks, provisional ERSI, Delta Score, deterministic/stochastic prediction evaluation, and MID safety-layer auditing—has completed a full code audit, targeted defect remediation (`D1`–`D17`), output-level validation on genuine real-world and completed-evacuation data, strict standard JSON verification, and full regression testing (`304 passed, 0 failed, 0 skipped` across 31 test modules in `42.65 s`).

The verdict is **`METRICS_PARTIALLY_VERIFIED`** (rather than `METRICS_VERIFIED`) for strict scientific honesty because, while all implemented metric formulas, contracts, serialization paths, and available local validations pass cleanly:

1. **ERSI remains `PARTIALLY SUPPORTED`:** Equal weights (`0.2` each) are `PROVISIONAL_NOT_EMPIRICALLY_CALIBRATED`; the simulator has no smoke/visibility physics model (controlled experiments pass an explicit `10.0 m` clear-air reference while missing visibility is verified to return `INSUFFICIENT_DATA`); physical exit-congestion isolation remains blocked; and no real evacuation drill validation exists.
2. **Pre-existing upstream bug in protected `mid.py` (`EvacuationMIDPredictor`):** When evaluated on real-world ETH/UCY scenes containing negative world coordinates with `include_neighbors=True`, `src/genevac/prediction/mid.py:570-575` (read-only/protected) clamps local density box `min_x`/`min_y` at `0.0`, producing invalid negative-width/height bounds on `4/51` ETH and `69/145` HOTEL windows. The metrics layer (`crowd.py` + `PredictionEvaluator`) correctly rejects and reports every failure (`failed_samples`) without silent corruption, while `MIDPredictor` (`mid_core.py`) succeeds on `100%` of identical ETH and HOTEL windows.
3. **External-data-dependent benchmarks remain blocked:** Stanford Drone Dataset (`SDD`) lacks verified per-scene pixel-to-meter homographies (`EXTERNAL_DATA_REQUIRED`) and is strictly excluded from ETH/UCY metrics.

---

## 2. Complete Metric Inventory and Final Status

| Module / Metric | Exact Formula / Rule | Unit | Scope & Population | Inclusion / Exclusion & Missing-Data Policy | Authoritative Source | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `trajectory.calculate_ade` | $\frac{1}{N}\sum_{t=1}^{N}\|\hat{\mathbf{p}}_t - \mathbf{p}_t\|_2$ | `m` | Matched `(pred, gt)` finite 2D points | Equal length `>= 1`, strict finite 2-tuples; raises `ValueError` on empty/mismatch/non-finite | `src/genevac/metrics/trajectory.py` | **VERIFIED** |
| `trajectory.calculate_fde` | $\|\hat{\mathbf{p}}_N - \mathbf{p}_N\|_2$ | `m` | Final matched finite 2D point (`D1` 2-tuple check) | Raises `ValueError` on non-2-tuple or non-finite coordinates | `src/genevac/metrics/trajectory.py` | **VERIFIED** |
| `trajectory.calculate_prediction_coverage` | $\frac{\text{matched}}{\text{expected}} \in [0, 1]$ | ratio | Matched vs expected future steps/samples (`D2`) | `expected == 0` returns `float("nan")` (unavailable, never `0.0`); rejects bools/negatives/`matched > expected` | `src/genevac/metrics/trajectory.py` | **VERIFIED** |
| `evacuation.calculate_clearance_time` | $\text{step\_count} \times \Delta t$ | `s` | Completed evacuation runs only | Rejects bool, negative steps, non-positive/non-finite `dt`; incomplete runs marked `UNAVAILABLE` by callers | `src/genevac/metrics/evacuation.py` | **VERIFIED** |
| `evacuation.calculate_agent_evacuation_times` | Earliest `exit_ts` (`min`), or `exit_ts - spawn_ts` when `spawn_times` provided (`D3`) | `s` | Agents with authoritative exit events | Deterministic earliest exit regardless of input order; validates `exit_ts >= spawn_ts` and rejects bool/negative/non-finite | `src/genevac/metrics/evacuation.py` | **VERIFIED** |
| `evacuation.calculate_exit_throughput` | $\frac{\text{exit\_counts}}{\text{time\_window}}$ | `ped/s` | Authoritative discrete exit-crossing events only | Rejects bool/negative counts or `time_window <= 0`; `UNAVAILABLE` when engine emits no exit events | `src/genevac/metrics/evacuation.py` | **VERIFIED** |
| `evacuation.calculate_evacuation_rate_series` | $[c_t / N_{\text{total}}]_{t}$ | ratio `[0, 1]` | Cumulative evacuated counts by step (`D4`) | Enforces monotonic non-decreasing counts `0 <= c_t <= N_total` | `src/genevac/metrics/evacuation.py` | **VERIFIED** |
| `crowd.calculate_minimum_separation` | $\min_{i < j}\|\mathbf{p}_i - \mathbf{p}_j\|_2$ | `m` | Active pedestrians at timestamp (`D5`) | Finite 2-tuples validated; `< 2` agents returns `float("inf")`, excluded as `non_finite_count` in aggregation / `UNAVAILABLE` in experiment metrics (never `0.0` or bare JSON `Infinity`) | `src/genevac/metrics/crowd.py` | **VERIFIED** |
| `crowd.calculate_area_density` | $\frac{|\{i : \mathbf{p}_i \in [x_{\min}, x_{\max}] \times [y_{\min}, y_{\max}]\}|}{(x_{\max}-x_{\min})(y_{\max}-y_{\min})}$ | `ped/m^2` | Active agents inside closed rectangle (`D6`) | Explicit closed-rectangle boundary semantics; rejects non-finite/degenerate bounds (`width <= 0` or `height <= 0`) | `src/genevac/metrics/crowd.py` | **VERIFIED** |
| `aggregation.aggregate_metric_series` | Mean, median, sample std (`ddof=1`), min, max + `to_dict()` (`D7`, `D8`, `D17`) | caller unit | Finite numeric observations | `None` -> `missing_count`, non-finite -> `non_finite_count`, `excluded_count = missing + non_finite`; single-sample `std_dev = NaN` (`null` in JSON, never `0.0`); empty series -> `is_valid = False` | `src/genevac/metrics/aggregation.py` | **VERIFIED** |
| `route_checks.validate_evacuation_path` | 13 deterministic checks `RC01`–`RC13` (`D9`–`D11`) | `PASS`/`FAIL`/`UNKNOWN` | Polyline routes against world/obstacle AABBs | Continuous Liang-Barsky segment-AABB intersection; `RC06`/`RC09`/`RC12` return `UNKNOWN` when geometry omitted; `RC02 FAIL` short-circuits dependent checks to `UNKNOWN` with `path_length = NaN` | `src/genevac/metrics/route_checks.py` | **VERIFIED** |
| `ersi.calculate_ersi` / `evaluate_route_ersi` | $100(1 - \sum_{i=1}^5 w_i r_i)$, equal provisional $w_i = 0.2$ | `[0, 100]` | Feasible routes with complete measurements | Unchanged (`0` defects in Prompt 1 audit); infeasible route -> `INFEASIBLE` (`ersi=None`); missing input (e.g. visibility) -> `INSUFFICIENT_DATA` (`ersi=None`) | `src/genevac/metrics/ersi.py` | **PARTIALLY SUPPORTED** (provisional weights, no smoke model) |
| `delta_score.calculate_delta_score` / `compare_multiple_metrics` | $\Delta = v_{\text{cand}} - v_{\text{base}}$, direction-aware improvement, relative % (`D12`) | caller unit / `%` | Comparable baseline vs candidate pairs | Zero baseline -> `relative_percentage = None` (`NOT_DEFINED`); infeasible ERSI -> `NOT_COMPARABLE`; duplicate metric keys raise `ValueError`; empty multi-metric report -> `all_valid = False` | `src/genevac/metrics/delta_score.py` | **VERIFIED** |
| `evaluation.PredictionEvaluator` | Strict timestamp-aligned (`<= 1e-4 s`) macro ADE, point-weighted ADE, FDE, coverage, stochastic mean-of-K / oracle best-of-K / mean-trajectory / diversity (`D13`–`D15`, `D17`) | `m`, ratio | Deterministic & stochastic trajectory windows | Strict `agent_id` & timestamp alignment (no blind index fallback); chronological `SampleGenerator` guard; separate `skipped_samples` vs `failed_samples`; `save_json()` emits strict standard JSON (`allow_nan=False`, non-finite -> `null`) | `src/genevac/prediction/evaluation.py` | **VERIFIED** |
| `mid_safety_metrics` | Swept-segment wall/obstacle/boundary/hist-neighbor audits, simultaneous pairwise predicted conflict audit, per-step displacement, simulator-relative aligned GT ADE/FDE (`D16`) | counts, `%`, `m` | Post-processing audit of raw vs safety-corrected MID predictions | Separates `last_aligned_error_m` vs `full_horizon_fde_m`, reports `prediction_coverage`, tags `evaluation_basis = "simulator_relative_not_real_world"`, validates displacement timestamps & finiteness | `src/genevac/prediction/mid_safety_metrics.py` | **VERIFIED** |

---

## 3. Output-Level Verification of Prompt 1 & Prompt 2 Fixes (`D1`–`D17`)

All 16 fixes from Prompt 1 (`D1`–`D16`, documented in `docs/reports/METRICS_AUDIT_AND_FIX_REPORT.md`) plus 1 strict JSON serialization defect discovered and fixed in Prompt 2 (`D17`) were verified at the actual output level:

### Prompt 2 Catch & Fix (`D17` — Strict Standard JSON Serialization)
- **Confirmed Defect:** `AggregateEvaluationReport.save_json()` in `src/genevac/prediction/evaluation.py` previously called `json.dump(self.to_dict(), f, indent=2)` without sanitizing non-finite floats or setting `allow_nan=False`, which emitted non-standard bare `NaN` tokens for empty or failed evaluation reports.
- **Fix Applied:**
  - Added recursive `_sanitize_for_json()` in `src/genevac/prediction/evaluation.py` and updated `AggregateEvaluationReport.save_json()` to serialize with `allow_nan=False` (converting `NaN`/`Infinity` to JSON `null`).
  - Added `MetricSummary.to_dict()` in `src/genevac/metrics/aggregation.py` converting non-finite floats (`std_dev` on single-sample series, all stats on empty series) to `None`.
  - Added `allow_nan=False` to JSON writes in `scripts/run_phase6_ersi_delta_validation.py` and `scripts/run_phase4_mid_safety_validation.py`.
  - Added regression test `TestStrictJsonSerialization.test_d17_strict_json_serialization_no_nan_tokens` in `tests/test_metrics_audit_fixes.py`.

### Reproduced Output-Level Checks
- **Coverage (`D2`):** `calculate_prediction_coverage(0, 0)` -> `NaN` (`coverage_zero_expected_is_nan = true`).
- **Single-Sample Aggregation & Exclusion Provenance (`D7`, `D8`, `D17`):** `aggregate_metric_series([1.25, None, float("nan")], "ade", "m").to_dict()` -> `sample_count=1, total_count=3, excluded_count=2, missing_count=1, non_finite_count=1, mean=1.25, std_dev=null, std_dev_convention="sample_ddof_1", is_valid=true` (strict JSON verified).
- **Duration vs Earliest Exit (`D3`):** `calculate_agent_evacuation_times([("a", 15.0), ("a", 12.0), ("b", 18.0)], spawn_times={"a": 2.0, "b": 3.0})` -> `{"a": 10.0, "b": 15.0}`.
- **Missing Geometry Route Checks (`D10`):** `validate_evacuation_path([(0.0, 0.0), (5.0, 0.0)], target_exit=(5.0, 0.0), obstacles=None, world_bounds=None)` -> `RC12_STATIC_CLEARANCE = UNKNOWN`, `is_valid = true` (explicitly unverified rather than fabricated `PASS`).
- **Zero-Baseline Delta Score (`D12`):** `calculate_delta_score("collision_count", 0.0, 2.0, directionality=LOWER_IS_BETTER)` -> `raw_delta = +2.0, direction_aware_improvement = -2.0, relative_percentage = null, relative_percentage_status = "NOT_DEFINED", status = "VALID"`.

---

## 4. Real-World ETH/UCY Prediction Validation

### Dataset & Split Semantics (Verified from `data/raw/` and `phase5_v1_dataset_split_verification.json`)
- **Available real-world datasets:** Official ETH/UCY Leave-One-Scene-Out (LOSO) subsets `ETH`, `HOTEL`, `UNIV`, `ZARA1`, `ZARA2` in native world metres (`dt = 0.4 s`, `8` observed steps = `3.2 s`, `12` future steps = `4.8 s`).
- **Split hygiene:** Held-out test sets are **strictly scene-disjoint** (`zero_test_scene_leakage = true` on all 5 subsets). Train and validation splits are **trajectory/temporal-disjoint partitions of the same physical non-test scenes** (`train_val_are_scene_disjoint = false`).
- **SDD policy:** `data/raw/stanford/{train,test}_trajnet.pkl` lacks verified per-scene pixel-to-meter homographies (`EXTERNAL_DATA_REQUIRED`) and is strictly excluded.
- **Model provenance:** Both `MIDPredictor` (`*_mid_core.pt`) and `EvacuationMIDPredictor` (`*_loso_mid.pt`) are **custom MID-inspired PyTorch diffusion architectures** (GRU history encoder + social attention), **not** exact reproductions of Gu et al. (CVPR 2022) using a Trajectron++ spatiotemporal graph encoder.

### Live Post-Prompt-1 Reproduction — Constant Velocity Across All 5 Held-Out ETH/UCY Subsets

Executed with the updated `PredictionEvaluator` (strict `<= 1e-4 s` timestamp alignment, strict `agent_id` check, macro vs point-weighted ADE, `prediction_coverage`, strict standard JSON `save_json()`):

| Subset | Held-Out Test File(s) | Stride | Total | Evaluated | Skipped | Failed | Macro ADE (m) | Point-Weighted ADE (m) | Median ADE (m) | Mean FDE (m) | Coverage | Exact Match vs `module_b_v3`? | Strict JSON |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ETH** | `biwi_eth.txt` | 1 | 364 | 364 | 0 | 0 | 1.075458 | 1.075458 | — | 2.281890 | 1.0000 | **EXACT (6 dp)** | PASS |
| **ETH (non-overlap)** | `biwi_eth.txt` | 20 | 51 | 51 | 0 | 0 | 1.016105 | 1.016105 | 0.981603 | 2.193663 | 1.0000 | New non-overlap check | PASS |
| **HOTEL** | `biwi_hotel.txt` | 20 | 145 | 145 | 0 | 0 | 0.442375 | 0.442375 | 0.338345 | 0.871924 | 1.0000 | **EXACT (6 dp)** | PASS |
| **UNIV** | `students001.txt`, `students003.txt` | 20 | 1592 | 1592 | 0 | 0 | 0.562400 | 0.562400 | 0.477203 | 1.247084 | 1.0000 | **EXACT (6 dp)** | PASS |
| **ZARA1** | `crowds_zara01.txt` | 20 | 183 | 183 | 0 | 0 | 0.451113 | 0.451113 | 0.332624 | 0.994526 | 1.0000 | **EXACT (6 dp)** | PASS |
| **ZARA2** | `crowds_zara02.txt` | 20 | 379 | 379 | 0 | 0 | 0.393866 | 0.393866 | 0.304220 | 0.879508 | 1.0000 | **EXACT (6 dp)** | PASS |

**Key finding:** Zero legitimate ETH/UCY test windows were rejected by strict `<= 1e-4 s` timestamp alignment (`2,663/2,663` aligned on the standard `module_b_v3` protocol, `prediction_coverage = 1.0`). Because all complete windows have identical `12`-step horizons, `weighted_mean_ade == mean_ade` as mathematically expected.

### Identical-Sample Comparison — Constant Velocity vs MID (`K = 20`, `seed = 42`, Post-Prompt-1 Evaluator)

| Subset (Non-Overlap `stride=20`) | Model & Checkpoint | Identical Sample IDs vs CV? | Evaluated / Total | Failed | CV ADE / FDE (m) | Mean-Traj ADE / FDE (m) | Mean-of-K ADE / FDE (m) | Oracle Best-of-K ADE / FDE (m) | Sample Diversity (m) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ETH** | `MIDPredictor` (`eth_mid_core.pt`) | **YES** (`51/51`) | 51 / 51 | 0 | 1.0161 / 2.1937 | 1.6693 / 3.0844 | 1.8847 / 3.4249 | 0.8544 / 1.3096 | 1.3201 |
| **HOTEL** | `MIDPredictor` (`hotel_mid_core.pt`) | **YES** (`145/145`) | 145 / 145 | 0 | 0.4424 / 0.8719 | 1.1172 / 2.2986 | 1.3971 / 2.7631 | 0.6909 / 1.2578 | 1.1288 |
| **ETH** | `EvacuationMIDPredictor` (`eth_eth_loso_mid.pt`) | **NO** (`47/51`) | 47 / 51 | **4** | 1.0161 / 2.1937 | 1.0579 / 2.2012 | 1.0918 / 2.2710 | 0.8080 / 1.5593 | 0.3595 |
| **HOTEL** | `EvacuationMIDPredictor` (`hotel_hotel_loso_mid.pt`) | **NO** (`76/145`) | 76 / 145 | **69** | 0.4424 / 0.8719 | 0.5572 / 1.1128 | 0.6321 / 1.2692 | 0.3783 / 0.6400 | 0.3549 |

> **Important Diagnostic Finding (`mid.py:570-575`, Read-Only Protected File):** The `4/51` ETH and `69/145` HOTEL failures in `EvacuationMIDPredictor` are caused by `src/genevac/prediction/mid.py:570-575` clamping local density box lower bounds with `max(0.0, o_last.x - crowd_radius)` and `max(0.0, o_last.y - crowd_radius)` while leaving upper bounds unclamped (`o_last.y + crowd_radius`). On real-world scenes with negative world coordinates (`y < -crowd_radius`), this produces negative box height (e.g., `height = -4.28 m`), which `crowd.calculate_area_density` rightly rejects with `ValueError`. Because `mid.py` is frozen/protected in this pass, this issue is documented for future remediation rather than patched here; `PredictionEvaluator` transparently isolates and reports every affected sample in `failed_samples` (never conflating them with `skipped_samples` or fabricating metrics).
>
> **Historical 5-Subset Reference (`data/processed/real_world/reports/module_b_v3/eth_ucy_multisubset_comparison.json`):** Full 5-subset results (`ETH 364`, `HOTEL 145`, `UNIV 1592`, `ZARA1 183`, `ZARA2 379`) remain preserved and strictly JSON-valid (`0` failed samples for CV, Social-LSTM, and `MIDPredictor`; genuine StanfordASL Trajectron++ completed on `ETH 364/364`). In all subsets, ordinary non-oracle accuracy (`mean_trajectory` and `mean_of_k`) of the lightly trained 3-epoch custom MID-inspired models trails Constant Velocity, while oracle Best-of-20 (`minADE@20`) is lower strictly due to multi-sample diversity and is never conflated with ordinary ADE/FDE.

---

## 5. Simulation-Based Evacuation and Crowd Metrics Validation

Unlike Phase 10's 4-second incomplete runs, evacuation metrics were validated on **fully completed evacuations** across two distinct simulation engines:

### A. Completed Evacuation on Pavan's `SimulationEngine` (`pavan-part1-reference/maps/building_main.json`, `N = 8`, `dt = 0.1 s`)
- **Completion:** `8/8` (`100.0%`) pedestrians evacuated at step `279` (**clearance time = `27.9000 s`**).
- **Per-agent evacuation durations (`spawn_times = 0.0 s`):** `ped_6: 5.0 s`, `ped_5: 13.4 s`, `ped_3: 14.0 s`, `ped_4: 16.4 s`, `ped_7: 25.9 s`, `ped_1: 26.3 s`, `ped_8: 26.4 s`, `ped_2: 27.9 s` (mean = `19.4125 s`).
- **Staggered spawn verification:** Verified `calculate_agent_evacuation_times` returns true duration `exit_ts - spawn_ts` (`10.0 s`, `15.0 s`) rather than absolute exit timestamp (`12.0 s`, `18.0 s`) and deterministically picks the earliest exit event (`12.0 s` over `15.0 s`).
- **Authoritative exit throughput:** `8 / 27.9 s = 0.2867 ped/s` (computed strictly from authoritative status transition events; marked `UNAVAILABLE` in scenarios without exit events).
- **Minimum separation (`< 2` active agents handling):** Out of `279` timesteps, **`16` final timesteps** had `< 2` active pedestrians (`calculate_minimum_separation` returned `float("inf")`). `aggregate_metric_series` excluded all `16` transparently (`sample_count = 263`, `total_count = 279`, `excluded_count = 16`, `non_finite_count = 16`, `missing_count = 0`, `min_val = 0.6000 m`, `mean = 1.2421 m`, `median = 0.6148 m`, `std_dev = 2.5968 m`), with strict JSON serialization.
- **Peak `main_corridor` density:** `0.0333 ped/m^2` (closed-rectangle `calculate_area_density`).

### B. Completed Multi-Seed Evacuations on `SocialForceEvacuationBaseline` (24 Runs: Seeds `42–47` × `N = 4, 10, 20, 32`)

Reused and cross-verified from `data/processed/real_world/reports/phase6b_ersi_robustness/phase6b_exp1_multiseed_robustness.json` plus live seed-42 pair-timestep vs unique-pair audit:

| Pop (`N`) | Completed Runs (Seeds 42–47) | Mean Evac Time ± SD (s) | Mean Throughput ± SD (ped/s) | Peak Route Density ± SD (ped/m^2) | Mean Colliding Pair-Timesteps ± SD (6 seeds) | Seed-42 Reported Pair-Timesteps (`step>=1`) | Seed-42 Trajectory Pair-Timesteps (`step>=0`) | Seed-42 Unique Colliding Pairs |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4** | 6 / 6 (100%) | 11.3167 ± 0.3601 | 0.3538 ± 0.0112 | 0.2083 ± 0.0323 | 0.1667 ± 0.4082 | 0 | 0 | 0 |
| **10** | 6 / 6 (100%) | 11.9667 ± 0.5354 | 0.8370 ± 0.0372 | 0.4688 ± 0.0342 | 1.3333 ± 3.2660 | 0 | 1 | 1 |
| **20** | 6 / 6 (100%) | 13.9667 ± 0.6623 | 1.4347 ± 0.0676 | 0.7812 ± 0.0523 | 32.5000 ± 15.1096 | 3 (hall) / 60 (corridor-obs) | 5 (hall) | 3 (hall) |
| **32** | 6 / 6 (100%) | 15.9833 ± 0.4750 | 2.0035 ± 0.0584 | 1.0625 ± 0.0791 | 147.0000 ± 31.3879 | 143 (hall) / 190 (corridor-obs) | 150 (hall) | 42 (hall) |

> **Exact Collision Terminology:** `SocialForceEvacuationBaseline.collision_events` counts **colliding pair-timesteps** (`d < r_i + r_j` summed over active pairs per physics step `step >= 1`), NOT unique colliding pairs or discrete collision episodes. As shown above for the obstacle-free hall at `N = 32, seed = 42`, `150` colliding pair-timesteps arise from `42` unique pedestrian pairs (with the 7-event difference vs `143` arising at initial `step = 0` vs `step >= 1`).

---

## 6. MID Safety-Layer Metrics Validation (Observational Post-Processing Only)

Verified from `data/processed/real_world/reports/phase4_mid_safety/phase4_mid_safety_results.json` (`pavan-part1-reference/maps/building_main.json`, `EvacuationMIDPredictor` `eth_eth_loso_mid.pt`, `CollisionAvoidanceSafetyLayer` unmodified, read-only post-processing with bit-identical simulation non-mutation `PASS` across all runs):

| Pop (`N`) | Mean Trajs | Wall Viol. Trajs (Raw → Corr) | Obst / Bnd Viol. Trajs (Raw → Corr) | Hist-Nbr Risk Trajs (Raw → Corr) | Pairwise Pred. Colliding Pairs (Raw → Corr) | Infeasible / Fail | Mean Disp All Steps / Max Disp (m) | Full-Horizon GT Coverage (`D16` Audit) | Simulator-Relative ADE Raw → Corr (m) | Simulator-Relative FDE* Raw → Corr (m) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4** | 40 | 16 (40.0%) → **0 (0.0%)** | 0→0 / 8→0 | 0 → 0 | 0/60 → 0/60 | 0 (0.0%) | 0.0419 / 1.3649 | **30/40 (75.0%)** | 0.2953 → 0.2871 | 0.7380 → 0.6847 |
| **8** | 80 | 36 (45.0%) → **0 (0.0%)** | 0→0 / 8→0 | 47 → 0 | 29/280 → 1/280 | 0 (0.0%) | 0.2086 / 2.9687 | **70/80 (87.5%)** | 0.7464 → 0.7071 | 1.9699 → 1.8005 |
| **16** | 160 | 44 (27.5%) → **0 (0.0%)** | 0→0 / 8→0 | 56 → 3 | 36/1200 → 26/1200 | 3 (1.88%) | 0.1545 / 2.7547 | **141/160 (88.12%)** | 0.5939 → 0.5651 | 1.5130 → 1.4022 |

- **K = 20 stochastic sample audits:** Wall violations dropped from `349/800 → 0`, `805/1600 → 0`, and `1047/3200 → 0` for `N = 4, 8, 16`; residual infeasibility under dense bottlenecks remained transparent (`0%`, `0.5%`, `3.16%` of samples).
- **`D16` Coverage & FDE Transparency Note (`*`):** In `phase4_mid_safety_results.json`, `100%` of trajectories aligned at `>= 1` future step (`40/40`, `80/80`, `160/160`), while `10`, `10`, and `19` trajectories respectively had partial future ground truth due to early evacuation before `t + 4.8 s`. The updated `evaluate_aligned_ground_truth_accuracy` now distinguishes `last_aligned_error_m` from `full_horizon_fde_m` (`None` when partial), computes `prediction_coverage`, and explicitly tags `evaluation_basis = "simulator_relative_not_real_world"`.
- **Scientific boundary:** All ADE/FDE values in this section are **simulator-relative** (evaluated against Pavan's deterministic `SimulationEngine` rollouts), **not** real-world forecasting accuracy. Safety post-processing never feeds back into simulator state.

---

## 7. ERSI and Delta Score Consolidated Evidence

Following Prompt 1's `D10` fix (replacing the stubbed `RC12_STATIC_CLEARANCE` with continuous clearance enforcement), `scripts/run_phase6_ersi_delta_validation.py` was updated to pass explicit `min_static_clearance=0.15 m` for intentional tight-squeeze test routes (`0.20 m` in Exp 1, `0.25 m` in Exp 2) and re-executed with strict `allow_nan=False` JSON serialization:

- **Phase 6 Experiment 1 (Controlled Route Comparison — Refreshed):**
  - `Route A` (short, narrow `0.20 m` clearance, crowded): **`ERSI = 70.3141`**
  - `Route B` (longer perimeter detour, wide, low density): **`ERSI = 90.2282`**
  - **Delta ERSI (`Route B - Route A`):** **`+19.9141`** (`shortest_route_is_safest = false`)
  - `Route C` (missing visibility): **`status = INSUFFICIENT_DATA`, `ersi = None`**
- **Phase 6 Experiment 2 (Obstacle & Clearance Sensitivity — Refreshed):** Monotonic clearance risk increase & ERSI decrease across wide → medium → tight (`0.25 m`); colliding route returns `INFEASIBLE` (`ersi = None`) and `NOT_COMPARABLE` in Delta Score.
- **Phase 6 Experiment 3 & Phase 6B (Crowd Density Robustness — 24 Real SFM Runs, Seeds 42–47):** All `6/6` seeds exhibit strictly monotonically decreasing ERSI as population increases from `N = 4` (mean `95.9551 ± 0.5251`) → `N = 10` (`91.4532 ± 0.7687`) → `N = 20` (`85.2043 ± 0.7406`) → `N = 32` (`75.6517 ± 3.1523`).
- **Phase 6C Consolidation & Delta Score Verification:** All refreshed Phase 6 outputs match Phase 6B and Phase 6C (`tests/test_phase6_ersi_validation.py`, `tests/test_phase6b_ersi_robustness.py`, `tests/test_phase6c_final_validation.py` all pass `100%`).
- **Retained ERSI Verdict:** **`PARTIALLY SUPPORTED`** (`1.0.0-provisional`, equal weights `0.2` each = `PROVISIONAL_NOT_EMPIRICALLY_CALIBRATED`; no smoke/visibility physics model; physical exit-congestion isolation blocked; no empirical calibration or real drill validation).

---

## 8. Phase 10 and Historical Report Audit

Audited `docs/PHASE_10_EXPERIMENTS_AND_DELIVERY.md` and all exported reports under `data/experiments/phase10/{study_1_population_scaling,study_2_obstacle_geometry,study_3_exit_bottlenecks}/`:

1. **Short 4-second incomplete runs:** All `18` study runs (`6` per study across Studies 1–3) executed `max_steps = 40, dt = 0.1 s` = **`4.0 s`** and terminated at `MAX_STEPS_REACHED`.
2. **Zero evacuations & unavailable throughput:** All `18` runs recorded **`0/N` evacuated** (`clearance_time: UNAVAILABLE`, `"Evacuation incomplete: 0/N evacuated before simulation end"`) and **`exit_throughput: UNAVAILABLE`** (`"Authoritative discrete exit events not emitted by engine"`).
3. **Deterministic duplicate repetitions:** All 3 studies used `Repetition Policy: deterministic_duplicate` (`2` identical runs per scenario, `std_dev = 0.000`), which does **not** represent independent stochastic trial variance.
4. **Simplified kinematics in Studies 2–3:** Identical `mean_speed = 1.000 m/s` and `minimum_separation = 2.000 m` across obstacle/exit variants resulted from straight-line kinematic extrapolation without obstacle detour or bottleneck physics.
5. **12 overlapping simulation-generated prediction windows:** Section 3 evaluated `12` overlapping windows (`T_obs = 6, H = 10`) from that constant-velocity simulation (`CV ADE = 0.0000 m`), proving pipeline execution rather than real-world forecasting validity.
6. **Clarification applied:** Added an explicit **Metrics Freeze Audit Clarification** callout to the top of `docs/PHASE_10_EXPERIMENTS_AND_DELIVERY.md` while preserving all historical Phase 10 artifacts untouched.

---

## 9. Test Suite, Strict JSON, Repository Integrity, and Known Limitations

### Final Regression Test Suite (Resolving Prompt 1's 20-Module vs 22-Module Count)

In Prompt 1, an initial `20`-module subset (`151 passed, 2 failed`) exposed the `RC12` caller threshold in `run_phase6_ersi_delta_validation.py`, after which a `22`-module superset passed (`175 passed`). For this final freeze, the complete **`31`-module** metrics, analytics, experiments, evaluation, ERSI/Delta, and Phase 1–6C integration suite was executed in one command:

- **Exact command:**
  ```powershell
  pytest tests/test_metrics.py tests/test_metrics_audit_fixes.py tests/test_heatmaps.py tests/test_export.py tests/test_analytics_adapter_phase03.py tests/test_live_analytics_phase05.py tests/test_aggregation_phase06.py tests/test_comparability_phase06.py tests/test_scenario_comparison_phase06.py tests/test_scenario_metadata_phase06.py tests/test_pavan_integration_phase06.py tests/test_experiment_export_phase07.py tests/test_baseline_trajectory_phase07.py tests/test_evaluation_part4.py tests/test_shared_prediction_architecture.py tests/test_timestamp_consistency.py tests/test_agent_disappearance.py tests/test_data_contract.py tests/test_baseline.py tests/test_dataset_pipeline.py tests/test_simulation_adapter.py tests/test_simulation_recorder.py tests/test_ersi_and_delta_score.py tests/test_phase6_ersi_validation.py tests/test_phase6b_ersi_robustness.py tests/test_phase6c_final_validation.py tests/test_phase1_mid_layout_compatibility.py tests/test_mid_simulation_bridge.py tests/test_phase3_mid_visualization.py tests/test_phase4_mid_safety_integration.py tests/test_phase5_safety_and_simulator_integration.py -q
  ```
- **Actual result:** **`304 passed, 0 failed, 0 skipped`** (`15` third-party `anyio`/`matplotlib` deprecation warnings) in **`42.65 s`**.
- **Breakdown by test scope:** Unit metric & serialization tests (`test_metrics.py`, `test_metrics_audit_fixes.py`, `test_heatmaps.py`, `test_export.py`, `test_ersi_and_delta_score.py`, `test_aggregation_phase06.py`, `test_comparability_phase06.py`, `test_timestamp_consistency.py`, `test_agent_disappearance.py`, `test_data_contract.py`, `test_baseline.py`); mocked/pipeline integration (`test_evaluation_part4.py`, `test_shared_prediction_architecture.py`, `test_dataset_pipeline.py`, `test_analytics_adapter_phase03.py`, `test_live_analytics_phase05.py`, `test_scenario_*`, `test_experiment_export_phase07.py`, `test_baseline_trajectory_phase07.py`, `test_simulation_adapter.py`, `test_simulation_recorder.py`); real Part 1 `SimulationEngine` + `SocialForceEvacuationBaseline` + real MID checkpoint integration (`test_pavan_integration_phase06.py`, `test_phase6_ersi_validation.py`, `test_phase6b_ersi_robustness.py`, `test_phase6c_final_validation.py`, `test_phase1_mid_layout_compatibility.py`, `test_mid_simulation_bridge.py`, `test_phase3_mid_visualization.py`, `test_phase4_mid_safety_integration.py`, `test_phase5_safety_and_simulator_integration.py`).
- **Intentionally excluded test modules (`19` of `50` in `tests/`):**
  - Protected MID / Social-LSTM / Trajectron++ model training & architecture tests (unmodified models / slow training / external Trajectron++ dependency): `test_eth_ucy_mid_integration.py`, `test_mid_core.py`, `test_mid_layout.py`, `test_mid_phase07.py`, `test_mid_social_and_driven_mode.py`, `test_phase2_classical_and_pipeline.py`, `test_prediction.py`, `test_social_lstm.py`, `test_trajectron_adapter.py`.
  - Unmodified UI / interactive app / earlier Part 1–3 simulation & legacy experiment runner tests: `test_experiments.py`, `test_integrated_app.py`, `test_integration_simulation.py`, `test_pedestrians.py`, `test_phase09_verification.py`, `test_presentation_and_controller.py`, `test_regression_part2_part3.py`, `test_simulation.py`, `test_six_layer_visualization.py`, `test_visualization_refinement.py`.

### Strict Standard JSON & Repository Integrity
- **Strict JSON audit:** Verified immediately after report generation across every `.json` file in `data/processed/real_world/reports/` and `data/experiments/phase10/` using Python `json.loads(..., parse_constant=...)` rejecting any `NaN`, `Infinity`, or `-Infinity` token (`0` failures).
- **Protected file zero-diff invariant:** Verified via `git diff HEAD --` that `mid.py`, `mid_core.py`, `mid_layout.py`, `layout_raster.py`, `data_contract.py`, `interfaces.py`, `safety.py`, `controller.py`, `engine.py`, `movement.py`, `ersi.py`, all checkpoints, and `pavan-part1-reference/` have **0 modifications**.
- **Git safety:** Branch remained local `harsha` at `88627d6`; `stash@{0}` preserved; zero commits, pushes, branch switches, or GitHub actions performed.

### Known Limitations & External Blockers Summary
1. **ERSI weights & thresholds:** Provisional equal weights (`0.2` each), not empirically calibrated.
2. **Smoke/visibility physics:** Not simulated; clear-air `10.0 m` reference passed explicitly in Phase 6 while missing visibility returns `INSUFFICIENT_DATA`.
3. **Physical exit-congestion isolation:** Blocked by single-corridor geometry coupling in SFM scenarios.
4. **SDD benchmark:** Blocked (`EXTERNAL_DATA_REQUIRED` — missing verified per-scene pixel-to-meter homographies).
5. **Real evacuation drill data:** Unavailable locally; simulator-relative accuracy is strictly separated from real-world accuracy.
6. **Protected `mid.py:570-575` negative-coordinate density box bug:** Affects `EvacuationMIDPredictor` on real-world scenes with coordinates `< -crowd_radius` when `include_neighbors=True` (`4/51` ETH, `69/145` HOTEL).
7. **Phase 4 dense-bottleneck residual conflicts:** `CollisionAvoidanceSafetyLayer` uses single-agent historical-extrapolation neighbor checks rather than joint multi-agent optimization (`1.88%` mean / `3.16%` sample infeasibility at `N = 16`).
