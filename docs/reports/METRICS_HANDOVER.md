# GenEvac-Sentinel Metrics Workstream Handover

**Workstream:** Module B Part 2 — Metrics Audit, Remediation, Validation & Freeze  
**Owner:** Harsha  
**Branch / Base Commit:** Local `harsha` (HEAD `88627d6`, uncommitted local metrics freeze ready for review)  
**Freeze Verdict:** **`METRICS_PARTIALLY_VERIFIED`**

---

## 1. Freeze Status & Summary

The metrics completion workstream (Prompt 1 Audit/Fix/Test + Prompt 2 Output-Level Validation/Report/Freeze) is **FROZEN**. All 17 confirmed implementation defects (`D1`–`D17`) are fixed, covered by targeted regression tests, verified at the output level against real ETH/UCY data and completed multi-seed evacuations, and passing across a 31-module regression suite (`304 passed, 0 failed, 0 skipped` in `42.65 s`).

The honest verdict is **`METRICS_PARTIALLY_VERIFIED`** because:
- All implemented metric modules, serialization paths, and available local validations pass cleanly;
- ERSI remains **`PARTIALLY SUPPORTED`** (provisional equal weights, no smoke/visibility physics, physical exit-congestion isolation blocked);
- SDD homographies and real evacuation drill data remain **`EXTERNAL_DATA_REQUIRED`**; and
- Protected `src/genevac/prediction/mid.py:570-575` contains a pre-existing negative-coordinate local-density box clamping bug affecting `EvacuationMIDPredictor` on negative-coordinate ETH/UCY samples with neighbors (`4/51` ETH, `69/145` HOTEL).

---

## 2. Scope Owned vs Protected Boundaries

- **Owned & modified (Module B Part 2 metrics/evaluation/reporting):**
  - `src/genevac/metrics/{trajectory,evacuation,crowd,aggregation,route_checks,delta_score}.py`
  - `src/genevac/prediction/{evaluation,mid_safety_metrics}.py`
  - `scripts/{run_phase6_ersi_delta_validation,run_phase4_mid_safety_validation}.py`
  - `tests/test_metrics_audit_fixes.py`
  - `docs/reports/{METRICS_AUDIT_AND_FIX_REPORT,METRICS_FINAL_VALIDATION_REPORT,METRICS_HANDOVER}.md`
  - `docs/PHASE_10_EXPERIMENTS_AND_DELIVERY.md` (audit clarification banner only)
  - Refreshed Phase 6 JSON/MD outputs in `data/processed/real_world/reports/phase6_ersi_validation/`
- **Protected & verified 0-diff vs HEAD (`88627d6`):**
  - `src/genevac/metrics/ersi.py` (audited clean, 0 defects)
  - `src/genevac/prediction/{mid,mid_core,mid_layout,layout_raster,data_contract,interfaces,safety,controller}.py`
  - `src/genevac/simulation/{engine,movement}.py`
  - All checkpoints in `data/processed/real_world/checkpoints/`
  - `pavan-part1-reference/` (read-only)

---

## 3. Summary of Confirmed & Resolved Defects (`D1`–`D17`)

| ID | File | Confirmed Defect Fixed |
| :--- | :--- | :--- |
| `D1` | `src/genevac/metrics/trajectory.py` | `calculate_fde` validated 2-tuple finite `(x, y)` coordinates |
| `D2` | `src/genevac/metrics/trajectory.py` | `calculate_prediction_coverage` returns `NaN` when `expected_count == 0` (never `0.0`); rejects bools/negatives |
| `D3` | `src/genevac/metrics/evacuation.py` | `calculate_agent_evacuation_times` selects earliest exit via `min()`, supports optional `spawn_times` for true duration, rejects bools |
| `D4` | `src/genevac/metrics/evacuation.py` | `calculate_evacuation_rate_series` enforces monotonic non-decreasing counts `<= total_population` |
| `D5`–`D6` | `src/genevac/metrics/crowd.py` | Finite 2-tuple validation, bounds validation (`width > 0`, `height > 0`), explicit closed-rectangle semantics |
| `D7`–`D8` | `src/genevac/metrics/aggregation.py` | Additive provenance (`total_count`, `excluded_count`, `non_finite_count`, `missing_count`, `std_dev_convention="sample_ddof_1"`, `is_valid`); single-sample `std_dev = NaN` (never `0.0`) |
| `D9`–`D11` | `src/genevac/metrics/route_checks.py` | Continuous Liang-Barsky `_segment_intersects_aabb`; real `RC06`/`RC09`/`RC12` clearance checks + `UNKNOWN` when geometry omitted; short-circuit dependent checks to `UNKNOWN` and `path_length = NaN` on `RC02 FAIL` |
| `D12` | `src/genevac/metrics/delta_score.py` | Reject duplicate `metric_name`; empty `MultiMetricDeltaReport.all_valid` returns `False` |
| `D13`–`D15` | `src/genevac/prediction/evaluation.py` | Strict `<= 1e-4 s` timestamp alignment (removed blind index fallback); strict `agent_id` check; fixed `skipped_samples` double-counting of `failed_samples`; added `weighted_mean_ade` & `prediction_coverage`; chronological order guard in `SampleGenerator` |
| `D16` | `src/genevac/prediction/mid_safety_metrics.py` | Added `prediction_coverage`, `last_aligned_error_m`, `full_horizon_fde_m`, `evaluation_basis="simulator_relative_not_real_world"`, displacement timestamp/finiteness checks |
| `D17` | `src/genevac/prediction/evaluation.py`, `src/genevac/metrics/aggregation.py`, `scripts/run_phase{4,6}_*.py` | Strict standard JSON serialization (`allow_nan=False`, non-finite floats -> `null`) preventing bare `NaN`/`Infinity` tokens |

---

## 4. Metric Contracts & Non-Negotiable Rules for Downstream Consumers

1. **Unavailable values:** Never coerce missing/unavailable metrics to `0.0` and never emit bare JSON `NaN`/`Infinity` tokens. Use `AggregateEvaluationReport.save_json()`, `MetricSummary.to_dict()`, and `json.dumps(..., allow_nan=False)`.
2. **Minimum separation (`< 2` agents):** `calculate_minimum_separation` returns `float("inf")` when `< 2` agents are active; callers MUST aggregate through `aggregate_metric_series` (which records `non_finite_count`) or mark the timestep `UNAVAILABLE`.
3. **Evacuation duration vs exit timestamp:** Pass `spawn_times` to `calculate_agent_evacuation_times` whenever agents have staggered or non-zero spawn times.
4. **Exit throughput:** Compute `calculate_exit_throughput` ONLY from authoritative discrete exit-crossing events; otherwise mark `UNAVAILABLE`.
5. **Collision terminology:** Always distinguish **colliding pair-timesteps** (`SFM.collision_events`) from **unique colliding pairs**.
6. **Prediction comparison fairness:** Compare models on identical valid sample IDs; report ordinary non-oracle ADE/FDE (`mean_trajectory`, `mean_of_k`) separately from `oracle_best_of_k` (`minADE@K`/`minFDE@K`) and `sample_diversity`. Never claim simulator-relative ADE/FDE as real-world accuracy.
7. **ERSI provenance:** Retain `PROVISIONAL_NOT_EMPIRICALLY_CALIBRATED` and explicit clear-air visibility provenance until empirical calibration and smoke physics exist.

---

## 5. Verified Reproduction Commands

All commands run from repository root `c:\Users\harsh\projects\genevac` on Windows PowerShell 5.1:

```powershell
# 1. Targeted audit-fix regression suite (15 tests covering D1-D17)
pytest tests/test_metrics_audit_fixes.py -q

# 2. Complete 31-module metrics, evaluation, ERSI/Delta & Phase 1-6C regression suite (304 tests)
pytest tests/test_metrics.py tests/test_metrics_audit_fixes.py tests/test_heatmaps.py tests/test_export.py tests/test_analytics_adapter_phase03.py tests/test_live_analytics_phase05.py tests/test_aggregation_phase06.py tests/test_comparability_phase06.py tests/test_scenario_comparison_phase06.py tests/test_scenario_metadata_phase06.py tests/test_pavan_integration_phase06.py tests/test_experiment_export_phase07.py tests/test_baseline_trajectory_phase07.py tests/test_evaluation_part4.py tests/test_shared_prediction_architecture.py tests/test_timestamp_consistency.py tests/test_agent_disappearance.py tests/test_data_contract.py tests/test_baseline.py tests/test_dataset_pipeline.py tests/test_simulation_adapter.py tests/test_simulation_recorder.py tests/test_ersi_and_delta_score.py tests/test_phase6_ersi_validation.py tests/test_phase6b_ersi_robustness.py tests/test_phase6c_final_validation.py tests/test_phase1_mid_layout_compatibility.py tests/test_mid_simulation_bridge.py tests/test_phase3_mid_visualization.py tests/test_phase4_mid_safety_integration.py tests/test_phase5_safety_and_simulator_integration.py -q

# 3. Refresh Phase 6 ERSI & Delta controlled validation outputs (~5 s)
python scripts/run_phase6_ersi_delta_validation.py

# 4. Strict standard JSON audit across all report artifacts (0 bare NaN/Infinity tokens)
python -c "import json; from pathlib import Path; bad=[]; [bad.append(str(p)) for root in ('data/processed/real_world/reports','data/experiments/phase10') for p in Path(root).rglob('*.json') if (lambda x: False)(json.loads(p.read_text(encoding='utf-8'), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c))))]; print('STRICT_JSON_OK')"
```

---

## 6. Key Evidence Documents

- `docs/reports/METRICS_FINAL_VALIDATION_REPORT.md` — Master consolidated validation evidence, ETH/UCY tables, completed evacuations, MID safety, ERSI/Delta, Phase 10 audit, and full test breakdown.
- `docs/reports/METRICS_AUDIT_AND_FIX_REPORT.md` — Detailed code-level audit of `D1`–`D16` from Prompt 1.
- `data/processed/real_world/reports/phase6c_final_validation/phase6_completion_report.md` — Phase 6/6B/6C consolidated ERSI & Delta evidence (`PARTIALLY SUPPORTED`).
- `data/processed/real_world/reports/phase4_mid_safety/PHASE4_MID_SAFETY_REPORT.md` — Phase 4 MID safety-layer evaluation (`N = 4, 8, 16`, mean + `K = 20`).
- `data/processed/real_world/reports/module_b_v3/eth_ucy_multisubset_comparison.json` — All 5 ETH/UCY LOSO subsets comparison (`CV`, `Social-LSTM`, `MIDPredictor`, and `ETH` `Trajectron++`).
- `docs/PHASE_10_EXPERIMENTS_AND_DELIVERY.md` — Historical Phase 10 execution report with Metrics Freeze Audit Clarification banner.

---

## 7. Known Upstream Issues & External Blockers

1. **Protected `src/genevac/prediction/mid.py:570-575`:** Local crowd-density bounding box clamps `min_x`/`min_y` at `0.0` (`max(0.0, o_last.x - crowd_radius)`) while leaving `max_x`/`max_y` unclamped, causing `ValueError` on real-world trajectories with negative coordinates `< -crowd_radius` when `include_neighbors=True`.
2. **External data needed:** SDD per-scene pixel-to-meter homographies (`EXTERNAL_DATA_REQUIRED`); real evacuation drill trajectory/timing datasets for empirical ERSI weight calibration and real-world evacuation validation.
3. **Physics models outside Part 2 scope:** Smoke/visibility dispersion model; dedicated multi-exit bottleneck/congestion geometry isolation; joint multi-agent safety optimization.

---

## 8. Git & Workspace Integrity

- **Branch:** `harsha` (no branch switch performed).
- **Stash:** `stash@{0}` untouched and preserved.
- **GitHub / Remote:** Zero commits, pushes, tags, or remote operations performed.

---

## 9. Recommended Next Step (For Human Decision — Not Started)

1. Review the local diff (`git status`, `git diff`) and both freeze reports (`METRICS_FINAL_VALIDATION_REPORT.md`, `METRICS_HANDOVER.md`), then authorize a local commit/push to `harsha` when ready.
2. In a separate, explicitly approved future task (outside this metrics freeze), consider fixing the negative-coordinate clamping bug in `src/genevac/prediction/mid.py:570-575` (`o_last.x - crowd_radius` without `max(0.0, ...)` when `environment is None`) if `EvacuationMIDPredictor` will be benchmarked directly on unshifted ETH/UCY coordinates.
