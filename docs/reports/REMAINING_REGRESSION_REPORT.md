# Module B — Remaining 19 Regression Modules & Full 51-Module Suite Report

**Branch:** Local `harsha` (base commit `3c7162f`, zero remote operations, `stash@{0}` preserved)  
**Environment:** Windows 11, Python 3.11.9, pytest 9.2.0, `SDL_VIDEODRIVER=dummy`, `SDL_AUDIODRIVER=dummy`

---

## 1. Per-Module Execution Results for All 19 Previously Excluded Modules

Every one of the 19 previously excluded modules was executed individually (`pytest <module> -q --tb=short`):

| # | Test Module | Group | Passed | Failed | Skipped | Errors | Runtime (s) | Status / Notes |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `tests/test_eth_ucy_mid_integration.py` | MID architecture & integration | 9 | 0 | 0 | 0 | 11.90 | PASS |
| 2 | `tests/test_mid_core.py` | MID architecture & integration | 3 | 0 | 0 | 0 | 12.95 | PASS |
| 3 | `tests/test_mid_layout.py` | MID architecture & integration | 4 | 0 | 0 | 0 | 12.66 | PASS |
| 4 | `tests/test_mid_phase07.py` | MID architecture & integration | 11 | 0 | 0 | 0 | 10.96 | PASS |
| 5 | `tests/test_mid_social_and_driven_mode.py` | MID architecture & integration | 10 | 0 | 0 | 0 | 37.03 | PASS |
| 6 | `tests/test_phase2_classical_and_pipeline.py` | Prediction pipeline | 12 | 0 | 0 | 0 | 5.07 | PASS |
| 7 | `tests/test_prediction.py` | Prediction | 3 | 0 | 0 | 0 | 3.95 | PASS |
| 8 | `tests/test_social_lstm.py` | Social-LSTM | 3 | 0 | 0 | 0 | 6.54 | PASS |
| 9 | `tests/test_trajectron_adapter.py` | Trajectron++ | 4 | 0 | **1** | 0 | 3.71 | PASS (1 explicit env skip — see Section 3) |
| 10 | `tests/test_experiments.py` | Experiments | 1 | 0 | 0 | 0 | 0.10 | PASS |
| 11 | `tests/test_integrated_app.py` | GUI & app integration | 29 | 0 | 0 | 0 | 52.30 | PASS |
| 12 | `tests/test_integration_simulation.py` | Simulation integration | 4 | 0 | 0 | 0 | 7.67 | PASS |
| 13 | `tests/test_pedestrians.py` | Pedestrians | 2 | 0 | 0 | 0 | 0.11 | PASS |
| 14 | `tests/test_phase09_verification.py` | Phase 9 verification | 15 | 0 | 0 | 0 | 7.73 | PASS |
| 15 | `tests/test_presentation_and_controller.py` | Visualization & controller | 10 | 0 | 0 | 0 | 80.40 | PASS |
| 16 | `tests/test_regression_part2_part3.py` | Part 2/3 regression | 27 | 0 | 0 | 0 | 4.68 | PASS |
| 17 | `tests/test_simulation.py` | Simulation | 1 | 0 | 0 | 0 | 0.07 | PASS |
| 18 | `tests/test_six_layer_visualization.py` | Visualization | 12 | 0 | 0 | 0 | 34.06 | PASS |
| 19 | `tests/test_visualization_refinement.py` | Visualization | 5 | 0 | 0 | 0 | 12.09 | PASS |
| — | **Subtotal (19 modules)** | — | **165** | **0** | **1** | **0** | — | **ALL 19 MODULES EXITED 0** |

---

## 2. Confirmed Integration Defect Caught & Fixed During Combined Collection

When running all 51 modules together in one `pytest tests -q -rs` session, **2 collection errors** occurred:

- `tests/test_phase3_mid_visualization.py` (`ImportError: cannot import name 'WorldViewport' from 'genevac.visualization.renderer'`)
- `tests/test_phase4_mid_safety_integration.py` (`ImportError: cannot import name 'WorldViewport' from 'genevac.visualization.renderer'`)

**Root Cause (Owned Module B File `src/genevac/visualization/integrated_app.py:93-97`):**
`integrated_app.py` uses a two-phase loader that temporarily removes `src` from `sys.path`, loads `pavan-part1-reference/src` modules (including Pavan's older `genevac.visualization.renderer` lacking `WorldViewport`), and then restores only previously cached `harsha_modules` in Step C. Any `genevac.*` submodule newly imported during Step B (not yet present in `harsha_modules`) leaked permanently into `sys.modules`, hijacking later imports in the same Python process.

**Authorized Fix Applied (`src/genevac/visualization/integrated_app.py:93-100`):**
In Step C, purged all temporary `genevac` / `genevac.*` entries loaded from `PAVAN_SRC` before restoring `harsha_modules` and `HARSHA_SRC` (verified zero lazy `genevac` imports inside `pavan-part1-reference/src/genevac/`). All references stored in the `PAVAN` dict remain intact, and downstream imports resolve cleanly from `src/genevac/`.

---

## 3. Skipped Test & External Blocker Details

- **Exact skipped test (1 of 482):**
  `tests/test_trajectron_adapter.py:113`
- **Exact skip reason reported by pytest:**
  `Set GENEVAC_TRAJECTRON_REPO and train eth_trajectron checkpoint to run genuine upstream integration test.`
- **Classification:** External upstream Trajectron++ environment configuration (`GENEVAC_TRAJECTRON_REPO` unset); the 4 local adapter unit/contract tests in `test_trajectron_adapter.py` all passed.

---

## 4. Combined Full Repository Regression Result (All 51 Modules)

Includes:
- Previously verified 31 metrics/analytics/evaluation/ERSI/Phase 1–6C modules (`304` tests)
- All 19 previously excluded modules (`165` passed, `1` skipped)
- New `tests/test_mid_negative_coordinates.py` (`12` tests)

**Exact executed command:**
```powershell
$env:SDL_VIDEODRIVER="dummy"; $env:SDL_AUDIODRIVER="dummy"; pytest tests -q -rs
```

**Actual observed result:**
- **`481 passed, 0 failed, 1 skipped, 0 errors`** (`15` third-party `anyio`/`matplotlib` deprecation warnings) in **`144.43 s` (`0:02:24`)**.
- Zero assertions weakened, zero tests deleted, zero protected architectures rewritten.
