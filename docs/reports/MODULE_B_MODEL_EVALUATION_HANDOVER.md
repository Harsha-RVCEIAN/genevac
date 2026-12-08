# GenEvac-Sentinel Module B — Model Evaluation Handover

**Branch:** Local `harsha` (zero GitHub/remote operations, `stash@{0}` preserved)  
**Benchmark Verdict:** **`MODEL_BENCHMARK_PARTIALLY_VERIFIED`**

---

## 1. Executive Selection Summary

| Role | Recommended Model | Evidence Summary |
| :--- | :--- | :--- |
| **Best Deterministic Baseline** | `ConstantVelocityPredictor` | Best non-oracle ADE/FDE on 4/5 ETH/UCY subsets (`HOTEL`, `ZARA1`, `ZARA2`, `UNIV`); `0.33–0.71 ms/sample` CPU; `0` failures. |
| **Best Learned Predictor (Evaluated Protocol)** | `EvacuationMIDPredictor` | Closest learned non-oracle accuracy to CV on 4/5 subsets (`SocialLSTMPredictor` marginally leads on `ETH` `1.0053` vs `1.0446 m`); `0/2,350` failures post-fix. |
| **Best Stochastic Predictor** | `EvacuationMIDPredictor` (`K=20`) | Outperforms custom `MIDPredictor` (`mid_core`) on `mean-of-K` and `oracle Best-of-K` ADE across all 5 ETH/UCY subsets at `~4x` lower CPU latency and `~30x` smaller checkpoint (`634 KB` vs `18.9 MB`). |
| **Fastest Predictor** | `ConstantVelocityPredictor` | `0.33–0.71 ms` mean CPU latency (`< 1 ms` P95 on all 5 subsets). |
| **Most Suitable for Integrated Application** | `EvacuationMIDPredictor` + `CollisionAvoidanceSafetyLayer` | Native `EnvironmentMap` / `MIDSimulationBridge` / `IntegratedSimulationApp` (`--mid-checkpoint`) integration, read-only safety shield eliminating 100% of wall/boundary violations. |
| **Does MID Outperform CV?** | **No (non-oracle)** | Under current lightweight CPU training, neither `EvacuationMIDPredictor` nor `MIDPredictor` beats CV on ordinary non-oracle ADE/FDE. Only `oracle Best-of-20` is lower due to multi-sample diversity. |

---

## 2. Experimentally Supported vs Unverified Claims

### Supported by Reproduced Local Evidence
- Zero-failure evaluation (`2,350/2,350` identical non-overlapping windows) for `ConstantVelocityPredictor`, `SocialLSTMPredictor`, `EvacuationMIDPredictor`, and `MIDPredictor` across all 5 official ETH/UCY LOSO test scenes.
- Exact per-sample CPU latency distributions (`mean`, `median`, `P95`), parameter counts, and checkpoint sizes in `results/model_benchmark/model_latency.csv`.
- Paired raw vs safety-corrected `CollisionAvoidanceSafetyLayer` evidence (`results/model_benchmark/model_safety.csv`) showing `100%` wall/boundary violation elimination on `building_main` without mutating simulation state.
- Completed `SocialForceEvacuationBaseline` evacuation scaling (`N=4..32`, 100% completion, `< 1 s` wall runtime) and `SimulationEngine` population scaling (`N=10, 25, 50`).

### Explicitly Unverified / `NOT EVALUATED`
- **`TrajectronPredictor`:** `NOT EVALUATED — EXTERNAL DEPENDENCY/CHECKPOINT UNAVAILABLE` (`GENEVAC_TRAJECTRON_REPO` unset; trained checkpoint exists only for ETH).
- **`LayoutConditionedMIDPredictor`:** `NOT EVALUATED — NO TRAINED CHECKPOINT AVAILABLE` (implemented in `mid_layout.py`, `1,777,059` params, untrained).
- **SDD, real evacuation drills, empirical ERSI calibration, smoke/visibility physics:** Remain `EXTERNAL_DATA_REQUIRED` (`ERSI` remains `PARTIALLY SUPPORTED`).

---

## 3. Generated Artifacts Catalog

- `docs/reports/MODULE_B_MODEL_ARCHITECTURE_COMPARISON.md`
- `docs/reports/MODULE_B_MODEL_BENCHMARK_REPORT.md`
- `docs/reports/MODULE_B_MODEL_EVALUATION_HANDOVER.md`
- `results/model_benchmark/model_accuracy.csv`
- `results/model_benchmark/model_latency.csv`
- `results/model_benchmark/model_coverage.csv`
- `results/model_benchmark/model_safety.csv`
- `results/model_benchmark/benchmark_metadata.json`

---

## 4. Reproducibility Commands

```powershell
# Verify strict standard JSON on benchmark_metadata.json
python -c "import json; from pathlib import Path; json.loads(Path('results/model_benchmark/benchmark_metadata.json').read_text(encoding='utf-8'), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c))); print('STRICT_JSON_OK')"

# Verify full 53-module repository regression suite (506 passed, 1 skipped)
$env:SDL_VIDEODRIVER="dummy"; $env:SDL_AUDIODRIVER="dummy"; pytest tests -q -rs
```
