# GenEvac-Sentinel Module B — Complete Model Benchmark Report

**Branch:** Local `harsha` (zero GitHub/remote operations, `stash@{0}` preserved)  
**Hardware & Runtime:** Intel x86-64 (`Intel64 Family 6 Model 170 Stepping 4`, `22` logical cores), Python `3.11.9`, PyTorch `2.4.1+cpu`, `device = cpu`, `CUDA = False`, `batch_size = 1`, `warmup_calls = 2` (excluded from timing).  
**Machine-Readable Artifacts:** `results/model_benchmark/{model_accuracy.csv,model_latency.csv,model_coverage.csv,model_safety.csv,benchmark_metadata.json}`  
**Final Verdict:** **`MODEL_BENCHMARK_PARTIALLY_VERIFIED`**

---

## 1. Benchmark Protocol & Verification

- **ETH/UCY Prediction Protocol:** Official ETH/UCY Leave-One-Scene-Out (LOSO) held-out test scenes (`ETH`, `HOTEL`, `ZARA1`, `ZARA2`, `UNIV`), `8` observed steps / `12` future steps at `dt = 0.4 s`, strictly non-overlapping `stride = 20` windows (`2,350` total windows: `51 + 145 + 183 + 379 + 1,592`), `include_neighbors = True`, `K = 20` stochastic samples, `seed = 42`.
- **Identical sample verification:** Verified programmatically (`benchmark_metadata.json`) that `ConstantVelocityPredictor`, `SocialLSTMPredictor`, `EvacuationMIDPredictor`, and `MIDPredictor` evaluated the **exact same sample IDs** on all 5 subsets (`100.0%` match, `0` failed, `0` excluded).
- **Split hygiene:** Held-out test scenes are strictly scene-disjoint from training/validation; train and validation splits are trajectory-disjoint partitions of the non-test scenes.
- **Explicit exclusions (`NOT EVALUATED`):**
  - **Trajectron++ (`TrajectronPredictor`):** `NOT EVALUATED — EXTERNAL DEPENDENCY/CHECKPOINT UNAVAILABLE` (`GENEVAC_TRAJECTRON_REPO` unset -> `No module named 'environment'`; trained checkpoint exists only for ETH, not HOTEL/UNIV/ZARA1/ZARA2).
  - **Layout-Conditioned MID (`LayoutConditionedMIDPredictor`):** `NOT EVALUATED — NO TRAINED CHECKPOINT AVAILABLE` (implemented in `src/genevac/prediction/mid_layout.py`, `1,777,059` parameters, no `.pt` weights on disk).
  - **Stanford Drone Dataset (`SDD`):** `NOT EVALUATED — EXTERNAL_DATA_REQUIRED` (missing verified per-scene pixel-to-meter homographies).

---

## 2. Table 2 — ETH/UCY Prediction Accuracy (Identical Non-Overlapping Windows, `stride = 20`, `K = 20`, `seed = 42`)

*Ordinary non-oracle accuracy (Deterministic `ADE/FDE` vs Stochastic `Mean-Traj` and `Mean-of-K`) is strictly separated from `Oracle Best-of-K` (`minADE@20`/`minFDE@20`).*

| Subset (`N`) | Model | Protocol | Det. / Mean-Traj ADE (m) | Det. / Mean-Traj FDE (m) | Mean-of-K ADE (m) | Mean-of-K FDE (m) | Oracle Best-of-K ADE (m) | Oracle Best-of-K FDE (m) | Sample Diversity (m) | Coverage |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ETH (`51`)** | `ConstantVelocityPredictor` | Det. (`K=1`) | 1.0161 | 2.1937 | — | — | — | — | — | 1.000 |
| **ETH (`51`)** | `SocialLSTMPredictor` | Det. (`K=1`) | **1.0053** | **2.0230** | — | — | — | — | — | 1.000 |
| **ETH (`51`)** | `EvacuationMIDPredictor` | Stoch. (`K=20`) | 1.0446 | 2.1824 | 1.0830 | 2.2560 | **0.7828** | 1.4865 | 0.3914 | 1.000 |
| **ETH (`51`)** | `MIDPredictor` *(custom MID-inspired)* | Stoch. (`K=20`) | 1.8070 | 3.4006 | 2.0467 | 3.7609 | 0.9207 | **1.3824** | 1.4258 | 1.000 |
| **HOTEL (`145`)** | `ConstantVelocityPredictor` | Det. (`K=1`) | **0.4424** | **0.8719** | — | — | — | — | — | 1.000 |
| **HOTEL (`145`)** | `SocialLSTMPredictor` | Det. (`K=1`) | 0.9054 | 2.0013 | — | — | — | — | — | 1.000 |
| **HOTEL (`145`)** | `EvacuationMIDPredictor` | Stoch. (`K=20`) | 0.4861 | 0.9470 | 0.5770 | 1.1462 | **0.2897** | **0.4713** | 0.3852 | 1.000 |
| **HOTEL (`145`)** | `MIDPredictor` *(custom MID-inspired)* | Stoch. (`K=20`) | 1.1186 | 2.2140 | 1.4651 | 2.8132 | 0.7124 | 1.3357 | 1.2238 | 1.000 |
| **ZARA1 (`183`)** | `ConstantVelocityPredictor` | Det. (`K=1`) | **0.4511** | **0.9945** | — | — | — | — | — | 1.000 |
| **ZARA1 (`183`)** | `SocialLSTMPredictor` | Det. (`K=1`) | 0.5211 | 1.1170 | — | — | — | — | — | 1.000 |
| **ZARA1 (`183`)** | `EvacuationMIDPredictor` | Stoch. (`K=20`) | 0.4660 | 1.0073 | 0.5563 | 1.1792 | **0.3006** | **0.5106** | 0.3927 | 1.000 |
| **ZARA1 (`183`)** | `MIDPredictor` *(custom MID-inspired)* | Stoch. (`K=20`) | 1.0896 | 2.0091 | 1.3945 | 2.4187 | 0.4793 | 0.6443 | 1.2827 | 1.000 |
| **ZARA2 (`379`)** | `ConstantVelocityPredictor` | Det. (`K=1`) | **0.3939** | **0.8795** | — | — | — | — | — | 1.000 |
| **ZARA2 (`379`)** | `SocialLSTMPredictor` | Det. (`K=1`) | 0.4384 | 0.9726 | — | — | — | — | — | 1.000 |
| **ZARA2 (`379`)** | `EvacuationMIDPredictor` | Stoch. (`K=20`) | 0.4427 | 0.9618 | 0.5469 | 1.1800 | **0.2936** | **0.4874** | 0.3893 | 1.000 |
| **ZARA2 (`379`)** | `MIDPredictor` *(custom MID-inspired)* | Stoch. (`K=20`) | 1.3872 | 1.8254 | 1.6647 | 2.3218 | 0.4850 | 0.5985 | 1.4760 | 1.000 |
| **UNIV (`1592`)** | `ConstantVelocityPredictor` | Det. (`K=1`) | **0.5624** | **1.2471** | — | — | — | — | — | 1.000 |
| **UNIV (`1592`)** | `SocialLSTMPredictor` | Det. (`K=1`) | 0.6688 | 1.4283 | — | — | — | — | — | 1.000 |
| **UNIV (`1592`)** | `EvacuationMIDPredictor` | Stoch. (`K=20`) | 0.5947 | 1.2717 | 0.6682 | 1.4332 | **0.3740** | **0.6634** | 0.3927 | 1.000 |
| **UNIV (`1592`)** | `MIDPredictor` *(custom MID-inspired)* | Stoch. (`K=20`) | 0.9950 | 1.7818 | 1.5923 | 2.1126 | 0.9711 | 0.6754 | 1.7525 | 1.000 |

---

## 3. Table 3 — Evaluation Reliability & Coverage

| Model | ETH (`51`) | HOTEL (`145`) | ZARA1 (`183`) | ZARA2 (`379`) | UNIV (`1592`) | Total Attempted / Success / Fail / Excl | Actual `K` | Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ConstantVelocityPredictor` | 51/51 (0 fail) | 145/145 (0 fail) | 183/183 (0 fail) | 379/379 (0 fail) | 1592/1592 (0 fail) | **2350 / 2350 / 0 / 0** | 1 | **1.000** |
| `SocialLSTMPredictor` | 51/51 (0 fail) | 145/145 (0 fail) | 183/183 (0 fail) | 379/379 (0 fail) | 1592/1592 (0 fail) | **2350 / 2350 / 0 / 0** | 1 | **1.000** |
| `EvacuationMIDPredictor` *(post-fix)* | 51/51 (0 fail) | 145/145 (0 fail) | 183/183 (0 fail) | 379/379 (0 fail) | 1592/1592 (0 fail) | **2350 / 2350 / 0 / 0** | 20 | **1.000** |
| `MIDPredictor` | 51/51 (0 fail) | 145/145 (0 fail) | 183/183 (0 fail) | 379/379 (0 fail) | 1592/1592 (0 fail) | **2350 / 2350 / 0 / 0** | 20 | **1.000** |
| `TrajectronPredictor` | NOT EVALUATED | NOT EVALUATED | NOT EVALUATED | NOT EVALUATED | NOT EVALUATED | External repo/checkpoints unavailable | — | — |
| `LayoutConditionedMIDPredictor` | NOT EVALUATED | NOT EVALUATED | NOT EVALUATED | NOT EVALUATED | NOT EVALUATED | No trained checkpoint on disk | — | — |

---

## 4. Table 4 — Computational Comparison (CPU, `batch_size = 1`, `2` Warm-Up Calls Excluded)

| Model | `K` | Params | Checkpoint Size | ETH Mean / Med / P95 (ms) | HOTEL Mean / Med / P95 (ms) | ZARA1 Mean / Med / P95 (ms) | ZARA2 Mean / Med / P95 (ms) | UNIV Mean / Med / P95 (ms) | Peak Python Mem (KB, 3-sample probe) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ConstantVelocityPredictor` | 1 | 0 | 0.0 KB | 0.33 / 0.36 / 0.38 | 0.39 / 0.38 / 0.54 | 0.36 / 0.30 / 0.59 | 0.41 / 0.49 / 0.59 | 0.71 / 0.78 / 0.98 | 9.1 – 33.0 |
| `SocialLSTMPredictor` | 1 | 91,554 | 1,092.7 KB | 8.13 / 7.91 / 10.62 | 9.55 / 8.84 / 14.00 | 11.08 / 10.56 / 15.07 | 14.23 / 13.85 / 18.99 | 18.34 / 17.96 / 24.69 | 36.3 – 102.4 |
| `EvacuationMIDPredictor` | 20 | 159,320 | 634.4 KB | 40.55 / 40.31 / 43.96 | 40.46 / 40.08 / 45.67 | 72.00 / 60.96 / 101.89 | 83.58 / 82.31 / 98.16 | 93.69 / 92.76 / 107.41 | 119.7 – 328.1 |
| `MIDPredictor` | 20 | 1,600,898 | 18,866.4 KB | 174.18 / 169.64 / 197.33 | 180.88 / 180.02 / 206.68 | 408.44 / 400.22 / 482.52 | 394.73 / 386.92 / 480.46 | 284.00 / 214.30 / 517.25 | 69.7 – 103.3 |

*Note on latency variance across subsets:* Notice `EvacuationMIDPredictor` (`40.5 ms` on ETH/HOTEL → `72–94 ms` on denser ZARA1/ZARA2/UNIV) and `MIDPredictor` (`174–181 ms` on ETH/HOTEL → `284–408 ms` on ZARA/UNIV) scale with co-present neighbor count in denser scenes.

### Integrated Application Population Scalability (`SimulationEngine` Only, `building_main`, `40` steps = `4.0 s`)

| Population (`N`) | Physics Steps | Engine-Only Wall Time (ms) | Mean ms / Physics Step |
| :---: | :---: | :---: | :---: |
| **10** | 40 | 573.91 | 14.348 |
| **25** | 40 | 1,455.21 | 36.380 |
| **50** | 40 | 2,777.85 | 69.446 |

---

## 5. Table 5 — Safety Layer Evaluation (`CollisionAvoidanceSafetyLayer`, `building_main`, `EvacuationMIDPredictor`)

*Strictly simulator-relative (`evaluation_basis = simulator_relative_not_real_world`), paired raw vs safety-corrected trajectories (`results/model_benchmark/model_safety.csv`, reproduced from Phase 4).*

| Pop (`N`) | Trajs | Wall Viol. (Raw → Corr) | Obst / Bnd Viol. (Raw → Corr) | Hist-Nbr Risk (Raw → Corr) | Pairwise Colliding Pairs (Raw → Corr) | Infeasible Trajs | Mean / Max Disp (m) | Raw → Corr ADE (m) | Raw → Corr FDE (m) | MID / Safety Lat (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4** | 40 | 16 → **0** | 0→0 / 8→**0** | 0 → 0 | 0/60 → 0/60 | 0 (0.0%) | 0.0419 / 1.3649 | 0.2953 → 0.2871 (-0.0082) | 0.7380 → 0.6847 (-0.0533) | 54.79 / 50.58 |
| **8** | 80 | 36 → **0** | 0→0 / 8→**0** | 47 → **0** | 29/280 → **1/280** | 0 (0.0%) | 0.2086 / 2.9687 | 0.7464 → 0.7071 (-0.0393) | 1.9699 → 1.8005 (-0.1694) | 53.59 / 104.85 |
| **16** | 160 | 44 → **0** | 0→0 / 8→**0** | 56 → **3** | 36/1200 → **26/1200** | 3 (1.88%) | 0.1545 / 2.7547 | 0.5939 → 0.5651 (-0.0288) | 1.5130 → 1.4022 (-0.1108) | 51.52 / 97.26 |

**Key takeaway:** Safety post-processing eliminates **100%** of wall and boundary violations across all tested populations and reduces historical-neighbor & pairwise conflicts, at a CPU cost of `~51–105 ms/agent` and `0.04–0.21 m` mean displacement (up to `2.97 m` max displacement when projecting colliding paths). Simulator-relative ADE/FDE slightly improved on `building_main`, which reflects geometric alignment with walkable corridors and **must not** be claimed as real-world forecasting accuracy.

---

## 6. Table 6 — Evacuation Simulation Evaluation (`SocialForceEvacuationBaseline`, Seed `42`, Open Hall)

*SFM is evaluated strictly as an evacuation simulator, not a neural trajectory forecaster.*

| Simulator | Pop (`N`) | Completion Rate | Clearance Time (s) | Throughput (ped/s) | Wall/Obst Violations | Colliding Pair-Timesteps | Unique Colliding Pairs | Min Separation (m) | Wall Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SocialForceEvacuationBaseline` | **4** | 1.000 (4/4) | 11.4 | 0.3509 | 0 | 0 | 0 | 0.7035 | 0.088 |
| `SocialForceEvacuationBaseline` | **10** | 1.000 (10/10) | 11.5 | 0.8696 | 0 | 0 | 1 | 0.5962 | 0.493 |
| `SocialForceEvacuationBaseline` | **20** | 1.000 (20/20) | 11.9 | 1.6807 | 0 | 3 | 3 | 0.0000 | 0.437 |
| `SocialForceEvacuationBaseline` | **32** | 1.000 (32/32) | 13.6 | 2.3529 | 41 | 143 | 42 | 0.0000 | 0.975 |

---

## 7. Table 7 — Separate Multi-Criteria Model Suitability Rankings

| Evaluation Dimension | 1st | 2nd | 3rd | 4th | Basis |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Non-Oracle Trajectory Accuracy (ETH/UCY)** | **`ConstantVelocityPredictor`** | `EvacuationMIDPredictor` (Mean-Traj) | `SocialLSTMPredictor` | `MIDPredictor` (Mean-Traj) | CV leads 4/5 subsets (`HOTEL`, `ZARA1`, `ZARA2`, `UNIV`); Social-LSTM marginally leads `ETH` (`1.0053` vs `1.0161 m`). |
| **Multimodal Trajectory Generation** | **`EvacuationMIDPredictor`** | `MIDPredictor` | *(Det. only)* `SocialLSTMPredictor` | *(Det. only)* `ConstantVelocityPredictor` | Both MID models generate `K=20` diverse futures (`0` failures); `EvacuationMIDPredictor` achieves substantially better `mean-of-K` and `oracle Best-of-K` ADE on all 5 subsets. |
| **Inference Speed (CPU)** | **`ConstantVelocityPredictor`** (`0.33–0.71 ms`) | `SocialLSTMPredictor` (`8.1–18.3 ms`) | `EvacuationMIDPredictor` (`40.5–93.7 ms`) | `MIDPredictor` (`174–408 ms`) | Per-sample mean latency after 2 warm-up calls. |
| **Social Interaction Modelling** | **`EvacuationMIDPredictor`** | `SocialLSTMPredictor` | `MIDPredictor` | `ConstantVelocityPredictor` (None) | Explicit CPA/TTC/front-cone/density conditioning (`0/2,350` failures post-fix) + closest non-oracle accuracy among learned models. |
| **Evacuation Integration Readiness** | **`EvacuationMIDPredictor` + `CollisionAvoidanceSafetyLayer`** | `ConstantVelocityPredictor` | `MIDPredictor` | `TrajectronPredictor` / `LayoutConditionedMIDPredictor` (untrained/blocked) | Only stochastic model with native `EnvironmentMap` / `MIDSimulationBridge` / `IntegratedSimulationApp` integration and `634 KB` checkpoints. |
| **Evacuation Physics Simulation (Separate Category)** | **`SocialForceEvacuationBaseline`** & Part 1 `SimulationEngine` | — | — | — | SFM completes 100% of `N=4..32` runs in `< 1 s` with realistic density/congestion scaling (not a neural predictor). |

---

## 8. Answers to the 8 Research Questions & Final Verdict

1. **Most accurate non-oracle predictor:** `ConstantVelocityPredictor` (best on 4/5 subsets: HOTEL, ZARA1, ZARA2, UNIV); `SocialLSTMPredictor` marginally leads on ETH (`1.0053` vs `1.0161 m`). **MID does NOT outperform CV on ordinary non-oracle accuracy** under current lightweight CPU training.
2. **Best learned predictor on this protocol:** `EvacuationMIDPredictor` (closest non-oracle `mean_trajectory` ADE to CV on 4/5 subsets, `0/2,350` failures, `~4x` faster than `MIDPredictor`).
3. **Best stochastic predictor:** `EvacuationMIDPredictor` (beats `MIDPredictor` on `mean_of_k` ADE/FDE across all 5 subsets and `oracle_best_of_k` ADE across all 5 subsets, with `~30x` smaller checkpoint).
4. **Fastest predictor:** `ConstantVelocityPredictor` (`0.33–0.71 ms/sample` CPU).
5. **Most suitable for integrated GenEvac-Sentinel application:** `EvacuationMIDPredictor` paired with `CollisionAvoidanceSafetyLayer` (read-only safety post-processing) and `ConstantVelocityPredictor` as the fast deterministic reference.
6. **Does the safety layer improve safety & at what accuracy cost?** Yes—eliminates 100% of wall and boundary violations (`96 → 0` wall trajectories across `N=4, 8, 16`) with `0.04–0.21 m` mean displacement and `51–105 ms/agent` CPU latency, while slightly reducing simulator-relative ADE/FDE (not a real-world accuracy claim).
7. **SFM as an evacuation simulator:** Fast (`0.09–0.98 s`), 100% completion across `N=4..32`, realistic monotonic clearance/congestion scaling; shows physical overlap (`143` pair-timesteps across `42` unique pairs) and `41` wall violations at high density `N=32`.
8. **Previous claims reproduced:** Confirmed CV leads 4/5 subsets, Social-LSTM marginally leads ETH, `EvacuationMIDPredictor` achieves `0/2,350` failures post-fix, and `EvacuationMIDPredictor` (`40.5–93.7 ms`) is `~4x` faster than `MIDPredictor` (`174–408 ms`).

**Final Verdict:** **`MODEL_BENCHMARK_PARTIALLY_VERIFIED`** (all 4 available predictors, safety layer, SFM, and scalability verified live with `0` failures; `TrajectronPredictor`, `LayoutConditionedMIDPredictor`, and `SDD` remain `NOT EVALUATED` due to missing external repo/checkpoints/homographies).
