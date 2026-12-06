# ETH/UCY Real-World Leave-One-Scene-Out (LOSO) Benchmark Results

## Scope and Provenance

- **Data origin:** Genuine, unmodified ETH/UCY trajectory files under `data/raw/{eth,hotel,univ,zara1,zara2}/{train,val,test}/` (`data_origin = "real_world_observed"`, `trajectory_category = "observed"`).
- **Split strategy:** `leave_one_scene_out` (official publisher-provided `train`, `val`, `test` partitions preserved without mixing).
- **Units and horizon:** World coordinates in **metres**, observation interval **0.4 s**, history length **8** steps (3.2 s), prediction horizon **12** steps (4.8 s).
- **Conditioning:** `environment=None` (exit-related conditioning features remain neutral; no GenEvac simulation geometry or synthetic data used).
- **Evaluation integrity:** For every subset, `EvacuationMIDPredictor` was trained on `train` only, saved to a checkpoint, reloaded from disk, and evaluated alongside `ConstantVelocityPredictor` on the exact same held-out `test` samples. All 5 subsets had `0` rejected, `0` skipped, and `0` failed samples.

> [!NOTE]
> ETH/UCY benchmarks measure ordinary pedestrian motion prediction, NOT emergency evacuation performance. Oracle `best-of-20` selects the best of 20 stochastic samples against ground truth and is reported separately from `mean-of-20` ADE.

## Held-Out Test Results (in metres)

| Dataset | Train samples | Validation samples | Test samples | MID best-of-20 ADE | MID mean-of-20 ADE | MID best-of-20 FDE | CV ADE | CV FDE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ETH | 30,307 | 5,422 | 364 | 0.8507 | 1.1261 | 1.6642 | 1.0755 | 2.2819 |
| HOTEL | 29,676 | 5,203 | 1,197 | 0.2222 | 0.4417 | 0.3436 | 0.3194 | 0.6142 |
| UNIV | 9,874 | 2,800 | 24,334 | 0.3554 | 0.6079 | 0.6955 | 0.5242 | 1.1651 |
| ZARA1 | 28,577 | 5,184 | 2,356 | 0.2719 | 0.5126 | 0.5053 | 0.4272 | 0.9524 |
| ZARA2 | 26,076 | 4,262 | 5,910 | 0.2470 | 0.4631 | 0.4678 | 0.3239 | 0.7244 |
| **Macro Mean (5 scenes)** | — | — | — | **0.3895** | **0.6303** | **0.7353** | **0.5340** | **1.1476** |
| **Sample-Weighted Mean** | 124,510 | 22,871 | 34,161 | **0.3315** | **0.5760** | **0.6410** | **0.4816** | **1.0668** |

**Aggregation explanation:**
- **Macro Mean (5 scenes):** Unweighted arithmetic mean across the 5 LOSO subsets (1/5 weight per scene), matching standard ETH/UCY benchmark reporting.
- **Sample-Weighted Mean:** Weighted by each subset's held-out test sample count (total = 34,161 windows, dominated by `UNIV` = 24,334 windows).

## Training Loss History and Model Configuration

- **Random seed:** `42`
- **Model configuration (`EvacuationMIDConfig`):** `diffusion_steps=20`, `beta_start=0.0001`, `beta_end=0.04`, `horizon=12`, `prediction_interval=0.4`, `conditioning_dim=16`, `social_dim=16`, `use_social_encoding=true`, `w_social=0.0`, `d_model=64`, `hidden_dim=128`, `w_exit=0.2`, `w_obs=0.4`, `w_kin=0.35`, `decay_kin=0.15`, `k_samples=20`, `learning_rate=0.001`, `device="cpu"`, `epochs=5`, `batch_size=64`.

| Dataset | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Failed / Skipped |
|---|---:|---:|---:|---:|---:|---:|
| ETH | 0.3045 | 0.2165 | 0.2055 | 0.2033 | 0.2005 | 0 / 0 |
| HOTEL | 0.3082 | 0.2180 | 0.2069 | 0.2039 | 0.1993 | 0 / 0 |
| UNIV | 0.4153 | 0.2480 | 0.2295 | 0.2137 | 0.2048 | 0 / 0 |
| ZARA1 | 0.3109 | 0.2212 | 0.2112 | 0.2042 | 0.2012 | 0 / 0 |
| ZARA2 | 0.3219 | 0.2264 | 0.2141 | 0.2083 | 0.2051 | 0 / 0 |

## Artifacts

- Combined JSON report: `data/processed/real_world/eth_ucy_combined_report.json`
- Per-subset checkpoints: `data/processed/real_world/checkpoints/{eth_eth,hotel_hotel,univ_univ,zara1_zara1,zara2_zara2}_loso_mid.pt`
- Per-subset reports: `data/processed/real_world/reports/{eth_eth,hotel_hotel,univ_univ,zara1_zara1,zara2_zara2}_loso_eval_report.json`
