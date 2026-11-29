# Real-world pedestrian trajectory dataset pipeline

## Scope

This pipeline prepares only real-world pedestrian trajectory data from:

- ETH
- HOTEL
- UNIV
- ZARA1
- ZARA2
- Stanford Drone Dataset (SDD)

The five ETH/UCY subsets are handled as individual sources. No synthetic trajectory generator, GenEvac simulation recorder, or synthetic-data export path is included in this pipeline.

ETH/UCY/SDD describe ordinary pedestrian motion. They are not emergency-evacuation ground truth. Use them for pedestrian trajectory training, prediction benchmarking, and external validation; do not describe their metrics as evacuation-performance validation. Keep real-world artifacts under `data/processed/real_world/` and GenEvac simulation datasets under `data/simulation/`.

## 1. Dataset acquisition and folder organization

Acquire each dataset from its official research/project distribution (ETH BIWI Walking Pedestrians, UCY Crowds-by-Example, or standard ETH/UCY leave-one-scene-out benchmark splits) and review the applicable terms before use or redistribution. This repository pipeline does not download datasets automatically and does not bundle raw data in Git.

Expected local directory structure for leave-one-scene-out (LOSO) ETH/UCY subsets:

```text
data/
  raw/
    eth/
      train/  val/  test/
    hotel/
      train/  val/  test/
    univ/
      train/  val/  test/
    zara1/
      train/  val/  test/
    zara2/
      train/  val/  test/
    stanford/   (or sdd/<scene>/)
  processed/
    real_world/
      checkpoints/
      reports/
```

Keep source scene and official partition boundaries. Do not combine scenes and randomly split the combined data if the goal is an ETH/UCY benchmark comparison.

Inventory files:

```bash
python scripts/build_dataset.py --inventory-only --raw-root data/raw
```

Inventory is a file listing only. It does not mean the dataset was parsed or validated.

## 2. Dependencies

Core simulation/analytics dependencies are listed in `pyproject.toml`. Real-world MID training and evaluation additionally require PyTorch (`ml` optional dependency group):

```bash
pip install -e ".[ml]"
```

## 3. ETH/UCY ingestion and partition preservation

Expected row format:

```text
frame_id pedestrian_id x y
```

At 25 source frames per second, one source frame is 0.04 seconds. If annotations are 10 frames apart, adjacent observations are 0.4 seconds apart. The loader calculates timestamps from frame-index differences using a scene-wide frame origin; it does not assume every row is one 0.4-second step and does not silently resample irregular trajectories.

### Leave-one-scene-out (LOSO) subset export

To process an entire official ETH/UCY LOSO subset directory (`train/`, `val/`, `test/`) without crossing scene or split boundaries:

```bash
python scripts/build_dataset.py \
  --dataset ETH \
  --loso-dir data/raw/eth \
  --output data/processed/real_world
```

Repeat for `HOTEL`, `UNIV`, `ZARA1`, and `ZARA2` with their corresponding `data/raw/<subset>` directory.

### Single-file ingestion with partition preservation

```bash
python scripts/build_dataset.py \
  --dataset ETH \
  --file data/raw/eth/test/biwi_eth.txt \
  --scene eth_test \
  --source-split test \
  --output data/processed/real_world
```

When `--source-split` (`train`, `validation`, or `test`) is specified, `export_dataset()` writes only that partition's `.jsonl` file and partition manifest, and merges it into the combined scene manifest without overwriting earlier partitions. Conflicting writes to an existing partition are rejected unless `--overwrite` is passed. If `--source-split` is omitted, the pipeline creates deterministic agent-disjoint splits within that scene (`split_strategy: "agent_disjoint_within_scene"`), which is NOT an official ETH/UCY benchmark split.

## 4. Real-world MID training and evaluation

Train `EvacuationMIDPredictor` on processed real-world ETH/UCY partitions (with `environment=None` so exit-related conditioning remains neutral) and evaluate both MID and `ConstantVelocityPredictor` on the exact same held-out test samples:

```bash
python scripts/train_mid_real_world.py \
  --dataset ETH \
  --processed-dir data/processed/real_world \
  --epochs 10 \
  --batch-size 32 \
  --k-samples 20 \
  --seed 42
```

Checkpoints are saved to `data/processed/real_world/checkpoints/<dataset>_<scene>_mid.pt` and reloaded before validation/test evaluation. Evaluation reports are saved to `data/processed/real_world/reports/<dataset>_<scene>_eval_report.json`.

## 5. Outputs

For LOSO export (`<dataset>_<dataset>_loso`):

- `<dataset>_<dataset>_loso_train.jsonl`
- `<dataset>_<dataset>_loso_validation.jsonl`
- `<dataset>_<dataset>_loso_test.jsonl`
- `<dataset>_<dataset>_loso_manifest.json`

Each manifest marks `data_origin` as `real_world_observed`, `trajectory_category` as `observed`, `coordinate_units` as `metres`, `time_units` as `seconds`, and records the observed sampling interval and `split_strategy`.

## 6. Important limitations and unsupported protocols

- Dataset acquisition and licence review are manual.
- `stanford/train_trajnet.pkl` and `test_trajnet.pkl` are raw TrajNet pickle archives, not normalized SDD CSV/TSV world-metre tables; SDD requires verified homography conversion outside this loader.
- `EvacuationMIDPredictor` consumes single-agent `DatasetWindow` records when trained via `train_mid_real_world.py`, so social neighbor conditioning is zero-padded unless multi-agent scene-synchronized snapshots are constructed.
- `oracle_best_of_k_ade` and `oracle_best_of_k_fde` select the best of K stochastic samples against ground truth; compare `mean_of_k_ade` alongside `ConstantVelocityPredictor` ADE/FDE for non-oracle comparison.
- ETH/UCY metrics measure ordinary pedestrian motion prediction, NOT emergency evacuation performance.
