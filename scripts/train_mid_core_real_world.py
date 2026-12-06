"""Train and evaluate Phase 4 MID Core (100-step diffusion, DDIM K=20) on genuine ETH/UCY.

Uses ONLY genuine real-world ETH/UCY datasets under ``data/raw/<subset>/{train,val,test}/``
with official leave-one-scene-out splits. Never uses synthetic data or test scenes
during training or validation.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Dict, List

from genevac.prediction.baseline import ConstantVelocityPredictor
from genevac.prediction.dataset_adapter import build_multi_agent_samples
from genevac.prediction.dataset_pipeline import load_eth_ucy
from genevac.prediction.evaluation import EvaluationSample, PredictionEvaluator
from genevac.prediction.mid_core import MIDCoreConfig, MIDPredictor
from genevac.prediction.social_lstm import SocialLSTMPredictor


def _load_split_samples(
    split_dir: Path,
    *,
    history_length: int,
    prediction_horizon: int,
    stride: int,
) -> tuple[List[EvaluationSample], Dict[str, int]]:
    samples: List[EvaluationSample] = []
    counts: Dict[str, int] = {}
    for txt in sorted(p for p in split_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"):
        tracks = load_eth_ucy(txt)
        q = build_multi_agent_samples(
            tracks,
            history_length=history_length,
            prediction_horizon=prediction_horizon,
            stride=stride,
            expected_dt=0.4,
            require_regular_dt=True,
        )
        counts[txt.stem] = len(q.samples)
        samples.extend(q.samples)
    return samples, counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="ETH", choices=("ETH", "HOTEL", "UNIV", "ZARA1", "ZARA2"))
    parser.add_argument("--raw-subset-dir", default="data/raw/eth")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--train-diffusion-steps", type=int, default=100)
    parser.add_argument("--sampling-steps", type=int, default=20)
    parser.add_argument("--k-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-out")
    parser.add_argument("--report-out")
    args = parser.parse_args()

    subset_dir = Path(args.raw_subset_dir)
    train_samples, train_scenes = _load_split_samples(
        subset_dir / "train", history_length=8, prediction_horizon=12, stride=args.stride
    )
    val_dir = subset_dir / "val" if (subset_dir / "val").is_dir() else subset_dir / "validation"
    val_samples, val_scenes = _load_split_samples(
        val_dir, history_length=8, prediction_horizon=12, stride=args.stride
    )
    test_samples, test_scenes = _load_split_samples(
        subset_dir / "test", history_length=8, prediction_horizon=12, stride=1
    )

    config = MIDCoreConfig(
        history_length=8,
        prediction_horizon=12,
        prediction_interval=0.4,
        train_diffusion_steps=args.train_diffusion_steps,
        sampling_steps=args.sampling_steps,
        k_samples=args.k_samples,
        learning_rate=args.lr,
    )
    predictor = MIDPredictor(config=config, seed=args.seed)
    split_manifest = {
        "split_strategy": "leave_one_scene_out",
        "train_scenes": sorted(train_scenes.keys()),
        "val_scenes": sorted(val_scenes.keys()),
        "test_scenes": sorted(test_scenes.keys()),
    }
    history = predictor.fit(
        train_samples,
        validation_samples=val_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        dataset_info={"dataset": args.dataset, "raw_subset_dir": str(subset_dir)},
        split_manifest=split_manifest,
    )

    ds_lower = args.dataset.lower()
    ckpt_path = (
        Path(args.checkpoint_out)
        if args.checkpoint_out
        else Path(f"data/processed/real_world/checkpoints/{ds_lower}_mid_core.pt")
    )
    predictor.save_checkpoint(ckpt_path)

    # Reload checkpoint before held-out test evaluation
    reloaded = MIDPredictor.load_checkpoint(ckpt_path)
    assert reloaded.is_trained

    # K=20 stochastic evaluation through generic Phase 1 PredictionEvaluator
    mid_eval = PredictionEvaluator(reloaded).evaluate_stochastic_samples(
        test_samples, k_samples=args.k_samples, timestep=0.4, seed=args.seed
    )
    cv_eval = PredictionEvaluator(ConstantVelocityPredictor()).evaluate_samples(test_samples, timestep=0.4)

    lstm_metrics = None
    lstm_ckpt = Path(f"data/processed/real_world/checkpoints/{ds_lower}_social_lstm.pt")
    if lstm_ckpt.is_file():
        lstm_eval = PredictionEvaluator(SocialLSTMPredictor.load_checkpoint(lstm_ckpt)).evaluate_samples(
            test_samples, timestep=0.4
        )
        lstm_metrics = {
            "ade": lstm_eval.mean_ade,
            "fde": lstm_eval.mean_fde,
            "evaluated_samples": lstm_eval.evaluated_samples,
            "failed_samples": lstm_eval.failed_samples,
        }

    # Explicit K=20 sample evidence on first held-out sample
    s0 = test_samples[0]
    snap0 = s0.to_snapshot(timestep=0.4)
    m1 = reloaded.predict_samples(snap0, s0.agent_id, k_samples=args.k_samples, horizon=12, prediction_interval=0.4, seed=args.seed)
    m2 = reloaded.predict_samples(snap0, s0.agent_id, k_samples=args.k_samples, horizon=12, prediction_interval=0.4, seed=args.seed)
    repro_diff = max(
        ((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2) ** 0.5
        for tr1, tr2 in zip(m1.samples, m2.samples)
        for p1, p2 in zip(tr1.predictions, tr2.predictions)
    )

    report = {
        "model": "MIDPredictor (Phase 4 Core — 100-step Diffusion / DDIM)",
        "dataset": args.dataset,
        "split_manifest": split_manifest,
        "seed": args.seed,
        "config": dataclasses.asdict(config),
        "checkpoint_path": str(ckpt_path),
        "sample_counts": {
            "train": len(train_samples),
            "validation": len(val_samples),
            "test": len(test_samples),
        },
        "training": history,
        "provenance": reloaded.training_provenance,
        "k_sample_evidence": {
            "agent_id": s0.agent_id,
            "k_samples": m1.sample_count,
            "sample_diversity_m": m1.sample_diversity,
            "seed_reproducibility_max_diff_m": repro_diff,
            "sample_0_final_xy": (round(m1.samples[0].predictions[-1].x, 4), round(m1.samples[0].predictions[-1].y, 4)),
            "sample_1_final_xy": (round(m1.samples[1].predictions[-1].x, 4), round(m1.samples[1].predictions[-1].y, 4)),
        },
        "test_comparison": {
            "mid_core": {
                "evaluated_samples": mid_eval.evaluated_samples,
                "failed_samples": mid_eval.failed_samples,
                "mean_of_k_ade": mid_eval.mean_of_k_ade,
                "mean_of_k_fde": mid_eval.mean_of_k_fde,
                "oracle_best_of_k_ade": mid_eval.oracle_best_of_k_ade,
                "oracle_best_of_k_fde": mid_eval.oracle_best_of_k_fde,
                "mean_trajectory_ade": mid_eval.mean_trajectory_ade,
                "mean_trajectory_fde": mid_eval.mean_trajectory_fde,
                "mean_sample_diversity": mid_eval.mean_sample_diversity,
            },
            "constant_velocity": {
                "evaluated_samples": cv_eval.evaluated_samples,
                "failed_samples": cv_eval.failed_samples,
                "ade": cv_eval.mean_ade,
                "fde": cv_eval.mean_fde,
            },
            "social_lstm": lstm_metrics,
        },
    }

    report_path = (
        Path(args.report_out)
        if args.report_out
        else Path(f"data/processed/real_world/reports/{ds_lower}_mid_core_eval.json")
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
