"""Train and evaluate Social-LSTM vs. Constant Velocity on real-world ETH/UCY LOSO data.

Uses genuine ETH/UCY multi-agent trajectories (preserving official train/val/test
scene boundaries), trains SocialLSTMPredictor on training samples only, saves and
reloads the checkpoint, and evaluates both SocialLSTMPredictor and
ConstantVelocityPredictor on the exact same held-out test samples through
PredictionEvaluator.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any, Dict, List

from genevac.prediction.baseline import ConstantVelocityPredictor
from genevac.prediction.dataset_adapter import build_multi_agent_samples
from genevac.prediction.dataset_pipeline import load_eth_ucy
from genevac.prediction.evaluation import EvaluationSample, PredictionEvaluator
from genevac.prediction.social_lstm import SocialLSTMConfig, SocialLSTMPredictor


def _load_split_multi_agent_samples(
    split_dir: Path,
    *,
    history_length: int,
    prediction_horizon: int,
    stride: int,
) -> tuple[List[EvaluationSample], Dict[str, List[EvaluationSample]]]:
    all_samples: List[EvaluationSample] = []
    by_scene: Dict[str, List[EvaluationSample]] = {}
    for txt_path in sorted(p for p in split_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"):
        tracks = load_eth_ucy(txt_path)
        quality = build_multi_agent_samples(
            tracks,
            history_length=history_length,
            prediction_horizon=prediction_horizon,
            stride=stride,
            expected_dt=0.4,
            require_regular_dt=True,
        )
        by_scene[txt_path.stem] = quality.samples
        all_samples.extend(quality.samples)
    return all_samples, by_scene


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="ETH", choices=("ETH", "HOTEL", "UNIV", "ZARA1", "ZARA2"))
    parser.add_argument("--raw-subset-dir", default="data/raw/eth")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--history-length", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-out")
    parser.add_argument("--report-out")
    args = parser.parse_args()

    subset_dir = Path(args.raw_subset_dir)
    train_samples, train_scenes = _load_split_multi_agent_samples(
        subset_dir / "train",
        history_length=args.history_length,
        prediction_horizon=args.horizon,
        stride=args.stride,
    )
    val_dir = subset_dir / "val" if (subset_dir / "val").is_dir() else subset_dir / "validation"
    val_samples, val_scenes = _load_split_multi_agent_samples(
        val_dir,
        history_length=args.history_length,
        prediction_horizon=args.horizon,
        stride=args.stride,
    )
    test_samples, test_scenes = _load_split_multi_agent_samples(
        subset_dir / "test",
        history_length=args.history_length,
        prediction_horizon=args.horizon,
        stride=1,
    )

    config = SocialLSTMConfig(
        history_length=args.history_length,
        prediction_horizon=args.horizon,
        prediction_interval=0.4,
        learning_rate=args.lr,
    )
    predictor = SocialLSTMPredictor(config=config, seed=args.seed)
    history = predictor.fit(
        train_samples,
        validation_samples=val_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        dataset_info={
            "dataset": args.dataset,
            "split_strategy": "leave_one_scene_out",
            "train_scenes": sorted(train_scenes.keys()),
            "val_scenes": sorted(val_scenes.keys()),
            "test_scenes": sorted(test_scenes.keys()),
        },
    )

    ds_lower = args.dataset.lower()
    ckpt_path = (
        Path(args.checkpoint_out)
        if args.checkpoint_out
        else Path(f"data/processed/real_world/checkpoints/{ds_lower}_social_lstm.pt")
    )
    predictor.save_checkpoint(ckpt_path)

    # Reload from checkpoint before held-out test evaluation
    reloaded = SocialLSTMPredictor.load_checkpoint(ckpt_path)
    assert reloaded.is_trained, "Reloaded checkpoint must be marked trained"

    lstm_eval = PredictionEvaluator(reloaded).evaluate_samples(test_samples, timestep=0.4)
    cv_eval = PredictionEvaluator(ConstantVelocityPredictor()).evaluate_samples(test_samples, timestep=0.4)

    per_scene_results: Dict[str, Any] = {}
    for scene_name, scene_samples in test_scenes.items():
        s_lstm = PredictionEvaluator(reloaded).evaluate_samples(scene_samples, timestep=0.4)
        s_cv = PredictionEvaluator(ConstantVelocityPredictor()).evaluate_samples(scene_samples, timestep=0.4)
        per_scene_results[scene_name] = {
            "samples": len(scene_samples),
            "social_lstm": {
                "ade": s_lstm.mean_ade,
                "fde": s_lstm.mean_fde,
                "evaluated": s_lstm.evaluated_samples,
                "failed": s_lstm.failed_samples,
            },
            "constant_velocity": {
                "ade": s_cv.mean_ade,
                "fde": s_cv.mean_fde,
                "evaluated": s_cv.evaluated_samples,
                "failed": s_cv.failed_samples,
            },
        }

    report = {
        "model": "SocialLSTMPredictor",
        "dataset": args.dataset,
        "split_strategy": "leave_one_scene_out",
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
        "test_comparison": {
            "social_lstm": {
                "ade": lstm_eval.mean_ade,
                "fde": lstm_eval.mean_fde,
                "evaluated_samples": lstm_eval.evaluated_samples,
                "failed_samples": lstm_eval.failed_samples,
            },
            "constant_velocity": {
                "ade": cv_eval.mean_ade,
                "fde": cv_eval.mean_fde,
                "evaluated_samples": cv_eval.evaluated_samples,
                "failed_samples": cv_eval.failed_samples,
            },
        },
        "per_scene": per_scene_results,
    }

    report_path = (
        Path(args.report_out)
        if args.report_out
        else Path(f"data/processed/real_world/reports/{ds_lower}_social_lstm_vs_cv.json")
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
