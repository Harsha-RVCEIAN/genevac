"""Train and evaluate EvacuationMIDPredictor on processed real-world ETH/UCY partitions.

This script:
1. Loads only processed real-world ETH/UCY partitions from ``data/processed/real_world/``.
2. Validates manifest provenance and rejects simulation-generated data.
3. Converts DatasetWindow records into EvaluationSample objects.
4. Trains EvacuationMIDPredictor on training samples ONLY (environment=None).
5. Saves the trained checkpoint and reloads it for validation and held-out test evaluation.
6. Evaluates ConstantVelocityPredictor on the exact same held-out test samples.
7. Writes a machine-readable JSON evaluation report.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from genevac.prediction.baseline import ConstantVelocityPredictor
from genevac.prediction.dataset_adapter import (
    load_real_world_partition_samples,
    validate_mid_config_for_samples,
    validate_real_world_manifest,
)
from genevac.prediction.evaluation import PredictionEvaluator
from genevac.prediction.mid import EvacuationMIDConfig, EvacuationMIDPredictor


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_real_world_mid_pipeline(
    *,
    processed_dir: str | Path,
    dataset: str,
    scene: str,
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-3,
    k_samples: int = 20,
    diffusion_steps: int = 20,
    history_length: int = 8,
    horizon: int = 12,
    prediction_interval: float = 0.4,
    seed: int = 42,
    max_train_samples: int | None = None,
    max_eval_samples: int | None = None,
    checkpoint_path: str | Path | None = None,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run real-world ETH/UCY MID training, checkpointing, and baseline comparison."""
    proc = Path(processed_dir)
    prefix = f"{dataset.lower()}_{scene.lower()}"
    manifest_path = proc / f"{prefix}_manifest.json"
    train_path = proc / f"{prefix}_train.jsonl"
    val_path = proc / f"{prefix}_validation.jsonl"
    test_path = proc / f"{prefix}_test.jsonl"

    manifest = validate_real_world_manifest(manifest_path)

    train_report = load_real_world_partition_samples(
        train_path,
        manifest_path=manifest_path,
        expected_split="train",
        expected_history_length=history_length,
        expected_horizon=horizon,
        expected_interval=prediction_interval,
    )
    val_report = load_real_world_partition_samples(
        val_path,
        manifest_path=manifest_path,
        expected_split="validation",
        expected_history_length=history_length,
        expected_horizon=horizon,
        expected_interval=prediction_interval,
    )
    test_report = load_real_world_partition_samples(
        test_path,
        manifest_path=manifest_path,
        expected_split="test",
        expected_history_length=history_length,
        expected_horizon=horizon,
        expected_interval=prediction_interval,
    )

    train_samples = train_report.samples[:max_train_samples] if max_train_samples else train_report.samples
    val_samples = val_report.samples[:max_eval_samples] if max_eval_samples else val_report.samples
    test_samples = test_report.samples[:max_eval_samples] if max_eval_samples else test_report.samples

    if not train_samples:
        raise ValueError(f"No valid training samples found in {train_path}")
    if not test_samples:
        raise ValueError(f"No valid test samples found in {test_path}")

    _set_seed(seed)
    config = EvacuationMIDConfig(
        diffusion_steps=diffusion_steps,
        horizon=horizon,
        prediction_interval=prediction_interval,
        k_samples=k_samples,
        learning_rate=lr,
    )
    validate_mid_config_for_samples(config, train_samples)
    validate_mid_config_for_samples(config, test_samples)
    if val_samples:
        validate_mid_config_for_samples(config, val_samples)

    predictor = EvacuationMIDPredictor(config)
    loss_history = predictor.fit(
        train_samples,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        environment=None,
        training_source=f"real_world:{dataset}:{scene}",
    )

    ckpt_dest = Path(checkpoint_path) if checkpoint_path else proc / "checkpoints" / f"{prefix}_mid.pt"
    predictor.save_checkpoint(ckpt_dest)

    # Always reload from checkpoint before validation/test evaluation
    eval_predictor = EvacuationMIDPredictor.load_checkpoint(ckpt_dest, device=config.device)

    val_mid_metrics = (
        eval_predictor.evaluate_stochastic(
            val_samples,
            environment=None,
            k_samples=k_samples,
            seed=seed,
        )
        if val_samples
        else None
    )
    test_mid_metrics = eval_predictor.evaluate_stochastic(
        test_samples,
        environment=None,
        k_samples=k_samples,
        seed=seed,
    )

    # Evaluate ConstantVelocityPredictor on the exact same held-out test samples
    cv_evaluator = PredictionEvaluator(ConstantVelocityPredictor())
    test_cv_report = cv_evaluator.evaluate_samples(test_samples, timestep=prediction_interval)
    val_cv_report = (
        cv_evaluator.evaluate_samples(val_samples, timestep=prediction_interval)
        if val_samples
        else None
    )

    report = {
        "data_origin": manifest.get("data_origin"),
        "dataset": dataset,
        "scene": scene,
        "split_strategy": manifest.get("split_strategy"),
        "coordinate_units": manifest.get("coordinate_units", "metres"),
        "prediction_interval_seconds": prediction_interval,
        "history_length": history_length,
        "prediction_horizon": horizon,
        "random_seed": seed,
        "model_config": dataclasses.asdict(config),
        "checkpoint_path": str(ckpt_dest),
        "sample_counts": {
            "train_loaded": len(train_samples),
            "train_rejected": train_report.rejected_samples,
            "validation_loaded": len(val_samples),
            "validation_rejected": val_report.rejected_samples,
            "test_loaded": len(test_samples),
            "test_rejected": test_report.rejected_samples,
        },
        "training": {
            "epochs": epochs,
            "batch_size": batch_size,
            "loss_history": loss_history,
            "provenance": eval_predictor.training_provenance,
        },
        "validation_metrics": {
            "mid": {
                "oracle_best_of_k_ade": val_mid_metrics["oracle_best_of_k_ade"],
                "oracle_best_of_k_fde": val_mid_metrics["oracle_best_of_k_fde"],
                "mean_of_k_ade": val_mid_metrics["mean_of_k_ade"],
                "evaluated_samples": val_mid_metrics["evaluated_samples"],
                "skipped_samples": val_mid_metrics["skipped_samples"],
                "failed_samples": val_mid_metrics["failed_samples"],
                "is_trained_model": val_mid_metrics["is_trained_model"],
            }
            if val_mid_metrics is not None
            else None,
            "constant_velocity": {
                "ade": val_cv_report.mean_ade,
                "fde": val_cv_report.mean_fde,
                "evaluated_samples": val_cv_report.evaluated_samples,
                "skipped_samples": val_cv_report.skipped_samples,
                "failed_samples": val_cv_report.failed_samples,
            }
            if val_cv_report is not None
            else None,
        },
        "test_metrics": {
            "mid": {
                "oracle_best_of_k_ade": test_mid_metrics["oracle_best_of_k_ade"],
                "oracle_best_of_k_fde": test_mid_metrics["oracle_best_of_k_fde"],
                "mean_of_k_ade": test_mid_metrics["mean_of_k_ade"],
                "mean_diversity": test_mid_metrics["mean_diversity"],
                "evaluated_samples": test_mid_metrics["evaluated_samples"],
                "skipped_samples": test_mid_metrics["skipped_samples"],
                "failed_samples": test_mid_metrics["failed_samples"],
                "is_trained_model": test_mid_metrics["is_trained_model"],
            },
            "constant_velocity": {
                "ade": test_cv_report.mean_ade,
                "fde": test_cv_report.mean_fde,
                "median_ade": test_cv_report.median_ade,
                "median_fde": test_cv_report.median_fde,
                "evaluated_samples": test_cv_report.evaluated_samples,
                "skipped_samples": test_cv_report.skipped_samples,
                "failed_samples": test_cv_report.failed_samples,
            },
        },
    }

    rep_dest = Path(report_path) if report_path else proc / "reports" / f"{prefix}_eval_report.json"
    rep_dest.parent.mkdir(parents=True, exist_ok=True)
    rep_dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", default="data/processed/real_world")
    parser.add_argument("--dataset", required=True, choices=("ETH", "HOTEL", "UNIV", "ZARA1", "ZARA2"))
    parser.add_argument("--scene", help="Processed scene prefix (default: <dataset>_loso)")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--k-samples", type=int, default=20)
    parser.add_argument("--diffusion-steps", type=int, default=20)
    parser.add_argument("--history-length", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--prediction-interval", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-eval-samples", type=int)
    parser.add_argument("--checkpoint-out")
    parser.add_argument("--report-out")
    args = parser.parse_args()

    scene = args.scene or f"{args.dataset.lower()}_loso"
    report = run_real_world_mid_pipeline(
        processed_dir=args.processed_dir,
        dataset=args.dataset,
        scene=scene,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        k_samples=args.k_samples,
        diffusion_steps=args.diffusion_steps,
        history_length=args.history_length,
        horizon=args.horizon,
        prediction_interval=args.prediction_interval,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        checkpoint_path=args.checkpoint_out,
        report_path=args.report_out,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
