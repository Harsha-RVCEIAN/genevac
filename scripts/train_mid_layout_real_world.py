"""Stage 2 Layout-Conditioned MID training & evaluation on genuine real-world datasets.

Uses ONLY genuine real-world pedestrian datasets (ETH/UCY or SDD) and optional
real-scene layout manifests pointing to genuine scene images, masks, and
annotations. Never generates synthetic trajectories, synthetic layouts, or
fabricated geometry labels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from genevac.prediction import build_multi_agent_samples, load_eth_ucy
from genevac.prediction.baseline import ConstantVelocityPredictor
from genevac.prediction.evaluation import EvaluationSample, PredictionEvaluator
from genevac.prediction.interfaces import PredictionContext, StaticContextResolver
from genevac.prediction.layout_raster import SceneLayoutRaster, load_scene_layout_manifest
from genevac.prediction.mid_core import MIDPredictor
from genevac.prediction.mid_layout import LayoutConditionedMIDPredictor, MIDLayoutConfig
from genevac.prediction.safety import TrajectorySafetyAdapter
from genevac.prediction.social_lstm import SocialLSTMPredictor


def _load_partition_samples(
    partition_dir: Path,
    stride: int,
    expected_dt: float = 0.4,
) -> tuple[List[EvaluationSample], List[str], List[str]]:
    samples: List[EvaluationSample] = []
    sample_scene_ids: List[str] = []
    scenes: List[str] = []
    for txt_path in sorted(partition_dir.glob("*.txt")):
        scene_id = txt_path.stem
        scenes.append(scene_id)
        tracks = load_eth_ucy(txt_path)
        built = build_multi_agent_samples(
            tracks,
            history_length=8,
            prediction_horizon=12,
            stride=stride,
            expected_dt=expected_dt,
            require_regular_dt=True,
        )
        for s in built.samples:
            samples.append(s)
            sample_scene_ids.append(scene_id)
    return samples, sample_scene_ids, scenes


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 4 Prompt 2: Stage 2 Layout-Conditioned MID training and evaluation "
            "on genuine real-world datasets (ETH/UCY or SDD)."
        )
    )
    parser.add_argument("--dataset", default="ETH", help="Real-world benchmark subset name (e.g. ETH, HOTEL, UNIV, ZARA1, ZARA2).")
    parser.add_argument("--raw-subset-dir", default="data/raw/eth", help="Path to genuine ETH/UCY LOSO directory containing train/, val/, test/.")
    parser.add_argument("--stage1-ckpt", default="data/processed/real_world/checkpoints/eth_mid_core.pt", help="Path to Prompt 1 Stage 1 MID checkpoint (preserved read-only).")
    parser.add_argument("--social-lstm-ckpt", default="data/processed/real_world/checkpoints/eth_social_lstm.pt", help="Optional Phase 3 Social-LSTM checkpoint for fair comparison.")
    parser.add_argument("--scene-layouts-manifest", default=None, help="Optional JSON manifest mapping scene_id to genuine real-scene mask/homography/exit paths.")
    parser.add_argument("--checkpoint-out", default="data/processed/real_world/checkpoints/eth_mid_layout.pt", help="Output path for Stage 2 layout-conditioned checkpoint (never overwrites Stage 1).")
    parser.add_argument("--report-out", default="data/processed/real_world/reports/eth_mid_layout_eval.json", help="Output JSON report path.")
    parser.add_argument("--epochs", type=int, default=3, help="Stage 2 fine-tuning epochs (only runs if genuine layout-annotated training scenes exist).")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--stride", type=int, default=4, help="Window stride for train/val sample construction.")
    parser.add_argument("--k-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    raw_dir = Path(args.raw_subset_dir)
    if not (raw_dir / "test").is_dir():
        raise FileNotFoundError(f"Expected genuine ETH/UCY split directories under {raw_dir}")

    # Load optional genuine scene layouts manifest (never fabricate geometry if absent)
    scene_layouts: Dict[str, SceneLayoutRaster] = {}
    if args.scene_layouts_manifest:
        scene_layouts = load_scene_layout_manifest(args.scene_layouts_manifest)

    train_samples, train_sids, train_scenes = _load_partition_samples(raw_dir / "train", stride=args.stride)
    val_samples, val_sids, val_scenes = _load_partition_samples(raw_dir / "val", stride=args.stride)
    test_samples, test_sids, test_scenes = _load_partition_samples(raw_dir / "test", stride=1)

    split_manifest = {
        "split_strategy": "leave_one_scene_out",
        "train_scenes": train_scenes,
        "val_scenes": val_scenes,
        "test_scenes": test_scenes,
    }

    # Load Stage 1 MID (read-only) and initialize Stage 2 LayoutConditionedMIDPredictor
    stage1_ckpt = Path(args.stage1_ckpt)
    stage1_mid = MIDPredictor.load_checkpoint(stage1_ckpt)
    layout_mid = LayoutConditionedMIDPredictor.from_stage1_checkpoint(stage1_ckpt)

    # Attempt Stage 2 fine-tuning ONLY on samples with genuine layout annotations
    stage2_summary = layout_mid.fit_stage2(
        train_samples=train_samples,
        scene_layouts=scene_layouts,
        train_scene_ids=train_sids,
        val_samples=val_samples,
        val_scene_ids=val_sids,
        epochs=args.epochs,
        batch_size=args.batch_size,
        dataset_info={"dataset": args.dataset, "raw_subset_dir": str(raw_dir)},
        split_manifest=split_manifest,
    )

    ckpt_saved_path: Optional[str] = None
    if stage2_summary.get("stage2_trained", False):
        if Path(args.checkpoint_out).resolve() == stage1_ckpt.resolve():
            raise ValueError("checkpoint_out must not overwrite the Stage 1 checkpoint")
        layout_mid.save_checkpoint(args.checkpoint_out)
        ckpt_saved_path = str(args.checkpoint_out)
        layout_mid = LayoutConditionedMIDPredictor.load_checkpoint(args.checkpoint_out)

    # Separate held-out test samples into scenes WITH valid layout vs WITHOUT valid layout
    sample_to_sid = {id(s): sid for s, sid in zip(test_samples, test_sids)}
    test_with_layout = [
        s for s, sid in zip(test_samples, test_sids)
        if (sid in scene_layouts and scene_layouts[sid].has_valid_layout)
    ]
    test_without_layout = [
        s for s, sid in zip(test_samples, test_sids)
        if not (sid in scene_layouts and scene_layouts[sid].has_valid_layout)
    ]

    def _eval_group(samples: List[EvaluationSample], has_layout_group: bool) -> Dict[str, Any]:
        if not samples:
            return {"sample_count": 0, "evaluated": False}
        cv_eval = PredictionEvaluator(ConstantVelocityPredictor()).evaluate_samples(samples, timestep=0.4)

        lstm_res = None
        if Path(args.social_lstm_ckpt).is_file():
            lstm_pred = SocialLSTMPredictor.load_checkpoint(args.social_lstm_ckpt)
            le = PredictionEvaluator(lstm_pred).evaluate_samples(samples, timestep=0.4)
            lstm_res = {
                "evaluated_samples": le.evaluated_samples,
                "failed_samples": le.failed_samples,
                "ade": le.mean_ade,
                "fde": le.mean_fde,
            }

        mid_s1_eval = PredictionEvaluator(stage1_mid).evaluate_stochastic_samples(
            samples, k_samples=args.k_samples, timestep=0.4, seed=args.seed
        )

        # Context resolver supplies genuine SceneLayoutRaster where available, else neutral unavailable raster
        class _SceneLayoutContextResolver:
            def resolve(self, sample: Any) -> PredictionContext:
                sid = sample_to_sid.get(id(sample), "unknown") if sample is not None else "unknown"
                raster = scene_layouts.get(sid) or SceneLayoutRaster.unavailable(
                    scene_id=sid,
                    reason="No genuine scene image, mask, or geometry annotation available on disk",
                )
                return PredictionContext(environment=raster, metadata={"scene_layout": raster})

        ctx_resolver = _SceneLayoutContextResolver()

        layout_eval = PredictionEvaluator(layout_mid).evaluate_stochastic_samples(
            samples,
            k_samples=args.k_samples,
            timestep=0.4,
            seed=args.seed,
            context_resolver=ctx_resolver,
        )

        # Safety-layer evaluation on raw vs safety-adjusted deterministic mean trajectory
        safety_adapter = TrajectorySafetyAdapter()
        safety_report = PredictionEvaluator(layout_mid).evaluate_samples_with_safety(
            samples,
            safety_adapter=safety_adapter,
            timestep=0.4,
            context_resolver=ctx_resolver,
        )

        return {
            "sample_count": len(samples),
            "has_valid_layout": has_layout_group,
            "constant_velocity": {
                "evaluated_samples": cv_eval.evaluated_samples,
                "failed_samples": cv_eval.failed_samples,
                "ade": cv_eval.mean_ade,
                "fde": cv_eval.mean_fde,
            },
            "social_lstm": lstm_res,
            "mid_stage1_no_layout": {
                "evaluated_samples": mid_s1_eval.evaluated_samples,
                "failed_samples": mid_s1_eval.failed_samples,
                "mean_of_k_ade": mid_s1_eval.mean_of_k_ade,
                "mean_of_k_fde": mid_s1_eval.mean_of_k_fde,
                "oracle_best_of_k_ade": mid_s1_eval.oracle_best_of_k_ade,
                "oracle_best_of_k_fde": mid_s1_eval.oracle_best_of_k_fde,
                "mean_trajectory_ade": mid_s1_eval.mean_trajectory_ade,
                "mean_trajectory_fde": mid_s1_eval.mean_trajectory_fde,
                "mean_sample_diversity": mid_s1_eval.mean_sample_diversity,
            },
            "mid_layout_conditioned": {
                "evaluated_samples": layout_eval.evaluated_samples,
                "failed_samples": layout_eval.failed_samples,
                "mean_of_k_ade": layout_eval.mean_of_k_ade,
                "mean_of_k_fde": layout_eval.mean_of_k_fde,
                "oracle_best_of_k_ade": layout_eval.oracle_best_of_k_ade,
                "oracle_best_of_k_fde": layout_eval.oracle_best_of_k_fde,
                "mean_trajectory_ade": layout_eval.mean_trajectory_ade,
                "mean_trajectory_fde": layout_eval.mean_trajectory_fde,
                "mean_sample_diversity": layout_eval.mean_sample_diversity,
            },
            "safety_evaluation": {
                "evaluated_samples": safety_report.raw_report.evaluated_samples,
                "safety_evaluated_samples": safety_report.safety_evaluated_samples,
                "safety_unsupported_samples": safety_report.safety_unsupported_samples,
                "raw_ade": safety_report.raw_report.mean_ade,
                "raw_fde": safety_report.raw_report.mean_fde,
                "adjusted_ade": safety_report.safe_report.mean_ade,
                "adjusted_fde": safety_report.safe_report.mean_fde,
                "total_interventions": safety_report.total_interventions,
                "mean_correction_m": safety_report.mean_correction_m,
                "max_correction_m": safety_report.max_correction_m,
                "wall_obstacle_violations": safety_report.total_wall_obstacle_violations,
                "neighbor_violations": safety_report.total_neighbor_violations,
            },
        }

    report = {
        "phase": "Phase 4 Prompt 2 — Real-Scene Layout Conditioning for MID",
        "dataset": args.dataset,
        "raw_subset_dir": str(raw_dir),
        "stage1_checkpoint": str(stage1_ckpt),
        "stage2_checkpoint": ckpt_saved_path,
        "scene_layouts_manifest": args.scene_layouts_manifest,
        "split_manifest": split_manifest,
        "stage2_training": stage2_summary,
        "evaluation": {
            "scenes_with_layout": _eval_group(test_with_layout, has_layout_group=True),
            "scenes_without_layout": _eval_group(test_without_layout, has_layout_group=False),
        },
    }

    out_path = Path(args.report_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
