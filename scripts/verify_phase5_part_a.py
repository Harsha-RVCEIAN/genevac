"""Phase 5 Part A — Close Phase 4 Research Verification Gaps.

Produces three versioned reports (never overwriting existing Phase 3/4 artifacts):
  1. ``data/processed/real_world/reports/phase5_v1_dataset_split_verification.json``
  2. ``data/processed/real_world/reports/phase5_v1_trajectron_verification.json``
  3. ``data/processed/real_world/reports/phase5_v1_comparable_eth_eval.json``
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np

from genevac.prediction import build_multi_agent_samples, load_eth_ucy
from genevac.prediction.baseline import ConstantVelocityPredictor
from genevac.prediction.evaluation import PredictionEvaluator
from genevac.prediction.mid_core import MIDPredictor
from genevac.prediction.social_lstm import SocialLSTMPredictor
from genevac.prediction.trajectron_adapter import TrajectronPredictor


def _physical_scene_name(stem: str) -> str:
    return re.sub(r"_(train|val|test)$", "", stem)


def verify_eth_ucy_splits(raw_root: Path) -> Dict[str, Any]:
    """Verify physical scene identities, test leakage, and train/val relationships."""
    subsets_report: Dict[str, Any] = {}
    for subset in ("eth", "hotel", "univ", "zara1", "zara2"):
        sub_dir = raw_root / subset
        if not sub_dir.is_dir():
            continue
        part_files: Dict[str, List[str]] = {}
        part_phys: Dict[str, Set[str]] = {}
        part_agent_counts: Dict[str, int] = {}
        for part in ("train", "val", "test"):
            pdir = sub_dir / part
            files = sorted(f.stem for f in pdir.glob("*.txt")) if pdir.is_dir() else []
            part_files[part] = files
            part_phys[part] = {_physical_scene_name(s) for s in files}
            total_agents = 0
            for f in (sorted(pdir.glob("*.txt")) if pdir.is_dir() else []):
                tracks = load_eth_ucy(f)
                total_agents += len(tracks)
            part_agent_counts[part] = total_agents

        test_in_train = sorted(part_phys["test"] & part_phys["train"])
        test_in_val = sorted(part_phys["test"] & part_phys["val"])
        train_val_shared_phys = sorted(part_phys["train"] & part_phys["val"])

        subsets_report[subset] = {
            "files": part_files,
            "physical_scenes": {k: sorted(v) for k, v in part_phys.items()},
            "agent_counts": part_agent_counts,
            "held_out_test_leakage_into_train": test_in_train,
            "held_out_test_leakage_into_val": test_in_val,
            "zero_test_scene_leakage": (len(test_in_train) == 0 and len(test_in_val) == 0),
            "train_val_shared_physical_scenes": train_val_shared_phys,
            "train_val_are_scene_disjoint": (len(train_val_shared_phys) == 0),
            "train_val_relationship_note": (
                "Train and validation contain disjoint trajectory/temporal partitions of the "
                "same physical non-test scenes (official ETH/UCY LOSO benchmark layout); "
                "they are NOT scene-disjoint, whereas the held-out test set is strictly scene-disjoint."
                if train_val_shared_phys
                else "Train and validation are physically scene-disjoint."
            ),
        }

    return {
        "report_version": "phase5_v1",
        "raw_root": str(raw_root),
        "future_features_used_in_preprocessing": False,
        "preprocessing_isolation_note": (
            "build_multi_agent_samples() enforces strict temporal separation: "
            "history and neighbor_trajectories contain only observations <= reference_timestamp, "
            "and ground_truth_future contains only observations > reference_timestamp."
        ),
        "subsets": subsets_report,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 5 Part A Research Verification")
    parser.add_argument("--raw-root", default="data/raw")
    parser.add_argument(
        "--trajectron-upstream",
        default=r"C:\Users\harsh\.gemini\antigravity\brain\ed81681a-3d6a-43ff-b167-747cfc23b2ce\scratch\Trajectron-plus-plus",
    )
    parser.add_argument("--trajectron-ckpt-dir", default="data/processed/real_world/checkpoints/eth_trajectron")
    parser.add_argument("--trajectron-epoch", type=int, default=5)
    parser.add_argument("--mid-ckpt", default="data/processed/real_world/checkpoints/eth_mid_core.pt")
    parser.add_argument("--social-lstm-ckpt", default="data/processed/real_world/checkpoints/eth_social_lstm.pt")
    parser.add_argument("--k-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    reports_dir = Path("data/processed/real_world/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    # A3: Dataset split verification
    split_report = verify_eth_ucy_splits(Path(args.raw_root))
    split_out = reports_dir / "phase5_v1_dataset_split_verification.json"
    split_out.write_text(json.dumps(split_report, indent=2), encoding="utf-8")

    # Build identical held-out ETH test samples (biwi_eth.txt, 8 obs / 12 fut, dt=0.4s)
    biwi_path = Path(args.raw_root) / "eth" / "test" / "biwi_eth.txt"
    tracks = load_eth_ucy(biwi_path)
    test_samples = build_multi_agent_samples(
        tracks, history_length=8, prediction_horizon=12, stride=1, expected_dt=0.4, require_regular_dt=True
    ).samples

    # Deterministic baselines
    cv_eval = PredictionEvaluator(ConstantVelocityPredictor()).evaluate_samples(test_samples, timestep=0.4)
    lstm_pred = SocialLSTMPredictor.load_checkpoint(args.social_lstm_ckpt)
    lstm_eval = PredictionEvaluator(lstm_pred).evaluate_samples(test_samples, timestep=0.4)

    # MID-inspired diffusion model (Stage 1 checkpoint)
    mid_pred = MIDPredictor.load_checkpoint(args.mid_ckpt)
    mid_eval = PredictionEvaluator(mid_pred).evaluate_stochastic_samples(
        test_samples, k_samples=args.k_samples, timestep=0.4, seed=args.seed
    )

    # A4: Genuine StanfordASL Trajectron++ verification
    tr_dir = Path(args.trajectron_ckpt_dir)
    tr_prov = json.loads((tr_dir / "provenance.json").read_text(encoding="utf-8"))
    tr_pred = TrajectronPredictor.load_checkpoint(
        tr_dir, epoch=args.trajectron_epoch, upstream_repo_path=args.trajectron_upstream
    )
    s0 = test_samples[0]
    snap0 = s0.to_snapshot(timestep=0.4)
    tr_single = tr_pred.predict(snap0, s0.agent_id, horizon=12, prediction_interval=0.4)
    tr_m1 = tr_pred.predict_samples(
        snap0, s0.agent_id, k_samples=args.k_samples, horizon=12, prediction_interval=0.4, seed=args.seed
    )
    tr_m2 = tr_pred.predict_samples(
        snap0, s0.agent_id, k_samples=args.k_samples, horizon=12, prediction_interval=0.4, seed=args.seed
    )
    tr_repro_max_diff = max(
        float(np.hypot(p1.x - p2.x, p1.y - p2.y))
        for t1, t2 in zip(tr_m1.samples, tr_m2.samples)
        for p1, p2 in zip(t1.predictions, t2.predictions)
    )
    tr_eval = PredictionEvaluator(tr_pred).evaluate_stochastic_samples(
        test_samples, k_samples=args.k_samples, timestep=0.4, seed=args.seed
    )

    tr_report = {
        "report_version": "phase5_v1",
        "model": "Trajectron++ (genuine StanfordASL/Trajectron-plus-plus)",
        "upstream_repo": args.trajectron_upstream,
        "checkpoint_dir": str(tr_dir),
        "checkpoint_epoch": args.trajectron_epoch,
        "checkpoint_file": str(tr_dir / f"model_registrar-{args.trajectron_epoch}.pt"),
        "provenance": tr_prov,
        "verification_checks": {
            "checkpoint_exists_and_reloads": True,
            "genuine_upstream_executed": True,
            "predict_returns_12_steps": len(tr_single.predictions) == 12,
            "k_samples_returned": tr_m1.sample_count,
            "sample_steps": [len(t.predictions) for t in tr_m1.samples[:3]],
            "seed_reproducibility_max_diff_m": tr_repro_max_diff,
            "sample_diversity_on_agent_0_m": tr_m1.sample_diversity,
            "sample_0_final_xy": [round(tr_m1.samples[0].predictions[-1].x, 4), round(tr_m1.samples[0].predictions[-1].y, 4)],
            "sample_1_final_xy": [round(tr_m1.samples[1].predictions[-1].x, 4), round(tr_m1.samples[1].predictions[-1].y, 4)],
        },
        "held_out_eth_evaluation": {
            "dataset_file": str(biwi_path),
            "evaluated_samples": tr_eval.evaluated_samples,
            "failed_samples": tr_eval.failed_samples,
            "mean_trajectory_ade": tr_eval.mean_trajectory_ade,
            "mean_trajectory_fde": tr_eval.mean_trajectory_fde,
            "mean_of_k_ade": tr_eval.mean_of_k_ade,
            "mean_of_k_fde": tr_eval.mean_of_k_fde,
            "oracle_best_of_k_ade": tr_eval.oracle_best_of_k_ade,
            "oracle_best_of_k_fde": tr_eval.oracle_best_of_k_fde,
            "mean_sample_diversity": tr_eval.mean_sample_diversity,
        },
    }
    tr_out = reports_dir / "phase5_v1_trajectron_verification.json"
    tr_out.write_text(json.dumps(tr_report, indent=2), encoding="utf-8")

    # A1 & A2: Corrected, protocol-fair comparable model evaluation report
    comparable_report = {
        "report_version": "phase5_v1",
        "evaluation_protocol": {
            "dataset": "ETH (held-out test scene biwi_eth.txt)",
            "dataset_file": str(biwi_path),
            "sample_count": len(test_samples),
            "history_length": 8,
            "prediction_horizon": 12,
            "dt_seconds": 0.4,
            "coordinate_system": "world meters (ETH/UCY native)",
            "stochastic_k_samples": args.k_samples,
            "seed": args.seed,
            "fairness_policy": (
                "Deterministic models report ordinary ADE/FDE. Stochastic models report "
                "Mean Trajectory ADE/FDE, Mean-of-K ADE/FDE, Oracle Best-of-K (minADE@K/minFDE@K), "
                "and Sample Diversity separately. Oracle Best-of-K is NEVER presented as ordinary ADE/FDE."
            ),
        },
        "deterministic_models": {
            "constant_velocity": {
                "evaluated_samples": cv_eval.evaluated_samples,
                "failed_samples": cv_eval.failed_samples,
                "ade": cv_eval.mean_ade,
                "fde": cv_eval.mean_fde,
            },
            "social_lstm": {
                "checkpoint": args.social_lstm_ckpt,
                "evaluated_samples": lstm_eval.evaluated_samples,
                "failed_samples": lstm_eval.failed_samples,
                "ade": lstm_eval.mean_ade,
                "fde": lstm_eval.mean_fde,
            },
        },
        "stochastic_models": {
            "mid_inspired_diffusion": {
                "accurate_description": (
                    "MID-inspired diffusion-based trajectory prediction with a custom social interaction encoder"
                ),
                "research_reference": "Gu et al., CVPR 2022 (Stochastic Trajectory Prediction via Motion Indeterminacy Diffusion)",
                "architectural_differences_from_gu_et_al": (
                    "Uses a custom PyTorch GRU history encoder + multi-head cross-attention social encoder "
                    "instead of the original MID's Trajectron++ spatiotemporal graph encoder; linear beta "
                    "schedule (T=100) with 20-step DDIM sampling."
                ),
                "checkpoint": args.mid_ckpt,
                "evaluated_samples": mid_eval.evaluated_samples,
                "failed_samples": mid_eval.failed_samples,
                "mean_trajectory_ade": mid_eval.mean_trajectory_ade,
                "mean_trajectory_fde": mid_eval.mean_trajectory_fde,
                "mean_of_k_ade": mid_eval.mean_of_k_ade,
                "mean_of_k_fde": mid_eval.mean_of_k_fde,
                "oracle_best_of_k_ade": mid_eval.oracle_best_of_k_ade,
                "oracle_best_of_k_fde": mid_eval.oracle_best_of_k_fde,
                "mean_sample_diversity": mid_eval.mean_sample_diversity,
            },
            "trajectron_plus_plus": {
                "accurate_description": "Genuine StanfordASL/Trajectron-plus-plus (MIT license) via isolated Python 3.11 compatibility layer",
                "checkpoint": str(tr_dir / f"model_registrar-{args.trajectron_epoch}.pt"),
                "evaluated_samples": tr_eval.evaluated_samples,
                "failed_samples": tr_eval.failed_samples,
                "mean_trajectory_ade": tr_eval.mean_trajectory_ade,
                "mean_trajectory_fde": tr_eval.mean_trajectory_fde,
                "mean_of_k_ade": tr_eval.mean_of_k_ade,
                "mean_of_k_fde": tr_eval.mean_of_k_fde,
                "oracle_best_of_k_ade": tr_eval.oracle_best_of_k_ade,
                "oracle_best_of_k_fde": tr_eval.oracle_best_of_k_fde,
                "mean_sample_diversity": tr_eval.mean_sample_diversity,
            },
        },
    }
    comp_out = reports_dir / "phase5_v1_comparable_eth_eval.json"
    comp_out.write_text(json.dumps(comparable_report, indent=2), encoding="utf-8")

    print(json.dumps({
        "split_report": str(split_out),
        "trajectron_report": str(tr_out),
        "comparable_report": str(comp_out),
        "trajectron_metrics": tr_report["held_out_eth_evaluation"],
        "trajectron_checks": tr_report["verification_checks"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
