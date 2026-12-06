"""Train and evaluate genuine upstream StanfordASL/Trajectron-plus-plus on ETH/UCY.

Uses ONLY genuine ETH/UCY data under ``data/raw/<subset>/{train,val,test}/``
(never synthetic data and never test scenes during training). Saves a genuine
upstream ``ModelRegistrar`` checkpoint, reloads it via ``TrajectronPredictor``,
and compares Trajectron++ (K=20) against Constant Velocity and Social-LSTM on
the exact same held-out test samples through ``PredictionEvaluator``.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from genevac.prediction.baseline import ConstantVelocityPredictor
from genevac.prediction.dataset_adapter import build_multi_agent_samples
from genevac.prediction.dataset_pipeline import load_eth_ucy
from genevac.prediction.evaluation import EvaluationSample, PredictionEvaluator
from genevac.prediction.social_lstm import SocialLSTMPredictor
from genevac.prediction.trajectron_adapter import (
    TrajectronPredictor,
    build_upstream_environment_from_tracks,
)
from genevac.prediction.trajectron_compat import load_upstream_trajectron_modules


def _load_tracks_dir(split_dir: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for txt in sorted(p for p in split_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"):
        out[txt.stem] = load_eth_ucy(txt)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-repo", required=True, help="Path to local StanfordASL/Trajectron-plus-plus checkout")
    parser.add_argument("--dataset", default="ETH", choices=("ETH", "HOTEL", "UNIV", "ZARA1", "ZARA2"))
    parser.add_argument("--raw-subset-dir", default="data/raw/eth")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--k-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", default="data/processed/real_world/checkpoints/eth_trajectron")
    parser.add_argument("--social-lstm-ckpt", default="data/processed/real_world/checkpoints/eth_social_lstm.pt")
    parser.add_argument("--report-out", default="data/processed/real_world/reports/eth_trajectron_vs_baselines.json")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    mods = load_upstream_trajectron_modules(args.upstream_repo)
    hp_path = mods.repo_root / "experiments" / "pedestrians" / "models" / "eth_vel" / "config.json"
    hyperparams = json.loads(hp_path.read_text(encoding="utf-8"))
    hyperparams["batch_size"] = args.batch_size
    hyperparams["learning_rate"] = args.lr

    subset_dir = Path(args.raw_subset_dir)
    train_tracks = _load_tracks_dir(subset_dir / "train")
    val_dir = subset_dir / "val" if (subset_dir / "val").is_dir() else subset_dir / "validation"
    val_tracks = _load_tracks_dir(val_dir)
    test_tracks = _load_tracks_dir(subset_dir / "test")

    train_env = build_upstream_environment_from_tracks(train_tracks, mods, hyperparams, dt=0.4)
    val_env = build_upstream_environment_from_tracks(val_tracks, mods, hyperparams, dt=0.4)

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "config.json").write_text(json.dumps(hyperparams, indent=2), encoding="utf-8")

    registrar = mods.ModelRegistrar(str(ckpt_dir), "cpu")
    trajectron = mods.Trajectron(registrar, hyperparams, None, "cpu")
    trajectron.set_environment(train_env)
    trajectron.set_annealing_params()

    train_ds = mods.EnvironmentDataset(
        train_env,
        hyperparams["state"],
        hyperparams["pred_state"],
        node_freq_mult=False,
        scene_freq_mult=False,
        hyperparams=hyperparams,
        min_history_timesteps=1,
        min_future_timesteps=hyperparams["prediction_horizon"],
        return_robot=False,
    )
    val_ds = mods.EnvironmentDataset(
        val_env,
        hyperparams["state"],
        hyperparams["pred_state"],
        node_freq_mult=False,
        scene_freq_mult=False,
        hyperparams=hyperparams,
        min_history_timesteps=1,
        min_future_timesteps=hyperparams["prediction_horizon"],
        return_robot=False,
    )

    train_loader = torch.utils.data.DataLoader(
        train_ds.node_type_datasets[0],
        collate_fn=mods.collate,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds.node_type_datasets[0],
        collate_fn=mods.collate,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    optimizer = torch.optim.Adam(
        [{"params": registrar.get_all_but_name_match("map_encoder").parameters(), "lr": args.lr}]
    )

    train_loss_history: List[float] = []
    val_loss_history: List[float] = []
    curr_iter = 0
    for epoch in range(1, args.epochs + 1):
        ep_losses: List[float] = []
        for batch in train_loader:
            curr_iter += 1
            trajectron.set_curr_iter(curr_iter)
            trajectron.step_annealers()
            optimizer.zero_grad()
            loss = trajectron.train_loss(batch, train_env.NodeType.PEDESTRIAN)
            loss.backward()
            torch.nn.utils.clip_grad_value_(registrar.parameters(), hyperparams.get("grad_clip", 1.0))
            optimizer.step()
            ep_losses.append(float(loss.item()))
        train_loss_history.append(float(np.mean(ep_losses)))

        v_losses: List[float] = []
        with torch.no_grad():
            for batch in val_loader:
                nll = trajectron.eval_loss(batch, val_env.NodeType.PEDESTRIAN)
                v_losses.append(float(np.mean(nll)))
        val_loss_history.append(float(np.mean(v_losses)) if v_losses else float("nan"))

    registrar.save_models(args.epochs)
    provenance = {
        "dataset": args.dataset,
        "split_strategy": "leave_one_scene_out",
        "train_scenes": sorted(train_tracks.keys()),
        "val_scenes": sorted(val_tracks.keys()),
        "test_scenes": sorted(test_tracks.keys()),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "train_loss_history": train_loss_history,
        "val_loss_history": val_loss_history,
        "shims_applied": list(mods.shims_applied),
    }
    (ckpt_dir / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    # Reload genuine checkpoint via TrajectronPredictor
    reloaded = TrajectronPredictor.load_checkpoint(
        ckpt_dir,
        epoch=args.epochs,
        upstream_repo_path=args.upstream_repo,
    )

    # Build held-out EvaluationSamples from genuine test scenes
    test_samples: List[EvaluationSample] = []
    for scene_name, tracks in test_tracks.items():
        q = build_multi_agent_samples(
            tracks, history_length=8, prediction_horizon=12, stride=1, expected_dt=0.4, require_regular_dt=True
        )
        test_samples.extend(q.samples)

    # Verify reproducibility on first held-out sample
    s0 = test_samples[0]
    snap0 = s0.to_snapshot(timestep=0.4)
    m1 = reloaded.predict_samples(snap0, s0.agent_id, k_samples=args.k_samples, horizon=12, prediction_interval=0.4, seed=args.seed)
    m2 = reloaded.predict_samples(snap0, s0.agent_id, k_samples=args.k_samples, horizon=12, prediction_interval=0.4, seed=args.seed)
    repro_max_diff = max(
        float(np.hypot(p1.x - p2.x, p1.y - p2.y))
        for tr1, tr2 in zip(m1.samples, m2.samples)
        for p1, p2 in zip(tr1.predictions, tr2.predictions)
    )

    # Evaluate Trajectron++ via generic Phase 1 stochastic evaluator
    tr_eval = PredictionEvaluator(reloaded).evaluate_stochastic_samples(
        test_samples, k_samples=args.k_samples, timestep=0.4, seed=args.seed
    )
    cv_eval = PredictionEvaluator(ConstantVelocityPredictor()).evaluate_samples(test_samples, timestep=0.4)

    lstm_metrics = None
    lstm_ckpt = Path(args.social_lstm_ckpt)
    if lstm_ckpt.is_file():
        lstm_pred = SocialLSTMPredictor.load_checkpoint(lstm_ckpt)
        lstm_eval = PredictionEvaluator(lstm_pred).evaluate_samples(test_samples, timestep=0.4)
        lstm_metrics = {
            "ade": lstm_eval.mean_ade,
            "fde": lstm_eval.mean_fde,
            "evaluated_samples": lstm_eval.evaluated_samples,
            "failed_samples": lstm_eval.failed_samples,
        }

    report = {
        "model": "Trajectron++ (StanfordASL/Trajectron-plus-plus)",
        "dataset": args.dataset,
        "split_strategy": "leave_one_scene_out",
        "seed": args.seed,
        "k_samples": args.k_samples,
        "checkpoint_dir": str(ckpt_dir),
        "checkpoint_epoch": args.epochs,
        "shims_applied": list(mods.shims_applied),
        "training": {
            "epochs": args.epochs,
            "train_loss_history": train_loss_history,
            "val_loss_history": val_loss_history,
        },
        "k_sample_evidence": {
            "agent_id": s0.agent_id,
            "sample_count": m1.sample_count,
            "sample_diversity_m": m1.sample_diversity,
            "seed_reproducibility_max_diff_m": repro_max_diff,
            "sample_0_final_xy": (round(m1.samples[0].predictions[-1].x, 4), round(m1.samples[0].predictions[-1].y, 4)),
            "sample_1_final_xy": (round(m1.samples[1].predictions[-1].x, 4), round(m1.samples[1].predictions[-1].y, 4)),
        },
        "test_comparison": {
            "trajectron_plus_plus": {
                "evaluated_samples": tr_eval.evaluated_samples,
                "failed_samples": tr_eval.failed_samples,
                "mean_of_k_ade": tr_eval.mean_of_k_ade,
                "mean_of_k_fde": tr_eval.mean_of_k_fde,
                "oracle_best_of_k_ade": tr_eval.oracle_best_of_k_ade,
                "oracle_best_of_k_fde": tr_eval.oracle_best_of_k_fde,
                "mean_trajectory_ade": tr_eval.mean_trajectory_ade,
                "mean_trajectory_fde": tr_eval.mean_trajectory_fde,
                "mean_sample_diversity": tr_eval.mean_sample_diversity,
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

    out_path = Path(args.report_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
