"""Phase 1 (Module B V3): Multi-Subset ETH/UCY Validation across ETH, HOTEL, UNIV, ZARA1, ZARA2.

Reuses existing predictors and evaluation contracts without duplicating model code:
  - ConstantVelocityPredictor
  - SocialLSTMPredictor
  - MIDPredictor (MID-inspired diffusion with custom GRU + multi-head social attention)
  - TrajectronPredictor (genuine StanfordASL Trajectron++, external upstream repo)

Never overwrites existing ETH checkpoints or module_b_v2 reports.
Saves new per-subset checkpoints under ``data/processed/real_world/checkpoints/``
and reports under ``data/processed/real_world/reports/module_b_v3/``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from genevac.prediction import (
    ConstantVelocityPredictor,
    MIDCoreConfig,
    MIDPredictor,
    PredictionEvaluator,
    SocialLSTMConfig,
    SocialLSTMPredictor,
    build_multi_agent_samples,
    load_eth_ucy,
)
from genevac.prediction.trajectron_adapter import (
    TrajectronPredictor,
    load_upstream_trajectron_modules,
    STANDARD_PEDESTRIAN_STANDARDIZATION,
)


V3_DIR = Path("data/processed/real_world/reports/module_b_v3")
SUBSET_REPORTS_DIR = V3_DIR / "subsets"
CKPT_DIR = Path("data/processed/real_world/checkpoints")
DEFAULT_TRAJECTRON_UPSTREAM = (
    r"C:\Users\harsh\.gemini\antigravity\brain\ed81681a-3d6a-43ff-b167-747cfc23b2ce\scratch\Trajectron-plus-plus"
)


def _load_split(raw_subset_dir: Path, train_stride: int, test_stride: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {"scenes": {}, "samples": {}}
    for part, st in (("train", train_stride), ("val", train_stride), ("test", test_stride)):
        pdir = raw_subset_dir / part
        scenes = []
        samples = []
        for txt in sorted(pdir.glob("*.txt")):
            scenes.append(txt.stem)
            tracks = load_eth_ucy(txt)
            built = build_multi_agent_samples(
                tracks,
                history_length=8,
                prediction_horizon=12,
                stride=st,
                expected_dt=0.4,
                require_regular_dt=True,
            )
            samples.extend(built.samples)
        out["scenes"][part] = scenes
        out["samples"][part] = samples
    return out


def _eval_cv(test_samples: List[Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    ev = PredictionEvaluator(ConstantVelocityPredictor()).evaluate_samples(test_samples, timestep=0.4)
    return {
        "protocol": "deterministic",
        "evaluated_samples": ev.evaluated_samples,
        "failed_samples": ev.failed_samples,
        "ade": ev.mean_ade,
        "fde": ev.mean_fde,
        "eval_runtime_s": round(time.perf_counter() - t0, 2),
    }


def _train_eval_social_lstm(
    subset: str,
    split: Dict[str, Any],
    epochs: int,
    batch_size: int,
    seed: int,
) -> Dict[str, Any]:
    ckpt_path = CKPT_DIR / f"{subset}_social_lstm.pt"
    t0 = time.perf_counter()
    cfg = SocialLSTMConfig(history_length=8, prediction_horizon=12, prediction_interval=0.4, device="cpu")
    pred = SocialLSTMPredictor(config=cfg, seed=seed)
    fit_info = pred.fit(
        split["samples"]["train"],
        validation_samples=split["samples"]["val"],
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        dataset_info={"dataset": subset.upper(), "raw_subset_dir": f"data/raw/{subset}"},
    )
    pred.save_checkpoint(ckpt_path)
    train_s = time.perf_counter() - t0

    # Reload checkpoint & verify determinism
    reloaded = SocialLSTMPredictor.load_checkpoint(ckpt_path)
    s0 = split["samples"]["test"][0]
    snap0 = s0.to_snapshot(timestep=0.4)
    p1 = reloaded.predict(snap0, s0.agent_id, horizon=12, prediction_interval=0.4)
    p2 = reloaded.predict(snap0, s0.agent_id, horizon=12, prediction_interval=0.4)
    repro_diff = max(float(np.hypot(a.x - b.x, a.y - b.y)) for a, b in zip(p1.predictions, p2.predictions))

    t1 = time.perf_counter()
    ev = PredictionEvaluator(reloaded).evaluate_samples(split["samples"]["test"], timestep=0.4)
    eval_s = time.perf_counter() - t1
    return {
        "protocol": "deterministic",
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_reloaded": True,
        "reproducibility_max_diff_m": repro_diff,
        "train_loss_history": fit_info.get("train_loss_history", []),
        "val_loss_history": fit_info.get("val_loss_history", []),
        "evaluated_samples": ev.evaluated_samples,
        "failed_samples": ev.failed_samples,
        "ade": ev.mean_ade,
        "fde": ev.mean_fde,
        "train_runtime_s": round(train_s, 2),
        "eval_runtime_s": round(eval_s, 2),
    }


def _train_eval_mid(
    subset: str,
    split: Dict[str, Any],
    epochs: int,
    batch_size: int,
    k_samples: int,
    seed: int,
) -> Dict[str, Any]:
    ckpt_path = CKPT_DIR / f"{subset}_mid_core.pt"
    t0 = time.perf_counter()
    cfg = MIDCoreConfig(
        history_length=8,
        prediction_horizon=12,
        prediction_interval=0.4,
        train_diffusion_steps=100,
        sampling_steps=20,
        use_ddim=True,
        ddim_eta=0.5,
        k_samples=k_samples,
        device="cpu",
    )
    pred = MIDPredictor(config=cfg, seed=seed)
    fit_info = pred.fit(
        split["samples"]["train"],
        validation_samples=split["samples"]["val"],
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        dataset_info={"dataset": subset.upper(), "raw_subset_dir": f"data/raw/{subset}"},
        split_manifest={
            "split_strategy": "leave_one_scene_out",
            "train_scenes": split["scenes"]["train"],
            "val_scenes": split["scenes"]["val"],
            "test_scenes": split["scenes"]["test"],
        },
    )
    pred.save_checkpoint(ckpt_path)
    train_s = time.perf_counter() - t0

    reloaded = MIDPredictor.load_checkpoint(ckpt_path)
    s0 = split["samples"]["test"][0]
    snap0 = s0.to_snapshot(timestep=0.4)
    m1 = reloaded.predict_samples(snap0, s0.agent_id, k_samples=k_samples, horizon=12, prediction_interval=0.4, seed=seed)
    m2 = reloaded.predict_samples(snap0, s0.agent_id, k_samples=k_samples, horizon=12, prediction_interval=0.4, seed=seed)
    repro_diff = max(
        float(np.hypot(a.x - b.x, a.y - b.y))
        for ta, tb in zip(m1.samples, m2.samples)
        for a, b in zip(ta.predictions, tb.predictions)
    )

    t1 = time.perf_counter()
    ev = PredictionEvaluator(reloaded).evaluate_stochastic_samples(
        split["samples"]["test"], k_samples=k_samples, timestep=0.4, seed=seed
    )
    eval_s = time.perf_counter() - t1
    return {
        "protocol": "stochastic",
        "accurate_description": "MID-inspired diffusion-based trajectory prediction with a custom GRU history encoder and multi-head social attention encoder",
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "k_samples": k_samples,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_reloaded": True,
        "reproducibility_max_diff_m": repro_diff,
        "train_loss_history": fit_info.get("train_loss_history", []),
        "val_loss_history": fit_info.get("val_loss_history", []),
        "evaluated_samples": ev.evaluated_samples,
        "failed_samples": ev.failed_samples,
        "mean_trajectory_ade": ev.mean_trajectory_ade,
        "mean_trajectory_fde": ev.mean_trajectory_fde,
        "mean_of_k_ade": ev.mean_of_k_ade,
        "mean_of_k_fde": ev.mean_of_k_fde,
        "oracle_best_of_k_ade": ev.oracle_best_of_k_ade,
        "oracle_best_of_k_fde": ev.oracle_best_of_k_fde,
        "mean_sample_diversity": ev.mean_sample_diversity,
        "train_runtime_s": round(train_s, 2),
        "eval_runtime_s": round(eval_s, 2),
    }


def _train_eval_trajectron(
    subset: str,
    split: Dict[str, Any],
    upstream_repo: str,
    epochs: int,
    batch_size: int,
    k_samples: int,
    seed: int,
) -> Dict[str, Any]:
    """Train genuine upstream StanfordASL Trajectron++ via scripts/train_trajectron_real_world.py helper."""
    import torch
    from genevac.prediction.trajectron_adapter import build_upstream_environment_from_tracks

    ckpt_dir = CKPT_DIR / f"{subset}_trajectron"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = Path("data/raw") / subset

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)

    mods = load_upstream_trajectron_modules(upstream_repo)
    hp_path = mods.repo_root / "experiments" / "pedestrians" / "models" / "eth_vel" / "config.json"
    hp = json.loads(hp_path.read_text(encoding="utf-8"))
    hp["batch_size"] = batch_size
    hp["learning_rate"] = 1e-3
    (ckpt_dir / "config.json").write_text(json.dumps(hp, indent=2), encoding="utf-8")

    train_tracks = {txt.stem: load_eth_ucy(txt) for txt in sorted((raw_dir / "train").glob("*.txt"))}
    val_tracks = {txt.stem: load_eth_ucy(txt) for txt in sorted((raw_dir / "val").glob("*.txt"))}
    train_env = build_upstream_environment_from_tracks(train_tracks, mods, hp, dt=0.4)
    val_env = build_upstream_environment_from_tracks(val_tracks, mods, hp, dt=0.4)

    registrar = mods.ModelRegistrar(str(ckpt_dir), "cpu")
    model = mods.Trajectron(registrar, hp, None, "cpu")
    model.set_environment(train_env)
    model.set_annealing_params()

    optimizer = torch.optim.Adam(
        [{"params": registrar.get_all_but_name_match("map_encoder").parameters(), "lr": 1e-3}]
    )
    train_ds = mods.EnvironmentDataset(
        train_env,
        hp["state"],
        hp["pred_state"],
        scene_freq_mult=hp["scene_freq_mult_train"],
        node_freq_mult=hp["node_freq_mult_train"],
        hyperparams=hp,
        min_history_timesteps=hp["minimum_history_length"],
        min_future_timesteps=hp["prediction_horizon"],
        return_robot=False,
    )
    val_ds = mods.EnvironmentDataset(
        val_env,
        hp["state"],
        hp["pred_state"],
        scene_freq_mult=hp["scene_freq_mult_eval"],
        node_freq_mult=hp["node_freq_mult_eval"],
        hyperparams=hp,
        min_history_timesteps=hp["minimum_history_length"],
        min_future_timesteps=hp["prediction_horizon"],
        return_robot=False,
    )
    train_loader = torch.utils.data.DataLoader(
        train_ds.node_type_datasets[0], collate_fn=mods.collate, pin_memory=False, batch_size=batch_size, shuffle=True, num_workers=0
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds.node_type_datasets[0], collate_fn=mods.collate, pin_memory=False, batch_size=batch_size, shuffle=False, num_workers=0
    )

    train_losses: List[float] = []
    val_losses: List[float] = []
    for epoch in range(1, epochs + 1):
        model.set_curr_iter(epoch)
        model.step_annealers()
        ep_t: List[float] = []
        for batch in train_loader:
            optimizer.zero_grad()
            loss = model.train_loss(batch, train_env.NodeType.PEDESTRIAN)
            loss.backward()
            torch.nn.utils.clip_grad_value_(registrar.parameters(), 1.0)
            optimizer.step()
            ep_t.append(float(loss.item()))
        train_losses.append(float(np.mean(ep_t)) if ep_t else float("nan"))

        with torch.no_grad():
            ep_v: List[float] = []
            for batch in val_loader:
                vloss = model.eval_loss(batch, val_env.NodeType.PEDESTRIAN)
                ep_v.append(float(vloss.item()))
            val_losses.append(float(np.mean(ep_v)) if ep_v else float("nan"))

    registrar.save_models(epochs)
    prov = {
        "dataset": subset.upper(),
        "split_strategy": "leave_one_scene_out",
        "train_scenes": sorted(train_tracks.keys()),
        "val_scenes": sorted(val_tracks.keys()),
        "test_scenes": split["scenes"]["test"],
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "train_loss_history": train_losses,
        "val_loss_history": val_losses,
        "shims_applied": list(mods.shims_applied),
    }
    (ckpt_dir / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    train_s = time.perf_counter() - t0

    # Reload genuine checkpoint & verify reproducibility
    reloaded = TrajectronPredictor.load_checkpoint(ckpt_dir, epoch=epochs, upstream_repo_path=upstream_repo)
    s0 = split["samples"]["test"][0]
    snap0 = s0.to_snapshot(timestep=0.4)
    m1 = reloaded.predict_samples(snap0, s0.agent_id, k_samples=k_samples, horizon=12, prediction_interval=0.4, seed=seed)
    m2 = reloaded.predict_samples(snap0, s0.agent_id, k_samples=k_samples, horizon=12, prediction_interval=0.4, seed=seed)
    repro_diff = max(
        float(np.hypot(a.x - b.x, a.y - b.y))
        for ta, tb in zip(m1.samples, m2.samples)
        for a, b in zip(ta.predictions, tb.predictions)
    )

    t1 = time.perf_counter()
    ev = PredictionEvaluator(reloaded).evaluate_stochastic_samples(
        split["samples"]["test"], k_samples=k_samples, timestep=0.4, seed=seed
    )
    eval_s = time.perf_counter() - t1
    return {
        "protocol": "stochastic",
        "model": "Trajectron++ (genuine StanfordASL/Trajectron-plus-plus)",
        "upstream_git_revision": "1031c7bd1a444273af378c1ec1dcca907ba59830",
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "k_samples": k_samples,
        "checkpoint_dir": str(ckpt_dir),
        "checkpoint_epoch": epochs,
        "checkpoint_reloaded": True,
        "reproducibility_max_diff_m": repro_diff,
        "train_loss_history": train_losses,
        "val_loss_history": val_losses,
        "evaluated_samples": ev.evaluated_samples,
        "failed_samples": ev.failed_samples,
        "mean_trajectory_ade": ev.mean_trajectory_ade,
        "mean_trajectory_fde": ev.mean_trajectory_fde,
        "mean_of_k_ade": ev.mean_of_k_ade,
        "mean_of_k_fde": ev.mean_of_k_fde,
        "oracle_best_of_k_ade": ev.oracle_best_of_k_ade,
        "oracle_best_of_k_fde": ev.oracle_best_of_k_fde,
        "mean_sample_diversity": ev.mean_sample_diversity,
        "train_runtime_s": round(train_s, 2),
        "eval_runtime_s": round(eval_s, 2),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 1 (V3): Multi-Subset ETH/UCY Validation")
    parser.add_argument("--subsets", default="hotel,univ,zara1,zara2", help="Comma-separated subsets to run.")
    parser.add_argument("--models", default="cv,social_lstm,mid", help="Comma-separated models: cv,social_lstm,mid,trajectron")
    parser.add_argument("--train-stride", type=int, default=4)
    parser.add_argument("--test-stride", type=int, default=20, help="Non-overlapping 20-step held-out test window stride (8 obs + 12 fut = 20).")
    parser.add_argument("--lstm-epochs", type=int, default=5)
    parser.add_argument("--mid-epochs", type=int, default=3)
    parser.add_argument("--trajectron-epochs", type=int, default=2)
    parser.add_argument("--k-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trajectron-upstream", default=DEFAULT_TRAJECTRON_UPSTREAM)
    args = parser.parse_args(argv)

    SUBSET_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    subsets = [s.strip().lower() for s in args.subsets.split(",") if s.strip()]
    models = [m.strip().lower() for m in args.models.split(",") if m.strip()]

    for subset in subsets:
        raw_dir = Path("data/raw") / subset
        split = _load_split(raw_dir, train_stride=args.train_stride, test_stride=args.test_stride)

        sub_file = SUBSET_REPORTS_DIR / f"{subset}_results.json"
        if sub_file.is_file():
            sub_data = json.loads(sub_file.read_text(encoding="utf-8"))
        else:
            sub_data = {
                "subset": subset.upper(),
                "raw_subset_dir": str(raw_dir),
                "protocol": {
                    "history_length": 8,
                    "prediction_horizon": 12,
                    "dt_seconds": 0.4,
                    "train_val_stride": args.train_stride,
                    "test_stride": args.test_stride,
                    "test_window_semantics": "strictly non-overlapping 20-step windows (8 obs + 12 fut)",
                    "seed": args.seed,
                },
                "scenes": split["scenes"],
                "sample_counts": {k: len(v) for k, v in split["samples"].items()},
                "models": {},
            }

        if "cv" in models:
            print(f"[{subset.upper()}] Evaluating ConstantVelocity ({len(split['samples']['test'])} samples)...", flush=True)
            sub_data["models"]["constant_velocity"] = _eval_cv(split["samples"]["test"])
            sub_file.write_text(json.dumps(sub_data, indent=2), encoding="utf-8")

        if "social_lstm" in models:
            print(f"[{subset.upper()}] Training & evaluating Social-LSTM ({args.lstm_epochs} epochs)...", flush=True)
            sub_data["models"]["social_lstm"] = _train_eval_social_lstm(
                subset, split, epochs=args.lstm_epochs, batch_size=64, seed=args.seed
            )
            sub_file.write_text(json.dumps(sub_data, indent=2), encoding="utf-8")

        if "mid" in models:
            print(f"[{subset.upper()}] Training & evaluating MID-inspired diffusion ({args.mid_epochs} epochs, K={args.k_samples})...", flush=True)
            sub_data["models"]["mid_inspired_diffusion"] = _train_eval_mid(
                subset, split, epochs=args.mid_epochs, batch_size=64, k_samples=args.k_samples, seed=args.seed
            )
            sub_file.write_text(json.dumps(sub_data, indent=2), encoding="utf-8")

        if "trajectron" in models:
            print(f"[{subset.upper()}] Training & evaluating genuine Trajectron++ ({args.trajectron_epochs} epochs, K={args.k_samples})...", flush=True)
            sub_data["models"]["trajectron_plus_plus"] = _train_eval_trajectron(
                subset,
                split,
                upstream_repo=args.trajectron_upstream,
                epochs=args.trajectron_epochs,
                batch_size=256,
                k_samples=args.k_samples,
                seed=args.seed,
            )
            sub_file.write_text(json.dumps(sub_data, indent=2), encoding="utf-8")

        print(f"[{subset.upper()}] Saved {sub_file}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
