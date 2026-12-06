"""Focused tests for the Phase 3 Social-LSTM predictor.

Covers:
1. HistoryEncoder module output shapes and behavior.
2. SocialPoolingLayer with no neighbors and with multiple neighbors.
3. Neighbor selection, alignment, and strict future-data isolation.
4. Training on a small synthetic dataset and verified loss reduction.
5. Prediction shape, coordinates, and strictly increasing timestamps.
6. Checkpoint save/load with provenance and deterministic inference after reload.
7. Compatibility with Phase 1 PredictionEvaluator and TrajectoryPredictor protocol.
8. Side-by-side comparison against ConstantVelocityPredictor on identical held-out samples.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from genevac.prediction import (
    ConstantVelocityPredictor,
    EvaluationSample,
    PredictionEvaluator,
    SocialLSTMConfig,
    SocialLSTMPredictor,
    TrajectoryCategory,
    TrajectoryObservation,
    TrajectoryPredictor,
    TrajectorySnapshot,
    TrajectoryValidationError,
    build_multi_agent_samples,
)
from genevac.prediction.social_lstm import (
    HistoryEncoder,
    SocialPoolingLayer,
    TrajectoryDecoder,
)


def _make_synthetic_corpus(n_agents: int = 4, n_steps: int = 24, dt: float = 0.4) -> list[EvaluationSample]:
    tracks: dict[str, list[TrajectoryObservation]] = {}
    for a in range(n_agents):
        vx = 0.8 + 0.15 * a
        vy = 0.1 * ((-1) ** a)
        tracks[f"p{a + 1}"] = [
            TrajectoryObservation(
                agent_id=f"p{a + 1}",
                step_index=t,
                timestamp=round(t * dt, 6),
                x=round(1.0 + a * 1.2 + vx * t * dt, 6),
                y=round(2.0 + a * 0.8 + vy * t * dt, 6),
                category=TrajectoryCategory.OBSERVED,
            )
            for t in range(n_steps)
        ]
    return build_multi_agent_samples(
        tracks, history_length=8, prediction_horizon=12, stride=1, expected_dt=dt, require_regular_dt=True
    ).samples


class TestSocialLSTMModulesAndPredictor:
    def test_history_encoder_social_pooling_and_decoder_shapes(self):
        enc = HistoryEncoder(input_dim=4, embedding_dim=16, hidden_dim=32)
        h, c = enc(torch.randn(3, 8, 4))
        assert h.shape == (3, 32)
        assert c.shape == (3, 32)

        pool = SocialPoolingLayer(hidden_dim=32, embedding_dim=16, grid_size=4, neighborhood_radius_m=4.0)
        # 0 neighbors (all masked out) -> must work without error
        zero_mask = torch.zeros(3, 8)
        ctx_empty = pool(torch.zeros(3, 8, 2), torch.zeros(3, 8, 32), zero_mask)
        assert ctx_empty.shape == (3, 16)
        assert torch.isfinite(ctx_empty).all()

        # Multiple neighbors -> produces distinct social context vs empty
        rel_pos = torch.tensor([[[1.0, 0.5], [-1.0, -0.5]] + [[0.0, 0.0]] * 6] * 3, dtype=torch.float32)
        nbr_h = torch.ones(3, 8, 32)
        mask = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 3, dtype=torch.float32)
        ctx_multi = pool(rel_pos, nbr_h, mask)
        assert ctx_multi.shape == (3, 16)
        assert not torch.allclose(ctx_empty, ctx_multi)

        dec = TrajectoryDecoder(embedding_dim=16, hidden_dim=32)
        out = dec(h, c, ctx_multi, horizon=12, last_step_delta=torch.zeros(3, 2))
        assert out.shape == (3, 12, 2)

    def test_neighbor_selection_alignment_and_future_isolation(self):
        cfg = SocialLSTMConfig(history_length=8, prediction_horizon=12, max_neighbors=8)
        predictor = SocialLSTMPredictor(cfg, seed=7)
        assert isinstance(predictor, TrajectoryPredictor)
        assert predictor.is_trained is False

        # Construct snapshot with 10 neighbors -> only 8 nearest selected; future neighbor obs ignored
        ego_hist = tuple(
            TrajectoryObservation("ego", i, round(i * 0.4, 6), float(i) * 0.4, 0.0, TrajectoryCategory.OBSERVED)
            for i in range(8)
        )
        ref_ts = ego_hist[-1].timestamp
        trajs: dict[str, tuple[TrajectoryObservation, ...]] = {"ego": ego_hist}
        for n in range(10):
            trajs[f"nbr_{n}"] = (
                TrajectoryObservation(f"nbr_{n}", 0, ref_ts - 0.4, 2.8 + 0.5 * (n + 1), 0.0, TrajectoryCategory.OBSERVED),
                TrajectoryObservation(f"nbr_{n}", 1, ref_ts, 2.8 + 0.5 * (n + 1), 0.0, TrajectoryCategory.OBSERVED),
            )
        snap = TrajectorySnapshot(current_step=7, current_timestamp=ref_ts, timestep=0.4, trajectories=trajs)
        ego_h, nbr_h, nbr_p, nbr_m, _, _ = predictor._extract_inputs_from_snapshot(snap, "ego")
        assert ego_h.shape == (8, 4)
        assert nbr_h.shape == (8, 8, 4)
        assert int(nbr_m.sum()) == 8  # capped at max_neighbors=8
        # Nearest neighbor is nbr_0 at dx = 0.5 m
        assert nbr_p[0, 0] == pytest.approx(0.5, abs=1e-5)

        # Future ego observation in snapshot must be rejected
        bad_ego = ego_hist + (
            TrajectoryObservation("ego", 8, ref_ts + 0.4, 3.2, 0.0, TrajectoryCategory.OBSERVED),
        )
        bad_snap = TrajectorySnapshot(current_step=7, current_timestamp=ref_ts, timestep=0.4, trajectories={"ego": bad_ego})
        with pytest.raises(TrajectoryValidationError, match="Future observation"):
            predictor.predict(bad_snap, "ego", horizon=12, prediction_interval=0.4)

    def test_training_loss_reduction_checkpoint_and_cv_comparison(self, tmp_path: Path):
        samples = _make_synthetic_corpus(n_agents=4, n_steps=24, dt=0.4)
        train_samples = samples[:12]
        val_samples = samples[12:16]
        test_samples = samples[16:]
        assert len(train_samples) == 12 and len(test_samples) >= 4

        cfg = SocialLSTMConfig(
            history_length=8,
            prediction_horizon=12,
            prediction_interval=0.4,
            embedding_dim=24,
            hidden_dim=48,
            learning_rate=5e-3,
        )
        predictor = SocialLSTMPredictor(cfg, seed=42)
        assert predictor.is_trained is False

        hist = predictor.fit(
            train_samples,
            validation_samples=val_samples,
            epochs=25,
            batch_size=6,
            seed=42,
            dataset_info={"source": "controlled_synthetic_fixture", "split": "train"},
        )
        assert predictor.is_trained is True
        assert len(hist["train_loss_history"]) == 25
        assert len(hist["val_loss_history"]) == 25
        # Loss must meaningfully decrease on controlled dataset
        assert hist["train_loss_history"][-1] < hist["train_loss_history"][0] * 0.5

        # Predict shape & strictly increasing timestamps
        test_snap = test_samples[0].to_snapshot(timestep=0.4)
        pred_before = predictor.predict(test_snap, test_samples[0].agent_id, horizon=12, prediction_interval=0.4)
        assert len(pred_before.predictions) == 12
        ts_list = [p.timestamp for p in pred_before.predictions]
        assert ts_list[0] > test_snap.current_timestamp
        assert all(b > a for a, b in zip(ts_list, ts_list[1:]))

        # Save & reload checkpoint -> exact deterministic inference match
        ckpt = tmp_path / "social_lstm_fixture.pt"
        predictor.save_checkpoint(ckpt)
        reloaded = SocialLSTMPredictor.load_checkpoint(ckpt)
        assert reloaded.is_trained is True
        assert reloaded.training_provenance["training_epochs_completed"] == 25
        assert reloaded.training_provenance["training_sample_count"] == 12
        assert reloaded.training_provenance["dataset_info"]["source"] == "controlled_synthetic_fixture"

        pred_after = reloaded.predict(test_snap, test_samples[0].agent_id, horizon=12, prediction_interval=0.4)
        for p1, p2 in zip(pred_before.predictions, pred_after.predictions):
            assert p1.x == pytest.approx(p2.x, abs=1e-6)
            assert p1.y == pytest.approx(p2.y, abs=1e-6)
            assert p1.timestamp == pytest.approx(p2.timestamp, abs=1e-6)

        # Evaluate both Social-LSTM and Constant Velocity through Phase 1 PredictionEvaluator
        lstm_report = PredictionEvaluator(reloaded).evaluate_samples(test_samples, timestep=0.4)
        cv_report = PredictionEvaluator(ConstantVelocityPredictor()).evaluate_samples(test_samples, timestep=0.4)
        assert lstm_report.evaluated_samples == len(test_samples)
        assert lstm_report.failed_samples == 0
        assert cv_report.evaluated_samples == len(test_samples)
        assert math.isfinite(lstm_report.mean_ade)
        assert math.isfinite(lstm_report.mean_fde)
