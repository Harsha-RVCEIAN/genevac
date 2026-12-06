"""Focused Phase 4 (Prompt 1) tests for genuine MID Core using real ETH/UCY data.

Uses small subsets of genuine ``data/raw/eth/test/biwi_eth.txt`` (no synthetic
training datasets) to verify:
1. SequentialHistoryEncoder & SocialAttentionEncoder shapes.
2. No-neighbor scenes (zero NaN, valid output).
3. Forward diffusion q_sample noise progression.
4. Reverse denoising (DDIM and DDPM).
5. Training loss and gradient flow across all modules.
6. Small real-data batch loading and future-data isolation.
7. Stochastic K=20 sample diversity and exact seed reproducibility.
8. Checkpoint save/load with all 10 required provenance fields.
9. PredictionEvaluator.evaluate_stochastic_samples() compatibility.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from genevac.prediction import (
    MIDCoreConfig,
    MIDPredictor,
    PredictionEvaluator,
    StochasticTrajectoryPredictor,
    TrajectoryCategory,
    TrajectoryObservation,
    TrajectoryPredictor,
    TrajectorySnapshot,
    TrajectoryValidationError,
    build_multi_agent_samples,
    load_eth_ucy,
)
from genevac.prediction.mid_core import (
    MotionIndeterminacyDiffusion,
    SequentialHistoryEncoder,
    SocialAttentionEncoder,
)


_ETH_RAW_FILE = Path("data/raw/eth/test/biwi_eth.txt")


def _load_small_real_eth_samples(limit: int = 12):
    if not _ETH_RAW_FILE.is_file():
        pytest.skip("Genuine ETH file data/raw/eth/test/biwi_eth.txt not available")
    tracks = load_eth_ucy(_ETH_RAW_FILE)
    quality = build_multi_agent_samples(
        tracks, history_length=8, prediction_horizon=12, stride=1, expected_dt=0.4, require_regular_dt=True
    )
    return quality.samples[:limit]


class TestMIDCoreRealWorld:
    def test_history_encoder_social_attention_and_no_neighbor_scenes(self):
        hist_enc = SequentialHistoryEncoder(input_dim=5, d_model=64)
        ego_emb = hist_enc(torch.randn(3, 8, 5))
        assert ego_emb.shape == (3, 64)

        soc_enc = SocialAttentionEncoder(d_model=64, num_heads=4)
        # 0 neighbors (all masked out) -> clean zero vector, no NaNs
        zero_out = soc_enc(ego_emb, torch.zeros(3, 8, 64), torch.zeros(3, 8, 4), torch.zeros(3, 8))
        assert zero_out.shape == (3, 64)
        assert torch.all(zero_out == 0.0)

        # With valid neighbors -> non-zero finite social context
        mask = torch.zeros(3, 8)
        mask[:, :2] = 1.0
        soc_out = soc_enc(ego_emb, torch.randn(3, 8, 64), torch.randn(3, 8, 4), mask)
        assert soc_out.shape == (3, 64)
        assert torch.isfinite(soc_out).all()
        assert not torch.allclose(soc_out, zero_out)

    def test_forward_diffusion_and_reverse_ddim_ddpm_and_gradients(self):
        cfg = MIDCoreConfig(d_model=32, social_heads=4, denoiser_heads=4, denoiser_layers=2, train_diffusion_steps=100, sampling_steps=10)
        mid = MotionIndeterminacyDiffusion(cfg)

        x0 = torch.zeros(4, 12, 2)
        t_early = torch.full((4,), 5, dtype=torch.long)
        t_late = torch.full((4,), 95, dtype=torch.long)
        noise = torch.ones_like(x0)
        x_early, _ = mid.q_sample(x0, t_early, noise=noise)
        x_late, _ = mid.q_sample(x0, t_late, noise=noise)
        # Noise magnitude must grow with diffusion step t
        assert x_late.abs().mean().item() > x_early.abs().mean().item()

        # Training loss + gradient flow
        ego_h = torch.randn(4, 8, 5)
        nbr_h = torch.randn(4, 8, 8, 5)
        nbr_r = torch.randn(4, 8, 4)
        nbr_m = torch.ones(4, 8)
        loss = mid.training_loss(torch.randn(4, 12, 2), ego_h, nbr_h, nbr_r, nbr_m)
        assert math.isfinite(float(loss.item()))
        loss.backward()
        grad_norms = [p.grad.abs().sum().item() for p in mid.parameters() if p.requires_grad and p.grad is not None]
        assert len(grad_norms) > 0 and sum(grad_norms) > 0.0

        # Both DDIM (10 steps) and full DDPM (100 steps) reverse sampling
        gen = torch.Generator().manual_seed(42)
        s_ddim = mid.sample(ego_h[:1], nbr_h[:1], nbr_r[:1], nbr_m[:1], k_samples=4, sampling_steps=10, use_ddim=True, generator=gen)
        assert s_ddim.shape == (1, 4, 12, 2)
        assert torch.isfinite(s_ddim).all()

        gen2 = torch.Generator().manual_seed(42)
        s_ddpm = mid.sample(ego_h[:1], nbr_h[:1], nbr_r[:1], nbr_m[:1], k_samples=2, use_ddim=False, generator=gen2)
        assert s_ddpm.shape == (1, 2, 12, 2)
        assert torch.isfinite(s_ddpm).all()

    def test_real_eth_batch_training_k20_repro_checkpoint_and_evaluator(self, tmp_path: Path):
        samples = _load_small_real_eth_samples(limit=10)
        train_sub = samples[:7]
        eval_sub = samples[7:]

        cfg = MIDCoreConfig(
            d_model=32,
            social_heads=4,
            denoiser_heads=4,
            denoiser_layers=2,
            train_diffusion_steps=100,
            sampling_steps=10,
            k_samples=20,
        )
        pred = MIDPredictor(cfg, seed=42)
        assert isinstance(pred, TrajectoryPredictor)
        assert isinstance(pred, StochasticTrajectoryPredictor)
        assert pred.is_trained is False

        hist = pred.fit(
            train_sub,
            validation_samples=eval_sub,
            epochs=2,
            batch_size=4,
            seed=42,
            dataset_info={"dataset": "ETH", "source": str(_ETH_RAW_FILE)},
            split_manifest={"split_strategy": "test_subset_smoke"},
        )
        assert pred.is_trained is True
        assert len(hist["train_loss_history"]) == 2
        assert len(hist["val_loss_history"]) == 2

        # Save & reload checkpoint and verify all 10 provenance fields
        ckpt = tmp_path / "mid_core_real.pt"
        pred.save_checkpoint(ckpt)
        raw_ckpt = torch.load(ckpt, map_location="cpu", weights_only=False)
        for required_key in (
            "model_state_dict",
            "optimizer_state_dict",
            "model_config",
            "diffusion_config",
            "dataset_info",
            "split_manifest",
            "training_epoch",
            "seed",
            "normalization",
            "training_sample_count",
        ):
            assert required_key in raw_ckpt

        reloaded = MIDPredictor.load_checkpoint(ckpt)
        assert reloaded.is_trained is True

        # K=20 stochastic diversity & exact seed reproducibility
        s0 = eval_sub[0]
        snap0 = s0.to_snapshot(timestep=0.4)
        m1 = reloaded.predict_samples(snap0, s0.agent_id, k_samples=20, horizon=12, prediction_interval=0.4, seed=99)
        m2 = reloaded.predict_samples(snap0, s0.agent_id, k_samples=20, horizon=12, prediction_interval=0.4, seed=99)
        assert m1.sample_count == 20
        assert m1.sample_diversity > 0.0
        for tr1, tr2 in zip(m1.samples, m2.samples):
            for p1, p2 in zip(tr1.predictions, tr2.predictions):
                assert p1.x == pytest.approx(p2.x, abs=1e-6)
                assert p1.y == pytest.approx(p2.y, abs=1e-6)

        # Future-data isolation check
        bad_hist = s0.history + (
            TrajectoryObservation(s0.agent_id, 99, s0.reference_timestamp + 0.4, 0.0, 0.0, TrajectoryCategory.OBSERVED),
        )
        bad_snap = TrajectorySnapshot(current_step=s0.reference_step, current_timestamp=s0.reference_timestamp, timestep=0.4, trajectories={s0.agent_id: bad_hist})
        with pytest.raises(TrajectoryValidationError, match="Future observation"):
            reloaded.predict_samples(bad_snap, s0.agent_id, k_samples=4, horizon=12, prediction_interval=0.4)

        # Generic Phase 1 PredictionEvaluator compatibility
        ev_report = PredictionEvaluator(reloaded).evaluate_stochastic_samples(
            eval_sub, k_samples=20, timestep=0.4, seed=42
        )
        assert ev_report.evaluated_samples == len(eval_sub)
        assert ev_report.failed_samples == 0
        assert math.isfinite(ev_report.mean_of_k_ade)
        assert math.isfinite(ev_report.oracle_best_of_k_ade)
        assert ev_report.oracle_best_of_k_ade <= ev_report.mean_of_k_ade + 1e-9
