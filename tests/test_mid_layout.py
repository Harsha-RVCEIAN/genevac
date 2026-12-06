"""Focused tests for Phase 4 Prompt 2: Real-Scene Layout Conditioning for MID.

Uses genuine pedestrian trajectories from ``data/raw/eth/test/biwi_eth.txt``
and configured mask/homography fixtures (never claiming synthetic masks are
real-world benchmark ground truth).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from genevac.prediction import build_multi_agent_samples, load_eth_ucy
from genevac.prediction.evaluation import EvaluationSample, PredictionEvaluator
from genevac.prediction.interfaces import PredictionContext, StaticContextResolver
from genevac.prediction.layout_raster import (
    LAYOUT_CHANNEL_NAMES,
    SceneCoordinateTransform,
    SceneLayoutRaster,
    load_scene_layout_from_spec,
    load_scene_layout_manifest,
)
from genevac.prediction.mid_core import MIDCoreConfig, MIDPredictor
from genevac.prediction.mid_layout import (
    GoalConditioningEncoder,
    LayoutConditionedMIDPredictor,
    MIDLayoutConfig,
    SceneLayoutCNN,
)
from genevac.prediction.safety import TrajectorySafetyAdapter

BIWI_ETH_PATH = Path("data/raw/eth/test/biwi_eth.txt")


def _load_genuine_eth_samples(limit: int = 8) -> list[EvaluationSample]:
    tracks = load_eth_ucy(BIWI_ETH_PATH)
    built = build_multi_agent_samples(
        tracks, history_length=8, prediction_horizon=12, stride=4, expected_dt=0.4, require_regular_dt=True
    )
    return list(built.samples[:limit])


def _write_test_mask_png(path: Path, arr_01: np.ndarray) -> None:
    from PIL import Image

    img = Image.fromarray((np.clip(arr_01, 0.0, 1.0) * 255).astype(np.uint8), mode="L")
    img.save(path)


class TestLayoutRasterAndCoordinates:
    def test_coordinate_transforms_roundtrip_and_homography_alignment(self) -> None:
        # Non-trivial invertible homography mapping metres -> image pixels
        H = (
            (25.0, 2.0, 100.0),
            (-1.5, 30.0, 80.0),
            (0.002, -0.001, 1.0),
        )
        tfm = SceneCoordinateTransform(
            dataset_units="meters",
            homography_world_to_image=H,
            bounds_m=(-10.0, -10.0, 20.0, 20.0),
            raster_shape=(60, 60),
            image_shape=(600, 800),
        )
        wx, wy = 3.5, 7.25
        u, v = tfm.world_m_to_image(wx, wy)
        wx2, wy2 = tfm.image_to_world_m(u, v)
        assert abs(wx2 - wx) < 1e-6
        assert abs(wy2 - wy) < 1e-6

        r, c = tfm.image_to_raster(u, v)
        r_direct, c_direct = tfm.world_m_to_raster(wx, wy)
        assert abs(r - r_direct) < 1e-6
        assert abs(c - c_direct) < 1e-6

        wx3, wy3 = tfm.raster_to_world_m(r, c)
        assert abs(wx3 - wx) < 1e-6
        assert abs(wy3 - wy) < 1e-6

    def test_layout_channel_construction_and_missing_channels_neutral(self, tmp_path: Path) -> None:
        # Build mask files on disk: walkable left half, obstacle right half, no exit mask
        walk = np.zeros((32, 32), dtype=np.float32)
        walk[:, :16] = 1.0
        obst = np.zeros((32, 32), dtype=np.float32)
        obst[:, 16:] = 1.0

        walk_p = tmp_path / "walk.png"
        obst_p = tmp_path / "obst.png"
        _write_test_mask_png(walk_p, walk)
        _write_test_mask_png(obst_p, obst)

        manifest = {
            "scenes": {
                "scene_a": {
                    "dataset_units": "meters",
                    "bounds_m": [0.0, 0.0, 16.0, 16.0],
                    "raster_shape": [32, 32],
                    "walkable_mask_path": "walk.png",
                    "obstacle_mask_path": "obst.png",
                    # exit_mask_path intentionally omitted
                }
            }
        }
        mpath = tmp_path / "manifest.json"
        mpath.write_text(json.dumps(manifest), encoding="utf-8")

        loaded = load_scene_layout_manifest(mpath)
        raster = loaded["scene_a"]
        assert raster.has_valid_layout is True
        assert raster.channel_availability["walkable"] is True
        assert raster.channel_availability["obstacles"] is True
        assert raster.channel_availability["signed_distance"] is True
        assert raster.channel_availability["exits"] is False
        # Unavailable exit channel must be strictly neutral (all 0.0)
        assert np.all(raster.channels[2] == 0.0)

        # Pedestrian at (4.0, 8.0) -> walkable side; at (12.0, 8.0) -> obstacle side
        q_walk = raster.sample_at_world_m(4.0, 8.0)
        q_obst = raster.sample_at_world_m(12.0, 8.0)
        assert q_walk["walkable"] == pytest.approx(1.0)
        assert q_walk["obstacles"] == pytest.approx(0.0)
        assert q_walk["signed_distance"] is not None and q_walk["signed_distance"] > 0.0
        assert q_walk["exits"] is None
        assert q_obst["obstacles"] == pytest.approx(1.0)
        assert q_obst["signed_distance"] is not None and q_obst["signed_distance"] < 0.0

        # Completely unavailable raster
        unavail = SceneLayoutRaster.unavailable("biwi_eth")
        assert unavail.has_valid_layout is False
        assert np.all(unavail.channels == 0.0)
        assert np.all(unavail.availability_vector == 0.0)


class TestLayoutConditionedMID:
    def test_cnn_goal_encoder_and_neutral_handling(self) -> None:
        cfg = MIDLayoutConfig(patch_size=32, global_size=16, layout_embed_dim=64, goal_embed_dim=32)
        cnn = SceneLayoutCNN(cfg)
        goal_enc = GoalConditioningEncoder(goal_embed_dim=32)

        patch = torch.randn(2, 4, 32, 32)
        gmap = torch.randn(2, 4, 16, 16)
        avail = torch.tensor([[1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
        out = cnn(patch, gmap, avail)
        assert out.shape == (2, 64)
        assert torch.all(torch.isfinite(out))
        # Row 1 has no available layout -> must equal neutral_embedding
        assert torch.allclose(out[1], cnn.neutral_embedding[0], atol=1e-6)

        rel_g = torch.tensor([[0.5, -0.2], [9.9, 9.9]])
        g_av = torch.tensor([[1.0], [0.0]])
        g_out = goal_enc(rel_g, g_av)
        assert g_out.shape == (2, 32)
        assert torch.allclose(g_out[1], goal_enc.neutral_embedding[0], atol=1e-6)

    def test_stage1_compatibility_future_isolation_layout_sensitivity_and_safety(self, tmp_path: Path) -> None:
        assert BIWI_ETH_PATH.is_file()
        samples = _load_genuine_eth_samples(limit=6)

        # 1. Train tiny Stage 1 core MID on genuine biwi_eth subset and save Stage 1 checkpoint
        core_cfg = MIDCoreConfig(
            d_model=32,
            denoiser_layers=1,
            denoiser_heads=2,
            social_heads=2,
            train_diffusion_steps=20,
            sampling_steps=6,
            k_samples=5,
        )
        s1_mid = MIDPredictor(config=core_cfg, seed=11)
        s1_mid.fit(samples, epochs=1, batch_size=3)
        s1_path = tmp_path / "stage1_mid.pt"
        s1_mid.save_checkpoint(s1_path)

        # 2. Load Stage 1 into LayoutConditionedMIDPredictor (gate initialized at 0.0)
        l_cfg = MIDLayoutConfig(patch_size=16, global_size=8, cnn_hidden_dim=16, layout_embed_dim=32, goal_embed_dim=16)
        layout_mid = LayoutConditionedMIDPredictor.from_stage1_checkpoint(s1_path, layout_config=l_cfg)

        # 3. Honest Stage 2 refusal when zero genuine layout-annotated scenes exist
        refusal = layout_mid.fit_stage2(samples, scene_layouts={})
        assert refusal["stage2_trained"] is False
        assert refusal["train_samples_with_layout"] == 0

        # 4. Unavailable layout must match Stage 1 output identically when gate=0
        s0 = samples[0]
        snap0 = s0.to_snapshot(timestep=0.4)
        p_s1 = s1_mid.predict_samples(snap0, s0.agent_id, k_samples=5, seed=7)
        p_l_unavail = layout_mid.predict_samples(
            snap0, s0.agent_id, num_samples=5, seed=7,
            context=PredictionContext(environment=SceneLayoutRaster.unavailable("biwi_eth")),
        )
        max_diff_unavail = max(
            abs(a.x - b.x) + abs(a.y - b.y)
            for ta, tb in zip(p_s1.samples, p_l_unavail.samples)
            for a, b in zip(ta.predictions, tb.predictions)
        )
        assert max_diff_unavail < 1e-5

        # 5. Layout sensitivity & future-data isolation with two distinct configured scene rasters
        ref_x, ref_y = s0.history[-1].x, s0.history[-1].y
        bounds = (ref_x - 8.0, ref_y - 8.0, ref_x + 8.0, ref_y + 8.0)
        walk_a = np.ones((32, 32), dtype=np.float32)
        obst_a = np.zeros((32, 32), dtype=np.float32)
        obst_a[:, 20:] = 1.0
        walk_a[:, 20:] = 0.0

        walk_b = np.ones((32, 32), dtype=np.float32)
        obst_b = np.zeros((32, 32), dtype=np.float32)
        obst_b[:12, :] = 1.0
        walk_b[:12, :] = 0.0

        for name, w_arr, o_arr in (("a", walk_a, obst_a), ("b", walk_b, obst_b)):
            _write_test_mask_png(tmp_path / f"walk_{name}.png", w_arr)
            _write_test_mask_png(tmp_path / f"obst_{name}.png", o_arr)

        raster_a = load_scene_layout_from_spec(
            {
                "scene_id": "biwi_eth",
                "bounds_m": list(bounds),
                "raster_shape": [32, 32],
                "walkable_mask_path": "walk_a.png",
                "obstacle_mask_path": "obst_a.png",
                "exit_regions_m": [[ref_x + 2.0, ref_y - 1.0, ref_x + 4.0, ref_y + 1.0]],
            },
            base_dir=tmp_path,
        )
        raster_b = load_scene_layout_from_spec(
            {
                "scene_id": "biwi_eth",
                "bounds_m": list(bounds),
                "raster_shape": [32, 32],
                "walkable_mask_path": "walk_b.png",
                "obstacle_mask_path": "obst_b.png",
                "exit_regions_m": [[ref_x - 4.0, ref_y + 2.0, ref_x - 2.0, ref_y + 4.0]],
            },
            base_dir=tmp_path,
        )

        # Fine-tune Stage 2 on configured layout-annotated samples & verify gradients/loss
        sids = ["biwi_eth"] * len(samples)
        s2_res = layout_mid.fit_stage2(
            samples, scene_layouts={"biwi_eth": raster_a}, train_scene_ids=sids, epochs=2, batch_size=3
        )
        assert s2_res["stage2_trained"] is True
        assert len(s2_res["train_loss_history"]) == 2
        assert all(np.isfinite(v) for v in s2_res["train_loss_history"])

        # Checkpoint save/load round-trip (Stage 1 file untouched)
        s2_path = tmp_path / "stage2_mid_layout.pt"
        layout_mid.save_checkpoint(s2_path)
        reloaded = LayoutConditionedMIDPredictor.load_checkpoint(s2_path)

        # Two genuinely different scene layouts must change predictions
        ctx_a = PredictionContext(environment=raster_a, metadata={"goal_xy": (ref_x + 3.0, ref_y)})
        ctx_b = PredictionContext(environment=raster_b, metadata={"goal_xy": (ref_x - 3.0, ref_y + 3.0)})
        pred_a = reloaded.predict_samples(snap0, s0.agent_id, num_samples=5, seed=99, context=ctx_a)
        pred_b = reloaded.predict_samples(snap0, s0.agent_id, num_samples=5, seed=99, context=ctx_b)
        layout_diff = max(
            float(np.hypot(pa.x - pb.x, pa.y - pb.y))
            for ta, tb in zip(pred_a.samples, pred_b.samples)
            for pa, pb in zip(ta.predictions, tb.predictions)
        )
        assert layout_diff > 1e-4

        # Future-data isolation: mutating future ground truth does not change prediction
        from genevac.prediction.data_contract import TrajectoryObservation

        mut_future = tuple(
            TrajectoryObservation(
                agent_id=o.agent_id,
                x=o.x + 50.0,
                y=o.y - 50.0,
                step_index=o.step_index,
                timestamp=o.timestamp,
                category=o.category,
            )
            for o in s0.ground_truth_future
        )
        s0_mut = EvaluationSample(
            agent_id=s0.agent_id,
            reference_step=s0.reference_step,
            reference_timestamp=s0.reference_timestamp,
            history=s0.history,
            ground_truth_future=mut_future,
            cohort=s0.cohort,
            neighbor_trajectories=s0.neighbor_trajectories,
        )
        pred_a_mut = reloaded.predict_samples(
            s0_mut.to_snapshot(timestep=0.4), s0_mut.agent_id, num_samples=5, seed=99, context=ctx_a
        )
        fut_diff = max(
            float(np.hypot(pa.x - pb.x, pa.y - pb.y))
            for ta, tb in zip(pred_a.samples, pred_a_mut.samples)
            for pa, pb in zip(ta.predictions, tb.predictions)
        )
        assert fut_diff == 0.0

        # 6. Evaluator & Safety-layer integration (raw vs adjusted)
        evaluator = PredictionEvaluator(reloaded)
        stoch_rep = evaluator.evaluate_stochastic_samples(
            samples[:3],
            k_samples=5,
            timestep=0.4,
            seed=42,
            context_resolver=StaticContextResolver(ctx_a),
        )
        assert stoch_rep.evaluated_samples == 3
        assert stoch_rep.failed_samples == 0
        assert stoch_rep.oracle_best_of_k_ade <= stoch_rep.mean_of_k_ade + 1e-9

        safety_rep = evaluator.evaluate_samples_with_safety(
            samples[:3],
            safety_adapter=TrajectorySafetyAdapter(),
            timestep=0.4,
            context_resolver=StaticContextResolver(
                PredictionContext(environment=SceneLayoutRaster.unavailable("biwi_eth"))
            ),
        )
        assert safety_rep.raw_report.evaluated_samples == 3
        assert safety_rep.safe_report.evaluated_samples == 3
        # Without Building/EnvironmentMap geometry, safety adapter honestly reports unsupported
        assert safety_rep.safety_unsupported_samples == 3
