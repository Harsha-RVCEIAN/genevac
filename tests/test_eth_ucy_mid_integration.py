"""Tests for ETH/UCY to MID integration using small synthetic-free format fixtures.

IMPORTANT: These tests use small, clearly-labelled test fixtures in temporary
directories to verify parsing, synchronization, partition preservation, leakage
prevention, window-to-EvaluationSample conversion, MID training, checkpoint
round-trip, and baseline comparison. Test fixtures are NOT benchmark data.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from genevac.prediction.baseline import ConstantVelocityPredictor
from genevac.prediction.data_contract import TrajectoryCategory, TrajectoryObservation
from genevac.prediction.dataset_adapter import (
    load_real_world_partition_samples,
    validate_real_world_manifest,
    window_to_evaluation_sample,
)
from genevac.prediction.dataset_pipeline import (
    DatasetWindow,
    export_dataset,
    export_eth_ucy_loso_subset,
    load_eth_ucy,
)
from genevac.prediction.evaluation import PredictionEvaluator
from genevac.prediction.mid import (
    EvacuationConditioning,
    EvacuationMIDConfig,
    EvacuationMIDPredictor,
)


def _write_eth_fixture(path: Path, *, n_frames: int = 24, n_agents: int = 2, step: int = 10) -> None:
    """Create a small ETH/UCY-format text fixture (test fixture only, not benchmark data)."""
    lines: list[str] = []
    for f_idx in range(n_frames):
        frame = f_idx * step
        for a_idx in range(1, n_agents + 1):
            x = round(float(a_idx) * 1.5 + f_idx * 0.4, 4)
            y = round(float(a_idx) * 0.8 + f_idx * 0.1, 4)
            lines.append(f"{frame}\t{float(a_idx)}\t{x}\t{y}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class TestEthUcyMidIntegrationFixtures:
    def test_genuine_format_fixture_parsing_and_observed_category(self, tmp_path: Path):
        fx = tmp_path / "biwi_eth_fixture.txt"
        _write_eth_fixture(fx, n_frames=10, n_agents=2)
        tracks = load_eth_ucy(fx)
        assert set(tracks.keys()) == {"1", "2"}
        assert len(tracks["1"]) == 10
        assert all(obs.category == TrajectoryCategory.OBSERVED for obs in tracks["1"])

    def test_timestamp_synchronization_across_pedestrians(self, tmp_path: Path):
        fx = tmp_path / "sync_fixture.txt"
        fx.write_text(
            "100 1 0.0 0.0\n110 1 0.5 0.0\n"
            "105 2 2.0 1.0\n115 2 2.5 1.0\n",
            encoding="utf-8",
        )
        tracks = load_eth_ucy(fx, seconds_per_source_frame=0.04)
        assert tracks["1"][0].timestamp == pytest.approx(0.0)
        assert tracks["2"][0].timestamp == pytest.approx(0.2)
        assert tracks["1"][1].timestamp == pytest.approx(0.4)
        assert tracks["2"][1].timestamp == pytest.approx(0.6)

    def test_duplicate_frame_and_invalid_coordinate_rejection(self, tmp_path: Path):
        dup = tmp_path / "dup.txt"
        dup.write_text("0 1 0.0 0.0\n0 1 1.0 1.0\n", encoding="utf-8")
        with pytest.raises(ValueError, match="duplicate frame"):
            load_eth_ucy(dup)

        nan_file = tmp_path / "nan.txt"
        nan_file.write_text("0 1 nan 0.0\n10 1 1.0 1.0\n", encoding="utf-8")
        with pytest.raises(ValueError, match="non-finite"):
            load_eth_ucy(nan_file)

    def test_official_partition_preservation_and_safe_export_no_overwrite(self, tmp_path: Path):
        train_fx = tmp_path / "raw_train.txt"
        test_fx = tmp_path / "raw_test.txt"
        _write_eth_fixture(train_fx, n_frames=22, n_agents=2)
        _write_eth_fixture(test_fx, n_frames=22, n_agents=1)

        out_dir = tmp_path / "processed"
        train_tracks = load_eth_ucy(train_fx)
        test_tracks = load_eth_ucy(test_fx)

        m_train = export_dataset(
            train_tracks, out_dir, dataset="ETH", scene="fixture_scene", source=train_fx, fixed_split="train"
        )
        assert m_train["split_strategy"] == "preserved_source_partition"
        train_jsonl = out_dir / "eth_fixture_scene_train.jsonl"
        assert train_jsonl.is_file()
        train_size_before = train_jsonl.stat().st_size
        assert train_size_before > 0

        # Exporting test partition to same scene must NOT overwrite train partition
        m_test = export_dataset(
            test_tracks, out_dir, dataset="ETH", scene="fixture_scene", source=test_fx, fixed_split="test"
        )
        assert train_jsonl.stat().st_size == train_size_before
        assert (out_dir / "eth_fixture_scene_test.jsonl").is_file()
        assert m_test["window_counts"]["train"] > 0
        assert m_test["window_counts"]["test"] > 0

        # Re-exporting the same partition without overwrite=True must be rejected
        with pytest.raises(FileExistsError):
            export_dataset(
                test_tracks, out_dir, dataset="ETH", scene="fixture_scene", source=test_fx, fixed_split="test"
            )

    def test_loso_export_no_agent_or_scene_leakage(self, tmp_path: Path):
        loso_root = tmp_path / "raw" / "eth"
        _write_eth_fixture(loso_root / "train" / "biwi_hotel_train.txt", n_frames=22, n_agents=2)
        _write_eth_fixture(loso_root / "val" / "biwi_hotel_val.txt", n_frames=22, n_agents=1)
        _write_eth_fixture(loso_root / "test" / "biwi_eth.txt", n_frames=22, n_agents=1)

        out_dir = tmp_path / "processed"
        manifest = export_eth_ucy_loso_subset(
            loso_root, out_dir, target_dataset="ETH", history_length=8, prediction_horizon=12
        )
        assert manifest["split_strategy"] == "leave_one_scene_out"
        assert manifest["window_counts"]["train"] > 0
        assert manifest["window_counts"]["validation"] > 0
        assert manifest["window_counts"]["test"] > 0

        test_lines = (out_dir / "eth_eth_loso_test.jsonl").read_text(encoding="utf-8").splitlines()
        train_lines = (out_dir / "eth_eth_loso_train.jsonl").read_text(encoding="utf-8").splitlines()
        test_scenes = {json.loads(line)["scene"] for line in test_lines}
        train_scenes = {json.loads(line)["scene"] for line in train_lines}
        assert test_scenes == {"biwi_eth"}
        assert train_scenes == {"biwi_hotel_train"}
        assert not (test_scenes & train_scenes)

    def test_window_to_evaluation_sample_and_future_leakage_prevention(self):
        good = DatasetWindow(
            dataset="ETH",
            scene="fixture",
            agent_id="1",
            split="train",
            reference_timestamp=2.8,
            history=tuple((i * 0.4, float(i), 0.0) for i in range(8)),
            future=tuple(((8 + k) * 0.4, float(8 + k), 0.0) for k in range(12)),
        )
        sample = window_to_evaluation_sample(good, expected_history_length=8, expected_horizon=12, expected_interval=0.4)
        assert sample.reference_timestamp == pytest.approx(2.8)
        assert all(obs.timestamp <= sample.reference_timestamp for obs in sample.history)
        assert all(obs.timestamp > sample.reference_timestamp for obs in sample.ground_truth_future)
        assert all(obs.category == TrajectoryCategory.OBSERVED for obs in sample.history)

        # Future timestamp <= reference_timestamp must be rejected
        leaky = DatasetWindow(
            dataset="ETH",
            scene="fixture",
            agent_id="1",
            split="train",
            reference_timestamp=2.8,
            history=tuple((i * 0.4, float(i), 0.0) for i in range(8)),
            future=((2.8, 8.0, 0.0),) + tuple(((9 + k) * 0.4, float(9 + k), 0.0) for k in range(11)),
        )
        with pytest.raises(ValueError, match="not increasing|<= reference_timestamp|non-increasing"):
            window_to_evaluation_sample(leaky, expected_history_length=8, expected_horizon=12)

        # Irregular interval must be rejected rather than silently resampled
        irregular = DatasetWindow(
            dataset="ETH",
            scene="fixture",
            agent_id="1",
            split="train",
            reference_timestamp=2.8,
            history=tuple((i * 0.4, float(i), 0.0) for i in range(8)),
            future=((3.6, 8.0, 0.0), (4.0, 9.0, 0.0)),
        )
        with pytest.raises(ValueError, match="Irregular observation interval|irregular observation interval"):
            window_to_evaluation_sample(irregular, expected_interval=0.4)

    def test_real_world_provenance_validation_rejects_simulation(self, tmp_path: Path):
        sim_manifest = tmp_path / "sim_manifest.json"
        sim_manifest.write_text(
            json.dumps({
                "run_id": "abc",
                "scenario_id": "s1",
                "data_origin": "simulation",
                "trajectory_category": "simulated",
            }),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Rejected"):
            validate_real_world_manifest(sim_manifest)

    def test_mid_training_checkpoint_and_baseline_on_identical_held_out_samples(self, tmp_path: Path):
        loso_root = tmp_path / "raw" / "eth"
        _write_eth_fixture(loso_root / "train" / "biwi_hotel_train.txt", n_frames=24, n_agents=3)
        _write_eth_fixture(loso_root / "val" / "biwi_hotel_val.txt", n_frames=22, n_agents=1)
        _write_eth_fixture(loso_root / "test" / "biwi_eth.txt", n_frames=22, n_agents=2)

        out_dir = tmp_path / "processed"
        export_eth_ucy_loso_subset(
            loso_root, out_dir, target_dataset="ETH", history_length=8, prediction_horizon=12
        )

        train_rep = load_real_world_partition_samples(
            out_dir / "eth_eth_loso_train.jsonl",
            manifest_path=out_dir / "eth_eth_loso_manifest.json",
            expected_split="train",
            expected_history_length=8,
            expected_horizon=12,
            expected_interval=0.4,
        )
        test_rep = load_real_world_partition_samples(
            out_dir / "eth_eth_loso_test.jsonl",
            manifest_path=out_dir / "eth_eth_loso_manifest.json",
            expected_split="test",
            expected_history_length=8,
            expected_horizon=12,
            expected_interval=0.4,
        )
        assert train_rep.accepted_samples > 0
        assert test_rep.accepted_samples > 0

        # Verify neutral exit conditioning with environment=None
        cond = EvacuationConditioning.from_snapshot_and_env(
            train_rep.samples[0].to_snapshot(timestep=0.4),
            train_rep.samples[0].agent_id,
            environment=None,
        )
        assert cond.exit_distance == 0.0
        assert cond.exit_displacement == (0.0, 0.0)
        assert cond.exit_heading == (0.0, 0.0)

        cfg = EvacuationMIDConfig(
            diffusion_steps=5,
            horizon=12,
            prediction_interval=0.4,
            k_samples=4,
            hidden_dim=32,
            d_model=16,
        )
        predictor = EvacuationMIDPredictor(cfg)
        losses = predictor.fit(
            train_rep.samples,
            epochs=2,
            batch_size=4,
            environment=None,
            training_source="real_world_fixture",
        )
        assert len(losses) == 2
        assert predictor.is_trained

        ckpt = tmp_path / "mid_fixture.pt"
        predictor.save_checkpoint(ckpt)
        reloaded = EvacuationMIDPredictor.load_checkpoint(ckpt)
        assert reloaded.is_trained
        assert reloaded.training_provenance["training_sample_count"] == train_rep.accepted_samples

        mid_eval = reloaded.evaluate_stochastic(
            test_rep.samples, environment=None, k_samples=4, seed=42
        )
        assert mid_eval["is_trained_model"] is True
        assert mid_eval["evaluated_samples"] == test_rep.accepted_samples

        cv_eval = PredictionEvaluator(ConstantVelocityPredictor()).evaluate_samples(
            test_rep.samples, timestep=0.4
        )
        assert cv_eval.evaluated_samples == test_rep.accepted_samples

    def test_empty_malformed_or_missing_real_world_dataset_handling(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            load_real_world_partition_samples(tmp_path / "missing.jsonl")

        bad_jsonl = tmp_path / "bad.jsonl"
        bad_jsonl.write_text(
            "{not valid json}\n"
            + json.dumps({
                "dataset": "ETH",
                "scene": "fx",
                "agent_id": "1",
                "split": "test",
                "reference_timestamp": 0.0,
                "history": [[0.0, 0.0, 0.0]],
                "future": [[0.4, 1.0, 0.0]],
            })
            + "\n",
            encoding="utf-8",
        )
        rep = load_real_world_partition_samples(bad_jsonl, expected_split="test")
        assert rep.total_windows == 2
        assert rep.accepted_samples == 0
        assert rep.rejected_samples == 2
        assert len(rep.rejection_reasons) == 2
