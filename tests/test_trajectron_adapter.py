"""Tests for Trajectron++ adapter and genuine upstream runtime integration.

1. Dependency-free adapter tests always run in the standard test suite.
2. Genuine upstream integration test runs automatically when
   ``GENEVAC_TRAJECTRON_REPO`` points to a local ``StanfordASL/Trajectron-plus-plus``
   checkout and a trained checkpoint exists at
   ``data/processed/real_world/checkpoints/eth_trajectron``.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from genevac.prediction import (
    EvaluationSample,
    PredictionEvaluator,
    StochasticTrajectoryPredictor,
    TrajectoryCategory,
    TrajectoryObservation,
    TrajectoryPredictor,
    TrajectorySnapshot,
    TrajectoryValidationError,
    TrajectronAdapterConfig,
    TrajectronPredictor,
    TrajectronUpstreamUnavailableError,
    UPSTREAM_TRAJECTRON_INFO,
    build_multi_agent_samples,
    is_upstream_trajectron_available,
    load_eth_ucy,
    samples_to_trajectron_dataset,
    snapshot_to_trajectron_scene,
)


def _make_sample() -> EvaluationSample:
    ego_h = tuple(
        TrajectoryObservation("p1", i, round(i * 0.4, 6), float(i), 0.0, TrajectoryCategory.OBSERVED)
        for i in range(8)
    )
    ego_f = tuple(
        TrajectoryObservation("p1", 8 + k, round((8 + k) * 0.4, 6), float(8 + k), 0.0, TrajectoryCategory.OBSERVED)
        for k in range(12)
    )
    nbr_near = tuple(
        TrajectoryObservation("p2", i, round(i * 0.4, 6), float(i), 1.5, TrajectoryCategory.OBSERVED)
        for i in range(8)
    )
    nbr_far = tuple(
        TrajectoryObservation("p3", i, round(i * 0.4, 6), float(i), 10.0, TrajectoryCategory.OBSERVED)
        for i in range(8)
    )
    return EvaluationSample(
        agent_id="p1",
        reference_step=7,
        reference_timestamp=ego_h[-1].timestamp,
        history=ego_h,
        ground_truth_future=ego_f,
        neighbor_trajectories=(("p2", nbr_near), ("p3", nbr_far)),
    )


class TestTrajectronAdapterScaffolding:
    def test_upstream_metadata_and_protocols(self):
        assert UPSTREAM_TRAJECTRON_INFO["license"] == "MIT"
        assert "StanfordASL/Trajectron-plus-plus" in UPSTREAM_TRAJECTRON_INFO["repository"]
        pred = TrajectronPredictor()
        assert isinstance(pred, TrajectoryPredictor)
        assert isinstance(pred, StochasticTrajectoryPredictor)
        assert pred.is_trained is False

    def test_historical_scene_graph_edges_and_future_isolation(self):
        sample = _make_sample()
        snap = sample.to_snapshot(timestep=0.4)
        cfg = TrajectronAdapterConfig(attention_radius_m=3.0)
        graph = snapshot_to_trajectron_scene(snap, "p1", config=cfg)

        assert set(graph.nodes.keys()) == {"p1", "p2", "p3"}
        assert graph.nodes["p1"].state_array.shape == (8, 6)
        edge_pairs = {(e.source_id, e.target_id) for e in graph.edges}
        assert edge_pairs == {("p1", "p2"), ("p2", "p1")}

        bad_seq = sample.history + (
            TrajectoryObservation("p1", 8, 3.2, 8.0, 0.0, TrajectoryCategory.OBSERVED),
        )
        bad_snap = TrajectorySnapshot(current_step=7, current_timestamp=2.8, timestep=0.4, trajectories={"p1": bad_seq})
        with pytest.raises(TrajectoryValidationError, match="Future observation"):
            snapshot_to_trajectron_scene(bad_snap, "p1", config=cfg)

    def test_dataset_conversion_separates_historical_graphs_from_targets(self):
        sample = _make_sample()
        ds = samples_to_trajectron_dataset([sample])
        assert ds["converted_count"] == 1
        assert ds["skipped_count"] == 0
        assert ds["targets"][0].shape == (12, 2)
        assert max(ds["scene_graphs"][0].nodes["p1"].timestamps) == pytest.approx(sample.reference_timestamp)

    def test_unloaded_predictor_raises_explicit_error_without_mocking(self):
        sample = _make_sample()
        snap = sample.to_snapshot(timestep=0.4)
        pred = TrajectronPredictor()
        with pytest.raises(TrajectronUpstreamUnavailableError):
            pred.predict_samples(snap, "p1", k_samples=20, horizon=12, prediction_interval=0.4, seed=42)
        with pytest.raises(TrajectronUpstreamUnavailableError):
            pred.predict(snap, "p1", horizon=12, prediction_interval=0.4)


_CKPT_DIR = Path("data/processed/real_world/checkpoints/eth_trajectron")


@pytest.mark.skipif(
    not (is_upstream_trajectron_available() and (_CKPT_DIR / "model_registrar-5.pt").is_file()),
    reason="Set GENEVAC_TRAJECTRON_REPO and train eth_trajectron checkpoint to run genuine upstream integration test.",
)
def test_genuine_upstream_trajectron_k20_reproducibility_and_evaluator():
    pred = TrajectronPredictor.load_checkpoint(_CKPT_DIR, epoch=5)
    assert pred.is_trained is True

    tracks = load_eth_ucy("data/raw/eth/test/biwi_eth.txt")
    samples = build_multi_agent_samples(
        tracks, history_length=8, prediction_horizon=12, stride=1, expected_dt=0.4, require_regular_dt=True
    ).samples[:3]
    snap = samples[0].to_snapshot(timestep=0.4)

    m1 = pred.predict_samples(snap, samples[0].agent_id, k_samples=20, horizon=12, prediction_interval=0.4, seed=42)
    m2 = pred.predict_samples(snap, samples[0].agent_id, k_samples=20, horizon=12, prediction_interval=0.4, seed=42)

    assert m1.sample_count == 20
    assert len(m1.samples) == 20
    assert m1.sample_diversity > 0.0  # genuinely multimodal, not 20 identical copies
    # Exact seed reproducibility
    for tr1, tr2 in zip(m1.samples, m2.samples):
        for p1, p2 in zip(tr1.predictions, tr2.predictions):
            assert p1.x == pytest.approx(p2.x, abs=1e-6)
            assert p1.y == pytest.approx(p2.y, abs=1e-6)

    # Generic Phase 1 stochastic evaluator compatibility
    report = PredictionEvaluator(pred).evaluate_stochastic_samples(samples, k_samples=20, timestep=0.4, seed=42)
    assert report.evaluated_samples == len(samples)
    assert report.failed_samples == 0
    assert math.isfinite(report.mean_of_k_ade)
    assert math.isfinite(report.oracle_best_of_k_ade)
    assert report.oracle_best_of_k_ade <= report.mean_of_k_ade + 1e-9
