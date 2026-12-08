"""Focused regression tests for EvacuationMIDPredictor negative-coordinate density fix.

Covers all 9 required coordinate/neighbor/environment/translation scenarios plus
real trained checkpoint compatibility without modifying model weights or architecture.
"""
from __future__ import annotations

import math
from pathlib import Path
from types import MappingProxyType

import pytest

from genevac.environment import EnvironmentMap, Exit
from genevac.prediction.data_contract import (
    TrajectoryCategory,
    TrajectoryObservation,
    TrajectorySnapshot,
)
from genevac.prediction.mid import EvacuationConditioning, EvacuationMIDPredictor


def _make_obs(agent_id: str, step: int, ts: float, x: float, y: float) -> TrajectoryObservation:
    return TrajectoryObservation(
        agent_id=agent_id,
        step_index=step,
        timestamp=ts,
        x=x,
        y=y,
        category=TrajectoryCategory.OBSERVED,
    )


def _make_snapshot(
    agent_trajs: dict[str, list[tuple[float, float]]],
    dt: float = 0.4,
) -> TrajectorySnapshot:
    trajs = {}
    n_steps = 0
    for aid, pts in agent_trajs.items():
        n_steps = max(n_steps, len(pts))
        trajs[aid] = tuple(
            _make_obs(aid, idx, idx * dt, x, y) for idx, (x, y) in enumerate(pts)
        )
    return TrajectorySnapshot(
        current_step=n_steps - 1,
        current_timestamp=(n_steps - 1) * dt,
        timestep=dt,
        trajectories=MappingProxyType(trajs),
    )


def _linear_track(x0: float, y0: float, vx: float, vy: float, n: int = 8, dt: float = 0.4) -> list[tuple[float, float]]:
    return [(x0 + vx * i * dt, y0 + vy * i * dt) for i in range(n)]


class TestMIDNegativeCoordinateDensityFix:
    """Verify EvacuationConditioner and EvacuationMIDPredictor across coordinate domains."""

    def test_1_entirely_positive_coordinates(self) -> None:
        snap = _make_snapshot(
            {
                "ego": _linear_track(10.0, 12.0, 1.0, 0.2),
                "nbr1": _linear_track(11.0, 12.5, 0.9, 0.1),
                "nbr2": _linear_track(10.5, 11.2, 1.1, 0.0),
            }
        )
        cond = EvacuationConditioning.from_snapshot_and_env(snap, "ego", environment=None, crowd_radius=3.0)
        # Box is 6m x 6m = 36 m^2; 2 neighbors inside box -> 2 / 36
        assert cond.local_density == pytest.approx(2.0 / 36.0, rel=1e-6)
        assert math.isfinite(cond.nearest_neighbor_dist)

    def test_2_entirely_negative_coordinates(self) -> None:
        snap = _make_snapshot(
            {
                "ego": _linear_track(-15.0, -20.0, 1.0, 0.2),
                "nbr1": _linear_track(-14.0, -19.5, 0.9, 0.1),
                "nbr2": _linear_track(-14.5, -20.8, 1.1, 0.0),
            }
        )
        cond = EvacuationConditioning.from_snapshot_and_env(snap, "ego", environment=None, crowd_radius=3.0)
        assert cond.local_density == pytest.approx(2.0 / 36.0, rel=1e-6)
        assert math.isfinite(cond.nearest_neighbor_dist)

    def test_3_mixed_positive_and_negative_coordinates(self) -> None:
        snap = _make_snapshot(
            {
                "ego": _linear_track(-1.5, 1.0, 0.2, -0.5),
                "nbr_neg": _linear_track(-2.0, -0.5, 0.1, -0.4),
                "nbr_pos": _linear_track(0.5, 0.5, 0.0, -0.2),
            }
        )
        cond = EvacuationConditioning.from_snapshot_and_env(snap, "ego", environment=None, crowd_radius=3.0)
        assert cond.local_density == pytest.approx(2.0 / 36.0, rel=1e-6)

    @pytest.mark.parametrize("y_final", [-2.99, -3.0, -3.01, -7.28])
    def test_4_pedestrian_near_negative_coordinate_boundary(self, y_final: float) -> None:
        # Specifically exercises the historical failure boundary where o_last.y <= -crowd_radius (-3.0)
        snap = _make_snapshot(
            {
                "ego": [(0.0, y_final - 0.4), (0.0, y_final)],
                "nbr": [(1.0, y_final - 0.4), (1.0, y_final)],
            }
        )
        cond = EvacuationConditioning.from_snapshot_and_env(snap, "ego", environment=None, crowd_radius=3.0)
        assert cond.local_density == pytest.approx(1.0 / 36.0, rel=1e-6)
        assert cond.nearest_neighbor_dist == pytest.approx(1.0, rel=1e-6)

    def test_5_neighbor_conditioning_enabled(self) -> None:
        snap = _make_snapshot(
            {
                "ego": _linear_track(-10.0, -8.0, 1.0, 0.0),
                "nbr1": _linear_track(-9.0, -8.0, 1.0, 0.0),
                "nbr2": _linear_track(-8.5, -7.5, 0.8, -0.1),
            }
        )
        cond = EvacuationConditioning.from_snapshot_and_env(snap, "ego", environment=None, crowd_radius=3.0)
        assert cond.local_density > 0.0
        assert cond.social_summary.nearby_count == 2
        assert cond.social_summary.nearest_neighbor_id in ("nbr1", "nbr2")

    def test_6_and_7_neighbor_disabled_and_empty_neighbors(self) -> None:
        snap_solo = _make_snapshot({"ego": _linear_track(-12.0, -9.0, 1.0, -0.5)})
        cond = EvacuationConditioning.from_snapshot_and_env(snap_solo, "ego", environment=None, crowd_radius=3.0)
        assert cond.local_density == 0.0
        assert cond.nearest_neighbor_dist == pytest.approx(50.0)
        assert cond.social_summary.nearby_count == 0
        assert cond.social_summary.nearest_neighbor_id is None

    def test_8_environment_bounded_coordinates(self) -> None:
        env = EnvironmentMap(width=40.0, height=30.0)
        env.add_exit(Exit(id="exit_right", position=(40.0, 15.0), width=2.0))

        # Interior agent: box [7, 13] x [7, 13] -> area 36 m^2
        snap_interior = _make_snapshot(
            {
                "ego": [(9.6, 10.0), (10.0, 10.0)],
                "nbr": [(10.6, 10.0), (11.0, 10.0)],
            }
        )
        cond_int = EvacuationConditioning.from_snapshot_and_env(snap_interior, "ego", environment=env, crowd_radius=3.0)
        assert cond_int.local_density == pytest.approx(1.0 / 36.0, rel=1e-6)

        # Agent near origin (1.0, 1.0): clipped to [0.0, 4.0] x [0.0, 4.0] -> area 16 m^2
        snap_origin = _make_snapshot(
            {
                "ego": [(0.8, 1.0), (1.0, 1.0)],
                "nbr": [(1.8, 1.0), (2.0, 1.0)],
            }
        )
        cond_orig = EvacuationConditioning.from_snapshot_and_env(snap_origin, "ego", environment=env, crowd_radius=3.0)
        assert cond_orig.local_density == pytest.approx(1.0 / 16.0, rel=1e-6)

        # Agent near far wall (39.0, 29.0): clipped to [36.0, 40.0] x [26.0, 30.0] -> area 16 m^2
        snap_far = _make_snapshot(
            {
                "ego": [(38.6, 29.0), (39.0, 29.0)],
                "nbr": [(37.6, 29.0), (38.0, 29.0)],
            }
        )
        cond_far = EvacuationConditioning.from_snapshot_and_env(snap_far, "ego", environment=env, crowd_radius=3.0)
        assert cond_far.local_density == pytest.approx(1.0 / 16.0, rel=1e-6)

        # Out-of-bounds agent far outside env: must safely fall back to unclamped positive box, never crash
        snap_oob = _make_snapshot(
            {
                "ego": [(-10.4, -10.0), (-10.0, -10.0)],
                "nbr": [(-9.4, -10.0), (-9.0, -10.0)],
            }
        )
        cond_oob = EvacuationConditioning.from_snapshot_and_env(snap_oob, "ego", environment=env, crowd_radius=3.0)
        assert cond_oob.local_density == pytest.approx(1.0 / 36.0, rel=1e-6)

    def test_9_translation_invariance_for_unbounded_scenes(self) -> None:
        base_trajs = {
            "ego": _linear_track(10.0, 12.0, 1.1, -0.3),
            "nbr1": _linear_track(11.2, 12.4, 0.9, -0.2),
            "nbr2": _linear_track(9.1, 10.7, 1.2, 0.1),
            "nbr_far": _linear_track(20.0, 25.0, -0.5, 0.0),
        }
        snap_base = _make_snapshot(base_trajs)
        cond_base = EvacuationConditioning.from_snapshot_and_env(snap_base, "ego", environment=None, crowd_radius=3.0)

        for dx, dy in [(-25.0, -40.0), (-11.5, -13.0), (17.5, -22.3)]:
            shifted = {
                aid: [(x + dx, y + dy) for (x, y) in pts]
                for aid, pts in base_trajs.items()
            }
            snap_shift = _make_snapshot(shifted)
            cond_shift = EvacuationConditioning.from_snapshot_and_env(snap_shift, "ego", environment=None, crowd_radius=3.0)
            assert cond_shift.local_density == pytest.approx(cond_base.local_density, abs=1e-12)
            assert cond_shift.nearest_neighbor_dist == pytest.approx(cond_base.nearest_neighbor_dist, abs=1e-12)
            assert cond_shift.vector == pytest.approx(cond_base.vector, abs=1e-9)
            assert cond_shift.normalized_vector == pytest.approx(cond_base.normalized_vector, abs=1e-9)
            assert cond_shift.social_vector == pytest.approx(cond_base.social_vector, abs=1e-9)
            assert cond_shift.normalized_social_vector == pytest.approx(cond_base.normalized_social_vector, abs=1e-9)

    def test_checkpoint_compatibility_with_negative_coordinates(self) -> None:
        ckpt = Path("data/processed/real_world/checkpoints/hotel_hotel_loso_mid.pt")
        if not ckpt.is_file():
            pytest.skip("HOTEL EvacuationMID checkpoint not present")

        predictor = EvacuationMIDPredictor.load_checkpoint(ckpt, device="cpu")
        snap = _make_snapshot(
            {
                "ego": _linear_track(-6.0, -8.5, 0.6, -0.4, n=8, dt=0.4),
                "nbr1": _linear_track(-5.2, -8.0, 0.5, -0.3, n=8, dt=0.4),
            }
        )
        pred = predictor.predict(snap, "ego", horizon=12, prediction_interval=0.4, seed=42)
        assert len(pred.predictions) == 12
        for pt in pred.predictions:
            assert math.isfinite(pt.x) and math.isfinite(pt.y)

        stoch = predictor.predict_samples(snap, "ego", horizon=12, k_samples=5, prediction_interval=0.4, seed=42)
        assert len(stoch.samples) == 5
        assert len(stoch.mean_prediction.predictions) == 12
