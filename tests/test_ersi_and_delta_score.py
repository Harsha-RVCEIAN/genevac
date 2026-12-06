"""Comprehensive unit and integration tests for ERSI and Delta Score (Module B, Part 2)."""

from __future__ import annotations

import json
import math

import pytest

from genevac.metrics import (
    DEFAULT_ERSI_FORMULA_VERSION,
    DEFINED,
    NOT_DEFINED,
    PROVISIONAL_WEIGHT_STATUS,
    DeltaStatus,
    ERSIConfig,
    ERSIMeasurements,
    ERSIStatus,
    MetricDirection,
    calculate_ade,
    calculate_delta_score,
    calculate_ersi,
    calculate_ersi_delta,
    compare_multiple_metrics,
    evaluate_route_ersi,
    validate_evacuation_path,
)


def _zero_risk_measurements() -> ERSIMeasurements:
    return ERSIMeasurements(
        route_length_m=10.0,
        shortest_feasible_length_m=10.0,
        min_clearance_m=1.0,
        max_density_ped_per_m2=0.0,
        exit_congestion=0.0,
        visibility_m=10.0,
        is_feasible=True,
    )


def _max_risk_measurements() -> ERSIMeasurements:
    return ERSIMeasurements(
        route_length_m=15.0,  # detour ratio 0.5 == d_max
        shortest_feasible_length_m=10.0,
        min_clearance_m=0.0,
        max_density_ped_per_m2=4.0,
        exit_congestion=20.0,
        visibility_m=0.0,
        is_feasible=True,
    )


class TestERSI:
    def test_01_all_risks_zero_gives_100(self) -> None:
        res = calculate_ersi(_zero_risk_measurements())
        assert res.status == ERSIStatus.FEASIBLE
        assert res.is_valid_score is True
        assert res.ersi == pytest.approx(100.0, abs=1e-9)
        for comp in res.components.values():
            assert comp.normalized_risk == pytest.approx(0.0, abs=1e-9)
            assert comp.safety_factor == pytest.approx(1.0, abs=1e-9)

    def test_02_all_risks_one_gives_0(self) -> None:
        res = calculate_ersi(_max_risk_measurements())
        assert res.status == ERSIStatus.FEASIBLE
        assert res.ersi == pytest.approx(0.0, abs=1e-9)
        for comp in res.components.values():
            assert comp.normalized_risk == pytest.approx(1.0, abs=1e-9)

    def test_03_each_component_independently_changes_score(self) -> None:
        base = calculate_ersi(_zero_risk_measurements()).ersi
        assert base == pytest.approx(100.0)

        variants = [
            ERSIMeasurements(route_length_m=12.5, shortest_feasible_length_m=10.0, min_clearance_m=1.0, max_density_ped_per_m2=0.0, exit_congestion=0.0, visibility_m=10.0, is_feasible=True),
            ERSIMeasurements(route_length_m=10.0, shortest_feasible_length_m=10.0, min_clearance_m=0.5, max_density_ped_per_m2=0.0, exit_congestion=0.0, visibility_m=10.0, is_feasible=True),
            ERSIMeasurements(route_length_m=10.0, shortest_feasible_length_m=10.0, min_clearance_m=1.0, max_density_ped_per_m2=2.0, exit_congestion=0.0, visibility_m=10.0, is_feasible=True),
            ERSIMeasurements(route_length_m=10.0, shortest_feasible_length_m=10.0, min_clearance_m=1.0, max_density_ped_per_m2=0.0, exit_congestion=10.0, visibility_m=10.0, is_feasible=True),
            ERSIMeasurements(route_length_m=10.0, shortest_feasible_length_m=10.0, min_clearance_m=1.0, max_density_ped_per_m2=0.0, exit_congestion=0.0, visibility_m=5.0, is_feasible=True),
        ]
        # Each variant sets exactly one component to r_i = 0.5 -> ERSI = 100 * (0.5 ** 0.2)
        expected = 100.0 * (0.5 ** 0.2)
        for m in variants:
            r = calculate_ersi(m)
            assert r.status == ERSIStatus.FEASIBLE
            assert r.ersi == pytest.approx(expected, rel=1e-6)

    def test_04_equal_weight_aggregation_and_05_custom_weights(self) -> None:
        m = ERSIMeasurements(
            route_length_m=11.0,  # (1.1 - 1)/0.5 = 0.2 -> s=0.8
            shortest_feasible_length_m=10.0,
            min_clearance_m=0.6,  # 1 - 0.6/1.0 = 0.4 -> s=0.6
            max_density_ped_per_m2=1.0,  # 1/4 = 0.25 -> s=0.75
            exit_congestion=10.0,  # 10/20 = 0.5 -> s=0.5
            visibility_m=9.0,  # 1 - 9/10 = 0.1 -> s=0.9
            is_feasible=True,
        )
        res_eq = calculate_ersi(m)
        expected_eq = 100.0 * ((0.8 * 0.6 * 0.75 * 0.5 * 0.9) ** 0.2)
        assert res_eq.ersi == pytest.approx(expected_eq, rel=1e-9)

        custom_w = {
            "detour": 0.1,
            "clearance": 0.3,
            "crowd_density": 0.25,
            "exit_congestion": 0.2,
            "visibility": 0.15,
        }
        cfg = ERSIConfig(weights=custom_w, weight_status="CUSTOM_TEST_WEIGHTS")
        res_custom = calculate_ersi(m, config=cfg)
        expected_c = 100.0 * (0.8**0.1) * (0.6**0.3) * (0.75**0.25) * (0.5**0.2) * (0.9**0.15)
        assert res_custom.ersi == pytest.approx(expected_c, rel=1e-9)

    def test_06_07_08_config_validation_rejects_bad_weights_and_zero_denominators(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            ERSIConfig(weights={"detour": -0.2, "clearance": 0.3, "crowd_density": 0.3, "exit_congestion": 0.3, "visibility": 0.3})
        with pytest.raises(ValueError, match="sum to 1.0"):
            ERSIConfig(weights={"detour": 0.2, "clearance": 0.2, "crowd_density": 0.2, "exit_congestion": 0.2, "visibility": 0.1})
        with pytest.raises(ValueError, match="max_detour_ratio"):
            ERSIConfig(max_detour_ratio=0.0)
        with pytest.raises(ValueError, match="safe_clearance_m"):
            ERSIConfig(safe_clearance_m=0.0)
        with pytest.raises(ValueError, match="critical_density_ped_per_m2"):
            ERSIConfig(critical_density_ped_per_m2=0.0)
        with pytest.raises(ValueError, match="exit_congestion_ref"):
            ERSIConfig(exit_congestion_ref=0.0)
        with pytest.raises(ValueError, match="visibility_ref_m"):
            ERSIConfig(visibility_ref_m=-5.0)
        with pytest.raises(ValueError, match="clearance_unit"):
            ERSIConfig(clearance_unit="")
        with pytest.raises(ValueError, match="exit_congestion_unit"):
            ERSIConfig(exit_congestion_unit="   ")

    def test_09_10_rejects_negative_and_non_finite_measurements(self) -> None:
        neg_cases = [
            ERSIMeasurements(route_length_m=-1.0, shortest_feasible_length_m=10.0, min_clearance_m=1.0, max_density_ped_per_m2=0.0, exit_congestion=0.0, visibility_m=10.0),
            ERSIMeasurements(route_length_m=10.0, shortest_feasible_length_m=0.0, min_clearance_m=1.0, max_density_ped_per_m2=0.0, exit_congestion=0.0, visibility_m=10.0),
            ERSIMeasurements(route_length_m=10.0, shortest_feasible_length_m=10.0, min_clearance_m=-0.1, max_density_ped_per_m2=0.0, exit_congestion=0.0, visibility_m=10.0),
            ERSIMeasurements(route_length_m=10.0, shortest_feasible_length_m=10.0, min_clearance_m=1.0, max_density_ped_per_m2=-0.5, exit_congestion=0.0, visibility_m=10.0),
            ERSIMeasurements(route_length_m=10.0, shortest_feasible_length_m=10.0, min_clearance_m=1.0, max_density_ped_per_m2=0.0, exit_congestion=-2.0, visibility_m=10.0),
            ERSIMeasurements(route_length_m=10.0, shortest_feasible_length_m=10.0, min_clearance_m=1.0, max_density_ped_per_m2=0.0, exit_congestion=0.0, visibility_m=-1.0),
            ERSIMeasurements(route_length_m=float("nan"), shortest_feasible_length_m=10.0, min_clearance_m=1.0, max_density_ped_per_m2=0.0, exit_congestion=0.0, visibility_m=10.0),
            ERSIMeasurements(route_length_m=10.0, shortest_feasible_length_m=10.0, min_clearance_m=float("inf"), max_density_ped_per_m2=0.0, exit_congestion=0.0, visibility_m=10.0),
        ]
        for m in neg_cases:
            r = calculate_ersi(m)
            assert r.status == ERSIStatus.INVALID_INPUT
            assert r.ersi is None

    def test_11_missing_component_returns_insufficient_data(self) -> None:
        m = ERSIMeasurements(
            route_length_m=10.0,
            shortest_feasible_length_m=10.0,
            min_clearance_m=1.0,
            max_density_ped_per_m2=None,
            exit_congestion=0.0,
            visibility_m=None,
            is_feasible=True,
        )
        res = calculate_ersi(m)
        assert res.status == ERSIStatus.INSUFFICIENT_DATA
        assert res.ersi is None
        assert res.missing_components == ("crowd_density", "visibility")

    def test_12_infeasible_route_and_13_invalid_route_inputs(self) -> None:
        m_inf = ERSIMeasurements(
            route_length_m=10.0,
            shortest_feasible_length_m=10.0,
            min_clearance_m=1.0,
            max_density_ped_per_m2=0.0,
            exit_congestion=0.0,
            visibility_m=10.0,
            is_feasible=False,
            infeasibility_reasons=("Exit blocked",),
        )
        res_inf = calculate_ersi(m_inf)
        assert res_inf.status == ERSIStatus.INFEASIBLE
        assert res_inf.ersi is None
        assert "Exit blocked" in res_inf.reasons

        # Invalid route (empty / non-finite path) via evaluate_route_ersi
        res_empty = evaluate_route_ersi([], shortest_feasible_length_m=5.0, min_clearance_m=1.0, max_density_ped_per_m2=0.0, exit_congestion=0.0, visibility_m=10.0)
        assert res_empty.status == ERSIStatus.INVALID_INPUT
        assert res_empty.ersi is None

        res_nan = evaluate_route_ersi([(0.0, 0.0), (float("nan"), 1.0)], shortest_feasible_length_m=5.0, min_clearance_m=1.0, max_density_ped_per_m2=0.0, exit_congestion=0.0, visibility_m=10.0)
        assert res_nan.status == ERSIStatus.INVALID_INPUT
        assert res_nan.ersi is None

    def test_14_15_16_17_boundary_clipping_determinism_metadata_and_breakdown(self) -> None:
        # Beyond thresholds on both sides -> clipped cleanly to [0, 1]
        m_low = ERSIMeasurements(
            route_length_m=8.0,  # L < L_min -> clipped to 0
            shortest_feasible_length_m=10.0,
            min_clearance_m=5.0,  # > C_safe -> clipped to 0
            max_density_ped_per_m2=0.0,
            exit_congestion=0.0,
            visibility_m=50.0,  # > V_ref -> clipped to 0
            is_feasible=True,
        )
        r1 = calculate_ersi(m_low)
        r2 = calculate_ersi(m_low)
        assert r1.ersi == 100.0
        assert r1.to_dict() == r2.to_dict()
        assert r1.formula_version == DEFAULT_ERSI_FORMULA_VERSION
        assert r1.config.weight_status == PROVISIONAL_WEIGHT_STATUS

        m_high = ERSIMeasurements(
            route_length_m=30.0,  # far above d_max -> clipped to 1
            shortest_feasible_length_m=10.0,
            min_clearance_m=0.5,
            max_density_ped_per_m2=20.0,  # far above rho_crit -> clipped to 1
            exit_congestion=100.0,  # far above Q_ref -> clipped to 1
            visibility_m=5.0,
            is_feasible=True,
        )
        r_hi = calculate_ersi(m_high)
        assert r_hi.ersi == 0.0
        assert r_hi.components["detour"].normalized_risk == 1.0
        assert r_hi.components["crowd_density"].normalized_risk == 1.0
        assert r_hi.components["exit_congestion"].normalized_risk == 1.0
        # Verify JSON serialization preserves all metadata
        dumped = json.loads(json.dumps(r_hi.to_dict()))
        assert dumped["config"]["weight_status"] == PROVISIONAL_WEIGHT_STATUS
        assert set(dumped["components"].keys()) == {"detour", "clearance", "crowd_density", "exit_congestion", "visibility"}


class TestDeltaScore:
    def test_01_02_03_04_05_06_07_08_raw_delta_direction_relative_and_units(self) -> None:
        # Positive raw delta, higher-is-better
        d_pos = calculate_delta_score("throughput", 2.0, 2.5, unit="ped/s", directionality=MetricDirection.HIGHER_IS_BETTER)
        assert d_pos.status == DeltaStatus.VALID
        assert d_pos.raw_delta == pytest.approx(0.5)
        assert d_pos.direction_aware_improvement == pytest.approx(0.5)
        assert d_pos.relative_percentage == pytest.approx(25.0)
        assert d_pos.relative_percentage_status == DEFINED
        assert d_pos.unit == "ped/s"

        # Negative raw delta, lower-is-better (e.g. ADE decreased from 1.0 to 0.8 -> improvement +0.2)
        d_neg = calculate_delta_score("ADE", 1.0, 0.8, unit="m", directionality=MetricDirection.LOWER_IS_BETTER)
        assert d_neg.raw_delta == pytest.approx(-0.2)
        assert d_neg.direction_aware_improvement == pytest.approx(0.2)
        assert d_neg.relative_percentage == pytest.approx(-20.0)
        assert d_neg.unit == "m"

        # Zero delta
        d_zero = calculate_delta_score("FDE", 2.0, 2.0, unit="m", directionality=MetricDirection.LOWER_IS_BETTER)
        assert d_zero.raw_delta == pytest.approx(0.0)
        assert d_zero.direction_aware_improvement == pytest.approx(0.0)
        assert d_zero.relative_percentage == pytest.approx(0.0)

        # Zero baseline -> NOT_DEFINED (never divides by zero)
        d_zbase = calculate_delta_score("wall_violations", 0.0, 2.0, unit="count", directionality=MetricDirection.LOWER_IS_BETTER)
        assert d_zbase.status == DeltaStatus.VALID
        assert d_zbase.raw_delta == pytest.approx(2.0)
        assert d_zbase.relative_percentage is None
        assert d_zbase.relative_percentage_status == NOT_DEFINED

    def test_09_multiple_metric_comparisons_without_scalar_collapse(self) -> None:
        e_base = calculate_ersi(_max_risk_measurements())
        e_cand = calculate_ersi(_zero_risk_measurements())
        report = compare_multiple_metrics(
            [
                {"metric_name": "ADE", "baseline_value": 1.08, "candidate_value": 0.99, "unit": "m", "directionality": MetricDirection.LOWER_IS_BETTER},
                {"metric_name": "clearance_time", "baseline_value": 40.0, "candidate_value": 36.0, "unit": "s", "directionality": MetricDirection.LOWER_IS_BETTER},
                {"metric_name": "ERSI", "baseline_ersi": e_base, "candidate_ersi": e_cand},
            ]
        )
        assert report.all_valid is True
        assert set(report.comparisons.keys()) == {"ADE", "clearance_time", "ERSI"}
        assert report.comparisons["ERSI"].raw_delta == pytest.approx(100.0)
        assert report.comparisons["ADE"].direction_aware_improvement == pytest.approx(0.09)

    def test_10_11_12_13_14_ersi_delta_comparability_enforcement(self) -> None:
        m_base = ERSIMeasurements(route_length_m=12.0, shortest_feasible_length_m=10.0, min_clearance_m=0.5, max_density_ped_per_m2=1.0, exit_congestion=5.0, visibility_m=8.0, is_feasible=True)
        m_cand = _zero_risk_measurements()

        e_base = calculate_ersi(m_base)
        e_cand = calculate_ersi(m_cand)
        d_ok = calculate_ersi_delta(e_base, e_cand)
        assert d_ok.status == DeltaStatus.VALID
        assert d_ok.raw_delta == pytest.approx(e_cand.ersi - e_base.ersi)

        # Mismatched formula version
        e_ver = calculate_ersi(m_cand, config=ERSIConfig(formula_version="2.0.0"))
        d_ver = calculate_ersi_delta(e_base, e_ver)
        assert d_ver.status == DeltaStatus.NOT_COMPARABLE
        assert any("formula_version" in r for r in d_ver.invalid_reasons)

        # Mismatched weights
        e_w = calculate_ersi(
            m_cand,
            config=ERSIConfig(weights={"detour": 0.4, "clearance": 0.15, "crowd_density": 0.15, "exit_congestion": 0.15, "visibility": 0.15}),
        )
        d_w = calculate_ersi_delta(e_base, e_w)
        assert d_w.status == DeltaStatus.NOT_COMPARABLE
        assert any("weights" in r for r in d_w.invalid_reasons)

        # Mismatched thresholds
        e_th = calculate_ersi(m_cand, config=ERSIConfig(safe_clearance_m=2.0))
        d_th = calculate_ersi_delta(e_base, e_th)
        assert d_th.status == DeltaStatus.NOT_COMPARABLE
        assert any("thresholds" in r for r in d_th.invalid_reasons)

        # Invalid or insufficient ERSI results cannot produce ordinary deltas
        e_insuff = calculate_ersi(ERSIMeasurements(route_length_m=10.0, shortest_feasible_length_m=10.0))
        d_insuff = calculate_ersi_delta(e_base, e_insuff)
        assert d_insuff.status == DeltaStatus.NOT_COMPARABLE
        assert d_insuff.raw_delta is None

        e_inf = calculate_ersi(ERSIMeasurements(is_feasible=False))
        d_inf = calculate_ersi_delta(e_inf, e_cand)
        assert d_inf.status == DeltaStatus.NOT_COMPARABLE
        assert d_inf.raw_delta is None


class TestERSIAndDeltaIntegration:
    def test_route_checks_feed_ersi_feasibility_and_existing_metrics_unaffected(self) -> None:
        # Path passing cleanly around obstacle (5, 3, 7, 5) to exit (10, 4) with step lengths <= 5.0m
        good_path = [(1.0, 1.0), (4.5, 1.0), (8.0, 1.5), (9.5, 3.8)]
        res_ok = evaluate_route_ersi(
            good_path,
            shortest_feasible_length_m=9.0,
            min_clearance_m=0.8,
            max_density_ped_per_m2=1.0,
            exit_congestion=4.0,
            visibility_m=9.0,
            world_bounds=(0.0, 0.0, 10.0, 8.0),
            obstacles=[(5.0, 3.0, 7.0, 5.0)],
            target_exit=(10.0, 4.0),
        )
        assert res_ok.status == ERSIStatus.FEASIBLE
        assert res_ok.ersi is not None and 0.0 < res_ok.ersi < 100.0
        assert res_ok.provenance["route_checks_total"] == 13
        assert res_ok.provenance["route_checks_failed"] == 0

        # Path cutting straight through obstacle (5, 3, 7, 5) -> RC08_OBSTACLE_INTERSECTION FAIL -> INFEASIBLE
        bad_path = [(2.0, 4.0), (6.0, 4.0), (9.5, 4.0)]
        summary = validate_evacuation_path(
            bad_path,
            world_bounds=(0.0, 0.0, 10.0, 8.0),
            obstacles=[(5.0, 3.0, 7.0, 5.0)],
            target_exit=(10.0, 4.0),
        )
        assert summary.is_valid is False
        res_bad = evaluate_route_ersi(
            bad_path,
            shortest_feasible_length_m=7.5,
            min_clearance_m=0.8,
            max_density_ped_per_m2=1.0,
            exit_congestion=4.0,
            visibility_m=9.0,
            world_bounds=(0.0, 0.0, 10.0, 8.0),
            obstacles=[(5.0, 3.0, 7.0, 5.0)],
            target_exit=(10.0, 4.0),
        )
        assert res_bad.status == ERSIStatus.INFEASIBLE
        assert res_bad.ersi is None
        assert any("RC08_OBSTACLE_INTERSECTION" in r for r in res_bad.reasons)

        # Existing ADE metric unaffected
        assert calculate_ade([(0.0, 0.0), (1.0, 0.0)], [(0.0, 0.0), (1.0, 0.0)]) == 0.0
