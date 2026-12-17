"""Focused tests for optional risk_cap in ERSIConfig and calculate_ersi."""

from __future__ import annotations

import pytest

from genevac.metrics.ersi import ERSIConfig, ERSIMeasurements, ERSIStatus, calculate_ersi


def test_risk_cap_default_identical_to_explicit_one() -> None:
    meas = ERSIMeasurements(
        route_length_m=18.0,
        shortest_feasible_length_m=10.0,  # detour ratio 0.8 > 0.5 -> r_detour = 1.0
        min_clearance_m=0.4,
        max_density_ped_per_m2=1.5,
        exit_congestion=5.0,
        visibility_m=10.0,
        is_feasible=True,
    )
    res_default = calculate_ersi(meas, config=ERSIConfig())
    res_cap1 = calculate_ersi(meas, config=ERSIConfig(risk_cap=1.0))

    assert res_default.status == ERSIStatus.FEASIBLE
    assert res_cap1.status == ERSIStatus.FEASIBLE
    assert res_default.ersi == 0.0
    assert res_cap1.ersi == res_default.ersi
    assert res_cap1.config.to_dict()["risk_cap"] == 1.0


def test_risk_cap_below_one_prevents_zero_collapse() -> None:
    meas = ERSIMeasurements(
        route_length_m=20.0,
        shortest_feasible_length_m=10.0,  # raw r_detour = 1.0
        min_clearance_m=0.8,
        max_density_ped_per_m2=1.0,
        exit_congestion=4.0,
        visibility_m=10.0,
        is_feasible=True,
    )
    cfg = ERSIConfig(risk_cap=0.95)
    res = calculate_ersi(meas, config=cfg)

    assert res.status == ERSIStatus.FEASIBLE
    assert res.ersi is not None and res.ersi > 0.0
    assert res.components["detour"].normalized_risk == pytest.approx(0.95)
    assert res.components["detour"].safety_factor == pytest.approx(0.05)
    assert cfg.to_dict()["risk_cap"] == pytest.approx(0.95)


@pytest.mark.parametrize("bad_cap", [0.0, -0.1, 1.01, float("nan"), float("inf")])
def test_risk_cap_validation_rejects_out_of_range(bad_cap: float) -> None:
    with pytest.raises(ValueError, match="risk_cap"):
        ERSIConfig(risk_cap=bad_cap)
