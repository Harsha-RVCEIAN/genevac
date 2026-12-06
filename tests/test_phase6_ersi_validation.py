"""Phase 6 controlled experimental validation tests for ERSI and Delta Score."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_phase6_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_phase6_ersi_delta_validation.py"
    spec = importlib.util.spec_from_file_location("_phase6_ersi_validation", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestPhase6ERSIExperimentalValidation:
    def test_experiment_1_controlled_route_comparison(self) -> None:
        mod = _load_phase6_module()
        exp1 = mod.run_experiment_1_route_comparison()
        assert exp1["finding"]["shortest_route_is_safest"] is False
        assert exp1["finding"]["route_b_ersi"] > exp1["finding"]["route_a_ersi"]
        assert exp1["finding"]["delta_ersi_b_minus_a"] > 0.0
        assert exp1["finding"]["missing_visibility_status"] == "INSUFFICIENT_DATA"

    def test_experiment_2_obstacle_and_clearance_sensitivity(self) -> None:
        mod = _load_phase6_module()
        exp2 = mod.run_experiment_2_clearance_sensitivity()
        v = exp2["verification"]
        assert v["clearance_risk_monotonically_increases"] is True
        assert v["ersi_monotonically_decreases"] is True
        assert v["infeasible_route_has_no_numeric_ersi"] is True
        assert v["delta_against_infeasible_is_not_comparable"] is True

    def test_experiment_3_crowd_density_sensitivity(self) -> None:
        mod = _load_phase6_module()
        exp3 = mod.run_experiment_3_crowd_density_sensitivity()
        v = exp3["verification"]
        assert v["density_increases_from_N4_to_N32"] is True
        assert v["exit_queue_increases_from_N4_to_N32"] is True
        assert v["ersi_decreases_from_N4_to_N32"] is True
        ersis = [r["ersi"] for r in exp3["population_runs"]]
        assert ersis[0] > ersis[1] > ersis[2] > ersis[3]
