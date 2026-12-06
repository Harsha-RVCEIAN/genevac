"""Phase 6C focused tests: Experimental Delta Score validation & consistency audit."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


def _load_phase6c_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_phase6c_final_validation.py"
    spec = importlib.util.spec_from_file_location("_phase6c_final_validation", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestPhase6CFinalValidation:
    def test_route_delta_validation_and_comparability(self) -> None:
        mod = _load_phase6c_module()
        route = mod.build_delta_route_comparison()
        assert route["reconstruction_verification"]["exact_match_within_1e_12"] is True

        comps = route["multi_metric_delta"]["comparisons"]
        assert comps["ERSI"]["status"] == "VALID"
        assert comps["ERSI"]["raw_delta"] == pytest.approx(19.914120347686875, rel=1e-9)
        assert comps["ERSI"]["direction_aware_improvement"] == pytest.approx(19.914120347686875, rel=1e-9)
        assert comps["route_length"]["raw_delta"] > 0.0
        assert comps["route_length"]["direction_aware_improvement"] < 0.0
        assert comps["min_clearance"]["raw_delta"] == pytest.approx(1.3, rel=1e-9)
        assert comps["max_local_density"]["raw_delta"] == pytest.approx(-0.4375, rel=1e-9)
        assert comps["exit_congestion"]["relative_percentage"] is None
        assert comps["exit_congestion"]["relative_percentage_status"] == "NOT_DEFINED"

        ce = route["comparability_enforcement"]
        for key in (
            "missing_visibility_vs_route_a",
            "mismatched_formula_version",
            "mismatched_weights",
            "mismatched_thresholds",
            "mismatched_protocol",
            "mismatched_units",
        ):
            assert ce[key]["status"] == "NOT_COMPARABLE"
            assert ce[key]["raw_delta"] is None

    def test_paired_crowd_delta_validation(self) -> None:
        mod = _load_phase6c_module()
        crowd = mod.build_delta_crowd_comparison()
        v = crowd["verification"]
        assert v["all_6_seeds_ersi_decreased_N32_vs_N4"] is True
        assert v["all_6_seeds_evac_time_increased_N32_vs_N4"] is True
        assert v["all_6_seeds_density_increased_N32_vs_N4"] is True
        assert v["all_6_seeds_exit_queue_increased_N32_vs_N4"] is True
        assert v["all_6_seeds_collisions_increased_N32_vs_N4"] is True
        assert v["zero_baseline_collision_seeds_marked_not_defined"] is True
        assert v["mismatched_threshold_returns_not_comparable"] is True

        p32 = crowd["primary_comparison_N32_vs_N4"]
        assert p32["max_ersi_json_rounding_discrepancy"] == 0.0
        ersi_stats = p32["paired_summaries"]["ERSI"]["raw_delta_stats"]
        assert ersi_stats["count"] == 6
        assert ersi_stats["mean"] < -15.0
        assert ersi_stats["min"] < ersi_stats["max"] < 0.0

        # Ensure paired relative % mean is tracked separately from group-mean % change
        rp = p32["paired_summaries"]["peak_route_density"]["relative_percentage_paired_summary"]
        assert rp["stats_over_defined_seeds_only"]["mean"] != rp["group_mean_percentage_change_for_reference_only"]

    def test_clearance_delta_validation_and_infeasible_gating(self) -> None:
        mod = _load_phase6c_module()
        clr = mod.build_delta_clearance_comparison()
        assert clr["reconstruction_verification"]["exact_match"] is True
        v = clr["verification"]
        assert v["moderate_vs_wide_ersi_decreased"] is True
        assert v["tight_vs_wide_ersi_decreased_more_than_moderate"] is True
        assert v["infeasible_retains_infeasible_status"] is True
        assert v["infeasible_vs_wide_not_comparable"] is True
        assert v["zero_baseline_clearance_risk_pct_not_defined"] is True

        inf = clr["comparisons"]["infeasible_0.00m_vs_wide_1.20m"]["ERSI"]
        assert inf["status"] == "NOT_COMPARABLE"
        assert inf["raw_delta"] is None

    def test_consistency_audit_and_persisted_phase6c_reports(self) -> None:
        rep_dir = Path("data/processed/real_world/reports/phase6c_final_validation")
        expected_files = (
            "phase6c_evidence_inventory.json",
            "phase6c_delta_route_comparison.json",
            "phase6c_delta_crowd_comparison.json",
            "phase6c_delta_clearance_comparison.json",
            "phase6c_consistency_audit.json",
            "phase6c_final_validation_report.md",
            "phase6_completion_report.md",
        )
        for fname in expected_files:
            assert (rep_dir / fname).exists(), f"Missing Phase 6C report: {fname}"

        audit = json.loads((rep_dir / "phase6c_consistency_audit.json").read_text(encoding="utf-8"))
        assert audit["all_core_integrity_checks_passed"] is True
        assert audit["critical_scientific_or_mathematical_inconsistencies_count"] == 0
        assert audit["seed42_phase6_vs_phase6b_mismatches"] == []

        comp_md = (rep_dir / "phase6_completion_report.md").read_text(encoding="utf-8")
        assert "PARTIALLY SUPPORTED" in comp_md
        assert "PROVISIONAL_NOT_EMPIRICALLY_CALIBRATED" in comp_md
        assert "BLOCKED" in comp_md
