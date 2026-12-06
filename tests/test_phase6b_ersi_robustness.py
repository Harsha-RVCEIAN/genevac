"""Phase 6B focused tests: Multi-seed robustness, collision audit, and component sensitivity."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_phase6b_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_phase6b_ersi_robustness.py"
    spec = importlib.util.spec_from_file_location("_phase6b_ersi_robustness", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestPhase6BERSIRobustness:
    def test_exp2_isolated_exit_congestion_honestly_blocked(self) -> None:
        mod = _load_phase6b_module()
        exp2 = mod.run_exp2_isolated_exit_congestion()
        assert exp2["simulator_isolation_status"] == "BLOCKED"

    def test_exp4_one_at_a_time_component_sensitivity_exact(self) -> None:
        mod = _load_phase6b_module()
        exp4 = mod.run_exp4_component_sensitivity()
        assert exp4["all_points_match_analytical_formula"] is True
        assert set(exp4["sweeps"].keys()) == {"detour", "clearance", "crowd_density", "exit_congestion", "visibility"}
        for comp_data in exp4["sweeps"].values():
            assert comp_data["zero_absorbing_at_max_risk"] is True

    def test_phase6b_reports_persisted_with_24_multiseed_runs(self) -> None:
        import json

        rep_dir = Path("data/processed/real_world/reports/phase6b_ersi_robustness")
        exp1 = json.loads((rep_dir / "phase6b_exp1_multiseed_robustness.json").read_text(encoding="utf-8"))
        assert exp1["total_simulations"] == 24
        assert exp1["direction_consistency"]["mean_strictly_monotonic_decreasing"] is True
        assert exp1["direction_consistency"]["n32_lower_than_n4_seeds_count"] == 6

        exp3 = json.loads((rep_dir / "phase6b_exp3_collision_audit.json").read_text(encoding="utf-8"))
        assert exp3["sfm_py_findings"]["repeated_observations_counted_multiple_times"] is True
        assert exp3["crowd_py_findings"]["counts_collisions"] is False
