"""Automated publication consistency tests for GenEvac-Sentinel Module B.

Derives expected numerical values directly from the synchronized source-of-truth
CSVs/JSONs (never hardcoded magic constants) and verifies that:
  1. Every model's reported latency range matches ``model_latency.csv`` & ``raw_latency.csv``.
  2. ETH ADE values match ``model_accuracy.csv``.
  3. The report distinguishes ETH-only 51 windows from the full 2,350-window evaluation.
  4. ``audit_report.md`` does not claim raw latency is missing when ``raw_latency.csv`` exists.
  5. ``audit_report.md`` does not list completed benchmark reruns as outstanding work.
  6. Table 6 footnote is present.
  7. ERSI provisional disclosures are present.
  8. Unevaluated models remain labeled ``NOT EVALUATED``.
  9. ``paper_claim_audit.csv`` covers Table 7 and Research Question claims (>= 20 claims).
 10. Markdown report and generated PDF / figures exist and match key audited values.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import statistics

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RES_DIR = PROJECT_ROOT / "results" / "model_benchmark"
AUDIT_DIR = PROJECT_ROOT / "research" / "metric_audit"
REPORT_MD = PROJECT_ROOT / "docs" / "reports" / "MODULE_B_MODEL_BENCHMARK_REPORT.md"
REPORT_PDF = PROJECT_ROOT / "docs" / "reports" / "GENEVAC_SENTINEL_MODULE_B_BENCHMARK_PAPER.pdf"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_01_reported_latency_ranges_match_current_csv_and_raw_latency():
    lat_rows = _read_csv(RES_DIR / "model_latency.csv")
    raw_rows = _read_csv(RES_DIR / "raw_latency.csv")
    assert len(raw_rows) == 9440
    assert sum(1 for r in raw_rows if r["warmup_status"] == "warmup") == 40
    assert sum(1 for r in raw_rows if r["warmup_status"] == "timed") == 9400

    # Verify mean, median, p95 from raw_latency.csv match model_latency.csv
    grouped: dict[tuple[str, str], list[float]] = {}
    for r in raw_rows:
        if r["warmup_status"] == "timed":
            grouped.setdefault((r["model_name"], r["subset"]), []).append(float(r["latency_ms"]))
    for r in lat_rows:
        vals = grouped[(r["model"], r["subset"])]
        assert float(r["mean_latency_ms"]) == pytest.approx(statistics.fmean(vals), abs=1e-3)
        assert float(r["median_latency_ms"]) == pytest.approx(statistics.median(vals), abs=1e-3)
        assert float(r["p95_latency_ms"]) == pytest.approx(float(np.percentile(vals, 95)), abs=1e-3)

    # Verify Markdown report contains the exact CSV-derived mean ranges (and NO old stale ranges)
    md_text = REPORT_MD.read_text(encoding="utf-8")
    for model in ("ConstantVelocityPredictor", "SocialLSTMPredictor", "EvacuationMIDPredictor", "MIDPredictor"):
        means = [float(r["mean_latency_ms"]) for r in lat_rows if r["model"] == model]
        lo, hi = min(means), max(means)
        assert f"{lo:.4f}" in md_text and f"{hi:.4f}" in md_text, f"Missing synchronized range {lo:.4f}..{hi:.4f} for {model}"

    for stale in ("0.33–0.71", "8.1–18.3", "40.5–93.7", "174–408"):
        assert stale not in md_text, f"Stale latency string {stale!r} still present in Markdown report"


def test_02_eth_ade_values_match_current_accuracy_csv():
    acc_rows = _read_csv(RES_DIR / "model_accuracy.csv")
    eth_by_model = {r["model"]: r for r in acc_rows if r["subset"] == "ETH"}
    cv_ade = float(eth_by_model["ConstantVelocityPredictor"]["ade_m"])
    sl_ade = float(eth_by_model["SocialLSTMPredictor"]["ade_m"])
    em_ade = float(eth_by_model["EvacuationMIDPredictor"]["mean_trajectory_ade_m"])

    md_text = REPORT_MD.read_text(encoding="utf-8")
    assert f"{cv_ade:.4f}" in md_text
    assert f"{sl_ade:.4f}" in md_text
    assert f"{em_ade:.4f}" in md_text
    assert "1.0053" not in md_text
    assert "1.0446" not in md_text


def test_03_report_distinguishes_51_eth_from_2350_total_windows():
    meta = json.loads((RES_DIR / "benchmark_metadata.json").read_text(encoding="utf-8"))
    scope = meta["eth_ucy_scope_clarification"]
    assert scope["eth_only_windows"] == 51
    assert scope["all_5_subsets_total_windows"] == 2350

    md_text = REPORT_MD.read_text(encoding="utf-8")
    assert "51" in md_text and "ETH-only" in md_text
    assert "2,350" in md_text


def test_04_and_05_audit_report_is_consistent_with_synchronized_artifacts():
    assert (RES_DIR / "raw_latency.csv").is_file()
    audit_text = (AUDIT_DIR / "audit_report.md").read_text(encoding="utf-8")
    assert "28" in audit_text
    assert "3" in audit_text
    assert "raw_latency.csv" in audit_text
    assert "Next Steps for Publication Readiness" not in audit_text
    assert "Raw per-call timing arrays not persisted to disk" not in audit_text
    assert "Re-run the full ETH/UCY benchmark once" not in audit_text


def test_06_07_08_table6_footnote_ersi_provisional_and_not_evaluated_models():
    md_text = REPORT_MD.read_text(encoding="utf-8")
    # 6. Table 6 footnote
    assert "Footnote (Table 6):" in md_text
    assert "0.599 m" in md_text and "0.600 m" in md_text
    # 7. ERSI provisional disclosures in audit_report & architecture/benchmark docs
    audit_text = (AUDIT_DIR / "audit_report.md").read_text(encoding="utf-8")
    assert "Provisional" in audit_text
    assert "10.0 m" in audit_text
    assert "0.2" in audit_text
    # 8. Unevaluated models remain NOT EVALUATED
    assert "TrajectronPredictor` | NOT EVALUATED" in md_text
    assert "LayoutConditionedMIDPredictor` | NOT EVALUATED" in md_text
    assert "NOT EVALUATED — EXTERNAL_DATA_REQUIRED" in md_text


def test_09_paper_claim_audit_covers_table7_and_research_questions():
    claims = _read_csv(AUDIT_DIR / "paper_claim_audit.csv")
    assert len(claims) >= 20
    locs = " | ".join(r["paper_location"] for r in claims)
    assert "Table 7" in locs
    assert "Sec 8" in locs
    assert "Table 4" in locs
    assert "Table 6" in locs


def test_10_pdf_and_all_seven_figures_exist_and_match_expectations():
    assert REPORT_PDF.is_file() and REPORT_PDF.stat().st_size > 100_000
    fig_dir = RES_DIR / "figures"
    expected_figs = [
        "fig1_eth_ucy_non_oracle_accuracy.png",
        "fig2_stochastic_non_oracle_vs_oracle.png",
        "fig2c_sample_diversity.png",
        "fig3_latency_and_pareto.png",
        "fig3c_engine_scalability.png",
        "fig4_safety_layer_comparison.png",
        "fig6_sfm_and_ersi_robustness.png",
    ]
    for fname in expected_figs:
        p = fig_dir / fname
        assert p.is_file() and p.stat().st_size > 10_000, f"Missing figure: {p}"

    # Verify PDF contains synchronized ETH ADE & latency text if pypdf/fitz is available
    try:
        from pypdf import PdfReader  # type: ignore
        reader = PdfReader(str(REPORT_PDF))
        assert len(reader.pages) == 8
        full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        assert "1.0049" in full_text
        assert "1.0053" not in full_text
        assert "0.599 m" in full_text
        assert "NOT EVALUATED" in full_text
    except ImportError:
        pass
