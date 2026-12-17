"""Simulator-referenced 4-component ERSI weight fitting with Leave-One-Family-Out (LOFO).

Uses pooled runs for N in {20, 32, 40} from results/ersi_calibration/runs.csv.
Grid-searches non-negative 4-component weights summing to 1.0 (step 0.05).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_CSV = PROJECT_ROOT / "results" / "ersi_calibration" / "runs.csv"
OUT_CSV = PROJECT_ROOT / "results" / "ersi_calibration" / "weight_fit.csv"
OUT_MD = PROJECT_ROOT / "results" / "ersi_calibration" / "weight_fit.md"

RISK_COLS = ["r_detour", "r_clearance", "r_crowd_density", "r_exit_congestion"]
COMP_NAMES = ["detour", "clearance", "crowd_density", "exit_congestion"]
FAMS = ["open_hall", "bottleneck", "corridor_network", "multi_room"]
POOLED_NS = (20, 32, 40)


def build_weight_grid(step_units: int = 20) -> np.ndarray:
    """All non-negative 4-vectors with step 1/step_units summing to 1.0."""
    weights: List[Tuple[float, float, float, float]] = []
    for a in range(step_units + 1):
        for b in range(step_units + 1 - a):
            for c in range(step_units + 1 - a - b):
                d = step_units - a - b - c
                weights.append((a / step_units, b / step_units, c / step_units, d / step_units))
    return np.asarray(weights, dtype=float)


def ersi_matrix(R: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Compute ERSI scores (n_runs, n_weights) from R (n_runs, 4) and W (n_weights, 4)."""
    one_minus_r = np.clip(1.0 - R, 0.0, 1.0)
    # Handle 0**0 = 1 cleanly: log(1-r) where w>0, or direct power
    # Using broadcasting: (n_runs, 1, 4) ** (1, n_weights, 4)
    return 100.0 * np.prod(one_minus_r[:, None, :] ** W[None, :, :], axis=2)


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return float("nan")
    val = float(spearmanr(x, y).statistic)
    return val


def fit_best_weights(
    R: np.ndarray,
    y: np.ndarray,
    W: np.ndarray,
    maximize_positive: bool,
) -> Tuple[np.ndarray, float]:
    scores = ersi_matrix(R, W)  # (n_runs, n_weights)
    best_idx = -1
    best_obj = -float("inf")
    best_rho = float("nan")
    for j in range(W.shape[0]):
        rho = safe_spearman(scores[:, j], y)
        if not math.isfinite(rho):
            continue
        obj = rho if maximize_positive else -rho
        if obj > best_obj + 1e-12:
            best_obj = obj
            best_idx = j
            best_rho = rho
    if best_idx < 0:
        return np.full(4, 0.25), float("nan")
    return W[best_idx], best_rho


def main() -> None:
    df = pd.read_csv(RUNS_CSV)
    df = df[df["N"].isin(POOLED_NS)].copy().reset_index(drop=True)
    df["clearance_per_N"] = df["clearance_time_s"].astype(float) / df["N"].astype(float)

    W = build_weight_grid(20)  # 1771 combinations, step 0.05
    w_eq = np.full(4, 0.25)

    R_all = df[RISK_COLS].to_numpy(float)
    targets = [
        ("completion_rate", df["completion_rate"].to_numpy(float), True),
        ("clearance_time_s_per_N", df["clearance_per_N"].to_numpy(float), False),
    ]

    rows: List[Dict[str, Any]] = []

    for target_name, y_all, max_pos in targets:
        # 1. Pooled fit across all 4 families (for reference)
        w_pool, rho_pool_fit = fit_best_weights(R_all, y_all, W, max_pos)
        rho_pool_eq = safe_spearman(ersi_matrix(R_all, w_eq[None, :])[:, 0], y_all)
        rows.append({
            "target": target_name,
            "fold": "pooled_all_4",
            "held_out_family": "NONE",
            "train_runs": len(df),
            "test_runs": len(df),
            "w_detour": round(float(w_pool[0]), 2),
            "w_clearance": round(float(w_pool[1]), 2),
            "w_crowd_density": round(float(w_pool[2]), 2),
            "w_exit_congestion": round(float(w_pool[3]), 2),
            "train_spearman": round(rho_pool_fit, 4) if math.isfinite(rho_pool_fit) else "",
            "test_spearman_fit": round(rho_pool_fit, 4) if math.isfinite(rho_pool_fit) else "",
            "test_spearman_equal_w": round(rho_pool_eq, 4) if math.isfinite(rho_pool_eq) else "",
        })

        # 2. Leave-One-Family-Out (LOFO)
        for held_fam in FAMS:
            mask_test = (df["family"] == held_fam).to_numpy()
            mask_train = ~mask_test
            w_fit, rho_train = fit_best_weights(R_all[mask_train], y_all[mask_train], W, max_pos)
            rho_test_fit = safe_spearman(ersi_matrix(R_all[mask_test], w_fit[None, :])[:, 0], y_all[mask_test])
            rho_test_eq = safe_spearman(ersi_matrix(R_all[mask_test], w_eq[None, :])[:, 0], y_all[mask_test])
            rows.append({
                "target": target_name,
                "fold": f"lofo_holdout_{held_fam}",
                "held_out_family": held_fam,
                "train_runs": int(mask_train.sum()),
                "test_runs": int(mask_test.sum()),
                "w_detour": round(float(w_fit[0]), 2),
                "w_clearance": round(float(w_fit[1]), 2),
                "w_crowd_density": round(float(w_fit[2]), 2),
                "w_exit_congestion": round(float(w_fit[3]), 2),
                "train_spearman": round(rho_train, 4) if math.isfinite(rho_train) else "",
                "test_spearman_fit": round(rho_test_fit, 4) if math.isfinite(rho_test_fit) else "",
                "test_spearman_equal_w": round(rho_test_eq, 4) if math.isfinite(rho_test_eq) else "",
            })

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Write concise markdown report
    md_lines = [
        "# ERSI Weight Fitting (Simulator-Referenced)",
        "",
        "> **Note:** This is a **simulator-referenced fit, not empirical calibration**.",
        "> Weights are fit against Social Force Model (SFM) simulation outputs (`N in {20, 32, 40}`, 120 pooled runs), not real-world evacuation ground truth.",
        "",
        "## Method",
        "- Grid search over all 1,771 non-negative 4-component weight vectors summing to 1.0 (step `0.05`).",
        "- Targets: Spearman correlation of ERSI with `completion_rate` (higher is better, positive correlation desired) and `clearance_time_s / N` (lower is better, negative correlation desired).",
        "- Validation: Leave-One-Family-Out (LOFO) — fit on 3 families (90 runs), evaluate on the held-out 4th family (30 runs), compared against equal weights `(0.25, 0.25, 0.25, 0.25)`.",
        "",
        "## Results",
        "",
        "| Target | Fold | Fitted Weights `(detour, clearance, density, exit_q)` | Train Spearman | Held-Out Fit Spearman | Held-Out Equal-W Spearman |",
        "|---|---|---|---:|---:|---:|",
    ]
    for r in rows:
        w_str = f"({r['w_detour']:.2f}, {r['w_clearance']:.2f}, {r['w_crowd_density']:.2f}, {r['w_exit_congestion']:.2f})"
        tr = f"{r['train_spearman']}" if r["train_spearman"] != "" else "NaN (constant)"
        tf = f"{r['test_spearman_fit']}" if r["test_spearman_fit"] != "" else "NaN (constant)"
        te = f"{r['test_spearman_equal_w']}" if r["test_spearman_equal_w"] != "" else "NaN (constant)"
        md_lines.append(f"| `{r['target']}` | `{r['fold']}` | `{w_str}` | {tr} | {tf} | {te} |")

    OUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"SAVED: {OUT_CSV} ({len(rows)} rows) and {OUT_MD}")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
