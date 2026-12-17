"""4-component ERSI weight/threshold sensitivity on results/ersi_calibration/runs.csv.

Adapted from scripts/ersi_sensitivity.py for 4 components (no visibility),
evaluated separately for each population N.
"""

from __future__ import annotations

import csv
import itertools
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_CSV = PROJECT_ROOT / "results" / "ersi_calibration" / "runs.csv"
OUT_CSV = PROJECT_ROOT / "results" / "ersi_calibration" / "sensitivity.csv"

BASE = dict(dmax=0.5, csafe=1.0, rho=4.0, q=20.0)
NAMES = ["detour", "clearance", "crowd_density", "exit_congestion"]
FAMS = ["open_hall", "bottleneck", "corridor_network", "multi_room"]


def _clip01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)


def compute_risks(d: pd.DataFrame, th: Dict[str, float]) -> np.ndarray:
    return np.stack(
        [
            _clip01((d["route_length_m"].to_numpy(float) / d["shortest_feasible_length_m"].to_numpy(float) - 1.0) / th["dmax"]),
            _clip01(1.0 - d["min_clearance_m"].to_numpy(float) / th["csafe"]),
            _clip01(d["max_density_ped_per_m2"].to_numpy(float) / th["rho"]),
            _clip01(d["exit_congestion"].to_numpy(float) / th["q"]),
        ],
        axis=1,
    )


def compute_ersi(R: np.ndarray, w: np.ndarray) -> np.ndarray:
    return 100.0 * np.prod((1.0 - R) ** w, axis=1)


def order_desc(s: pd.Series) -> List[str]:
    return list(s.sort_values(ascending=False).index)


def main() -> None:
    df_all = pd.read_csv(RUNS_CSV)
    w0 = np.full(4, 0.25)
    pairs = list(itertools.combinations(FAMS, 2))
    out_rows: List[Dict[str, Any]] = []

    rng = np.random.default_rng(0)

    for n_val in sorted(df_all["N"].unique()):
        df = df_all[df_all["N"] == n_val].reset_index(drop=True)
        R0 = compute_risks(df, BASE)
        base_scores = compute_ersi(R0, w0)
        max_diff = float(np.abs(base_scores - df["ersi_score"].to_numpy(float)).max())

        def fam_means(scores: np.ndarray) -> pd.Series:
            return pd.Series(scores).groupby(df["family"].to_numpy()).mean().reindex(FAMS)

        base = fam_means(base_scores)
        base_order = order_desc(base)
        print(f"\n=== N={n_val} (max abs diff vs stored={max_diff:.6f}) ===")
        print("Baseline ERSI by family:", {k: round(float(v), 2) for k, v in base.items()})
        print("Baseline ranking (safest first):", base_order)

        studies = [
            ("dirichlet_alpha_1", [(R0, w) for w in rng.dirichlet(np.full(4, 1.0), 1000)]),
            ("dirichlet_alpha_5", [(R0, w) for w in rng.dirichlet(np.full(4, 5.0), 1000)]),
        ]

        th_draws = []
        for _ in range(1000):
            th = dict(
                dmax=float(rng.uniform(0.25, 1.0)),
                csafe=float(rng.uniform(0.5, 1.5)),
                rho=float(rng.uniform(3.0, 6.0)),
                q=float(rng.uniform(10.0, 30.0)),
            )
            th_draws.append((compute_risks(df, th), w0))
        studies.append(("random_thresholds", th_draws))

        joint_draws = []
        for _ in range(1000):
            th = dict(
                dmax=float(rng.uniform(0.25, 1.0)),
                csafe=float(rng.uniform(0.5, 1.5)),
                rho=float(rng.uniform(3.0, 6.0)),
                q=float(rng.uniform(10.0, 30.0)),
            )
            joint_draws.append((compute_risks(df, th), rng.dirichlet(np.full(4, 5.0))))
        studies.append(("joint_alpha5_thresholds", joint_draws))

        for label, draws in studies:
            taus: List[float] = []
            worst_ok: List[bool] = []
            pair_ok: Dict[tuple[str, str], int] = {p: 0 for p in pairs}
            for R, w in draws:
                s = fam_means(compute_ersi(R, w))
                taus.append(float(kendalltau(base.to_numpy(), s.to_numpy()).statistic))
                worst_ok.append(order_desc(s)[-1] == base_order[-1])
                for a, b in pairs:
                    pair_ok[(a, b)] += int((s[a] > s[b]) == (base[a] > base[b]))

            n_draws = len(draws)
            tau_med = float(np.nanmedian(taus))
            tau_p05 = float(np.nanpercentile(taus, 5))
            worst_pct = 100.0 * float(np.mean(worst_ok))
            print(
                f"  [{label}] tau_med={tau_med:.3f} tau_p05={tau_p05:.3f} "
                f"worst_unchanged={worst_pct:.1f}%"
            )
            row: Dict[str, Any] = {
                "N": int(n_val),
                "study": label,
                "draws": n_draws,
                "baseline_ranking": " > ".join(base_order),
                "baseline_worst_layout": base_order[-1],
                "kendall_tau_median": round(tau_med, 4),
                "kendall_tau_p05": round(tau_p05, 4),
                "worst_unchanged_pct": round(worst_pct, 2),
            }
            for a, b in pairs:
                row[f"pair_{a}_vs_{b}_pct"] = round(100.0 * pair_ok[(a, b)] / n_draws, 2)
            out_rows.append(row)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"\nSAVED: {OUT_CSV} ({len(out_rows)} rows)")


if __name__ == "__main__":
    main()
