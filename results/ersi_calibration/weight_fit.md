# ERSI Weight Fitting (Simulator-Referenced)

> **Note:** This is a **simulator-referenced fit, not empirical calibration**.
> Weights are fit against Social Force Model (SFM) simulation outputs (`N in {20, 32, 40}`, 120 pooled runs), not real-world evacuation ground truth.

## Method
- Grid search over all 1,771 non-negative 4-component weight vectors summing to 1.0 (step `0.05`).
- Targets: Spearman correlation of ERSI with `completion_rate` (higher is better, positive correlation desired) and `clearance_time_s / N` (lower is better, negative correlation desired).
- Validation: Leave-One-Family-Out (LOFO) — fit on 3 families (90 runs), evaluate on the held-out 4th family (30 runs), compared against equal weights `(0.25, 0.25, 0.25, 0.25)`.

## Results

| Target | Fold | Fitted Weights `(detour, clearance, density, exit_q)` | Train Spearman | Held-Out Fit Spearman | Held-Out Equal-W Spearman |
|---|---|---|---:|---:|---:|
| `completion_rate` | `pooled_all_4` | `(0.00, 0.55, 0.45, 0.00)` | 0.4951 | 0.4951 | 0.0567 |
| `completion_rate` | `lofo_holdout_open_hall` | `(0.00, 1.00, 0.00, 0.00)` | 0.5395 | NaN (constant) | NaN (constant) |
| `completion_rate` | `lofo_holdout_bottleneck` | `(0.00, 0.00, 1.00, 0.00)` | 0.1383 | 0.4174 | 0.4076 |
| `completion_rate` | `lofo_holdout_corridor_network` | `(0.00, 0.55, 0.45, 0.00)` | 0.5296 | NaN (constant) | NaN (constant) |
| `completion_rate` | `lofo_holdout_multi_room` | `(0.00, 0.30, 0.70, 0.00)` | 0.5432 | 0.0687 | NaN (constant) |
| `clearance_time_s_per_N` | `pooled_all_4` | `(0.00, 1.00, 0.00, 0.00)` | -0.5717 | -0.5717 | -0.0922 |
| `clearance_time_s_per_N` | `lofo_holdout_open_hall` | `(0.00, 1.00, 0.00, 0.00)` | -0.7901 | NaN (constant) | 0.2329 |
| `clearance_time_s_per_N` | `lofo_holdout_bottleneck` | `(0.40, 0.60, 0.00, 0.00)` | -0.3338 | NaN (constant) | 0.089 |
| `clearance_time_s_per_N` | `lofo_holdout_corridor_network` | `(0.00, 1.00, 0.00, 0.00)` | -0.7252 | NaN (constant) | 0.3878 |
| `clearance_time_s_per_N` | `lofo_holdout_multi_room` | `(0.20, 0.80, 0.00, 0.00)` | -0.7645 | NaN (constant) | NaN (constant) |
