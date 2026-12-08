# GenEvac-Sentinel Module B — Verified Metric Formula Reference

**Scope:** Local `harsha` branch (`17827b8` + verified local changes). Every formula below was verified directly against source code and independent first-principles recalculation.

---

## 1. Trajectory Prediction Metrics (`src/genevac/metrics/trajectory.py`, `src/genevac/prediction/evaluation.py`)

### 1.1 Average Displacement Error (ADE)
- **Function:** `calculate_ade(ground_truth, predicted)`
- **Formula:**
  $$\mathrm{ADE} = \frac{1}{T} \sum_{t=1}^{T} \sqrt{(\hat{x}_t - x_t)^2 + (\hat{y}_t - y_t)^2}$$
- **Units & Aggregation:** Meters (`m`). Computed per prediction window across `T` timestamp-aligned future steps, then averaged via arithmetic mean (`statistics.fmean`) across all evaluated windows (`macro mean`).
- **Missing / Invalid Data Policy:** Raises `ValueError` on empty sequences, mismatched lengths, or non-finite coordinates. In `PredictionEvaluator`, failed/unaligned samples are counted explicitly in `failed_samples` / `skipped_samples` and never silently coerced to `0.0`.

### 1.2 Final Displacement Error (FDE)
- **Function:** `calculate_fde(ground_truth, predicted)`
- **Formula:**
  $$\mathrm{FDE} = \sqrt{(\hat{x}_T - x_T)^2 + (\hat{y}_T - y_T)^2}$$
- **Units & Aggregation:** Meters (`m`). Error at the final aligned horizon step `T`, then arithmetic mean across evaluated windows.

### 1.3 Stochastic Evaluation (`K = 20`, strictly separated non-oracle vs. oracle)
- **Mean-Trajectory ADE / FDE:** Pointwise average trajectory $\bar{p}_t = \frac{1}{K}\sum_{k=1}^{K} \hat{p}_{k,t}$, scored via `ADE(gt, p_bar)` / `FDE(gt, p_bar)`.
- **Mean-of-K ADE / FDE:** $\frac{1}{K}\sum_{k=1}^{K} \mathrm{ADE}(\text{sample}_k, \text{gt})$ — expected single-draw error.
- **Oracle Best-of-K ADE / FDE (`minADE@K` / `minFDE@K`):** $\min_{k=1..K} \mathrm{ADE}(\text{sample}_k, \text{gt})$ — hindsight oracle lower bound; **strictly labeled as Oracle and never reported as ordinary prediction accuracy**.
- **Sample Diversity:**
  $$\mathrm{Diversity} = \frac{2}{K(K-1)} \sum_{1 \le i < j \le K} \left(\frac{1}{T}\sum_{t=1}^{T} \|\hat{p}_{i,t} - \hat{p}_{j,t}\|_2\right)$$
- **Coverage:** $\mathrm{clip}(\text{matched\_count} / \text{expected\_count}, 0, 1)$, returning `NaN` when `expected_count == 0`.

---

## 2. Computational Performance Metrics

- **Mean / Median / P95 Inference Latency (`ms`):** Measured with `time.perf_counter()` around `predict()` / `predict_samples()` only (checkpoint loading and `tracemalloc` excluded from timed loop; `2` warm-up calls excluded; `batch_size = 1`, `device = cpu`, Intel 22-core). `P95` uses linear interpolation (`numpy.percentile(..., 95)`).
- **Parameter Count & Checkpoint Size:** Exact `sum(p.numel())` across PyTorch parameters and `Path.stat().st_size / 1024.0` (`KB`).
- **Simulation Scalability (`ms/step`):** `engine_only_wall_ms / 40` across `N = 10, 25, 50` on `building_main`.

---

## 3. Safety Post-Processing Metrics (`src/genevac/prediction/mid_safety_metrics.py`, `safety.py`)

Measured **both before (raw) and after (corrected)** `CollisionAvoidanceSafetyLayer`, without mutating authoritative simulation state:
- **Wall / Obstacle Violations:** Swept segment `[p_{k-1} -> p_k]` intersects AABB inflated by `pedestrian_radius_m = 0.3 m` (split strictly by `wall_ids` vs `obstacle_ids`). Reported as both trajectory-level counts (`trajs with >= 1 violating step`) and step-level counts.
- **Boundary Violations:** Sub-samples at `frac in {0.25, 0.5, 0.75, 1.0}` outside `[r, W-r] x [r, H-r]` excluding open exit portals.
- **Historical-Neighbor Risk:** Continuous segment minimum distance `< 2*r + hard_margin = 0.65 m` against CV-extrapolated historical snapshot neighbors.
- **Pairwise Predicted Collision Risk:** Unique unordered agent pairs `(i < j)` at tick `t` whose swept segments come within `< 0.65 m` on aligned timestamps.
- **Infeasibility Rate:** Fraction of trajectories with `SafetyStatus.INFEASIBLE` (`3 / 160 = 1.88%` at `N = 16`).
- **Simulator-Relative ADE/FDE Change:** `ADE_corrected - ADE_raw` measured against `SimulationEngine` future positions (`evaluation_basis = simulator_relative_not_real_world` — **not** real-world forecasting accuracy).

---

## 4. Social Force Model (SFM) Evacuation Metrics (`src/genevac/prediction/sfm.py`, `evacuation.py`)

- **Clearance Time (`s`):** `step_count * dt_s` until all pedestrians evacuate or `max_steps` is reached (`termination_reason` recorded explicitly).
- **Total-Run Evacuation Throughput (`ped/s`):** `evacuated_count / total_evacuation_time_s` (explicitly total-run average throughput; **time-windowed exit flow is NOT implemented**).
- **Completion Rate:** `evacuated_count / population`.
- **Mean Evacuation Time (`s`):** Arithmetic mean of `t_exit` over evacuated pedestrians (`None` if `0` evacuated).
- **Wall/Obstacle Violations:** Count of attempted step moves failing `is_position_in_walkable_space` or `check_collision`.
- **Pairwise Collisions (Distinction Documented):**
  - `colliding_pair_timesteps`: Active-agent pairs at step end with `d < (r_i + r_j) - 1e-3` (`0.599 m`), summed across steps.
  - `unique_colliding_pairs`: Distinct unordered pairs `(min(a,b), max(a,b))` with `d < 0.600 m` at any recorded step.

---

## 5. ERSI — Provisional Evacuation Route Safety Index (`src/genevac/metrics/ersi.py`)

- **Formula:**
  $$\mathrm{ERSI} = 100 \cdot \prod_{i=1}^{5} (1 - r_i)^{w_i}, \quad w_i = 0.2 \text{ (provisional equal weights)}$$
  where:
  - $r_{\text{detour}} = \mathrm{clip}\!\left(\frac{L / L_{\min} - 1}{0.5},\, 0,\, 1\right)$
  - $r_{\text{clearance}} = \mathrm{clip}\!\left(1 - \frac{C_{\min}}{1.0\,\mathrm{m}},\, 0,\, 1\right)$
  - $r_{\text{density}} = \mathrm{clip}\!\left(\frac{\rho_{\max}}{4.0\,\mathrm{ped/m}^2},\, 0,\, 1\right)$
  - $r_{\text{exit\_congestion}} = \mathrm{clip}\!\left(\frac{Q}{20\,\mathrm{peds}},\, 0,\, 1\right)$
  - $r_{\text{visibility}} = \mathrm{clip}\!\left(1 - \frac{V}{10.0\,\mathrm{m}},\, 0,\, 1\right)$ (explicitly `V = 10.0 m` clear-air reference; no smoke-dispersion physics; not empirically calibrated).
- **Multi-Seed Aggregation:** Arithmetic mean and sample standard deviation (`ddof = 1`) across `6` seeds (`42..47`).
