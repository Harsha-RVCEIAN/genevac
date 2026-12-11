# GenEvac-Sentinel Module B — 4-Layout Metrics, ERSI, Delta Score & Traceability Report

**Branch:** Local `harsha` (zero GitHub/remote edits)  
**Scope:** Comparative evaluation across all **4 integrated Pavan procedural layout families** (`open_hall`, `bottleneck`, `corridor_network`, `multi_room`) generated via `genevac.environment.generation.factory.generate_layout(..., seed=42)` and executed on Harsha's Module B evaluation pipeline.  
**Machine-Readable Artifacts (`results/layout_4family_benchmark/`):**
- [layout_sfm_ersi_metrics.csv](file:///c:/Users/harsh/projects/genevac/results/layout_4family_benchmark/layout_sfm_ersi_metrics.csv) *(12 runs: 4 layouts × 3 seeds `42, 43, 44`, `N = 12`)*
- [layout_delta_scores.csv](file:///c:/Users/harsh/projects/genevac/results/layout_4family_benchmark/layout_delta_scores.csv) *(15 Delta Score & formal ERSI Delta comparisons vs. `open_hall` baseline)*
- [layout_safety_metrics.csv](file:///c:/Users/harsh/projects/genevac/results/layout_4family_benchmark/layout_safety_metrics.csv) *(Paired Raw vs. Safety-Corrected MID evaluation, `N = 10`, `40` steps)*
- [layout_traceability.csv](file:///c:/Users/harsh/projects/genevac/results/layout_4family_benchmark/layout_traceability.csv) *(Full claim-to-code-to-CSV traceability matrix)*
- [layout_benchmark_metadata.json](file:///c:/Users/harsh/projects/genevac/results/layout_4family_benchmark/layout_benchmark_metadata.json)

---

## 1. Exact Mathematical Specifications (ERSI & Delta Score)

### 1.1 Evacuation Route Safety Index (ERSI) — **Provisional** (`src/genevac/metrics/ersi.py`)

For a structurally feasible evacuation route (gated by `route_checks.validate_evacuation_path`), ERSI combines five normalized risk components $r_i \in [0, 1]$ ($0 = \text{no risk}$, $1 = \text{maximum risk}$) using a weighted geometric product:

$$\mathrm{ERSI} = 100 \cdot \prod_{i=1}^{5} (1 - r_i)^{w_i}, \qquad \mathrm{ERSI} \in [0, 100] \quad (\text{higher} = \text{safer})$$

where the 5 normalized risk components and provisional engineering thresholds (`ERSIConfig`) are:

1. **Detour Risk ($r_L$):**
   $$r_L = \mathrm{clip}\!\left(\frac{L / L_{\min} - 1}{d_{\max}},\, 0,\, 1\right), \qquad d_{\max} = 0.5\ (\text{ratio})$$
2. **Geometric Clearance Risk ($r_C$):**
   $$r_C = \mathrm{clip}\!\left(1 - \frac{C_{\min}}{C_{\text{safe}}},\, 0,\, 1\right), \qquad C_{\text{safe}} = 1.0\ \mathrm{m}$$
3. **Peak Crowd-Density Risk ($r_{\rho}$):**
   $$r_{\rho} = \mathrm{clip}\!\left(\frac{\rho_{\max}}{\rho_{\text{crit}}},\, 0,\, 1\right), \qquad \rho_{\text{crit}} = 4.0\ \mathrm{ped/m}^2$$
4. **Exit-Congestion Risk ($r_Q$):**
   $$r_Q = \mathrm{clip}\!\left(\frac{Q}{Q_{\text{ref}}},\, 0,\, 1\right), \qquad Q_{\text{ref}} = 20.0\ \mathrm{pedestrians}$$
5. **Visibility Risk ($r_V$):**
   $$r_V = \mathrm{clip}\!\left(1 - \frac{V}{V_{\text{ref}}},\, 0,\, 1\right), \qquad V_{\text{ref}} = 10.0\ \mathrm{m}$$

> [!WARNING]
> **Provisional Status Disclosure:** Default weights are equal ($w_i = 0.2$ for all 5 components; `PROVISIONAL_NOT_EMPIRICALLY_CALIBRATED`), visibility uses an explicit clear-air reference ($V = 10.0\ \mathrm{m}$), smoke-dispersion physics are **not** simulated, and no empirical evacuation safety-label calibration has been performed. Missing components return `INSUFFICIENT_DATA` (never coerced to `0`), and infeasible routes return `INFEASIBLE` (`ersi = None`).

---

### 1.2 Delta Score & ERSI Delta (`src/genevac/metrics/delta_score.py`)

For any baseline metric value $M_{\text{base}}$ and candidate metric value $M_{\text{cand}}$, `calculate_delta_score()` preserves exact physical units without collapsing unrelated metrics:

1. **Raw Delta (original units):**
   $$\Delta M = M_{\text{cand}} - M_{\text{base}}$$
2. **Direction-Aware Improvement ($I_M$, positive = improvement):**
   $$I_M = \begin{cases} M_{\text{cand}} - M_{\text{base}}, & \text{if higher is better} \\ M_{\text{base}} - M_{\text{cand}}, & \text{if lower is better} \end{cases}$$
3. **Relative Percentage Change ($\Delta M_{\%}$):**
   $$\Delta M_{\%} = \begin{cases} 100 \cdot \dfrac{M_{\text{cand}} - M_{\text{base}}}{|M_{\text{base}}|}, & \text{if } M_{\text{base}} \ne 0 \\ \text{NOT\_DEFINED}, & \text{if } M_{\text{base}} = 0 \end{cases}$$
4. **Formal ERSI Delta (`calculate_ersi_delta`):** Computes $\Delta \mathrm{ERSI} = \mathrm{ERSI}_{\text{cand}} - \mathrm{ERSI}_{\text{base}}$ **only** when both `ERSIResult` objects are `FEASIBLE` and share identical `formula_version`, `component_profile`, `required_components`, `weights`, `thresholds`, `units`, and `measurement_protocol` (otherwise returns `NOT_COMPARABLE`).

---

## 2. Table 1 — 4-Layout SFM Evacuation & Provisional ERSI Summary (`N = 12`, Seeds `42, 43, 44`)

| Layout Family | Dimensions (m) | Completion | Clearance Time (s, Mean ± SD) | Mean Evac Time (s, Mean ± SD) | Throughput (`evac/T`, ped/s) | Wall/Obst Viol. (Mean) | Collision Pair-Steps (Mean) | Provisional ERSI (Mean ± SD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`open_hall`** *(Baseline)* | `40 × 30` (`2` exits, `6` pillars) | `100%` (`12/12`) | `16.27 ± 0.57` | `9.77 ± 1.66` | `0.7383 ± 0.0255` | `2.00` | `1.33` | **`96.30 ± 1.20`** |
| **`bottleneck`** | `40 × 20` (`1` exit, `1.2 m` constr.) | `100%` (`12/12`) | `29.00 ± 0.79` | `18.77 ± 0.56` | `0.4140 ± 0.0115` | `5.67` | `0.00` | **`84.29 ± 0.53`** |
| **`corridor_network`** | `40 × 23` (`3` exits, T-junction) | `100%` (`12/12`) | **`13.30 ± 1.45`** | **`7.97 ± 1.69`** | **`0.9094 ± 0.0988`** | **`0.00`** | **`0.00`** | `96.08 ± 0.81` |
| **`multi_room`** | `30 × 27` (`2` exits, `4` rooms) | `100%` (`12/12`) | `15.57 ± 1.24` | `11.76 ± 0.13` | `0.7740 ± 0.0591` | `51.33` | `8.33` | `93.65 ± 0.17` |

---

## 3. Table 2 — Per-Run ERSI Risk Component Breakdown (`seed = 42`, `V = 10.0 m` clear-air)

| Layout Family | $L / L_{\min}$ (m) | $r_L$ | $C_{\min}$ (m) | $r_C$ | $\rho_{\max}$ (ped/m²) | $r_\rho$ | $Q$ (peds) | $r_Q$ | $r_V$ | ERSI (`seed=42`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`open_hall`** | `10.0 / 10.0` | `0.000` | `1.150` | `0.000` | `0.1250` | `0.0312` | `3` | `0.150` | `0.000` | **`96.1892`** |
| **`bottleneck`** | `35.0 / 35.0` | `0.000` | `0.500` | **`0.500`** | `0.0786` | `0.0196` | `2` | `0.100` | `0.000` | **`84.9023`** |
| **`corridor_network`** | `10.0 / 10.0` | `0.000` | `0.900` | `0.100` | `0.0750` | `0.0187` | `1` | `0.050` | `0.000` | **`96.5493`** |
| **`multi_room`** | `7.5 / 7.5` | `0.000` | `0.900` | `0.100` | `0.2333` | `0.0583` | `3` | `0.150` | `0.000` | **`93.6509`** |

---

## 4. Table 3 — Delta Score Comparison vs. `open_hall` Baseline (`calculate_delta_score`, `calculate_ersi_delta`)

| Candidate Layout | Metric | Direction | Baseline (`open_hall`) | Candidate | Raw Delta ($\Delta M$) | Direction-Aware $I_M$ | Relative Change ($\Delta M_{\%}$) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`bottleneck`** | Clearance Time (s) | Lower better | `16.2667` | `29.0000` | `+12.7333` | `-12.7333` *(worse)* | **`+78.28%`** | `VALID` |
| **`bottleneck`** | Throughput (ped/s) | Higher better | `0.7383` | `0.4140` | `-0.3243` | `-0.3243` *(worse)* | **`-43.92%`** | `VALID` |
| **`bottleneck`** | Mean Evac Time (s) | Lower better | `9.7694` | `18.7667` | `+8.9972` | `-8.9972` *(worse)* | **`+92.10%`** | `VALID` |
| **`bottleneck`** | ERSI 3-Seed Mean | Higher better | `96.2954` | `84.2894` | `-12.0060` | `-12.0060` *(worse)* | **`-12.47%`** | `VALID` |
| **`bottleneck`** | ERSI (`seed=42` formal) | Higher better | `96.1892` | `84.9023` | `-11.2869` | `-11.2869` *(worse)* | `-11.73%` | `VALID` |
| **`corridor_network`** | Clearance Time (s) | Lower better | `16.2667` | `13.3000` | `-2.9667` | `+2.9667` *(better)* | **`-18.24%`** | `VALID` |
| **`corridor_network`** | Throughput (ped/s) | Higher better | `0.7383` | `0.9094` | `+0.1711` | `+0.1711` *(better)* | **`+23.18%`** | `VALID` |
| **`corridor_network`** | Mean Evac Time (s) | Lower better | `9.7694` | `7.9667` | `-1.8028` | `+1.8028` *(better)* | **`-18.45%`** | `VALID` |
| **`corridor_network`** | ERSI 3-Seed Mean | Higher better | `96.2954` | `96.0806` | `-0.2149` | `-0.2149` *(worse)* | `-0.22%` | `VALID` |
| **`corridor_network`** | ERSI (`seed=42` formal) | Higher better | `96.1892` | `96.5493` | `+0.3601` | `+0.3601` *(better)* | `+0.37%` | `VALID` |
| **`multi_room`** | Clearance Time (s) | Lower better | `16.2667` | `15.5667` | `-0.7000` | `+0.7000` *(better)* | `-4.30%` | `VALID` |
| **`multi_room`** | Throughput (ped/s) | Higher better | `0.7383` | `0.7740` | `+0.0357` | `+0.0357` *(better)* | `+4.84%` | `VALID` |
| **`multi_room`** | Mean Evac Time (s) | Lower better | `9.7694` | `11.7556` | `+1.9861` | `-1.9861` *(worse)* | **`+20.33%`** | `VALID` |
| **`multi_room`** | ERSI 3-Seed Mean | Higher better | `96.2954` | `93.6505` | `-2.6450` | `-2.6450` *(worse)* | `-2.75%` | `VALID` |
| **`multi_room`** | ERSI (`seed=42` formal) | Higher better | `96.1892` | `93.6509` | `-2.5383` | `-2.5383` *(worse)* | `-2.64%` | `VALID` |

---

## 5. Table 4 — 4-Layout MID + Safety Layer Evaluation (`SimulationEngine`, `N = 10`, `40` Steps, `seed = 42`)

*Strictly simulator-relative (`evaluation_basis = simulator_relative_not_real_world`), using `eth_eth_loso_mid.pt` (`K = 6` Mean-Trajectory) + `TrajectorySafetyAdapter`.*

| Layout Family | Trajectories | Wall Viol. (Raw → Corr) | Bnd Viol. (Raw → Corr) | Hist-Nbr Risk (Raw → Corr) | Pairwise Pairs (Raw → Corr) | Infeasible | Mean Disp (m) | Sim-Rel ADE (m, Raw → Corr) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`open_hall`** | `100` | `6 → 0` | `5 → 0` | `3 → 0` | `0/450 → 2/450` | `1` (`1.0%`) | `0.0234` | `0.2205 → 0.2193` | Evaluated |
| **`bottleneck`** | `100` | `0 → 0` | `6 → 0` | `0 → 0` | `0/450 → 0/450` | `4` (`4.0%`) | `0.0388` | `0.2155 → 0.2156` | Evaluated |
| **`corridor_network`** | `0` | — | — | — | — | — | — | — | **`NOT EVALUATED`** (`MidLayoutCompatibilityError`: non-rectangular T-junction exterior void rejected by `EnvironmentMap` adapter) |
| **`multi_room`** | `100` | `15 → 3` | `0 → 0` | `13 → 2` | `7/450 → 8/450` | `4` (`4.0%`) | `0.0485` | `0.2205 → 0.2291` | Evaluated |

> [!NOTE]
> **Key Architectural Finding:** `corridor_network` runs cleanly on Part 1 `SimulationEngine` and `SocialForceEvacuationBaseline`, but `convert_building_for_mid()` explicitly raises `MidLayoutCompatibilityError` because `EnvironmentMap` assumes a solid `[0, W] × [0, H]` bounding box rather than a non-rectangular T-junction polygon.

---

## 6. Traceability Matrix Summary (`results/layout_4family_benchmark/layout_traceability.csv`)

| Trace ID | Experiment ID | Layout(s) / Seeds | Production Implementation | Result CSV | Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `L4_SFM_ERSI_*` | `EXP_4LAYOUT_SFM_ERSI` | All 4 families, seeds `42..44`, `N=12` | `sfm.py::SocialForceEvacuationBaseline`, `ersi.py::calculate_ersi` | `layout_sfm_ersi_metrics.csv` | `12/12` ERSI rows independently verified (`< 1e-2`) |
| `L4_DELTA_*` | `EXP_4LAYOUT_DELTA_VS_OPEN_HALL` | `bottleneck`, `corridor_network`, `multi_room` vs `open_hall` | `delta_score.py::calculate_delta_score, calculate_ersi_delta` | `layout_delta_scores.csv` | `15/15` Delta rows independently verified (`< 1e-3`) |
| `L4_SAFETY_*` | `EXP_4LAYOUT_SAFETY_N10` | All 4 families, seed `42`, `N=10`, `40` steps | `safety.py::TrajectorySafetyAdapter`, `mid_safety_metrics.py` | `layout_safety_metrics.csv` | `corridor_network` honestly marked `NOT EVALUATED` |
