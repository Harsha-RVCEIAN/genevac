# ERSI (Evacuation Route Safety Index) and Delta Score — Mathematical Documentation

**Project:** GenEvac-Sentinel — Module B, Part 2  
**Formula Version:** `1.0.0-provisional`  
**Implementation:** `src/genevac/metrics/ersi.py`, `src/genevac/metrics/delta_score.py`

---

## 1. Epistemic Classification (Important Research Distinction)

| Category | What belongs here |
| :--- | :--- |
| **1. Literature-supported design considerations** | Pedestrian evacuation risk depends on route detour/travel distance, obstacle/wall clearance, crowd density (Fruin Level-of-Service / Weidmann fundamental diagram), exit congestion/queueing, and visibility/smoke attenuation (SFPE Handbook of Fire Protection Engineering). |
| **2. Proposed GenEvac-specific mathematical aggregation** | The specific five-component weighted geometric product $\text{ERSI} = 100 \prod_{i=1}^{5} (1 - r_i)^{w_i}$ is a **proposed project-specific formulation**, NOT an established formula validated in external literature. |
| **3. Provisional engineering assumptions** | Default equal weights ($w_i = 0.2$ each) and default reference thresholds ($d_{\max}=0.5$, $C_{\text{safe}}=1.0\text{ m}$, $\rho_{\text{crit}}=4.0\text{ ped/m}^2$, $Q_{\text{ref}}=20\text{ pedestrians}$, $V_{\text{ref}}=10.0\text{ m}$) are explicitly marked `PROVISIONAL_NOT_EMPIRICALLY_CALIBRATED`. |
| **4. Verified software properties** | Numerical clipping to $[0, 1]$, output range $[0, 100]$, strict input/weight validation, hard feasibility gating via `route_checks.py`, explicit `INSUFFICIENT_DATA` handling without silent zero substitution, deterministic repeatability, and strict Delta Score comparability enforcement are verified by `tests/test_ersi_and_delta_score.py`. |

---

## 2. ERSI Purpose & Separation from Prediction Accuracy
ERSI is a **route-level safety index** in $[0, 100]$ where higher values indicate a safer measured route. It is strictly separate from trajectory-prediction accuracy metrics (`ADE`, `FDE`) and evacuation clearance time.

### 2.1 Five Normalized Risk Components ($r_i \in [0, 1]$)
A value of $0$ indicates no measured risk; $1$ indicates the configured maximum-risk threshold:

1. **Route detour risk** (`detour`, unit: ratio):
   $$r_L = \operatorname{clip}\!\left(\frac{L / L_{\min} - 1}{d_{\max}},\, 0,\, 1\right)$$
   where $L \ge 0$ is candidate route length (m), $L_{\min} > 0$ is shortest feasible route length (m), and $d_{\max} > 0$ is configured maximum detour ratio.
2. **Clearance risk** (`clearance`, unit: m):
   $$r_C = \operatorname{clip}\!\left(1 - \frac{C_{\min}}{C_{\text{safe}}},\, 0,\, 1\right)$$
   where $C_{\min} \ge 0$ is minimum measured route clearance (m) and $C_{\text{safe}} > 0$ is required safe clearance (m).
3. **Crowd-density risk** (`crowd_density`, unit: ped/m²):
   $$r_\rho = \operatorname{clip}\!\left(\frac{\rho_{\max}}{\rho_{\text{crit}}},\, 0,\, 1\right)$$
   where $\rho_{\max} \ge 0$ is maximum measured pedestrian density along the route and $\rho_{\text{crit}} > 0$ is critical density.
4. **Exit-congestion risk** (`exit_congestion`, unit: configured, default `pedestrians`):
   $$r_Q = \operatorname{clip}\!\left(\frac{Q}{Q_{\text{ref}}},\, 0,\, 1\right)$$
   where $Q \ge 0$ is measured exit queue/congestion and $Q_{\text{ref}} > 0$ is reference threshold in the same units.
5. **Visibility/hazard risk** (`visibility`, unit: m):
   $$r_V = \operatorname{clip}\!\left(1 - \frac{V}{V_{\text{ref}}},\, 0,\, 1\right)$$
   where $V \ge 0$ is measured visibility (m) and $V_{\text{ref}} > 0$ is reference visibility (m).

### 2.2 Weighted Geometric Aggregation
$$\text{ERSI} = 100 \times \prod_{i} (1 - r_i)^{w_i}, \qquad w_i \ge 0, \quad \left|\sum_i w_i - 1\right| \le \epsilon$$

### 2.3 Feasibility & Missing-Data States
- `INVALID_INPUT`: Non-finite values (`NaN`/`inf`), negative physical measurements, $L_{\min} \le 0$, or structural route errors (`RC01_NON_EMPTY`, `RC02_FINITE_COORDS`).
- `INFEASIBLE`: Hard route feasibility failure (`is_feasible=False` or `validate_evacuation_path(...).is_valid == False`). No numerical ERSI is emitted.
- `INSUFFICIENT_DATA`: Any required component is `None`. Lists exact `missing_components`; never substitutes zero or renormalizes remaining weights.
- `FEASIBLE`: Emits numerical `ersi` in $[0, 100]$ plus full per-component breakdown and provenance.

---

## 3. Delta Score Specification (`delta_score.py`)
Delta Score compares candidate vs. baseline metrics transparently without collapsing unrelated metrics into an undocumented scalar:

- **Raw delta (always preserved in original units):** $\Delta M = M_{\text{candidate}} - M_{\text{baseline}}$
- **Direction-aware improvement (optional):**
  - Lower-is-better: $I_M = M_{\text{baseline}} - M_{\text{candidate}}$
  - Higher-is-better: $I_M = M_{\text{candidate}} - M_{\text{baseline}}$
- **Relative percentage change:**
  $$\Delta M_{\%} = 100 \times \frac{M_{\text{candidate}} - M_{\text{baseline}}}{|M_{\text{baseline}}|}$$
  Defined only when $M_{\text{baseline}} \neq 0$; returns `NOT_DEFINED` (`relative_percentage=None`) when $M_{\text{baseline}} = 0$.
- **ERSI Delta (`calculate_ersi_delta`):** $\Delta \text{ERSI} = \text{ERSI}_{\text{candidate}} - \text{ERSI}_{\text{baseline}}$ is computed ONLY when both results are `FEASIBLE` and share identical `formula_version`, `component_profile`, `required_components`, `weights`, `thresholds`, `units`, and `measurement_protocol`; otherwise returns `DeltaStatus.NOT_COMPARABLE` with explicit mismatch reasons.

---

## 4. Worked Example
With provisional defaults ($w_i = 0.2$, $d_{\max}=0.5$, $C_{\text{safe}}=1.0\text{ m}$, $\rho_{\text{crit}}=4.0\text{ ped/m}^2$, $Q_{\text{ref}}=20$, $V_{\text{ref}}=10.0\text{ m}$):
- Inputs: $L=11\text{ m}, L_{\min}=10\text{ m}, C_{\min}=0.6\text{ m}, \rho_{\max}=1.0\text{ ped/m}^2, Q=10, V=9.0\text{ m}$.
- Risks: $r_L=0.2, r_C=0.4, r_\rho=0.25, r_Q=0.5, r_V=0.1$.
- Safety factors: $(0.8, 0.6, 0.75, 0.5, 0.9)$.
- $\text{ERSI} = 100 \times (0.8 \times 0.6 \times 0.75 \times 0.5 \times 0.9)^{0.2} \approx 69.423$.

---

## 5. Known Limitations & Calibration Requirements
- Default weights and thresholds are **provisional** and require empirical calibration against real evacuation drills, stakeholder safety priorities, or fire-engineering standards (e.g., SFPE / ISO 20414) before making absolute safety claims.
- Geometric aggregation assigns $\text{ERSI} = 0$ if any positively weighted component reaches $r_i = 1$; this strictness is intentional for life-safety gating and should be validated with domain experts.
