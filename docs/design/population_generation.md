# Population Generation Design & Operational Guide

## 1. Design Overview

The GenEvac-Sentinel Population Generation system provides a flexible, modular framework for populating complex multi-room and corridor environments with heterogeneous, collision-free pedestrian agents.

---

## 2. Configuration Reference

### 2.1 `PopulationConfig` Parameters
| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `count` | `int` | `10` | Number of pedestrians to generate ($\ge 0$). Count 0 is handled cleanly. |
| `placement_strategy` | `PlacementStrategy` | `UNIFORM_RANDOM` | `UNIFORM_RANDOM` or `GRID_JITTER`. |
| `exit_strategy` | `ExitAssignmentStrategy` | `NEAREST_REACHABLE` | `NEAREST_REACHABLE`, `UNIFORM_RANDOM_REACHABLE`, `BALANCED_REACHABLE`, `SPECIFIC_EXIT`. |
| `specific_exit_id` | `Optional[str]` | `None` | Required when `exit_strategy == SPECIFIC_EXIT`. |
| `over_capacity_policy` | `OverCapacityPolicy` | `STRICT` | `STRICT`, `BEST_EFFORT`, or `CLAMP_MAX_SAFE`. |
| `attributes` | `AgentAttributeDistribution` | Default | Statistical trait distribution for speeds and radii. |
| `region` | `SpawnRegionConfig` | Default | Allowed/excluded areas and area selection weights. |
| `clearance_margin` | `float` | `0.05` | Extra clearance beyond radius from walls and obstacles (meters). |
| `inter_agent_buffer` | `float` | `0.05` | Extra separation buffer between agents ($d_{ij} \ge r_i + r_j + \delta$). |
| `max_placement_attempts` | `int` | `500` | Retry budget per agent before triggering over-capacity handling. |
| `seed` | `Optional[int]` | `42` | Random seed for bitwise reproducibility. |
| `id_prefix` | `str` | `"ped"` | Prefix for unique pedestrian IDs (e.g. `ped_0001`). |

### 2.2 `AgentAttributeDistribution` Parameters
| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `mean_speed` | `float` | `1.3` | Mean free-flow walking velocity (m/s). |
| `std_speed` | `float` | `0.2` | Gaussian standard deviation for speeds (m/s). |
| `min_speed` | `float` | `0.8` | Lower bound on walking velocity (m/s). |
| `max_speed` | `float` | `1.8` | Upper bound on walking velocity (m/s). |
| `default_radius` | `float` | `0.25` | Standard body shoulder radius (meters). |
| `radius_variation` | `float` | `0.0` | Uniform spread: $[r - \Delta, r + \Delta]$ (meters). |
| `initial_status` | `str` | `"active"` | Initial pedestrian lifecycle status. |

---

## 3. Failure & Over-Capacity Policies

When an environment cannot safely accommodate the requested population within geometry or retry constraints:

### 1. `STRICT` (Default)
- The entire requested population must be safely placed.
- If an agent cannot be placed after `max_placement_attempts`, generation halts.
- Returns `PopulationResult(success=False, is_partial=True, errors=[...])`.
- Guarantees simulations never run with partial cohorts unless explicitly permitted.

### 2. `BEST_EFFORT`
- Places as many agents as physically possible within the retry budget.
- Returns `PopulationResult(success=True, is_partial=True, warnings=[...])`.
- The `is_partial` flag and `metadata.placed_count` clearly indicate the achieved count.

### 3. `CLAMP_MAX_SAFE`
- Pre-calculates theoretical hexagonal circle packing limit:
  $$N_{\max} = \left\lfloor \frac{\eta_{\max} \cdot A_{\text{usable}}}{\pi R_{\text{eff}}^2} \right\rfloor$$
- If requested `count > N_max`, clamps target count to $N_{\max}$ before sampling.
- Issues a diagnostic warning and proceeds with placement.

---

## 4. Usage Examples

### Example 1: Basic Spawning in Bottleneck Origin Room
```python
from genevac.environment.generation import BottleneckGenerator, BottleneckConfig
from genevac.population import PopulationGenerator, PopulationConfig, SpawnRegionConfig

# Generate layout
layout_res = BottleneckGenerator().generate(BottleneckConfig("bld_1", room_width=20.0, room_height=20.0))

# Spawn 30 agents strictly in origin room
pop_cfg = PopulationConfig(
    count=30,
    region=SpawnRegionConfig(allowed_area_ids=("room_origin",)),
    seed=101,
)
pop_res = PopulationGenerator().generate(layout_res.building, pop_cfg)

assert pop_res.success is True
print(f"Placed {pop_res.count} agents in {pop_res.metadata.area_distribution}")
```

### Example 2: Ingestion into SimulationEngine
```python
from genevac.simulation import SimulationEngine

# Initialize authoritative simulation engine directly with generated cohort
engine = SimulationEngine(
    building=layout_res.building,
    registry=pop_res.cohort,
    dt=0.1,
)

# Advance simulation 50 steps (5.0s)
engine.run_steps(50)
print(f"Active pedestrians: {engine.registry.active_count}")
print(f"Evacuated pedestrians: {engine.registry.evacuated_count}")
```

### Example 3: Multi-Exit Hall with Balanced Queue Load
```python
from genevac.environment.generation import OpenHallGenerator, OpenHallConfig
from genevac.population import (
    PopulationGenerator,
    PopulationConfig,
    ExitAssignmentStrategy,
    AgentAttributeDistribution,
)

hall_res = OpenHallGenerator().generate(OpenHallConfig("hall_1", exit_boundaries=("right", "left")))

pop_cfg = PopulationConfig(
    count=50,
    exit_strategy=ExitAssignmentStrategy.BALANCED_REACHABLE,
    attributes=AgentAttributeDistribution(default_radius=0.25, radius_variation=0.04),
    seed=202,
)

pop_res = PopulationGenerator().generate(hall_res.building, pop_cfg)
print(f"Exit allocation: {pop_res.metadata.exit_distribution}")
```

---

## 5. Verification & Test Evidence

The population framework is verified by `tests/test_population.py` (21 tests) across:
- Configuration boundary rejections (negative counts, inverted speeds, non-positive radii).
- Clearance verification against solid walls and interior obstacle fields.
- Pairwise agent separation with uniform and variable radii ($d_{ij} \ge r_i + r_j + \delta$).
- Reachability-guided exit allocation ignoring closed or blocked portals.
- Policy enforcement (`STRICT`, `BEST_EFFORT`, `CLAMP_MAX_SAFE`).
- Clean zero-count handling.
- Local RNG determinism without global state pollution.
- End-to-end `SimulationEngine` dynamic execution across Bottleneck, OpenHall, and Corridor layouts.

Total repository test suite status: **529 passed, 1 warning (100% pass rate)**.

