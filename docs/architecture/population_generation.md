# Population Generation Architecture

## 1. Overview and Design Principles

The Population Generation framework in GenEvac-Sentinel (`src/genevac/population/`) provides an environment-aware, deterministic, and physically verified subsystem for synthesizing pedestrian cohorts inside evacuation layouts. It sits directly between **Phase 1 Procedural Layout Generation** and the **Authoritative Simulation Engine**.

```
┌────────────────────────────────────────────────────────┐
│             Phase 1: Layout Generation                 │
│  (BottleneckGenerator, OpenHallGenerator, Corridor)    │
└───────────────────────────┬────────────────────────────┘
                            │ Building
                            ▼
┌────────────────────────────────────────────────────────┐
│             Phase 2: Population Generation             │
│  (src/genevac/population/generator.py)                 │
│                                                        │
│  ┌──────────────────┐  ┌────────────────────────────┐  │
│  │ PopulationConfig │  │ AgentAttributeDistribution │  │
│  └────────┬─────────┘  └─────────────┬──────────────┘  │
│           │                          │                 │
│           ▼                          ▼                 │
│  ┌──────────────────┐  ┌────────────────────────────┐  │
│  │  Spatial Sampler │  │       Exit Assigner        │  │
│  │ (Rejection/Grid) │  │(Nearest/Balanced Reachable)│  │
│  └────────┬─────────┘  └─────────────┬──────────────┘  │
│           │                          │                 │
│           ▼                          ▼                 │
│  ┌──────────────────────────────────────────────────┐  │
│  │    PopulationValidator (Pre-Simulation Checks)   │  │
│  └────────────────────────┬─────────────────────────┘  │
└───────────────────────────┼────────────────────────────┘
                            │ PopulationResult
                            │ (cohort: list[PedestrianState],
                            │  registry: PedestrianRegistry)
                            ▼
┌────────────────────────────────────────────────────────┐
│             Authoritative Simulation Engine            │
│  SimulationEngine(building=building, registry=cohort)  │
└────────────────────────────────────────────────────────┘
```

### Core Architecture Principles:
1. **Targeting the Authoritative `PedestrianState` Representation**:
   Generated pedestrians are discrete `PedestrianState` domain instances (`src/genevac/pedestrian/models.py`) registered directly in `PedestrianRegistry` (`src/genevac/pedestrian/registry.py`). No competing or lightweight surrogate models are used.
2. **Reusing Ground-Truth Simulation APIs**:
   The generator reuses authoritative geometry and routing APIs (`is_position_in_walkable_space`, `distance_point_to_rect`, `generate_deterministic_route`, `check_pedestrian_overlap`) from `genevac.simulation.movement`. No ad-hoc or approximate Euclidean heuristics replace actual route navigability.
3. **Local RNG Isolation & Bitwise Reproducibility**:
   All randomness uses an independent `random.Random(seed)` instance. The global Python `random` and NumPy states are never modified. Same `(Building, PopulationConfig, seed)` inputs produce bitwise identical coordinates, speeds, radii, target exits, and registry order.
4. **Physical Footprint and Separation Guarantees**:
   Zero agent-agent overlaps are tolerated ($d_{ij} \ge r_i + r_j + \delta$). Clearances from solid wall footprints and static obstacles are strictly enforced ($d \ge r + \text{clearance\_margin}$).

---

## 2. Directory and Module Structure

```text
src/genevac/population/
├── __init__.py           # Public exports: PopulationGenerator, PopulationConfig, PopulationResult, etc.
├── config.py             # Strongly-typed configuration dataclasses and enums
├── models.py             # Result and metadata containers (PopulationResult, PopulationMetadata)
├── sampling.py           # Spatial sampling, clearance verification, and attribute distributions
├── assignment.py         # Reachability-guided exit allocation strategies
├── validation.py         # Pre-simulation safety and clearance validator (PopulationValidator)
└── generator.py          # Master PopulationGenerator coordinating the entire pipeline
```

---

## 3. Public APIs and Component Interfaces

### 3.1 `PopulationGenerator`
The master orchestrator for population generation:
```python
class PopulationGenerator:
    def generate(
        self,
        building: Building,
        config: Optional[PopulationConfig] = None,
        seed: Optional[int] = None,
    ) -> PopulationResult: ...

    def generate_registry(
        self,
        building: Building,
        config: Optional[PopulationConfig] = None,
        seed: Optional[int] = None,
    ) -> PedestrianRegistry: ...
```

### 3.2 Configuration Dataclasses (`config.py`)
- `PopulationConfig`: Master configuration object (count, placement strategy, exit strategy, clearances, attempt budgets, seed, prefix).
- `AgentAttributeDistribution`: Walking speed distribution (truncated Gaussian bounded by $[v_{\min}, v_{\max}]$), default radius, radius variation.
- `SpawnRegionConfig`: Area restrictions (`allowed_area_ids`, `excluded_area_ids`, `area_weights`).
- `PlacementStrategy`: Enum (`UNIFORM_RANDOM`, `GRID_JITTER`).
- `ExitAssignmentStrategy`: Enum (`NEAREST_REACHABLE`, `UNIFORM_RANDOM_REACHABLE`, `BALANCED_REACHABLE`, `SPECIFIC_EXIT`).
- `OverCapacityPolicy`: Enum (`STRICT`, `BEST_EFFORT`, `CLAMP_MAX_SAFE`).

### 3.3 Result Containers (`models.py`)
- `PopulationResult`: Contains `cohort: list[PedestrianState]`, `registry: PedestrianRegistry`, `metadata: PopulationMetadata`, `success: bool`, `is_partial: bool`, `errors: list[str]`, `warnings: list[str]`.
- `PopulationMetadata`: Stores reproduction diagnostics (`requested_count`, `placed_count`, `seed`, `achieved_density`, `area_distribution`, `exit_distribution`, `generation_time_ms`).

---

## 4. Spatial Clearance and Placement Mathematics

### 4.1 Agent-to-Agent Separation
For all pairs of agents $(i, j)$:
$$d_{ij} = \sqrt{(x_i - x_j)^2 + (y_i - y_j)^2} \ge r_i + r_j + \delta$$
where $\delta = \text{inter\_agent\_buffer}$ (default $0.05\text{ m}$).

### 4.2 Wall and Obstacle Clearance
For every placed agent $(P_i, r_i)$:
$$\text{dist}(P_i, \text{wall.footprint}) \ge r_i + \text{clearance\_margin}$$
$$\text{dist}(P_i, \text{obs.bounds}) \ge r_i + \text{clearance\_margin}$$
$$\text{is\_position\_in\_walkable\_space}(P_i, r_i, \text{building}) = \text{True}$$

### 4.3 SpatialGridHash
To ensure efficient $O(N)$ candidate placement without $O(N^2)$ brute-force distance checking, `SpatialGridHash` partitions the 2D bounding box into square buckets with cell size $c = 2 \cdot (r_{\max} + \delta)$. Querying candidate overlaps requires inspecting only 9 adjacent cells.

---

## 5. Reachability-Guided Exit Allocation

Unlike naive models that assign exits by 2D Euclidean distance alone, GenEvac-Sentinel evaluates **actual physical route reachability**:
1. Candidate agent position $P$ is checked against each open exit $E$ via `generate_deterministic_route(building, P, area_id, E.id, r)`.
2. Closed exits (`exit.is_open == False`) are immediately excluded.
3. Unreachable exits (blocked by walls or constriction geometry) raise `NoRouteError` and are discarded.
4. Cumulative route length $L = \sum_{k} \|P_k - P_{k+1}\|_2$ is computed along actual navigation waypoints.
5. Exit strategies:
   - `NEAREST_REACHABLE`: Selects the reachable open exit with minimum waypoint route distance.
   - `UNIFORM_RANDOM_REACHABLE`: Selects uniformly at random among reachable open exits.
   - `BALANCED_REACHABLE`: Selects the reachable exit with the lowest current load per meter of exit width ($N_E / W_E$).
   - `SPECIFIC_EXIT`: Validates that the requested exit ID is open and reachable.

---

## 6. Pre-Simulation Validation Pipeline

`PopulationValidator.validate_cohort(cohort, building, config)` runs before simulation handover:
- Invariant 1: Non-empty check (unless `count == 0`).
- Invariant 2: Unique, non-empty pedestrian IDs.
- Invariant 3: Coordinates are finite and within $[0, \text{width}] \times [0, \text{height}]$.
- Invariant 4: Agent center is within its declared `WalkableArea`.
- Invariant 5: Minimum distance to all solid wall footprints $\ge r - \epsilon$.
- Invariant 6: Minimum distance to all static obstacle bounds $\ge r - \epsilon$.
- Invariant 7: Complete circle clearance via `is_position_in_walkable_space`.
- Invariant 8: Strictly zero pairwise overlaps (`check_pedestrian_overlap == False`).
- Invariant 9: Target exit exists, is open, and is reachable via public routing API.
- Invariant 10: Radius $> 0$ and preferred speed $\ge 0$.

