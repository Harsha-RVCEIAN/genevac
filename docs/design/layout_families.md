# Layout Families Specification & Design Guide

## 1. Initial Layout Families Overview

GenEvac-Sentinel provides three initial procedural layout families designed for empirical evacuation research:
1. **Bottleneck Constriction**: Arching, clogging, and flow-rate constriction dynamics.
2. **Open Hall**: Obstacle column avoidance, perimeter egress, and free-flow velocity profiles.
3. **Corridor Network**: Cornering deceleration, merge contention, and junction turning dynamics.

---

## 2. Family Specifications

### A. Bottleneck Constriction (`BottleneckGenerator`)

Two connected rectangular rooms separated by a solid partition wall containing a constriction doorway of configurable aperture width.

- **Parameters (`BottleneckConfig`)**:
  | Parameter | Type | Default | Valid Range | Description |
  |---|---|---|---|---|
  | `room_width` | `float` | $20.0\text{ m}$ | $> 0$ | Width of individual rooms |
  | `room_height` | `float` | $20.0\text{ m}$ | $> 0$ | Height of individual rooms |
  | `constriction_width` | `float` | $1.2\text{ m}$ | $[0.8, \min(W, H))$ | Aperture opening width |
  | `constriction_offset` | `float` | $0.0\text{ m}$ | Lateral margin | Offset from dividing wall centerline |
  | `orientation` | `str` | `"horizontal"` | `"horizontal"`, `"vertical"` | Egress flow direction |
  | `exit_width` | `float` | $2.0\text{ m}$ | $\ge 0.8\text{ m}$ | Egress exit width |

### B. Open Hall (`OpenHallGenerator`)

Single large assembly hall with an interior grid of structural pillar obstacles and multiple perimeter exits.

- **Parameters (`OpenHallConfig`)**:
  | Parameter | Type | Default | Valid Range | Description |
  |---|---|---|---|---|
  | `width` | `float` | $40.0\text{ m}$ | $> 0$ | Hall width in meters |
  | `height` | `float` | $30.0\text{ m}$ | $> 0$ | Hall height in meters |
  | `pillar_rows` | `int` | 2 | $\ge 0$ | Number of pillar rows |
  | `pillar_cols` | `int` | 3 | $\ge 0$ | Number of pillar columns |
  | `pillar_size` | `tuple[float, float]`| $(1.5, 1.5)\text{ m}$ | $> 0$ | Width and height of pillars |
  | `pillar_margin` | `float` | $3.0\text{ m}$ | $\ge 1.0\text{ m}$ | Clearance from exterior walls |
  | `pillar_jitter` | `float` | $0.5\text{ m}$ | $\ge 0$ | Max random displacement |
  | `exit_boundaries`| `tuple[str, ...]`| `("left", "right")` | Subsets of boundaries | Active perimeter exit edges |
  | `exit_width` | `float` | $2.5\text{ m}$ | $\ge 0.8\text{ m}$ | Width of each exit opening |

### C. Corridor Network (`CorridorNetworkGenerator`)

Configurable corridor topologies supporting straight corridors, T-junctions, and L-junctions with physically navigable doorways.

- **Parameters (`CorridorNetworkConfig`)**:
  | Parameter | Type | Default | Valid Range | Description |
  |---|---|---|---|---|
  | `spine_length` | `float` | $40.0\text{ m}$ | $\ge 10.0\text{ m}$ | Length of main corridor spine |
  | `spine_width` | `float` | $3.0\text{ m}$ | $\ge 0.8\text{ m}$ | Width of main corridor spine |
  | `junction_type`| `str` | `"T_JUNCTION"` | `"STRAIGHT"`, `"T_JUNCTION"`, `"L_JUNCTION"` | Network topology |
  | `branch_length`| `float` | $20.0\text{ m}$ | $\ge 5.0\text{ m}$ | Length of attached branch |
  | `branch_width` | `float` | $3.0\text{ m}$ | $\ge 0.8\text{ m}$ | Width of attached branch |
  | `branch_offset`| `float` | $20.0\text{ m}$ | Fits on spine | Position along spine where branch attaches |
  | `exit_width` | `float` | $2.0\text{ m}$ | $\ge 0.8\text{ m}$ | Width of corridor exits |

---

## 3. Verified Numerical Constraints from Codebase

All generator parameter bounds are derived from verified engine constraints:
- **Default Agent Radius**: $r = 0.25\text{ m}$ (`src/genevac/pedestrian/models.py`).
- **Mathematical Passage Minimum**: $2r + 2 \cdot \text{CLEARANCE\_MARGIN} = 0.5002\text{ m}$ (`src/genevac/simulation/movement.py`).
- **Generator Clearance Threshold**: $0.80\text{ m}$ enforced across all doorways and exits to accommodate $15^\circ - 120^\circ$ kinematic deflection maneuvers without boundary collision.
- **Wall Thickness**: Canonical $0.20\text{ m}$ (`Wall.thickness`). Exterior walls align inward (`POSITIVE` on left/top, `NEGATIVE` on right/bottom).

---

## 4. Usage Example

```python
from genevac.environment.generation import BottleneckConfig, BottleneckGenerator
from genevac.simulation import SimulationEngine
from genevac.pedestrian.models import PedestrianState, Point

# 1. Configure and generate layout
config = BottleneckConfig(
    building_id="bottleneck_experiment_1",
    room_width=20.0,
    room_height=15.0,
    constriction_width=1.0,
    orientation="horizontal",
)
generator = BottleneckGenerator()
result = generator.generate(config, seed=42)
assert result.success is True

# 2. Ingest directly into SimulationEngine
agent = PedestrianState(
    id="ped_1",
    position=Point(5.0, 7.5),
    current_area_id="room_origin",
    target_exit_id="exit_egress",
    preferred_speed=1.3,
    radius=0.25,
)
engine = SimulationEngine(building=result.building, registry=[agent])
engine.run_steps(50)
print(f"Simulation advanced to step {engine.clock.step_count}")
```

---

## 5. Limitations & Future Extensions

- **Obstacle Density Scaling**: OpenHall layout generation itself is instantaneous ($\le 0.5\text{ ms}$). However, visibility graph route planning around dense obstacle fields scales quadratically. Grids up to $3 \times 3$ (9 pillars) plan within $\sim 0.25\text{ s}$, while $5 \times 5$ (25 pillars) require $\approx 3.0\text{ s}$ during initial reachability search when paths are directly occluded. For interactive simulation, pillar grids of $\le 9$ pillars are recommended.
- **Obstacle Geometry**: Pillar placement currently supports axis-aligned rectangular boxes. Circular or arbitrary polygonal obstacles are not supported by the underlying simulation primitives.
- **Population Spawning**: The generators instantiate physical structures (`Building`). Spawning and crowd scenario synthesis (e.g., Poisson-disc sampling, clustering) belong to the scenario generation layer and are scheduled for subsequent phases.
- **Future Extension**: Multi-room grid layout family ($M \times N$ rooms flanking spine corridors).

