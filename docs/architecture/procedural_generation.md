# Procedural Generation Architecture

## 1. Overview and Design Principles

The procedural generation framework in GenEvac-Sentinel (`src/genevac/environment/generation/`) provides an extensible, research-grade subsystem for synthesizing diverse, geometrically valid, and deterministic evacuation layouts.

### Core Architecture Principles:
1. **Targeting the Canonical `Building` Representation**:
   All procedural generators produce the authoritative `Building` domain object (`src/genevac/environment/models.py`). No competing or intermediate environment model is introduced. Generated layouts are directly consumable by `SimulationEngine`, `EnvironmentRenderer`, and JSON serializers.
2. **Local RNG Isolation**:
   No generator accesses global random state (`random.seed()` or `random.random()`). Generators instantiate local `random.Random(seed)` instances, ensuring identical seeds reproduce byte-for-byte identical geometries across threads and sessions.
3. **Model Determinism Independent of Metadata**:
   `GenerationMetadata` records runtime diagnostics and timestamps, but model equality and serialized JSON output depend strictly on the configuration and seed.
4. **Physical Footprint and Clearance Awareness**:
   Walls have explicit physical thickness ($0.2\text{ m}$) and 2D footprints. Openings (doorways and exits) are created by splitting walls mathematically rather than drawing overlapping segments.

---

## 2. Component Architecture

```
src/genevac/environment/generation/
├── __init__.py                # Public API exports
├── base.py                    # BaseLayoutGenerator, GenerationResult, GenerationMetadata
├── config.py                  # BaseLayoutConfig and family-specific parameter dataclasses
├── composer.py                # GeometryComposer (shared boundary math, wall splitting)
├── validation.py              # EvacuationReachabilityValidator (using public simulation APIs)
└── families/
    ├── __init__.py
    ├── bottleneck.py          # BottleneckGenerator (horizontal & vertical)
    ├── open_hall.py           # OpenHallGenerator (pillar grid & jitter)
    └── corridor.py            # CorridorNetworkGenerator (straight, T-junction, L-junction)
```

### Class Hierarchy

```
BaseLayoutGenerator[TConfig] (base.py)
   ├── BottleneckGenerator[BottleneckConfig] (families/bottleneck.py)
   ├── OpenHallGenerator[OpenHallConfig] (families/open_hall.py)
   └── CorridorNetworkGenerator[CorridorNetworkConfig] (families/corridor.py)
```

---

## 3. Mathematical Foundations & Geometry Composition

### Continuous Coordinate System
- **Space**: $\mathbb{R}^2$ in meters ($m$).
- **Origin**: $(0.0, 0.0)$ at the top-left (Northwest) corner.
- **Axes**: $+X$ East (rightwards), $+Y$ South (downwards). Matches the Pygame viewport directly.

### Boundary Detection (`GeometryComposer.compute_shared_boundary`)
When placing doorways between adjacent rectangular rooms $A$ and $B$:
- **Vertical Adjacency**: If $|A_{\text{right}} - B_{\text{left}}| \le \epsilon$, shared segment is $x = A_{\text{right}}$ spanning $[\max(A_{\text{top}}, B_{\text{top}}), \min(A_{\text{bottom}}, B_{\text{bottom}})]$.
- **Horizontal Adjacency**: If $|A_{\text{bottom}} - B_{\text{top}}| \le \epsilon$, shared segment is $y = A_{\text{bottom}}$ spanning $[\max(A_{\text{left}}, B_{\text{left}}), \min(A_{\text{right}}, B_{\text{right}})]$.

### Wall Splitting Algorithm (`GeometryComposer.split_segment_by_intervals`)
Given a perimeter or dividing wall line segment $[S, E]$ and opening intervals $(O_{1,\text{start}}, O_{1,\text{end}}), \dots$:
1. Intervals are clamped to $[S, E]$ and sorted.
2. Overlapping opening spans are merged.
3. Solid wall sub-segments are generated for the complement intervals.
4. Segments of length $\le \epsilon$ ($10^{-6}\text{ m}$) are pruned.

This guarantees that:
$$\forall W \in \text{Walls}, \forall D \in \text{Doorways}: \text{distance}(W.\text{footprint}, D.\text{segment}) \ge 0 \quad (\text{no overlapping footprint})$$

---

## 4. Evacuation Reachability Strategy

`EvacuationReachabilityValidator` (`validation.py`) enforces that every walkable area has an unobstructed egress path to at least one active exit.

It exclusively invokes the **stable public simulation routing API**:
```python
route = generate_deterministic_route(
    building=building,
    start_pos=test_point,
    start_area_id=area.id,
    target_exit_id=exit.id,
    radius=pedestrian_radius,
)
```
If `NoRouteError` is raised for all open exits from any walkable area, the layout is flagged as structurally defective (`success = False`).

---

## 5. Empirical Performance & Scaling Characteristics

Empirical measurements conducted on the implemented generators (`OpenHallGenerator`, `BottleneckGenerator`, `CorridorNetworkGenerator`) reveal the following runtime profile:

### Layout Generation Throughput
- Environment construction (`generate()`) consistently completes in **$\le 0.5\text{ ms}$** across all three layout families, including rectangle composition, doorway boundary math, and exterior/interior wall splitting.

### Pathfinding & Reachability Scaling
Pathfinding via `generate_deterministic_route()` utilizes Minkowski-expanded obstacle corners and inter-obstacle narrow passage centerlines:
- **Unoccluded Egress**: When an unobstructed line of sight exists between the start point and the target exit portal, route planning completes in **$< 1\text{ ms}$**.
- **Occluded Egress (Obstacle Navigation)**: When structural pillars directly occlude the line of sight, candidate waypoint generation and $A^*$ graph search scale with the number of obstacles $N$:
  | Grid Size | Obstacle Count | Generation Time | Route Planning Time | Navigability Status |
  |---|---|---|---|---|
  | $1 \times 1$ | 1 pillar | $0.37\text{ ms}$ | $6.8\text{ ms}$ | Instantaneous |
  | $2 \times 2$ | 4 pillars | $0.12\text{ ms}$ | $0.11\text{ ms}$ | Instantaneous |
  | $2 \times 3$ | 6 pillars | $0.08\text{ ms}$ | $0.13\text{ ms}$ | Instantaneous (Recommended default) |
  | $3 \times 3$ | 9 pillars | $0.09\text{ ms}$ | $225\text{ ms}$ | Interactive (< 0.25s) |
  | $4 \times 4$ | 16 pillars | $0.13\text{ ms}$ | $0.23\text{ ms}$ | Instantaneous (Unoccluded) |
  | $5 \times 5$ | 25 pillars | $0.11\text{ ms}$ | $3065\text{ ms}$ | High-density benchmark (~3.0s) |

### Design Guidance for Scenarios
For interactive Pygame simulation and real-time visualization, pillar configurations should be kept to $\le 9$ obstacles ($3 \times 3$ grid). High-density fields ($\ge 25$ pillars) should be reserved for offline batch studies.

