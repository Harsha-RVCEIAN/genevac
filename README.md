# GenEvac-Sentinel

An educational 2D continuous evacuation simulation, AI trajectory prediction, and evacuation analytics research platform.

---

## Current Status: Integrated System (Person A + Person B)

The repository integrates **Person A** (authoritative simulation engine, physical kinematics, geometric environment, and Pygame renderer) and **Person B** (prediction adapter, baseline forecasting models, live spatial analytics, congestion heatmaps, batch scenario comparison, and evaluation metrics):

- **Person A Subsystems**: Environment (`genevac.environment`), Pedestrian Domain (`genevac.pedestrian`), Simulation Engine (`genevac.simulation`), and Pygame Visualization (`genevac.visualization`).
- **Person B Subsystems**: Trajectory Prediction (`genevac.prediction`), Evacuation & Crowd Metrics (`genevac.metrics`), Live Analytics & Heatmaps (`genevac.analytics`), Batch Experiments (`genevac.experiments`), and Exporters (`genevac.export`).
- **Verification**: **482 tests passing** across 33 test modules with zero failures.

---

## Documentation Suite

The project includes an exhaustive technical documentation suite under [`docs/`](docs/):

### Core Architecture & Handover (Person A)
| Document | Description |
| :--- | :--- |
| **[Person B Handover Specification](docs/PERSON_B_HANDOVER.md)** | **Primary Handover Blueprint**: Ownership boundaries, verified observation schema, runnable blueprint, evaluation guidelines, and verification commands. |
| **[Documentation Master Index](docs/DOCUMENTATION_INDEX.md)** | Central navigation index across all 11 architectural, physical, and interface documents. |
| **[Project Overview](docs/PROJECT_OVERVIEW.md)** | High-level system purpose, educational prototype scope, sequence diagrams, and module responsibilities. |
| **[Architecture Specification](docs/ARCHITECTURE.md)** | Modular design, unidirectional data flow, class hierarchies, and immutability guarantees. |
| **[Building Specification](docs/BUILDING_SPECIFICATION.md)** | Authoritative $40\times 30\text{ m}$ coordinates, 4 rooms, central corridor, 4 doorways, 3 exits, and 4 static obstacles. |
| **[Simulation Engine Mechanics](docs/SIMULATION_ENGINE.md)** | Drift-free clock, two-tiered routing (canonical + visibility graph A*), 17-angle deflection kinematics, and exit crossing dynamics. |
| **[Pedestrian Model](docs/PEDESTRIAN_MODEL.md)** | `PedestrianState`, discrete statuses (`ACTIVE`, `EVACUATED`, `BLOCKED`, `INACTIVE`), and rolling FIFO trajectory history ($40.0\text{ s}$). |
| **[Simulation Observation Contract](docs/SIMULATION_OBSERVATION_CONTRACT.md)** | Exact snapshot schema, field names, SI units, top-left coordinate frame, and deep immutability. |
| **[Person B Integration Guide](docs/PERSON_B_INTEGRATION_GUIDE.md)** | Practical snapshot ingestion workflow, constant-velocity baseline predictor example, and FDE evaluation. |
| **[Visualization Guide](docs/VISUALIZATION_GUIDE.md)** | Pygame top-down display, aspect-ratio preserving viewport, interactive controls, and headless execution. |
| **[Layout Editor Guide](docs/LAYOUT_EDITOR_GUIDE.md)** | Interactive Pygame Layout Editor: Phases 1–4 (verified) and Phase 5 connection & validation (awaiting manual approval). |
| **[Known Limitations](docs/KNOWN_LIMITATIONS.md)** | Educational prototype notice, narrow-passage standstills, missing `run_id`, upstream Pygame warning, and flat 2D scope. |

### Prediction, Analytics & Experiments (Person B)
| Document | Description |
| :--- | :--- |
| **[Person B Architecture](docs/person_b_architecture.md)** | Person B downstream ingestion architecture, adapter layer, and evaluation boundaries. |
| **[System Architecture Overview](docs/person_b_architecture_overview.md)** | High-level dataflow connecting simulation, prediction, and analytics engines. |
| **[Integration Contracts](docs/person_b_integration_contracts.md)** | Formal contracts bridging Person A simulation state with Person B prediction buffer. |
| **[Data Contract Specification](docs/data_contract.md)** | Canonical `TrajectoryObservation`, `TrajectorySnapshot`, and validation contracts. |
| **[Metrics Catalogue](docs/metrics_catalogue.md)** | Clearance time, exit throughput, crowd density, flow rates, and displacement errors. |
| **[Heatmap Specification](docs/heatmap_specification.md)** | Spatial density accumulation, grid parameters, and congestion heatmap generation. |
| **[Live Analytics Contract](docs/live_analytics_data_contract.md)** | Streaming analytics pipeline, metric freshness status, and time-series aggregation. |
| **[Scenario Inventory & Experiments](docs/phase06_scenario_inventory.md)** | Scenario comparison schema, comparability gates, and batch experimentation pipeline. |
| **[Prediction & MID Research](docs/prediction.md)** | Trajectory prediction methodology, baseline evaluations, and dataset adaptation. |

---

## Quick Start

### 1. Environment Setup
```bash
# Clone or enter repository
cd genevac

# Create and activate Python 3.11 virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# Install all dependencies (Person A + Person B)
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### 2. Run Test Suite
```bash
# Run the complete test suite (482 tests)
PYTHONPATH=src pytest

# Run with verbose output
PYTHONPATH=src pytest -v
```

### 3. Launch Interactive Pygame Simulation & Layout Editor (Person A)
```bash
# Simulation Mode (default)
PYTHONPATH=src python -m genevac.visualization.app

# Layout Editor Mode
PYTHONPATH=src python -m genevac.visualization.app --mode editor
```
**Keyboard Controls (Simulation Mode):**
- **`SPACE`**: Pause / Resume simulation clock and movement.
- **`R`**: Deterministic reset (re-instantiates fresh population cohort).
- **`E` / `S`**: Switch between Editor Mode and Simulation Mode.
- **`ESC` / `Q`**: Cleanly exit application (`Q` quits in both modes).

See [`docs/LAYOUT_EDITOR_GUIDE.md`](docs/LAYOUT_EDITOR_GUIDE.md) for full Editor Mode capabilities and shortcuts.

### 4. Run CLI Simulation & Experiments (Person B)
```bash
# Run single scenario via CLI
PYTHONPATH=src python -m genevac.main --steps 100

# Execute batch scenario comparison
PYTHONPATH=src python scripts/run_experiments.py

# Evaluate baseline trajectory prediction on datasets
PYTHONPATH=src python scripts/evaluate_predictions.py --data data/samples/sample_trajectories.json --format json
```

### 5. Run Headless Smoke Test (CI/CD)
```bash
SDL_VIDEODRIVER=dummy PYTHONPATH=src python -c "
from genevac.visualization.app import SimulationApp
app = SimulationApp(width=800, height=600)
app.run(max_frames=30)
print('Headless OK')
"
```

---

## Project Structure

```
genevac/
├── data/                   # Raw & processed trajectory datasets (ETH/UCY, TrajNet, samples)
├── docs/                   # Full documentation suite (Person A specs + Person B contracts)
├── examples/               # Integration blueprints and demonstration scripts
├── maps/                   # Canonical building layouts and JSON floor plans
├── research/               # MID research notes, latency benchmarks, and references
├── scripts/                # Evaluation, simulation, and experiment execution scripts
├── src/genevac/
│   ├── analytics/          # Live analytics pipeline, timeseries charts, and congestion heatmaps
│   ├── environment/        # 2D Geometry primitives, Building models, EnvironmentMap, serialization
│   ├── experiments/        # Scenario comparison runner, comparability gates, presentation
│   ├── export/             # CSV and JSON trajectory/metric data exporters
│   ├── metrics/            # Evacuation, crowd density, trajectory, and route check metrics
│   ├── pedestrian/         # Authoritative PedestrianState, kinematics, and population registry (Person A)
│   ├── pedestrians/        # Lightweight pedestrian behavior models (Person B)
│   ├── prediction/         # SimulationTrajectoryAdapter, constant-velocity predictor, evaluation
│   ├── simulation/         # SimulationEngine (authoritative & lightweight), clock, movement, events
│   ├── visualization/      # Pygame app, renderer, Viewport, plus matplotlib plot utilities
│   ├── config.py           # Application configuration
│   └── main.py             # CLI entry point
└── tests/                  # Automated pytest suite (482 tests across 33 test modules)
```

---

## Authoritative Simulation-to-Prediction Interface

Person B consumes deeply frozen snapshots (`SimulationObservationSnapshot`) emitted by Person A's engine at **$2.5\text{ Hz}$** ($0.4\text{ s}$ cadence) via `SimulationTrajectoryAdapter`.

### Minimal Ingestion Pattern
```python
from genevac.environment.builder import create_initial_building
from genevac.pedestrian.models import PedestrianState, Point
from genevac.prediction.adapter import SimulationTrajectoryAdapter
from genevac.simulation.engine import SimulationEngine

# 1. Create environment and initial population cohort
building = create_initial_building()
cohort = [
    PedestrianState(id="agent_1", position=Point(8.0, 6.0), current_area_id="room_1", target_exit_id="exit_left", preferred_speed=1.3)
]

# 2. Pass cohort into SimulationEngine constructor
engine = SimulationEngine(building=building, registry=cohort, dt=0.1, observation_interval=0.4)

# 3. Ingest snapshots non-invasively through Person B's adapter
adapter = SimulationTrajectoryAdapter(stride=4, run_id="run_alpha")
for step in range(40):
    snapshot = engine.step()
    if snapshot is not None:
        report = adapter.adapt_snapshot(snapshot)
        print(f"Observation tick {snapshot.step_count} (t={snapshot.timestamp:.2f}s): {report.accepted_observations} accepted observations")

pred_snapshot = adapter.get_prediction_snapshot()
print(f"Ingested {len(pred_snapshot.observations)} trajectory records for evaluation.")
```
