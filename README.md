# Genevac

> AI-assisted pedestrian evacuation simulation, trajectory prediction, and performance analytics.

## Overview

**Genevac** is a modular simulation and analytics framework designed to model, predict, and analyze pedestrian dynamics during emergency evacuations. It integrates realistic physical environment modeling, rule/agent-based pedestrian behaviors, machine learning-driven trajectory prediction, and spatial-temporal evacuation analytics.

---

## Project Structure

```text
genevac/
├── src/genevac/              # Main application source
│   ├── simulation/           # Environment, pedestrian movement & simulation loop
│   ├── environment/          # Map, exits, obstacles & walkable areas
│   ├── pedestrians/          # Pedestrian state, attributes & behavior models
│   ├── prediction/           # AI prediction models & trajectory history buffer
│   ├── metrics/              # Evacuation performance & prediction accuracy metrics
│   ├── analytics/            # Congestion detection, statistics & heatmaps
│   ├── experiments/          # Scenario configurations, execution & batch runs
│   ├── visualization/        # Live rendering, trajectories, heatmaps & charts
│   ├── export/               # CSV / JSON trajectory and metric exporters
│   ├── config.py             # Global application configuration
│   └── main.py               # Main CLI and application entry point
├── tests/                    # Automated unit and integration tests
│   ├── test_simulation.py
│   ├── test_pedestrians.py
│   ├── test_prediction.py
│   ├── test_metrics.py
│   ├── test_heatmaps.py
│   ├── test_experiments.py
│   └── test_export.py
├── data/                     # Simulation and scenario data
│   ├── sample/               # Sample inputs and test fixtures
│   ├── scenarios/            # Evacuation scenario configuration files
│   └── processed/            # Derived outputs (gitignored)
├── docs/                     # Project documentation
│   ├── architecture.md       # High-level architecture & design
│   ├── data_model.md         # Data contracts for pedestrians and trajectories
│   ├── prediction.md         # AI prediction model specifications
│   ├── evaluation.md         # Evaluation protocols and metrics
│   ├── experiments.md        # Experimental methodology
│   └── setup.md              # Installation and development setup
├── scripts/                  # Developer and execution utilities
│   ├── run_simulation.py     # Execute a single simulation scenario
│   ├── run_experiments.py    # Batch experiment runner
│   └── evaluate_predictions.py # Evaluate prediction model accuracy
├── pyproject.toml            # Project packaging specification
├── requirements.txt          # Python dependencies
├── .env.example              # Template environment variables
└── .gitignore                # Git ignore rules
```

---

## Quickstart

### 1. Installation

```bash
# Clone and enter the repository
git clone <repo-url>
cd genevac

# Create and activate a virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# Install dependencies in editable mode
pip install -e .
```

### 2. Run the Interactive Visual Simulation (recommended)

The full GenEvac-Sentinel application (live pygame window with pedestrians, obstacles, MID trajectory
predictions, safety overlays, heatmaps and telemetry) is `genevac.visualization.integrated_app`.

**Extra dependencies** (not pulled in by `requirements.txt`):

```bash
pip install pygame torch
```

**Main command** — choose the layout, population and mode straight from the terminal:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 -m genevac.visualization.integrated_app --layout bottleneck --population 40 --mode prediction
```

Run it from the repository root. This opens a bottleneck layout with 40 pedestrians in prediction mode
and skips the graphical layout selector.

> **Which Python?** The example uses Anaconda's Python explicitly, because `python3` on some machines
> resolves to Homebrew's Python, which does not have the project dependencies. `PYTHONPATH=src` is needed
> because `genevac` lives under `src/`; you can drop it after running `pip install -e .` in the same
> interpreter. If you use a different Python, replace `/opt/anaconda3/bin/python3` with its path
> (the `.venv/` folder in this repo was created on Windows and will not work on macOS/Linux).

#### Command-line options

| Option | Meaning |
|---|---|
| `--layout NAME` | Procedural layout: `open_hall`, `bottleneck`, `corridor_network`, `multi_room` |
| `--population N` | Number of pedestrians (N >= 1), independent of the layout |
| `--mode MODE` | Start mode: `original`, `prediction`, `assisted`, `driven` |
| `--no-crowd-recovery` | Turn off stall recovery, door queueing and dynamic exit rebalancing (legacy behaviour: jammed pedestrians stay `BLOCKED`). Recovery is on by default |
| `--layout-param KEY=VALUE` | Family-specific layout override, repeatable (e.g. `--layout-param num_rooms=6`) |
| `--layout-config FILE` | JSON file with family-specific layout parameters |
| `--map FILE` | Use an existing building JSON instead of `--layout` (mutually exclusive) |
| `--seed N` | Seed for pedestrian spawning and stochastic prediction (default 42) |
| `--geometry-seed N` | Seed for procedural layout geometry (defaults to `--seed`) |
| `--launcher` | Open the graphical Layout Selector & Preview screen first |
| `--presentation` | Start directly in the 5-stage Presentation Mode |
| `--mid-checkpoint FILE` | Use a trained MID predictor checkpoint instead of synthetic pre-training |
| `--width` / `--height` / `--fps` | Window size (default 1440x860) and frame rate (default 30) |

See [docs/CROWD_RECOVERY.md](docs/CROWD_RECOVERY.md) for how jams are handled (door queueing, stall recovery, exit rebalancing).
A catalog of 60 ready-made layouts (10 base layouts x 5 feature settings, with benchmark) is described in [docs/LAYOUT_CATALOG.md](docs/LAYOUT_CATALOG.md); the JSON maps are in `maps/catalog/` and open with `--map maps/catalog/<name>.json`.

Operating modes:

- **original** – the unmodified physics baseline; no prediction layers.
- **prediction** – shows MID stochastic candidate paths, no change to pedestrian behaviour.
- **assisted** – MID recommendations are checked for safety and adopted as routes when accepted.
- **driven** – MID drives the pedestrians' routes.

#### More examples

```bash
# Pick everything with the graphical layout selector
PYTHONPATH=src /opt/anaconda3/bin/python3 -m genevac.visualization.integrated_app --launcher

# Open hall, 100 pedestrians, MID-assisted evacuation
PYTHONPATH=src /opt/anaconda3/bin/python3 -m genevac.visualization.integrated_app --layout open_hall --population 100 --mode assisted

# Multi-room building with 6 rooms, reproducible seeds
PYTHONPATH=src /opt/anaconda3/bin/python3 -m genevac.visualization.integrated_app --layout multi_room --layout-param num_rooms=6 --population 60 --seed 7 --geometry-seed 3

# Jump straight into the presentation demo
PYTHONPATH=src /opt/anaconda3/bin/python3 -m genevac.visualization.integrated_app --presentation
```

#### What you see in the window

- The **selected pedestrian** (yellow ring, `ped_1` by default; click any pedestrian to change it) gets the
  full overlay: traversed path, all K MID candidate paths, the selected candidate, the adopted route,
  safety interventions and social interactions.
- Three more pedestrians (coloured rings) also get a movement trail and a heading arrow, and, when MID
  predictions are on, their own K candidate paths. Around obstacles the candidates branch into
  alternative routes (e.g. left or right of a block). Change how many with `COMPANION_TRAIL_COUNT` in
  `src/genevac/visualization/integrated_app.py`.
- The right-hand panel shows telemetry, prediction provenance, decision/safety status and a legend.

#### Keyboard & mouse controls

| Key | Action |
|---|---|
| `M` | Cycle operating mode |
| `TAB` | Change layout |
| `SPACE` | Pause / resume |
| `R` | Reset the run |
| `CLICK` | Select a pedestrian as the focus agent |
| `P` | Toggle MID candidate predictions |
| `UP` / `DOWN` | Increase / decrease the number of MID samples K (1-10) |
| `H` | Toggle congestion heatmap |
| `G` | Toggle baseline "ghost" comparison |
| `L` / `V` | Toggle developer overlay (detailed layers and labels) |
| `T` | Toggle traversed path |
| `O` | Toggle observed history |
| `A` | Toggle adopted route |
| `I` | Toggle social interaction lines |
| `C` | Toggle safety overlays |
| `D` | Toggle 5-stage Presentation Mode (then `LEFT` / `RIGHT` / `ENTER` to step) |

### 3. Run a Headless Scenario (no window)

```bash
python scripts/run_simulation.py --scenario data/scenarios/sample_hallway.json
```

### 4. Run Experiments & Evaluations

```bash
python scripts/run_experiments.py
python scripts/evaluate_predictions.py
```

### 5. Run Tests

```bash
pytest
```
GenEvac-Sentinel — Module B Person B Implementation Plan
This folder contains the staged implementation plan for Person B / Module B Part 2.
Ownership
Pavan / Person A in the supplied schedule: Module B Part 1 — simulation engine.
Harsha / Person B in the supplied schedule: Module B Part 2 — metrics, heatmaps, charts, exports, scenario comparisons, baseline trajectory prediction, MID investigation, experiments, evaluation, and research presentation.
Module A: owned by other teammates. It is outside this implementation scope.
How to use these files
Read `00_EXECUTION_ORDER.md` first. It defines the phase order and approval gates. Then use the corresponding phase document. Do not ask the agent to execute all phases in one pass.
The plan is designed to audit and reuse the current repository implementation first. Existing prediction/evaluation code must not be rewritten merely to match a new document.
Important evidence rule
Earlier project notes reported a 158-test passing result and described existing prediction files. Those are historical reports, not proof about the current checkout. Antigravity must inspect the actual branch, source, tests, and Pavan's current public simulation API before making claims.
Suggested working arrangement
Work on Harsha's own branch/worktree.
Treat `pavan-part1-reference/`, if present, as read-only.
Do not merge, rebase, cherry-pick, commit, push, or modify another person's branch without explicit approval.
Stop at each phase gate and wait for Harsha's approval.

---

## Simulation Dataset Pipeline (Phase 3 Part 2)

GenEvac simulation recordings are stored separately from real-world ETH/UCY benchmark data under `data/simulation/`.

### Generate & Validate Pilot Dataset

```bash
python scripts/generate_pilot_dataset.py
```

Outputs:
- Raw trajectories & manifests: `data/simulation/raw/v1/`
- Quality report, windows, splits, and statistics: `data/simulation/processed/v1/`

### Run Simulation Dataset Tests

```bash
pytest tests/test_simulation_recorder.py tests/test_dataset_pipeline.py -v
```