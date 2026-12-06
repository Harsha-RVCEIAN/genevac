# Phase 5 — MID–Pavan Simulation Integration Handover Guide

**Integration Status:** `FINAL_INTEGRATION_VERIFIED` (observational / read-only freeze on local branch `harsha`)  
**Full Evidence Report:** `docs/reports/PHASE5_FINAL_MID_SIMULATION_INTEGRATION_REPORT.md`

---

## 1. Quick Start — Verified Commands

Run from repository root (`c:\Users\harsh\projects\genevac`):

```powershell
# Run the 4-pedestrian MID + Pavan simulation demo (6.0s simulated, writes JSON report)
python scripts/run_phase2_mid_simulation_demo.py

# Run N=4, 8, 16 runtime & visualization validation (writes benchmarks + screenshots)
python scripts/run_phase3_mid_runtime_validation.py

# Run N=4, 8, 16 raw vs safety-corrected validation (writes JSON, MD report, screenshots)
python scripts/run_phase4_mid_safety_validation.py

# Verify all 8 integration & regression test suites (55 tests)
pytest tests/test_phase1_mid_layout_compatibility.py tests/test_mid_simulation_bridge.py tests/test_phase3_mid_visualization.py tests/test_phase4_mid_safety_integration.py tests/test_phase5_safety_and_simulator_integration.py tests/test_simulation.py tests/test_simulation_adapter.py tests/test_integration_simulation.py -v
```

*(Note: All three scripts take no required CLI flags and default to `pavan-part1-reference/maps/building_main.json`, `data/processed/real_world/checkpoints/eth_eth_loso_mid.pt`, `seed=42`, `dt=0.1 s`, and `observation_interval=0.4 s`.)*

---

## 2. How to Configure MID and Safety Correction in Python

The integration attaches `MIDSimulationBridge` to `SimulationEngine(..., prediction_service=bridge)` without modifying simulation physics:

```python
from genevac.environment.geometry import Point
from genevac.environment.serialization import load_building
from genevac.pedestrian.models import PedestrianState
from genevac.prediction.mid_simulation_bridge import (
    DEFAULT_MID_CHECKPOINT_PATH,
    MIDBridgeConfig,
    MIDSimulationBridge,
)
from genevac.simulation.engine import SimulationEngine

building = load_building("pavan-part1-reference/maps/building_main.json")
peds = [
    PedestrianState(
        id="ped_1",
        position=Point(8.0, 6.0),
        target_exit_id="exit_left",
        current_area_id="room_1",
        preferred_speed=1.3,
        radius=0.3,
    ),
]

# Configure MID + optional read-only safety post-processing
cfg = MIDBridgeConfig(
    enabled=True,                               # Set False to disable MID completely
    checkpoint_path=str(DEFAULT_MID_CHECKPOINT_PATH),
    device="cpu",
    observation_interval=0.4,                   # Must match SimulationEngine observation_interval
    seed=42,
    safety_enabled=True,                        # Set False to preserve Phase 2/3 raw-only mode
    safety_apply_to_samples=True,               # Set False for mean-only safety (faster on CPU)
)

bridge = MIDSimulationBridge(config=cfg, building=building)
engine = SimulationEngine(
    building=building,
    registry=peds,
    dt=0.1,
    observation_interval=0.4,
    prediction_service=bridge,
)
engine.run_steps(24)

# Read-only prediction records (raw and corrected are always stored separately)
rec = bridge.latest_predictions["ped_1"]
# rec.status                 -> BridgePredictionStatus.OK (or INSUFFICIENT_HISTORY at t=0.0s)
# rec.mean_prediction        -> Untouched raw MID mean TrajectoryPrediction (H=12, dt=0.4s)
# rec.stochastic_prediction  -> Untouched raw MultiTrajectoryPrediction (K=20 samples)
# rec.safety_status          -> SafetyCorrectionStatus (UNCHANGED_SAFE / CORRECTED_SAFE / INFEASIBLE / DISABLED / SAFETY_FAILED)
# rec.safe_mean_prediction   -> Safety-corrected mean TrajectoryPrediction (None when disabled/failed)
# rec.safe_stochastic_prediction -> Safety-corrected K=20 MultiTrajectoryPrediction (when safety_apply_to_samples=True)
```

### Toggle Summary
- **Disable MID entirely:** `MIDBridgeConfig(enabled=False)` (or omit `prediction_service` in `SimulationEngine`). Zero model load, zero inference overhead.
- **Enable MID, disable safety:** `MIDBridgeConfig(enabled=True, safety_enabled=False)` (default). Preserves exact Phase 2/3 bridge output and Phase 3 visualization style.
- **Enable MID + safety:** `MIDBridgeConfig(enabled=True, safety_enabled=True, safety_apply_to_samples=True)`. Raw predictions remain untouched; corrected trajectories, violation diagnostics, and safety HUD overlays activate automatically.

---

## 3. Selected Checkpoint & Model Contract

- **Checkpoint:** `data/processed/real_world/checkpoints/eth_eth_loso_mid.pt` (`649,478` bytes)
- **Predictor class:** `EvacuationMIDPredictor` (`src/genevac/prediction/mid.py`, unmodified)
- **Verified metadata (`inspect_mid_checkpoint`):** `is_trained=True`, `30,307` ETH training samples, `5` epochs, `horizon=12`, `prediction_interval=0.4 s`, `k_samples=20`, `min_history_required=2`, consumes `EnvironmentMap` and `target_exit_id`.
- **Timing rule:** Keep `SimulationEngine(dt=0.1, observation_interval=0.4)` aligned with `prediction_interval=0.4 s`. Passing a mismatched `observation_interval` when `enforce_timing_match=True` explicitly reports `BridgePredictionStatus.TIMING_MISMATCH`.

---

## 4. Where Outputs and Validation Artifacts Are Stored

All generated validation artifacts live under `data/processed/real_world/reports/` (gitignored):

| Phase | Artifact Directory | Contents |
|---|---|---|
| Phase 2 | `data/processed/real_world/reports/phase2_mid_integration/` | `phase2_mid_simulation_demo_report.json` |
| Phase 3 | `data/processed/real_world/reports/phase3_mid_visualization/` | `phase3_runtime_benchmarks.json`, `PHASE3_MID_VISUALIZATION_REPORT.md`, `screenshot_pop{4,8,16}_t2_4s.png` |
| Phase 4 | `data/processed/real_world/reports/phase4_mid_safety/` | `phase4_mid_safety_results.json`, `PHASE4_MID_SAFETY_REPORT.md`, `screenshot_pop{4,8,16}_t2_4s_safety.png`, `screenshot_pop8_t2_4s_raw_only.png` |
| Phase 5 | `docs/reports/` | `PHASE5_FINAL_MID_SIMULATION_INTEGRATION_REPORT.md`, `PHASE5_INTEGRATION_HANDOVER.md` |

In-memory runtime access:
- Latest predictions by pedestrian ID: `bridge.latest_predictions` (read-only `MappingProxyType`)
- Per-tick audit history: `bridge.tick_history` (`Tuple[BridgeTickResult, ...]`)
- Latest observation history snapshot: `bridge.latest_snapshot` (`TrajectorySnapshot`)

---

## 5. Limitations to Consider Before Extending Scope

1. **Larger populations (`N >= 8`) are slower than real time on CPU:** Mean per-agent CPU cost is `~52–57 ms` for MID (`K=20`) plus `~51–105 ms` for `K=20` safety correction. Batching, GPU inference, or `safety_apply_to_samples=False` will be needed before scaling to dense crowds or interactive real-time playback.
2. **Additional layouts must satisfy Phase 1 compatibility rules:** `building_to_environment_map()` enforces axis-aligned walls, open exits (`allow_closed_exits=False`), and full bounding-box walkable coverage. Non-rectangular exterior layouts or diagonal walls will raise `MidLayoutCompatibilityError` until an extended geometry adapter is designed.
3. **Dense multi-agent bottlenecks:** `TrajectorySafetyAdapter` checks neighbor clearance using constant-velocity historical extrapolation rather than joint multi-agent future prediction. Expect occasional `INFEASIBLE` statuses (`1.88%` mean / `3.16%` samples at `N=16`) and residual simultaneous pairwise predicted conflicts (`26/1200` at `N=16`) in tight doorways. Always inspect `rec.safety_status` and `rec.has_safe_prediction` rather than assuming every corrected path is collision-free.
4. **Outdoor-trained weights:** `eth_eth_loso_mid.pt` is trained on outdoor ETH pedestrian data; indoor wall awareness comes from runtime guidance and safety post-processing. Do not treat simulator-relative ADE/FDE as real-world indoor forecasting validation.
5. **Read-only boundary:** Do not write `rec.mean_prediction` or `rec.safe_mean_prediction` back into `PedestrianState` without designing and validating a separate closed-loop control phase.
