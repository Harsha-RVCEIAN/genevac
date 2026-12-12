# Crowd Recovery: Jam Handling and Exit Rebalancing

Status: implemented, opt-in in the engine, **on by default in the interactive app**.
Code: `src/genevac/simulation/recovery.py` (new), `movement.py`, `engine.py`, `visualization/integrated_app.py`.
Tests: `tests/test_crowd_recovery.py` (6 tests; the full suite passes, 565 passed / 1 skipped).

## 1. Problem

As the population grows, pedestrians stop moving and are marked `BLOCKED`. Measured with the
core engine (nearest-exit spawn, seed 1, dt = 0.1 s, up to 1,500 steps), before the fix:

| Layout (open exits) | N=20 | N=40 | N=60 | N=80 |
|---|---|---|---|---|
| Open hall (2) | 0 blocked | 1 | 3 | 10 |
| Bottleneck (1) | 1 | 3 | 29 | 46 |
| Corridor network (3) | 0 | 0 | 0 | 0 |
| Multi-room (2) | 1 | 11 | 21 | 37 |

Entries are the number of pedestrians left `BLOCKED`. At N=60 and N=80 the bottleneck and
multi-room runs also ended with people still `ACTIVE` at the step cap.

### Root causes (all in `simulation/movement.py`)

1. **`BLOCKED` was permanent.** A pedestrian that could not move in one step was declared
   permanently blocked if the one in front was blocked, stationary, or head-on. A blocked person
   then acts as a wall, so the jam spreads backwards.
2. **One exit, one route, chosen once.** `target_exit_id` was set at spawn to the nearest
   reachable exit and never reconsidered, so exit load was uneven (for example 19 / 9 / 31 pedestrians
   on the three exits of the corridor network at N=60).
3. **Little room to avoid others.** The step resolver tries a fixed fan of turn angles for two sweeps,
   then gives up. A pedestrian pushed into the corner beside a door (inside the wall clearance) could
   not move toward the door at all.
4. **Touching another exit blocked you.** Crossing an exit other than the assigned one set `BLOCKED`.
5. **Arching at narrow doors.** Everyone shares the same two waypoints (standoff point and door
   centre), so a crowd presses into a 1.2 m door and wedges.

## 2. What was added

`CrowdRecovery` wraps the existing step. It does not change walls, exits or the kinematics.

| Mechanism | What it does |
|---|---|
| **Door queueing** (`hold_ids`) | For every doorway and exit, capacity is `round(width / 0.7 m)` pedestrians (a 1.2 m door admits 2, a 2.0 m exit 3). Pedestrians heading to a door and 1.3 to 3.2 m from it wait their turn, nearest first, when the door zone is full. Held pedestrians are not counted as stalled. |
| **Stall detection** | Net displacement is measured over a 10-step window. Less than 0.35 m counts as a stall. Using net displacement (not per-step motion) catches pairs that jitter back and forth. |
| **Stall actions** (cycled, 10-step cooldown) | (0) *escape*: step to the nearest point from which the next waypoint is directly reachable, which lifts a pedestrian out of a corner pocket; (1) *sidestep* sideways; (2) *replan* to the cheapest reachable open exit. Same-exit replans run only occasionally because they are the most expensive action. |
| **Revival** | A pedestrian blocked only by congestion (target exit still open) is set back to `ACTIVE` and recovered, up to 12 times. |
| **Give-up** | Permanent `BLOCKED` only after a stall of 400+ steps and at least 10 failed actions. |
| **Exit rebalancing** | Every 20 steps (staggered per pedestrian) each pedestrian compares `distance to exit + 0.35 m * pedestrians already heading there` for every open exit. It switches only if that saves at least 2.5 m and a route exists, and never when already within 3 m of its exit. |
| **Obstacle-gap queueing** | Passages narrower than 1.8 m between an obstacle and a wall or another obstacle are queued like doors, but only once someone in the gap has stalled for 1 s (and for 15 s after). Added for the corridor-with-obstacles jam; see [LAYOUT_CATALOG.md](LAYOUT_CATALOG.md#4-fix-corridor-jams-behind-obstacles). |
| **Other exits passable** | In recovery mode, reaching a different open exit evacuates the pedestrian through it and retargets it. |

Movement changes are behind two new optional arguments of `advance_population_step`:
`recovery: bool = False` and `hold_ids: set[str] | None = None`.

## 3. Results

Same setup as above, with recovery on. All pedestrians evacuated; none blocked or active at the end.

| Layout | N=40 | N=60 | N=80 |
|---|---|---|---|
| Bottleneck | 52.6 s | 82.2 s | 102.8 s |
| Multi-room | 27.6 s | 30.9 s | 45.4 s |
| Open hall | 18.3 s | 22.6 s | 28.1 s |

The corridor network also cleared at N=40, 80 and 100 (15.9 s, 33.7 s, 37.6 s).

End-to-end check in the interactive app (bottleneck, 60 pedestrians, seed 42, 1,500-step cap):

| `--no-crowd-recovery` | recovery on (default) |
|---|---|
| 27 evacuated, 26 blocked, 7 active | 60 evacuated in 902 steps |

## 4. Usage

Interactive app: recovery is on by default. To get the legacy behaviour:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 -m genevac.visualization.integrated_app \
  --layout bottleneck --population 60 --no-crowd-recovery
```

Engine API (off by default so existing results reproduce):

```python
from genevac.simulation.engine import SimulationEngine
from genevac.simulation.recovery import RecoveryConfig

eng = SimulationEngine(building, peds, dt=0.1, crowd_recovery=True)         # defaults
eng = SimulationEngine(building, peds, dt=0.1,
                       crowd_recovery=RecoveryConfig(rebalance_min_gain_m=1.5))  # custom
print(eng.recovery.stats)   # revived, sidesteps, replans, exit_switches, gave_up, per_exit_switches
```

### Tunable parameters (`RecoveryConfig`)

| Field | Default | Meaning |
|---|---|---|
| `stall_steps` | 10 | stall window length in steps |
| `stall_min_progress_m` | 0.35 | net progress needed per window |
| `action_cooldown_steps` | 10 | minimum steps between actions on one pedestrian |
| `sidestep_m` | 0.9 | lateral sidestep distance |
| `max_revives` | 12 | revivals per pedestrian |
| `give_up_stall_steps` / `give_up_actions` | 400 / 10 | conditions for permanent `BLOCKED` |
| `rebalance_period_steps` | 20 | how often a pedestrian reconsiders its exit |
| `rebalance_min_gain_m` | 2.5 | cost saving needed to switch exit |
| `rebalance_min_exit_dist_m` | 3.0 | no switching when closer than this to the exit |
| `load_weight_m` | 0.35 | cost per pedestrian already heading to an exit |
| `meter_doors` | True | enable door queueing |
| `door_zone_radius_m` / `door_band_m` | 1.3 / 3.2 | door zone and waiting band |
| `door_abreast_m` | 0.7 | lateral space per pedestrian for capacity |
| `meter_gaps` | True | enable obstacle-gap queueing |
| `gap_max_m` | 1.8 | gaps narrower than this are queued |
| `gap_body_m` | 0.3 | width lost to body clearance when estimating gap capacity |
| `gap_path_m` | 0.6 | a route this close to a gap centre uses the gap |
| `gap_trigger_stall_steps` / `gap_arm_steps` | 10 / 150 | a stall this long in the gap turns queueing on, for this many steps |

## 5. Properties and limits

- **Deterministic.** No random numbers; pedestrians are processed in ID order, and the periodic
  stagger uses a character sum of the ID (not Python's randomised `hash`).
- **Geometry is never relaxed.** Recovery only sets waypoints, targets and status. A test checks that
  active pedestrians stay in walkable space throughout a multi-room run.
- **Two copies of the engine.** The interactive app loads its own copy from
  `pavan-part1-reference/src/genevac/` (git-ignored) and not `src/genevac/simulation`. Both copies
  were patched. The recovery module is imported at module load in the engine so both namespaces use
  their own classes; importing it lazily mixes the two `Point` classes and fails.
- **Door queueing is conservative.** Corridor network N=80 now takes 33.7 s, against 15.3 s before the
  fix, where people squeezed through gaps unrealistically. Increase `door_abreast_m` capacity or reduce
  `door_band_m` to loosen it.
- **Exit rebalancing seldom fires on balanced layouts.** It switched nobody in the open hall and
  multi-room runs and 4 pedestrians in the corridor network at N=80. It matters for lopsided layouts.
- **Cost.** A 100-person corridor run took about 53 s of compute; route replans are the main cost.
- **Not validated against real data.** Results are simulator-relative like the rest of the project.
- **Metric side effect.** A `BLOCKED` event is still recorded when a pedestrian is first blocked
  and then revived, so event counts can exceed the final blocked count.
