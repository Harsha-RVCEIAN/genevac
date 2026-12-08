# GenEvac-Sentinel — Final Simulation Recording Audit & Fix Report

**Date:** 8 December 2026  
**Branch:** Local `harsha` (zero GitHub/remote operations, `stash@{0}` preserved)  
**Final Verdict:** **`RECORDING_ISSUES_RESOLVED`**

---

## 1. Problems Observed in the 8 December 2026 Recording

1. **Misleading controller status:** In `MID-ASSISTED` mode, the HUD displayed `Controller: MID-ASSISTED (Waypoint Steering)` and banner `Dynamic Waypoint Guidance Active` even when `Selected MID: None`, `Decision: all_candidates_infeasible`, and `Adopted Route: NONE (Baseline active)`.
2. **Contradictory feasibility diagnostics:** The HUD showed `100% walk | 100% seg free` alongside `all_candidates_infeasible` with no separation of validation stages or per-candidate rejection reasons.
3. **Ambiguous / clipped model provenance:** Displayed `SYNTH-PRETRAIN (10ep, 54...` without clearly indicating synthetic social-rollout pretraining vs a loaded ETH/UCY checkpoint, and offered no CLI option to select an existing checkpoint like `eth_eth_loso_mid.pt`.
4. **Exit visibility & labeling:** `ped_1 -> exit_left` evacuated at `(0.0 m, 15.0 m)`, while Part 1's default `_draw_exits` rendered generic `"EXIT"` badges offset outward (`mid_x - 24` on the left wall, risking clipping on narrower windows) with no exit ID or target-exit highlight.
5. **Visual clutter:** Stochastic MID candidates were rendered as thick opaque dark-cased dashed lines (`width=2, casing_width=3`), obscuring the raw mean trajectory and adopted route.
6. **HUD sidebar truncation:** `_render_row()` silently truncated any value wider than `234 px` with `"..."`.

---

## 2. Confirmed Root Causes

1. **Controller status:** `src/genevac/visualization/integrated_app.py` unconditionally printed `"MID-ASSISTED (Waypoint Steering)"` regardless of `rec.fallback_to_original`.
2. **Feasibility contradiction:** `self.last_mid_walkability` / `self.last_mid_collision_free` were computed by `EvacuationMIDPredictor` against the simplified `self.part2_env` (`EnvironmentMap`, outer box + 4 rectangular obstacles, **no interior walls**), whereas `MIDAssistedDecisionAdapter` validated every candidate against Pavan's authoritative `self.building` (including all 17 interior walls, doorways, pedestrian overlaps, and forward-progress checks).
3. **Provenance:** Default startup runs `create_pretrained_mid_predictor()` (`EvacuationMIDPredictor`, 10 epochs on 54 synthetic social rollouts — NOT ETH training). `eth_eth_loso_mid.pt` is 100% compatible via `load_checkpoint()`.
4. **Exits:** `building_main.json` defines `exit_left` `(0.0, 14.0)-(0.0, 16.0)`, `exit_right` `(40.0, 14.0)-(40.0, 16.0)`, and `exit_bottom` `(9.0, 30.0)-(11.0, 30.0)`. `ped_1` spawned in `room_1` at `(1.07, 3.98)`, was accurately assigned `exit_left`, and evacuated at `(0.0, 15.0)` at `t = 22.0 s` — the geometry and evacuation events were accurate; only the exit badge offset/labeling lacked exit IDs and left-edge clamping.
5. **HUD clipping:** Fixed-width single-line `"..."` truncation in `_render_row()`.

---

## 3. Files Inspected & Modified

- **Modified (owned Module B files only; zero changes to `pavan-part1-reference/`, Part 1 physics, or checkpoints):**
  - `src/genevac/prediction/controller.py` — Added per-stage diagnostic booleans (`walkability_ok`, `segment_collision_ok`, `pedestrian_clearance_ok`, `exit_reachability_ok`, `safety_layer_ok`) on `CandidateEvaluation`, specific horizon rejection reasons (`full_horizon_unwalkable`, `full_horizon_wall_or_obstacle_collision`), and `MIDDecisionRecommendation.stage_diagnostics_summary()`. Zero safety thresholds weakened.
  - `src/genevac/visualization/integrated_app.py` — Added honest `FALLBACK ACTIVE (Baseline)` status & banner subtitle + on-map fallback pill; separate `Pred Pre-Chk` (env-map) vs `Ctrl Stages` (authoritative) rows; `--mid-checkpoint` / `mid_checkpoint_path` CLI & constructor option; `_draw_exits_with_labels()` with clamped in-bounds `EXIT: <id>` badges and gold target-exit highlight; alpha-blended `1 px` translucent stochastic candidates + distinct cyan raw mean trajectory; multi-line word-wrapping `_render_row()` with zero silent truncation.
- **Added:** `tests/test_recording_audit_fixes.py` (`7` focused tests).

---

## 4. Candidate Rejection Statistics (`population = 10, seed = 42`, `MID-ASSISTED`)

Reproduced on `building_main.json` (`10/10` evacuated in `35.4 s`, `0` duplicate evacuation events):
- Total controller evaluations: `416` (`198` accepted = `47.6%`, `218` fallbacks = `52.4%`, all `218` with `rejection_reason = 'all_candidates_infeasible'`).
- Individual candidate rejection breakdown: `1,766` `full_horizon_collision_or_unwalkable` (interior wall/corridor intersections), `24` `no_forward_progress`, `1` `pedestrian_overlap`.

---

## 5. Model Provenance & Exit Validation

- **Default startup:** `EvacuationMIDPredictor` (`initialization_mode = "synthetic_social_rollout_pretraining"`, `54` synthetic social rollout samples, `10` epochs).
- **Optional checkpoint (`--mid-checkpoint data/processed/real_world/checkpoints/eth_eth_loso_mid.pt`):** Loads cleanly (`initialization_mode = "loaded_checkpoint"`), preserving default behavior when omitted.
- **Exits:** All 3 exits (`exit_left`, `exit_right`, `exit_bottom`) verified geometrically, assigned accurately (`ped_1 -> exit_left`), and rendered with clamped in-bounds `EXIT: <id>` badges even on narrow `1024 x 720` windows.

---

## 6. Test Results & Remaining Limitations

- Focused recording-audit suite (`tests/test_recording_audit_fixes.py`): **`7 passed, 0 failed, 0 skipped`** in `46.46 s`.
- Full 53-module repository regression suite (`pytest tests -q -rs` with dummy SDL): **`506 passed, 0 failed, 1 skipped, 0 errors`** in `266.67 s` (single skip: `tests/test_trajectron_adapter.py:113`, external `GENEVAC_TRAJECTRON_REPO` unset).
- **Remaining limitation:** In unmodified `MID_PREDICTION_ONLY` baseline mode at `population = 10, seed = 42`, Part 1's deterministic hard-circle collision handler stalls `4/10` pedestrians (`6/10` evacuated in `42.0 s`), which is honestly reported as `INCOMPLETE` (`clearance_time_s = null`) without altering Part 1 physics; in `MID_ASSISTED_EVACUATION` mode, `10/10` evacuate in `35.4 s`.
