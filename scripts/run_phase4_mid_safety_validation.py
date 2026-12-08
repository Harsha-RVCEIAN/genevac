"""Phase 4: Controlled Experimental Validation of MID Prediction Safety-Layer Integration.

Runs paired deterministic experiments on Pavan's canonical ``building_main`` layout
(``pavan-part1-reference/maps/building_main.json``) with trained ``EvacuationMIDPredictor``
(``data/processed/real_world/checkpoints/eth_eth_loso_mid.pt``) across N = 4, 8, and 16
pedestrians in three modes:

1. ``mid_only``:                SimulationEngine + MIDSimulationBridge (safety disabled)
2. ``mid_plus_safety``:         SimulationEngine + MIDSimulationBridge (safety enabled, mean + K=20)
3. ``mid_plus_safety_and_viz``: SimulationEngine + MIDSimulationBridge (safety enabled) + EnvironmentRenderer

Outputs saved under ``data/processed/real_world/reports/phase4_mid_safety/``:
- ``phase4_mid_safety_results.json`` (machine-readable metrics, definitions, bit-identity checks)
- ``PHASE4_MID_SAFETY_REPORT.md``    (concise Phase 4 validation report)
- Rendered Pygame screenshots showing raw vs safety-corrected trajectories.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import statistics
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame

from genevac.environment.geometry import Point
from genevac.environment.models import Building
from genevac.environment.serialization import load_building
from genevac.pedestrian.models import PedestrianState
from genevac.prediction.data_contract import TrajectoryPrediction, TrajectorySnapshot
from genevac.prediction.mid_safety_metrics import (
    audit_pairwise_predicted_collision_risk,
    audit_trajectory_displacement,
    audit_trajectory_geometry,
    evaluate_aligned_ground_truth_accuracy,
)
from genevac.prediction.mid_simulation_bridge import (
    BridgePredictionStatus,
    DEFAULT_MID_CHECKPOINT_PATH,
    MIDBridgeConfig,
    MIDSimulationBridge,
    SafetyCorrectionStatus,
)
from genevac.prediction.safety import SafetyConfig
from genevac.simulation.engine import SimulationEngine
from genevac.simulation.movement import (
    check_pedestrian_overlap,
    get_exit_midpoint,
    is_position_in_walkable_space,
)
from genevac.visualization.renderer import EnvironmentRenderer, WorldViewport


REPO_ROOT = Path(__file__).resolve().parents[1]
BUILDING_MAIN_JSON = REPO_ROOT / "pavan-part1-reference" / "maps" / "building_main.json"
CKPT_PATH = REPO_ROOT / DEFAULT_MID_CHECKPOINT_PATH
OUT_DIR = REPO_ROOT / "data" / "processed" / "real_world" / "reports" / "phase4_mid_safety"

SUBSTANTIAL_CHANGE_THRESHOLD_M = 0.25
MODERATE_CHANGE_THRESHOLD_M = 0.10


def _canonical_base_8() -> List[PedestrianState]:
    """Return Pavan's canonical 8-pedestrian cohort for building_main (identical to Phase 3)."""
    return [
        PedestrianState(id="ped_1", position=Point(8.0, 6.0), target_exit_id="exit_left", current_area_id="room_1", preferred_speed=1.3, radius=0.3),
        PedestrianState(id="ped_2", position=Point(14.0, 8.0), target_exit_id="exit_left", current_area_id="room_1", preferred_speed=1.2, radius=0.3),
        PedestrianState(id="ped_3", position=Point(28.0, 6.0), target_exit_id="exit_right", current_area_id="room_2", preferred_speed=1.4, radius=0.3),
        PedestrianState(id="ped_4", position=Point(35.0, 8.0), target_exit_id="exit_right", current_area_id="room_2", preferred_speed=1.2, radius=0.3),
        PedestrianState(id="ped_5", position=Point(20.0, 15.0), target_exit_id="exit_left", current_area_id="main_corridor", preferred_speed=1.5, radius=0.3),
        PedestrianState(id="ped_6", position=Point(12.0, 24.0), target_exit_id="exit_bottom", current_area_id="room_3", preferred_speed=1.3, radius=0.3),
        PedestrianState(id="ped_7", position=Point(28.0, 24.0), target_exit_id="exit_right", current_area_id="room_4", preferred_speed=1.3, radius=0.3),
        PedestrianState(id="ped_8", position=Point(35.0, 22.0), target_exit_id="exit_right", current_area_id="room_4", preferred_speed=1.4, radius=0.3),
    ]


def create_reproducible_cohort(building: Building, count: int, seed: int = 42) -> List[PedestrianState]:
    """Create a deterministic, validated non-overlapping cohort of ``count`` pedestrians."""
    base = _canonical_base_8()
    if count <= len(base):
        if count == 4:
            return [base[0], base[2], base[4], base[5]]
        return base[:count]

    peds = list(base)
    rng = random.Random(seed)
    radius = 0.3
    margin = 0.8
    open_exits = [ex for ex in building.exits if ex.is_open]

    attempts = 0
    while len(peds) < count and attempts < 5000:
        attempts += 1
        area = rng.choice(building.walkable_areas)
        b = area.bounds
        if b.width <= 2 * margin or b.height <= 2 * margin:
            continue
        x = rng.uniform(b.left + margin, b.right - margin)
        y = rng.uniform(b.top + margin, b.bottom - margin)
        pt = Point(x, y)
        nearest_ex = min(
            open_exits,
            key=lambda ex: math.hypot(get_exit_midpoint(ex).x - x, get_exit_midpoint(ex).y - y),
        )
        if not is_position_in_walkable_space(pt, radius, building, target_exit=nearest_ex):
            continue
        if any(check_pedestrian_overlap(pt, radius, other.position, other.radius) for other in peds):
            continue
        peds.append(
            PedestrianState(
                id=f"ped_{len(peds) + 1}",
                position=pt,
                target_exit_id=nearest_ex.id,
                current_area_id=area.id,
                preferred_speed=round(rng.uniform(1.15, 1.5), 2),
                radius=radius,
            )
        )

    if len(peds) < count:
        raise RuntimeError(f"Could only spawn {len(peds)}/{count} valid pedestrians in '{building.id}'")
    return peds


def _snapshot_signature(snap: Any) -> Tuple[Any, ...]:
    return (
        int(snap.step_count),
        float(snap.timestamp),
        tuple(
            (
                str(p.pedestrian_id),
                float(p.x),
                float(p.y),
                float(p.vx),
                float(p.vy),
                str(getattr(p.status, "value", p.status)),
                str(p.target_exit_id),
            )
            for p in snap.pedestrians
        ),
    )


def _stats(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"count": 0, "mean": None, "median": None, "p95": None, "max": None, "min": None}
    return {
        "count": len(vals),
        "mean": round(float(statistics.fmean(vals)), 4),
        "median": round(float(statistics.median(vals)), 4),
        "p95": round(float(np.percentile(vals, 95)), 4),
        "max": round(float(max(vals)), 4),
        "min": round(float(min(vals)), 4),
    }


def _collect_authoritative_ground_truth(
    building: Building,
    population: int,
    *,
    seed: int,
    eval_steps: int,
    extra_future_steps: int,
    dt: float = 0.1,
    observation_interval: float = 0.4,
) -> Tuple[List[Tuple[Any, ...]], Dict[str, Dict[float, Tuple[float, float]]]]:
    """Run authoritative simulation only to collect genuine future positions and baseline signatures."""
    engine = SimulationEngine(
        building=building,
        registry=create_reproducible_cohort(building, population, seed=seed),
        dt=dt,
        observation_interval=observation_interval,
    )
    gt_positions: Dict[str, Dict[float, Tuple[float, float]]] = {}

    def _record_gt(snap: Any) -> None:
        ts = round(float(snap.timestamp), 6)
        for p in snap.pedestrians:
            st = str(getattr(p.status, "value", p.status)).lower()
            if st == "active":
                gt_positions.setdefault(str(p.pedestrian_id), {})[ts] = (float(p.x), float(p.y))

    eval_sigs: List[Tuple[Any, ...]] = []
    init_snap = engine.get_snapshot()
    _record_gt(init_snap)
    for step_i in range(1, eval_steps + extra_future_steps + 1):
        snap = engine.step()
        if snap is not None:
            _record_gt(snap)
            if step_i <= eval_steps:
                eval_sigs.append(_snapshot_signature(snap))
    return eval_sigs, gt_positions


def _run_population_experiment(
    building: Building,
    population: int,
    *,
    seed: int = 42,
    eval_steps: int = 40,
    screenshot_step: int = 24,
    dt: float = 0.1,
    observation_interval: float = 0.4,
    safety_config: SafetyConfig = SafetyConfig(),
) -> Dict[str, Any]:
    """Run all paired modes for one population count and compute full Step 4/5/8 metrics."""
    # Ground-truth future horizon is 12 * 0.4s = 4.8s = 48 physics steps beyond eval_steps
    gt_sigs, gt_positions = _collect_authoritative_ground_truth(
        building,
        population,
        seed=seed,
        eval_steps=eval_steps,
        extra_future_steps=48,
        dt=dt,
        observation_interval=observation_interval,
    )

    # ------------------------------------------------------------------
    # Mode 1: MID only (safety disabled)
    # ------------------------------------------------------------------
    bridge_raw = MIDSimulationBridge(
        MIDBridgeConfig(
            enabled=True,
            checkpoint_path=str(CKPT_PATH),
            device="cpu",
            seed=seed,
            run_id=f"phase4_pop{population}_mid_only",
            safety_enabled=False,
        ),
        building=building,
    )
    eng_raw = SimulationEngine(
        building=building,
        registry=create_reproducible_cohort(building, population, seed=seed),
        dt=dt,
        observation_interval=observation_interval,
        prediction_service=bridge_raw,
    )
    t0 = time.perf_counter()
    raw_sigs: List[Tuple[Any, ...]] = []
    raw_only_screenshot_path: Optional[str] = None
    for step_i in range(1, eval_steps + 1):
        snap = eng_raw.step()
        if snap is not None:
            raw_sigs.append(_snapshot_signature(snap))
        if population == 8 and step_i == screenshot_step:
            surf = pygame.Surface((1360, 780))
            vp = WorldViewport(building.width, building.height, 1360, 780, right_panel_width=320)
            EnvironmentRenderer(draw_labels=True).draw(
                surf,
                building,
                vp,
                engine=eng_raw,
                show_predictions=True,
                show_stochastic_samples=True,
                show_status_panel=True,
                show_safety_overlay=True,
            )
            p_out = OUT_DIR / f"screenshot_pop{population}_t{eng_raw.clock.timestamp:.1f}s_raw_only.png".replace(".", "_", 1)
            # Keep clean filename with underscore in timestamp
            p_out = OUT_DIR / f"screenshot_pop{population}_t{str(round(eng_raw.clock.timestamp, 1)).replace('.', '_')}s_raw_only.png"
            pygame.image.save(surf, str(p_out))
            raw_only_screenshot_path = str(p_out.relative_to(REPO_ROOT)).replace("\\", "/")
    mid_only_wall_ms = (time.perf_counter() - t0) * 1000.0

    # ------------------------------------------------------------------
    # Mode 2: MID + safety (no visualization)
    # ------------------------------------------------------------------
    bridge_safe = MIDSimulationBridge(
        MIDBridgeConfig(
            enabled=True,
            checkpoint_path=str(CKPT_PATH),
            device="cpu",
            seed=seed,
            run_id=f"phase4_pop{population}_mid_safety",
            safety_enabled=True,
            safety_config=safety_config,
            safety_apply_to_samples=True,
        ),
        building=building,
    )
    eng_safe = SimulationEngine(
        building=building,
        registry=create_reproducible_cohort(building, population, seed=seed),
        dt=dt,
        observation_interval=observation_interval,
        prediction_service=bridge_safe,
    )
    t0 = time.perf_counter()
    safe_sigs: List[Tuple[Any, ...]] = []
    # Capture (TrajectorySnapshot, BridgeTickResult) at each active prediction tick for auditing
    tick_records_with_snapshots: List[Tuple[TrajectorySnapshot, Any]] = []
    for step_i in range(1, eval_steps + 1):
        snap = eng_safe.step()
        if snap is not None:
            safe_sigs.append(_snapshot_signature(snap))
            if bridge_safe.latest_snapshot is not None and bridge_safe.latest_tick_result is not None:
                tick_records_with_snapshots.append((bridge_safe.latest_snapshot, bridge_safe.latest_tick_result))
    mid_safety_wall_ms = (time.perf_counter() - t0) * 1000.0

    # ------------------------------------------------------------------
    # Mode 3: MID + safety + visualization (with screenshot capture)
    # ------------------------------------------------------------------
    bridge_viz = MIDSimulationBridge(
        MIDBridgeConfig(
            enabled=True,
            checkpoint_path=str(CKPT_PATH),
            device="cpu",
            seed=seed,
            run_id=f"phase4_pop{population}_mid_safety_viz",
            safety_enabled=True,
            safety_config=safety_config,
            safety_apply_to_samples=True,
        ),
        building=building,
    )
    eng_viz = SimulationEngine(
        building=building,
        registry=create_reproducible_cohort(building, population, seed=seed),
        dt=dt,
        observation_interval=observation_interval,
        prediction_service=bridge_viz,
    )
    surface = pygame.Surface((1360, 780))
    viewport = WorldViewport(building.width, building.height, 1360, 780, right_panel_width=320)
    renderer = EnvironmentRenderer(draw_labels=True)

    t0 = time.perf_counter()
    viz_sigs: List[Tuple[Any, ...]] = []
    viz_render_ms: List[float] = []
    safety_screenshot_path: Optional[str] = None
    for step_i in range(1, eval_steps + 1):
        snap = eng_viz.step()
        if snap is not None:
            viz_sigs.append(_snapshot_signature(snap))
        t_r = time.perf_counter()
        renderer.draw(
            surface,
            building,
            viewport,
            engine=eng_viz,
            show_predictions=True,
            show_stochastic_samples=True,
            show_status_panel=True,
            show_safety_overlay=True,
        )
        viz_render_ms.append((time.perf_counter() - t_r) * 1000.0)
        if step_i == screenshot_step:
            p_out = OUT_DIR / f"screenshot_pop{population}_t{str(round(eng_viz.clock.timestamp, 1)).replace('.', '_')}s_safety.png"
            pygame.image.save(surface, str(p_out))
            safety_screenshot_path = str(p_out.relative_to(REPO_ROOT)).replace("\\", "/")
    mid_safety_viz_wall_ms = (time.perf_counter() - t0) * 1000.0

    # Bit-identity verification across all 4 runs (GT baseline, MID only, MID+safety, MID+safety+viz)
    bit_identical_mid_vs_gt = (raw_sigs == gt_sigs)
    bit_identical_safety_vs_mid = (safe_sigs == raw_sigs)
    bit_identical_viz_vs_mid = (viz_sigs == raw_sigs)

    # Verify raw predictions in MID+safety match MID-only identically
    raw_predictions_identical_to_mid_only = True
    for t_raw, t_safe in zip(bridge_raw.tick_history, bridge_safe.tick_history):
        for pid, r_raw in t_raw.predictions.items():
            r_safe = t_safe.predictions.get(pid)
            if r_safe is None or r_raw.mean_prediction != r_safe.mean_prediction:
                raw_predictions_identical_to_mid_only = False
                break

    # ------------------------------------------------------------------
    # Step 4 & Step 5 Quantitative Audits (Mean trajectories AND K=20 samples)
    # ------------------------------------------------------------------
    adapted_layout = bridge_safe.adapted_layout
    assert adapted_layout is not None

    # Accumulators for MEAN trajectories
    mean_traj_total = 0
    mean_steps_total = 0
    raw_wall_trajs = safe_wall_trajs = 0
    raw_wall_steps = safe_wall_steps = 0
    raw_obs_trajs = safe_obs_trajs = 0
    raw_obs_steps = safe_obs_steps = 0
    raw_bnd_trajs = safe_bnd_trajs = 0
    raw_bnd_steps = safe_bnd_steps = 0
    raw_hnbr_trajs = safe_hnbr_trajs = 0
    raw_hnbr_steps = safe_hnbr_steps = 0
    raw_any_static_trajs = safe_any_static_trajs = 0

    # Simultaneous pairwise predicted-trajectory collision risk (mean trajectories)
    raw_pair_total = safe_pair_total = 0
    raw_pair_colliding = safe_pair_colliding = 0
    raw_pair_steps_total = safe_pair_steps_total = 0
    raw_pair_steps_colliding = safe_pair_steps_colliding = 0
    raw_agents_with_pair_risk = safe_agents_with_pair_risk = 0

    # Correction status & displacement metrics (mean trajectories)
    status_counts: Dict[str, int] = {st.value: 0 for st in SafetyCorrectionStatus}
    mean_disp_all_steps_list: List[float] = []
    mean_disp_changed_steps_list: List[float] = []
    max_disp_list: List[float] = []
    all_step_displacements: List[float] = []
    changed_step_displacements: List[float] = []
    trajs_any_changed = 0
    trajs_moderate_changed = 0
    trajs_substantially_changed = 0
    trajs_infeasible_or_failed = 0
    total_unresolved_violations = 0

    # Latency lists
    inference_latencies_ms: List[float] = []
    safety_latencies_ms: List[float] = []

    # Ground-truth aligned accuracy (Raw vs Corrected)
    raw_ade_list: List[float] = []
    safe_ade_list: List[float] = []
    raw_fde_list: List[float] = []
    safe_fde_list: List[float] = []
    gt_aligned_trajs = 0
    gt_full_horizon_trajs = 0

    # Accumulators for K=20 STOCHASTIC SAMPLES
    sample_traj_total = 0
    sample_steps_total = 0
    raw_s_wall_trajs = safe_s_wall_trajs = 0
    raw_s_wall_steps = safe_s_wall_steps = 0
    raw_s_obs_trajs = safe_s_obs_trajs = 0
    raw_s_obs_steps = safe_s_obs_steps = 0
    raw_s_bnd_trajs = safe_s_bnd_trajs = 0
    raw_s_bnd_steps = safe_s_bnd_steps = 0
    raw_s_hnbr_trajs = safe_s_hnbr_trajs = 0
    raw_s_hnbr_steps = safe_s_hnbr_steps = 0
    sample_infeasible_count = 0
    sample_all_step_disps: List[float] = []
    sample_max_disps: List[float] = []
    sample_substantially_changed = 0

    for traj_snap, tick_res in tick_records_with_snapshots:
        tick_raw_means: Dict[str, TrajectoryPrediction] = {}
        tick_safe_means: Dict[str, TrajectoryPrediction] = {}

        for pid, rec in tick_res.predictions.items():
            if rec.status != BridgePredictionStatus.OK or rec.mean_prediction is None:
                continue

            mean_traj_total += 1
            mean_steps_total += len(rec.mean_prediction.predictions)
            status_counts[rec.safety_status.value] = status_counts.get(rec.safety_status.value, 0) + 1
            inference_latencies_ms.append(float(rec.inference_latency_ms))
            safety_latencies_ms.append(float(rec.safety_latency_ms))

            raw_mean = rec.mean_prediction
            safe_mean = rec.safe_mean_prediction if rec.safe_mean_prediction is not None else raw_mean
            tick_raw_means[pid] = raw_mean
            tick_safe_means[pid] = safe_mean

            if rec.safety_status in (
                SafetyCorrectionStatus.INFEASIBLE,
                SafetyCorrectionStatus.SAFETY_FAILED,
                SafetyCorrectionStatus.UNSUPPORTED_ENVIRONMENT,
            ):
                trajs_infeasible_or_failed += 1
            if rec.safety_result is not None:
                total_unresolved_violations += int(rec.safety_result.unresolved_violations)

            raw_geo = audit_trajectory_geometry(
                raw_mean, traj_snap, adapted_layout, building=building, hard_margin_m=safety_config.hard_margin_m
            )
            safe_geo = audit_trajectory_geometry(
                safe_mean, traj_snap, adapted_layout, building=building, hard_margin_m=safety_config.hard_margin_m
            )

            raw_wall_trajs += int(raw_geo.has_wall_violation)
            safe_wall_trajs += int(safe_geo.has_wall_violation)
            raw_wall_steps += raw_geo.wall_violation_steps
            safe_wall_steps += safe_geo.wall_violation_steps

            raw_obs_trajs += int(raw_geo.has_obstacle_violation)
            safe_obs_trajs += int(safe_geo.has_obstacle_violation)
            raw_obs_steps += raw_geo.obstacle_violation_steps
            safe_obs_steps += safe_geo.obstacle_violation_steps

            raw_bnd_trajs += int(raw_geo.has_boundary_violation)
            safe_bnd_trajs += int(safe_geo.has_boundary_violation)
            raw_bnd_steps += raw_geo.boundary_violation_steps
            safe_bnd_steps += safe_geo.boundary_violation_steps

            raw_hnbr_trajs += int(raw_geo.has_historical_neighbor_violation)
            safe_hnbr_trajs += int(safe_geo.has_historical_neighbor_violation)
            raw_hnbr_steps += raw_geo.historical_neighbor_violation_steps
            safe_hnbr_steps += safe_geo.historical_neighbor_violation_steps

            raw_any_static_trajs += int(raw_geo.has_any_static_violation)
            safe_any_static_trajs += int(safe_geo.has_any_static_violation)

            disp = audit_trajectory_displacement(
                raw_mean, safe_mean, substantial_threshold_m=SUBSTANTIAL_CHANGE_THRESHOLD_M
            )
            mean_disp_all_steps_list.append(disp.mean_displacement_all_steps_m)
            if disp.is_changed:
                mean_disp_changed_steps_list.append(disp.mean_displacement_changed_steps_m)
                trajs_any_changed += 1
            if disp.max_displacement_m >= MODERATE_CHANGE_THRESHOLD_M:
                trajs_moderate_changed += 1
            if disp.is_substantially_changed:
                trajs_substantially_changed += 1
            max_disp_list.append(disp.max_displacement_m)
            all_step_displacements.extend(disp.step_displacements_m)
            changed_step_displacements.extend(d for d in disp.step_displacements_m if d > 1e-6)

            # Aligned genuine future ground-truth evaluation (NEVER predictions as GT)
            ped_gt = gt_positions.get(pid, {})
            raw_gt_eval = evaluate_aligned_ground_truth_accuracy(raw_mean, ped_gt)
            safe_gt_eval = evaluate_aligned_ground_truth_accuracy(safe_mean, ped_gt)
            if raw_gt_eval is not None and safe_gt_eval is not None:
                gt_aligned_trajs += 1
                if raw_gt_eval["full_horizon_aligned"] >= 1.0:
                    gt_full_horizon_trajs += 1
                raw_ade_list.append(raw_gt_eval["ade_m"])
                safe_ade_list.append(safe_gt_eval["ade_m"])
                raw_fde_list.append(raw_gt_eval["fde_m"])
                safe_fde_list.append(safe_gt_eval["fde_m"])

            # Audit ALL K=20 individual stochastic samples
            if rec.stochastic_prediction is not None and rec.safe_stochastic_prediction is not None:
                for s_idx, (r_samp, s_samp) in enumerate(
                    zip(rec.stochastic_prediction.samples, rec.safe_stochastic_prediction.samples)
                ):
                    sample_traj_total += 1
                    sample_steps_total += len(r_samp.predictions)
                    rg = audit_trajectory_geometry(
                        r_samp, traj_snap, adapted_layout, building=building, hard_margin_m=safety_config.hard_margin_m
                    )
                    sg = audit_trajectory_geometry(
                        s_samp, traj_snap, adapted_layout, building=building, hard_margin_m=safety_config.hard_margin_m
                    )
                    raw_s_wall_trajs += int(rg.has_wall_violation)
                    safe_s_wall_trajs += int(sg.has_wall_violation)
                    raw_s_wall_steps += rg.wall_violation_steps
                    safe_s_wall_steps += sg.wall_violation_steps
                    raw_s_obs_trajs += int(rg.has_obstacle_violation)
                    safe_s_obs_trajs += int(sg.has_obstacle_violation)
                    raw_s_obs_steps += rg.obstacle_violation_steps
                    safe_s_obs_steps += sg.obstacle_violation_steps
                    raw_s_bnd_trajs += int(rg.has_boundary_violation)
                    safe_s_bnd_trajs += int(sg.has_boundary_violation)
                    raw_s_bnd_steps += rg.boundary_violation_steps
                    safe_s_bnd_steps += sg.boundary_violation_steps
                    raw_s_hnbr_trajs += int(rg.has_historical_neighbor_violation)
                    safe_s_hnbr_trajs += int(sg.has_historical_neighbor_violation)
                    raw_s_hnbr_steps += rg.historical_neighbor_violation_steps
                    safe_s_hnbr_steps += sg.historical_neighbor_violation_steps

                    if s_idx < len(rec.sample_safety_results):
                        s_res = rec.sample_safety_results[s_idx]
                        if (s_res.is_adjusted_safe is False) or (s_res.unresolved_violations > 0):
                            sample_infeasible_count += 1

                    s_disp = audit_trajectory_displacement(
                        r_samp, s_samp, substantial_threshold_m=SUBSTANTIAL_CHANGE_THRESHOLD_M
                    )
                    sample_all_step_disps.extend(s_disp.step_displacements_m)
                    sample_max_disps.append(s_disp.max_displacement_m)
                    if s_disp.is_substantially_changed:
                        sample_substantially_changed += 1

        # Pairwise simultaneous predicted-trajectory collision risk for this tick
        if len(tick_raw_means) >= 2:
            raw_pair = audit_pairwise_predicted_collision_risk(
                tick_raw_means, traj_snap, hard_margin_m=safety_config.hard_margin_m
            )
            safe_pair = audit_pairwise_predicted_collision_risk(
                tick_safe_means, traj_snap, hard_margin_m=safety_config.hard_margin_m
            )
            raw_pair_total += raw_pair["total_pairs"]
            safe_pair_total += safe_pair["total_pairs"]
            raw_pair_colliding += raw_pair["colliding_pairs"]
            safe_pair_colliding += safe_pair["colliding_pairs"]
            raw_pair_steps_total += raw_pair["total_pair_steps"]
            safe_pair_steps_total += safe_pair["total_pair_steps"]
            raw_pair_steps_colliding += raw_pair["colliding_pair_steps"]
            safe_pair_steps_colliding += safe_pair["colliding_pair_steps"]
            raw_agents_with_pair_risk += raw_pair["agents_with_pairwise_risk"]
            safe_agents_with_pair_risk += safe_pair["agents_with_pairwise_risk"]

    def _pct(num: int, den: int) -> float:
        return round((100.0 * num / den), 2) if den > 0 else 0.0

    return {
        "population": population,
        "seed": seed,
        "eval_steps": eval_steps,
        "simulated_duration_s": round(eval_steps * dt, 2),
        "non_mutation_verification": {
            "bit_identical_mid_only_vs_sim_only_gt": bit_identical_mid_vs_gt,
            "bit_identical_mid_plus_safety_vs_mid_only": bit_identical_safety_vs_mid,
            "bit_identical_mid_plus_safety_and_viz_vs_mid_only": bit_identical_viz_vs_mid,
            "raw_predictions_identical_between_mid_only_and_mid_safety": raw_predictions_identical_to_mid_only,
        },
        "runtime_ms": {
            "mid_only_wall_ms": round(mid_only_wall_ms, 2),
            "mid_plus_safety_wall_ms": round(mid_safety_wall_ms, 2),
            "mid_plus_safety_and_viz_wall_ms": round(mid_safety_viz_wall_ms, 2),
            "per_agent_inference_latency_ms": _stats(inference_latencies_ms),
            "per_agent_safety_latency_ms": _stats(safety_latencies_ms),
            "per_frame_viz_render_ms": _stats(viz_render_ms),
        },
        "mean_trajectory_metrics": {
            "total_trajectories": mean_traj_total,
            "total_timesteps": mean_steps_total,
            "safety_status_counts": status_counts,
            "wall_intersections": {
                "raw_trajectories": raw_wall_trajs,
                "raw_trajectories_pct": _pct(raw_wall_trajs, mean_traj_total),
                "corrected_trajectories": safe_wall_trajs,
                "corrected_trajectories_pct": _pct(safe_wall_trajs, mean_traj_total),
                "raw_timesteps": raw_wall_steps,
                "raw_timesteps_pct": _pct(raw_wall_steps, mean_steps_total),
                "corrected_timesteps": safe_wall_steps,
                "corrected_timesteps_pct": _pct(safe_wall_steps, mean_steps_total),
            },
            "obstacle_intersections": {
                "raw_trajectories": raw_obs_trajs,
                "raw_trajectories_pct": _pct(raw_obs_trajs, mean_traj_total),
                "corrected_trajectories": safe_obs_trajs,
                "corrected_trajectories_pct": _pct(safe_obs_trajs, mean_traj_total),
                "raw_timesteps": raw_obs_steps,
                "raw_timesteps_pct": _pct(raw_obs_steps, mean_steps_total),
                "corrected_timesteps": safe_obs_steps,
                "corrected_timesteps_pct": _pct(safe_obs_steps, mean_steps_total),
            },
            "boundary_violations": {
                "raw_trajectories": raw_bnd_trajs,
                "raw_trajectories_pct": _pct(raw_bnd_trajs, mean_traj_total),
                "corrected_trajectories": safe_bnd_trajs,
                "corrected_trajectories_pct": _pct(safe_bnd_trajs, mean_traj_total),
                "raw_timesteps": raw_bnd_steps,
                "raw_timesteps_pct": _pct(raw_bnd_steps, mean_steps_total),
                "corrected_timesteps": safe_bnd_steps,
                "corrected_timesteps_pct": _pct(safe_bnd_steps, mean_steps_total),
            },
            "any_static_geometric_violation": {
                "raw_trajectories": raw_any_static_trajs,
                "raw_trajectories_pct": _pct(raw_any_static_trajs, mean_traj_total),
                "corrected_trajectories": safe_any_static_trajs,
                "corrected_trajectories_pct": _pct(safe_any_static_trajs, mean_traj_total),
            },
            "pedestrian_collision_risk_historical_extrapolation": {
                "raw_trajectories": raw_hnbr_trajs,
                "raw_trajectories_pct": _pct(raw_hnbr_trajs, mean_traj_total),
                "corrected_trajectories": safe_hnbr_trajs,
                "corrected_trajectories_pct": _pct(safe_hnbr_trajs, mean_traj_total),
                "raw_timesteps": raw_hnbr_steps,
                "raw_timesteps_pct": _pct(raw_hnbr_steps, mean_steps_total),
                "corrected_timesteps": safe_hnbr_steps,
                "corrected_timesteps_pct": _pct(safe_hnbr_steps, mean_steps_total),
            },
            "pedestrian_collision_risk_pairwise_predicted": {
                "total_pairs": raw_pair_total,
                "raw_colliding_pairs": raw_pair_colliding,
                "raw_colliding_pairs_pct": _pct(raw_pair_colliding, raw_pair_total),
                "corrected_colliding_pairs": safe_pair_colliding,
                "corrected_colliding_pairs_pct": _pct(safe_pair_colliding, safe_pair_total),
                "total_pair_steps": raw_pair_steps_total,
                "raw_colliding_pair_steps": raw_pair_steps_colliding,
                "corrected_colliding_pair_steps": safe_pair_steps_colliding,
                "raw_agent_ticks_with_risk": raw_agents_with_pair_risk,
                "corrected_agent_ticks_with_risk": safe_agents_with_pair_risk,
            },
            "correction_failures_and_infeasibility": {
                "infeasible_or_failed_trajectories": trajs_infeasible_or_failed,
                "infeasible_or_failed_pct": _pct(trajs_infeasible_or_failed, mean_traj_total),
                "total_unresolved_step_violations": total_unresolved_violations,
            },
            "quality_preservation_displacement": {
                "mean_displacement_all_timesteps_m": round(float(statistics.fmean(all_step_displacements)), 4) if all_step_displacements else 0.0,
                "mean_displacement_changed_timesteps_only_m": round(float(statistics.fmean(changed_step_displacements)), 4) if changed_step_displacements else 0.0,
                "max_displacement_m": round(float(max(max_disp_list)), 4) if max_disp_list else 0.0,
                "per_trajectory_max_displacement_stats_m": _stats(max_disp_list),
                "trajectories_any_change": trajs_any_changed,
                "trajectories_any_change_pct": _pct(trajs_any_changed, mean_traj_total),
                "trajectories_changed_ge_0_10m": trajs_moderate_changed,
                "trajectories_changed_ge_0_10m_pct": _pct(trajs_moderate_changed, mean_traj_total),
                "trajectories_substantially_changed_ge_0_25m": trajs_substantially_changed,
                "trajectories_substantially_changed_ge_0_25m_pct": _pct(trajs_substantially_changed, mean_traj_total),
            },
            "aligned_authoritative_ground_truth_accuracy": {
                "aligned_trajectories": gt_aligned_trajs,
                "full_horizon_aligned_trajectories": gt_full_horizon_trajs,
                "raw_ade_m": round(float(statistics.fmean(raw_ade_list)), 4) if raw_ade_list else None,
                "corrected_ade_m": round(float(statistics.fmean(safe_ade_list)), 4) if safe_ade_list else None,
                "ade_delta_corrected_minus_raw_m": (
                    round(float(statistics.fmean(safe_ade_list) - statistics.fmean(raw_ade_list)), 4)
                    if (raw_ade_list and safe_ade_list)
                    else None
                ),
                "raw_fde_m": round(float(statistics.fmean(raw_fde_list)), 4) if raw_fde_list else None,
                "corrected_fde_m": round(float(statistics.fmean(safe_fde_list)), 4) if safe_fde_list else None,
                "fde_delta_corrected_minus_raw_m": (
                    round(float(statistics.fmean(safe_fde_list) - statistics.fmean(raw_fde_list)), 4)
                    if (raw_fde_list and safe_fde_list)
                    else None
                ),
                "caveat": "Ground truth is Pavan's deterministic SimulationEngine future trajectory; lower wall violations do not automatically guarantee better forecasting accuracy.",
            },
        },
        "stochastic_k20_sample_metrics": {
            "total_sample_trajectories": sample_traj_total,
            "total_sample_timesteps": sample_steps_total,
            "raw_wall_trajectories": raw_s_wall_trajs,
            "raw_wall_trajectories_pct": _pct(raw_s_wall_trajs, sample_traj_total),
            "corrected_wall_trajectories": safe_s_wall_trajs,
            "corrected_wall_trajectories_pct": _pct(safe_s_wall_trajs, sample_traj_total),
            "raw_wall_timesteps": raw_s_wall_steps,
            "corrected_wall_timesteps": safe_s_wall_steps,
            "raw_obstacle_trajectories": raw_s_obs_trajs,
            "corrected_obstacle_trajectories": safe_s_obs_trajs,
            "raw_obstacle_timesteps": raw_s_obs_steps,
            "corrected_obstacle_timesteps": safe_s_obs_steps,
            "raw_boundary_trajectories": raw_s_bnd_trajs,
            "corrected_boundary_trajectories": safe_s_bnd_trajs,
            "raw_boundary_timesteps": raw_s_bnd_steps,
            "corrected_boundary_timesteps": safe_s_bnd_steps,
            "raw_historical_neighbor_trajectories": raw_s_hnbr_trajs,
            "corrected_historical_neighbor_trajectories": safe_s_hnbr_trajs,
            "infeasible_sample_trajectories": sample_infeasible_count,
            "infeasible_sample_pct": _pct(sample_infeasible_count, sample_traj_total),
            "mean_displacement_all_timesteps_m": round(float(statistics.fmean(sample_all_step_disps)), 4) if sample_all_step_disps else 0.0,
            "max_displacement_m": round(float(max(sample_max_disps)), 4) if sample_max_disps else 0.0,
            "substantially_changed_samples_ge_0_25m": sample_substantially_changed,
            "substantially_changed_samples_pct": _pct(sample_substantially_changed, sample_traj_total),
        },
        "screenshots": {
            "safety_overlay": safety_screenshot_path,
            "raw_only_comparison": raw_only_screenshot_path,
        },
    }


def _write_markdown_report(results: Dict[str, Any], out_path: Path) -> None:
    lines: List[str] = [
        "# Phase 4 — MID Prediction Safety-Layer Integration Report",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Layout:** `{results['metadata']['layout_path']}` (`building_main`, `40.0 m x 30.0 m`, 5 walkable areas, 4 doorways, 3 open exits, 17 walls, 4 obstacles)",
        f"- **MID Predictor:** `{results['metadata']['predictor_class']}` loaded from `{results['metadata']['checkpoint_path']}` (`K=20`, `H=12`, `dt_pred=0.4 s`, CPU)",
        f"- **Safety Layer:** Existing `CollisionAvoidanceSafetyLayer` + `TrajectorySafetyAdapter` (`src/genevac/prediction/safety.py` & `controller.py`, unmodified, default thresholds: `hard_margin_m=0.05 m`, `default_radius_m=0.30 m`, `max_iterations=3`, `correction_strength=1.0`)",
        f"- **Safety Environment:** Phase 1 converted `AdaptedMIDLayout.environment_map` (preserving all 17 wall footprints, 4 static obstacles, doorway openings, and building boundaries)",
        f"- **Post-Processing Isolation:** Read-only post-processing; raw MID mean + all `K=20` raw samples are preserved untouched alongside corrected mean + `K=20` corrected samples.",
        "",
        "## 2. Exact Metric Definitions",
        "",
        "- **Trajectory-level violation:** Count (and %) of predicted trajectories (`H=12` steps) that contain at least 1 violating segment `p[k-1] -> p[k]` (anchored from last observed `(x, y)` to `pred[0]`, then `pred[k-1] -> pred[k]`).",
        "- **Timestep-level violation:** Count (and %) of individual predicted segments across all trajectories (`N_traj * 12`) that violate the geometric rule.",
        "- **Wall intersection:** Continuous swept segment intersects any of the 17 physical wall footprints (`wall_ids`) expanded by pedestrian radius (`0.30 m`).",
        "- **Obstacle intersection:** Continuous swept segment intersects any of the 4 static obstacles (`obstacle_ids`) expanded by pedestrian radius (`0.30 m`).",
        "- **Boundary violation:** Segment sub-sample lies outside `[0, 40] x [0, 30]` or within `0.30 m` of an exterior perimeter wall (excluding open exit apertures).",
        "- **Pedestrian collision risk (strictly predicted trajectories, NOT simulation collisions):** Reported under two separate lenses: (a) *Historical-extrapolation dynamic neighbor clearance* (`min_dist < 2*r + 0.05 = 0.65 m` against constant-velocity extrapolated historical neighbors, matching `TrajectorySafetyAdapter`); and (b) *Simultaneous pairwise predicted-trajectory risk* (`min_dist < 0.65 m` between pairs of active agents' predicted trajectories at matched timestamps).",
        "- **Displacement / Distortion:** Euclidean distance `||p_corr[k] - p_raw[k]||_2` reported as (a) mean across ALL horizon timesteps, (b) mean across changed timesteps only, (c) maximum single-step displacement, and (d) fraction substantially changed (`max_disp >= 0.25 m`).",
        "- **Aligned Ground-Truth Accuracy:** ADE/FDE computed strictly by aligning `(ped_id, pred_timestamp)` against genuine future authoritative `SimulationEngine` observations from an extended `8.8 s` rollout (never using predictions as ground truth).",
        "",
        "## 3. Mean-Trajectory Results (Raw MID vs Corrected MID)",
        "",
        "| Pop | Trajs | Wall Trajs (Raw -> Corr) | Wall Steps (Raw -> Corr) | Obst Trajs (Raw -> Corr) | Bnd Trajs (Raw -> Corr) | Hist-Nbr Risk Trajs (Raw -> Corr) | Pairwise Colliding Pairs (Raw -> Corr) | Infeasible / Fail |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for exp in results["experiments"]:
        m = exp["mean_trajectory_metrics"]
        w = m["wall_intersections"]
        o = m["obstacle_intersections"]
        b = m["boundary_violations"]
        hn = m["pedestrian_collision_risk_historical_extrapolation"]
        pr = m["pedestrian_collision_risk_pairwise_predicted"]
        inf = m["correction_failures_and_infeasibility"]
        lines.append(
            f"| {exp['population']} | {m['total_trajectories']} "
            f"| {w['raw_trajectories']} ({w['raw_trajectories_pct']}%) -> {w['corrected_trajectories']} ({w['corrected_trajectories_pct']}%) "
            f"| {w['raw_timesteps']} -> {w['corrected_timesteps']} "
            f"| {o['raw_trajectories']} -> {o['corrected_trajectories']} "
            f"| {b['raw_trajectories']} -> {b['corrected_trajectories']} "
            f"| {hn['raw_trajectories']} -> {hn['corrected_trajectories']} "
            f"| {pr['raw_colliding_pairs']}/{pr['total_pairs']} -> {pr['corrected_colliding_pairs']}/{pr['total_pairs']} "
            f"| {inf['infeasible_or_failed_trajectories']} ({inf['infeasible_or_failed_pct']}%) |"
        )

    lines.extend([
        "",
        "## 4. Prediction Quality Preservation, Accuracy, & Latency",
        "",
        "| Pop | Mean Disp All Steps (m) | Mean Disp Changed Steps (m) | Max Disp (m) | Substantially Changed >=0.25m | Raw ADE / Corr ADE (m) | Raw FDE / Corr FDE (m) | MID Lat Mean (ms) | Safety Lat Mean (ms) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for exp in results["experiments"]:
        m = exp["mean_trajectory_metrics"]
        d = m["quality_preservation_displacement"]
        gt = m["aligned_authoritative_ground_truth_accuracy"]
        rt = exp["runtime_ms"]
        lines.append(
            f"| {exp['population']} "
            f"| {d['mean_displacement_all_timesteps_m']:.4f} "
            f"| {d['mean_displacement_changed_timesteps_only_m']:.4f} "
            f"| {d['max_displacement_m']:.4f} "
            f"| {d['trajectories_substantially_changed_ge_0_25m']}/{m['total_trajectories']} ({d['trajectories_substantially_changed_ge_0_25m_pct']}%) "
            f"| {gt['raw_ade_m']:.3f} / {gt['corrected_ade_m']:.3f} "
            f"| {gt['raw_fde_m']:.3f} / {gt['corrected_fde_m']:.3f} "
            f"| {rt['per_agent_inference_latency_ms']['mean']:.2f} "
            f"| {rt['per_agent_safety_latency_ms']['mean']:.2f} |"
        )

    lines.extend([
        "",
        "## 5. Stochastic K=20 Sample-Level Results (Raw vs Corrected)",
        "",
        "| Pop | Total Samples | Wall Sample Trajs (Raw -> Corr) | Obst Sample Trajs (Raw -> Corr) | Bnd Sample Trajs (Raw -> Corr) | Hist-Nbr Sample Trajs (Raw -> Corr) | Infeasible Samples | Mean Disp All Steps (m) | Subst. Changed >=0.25m |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for exp in results["experiments"]:
        s = exp["stochastic_k20_sample_metrics"]
        lines.append(
            f"| {exp['population']} | {s['total_sample_trajectories']} "
            f"| {s['raw_wall_trajectories']} ({s['raw_wall_trajectories_pct']}%) -> {s['corrected_wall_trajectories']} ({s['corrected_wall_trajectories_pct']}%) "
            f"| {s['raw_obstacle_trajectories']} -> {s['corrected_obstacle_trajectories']} "
            f"| {s['raw_boundary_trajectories']} -> {s['corrected_boundary_trajectories']} "
            f"| {s['raw_historical_neighbor_trajectories']} -> {s['corrected_historical_neighbor_trajectories']} "
            f"| {s['infeasible_sample_trajectories']} ({s['infeasible_sample_pct']}%) "
            f"| {s['mean_displacement_all_timesteps_m']:.4f} "
            f"| {s['substantially_changed_samples_ge_0_25m']} ({s['substantially_changed_samples_pct']}%) |"
        )

    lines.extend([
        "",
        "## 6. Non-Mutation & Bit-Identity Verification",
        "",
        "| Pop | MID-Only == Sim-Only GT | MID+Safety == MID-Only | MID+Safety+Viz == MID-Only | Raw Preds Unchanged |",
        "|---:|:---:|:---:|:---:|:---:|",
    ])
    for exp in results["experiments"]:
        nm = exp["non_mutation_verification"]
        lines.append(
            f"| {exp['population']} "
            f"| {'PASS' if nm['bit_identical_mid_only_vs_sim_only_gt'] else 'FAIL'} "
            f"| {'PASS' if nm['bit_identical_mid_plus_safety_vs_mid_only'] else 'FAIL'} "
            f"| {'PASS' if nm['bit_identical_mid_plus_safety_and_viz_vs_mid_only'] else 'FAIL'} "
            f"| {'PASS' if nm['raw_predictions_identical_between_mid_only_and_mid_safety'] else 'FAIL'} |"
        )

    lines.extend([
        "",
        "## 7. Known Limitations & Honest Assessment",
        "",
        "1. **Neighbor avoidance scope:** `TrajectorySafetyAdapter` checks dynamic neighbor clearance against linearly extrapolated historical observations from `TrajectorySnapshot`; it does NOT jointly optimize across other agents' future stochastic MID predictions (pairwise predicted-to-predicted risk is measured independently above).",
        "2. **Accuracy caveat:** Ground-truth ADE/FDE is evaluated against Pavan's deterministic `SimulationEngine` trajectories. Eliminating wall/obstacle violations guarantees geometric feasibility, not automatically better forecasting accuracy.",
        "3. **Post-processing only:** Safety corrections do not actuate or control pedestrians in `SimulationEngine`.",
        "",
        "## 8. Captured Screenshots",
        "",
    ])
    for exp in results["experiments"]:
        sc = exp["screenshots"]
        if sc["safety_overlay"]:
            lines.append(f"- Pop {exp['population']} (MID + Safety): `{sc['safety_overlay']}`")
        if sc["raw_only_comparison"]:
            lines.append(f"- Pop {exp['population']} (Safety Disabled / Phase 3 mode): `{sc['raw_only_comparison']}`")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pygame.init()
    pygame.font.init()
    try:
        building = load_building(BUILDING_MAIN_JSON)
        safety_cfg = SafetyConfig()
        experiments = []
        for pop in (4, 8, 16):
            print(f"[Phase 4] Running controlled validation for N={pop} pedestrians...", flush=True)
            exp = _run_population_experiment(
                building=building,
                population=pop,
                seed=42,
                eval_steps=40,
                screenshot_step=24,
                safety_config=safety_cfg,
            )
            experiments.append(exp)
            m = exp["mean_trajectory_metrics"]
            w = m["wall_intersections"]
            d = m["quality_preservation_displacement"]
            gt = m["aligned_authoritative_ground_truth_accuracy"]
            rt = exp["runtime_ms"]
            print(
                f"  N={pop:2d} | Wall trajs: {w['raw_trajectories']}->{w['corrected_trajectories']}/{m['total_trajectories']} "
                f"| Wall steps: {w['raw_timesteps']}->{w['corrected_timesteps']}/{m['total_timesteps']} "
                f"| Infeas: {m['correction_failures_and_infeasibility']['infeasible_or_failed_trajectories']} "
                f"| MeanDisp: {d['mean_displacement_all_timesteps_m']:.3f}m MaxDisp: {d['max_displacement_m']:.3f}m "
                f"| ADE: {gt['raw_ade_m']:.3f}->{gt['corrected_ade_m']:.3f}m "
                f"| MID: {rt['per_agent_inference_latency_ms']['mean']:.1f}ms Safe: {rt['per_agent_safety_latency_ms']['mean']:.1f}ms "
                f"| BitId: {exp['non_mutation_verification']}",
                flush=True,
            )

        payload: Dict[str, Any] = {
            "phase": "Phase 4 — MID Prediction Safety-Layer Integration",
            "metadata": {
                "layout_path": str(BUILDING_MAIN_JSON.relative_to(REPO_ROOT)).replace("\\", "/"),
                "checkpoint_path": str(CKPT_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
                "predictor_class": "EvacuationMIDPredictor",
                "safety_layer": "TrajectorySafetyAdapter(CollisionAvoidanceSafetyLayer)",
                "safety_environment_mode": "environment_map",
                "safety_config": {
                    "hard_margin_m": safety_cfg.hard_margin_m,
                    "default_radius_m": safety_cfg.default_radius_m,
                    "min_pedestrian_separation_m": safety_cfg.min_pedestrian_separation_m,
                    "max_correction_distance_m": safety_cfg.max_correction_distance_m,
                    "collision_tolerance_m": safety_cfg.collision_tolerance_m,
                    "max_iterations": safety_cfg.max_iterations,
                    "correction_strength": safety_cfg.correction_strength,
                },
                "substantial_change_threshold_m": SUBSTANTIAL_CHANGE_THRESHOLD_M,
                "moderate_change_threshold_m": MODERATE_CHANGE_THRESHOLD_M,
            },
            "experiments": experiments,
        }
        json_path = OUT_DIR / "phase4_mid_safety_results.json"
        md_path = OUT_DIR / "PHASE4_MID_SAFETY_REPORT.md"
        json_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
        _write_markdown_report(payload, md_path)
        print(f"[Phase 4] Saved JSON report: {json_path}", flush=True)
        print(f"[Phase 4] Saved Markdown report: {md_path}", flush=True)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
