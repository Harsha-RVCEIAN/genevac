# Module B — Shared Prediction & Evaluation Architecture (Phase 1)

## 1. Purpose and Design Principles

This document defines the shared prediction, evaluation, context, and trajectory-safety architecture for GenEvac-Sentinel Module B. It enables **Constant Velocity**, **Social-LSTM** (Phase 3), **Trajectron++** (Phase 3), and **Layout-Conditioned MID** (Phase 4) to plug into the same evaluation and safety pathways without modifying existing immutable public contracts.

**Preserved public contracts (backward-compatible):**
- `EvaluationSample` (`genevac.prediction.evaluation`)
- `TrajectorySnapshot`, `TrajectoryObservation`, `PredictedPosition`, `TrajectoryPrediction` (`genevac.prediction.data_contract`)
- `MultiTrajectoryPrediction` (`genevac.prediction.mid`)
- `PredictionEvaluator` (`genevac.prediction.evaluation`)
- `CollisionAvoidanceSafetyLayer` (`genevac.prediction.controller`)

**Coordinate and time conventions:**
- Spatial units: **metres**, top-left origin `(0, 0)`, `+X` right, `+Y` down.
- Temporal units: **seconds**; every predicted timestamp strictly exceeds `snapshot.current_timestamp`.
- Strictly read-only: predictors, context resolvers, evaluators, and safety wrappers never mutate simulation state or append predictions to history buffers.

---

## 2. Model Taxonomy (`src/genevac/prediction/interfaces.py`)

| Protocol | Role | Examples |
| --- | --- | --- |
| `TrajectoryPredictor` | Deterministic (or mean-returning) trajectory forecasting: `predict(snapshot, agent_id, horizon, prediction_interval) -> TrajectoryPrediction` | `ConstantVelocityPredictor`, future `SocialLSTM`, `EvacuationMIDPredictor` |
| `StochasticTrajectoryPredictor` | Multimodal K-sample forecasting: `predict_samples(snapshot, agent_id, k_samples, horizon, prediction_interval, seed) -> MultiTrajectoryPrediction` | `EvacuationMIDPredictor`, future `Trajectron++`, optional `Social-GAN` |
| `SimulationEvacuationBaseline` | Full multi-agent simulation-level baseline: `step()`, `is_finished()` | Authoritative `SimulationEngine`, future classical `SFM` baseline |
| `TrajectorySafetyWrapper` | Prediction-level safety post-processing: `apply(prediction, snapshot, context) -> SafeTrajectoryResult` | `TrajectorySafetyAdapter` |

Deterministic models are **never** forced to implement `predict_samples()`. Simulation-level baselines like SFM are **never** forced into `TrajectoryPredictor`.

---

## 3. Optional Prediction Context (`PredictionContext` & `PredictionContextResolver`)

To supply optional building geometry (`Building` or `EnvironmentMap`) and `target_exit_id` to context-aware models (such as Layout-Conditioned MID) without adding fields to `EvaluationSample` or `TrajectorySnapshot`:

```python
context = PredictionContext(
    environment=env_or_building,   # EnvironmentMap | Building | None
    target_exit_id="exit_east",    # validated against environment.exits; never silently substituted
    pedestrian_radius=0.3,
    metadata={"layout_id": "hall_A"},
)
resolver = StaticContextResolver(default_context=context)
evaluator = PredictionEvaluator(predictor=model, context_resolver=resolver)
```

**Invariants enforced by `PredictionContext`:**
- Future-derived keys (`future`, `ground_truth`, `ground_truth_future`, `future_positions`, `future_timestamps`, `future_observations`) are rejected with `ValueError`.
- `target_exit_id` is rejected with `TrajectoryValidationError` if `environment is None` or if the ID does not exist in `environment.exits`.
- `invoke_predictor()` and `invoke_stochastic_predictor()` inspect the target predictor's signature so context-free predictors (e.g. `ConstantVelocityPredictor`, standard `SocialLSTM`) receive only `(snapshot, agent_id, horizon, prediction_interval)` while context-aware predictors receive `context` or `(environment, target_exit_id)`.

---

## 4. Generic Deterministic & Stochastic Evaluation (`src/genevac/prediction/evaluation.py`)

`PredictionEvaluator` provides three unified pathways:

1. **Deterministic evaluation:**
   - `evaluate_sample(sample, timestep=0.1, context=None) -> TrajectoryEvaluationResult`
   - `evaluate_samples(samples, timestep=0.1, context_resolver=None) -> AggregateEvaluationReport`
2. **Generic stochastic evaluation (K sampled trajectories):**
   - `evaluate_stochastic_sample(sample, k_samples=20, timestep=0.1, context=None, seed=42) -> StochasticSampleEvaluationResult`
   - `evaluate_stochastic_samples(samples, k_samples=20, timestep=0.1, context_resolver=None, seed=42) -> StochasticEvaluationReport`
   - Reports **mean-of-K ADE/FDE** (expected error over actual K samples), **oracle best-of-K ADE/FDE** (explicitly labelled `oracle_best_of_k_*`), **mean-trajectory ADE/FDE** (evaluated separately on `mean_prediction` without conflating it with the K samples), **sample diversity**, and failed/skipped sample accounting.
3. **Raw vs. safety-adjusted evaluation:**
   - `evaluate_samples_with_safety(samples, timestep=0.1, context_resolver=None, safety_adapter=None) -> SafetyComparisonReport`
   - Keeps `raw_report` and `safe_report` completely separate alongside intervention counts, violation breakdowns, and correction magnitudes.

---

## 5. Prediction-Level Safety Wrapper (`src/genevac/prediction/safety.py`)

`CollisionAvoidanceSafetyLayer` (`controller.py`) remains unchanged for step-level movement-command safety.

`TrajectorySafetyAdapter` wraps complete predicted trajectories (`TrajectoryPrediction` or `MultiTrajectoryPrediction`):
- Checks **every segment** `p[k-1] -> p[k]` (not just the final point) against:
  - Walkable-area membership (`is_position_in_walkable_space` for `Building`; `is_walkable` for `EnvironmentMap`)
  - Continuous wall and obstacle segment intersection (`check_collision` for `Building`; Liang-Barsky segment-box test for `EnvironmentMap`)
  - Dynamic neighbor clearance over `[t_{k-1}, t_k]` using **only** historical observations in `snapshot.trajectories`
- Always returns `SafeTrajectoryResult` with both `raw_prediction` (unmodified) and `safe_prediction`, plus `violations`, `interventions_applied`, `total_correction_m`, `max_correction_m`, and `mean_correction_m`.
- If `environment` is missing or an unsupported geometry type, returns `safety_evaluated=False` with `is_raw_safe=None`, `is_adjusted_safe=None`, and an explicit `unsupported_reason` (never fabricates a fake safe result).

---

## 6. Data Flow Diagram

```text
EvaluationSample (immutable)
   ├──► sample.to_snapshot() ──► TrajectorySnapshot (history only, <= t_ref)
   └──► context_resolver.resolve(sample) ──► Optional[PredictionContext] (env, exit_id; no future)
                                                  │
                                                  ▼
                         ┌─────────────────────────────────────────┐
                         │ Predictor (CV / Social-LSTM / Traj++ /  │
                         │            Layout-Conditioned MID)      │
                         └──────────────┬──────────────────────────┘
                                        │
                    ┌───────────────────┴───────────────────┐
                    ▼                                       ▼
          TrajectoryPrediction                  MultiTrajectoryPrediction
                    │                                       │
          (optional TrajectorySafetyAdapter)                ▼
           ├── raw_prediction                   evaluate_stochastic_samples()
           └── safe_prediction                  ├── mean_of_k_ade / fde
                    │                           ├── oracle_best_of_k_ade / fde
                    ▼                           ├── mean_trajectory_ade / fde
        evaluate_samples[_with_safety]()        └── mean_sample_diversity
```

---

## 7. Plugging in Future Phases (Phase 2–4)

- **Phase 2 (Layout Raster & SFM Baseline):** Implement SFM under `SimulationEvacuationBaseline`; reuse `PredictionContext.environment` for layout raster extraction.
- **Phase 3 (Social-LSTM & Trajectron++):**
  - `SocialLSTMPredictor` implements `TrajectoryPredictor.predict(...)` (context-free by default; optional layout variant accepts `context`).
  - `TrajectronPredictor` implements both `TrajectoryPredictor.predict(...)` and `StochasticTrajectoryPredictor.predict_samples(...)` and is evaluated directly by `PredictionEvaluator.evaluate_stochastic_samples(...)`.
- **Phase 4 (Layout-Conditioned MID Upgrade):** `EvacuationMIDPredictor` continues implementing `TrajectoryPredictor` and `StochasticTrajectoryPredictor`, receiving `Building`/`EnvironmentMap` and `target_exit_id` through `PredictionContext` and evaluating with and without `TrajectorySafetyAdapter`.
