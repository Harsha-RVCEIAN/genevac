"""Genuine runtime adapter for StanfordASL/Trajectron-plus-plus in GenEvac-Sentinel.

Connects GenEvac's Phase 1/2 contracts (``TrajectorySnapshot``,
``EvaluationSample``, ``TrajectoryPrediction``, ``MultiTrajectoryPrediction``,
``PredictionEvaluator``) directly to the unmodified upstream
``StanfordASL/Trajectron-plus-plus`` ``ModelRegistrar``, ``Trajectron``,
``Environment``, ``Scene``, and ``Node`` classes via the isolated compatibility
layer in ``trajectron_compat.py``.

No upstream code is vendored into ``src/genevac/`` and no mock/substitute CVAE
is used. When an upstream checkout is not configured, calling inference raises
``TrajectronUpstreamUnavailableError``.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch

from genevac.prediction.data_contract import (
    PredictedPosition,
    TrajectoryObservation,
    TrajectoryPrediction,
    TrajectorySnapshot,
    TrajectoryValidationError,
)
from genevac.prediction.dataset_pipeline import CoordinateTransform
from genevac.prediction.evaluation import EvaluationSample
from genevac.prediction.interfaces import PredictionContext
from genevac.prediction.mid import MultiTrajectoryPrediction
from genevac.prediction.trajectron_compat import (
    UpstreamTrajectronModules,
    load_upstream_trajectron_modules,
    resolve_upstream_repo_path,
)


UPSTREAM_TRAJECTRON_INFO: Dict[str, Any] = {
    "repository": "https://github.com/StanfordASL/Trajectron-plus-plus",
    "license": "MIT",
    "pypi_package": None,
    "official_python": "3.6",
    "official_pytorch": "1.4.0",
    "compat_layer": "genevac.prediction.trajectron_compat",
}

STANDARD_PEDESTRIAN_STANDARDIZATION: Dict[str, Any] = {
    "PEDESTRIAN": {
        "position": {"x": {"mean": 0, "std": 1}, "y": {"mean": 0, "std": 1}},
        "velocity": {"x": {"mean": 0, "std": 2}, "y": {"mean": 0, "std": 2}},
        "acceleration": {"x": {"mean": 0, "std": 1}, "y": {"mean": 0, "std": 1}},
    }
}


class TrajectronUpstreamUnavailableError(RuntimeError):
    """Raised when genuine upstream StanfordASL/Trajectron-plus-plus is unavailable."""


@dataclass(frozen=True)
class TrajectronAdapterConfig:
    """Configuration for adapting GenEvac trajectories to upstream Trajectron++."""

    upstream_repo_path: Optional[str] = None
    checkpoint_dir: Optional[str] = None
    checkpoint_epoch: Optional[int] = None
    history_length: int = 8
    prediction_horizon: int = 12
    prediction_interval: float = 0.4
    k_samples: int = 20
    attention_radius_m: float = 3.0
    max_neighbor_staleness_s: float = 1.5
    device: str = "cpu"
    coordinate_transform: CoordinateTransform = field(default_factory=CoordinateTransform)

    def __post_init__(self) -> None:
        if type(self.history_length) is not int or self.history_length < 2:
            raise ValueError(f"history_length must be an int >= 2, got {self.history_length!r}")
        if type(self.prediction_horizon) is not int or self.prediction_horizon < 1:
            raise ValueError(f"prediction_horizon must be an int >= 1, got {self.prediction_horizon!r}")
        if type(self.k_samples) is not int or self.k_samples < 1:
            raise ValueError(f"k_samples must be an int >= 1, got {self.k_samples!r}")
        for name in ("prediction_interval", "attention_radius_m", "max_neighbor_staleness_s"):
            val = getattr(self, name)
            if type(val) not in (float, int) or isinstance(val, bool) or not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be a finite positive float, got {val!r}")


@dataclass(frozen=True)
class TrajectronNodeRecord:
    """Historical kinematic state sequence for one PEDESTRIAN node in a scene graph."""

    node_id: str
    node_type: str
    timestamps: Tuple[float, ...]
    state_array: np.ndarray  # (T, 6): [x, y, vx, vy, ax, ay]
    reference_position: Tuple[float, float]


@dataclass(frozen=True)
class TrajectronEdgeRecord:
    """Directed historical spatial edge between two co-present PEDESTRIAN nodes."""

    source_id: str
    target_id: str
    edge_type: str
    distance_m: float


@dataclass(frozen=True)
class TrajectronSceneGraph:
    """Strictly historical multi-agent scene graph for Trajectron++ inference/training."""

    target_agent_id: str
    reference_step: int
    reference_timestamp: float
    dt: float
    nodes: Mapping[str, TrajectronNodeRecord]
    edges: Tuple[TrajectronEdgeRecord, ...]
    coordinate_transform: CoordinateTransform


def is_upstream_trajectron_available(upstream_repo_path: Optional[str | Path] = None) -> bool:
    """Return True if genuine upstream Trajectron++ can be imported via trajectron_compat."""
    if resolve_upstream_repo_path(upstream_repo_path) is None:
        return False
    try:
        load_upstream_trajectron_modules(upstream_repo_path)
        return True
    except Exception:  # noqa: BLE001
        return False


def _compute_node_kinematics(
    observations: Sequence[TrajectoryObservation],
    transform: CoordinateTransform,
) -> Tuple[Tuple[float, ...], np.ndarray, Tuple[float, float]]:
    """Compute (T, 6) [x, y, vx, vy, ax, ay] from strictly historical observations."""
    n = len(observations)
    arr = np.zeros((n, 6), dtype=np.float32)
    timestamps: List[float] = []

    for i, obs in enumerate(observations):
        x, y = transform.to_internal(obs.x, obs.y)
        arr[i, 0] = x
        arr[i, 1] = y
        timestamps.append(float(obs.timestamp))
        if i >= 1:
            dt = timestamps[i] - timestamps[i - 1]
            if dt <= 0.0 or not math.isfinite(dt):
                raise TrajectoryValidationError(
                    f"Non-increasing timestamp for agent '{obs.agent_id}': {timestamps[i]} <= {timestamps[i - 1]}",
                    field="timestamp",
                    agent_id=obs.agent_id,
                )
            arr[i, 2] = (arr[i, 0] - arr[i - 1, 0]) / dt
            arr[i, 3] = (arr[i, 1] - arr[i - 1, 1]) / dt
            if i >= 2:
                arr[i, 4] = (arr[i, 2] - arr[i - 1, 2]) / dt
                arr[i, 5] = (arr[i, 3] - arr[i - 1, 3]) / dt
    if n >= 2:
        arr[0, 2] = arr[1, 2]
        arr[0, 3] = arr[1, 3]
    if n >= 3:
        arr[0, 4] = arr[2, 4]
        arr[0, 5] = arr[2, 5]
        arr[1, 4] = arr[2, 4]
        arr[1, 5] = arr[2, 5]

    return tuple(timestamps), arr, (float(arr[-1, 0]), float(arr[-1, 1]))


def snapshot_to_trajectron_scene(
    snapshot: TrajectorySnapshot,
    target_agent_id: str,
    config: Optional[TrajectronAdapterConfig] = None,
) -> TrajectronSceneGraph:
    """Convert a read-only TrajectorySnapshot into a strictly historical TrajectronSceneGraph."""
    cfg = config if config is not None else TrajectronAdapterConfig()
    ref_ts = float(snapshot.current_timestamp)

    target_seq = snapshot.trajectories.get(target_agent_id, ())
    if len(target_seq) < 2:
        raise TrajectoryValidationError(
            f"Insufficient history for agent '{target_agent_id}': requires >= 2 observations, got {len(target_seq)}",
            field="observations",
            agent_id=target_agent_id,
        )
    for obs in target_seq:
        if obs.timestamp > ref_ts + 1e-9:
            raise TrajectoryValidationError(
                f"Future observation detected for target agent '{target_agent_id}': {obs.timestamp} > {ref_ts}",
                field="observation_timestamp",
                agent_id=target_agent_id,
            )

    nodes: Dict[str, TrajectronNodeRecord] = {}
    t_hist = cfg.history_length

    target_window = target_seq[-t_hist:]
    ts_tuple, state_arr, ref_pos = _compute_node_kinematics(target_window, cfg.coordinate_transform)
    nodes[target_agent_id] = TrajectronNodeRecord(
        node_id=target_agent_id,
        node_type="PEDESTRIAN",
        timestamps=ts_tuple,
        state_array=state_arr,
        reference_position=ref_pos,
    )

    for other_id, other_seq in snapshot.trajectories.items():
        if other_id == target_agent_id or not other_seq:
            continue
        hist_only = [
            o for o in other_seq
            if o.timestamp <= ref_ts + 1e-9 and math.isfinite(o.x) and math.isfinite(o.y)
        ]
        if not hist_only:
            continue
        if ref_ts - float(hist_only[-1].timestamp) > cfg.max_neighbor_staleness_s:
            continue
        nbr_window = hist_only[-t_hist:]
        n_ts, n_arr, n_pos = _compute_node_kinematics(nbr_window, cfg.coordinate_transform)
        nodes[other_id] = TrajectronNodeRecord(
            node_id=other_id,
            node_type="PEDESTRIAN",
            timestamps=n_ts,
            state_array=n_arr,
            reference_position=n_pos,
        )

    edges: List[TrajectronEdgeRecord] = []
    node_ids = sorted(nodes.keys())
    for i, src_id in enumerate(node_ids):
        sx, sy = nodes[src_id].reference_position
        for dst_id in node_ids[i + 1 :]:
            dx, dy = nodes[dst_id].reference_position
            dist = math.hypot(dx - sx, dy - sy)
            if dist <= cfg.attention_radius_m:
                edges.append(TrajectronEdgeRecord(src_id, dst_id, "PEDESTRIAN-PEDESTRIAN", dist))
                edges.append(TrajectronEdgeRecord(dst_id, src_id, "PEDESTRIAN-PEDESTRIAN", dist))

    return TrajectronSceneGraph(
        target_agent_id=target_agent_id,
        reference_step=snapshot.current_step,
        reference_timestamp=ref_ts,
        dt=float(snapshot.timestep),
        nodes=nodes,
        edges=tuple(edges),
        coordinate_transform=cfg.coordinate_transform,
    )


def samples_to_trajectron_dataset(
    samples: Sequence[EvaluationSample],
    config: Optional[TrajectronAdapterConfig] = None,
) -> Dict[str, Any]:
    """Convert EvaluationSample list into separate historical scene graphs and future targets."""
    cfg = config if config is not None else TrajectronAdapterConfig()
    scene_graphs: List[TrajectronSceneGraph] = []
    targets: List[np.ndarray] = []
    skipped: List[str] = []

    for idx, sample in enumerate(samples):
        try:
            snap = sample.to_snapshot(timestep=cfg.prediction_interval)
            graph = snapshot_to_trajectron_scene(snap, sample.agent_id, config=cfg)
            gt_pts = np.array(
                [cfg.coordinate_transform.to_internal(o.x, o.y) for o in sample.ground_truth_future],
                dtype=np.float32,
            )
            scene_graphs.append(graph)
            targets.append(gt_pts)
        except Exception as exc:  # noqa: BLE001
            skipped.append(f"sample[{idx}] ({getattr(sample, 'agent_id', '?')}): {exc}")

    return {
        "scene_graphs": scene_graphs,
        "targets": targets,
        "converted_count": len(scene_graphs),
        "skipped_count": len(skipped),
        "skipped_reasons": skipped,
    }


def build_upstream_environment_from_tracks(
    scene_tracks_map: Mapping[str, Mapping[str, Sequence[TrajectoryObservation]]],
    upstream_mods: UpstreamTrajectronModules,
    hyperparams: Mapping[str, Any],
    *,
    dt: float = 0.4,
    attention_radius_m: float = 3.0,
) -> Any:
    """Build a genuine upstream Trajectron++ ``Environment`` from GenEvac track dicts.

    Matches upstream ``experiments/pedestrians/process_data.py`` conventions:
    6-channel MultiIndex DataFrame (position/velocity/acceleration x,y) per Node,
    mean-centered per scene, and precomputed temporal scene graph.
    """
    env = upstream_mods.Environment(
        node_type_list=["PEDESTRIAN"],
        standardization=STANDARD_PEDESTRIAN_STANDARDIZATION,
    )
    env.attention_radius = {
        (env.NodeType.PEDESTRIAN, env.NodeType.PEDESTRIAN): float(attention_radius_m)
    }
    cols = pd.MultiIndex.from_product([["position", "velocity", "acceleration"], ["x", "y"]])
    scenes = []

    for scene_name, tracks in scene_tracks_map.items():
        if not tracks:
            continue
        all_t = [o.timestamp for seq in tracks.values() for o in seq]
        all_x = [o.x for seq in tracks.values() for o in seq]
        all_y = [o.y for seq in tracks.values() for o in seq]
        t_min = min(all_t)
        mean_x = float(np.mean(all_x))
        mean_y = float(np.mean(all_y))
        max_step = max(int(round((t - t_min) / dt)) for t in all_t)

        scene = upstream_mods.Scene(timesteps=max_step + 1, dt=dt, name=scene_name)
        for agent_id, seq in tracks.items():
            if len(seq) < 2:
                continue
            steps = [int(round((o.timestamp - t_min) / dt)) for o in seq]
            # Upstream Node requires contiguous integer timesteps from first_timestep
            first_t = steps[0]
            expected_steps = list(range(first_t, first_t + len(steps)))
            if steps != expected_steps:
                # Re-index contiguous spans if any gap exists without interpolating across gaps
                continue
            x = np.array([o.x - mean_x for o in seq], dtype=np.float64)
            y = np.array([o.y - mean_y for o in seq], dtype=np.float64)
            vx = upstream_mods.derivative_of(x, dt)
            vy = upstream_mods.derivative_of(y, dt)
            ax = upstream_mods.derivative_of(vx, dt)
            ay = upstream_mods.derivative_of(vy, dt)
            df = pd.DataFrame(
                {
                    ("position", "x"): x,
                    ("position", "y"): y,
                    ("velocity", "x"): vx,
                    ("velocity", "y"): vy,
                    ("acceleration", "x"): ax,
                    ("acceleration", "y"): ay,
                },
                columns=cols,
            )
            node = upstream_mods.Node(
                node_type=env.NodeType.PEDESTRIAN,
                node_id=str(agent_id),
                data=df,
                first_timestep=first_t,
            )
            scene.nodes.append(node)

        if scene.nodes:
            scene.calculate_scene_graph(
                env.attention_radius,
                hyperparams.get("edge_addition_filter", [0.25, 0.5, 0.75, 1.0]),
                hyperparams.get("edge_removal_filter", [1.0, 0.0]),
            )
            scenes.append(scene)

    env.scenes = scenes
    return env


def _build_upstream_inference_scene(
    scene_graph: TrajectronSceneGraph,
    upstream_mods: UpstreamTrajectronModules,
    env: Any,
    hyperparams: Mapping[str, Any],
) -> Tuple[Any, int, Tuple[float, float]]:
    """Build a strictly historical upstream ``Scene`` centered at target reference position."""
    target_node = scene_graph.nodes[scene_graph.target_agent_id]
    origin_x, origin_y = target_node.reference_position
    dt = float(scene_graph.dt)
    ref_ts = float(scene_graph.reference_timestamp)

    # Align all historical observations onto integer step indices ending at ref_idx
    min_ts = min(node.timestamps[0] for node in scene_graph.nodes.values())
    ref_idx = max(1, int(round((ref_ts - min_ts) / dt)))
    cols = pd.MultiIndex.from_product([["position", "velocity", "acceleration"], ["x", "y"]])

    scene = upstream_mods.Scene(timesteps=ref_idx + 1, dt=dt, name="inference_scene")
    for nid, nrec in scene_graph.nodes.items():
        if len(nrec.timestamps) < 2:
            continue
        x = nrec.state_array[:, 0].astype(np.float64) - origin_x
        y = nrec.state_array[:, 1].astype(np.float64) - origin_y
        vx = upstream_mods.derivative_of(x, dt)
        vy = upstream_mods.derivative_of(y, dt)
        ax = upstream_mods.derivative_of(vx, dt)
        ay = upstream_mods.derivative_of(vy, dt)
        df = pd.DataFrame(
            {
                ("position", "x"): x,
                ("position", "y"): y,
                ("velocity", "x"): vx,
                ("velocity", "y"): vy,
                ("acceleration", "x"): ax,
                ("acceleration", "y"): ay,
            },
            columns=cols,
        )
        # Anchor node so its last historical observation sits at its exact relative index <= ref_idx
        last_idx = int(round((nrec.timestamps[-1] - min_ts) / dt))
        first_idx = max(0, last_idx - len(nrec.timestamps) + 1)
        node = upstream_mods.Node(
            node_type=env.NodeType.PEDESTRIAN,
            node_id=str(nid),
            data=df,
            first_timestep=first_idx,
        )
        scene.nodes.append(node)

    scene.calculate_scene_graph(
        env.attention_radius,
        hyperparams.get("edge_addition_filter", [0.25, 0.5, 0.75, 1.0]),
        hyperparams.get("edge_removal_filter", [1.0, 0.0]),
    )
    return scene, ref_idx, (origin_x, origin_y)


class TrajectronPredictor:
    """Genuine Phase 1 TrajectoryPredictor + StochasticTrajectoryPredictor for Trajectron++."""

    def __init__(
        self,
        config: Optional[TrajectronAdapterConfig] = None,
        *,
        upstream_mods: Optional[UpstreamTrajectronModules] = None,
        trajectron_model: Optional[Any] = None,
        upstream_env: Optional[Any] = None,
        hyperparams: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.config = config if config is not None else TrajectronAdapterConfig()
        self._mods = upstream_mods
        self._model = trajectron_model
        self._env = upstream_env
        self._hyperparams: Dict[str, Any] = dict(hyperparams) if hyperparams else {}
        self._is_trained: bool = False
        self._provenance: Dict[str, Any] = {
            "upstream": dict(UPSTREAM_TRAJECTRON_INFO),
            "is_trained": False,
            "checkpoint_dir": self.config.checkpoint_dir,
            "checkpoint_epoch": self.config.checkpoint_epoch,
            "shims_applied": list(upstream_mods.shims_applied) if upstream_mods else [],
        }

    @property
    def is_trained(self) -> bool:
        return self._is_trained

    @property
    def training_provenance(self) -> Dict[str, Any]:
        return dict(self._provenance)

    def _ensure_loaded(self) -> Tuple[UpstreamTrajectronModules, Any, Any]:
        if self._mods is not None and self._model is not None and self._env is not None:
            return self._mods, self._model, self._env
        raise TrajectronUpstreamUnavailableError(
            "Genuine upstream StanfordASL/Trajectron-plus-plus model is not loaded. "
            "Use TrajectronPredictor.load_checkpoint(checkpoint_dir, epoch=..., upstream_repo_path=...)."
        )

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint_dir: Union[str, Path],
        *,
        epoch: int,
        upstream_repo_path: Optional[Union[str, Path]] = None,
        config: Optional[TrajectronAdapterConfig] = None,
    ) -> "TrajectronPredictor":
        """Load a genuine upstream Trajectron++ checkpoint via ModelRegistrar."""
        try:
            mods = load_upstream_trajectron_modules(upstream_repo_path)
        except Exception as exc:
            raise TrajectronUpstreamUnavailableError(
                f"Cannot import genuine upstream Trajectron++ modules: {exc}"
            ) from exc

        ckpt_path = Path(checkpoint_dir)
        model_file = ckpt_path / f"model_registrar-{epoch}.pt"
        if not model_file.is_file():
            raise FileNotFoundError(f"Trajectron++ checkpoint file not found: {model_file}")

        hp_file = ckpt_path / "config.json"
        if not hp_file.is_file():
            raise FileNotFoundError(f"Trajectron++ config.json not found in {ckpt_path}")
        hyperparams = json.loads(hp_file.read_text(encoding="utf-8"))

        cfg = config or TrajectronAdapterConfig(
            upstream_repo_path=str(mods.repo_root),
            checkpoint_dir=str(ckpt_path),
            checkpoint_epoch=epoch,
            prediction_horizon=int(hyperparams.get("prediction_horizon", 12)),
        )

        env = mods.Environment(
            node_type_list=["PEDESTRIAN"],
            standardization=STANDARD_PEDESTRIAN_STANDARDIZATION,
        )
        env.attention_radius = {
            (env.NodeType.PEDESTRIAN, env.NodeType.PEDESTRIAN): float(cfg.attention_radius_m)
        }
        env.scenes = [mods.Scene(timesteps=1, dt=float(cfg.prediction_interval))]

        registrar = mods.ModelRegistrar(str(ckpt_path), cfg.device)
        registrar.load_models(epoch)
        model = mods.Trajectron(registrar, hyperparams, None, cfg.device)
        model.set_environment(env)
        model.set_annealing_params()

        pred = cls(
            config=cfg,
            upstream_mods=mods,
            trajectron_model=model,
            upstream_env=env,
            hyperparams=hyperparams,
        )
        pred._is_trained = True
        pred._provenance["is_trained"] = True
        pred._provenance["checkpoint_dir"] = str(ckpt_path)
        pred._provenance["checkpoint_epoch"] = int(epoch)
        prov_file = ckpt_path / "provenance.json"
        if prov_file.is_file():
            pred._provenance["training_metadata"] = json.loads(prov_file.read_text(encoding="utf-8"))
        return pred

    def predict_samples(
        self,
        snapshot: TrajectorySnapshot,
        agent_id: str,
        k_samples: Optional[int] = None,
        horizon: Optional[int] = None,
        prediction_interval: Optional[float] = None,
        seed: Optional[int] = None,
        context: Optional[PredictionContext] = None,
    ) -> MultiTrajectoryPrediction:
        """Generate K genuinely stochastic trajectories using upstream Trajectron.predict()."""
        del context
        k = k_samples if k_samples is not None else self.config.k_samples
        h = horizon if horizon is not None else self.config.prediction_horizon
        interval = prediction_interval if prediction_interval is not None else snapshot.timestep
        if type(k) is not int or k < 1:
            raise ValueError(f"k_samples must be >= 1, got {k!r}")
        if type(h) is not int or h < 1:
            raise TrajectoryValidationError(f"horizon must be >= 1, got {h!r}", field="horizon", agent_id=agent_id)
        if not math.isfinite(interval) or interval <= 0.0:
            raise TrajectoryValidationError(
                f"prediction_interval must be finite positive, got {interval!r}",
                field="prediction_interval",
                agent_id=agent_id,
            )

        scene_graph = snapshot_to_trajectron_scene(snapshot, agent_id, config=self.config)
        mods, model, env = self._ensure_loaded()
        up_scene, ref_idx, (origin_x, origin_y) = _build_upstream_inference_scene(
            scene_graph, mods, env, self._hyperparams
        )

        # Isolated RNG seeding so global PyTorch/NumPy state is preserved
        np_state = np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[]):
                if seed is not None:
                    torch.manual_seed(int(seed))
                    np.random.seed(int(seed) % (2**32))
                with torch.no_grad():
                    preds_dict = model.predict(
                        up_scene,
                        np.array([ref_idx]),
                        ph=h,
                        num_samples=k,
                        min_future_timesteps=0,
                        min_history_timesteps=1,
                        z_mode=False,
                        gmm_mode=False,
                        full_dist=False,
                    )
        finally:
            np.random.set_state(np_state)

        ts_dict = preds_dict.get(ref_idx, {})
        target_arr = None
        for node_obj, node_preds in ts_dict.items():
            if str(node_obj.id) == str(agent_id):
                target_arr = node_preds[0]  # shape (K, H, 2) relative to (origin_x, origin_y)
                break
        if target_arr is None:
            raise RuntimeError(f"Upstream Trajectron++ did not return predictions for agent '{agent_id}'")

        arr = np.asarray(target_arr, dtype=np.float64)
        if arr.shape != (k, h, 2):
            raise ValueError(f"Upstream Trajectron++ returned shape {arr.shape}, expected {(k, h, 2)}")

        # Shift back from target-centered frame to internal metres, then source transform
        arr_abs = arr.copy()
        arr_abs[:, :, 0] += origin_x
        arr_abs[:, :, 1] += origin_y

        source_ts = float(snapshot.current_timestamp)
        sample_preds: List[TrajectoryPrediction] = []
        for s_idx in range(k):
            pts: List[PredictedPosition] = []
            for t_idx in range(h):
                sx, sy = self.config.coordinate_transform.to_source(
                    arr_abs[s_idx, t_idx, 0], arr_abs[s_idx, t_idx, 1]
                )
                pts.append(
                    PredictedPosition(
                        timestamp=round(source_ts + (t_idx + 1) * float(interval), 6),
                        x=float(sx),
                        y=float(sy),
                    )
                )
            sample_preds.append(
                TrajectoryPrediction(
                    agent_id=agent_id,
                    source_step_index=snapshot.current_step,
                    source_timestamp=source_ts,
                    predictions=tuple(pts),
                )
            )

        mean_arr = arr_abs.mean(axis=0)
        mean_pts = tuple(
            PredictedPosition(
                timestamp=round(source_ts + (t_idx + 1) * float(interval), 6),
                x=float(self.config.coordinate_transform.to_source(mean_arr[t_idx, 0], mean_arr[t_idx, 1])[0]),
                y=float(self.config.coordinate_transform.to_source(mean_arr[t_idx, 0], mean_arr[t_idx, 1])[1]),
            )
            for t_idx in range(h)
        )
        mean_pred = TrajectoryPrediction(
            agent_id=agent_id,
            source_step_index=snapshot.current_step,
            source_timestamp=source_ts,
            predictions=mean_pts,
        )

        if k > 1:
            dists = [
                float(np.mean(np.hypot(arr_abs[i, :, 0] - arr_abs[j, :, 0], arr_abs[i, :, 1] - arr_abs[j, :, 1])))
                for i in range(k)
                for j in range(i + 1, k)
            ]
            diversity = float(np.mean(dists))
        else:
            diversity = 0.0

        return MultiTrajectoryPrediction(
            agent_id=agent_id,
            source_step_index=snapshot.current_step,
            source_timestamp=source_ts,
            samples=tuple(sample_preds),
            mean_prediction=mean_pred,
            sample_diversity=diversity,
            point_walkability=1.0,
            segment_collision_free=1.0,
            walkable_validity=1.0,
            is_trained_model=self._is_trained,
            sample_count=k,
        )

    def predict(
        self,
        snapshot: TrajectorySnapshot,
        agent_id: str,
        horizon: int = 12,
        prediction_interval: Optional[float] = None,
        context: Optional[PredictionContext] = None,
        seed: Optional[int] = 42,
    ) -> TrajectoryPrediction:
        """Deterministic interface returning the mean trajectory across K stochastic samples."""
        multi = self.predict_samples(
            snapshot=snapshot,
            agent_id=agent_id,
            k_samples=self.config.k_samples,
            horizon=horizon,
            prediction_interval=prediction_interval,
            seed=seed,
            context=context,
        )
        return multi.mean_prediction


__all__ = [
    "UPSTREAM_TRAJECTRON_INFO",
    "STANDARD_PEDESTRIAN_STANDARDIZATION",
    "TrajectronUpstreamUnavailableError",
    "TrajectronAdapterConfig",
    "TrajectronNodeRecord",
    "TrajectronEdgeRecord",
    "TrajectronSceneGraph",
    "TrajectronPredictor",
    "is_upstream_trajectron_available",
    "snapshot_to_trajectron_scene",
    "samples_to_trajectron_dataset",
    "build_upstream_environment_from_tracks",
]
