"""Pygame renderer for GenEvac building geometry and pedestrian state.

This module is deliberately duck-typed: it accepts the public building,
viewport, engine, and registry objects used by the GenEvac/Pavan simulation
without importing or modifying the simulation engine itself.

Expected integration contract:
    EnvironmentRenderer().draw(screen, building, viewport, engine=engine)
    EnvironmentRenderer()._draw_pedestrians(screen, registry, viewport)

Coordinates are world-space metres. Conversion to pixels is delegated to the
provided viewport.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import pygame
except ImportError:  # Allow importing this module in non-visual test environments.
    pygame = None  # type: ignore[assignment]


Color = Tuple[int, int, int]


class WorldViewport:
    """Uniform-scale world-to-screen coordinate transform (top-left origin, +X right, +Y down).

    Mirrors Pavan's ``Viewport`` convention in metres without flipping axes or distorting aspect ratio.
    """

    def __init__(
        self,
        world_width: float,
        world_height: float,
        screen_width: int,
        screen_height: int,
        margin: float = 36.0,
        top_offset: float = 44.0,
        bottom_offset: float = 36.0,
        right_panel_width: int = 0,
    ) -> None:
        if world_width <= 0.0 or world_height <= 0.0:
            raise ValueError("world_width and world_height must be strictly positive")
        self.world_width = float(world_width)
        self.world_height = float(world_height)
        self.screen_width = int(screen_width)
        self.screen_height = int(screen_height)
        self.margin = float(margin)
        self.top_offset = float(top_offset)
        self.bottom_offset = float(bottom_offset)
        self.right_panel_width = int(right_panel_width)
        self.recalculate()

    def recalculate(self) -> None:
        drawable_w = max(10.0, float(self.screen_width - self.right_panel_width) - 2.0 * self.margin)
        drawable_h = max(10.0, float(self.screen_height) - self.top_offset - self.bottom_offset)
        self.scale = min(drawable_w / float(self.world_width), drawable_h / float(self.world_height))
        self.building_px_w = float(self.world_width) * self.scale
        self.building_px_h = float(self.world_height) * self.scale
        self.offset_x = self.margin + (drawable_w - self.building_px_w) / 2.0
        self.offset_y = self.top_offset + (drawable_h - self.building_px_h) / 2.0

    def world_to_screen_point(self, point: Any) -> Tuple[float, float]:
        if isinstance(point, (tuple, list)):
            wx, wy = float(point[0]), float(point[1])
        else:
            wx, wy = float(point.x), float(point.y)
        return (self.offset_x + wx * self.scale, self.offset_y + wy * self.scale)

    def world_to_screen_dim(self, meters: float) -> float:
        return float(meters) * self.scale

    @property
    def building_screen_bounds(self) -> Tuple[float, float, float, float]:
        return (self.offset_x, self.offset_y, self.building_px_w, self.building_px_h)


class EnvironmentRenderer:
    """Render a building plan and its pedestrians onto a Pygame surface."""

    BACKGROUND: Color = (17, 24, 39)
    FLOOR: Color = (235, 239, 243)
    FLOOR_BORDER: Color = (100, 116, 139)
    OBSTACLE: Color = (217, 119, 6)
    WALL: Color = (51, 65, 85)
    EXIT_OPEN: Color = (34, 197, 94)
    EXIT_CLOSED: Color = (239, 68, 68)
    PEDESTRIAN: Color = (37, 99, 235)
    PEDESTRIAN_BLOCKED: Color = (245, 158, 11)
    OBSERVED_TRAJECTORY: Color = (37, 99, 235)
    STOCHASTIC_SAMPLE: Color = (14, 165, 233)
    STOCHASTIC_SAMPLE_RGBA: Tuple[int, int, int, int] = (14, 165, 233, 85)
    MEAN_PREDICTION: Color = (234, 88, 12)
    RAW_PREDICTION: Color = (245, 158, 11)
    SAFE_PREDICTION: Color = (16, 185, 129)
    CORRECTION_VECTOR: Color = (217, 70, 239)
    SAFETY_WARNING: Color = (239, 68, 68)
    PANEL_BG_RGBA: Tuple[int, int, int, int] = (15, 23, 42, 232)
    PANEL_BORDER: Color = (71, 85, 105)
    TEXT_LIGHT: Color = (241, 245, 249)
    TEXT_MUTED: Color = (148, 163, 184)

    def __init__(self, *, draw_labels: bool = True, pedestrian_outline: bool = True) -> None:
        self.draw_labels = bool(draw_labels)
        self.pedestrian_outline = bool(pedestrian_outline)
        self._font: Any = None
        self._small_font: Any = None
        self.last_render_summary: Dict[str, Any] = {}

    @staticmethod
    def _require_pygame() -> Any:
        if pygame is None:
            raise RuntimeError(
                "pygame is required for rendering. Install it with `pip install pygame`."
            )
        return pygame

    @staticmethod
    def _value(obj: Any, *names: str, default: Any = None) -> Any:
        """Return the first available attribute/key from an object."""
        for name in names:
            if isinstance(obj, dict) and name in obj:
                return obj[name]
            if hasattr(obj, name):
                return getattr(obj, name)
        return default

    @classmethod
    def _xy(cls, point: Any) -> Tuple[float, float]:
        if point is None:
            raise ValueError("A world-space point cannot be None")
        if isinstance(point, (tuple, list)) and len(point) >= 2:
            return float(point[0]), float(point[1])
        return (
            float(cls._value(point, "x", default=0.0)),
            float(cls._value(point, "y", default=0.0)),
        )

    @classmethod
    def _rect_values(cls, bounds: Any) -> Tuple[float, float, float, float]:
        """Normalize Rect-like objects and (x, y, width, height) sequences."""
        if isinstance(bounds, (tuple, list)) and len(bounds) >= 4:
            x, y, a, b = map(float, bounds[:4])
            # A sequence is interpreted as x, y, width, height.
            return x, y, max(0.0, a), max(0.0, b)
        x = float(cls._value(bounds, "x", "left", default=0.0))
        y = float(cls._value(bounds, "y", "top", default=0.0))
        width = float(cls._value(bounds, "width", default=0.0))
        height = float(cls._value(bounds, "height", default=0.0))
        return x, y, max(0.0, width), max(0.0, height)

    @staticmethod
    def _iter(value: Any) -> Iterable[Any]:
        if value is None:
            return ()
        if isinstance(value, dict):
            return value.values()
        try:
            return iter(value)
        except TypeError:
            return ()

    @staticmethod
    def _screen_point(viewport: Any, point: Any) -> Tuple[int, int]:
        converted = viewport.world_to_screen_point(point)
        return int(round(converted[0])), int(round(converted[1]))

    @staticmethod
    def _screen_dim(viewport: Any, value: float) -> int:
        converter = getattr(viewport, "world_to_screen_dim", None)
        if callable(converter):
            res: Any = converter(float(value))
            return max(1, int(round(abs(float(res)))))
        return max(1, int(round(abs(float(value)))))

    def _fonts(self) -> None:
        pg = self._require_pygame()
        if self._font is None:
            self._font = pg.font.Font(None, 20)
        if self._small_font is None:
            self._small_font = pg.font.Font(None, 16)

    def draw(
        self,
        screen: Any,
        building: Any,
        viewport: Any,
        *,
        engine: Optional[Any] = None,
        show_predictions: bool = False,
        show_stochastic_samples: bool = False,
        max_stochastic_samples: int = 20,
        show_status_panel: bool = False,
        selected_pedestrian_id: Optional[str] = None,
        predictions: Optional[Any] = None,
        trajectory_snapshot: Optional[Any] = None,
        show_safety_overlay: bool = True,
    ) -> None:
        """Draw floor, obstacles, walls, exits, pedestrians, and optional MID prediction overlays."""
        pg = self._require_pygame()
        if screen is None or building is None or viewport is None:
            raise ValueError("screen, building, and viewport are required")

        screen.fill(self.BACKGROUND)
        self._draw_floor(screen, building, viewport)
        self._draw_obstacles(screen, building, viewport)
        self._draw_walls(screen, building, viewport)
        self._draw_exits(screen, building, viewport)

        resolved_preds = predictions
        resolved_snap = trajectory_snapshot
        if engine is not None:
            if resolved_preds is None:
                resolved_preds = self._value(engine, "latest_predictions")
            if resolved_snap is None:
                pred_svc = self._value(engine, "prediction_service")
                resolved_snap = self._value(pred_svc, "latest_snapshot") if pred_svc is not None else None

        if show_predictions and resolved_preds:
            self.draw_predictions(
                screen,
                viewport,
                resolved_preds,
                trajectory_snapshot=resolved_snap,
                building=building,
                show_stochastic_samples=show_stochastic_samples,
                max_stochastic_samples=max_stochastic_samples,
                selected_pedestrian_id=selected_pedestrian_id,
                show_safety_overlay=show_safety_overlay,
            )

        if engine is not None:
            registry = self._value(engine, "registry")
            if registry is not None:
                self._draw_pedestrians(screen, registry, viewport)

        if show_status_panel:
            clock = self._value(engine, "clock") if engine is not None else None
            sim_ts = self._value(clock, "timestamp") if clock is not None else None
            step_idx = self._value(clock, "step_count") if clock is not None else None
            self.draw_prediction_status_panel(
                screen,
                resolved_preds or {},
                selected_pedestrian_id=selected_pedestrian_id,
                sim_timestamp=sim_ts,
                step_index=step_idx,
                show_safety_overlay=show_safety_overlay,
            )

    def _draw_floor(self, screen: Any, building: Any, viewport: Any) -> None:
        pg = self._require_pygame()
        bounds = getattr(viewport, "building_screen_bounds", None)
        if bounds is not None and len(bounds) >= 4:
            rect = pg.Rect(*(int(round(v)) for v in bounds))
            pg.draw.rect(screen, self.FLOOR, rect)
            pg.draw.rect(screen, self.FLOOR_BORDER, rect, width=2)
            return

        width = float(self._value(building, "width", default=0.0))
        height = float(self._value(building, "height", default=0.0))
        top_left = self._screen_point(viewport, (0.0, 0.0))
        bottom_right = self._screen_point(viewport, (width, height))
        rect = pg.Rect(
            min(top_left[0], bottom_right[0]),
            min(top_left[1], bottom_right[1]),
            abs(bottom_right[0] - top_left[0]),
            abs(bottom_right[1] - top_left[1]),
        )
        pg.draw.rect(screen, self.FLOOR, rect)
        pg.draw.rect(screen, self.FLOOR_BORDER, rect, width=2)

    def _draw_obstacles(self, screen: Any, building: Any, viewport: Any) -> None:
        pg = self._require_pygame()
        for obstacle in self._iter(self._value(building, "obstacles", default=())):
            bounds = self._value(obstacle, "bounds")
            if bounds is None:
                continue
            x, y, width, height = self._rect_values(bounds)
            p1 = self._screen_point(viewport, (x, y))
            p2 = self._screen_point(viewport, (x + width, y + height))
            rect = pg.Rect(
                min(p1[0], p2[0]),
                min(p1[1], p2[1]),
                max(1, abs(p2[0] - p1[0])),
                max(1, abs(p2[1] - p1[1])),
            )
            pg.draw.rect(screen, self.OBSTACLE, rect, border_radius=2)
            if self.draw_labels:
                self._fonts()
                label = self._value(obstacle, "id", "name")
                if label:
                    text = self._small_font.render(str(label), True, (248, 250, 252))
                    screen.blit(text, (rect.x + 3, rect.y + 2))

    def _draw_walls(self, screen: Any, building: Any, viewport: Any) -> None:
        pg = self._require_pygame()
        for wall in self._iter(self._value(building, "walls", default=())):
            segment = self._value(wall, "segment", default=wall)
            start = self._value(segment, "start", "p1", "a")
            end = self._value(segment, "end", "p2", "b")
            if start is None or end is None:
                continue
            pg.draw.line(
                screen,
                self.WALL,
                self._screen_point(viewport, self._xy(start)),
                self._screen_point(viewport, self._xy(end)),
                width=4,
            )

    def _draw_exits(self, screen: Any, building: Any, viewport: Any) -> None:
        pg = self._require_pygame()
        for exit_obj in self._iter(self._value(building, "exits", default=())):
            segment = self._value(exit_obj, "segment")
            if segment is None:
                continue
            start = self._value(segment, "start")
            end = self._value(segment, "end")
            if start is None or end is None:
                continue
            is_open = self._value(exit_obj, "is_open", "opened", default=True)
            color = self.EXIT_OPEN if bool(is_open) else self.EXIT_CLOSED
            p1 = self._screen_point(viewport, self._xy(start))
            p2 = self._screen_point(viewport, self._xy(end))
            pg.draw.line(screen, color, p1, p2, width=7)
            if self.draw_labels:
                self._fonts()
                label = self._value(exit_obj, "id", "name", default="EXIT")
                mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
                text = self._small_font.render(str(label), True, color)
                screen.blit(text, (mid[0] + 4, mid[1] - 16))

    @classmethod
    def _registry_pedestrians(cls, registry: Any) -> Iterable[Any]:
        """Support common registry APIs without assuming one implementation."""
        for name in ("all", "get_all", "get_pedestrians", "values"):
            method = getattr(registry, name, None)
            if callable(method):
                try:
                    return cls._iter(method())
                except TypeError:
                    continue
        pedestrians = cls._value(registry, "pedestrians", "_pedestrians", "agents")
        if pedestrians is not None:
            return cls._iter(pedestrians)
        if isinstance(registry, (dict, list, tuple, set)):
            return cls._iter(registry)
        return ()

    def _draw_pedestrians(self, screen: Any, registry: Any, viewport: Any) -> None:
        """Draw registered pedestrians; kept public-compatible with integrated_app."""
        pg = self._require_pygame()
        for pedestrian in self._registry_pedestrians(registry):
            position = self._value(pedestrian, "position")
            if position is None:
                continue
            try:
                center = self._screen_point(viewport, self._xy(position))
            except (TypeError, ValueError, AttributeError):
                continue

            radius_world = float(self._value(pedestrian, "radius", default=0.22))
            radius_px = self._screen_dim(viewport, radius_world)
            status = self._value(pedestrian, "status", default="")
            status_text = str(getattr(status, "value", status)).lower()
            if "evac" in status_text:
                color = self.EXIT_OPEN
            elif "block" in status_text or "inactive" in status_text:
                color = (245, 158, 11)
            else:
                color = self.PEDESTRIAN

            pg.draw.circle(screen, color, center, radius_px)
            if self.pedestrian_outline:
                pg.draw.circle(screen, (15, 23, 42), center, radius_px, width=1)

            if self.draw_labels:
                pedestrian_id = self._value(pedestrian, "id", "agent_id")
                if pedestrian_id is not None:
                    self._fonts()
                    label = self._small_font.render(str(pedestrian_id), True, (15, 23, 42))
                    screen.blit(label, (center[0] + radius_px + 2, center[1] - radius_px - 2))

    def _draw_dashed_polyline(
        self,
        screen: Any,
        points: Sequence[Tuple[int, int]],
        color: Color,
        width: int = 2,
    ) -> None:
        pg = self._require_pygame()
        for idx in range(len(points) - 1):
            if idx % 2 == 0:
                pg.draw.line(screen, color, points[idx], points[idx + 1], width)

    @staticmethod
    def _finite_screen_points(viewport: Any, coords: Sequence[Tuple[float, float]]) -> Optional[List[Tuple[int, int]]]:
        pts: List[Tuple[int, int]] = []
        for x, y in coords:
            if not (math.isfinite(x) and math.isfinite(y)):
                return None
            conv = viewport.world_to_screen_point((x, y))
            pts.append((int(round(conv[0])), int(round(conv[1]))))
        return pts

    @staticmethod
    def _extract_records(predictions: Any) -> List[Any]:
        if predictions is None:
            return []
        if hasattr(predictions, "values") and callable(predictions.values):
            return list(predictions.values())
        return list(EnvironmentRenderer._iter(predictions))

    @staticmethod
    def _status_str(rec: Any) -> str:
        st = getattr(rec, "status", "OK")
        return str(getattr(st, "value", st)).strip().upper()

    @staticmethod
    def _record_agent_id(rec: Any) -> str:
        return str(getattr(rec, "agent_id", getattr(rec, "pedestrian_id", ""))).strip()

    def _find_exit_midpoint(self, building: Any, exit_id: Optional[str]) -> Optional[Tuple[float, float]]:
        if building is None or not exit_id:
            return None
        for ex in self._iter(self._value(building, "exits", default=())):
            if str(self._value(ex, "id", default="")) == str(exit_id):
                pos = self._value(ex, "position")
                if pos is not None:
                    return self._xy(pos)
                seg = self._value(ex, "segment")
                if seg is not None:
                    s_xy = self._xy(self._value(seg, "start"))
                    e_xy = self._xy(self._value(seg, "end"))
                    return (0.5 * (s_xy[0] + e_xy[0]), 0.5 * (s_xy[1] + e_xy[1]))
        return None

    def draw_predictions(
        self,
        screen: Any,
        viewport: Any,
        predictions: Any,
        *,
        trajectory_snapshot: Optional[Any] = None,
        building: Optional[Any] = None,
        show_stochastic_samples: bool = False,
        max_stochastic_samples: int = 20,
        selected_pedestrian_id: Optional[str] = None,
        show_safety_overlay: bool = True,
    ) -> Dict[str, Any]:
        """Render observed history, K stochastic MID samples, mean predictions, and target exits.

        Supports both ``PedestrianMIDPredictionRecord`` (from ``MIDSimulationBridge``) and
        ``AgentPredictionRecord`` (from ``SimulationPredictionService``). When safety mode is
        active on a record and ``show_safety_overlay=True``, distinguishes raw MID mean
        (dashed amber), corrected MID mean (solid emerald green), and safety violation vectors.
        When safety mode is disabled, preserves exact Phase 3 rendering.
        """
        pg = self._require_pygame()
        records = self._extract_records(predictions)
        traj_map = getattr(trajectory_snapshot, "trajectories", {}) if trajectory_snapshot is not None else {}

        rendered_ids: List[str] = []
        skipped_non_ok_ids: List[str] = []
        stochastic_samples_drawn = 0
        mean_trajectories_drawn = 0
        safe_trajectories_drawn = 0
        observed_histories_drawn = 0
        safety_correction_vectors_drawn = 0

        # Translucent overlay surface for non-obstructive K=20 stochastic sample fans
        alpha_overlay: Any = None
        if show_stochastic_samples:
            alpha_overlay = pg.Surface(screen.get_size(), pg.SRCALPHA)

        for rec in records:
            aid = self._record_agent_id(rec)
            if self._status_str(rec) != "OK":
                if aid:
                    skipped_non_ok_ids.append(aid)
                continue

            # 1. Observed historical trajectory (solid blue)
            obs_seq = traj_map.get(aid, ())
            anchor_world: Optional[Tuple[float, float]] = None
            if obs_seq:
                obs_world = [(float(o.x), float(o.y)) for o in obs_seq]
                obs_pts = self._finite_screen_points(viewport, obs_world)
                if obs_pts:
                    anchor_world = obs_world[-1]
                    if len(obs_pts) >= 2:
                        pg.draw.lines(screen, self.OBSERVED_TRAJECTORY, False, obs_pts, 2)
                        observed_histories_drawn += 1
                    for pt in obs_pts:
                        pg.draw.circle(screen, self.OBSERVED_TRAJECTORY, pt, 2)

            # 2. Individual raw stochastic trajectory samples (K=20, translucent cyan anchored at current obs)
            stoch = getattr(rec, "stochastic_prediction", None)
            if show_stochastic_samples and stoch is not None and alpha_overlay is not None:
                samples = getattr(stoch, "samples", ())[:max_stochastic_samples]
                for sample_traj in samples:
                    world_pts = [(float(p.x), float(p.y)) for p in sample_traj.predictions]
                    if anchor_world is not None:
                        world_pts = [anchor_world] + world_pts
                    pts = self._finite_screen_points(viewport, world_pts)
                    if pts is not None and len(pts) >= 2:
                        pg.draw.lines(alpha_overlay, self.STOCHASTIC_SAMPLE_RGBA, False, pts, 1)
                        stochastic_samples_drawn += 1

            # 3. Predicted mean trajectory (MIDSimulationBridge: mean_prediction + optional safe_mean_prediction)
            mean_pred = getattr(rec, "mean_prediction", None)
            safe_mean_pred = getattr(rec, "safe_mean_prediction", None)
            rec_safety_active = bool(show_safety_overlay and getattr(rec, "safety_enabled", False))
            safety_status_raw = getattr(rec, "safety_status", None)
            safety_status_txt = str(getattr(safety_status_raw, "value", safety_status_raw or "")).upper()

            if mean_pred is not None and len(mean_pred.predictions) >= 1:
                mean_world = [(float(p.x), float(p.y)) for p in mean_pred.predictions]
                if anchor_world is not None:
                    mean_world = [anchor_world] + mean_world
                mean_pts = self._finite_screen_points(viewport, mean_world)
                if mean_pts is not None and len(mean_pts) >= 2:
                    if rec_safety_active:
                        # Raw MID mean shown in dashed amber so corrected solid green is unmistakably distinct
                        self._draw_dashed_polyline(screen, mean_pts, self.RAW_PREDICTION, width=2)
                        pg.draw.circle(screen, self.RAW_PREDICTION, mean_pts[-1], 4, width=2)
                    else:
                        line_w = 3 if (selected_pedestrian_id is None or aid == selected_pedestrian_id) else 2
                        pg.draw.lines(screen, self.MEAN_PREDICTION, False, mean_pts, line_w)
                        pg.draw.circle(screen, self.MEAN_PREDICTION, mean_pts[-1], 4)
                    mean_trajectories_drawn += 1

                    # Draw corrected MID mean trajectory when safety mode is active
                    label_anchor_pt = mean_pts[-1]
                    label_color: Color = (154, 52, 18)
                    if rec_safety_active and safe_mean_pred is not None and len(safe_mean_pred.predictions) >= 1:
                        safe_world = [(float(p.x), float(p.y)) for p in safe_mean_pred.predictions]
                        if anchor_world is not None:
                            safe_world = [anchor_world] + safe_world
                        safe_pts = self._finite_screen_points(viewport, safe_world)
                        if safe_pts is not None and len(safe_pts) >= 2:
                            safe_line_w = 3 if (selected_pedestrian_id is None or aid == selected_pedestrian_id) else 2
                            safe_col = (
                                self.SAFETY_WARNING
                                if safety_status_txt == "INFEASIBLE"
                                else self.SAFE_PREDICTION
                            )
                            pg.draw.lines(screen, safe_col, False, safe_pts, safe_line_w)
                            pg.draw.circle(screen, safe_col, safe_pts[-1], 4)
                            safe_trajectories_drawn += 1
                            label_anchor_pt = safe_pts[-1]
                            label_color = (6, 95, 70) if safe_col == self.SAFE_PREDICTION else (185, 28, 28)

                    if self.draw_labels and (selected_pedestrian_id is None or aid == selected_pedestrian_id):
                        self._fonts()
                        horizon_val = int(getattr(rec, "horizon", len(mean_pred.predictions)))
                        target_ex = getattr(rec, "target_exit_id", None)
                        tag_text = f"{aid} H={horizon_val}" + (f" -> {target_ex}" if target_ex else "")
                        if rec_safety_active and safety_status_txt:
                            short_st = {
                                "UNCHANGED_SAFE": "SAFE",
                                "CORRECTED_SAFE": "CORR",
                                "INFEASIBLE": "INFEAS",
                                "SAFETY_FAILED": "SFAIL",
                                "UNSUPPORTED_ENVIRONMENT": "UNSUP",
                            }.get(safety_status_txt, safety_status_txt)
                            tag_text = f"{tag_text} [{short_st}]"
                        tag_surf = self._small_font.render(tag_text, True, label_color)
                        screen.blit(tag_surf, (label_anchor_pt[0] + 5, label_anchor_pt[1] - 8))

                    # Highlight target exit connection cleanly when building is provided
                    ex_mid = self._find_exit_midpoint(building, getattr(rec, "target_exit_id", None))
                    if ex_mid is not None:
                        ex_sp = self._screen_point(viewport, ex_mid)
                        pg.draw.circle(screen, self.EXIT_OPEN, ex_sp, 8, width=2)

            # 4. Legacy raw/safe prediction paths (AgentPredictionRecord compatibility)
            raw_pred = getattr(rec, "raw_prediction", None)
            if raw_pred is not None and mean_pred is None and len(raw_pred.predictions) >= 2:
                raw_pts = self._finite_screen_points(
                    viewport, [(float(p.x), float(p.y)) for p in raw_pred.predictions]
                )
                if raw_pts is not None:
                    self._draw_dashed_polyline(screen, raw_pts, self.RAW_PREDICTION, width=2)

            safe_pred = getattr(rec, "safe_prediction", None)
            if safe_pred is not None and safe_mean_pred is None and len(safe_pred.predictions) >= 2:
                safe_pts = self._finite_screen_points(
                    viewport, [(float(p.x), float(p.y)) for p in safe_pred.predictions]
                )
                if safe_pts is not None:
                    pg.draw.lines(screen, self.SAFE_PREDICTION, False, safe_pts, 2)
                    safe_trajectories_drawn += 1

            # 5. Correction vectors and collision/obstacle warnings (both bridge & legacy safety wrapper)
            safety_res = getattr(rec, "safety_result", None)
            if (
                show_safety_overlay
                and safety_res is not None
                and getattr(safety_res, "safety_evaluated", False)
            ):
                for v in getattr(safety_res, "violations", ()):
                    raw_sp = self._screen_point(viewport, v.raw_position)
                    adj_sp = self._screen_point(viewport, v.adjusted_position)
                    if v.correction_magnitude_m > 1e-3:
                        pg.draw.line(screen, self.CORRECTION_VECTOR, raw_sp, adj_sp, 2)
                        safety_correction_vectors_drawn += 1
                    pg.draw.circle(screen, self.SAFETY_WARNING, raw_sp, 4, width=2)
                    if self.draw_labels and v.correction_magnitude_m > 0.25 and (
                        selected_pedestrian_id is None or aid == selected_pedestrian_id
                    ):
                        self._fonts()
                        tag = self._small_font.render(f"! {v.correction_magnitude_m:.2f}m", True, self.SAFETY_WARNING)
                        screen.blit(tag, (raw_sp[0] + 6, raw_sp[1] - 8))

            if aid:
                rendered_ids.append(aid)

        if alpha_overlay is not None and stochastic_samples_drawn > 0:
            screen.blit(alpha_overlay, (0, 0))

        summary = {
            "rendered_pedestrian_ids": rendered_ids,
            "skipped_non_ok_ids": skipped_non_ok_ids,
            "stochastic_samples_drawn": stochastic_samples_drawn,
            "mean_trajectories_drawn": mean_trajectories_drawn,
            "safe_trajectories_drawn": safe_trajectories_drawn,
            "observed_histories_drawn": observed_histories_drawn,
            "safety_correction_vectors_drawn": safety_correction_vectors_drawn,
        }
        self.last_render_summary = summary
        return summary

    def draw_prediction_status_panel(
        self,
        screen: Any,
        predictions: Any,
        *,
        selected_pedestrian_id: Optional[str] = None,
        sim_timestamp: Optional[float] = None,
        step_index: Optional[int] = None,
        panel_rect: Optional[Tuple[int, int, int, int]] = None,
        show_safety_overlay: bool = True,
    ) -> Dict[str, Any]:
        """Draw a compact HUD panel showing MID prediction status, samples, horizon, exit, latency, and safety."""
        pg = self._require_pygame()
        self._fonts()

        sw, sh = screen.get_size()
        if panel_rect is not None:
            px, py, pw, ph = panel_rect
        else:
            pw = min(310, max(240, sw // 4))
            ph = sh - 24
            px = sw - pw - 12
            py = 12

        panel_surf = pg.Surface((pw, ph), pg.SRCALPHA)
        panel_surf.fill(self.PANEL_BG_RGBA)
        pg.draw.rect(panel_surf, self.PANEL_BORDER, pg.Rect(0, 0, pw, ph), width=1, border_radius=6)

        records = self._extract_records(predictions)
        valid_recs = [r for r in records if self._status_str(r) == "OK"]
        safety_mode_active = bool(
            show_safety_overlay and any(bool(getattr(r, "safety_enabled", False)) for r in records)
        )

        y = 12
        title_txt = "MID + Safety Monitor" if safety_mode_active else "MID Prediction Monitor"
        title = self._font.render(title_txt, True, self.TEXT_LIGHT)
        panel_surf.blit(title, (12, y))
        y += 24

        if step_index is not None or sim_timestamp is not None:
            meta_txt = f"Step: {step_index if step_index is not None else '-'}  |  Time: {sim_timestamp:.1f}s" if sim_timestamp is not None else f"Step: {step_index}"
            panel_surf.blit(self._small_font.render(meta_txt, True, self.TEXT_MUTED), (12, y))
            y += 20

        latencies = [float(getattr(r, "inference_latency_ms", 0.0)) for r in valid_recs if getattr(r, "inference_latency_ms", 0.0) > 0.0]
        latest_lat = latencies[-1] if latencies else 0.0
        mean_lat = (sum(latencies) / len(latencies)) if latencies else 0.0

        safety_lats = [float(getattr(r, "safety_latency_ms", 0.0)) for r in valid_recs if getattr(r, "safety_enabled", False)]
        mean_safe_lat = (sum(safety_lats) / len(safety_lats)) if safety_lats else 0.0

        if safety_mode_active:
            summary_line = f"Valid: {len(valid_recs)}/{len(records)} | MID: {mean_lat:.1f}ms | Safe: {mean_safe_lat:.1f}ms"
        else:
            summary_line = f"Valid: {len(valid_recs)}/{len(records)}  |  Mean: {mean_lat:.1f} ms"
        panel_surf.blit(self._small_font.render(summary_line, True, self.EXIT_OPEN if valid_recs else self.TEXT_MUTED), (12, y))
        y += 18

        if safety_mode_active:
            st_counts = {"UNCHANGED_SAFE": 0, "CORRECTED_SAFE": 0, "INFEASIBLE": 0, "OTHER": 0}
            for r in valid_recs:
                s_val = str(getattr(getattr(r, "safety_status", ""), "value", getattr(r, "safety_status", ""))).upper()
                if s_val in st_counts:
                    st_counts[s_val] += 1
                else:
                    st_counts["OTHER"] += 1
            safe_line = (
                f"Safe:{st_counts['UNCHANGED_SAFE']} | Corr:{st_counts['CORRECTED_SAFE']} "
                f"| Infeas:{st_counts['INFEASIBLE']} | Fail:{st_counts['OTHER']}"
            )
            panel_surf.blit(self._small_font.render(safe_line, True, self.SAFE_PREDICTION), (12, y))
            y += 20
        else:
            y += 4

        # Compact legend
        pg.draw.line(panel_surf, self.PANEL_BORDER, (10, y), (pw - 10, y), 1)
        y += 8
        if safety_mode_active:
            legend_items = [
                (self.PEDESTRIAN, "Actual Position & Observed History"),
                (self.STOCHASTIC_SAMPLE, "Raw Stochastic Samples (K=20)"),
                (self.RAW_PREDICTION, "Raw MID Mean (Dashed Amber)"),
                (self.SAFE_PREDICTION, "Corrected MID Mean (Solid Green)"),
                (self.CORRECTION_VECTOR, "Safety Correction Vector / Violation"),
                (self.EXIT_OPEN, "Target / Open Exits"),
            ]
        else:
            legend_items = [
                (self.PEDESTRIAN, "Actual Position & Observed History"),
                (self.STOCHASTIC_SAMPLE, "MID Stochastic Samples (K=20)"),
                (self.MEAN_PREDICTION, "MID Mean Prediction (Future)"),
                (self.EXIT_OPEN, "Target / Open Exits"),
                (self.OBSTACLE, "Obstacles (Walls in Dark Slate)"),
            ]
        for col, lbl in legend_items:
            pg.draw.rect(panel_surf, col, pg.Rect(12, y + 3, 10, 10), border_radius=2)
            panel_surf.blit(self._small_font.render(lbl, True, self.TEXT_LIGHT), (28, y))
            y += 17

        y += 6
        pg.draw.line(panel_surf, self.PANEL_BORDER, (10, y), (pw - 10, y), 1)
        y += 10

        # Prioritize selected pedestrian, then show compact per-pedestrian rows up to available height
        ordered = list(records)
        if selected_pedestrian_id is not None:
            ordered.sort(key=lambda r: (0 if self._record_agent_id(r) == selected_pedestrian_id else 1, self._record_agent_id(r)))

        displayed = 0
        for rec in ordered:
            row_h = 50 if safety_mode_active else 38
            if y > ph - row_h - 14:
                remaining = len(ordered) - displayed
                if remaining > 0:
                    panel_surf.blit(
                        self._small_font.render(f"+ {remaining} more pedestrian(s)...", True, self.TEXT_MUTED),
                        (12, y),
                    )
                break
            aid = self._record_agent_id(rec)
            st = self._status_str(rec)
            k_cnt = int(getattr(rec, "sample_count", 0))
            hor = int(getattr(rec, "horizon", 0))
            ex_id = getattr(rec, "target_exit_id", None) or "-"
            lat_ms = float(getattr(rec, "inference_latency_ms", 0.0))

            st_color = self.EXIT_OPEN if st == "OK" else (self.RAW_PREDICTION if "INSUFFICIENT" in st else self.SAFETY_WARNING)
            header = f"{aid}  [{st}]"
            if safety_mode_active:
                s_val = str(getattr(getattr(rec, "safety_status", ""), "value", getattr(rec, "safety_status", ""))).upper()
                short_s = {
                    "UNCHANGED_SAFE": "SAFE",
                    "CORRECTED_SAFE": "CORR",
                    "INFEASIBLE": "INFEAS",
                    "SAFETY_FAILED": "SFAIL",
                    "UNSUPPORTED_ENVIRONMENT": "UNSUP",
                    "NOT_APPLICABLE": "N/A",
                }.get(s_val, s_val)
                header = f"{aid} [{st}/{short_s}]"
                if short_s in ("INFEAS", "SFAIL"):
                    st_color = self.SAFETY_WARNING
                elif short_s == "CORR":
                    st_color = self.SAFE_PREDICTION
            if selected_pedestrian_id is not None and aid == selected_pedestrian_id:
                header = f"* {header}"
            panel_surf.blit(self._small_font.render(header, True, st_color), (12, y))
            y += 15
            detail = f"  Exit: {ex_id} | K={k_cnt} | H={hor} | {lat_ms:.1f}ms"
            panel_surf.blit(self._small_font.render(detail, True, self.TEXT_LIGHT), (12, y))
            y += 16
            if safety_mode_active:
                s_res = getattr(rec, "safety_result", None)
                s_lat = float(getattr(rec, "safety_latency_ms", 0.0))
                if s_res is not None and getattr(s_res, "safety_evaluated", False):
                    s_detail = (
                        f"  Intv:{s_res.interventions_applied} | Unres:{s_res.unresolved_violations} "
                        f"| MaxD:{s_res.max_correction_m:.2f}m | {s_lat:.1f}ms"
                    )
                else:
                    s_detail = f"  Safety: {getattr(rec, 'safety_error_message', 'N/A')[:34]}"
                panel_surf.blit(self._small_font.render(s_detail, True, self.TEXT_MUTED), (12, y))
                y += 18
            else:
                y += 4
            displayed += 1

        screen.blit(panel_surf, (px, py))
        return {
            "total_records": len(records),
            "valid_records": len(valid_recs),
            "displayed_records": displayed,
            "latest_latency_ms": latest_lat,
            "mean_latency_ms": mean_lat,
            "mean_safety_latency_ms": mean_safe_lat,
            "safety_mode_active": safety_mode_active,
        }


__all__ = ["EnvironmentRenderer", "WorldViewport"]
