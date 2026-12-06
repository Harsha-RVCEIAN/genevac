"""Real-scene layout raster representation and coordinate transforms for GenEvac-Sentinel.

Provides a strictly truthful, configurable 4-channel environmental layout raster
for real-world pedestrian scenes (e.g. ETH/UCY, SDD) without ever fabricating
geometry, exits, or walkable masks when annotations are absent.

Target channels (fixed order):
  0. ``walkable``        — [0, 1] walkable region mask (0.0 neutral when unavailable)
  1. ``obstacles``       — [0, 1] obstacles / non-walkable mask (0.0 neutral when unavailable)
  2. ``exits``           — [0, 1] genuine annotated exit/destination regions (0.0 neutral when unavailable)
  3. ``signed_distance`` — signed distance (metres, clipped & scaled to [-1, 1]) to known
                           non-walkable/wall boundaries (0.0 neutral when unavailable)

Coordinate frames preserved and documented explicitly:
  - Dataset coordinates: raw dataset units (metres for ETH/UCY; pixels for SDD).
  - Image coordinates: ``(u, v)`` pixels on the scene image (origin top-left, +u right, +v down).
  - World / GenEvac metre coordinates: ``(x_m, y_m)`` in metres.
  - Layout raster coordinates: ``(row, col)`` in a ``(H, W)`` grid with ``resolution_m``
    metres per cell and world bounds ``(min_x_m, min_y_m, max_x_m, max_y_m)``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

try:  # Optional scipy for exact Euclidean signed distance transform
    from scipy.ndimage import distance_transform_edt as _distance_transform_edt
except Exception:  # pragma: no cover
    _distance_transform_edt = None


LAYOUT_CHANNEL_NAMES: Tuple[str, str, str, str] = (
    "walkable",
    "obstacles",
    "exits",
    "signed_distance",
)


@dataclass(frozen=True)
class SceneCoordinateTransform:
    """Explicit, invertible coordinate mapping between dataset, image, metre, and raster frames.

    Supported mappings:
    - ``dataset_units``: ``"meters"`` (ETH/UCY) or ``"pixels"`` (SDD).
    - ``meters_per_pixel``: positive scale factor when converting pixel coordinates to metres.
    - ``homography_world_to_image``: optional 3x3 matrix mapping homogeneous world metres
      ``[x_m, y_m, 1]^T`` to homogeneous image pixels ``[u, v, 1]^T``.
    - ``bounds_m``: ``(min_x_m, min_y_m, max_x_m, max_y_m)`` covered by the layout raster.
    - ``raster_shape``: ``(height, width)`` of the layout raster in cells.
    """

    dataset_units: str = "meters"
    meters_per_pixel: float = 1.0
    world_offset_m: Tuple[float, float] = (0.0, 0.0)
    homography_world_to_image: Optional[Tuple[Tuple[float, float, float], ...]] = None
    bounds_m: Tuple[float, float, float, float] = (0.0, 0.0, 20.0, 20.0)
    raster_shape: Tuple[int, int] = (64, 64)
    image_shape: Optional[Tuple[int, int]] = None  # (height_px, width_px)

    def __post_init__(self) -> None:
        if self.dataset_units not in ("meters", "pixels"):
            raise ValueError(f"dataset_units must be 'meters' or 'pixels', got {self.dataset_units!r}")
        if not math.isfinite(self.meters_per_pixel) or self.meters_per_pixel <= 0.0:
            raise ValueError(f"meters_per_pixel must be finite and positive, got {self.meters_per_pixel}")
        min_x, min_y, max_x, max_y = self.bounds_m
        if not (max_x > min_x and max_y > min_y):
            raise ValueError(f"bounds_m must satisfy max_x > min_x and max_y > min_y, got {self.bounds_m}")
        h, w = self.raster_shape
        if h <= 0 or w <= 0:
            raise ValueError(f"raster_shape must have positive dimensions, got {self.raster_shape}")
        if self.homography_world_to_image is not None:
            H = np.asarray(self.homography_world_to_image, dtype=np.float64)
            if H.shape != (3, 3) or not np.all(np.isfinite(H)):
                raise ValueError("homography_world_to_image must be a finite 3x3 matrix")
            if abs(float(np.linalg.det(H))) < 1e-12:
                raise ValueError("homography_world_to_image must be invertible (non-singular)")

    @property
    def resolution_xy_m(self) -> Tuple[float, float]:
        """Cell size ``(dx_m, dy_m)`` in metres per raster cell."""
        min_x, min_y, max_x, max_y = self.bounds_m
        h, w = self.raster_shape
        return ((max_x - min_x) / float(w), (max_y - min_y) / float(h))

    def _H(self) -> Optional[np.ndarray]:
        if self.homography_world_to_image is None:
            return None
        return np.asarray(self.homography_world_to_image, dtype=np.float64)

    def dataset_to_world_m(self, x: float, y: float) -> Tuple[float, float]:
        """Convert raw dataset coordinates to internal GenEvac metre coordinates."""
        ox, oy = self.world_offset_m
        if self.dataset_units == "pixels":
            if self.homography_world_to_image is not None:
                return self.image_to_world_m(x, y)
            return (float(x) * self.meters_per_pixel + ox, float(y) * self.meters_per_pixel + oy)
        return (float(x) + ox, float(y) + oy)

    def world_m_to_dataset(self, x_m: float, y_m: float) -> Tuple[float, float]:
        """Inverse of ``dataset_to_world_m``."""
        ox, oy = self.world_offset_m
        if self.dataset_units == "pixels":
            if self.homography_world_to_image is not None:
                return self.world_m_to_image(x_m, y_m)
            return ((float(x_m) - ox) / self.meters_per_pixel, (float(y_m) - oy) / self.meters_per_pixel)
        return (float(x_m) - ox, float(y_m) - oy)

    def world_m_to_image(self, x_m: float, y_m: float) -> Tuple[float, float]:
        """Convert world metres ``(x_m, y_m)`` to image pixel coordinates ``(u, v)``."""
        H = self._H()
        if H is not None:
            vec = H @ np.array([float(x_m), float(y_m), 1.0], dtype=np.float64)
            if abs(vec[2]) < 1e-12:
                raise ValueError("Homography projection produced zero homogeneous scale")
            return (float(vec[0] / vec[2]), float(vec[1] / vec[2]))
        ox, oy = self.world_offset_m
        return ((float(x_m) - ox) / self.meters_per_pixel, (float(y_m) - oy) / self.meters_per_pixel)

    def image_to_world_m(self, u: float, v: float) -> Tuple[float, float]:
        """Convert image pixel coordinates ``(u, v)`` to world metres ``(x_m, y_m)``."""
        H = self._H()
        if H is not None:
            H_inv = np.linalg.inv(H)
            vec = H_inv @ np.array([float(u), float(v), 1.0], dtype=np.float64)
            if abs(vec[2]) < 1e-12:
                raise ValueError("Inverse homography projection produced zero homogeneous scale")
            return (float(vec[0] / vec[2]), float(vec[1] / vec[2]))
        ox, oy = self.world_offset_m
        return (float(u) * self.meters_per_pixel + ox, float(v) * self.meters_per_pixel + oy)

    def world_m_to_raster(self, x_m: float, y_m: float) -> Tuple[float, float]:
        """Convert world metres ``(x_m, y_m)`` to continuous raster ``(row, col)``."""
        min_x, min_y, _, _ = self.bounds_m
        dx, dy = self.resolution_xy_m
        col = (float(x_m) - min_x) / dx
        row = (float(y_m) - min_y) / dy
        return (row, col)

    def raster_to_world_m(self, row: float, col: float) -> Tuple[float, float]:
        """Convert continuous raster ``(row, col)`` back to world metres ``(x_m, y_m)``."""
        min_x, min_y, _, _ = self.bounds_m
        dx, dy = self.resolution_xy_m
        x_m = min_x + float(col) * dx
        y_m = min_y + float(row) * dy
        return (x_m, y_m)

    def image_to_raster(self, u: float, v: float) -> Tuple[float, float]:
        """Convert image pixel ``(u, v)`` to continuous raster ``(row, col)``."""
        x_m, y_m = self.image_to_world_m(u, v)
        return self.world_m_to_raster(x_m, y_m)

    def raster_to_image(self, row: float, col: float) -> Tuple[float, float]:
        """Convert continuous raster ``(row, col)`` back to image pixel ``(u, v)``."""
        x_m, y_m = self.raster_to_world_m(row, col)
        return self.world_m_to_image(x_m, y_m)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset_units": self.dataset_units,
            "meters_per_pixel": self.meters_per_pixel,
            "world_offset_m": list(self.world_offset_m),
            "homography_world_to_image": (
                [list(row) for row in self.homography_world_to_image]
                if self.homography_world_to_image is not None
                else None
            ),
            "bounds_m": list(self.bounds_m),
            "raster_shape": list(self.raster_shape),
            "image_shape": list(self.image_shape) if self.image_shape is not None else None,
        }


def compute_signed_distance_channel(
    walkable_mask: np.ndarray,
    obstacle_mask: np.ndarray,
    resolution_xy_m: Tuple[float, float],
    clip_distance_m: float = 5.0,
) -> np.ndarray:
    """Compute signed distance (positive inside walkable, negative inside obstacles), scaled to [-1, 1]."""
    if _distance_transform_edt is None:  # pragma: no cover
        raise RuntimeError("scipy.ndimage.distance_transform_edt is required for signed distance computation")
    walk = np.asarray(walkable_mask, dtype=bool)
    obst = np.asarray(obstacle_mask, dtype=bool)
    dx, dy = resolution_xy_m
    sampling = (float(dy), float(dx))

    # Distance from walkable cells to nearest non-walkable/obstacle cell
    non_walk = obst | (~walk)
    if np.all(non_walk):
        dist_in = np.zeros_like(walk, dtype=np.float32)
    elif not np.any(non_walk):
        dist_in = np.full_like(walk, float(clip_distance_m), dtype=np.float32)
    else:
        dist_in = _distance_transform_edt(~non_walk, sampling=sampling).astype(np.float32)

    if not np.any(obst):
        dist_out = np.zeros_like(walk, dtype=np.float32)
    elif np.all(obst):
        dist_out = np.full_like(walk, float(clip_distance_m), dtype=np.float32)
    else:
        dist_out = _distance_transform_edt(obst, sampling=sampling).astype(np.float32)

    signed_m = np.where(obst, -dist_out, dist_in)
    scale = max(float(clip_distance_m), 1e-6)
    return np.clip(signed_m / scale, -1.0, 1.0).astype(np.float32)


@dataclass(frozen=True)
class SceneLayoutRaster:
    """4-channel real-scene layout raster with explicit channel availability & provenance.

    Invariants:
    - ``channels`` has shape ``(4, H, W)`` float32 in channel order ``LAYOUT_CHANNEL_NAMES``.
    - Any channel with ``channel_availability[name] == False`` is strictly neutral (all ``0.0``)
      and MUST NOT be treated as ground-truth geometry.
    - Never constructed from future pedestrian trajectories or future endpoints.
    """

    scene_id: str
    channels: np.ndarray  # (4, H, W) float32
    transform: SceneCoordinateTransform
    channel_availability: Mapping[str, bool]
    provenance: Mapping[str, Any] = field(default_factory=dict)
    unavailable_reason: Optional[str] = None
    annotated_exit_centers_m: Tuple[Tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        arr = np.asarray(self.channels, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[0] != 4:
            raise ValueError(f"channels must have shape (4, H, W), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("channels must contain only finite values")
        object.__setattr__(self, "channels", arr)
        avail = {name: bool(self.channel_availability.get(name, False)) for name in LAYOUT_CHANNEL_NAMES}
        # Enforce neutrality for unavailable channels
        for idx, name in enumerate(LAYOUT_CHANNEL_NAMES):
            if not avail[name]:
                arr[idx, :, :] = 0.0
        object.__setattr__(self, "channel_availability", avail)

    @property
    def has_valid_layout(self) -> bool:
        """True if at least one genuine geometric channel (walkable/obstacles/exits/sdf) is available."""
        return any(self.channel_availability.values())

    @property
    def availability_vector(self) -> np.ndarray:
        """4-element float32 mask indicating which channels contain genuine annotations."""
        return np.array([1.0 if self.channel_availability[n] else 0.0 for n in LAYOUT_CHANNEL_NAMES], dtype=np.float32)

    @property
    def available_channels(self) -> Tuple[str, ...]:
        return tuple(n for n in LAYOUT_CHANNEL_NAMES if self.channel_availability[n])

    @property
    def unavailable_channels(self) -> Tuple[str, ...]:
        return tuple(n for n in LAYOUT_CHANNEL_NAMES if not self.channel_availability[n])

    @classmethod
    def unavailable(
        cls,
        scene_id: str,
        reason: str = "No genuine scene image, mask, or layout annotation available on disk",
        raster_shape: Tuple[int, int] = (64, 64),
        bounds_m: Tuple[float, float, float, float] = (0.0, 0.0, 20.0, 20.0),
        dataset_units: str = "meters",
    ) -> "SceneLayoutRaster":
        """Create an explicitly unavailable/neutral layout raster without fabricating geometry."""
        h, w = raster_shape
        return cls(
            scene_id=str(scene_id),
            channels=np.zeros((4, h, w), dtype=np.float32),
            transform=SceneCoordinateTransform(
                dataset_units=dataset_units,
                bounds_m=bounds_m,
                raster_shape=raster_shape,
            ),
            channel_availability={name: False for name in LAYOUT_CHANNEL_NAMES},
            provenance={"source": "unavailable", "has_ground_truth_geometry": False},
            unavailable_reason=reason,
            annotated_exit_centers_m=(),
        )

    def sample_at_world_m(self, x_m: float, y_m: float) -> Dict[str, Optional[float]]:
        """Query raster channel values at a world metre coordinate ``(x_m, y_m)``."""
        row_f, col_f = self.transform.world_m_to_raster(x_m, y_m)
        h, w = self.channels.shape[1], self.channels.shape[2]
        r = int(round(row_f))
        c = int(round(col_f))
        if r < 0 or r >= h or c < 0 or c >= w:
            return {name: None for name in LAYOUT_CHANNEL_NAMES}
        out: Dict[str, Optional[float]] = {}
        for idx, name in enumerate(LAYOUT_CHANNEL_NAMES):
            out[name] = float(self.channels[idx, r, c]) if self.channel_availability[name] else None
        return out

    def extract_egocentric_patch(
        self,
        center_xy_m: Tuple[float, float],
        patch_size: int = 32,
        patch_extent_m: float = 16.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract a local ``(4, patch_size, patch_size)`` patch centered at ``center_xy_m``.

        Uses strictly static scene geometry and the target's historical reference position
        (never future positions). Out-of-bounds pixels are zero-padded.
        Returns ``(patch_4hw, availability_4)``.
        """
        avail = self.availability_vector
        if not self.has_valid_layout:
            return np.zeros((4, patch_size, patch_size), dtype=np.float32), avail

        cx, cy = float(center_xy_m[0]), float(center_xy_m[1])
        half = float(patch_extent_m) * 0.5
        xs = np.linspace(cx - half, cx + half, patch_size, dtype=np.float64)
        ys = np.linspace(cy - half, cy + half, patch_size, dtype=np.float64)

        min_x, min_y, _, _ = self.transform.bounds_m
        dx, dy = self.transform.resolution_xy_m
        h, w = self.channels.shape[1], self.channels.shape[2]

        cols = np.round((xs - min_x) / dx).astype(np.int64)  # (W_p,)
        rows = np.round((ys - min_y) / dy).astype(np.int64)  # (H_p,)
        valid_c = (cols >= 0) & (cols < w)
        valid_r = (rows >= 0) & (rows < h)

        patch = np.zeros((4, patch_size, patch_size), dtype=np.float32)
        if np.any(valid_r) and np.any(valid_c):
            r_idx = np.where(valid_r)[0]
            c_idx = np.where(valid_c)[0]
            src_r = rows[r_idx]
            src_c = cols[c_idx]
            patch[:, r_idx[:, None], c_idx[None, :]] = self.channels[:, src_r[:, None], src_c[None, :]]
        # Keep unavailable channels strictly zero
        patch *= avail[:, None, None]
        return patch, avail

    def global_summary(self, target_size: int = 16) -> np.ndarray:
        """Downsample the full scene raster to ``(4, target_size, target_size)`` via nearest grid sampling."""
        if not self.has_valid_layout:
            return np.zeros((4, target_size, target_size), dtype=np.float32)
        h, w = self.channels.shape[1], self.channels.shape[2]
        r_idx = np.linspace(0, h - 1, target_size).round().astype(np.int64)
        c_idx = np.linspace(0, w - 1, target_size).round().astype(np.int64)
        out = self.channels[:, r_idx[:, None], c_idx[None, :]].astype(np.float32, copy=True)
        out *= self.availability_vector[:, None, None]
        return out


def _load_image_gray_01(path: Path) -> np.ndarray:
    """Load an image or numpy mask file into a 2D float32 array in [0, 1]."""
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path)
        if arr.ndim == 3:
            arr = arr[..., 0]
        arr = arr.astype(np.float32)
        if arr.max() > 1.0:
            arr = arr / 255.0
        return np.clip(arr, 0.0, 1.0)
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Pillow (PIL) is required to load image masks") from exc
    with Image.open(path) as img:
        gray = img.convert("L")
        return np.asarray(gray, dtype=np.float32) / 255.0


def _resize_mask_nearest(mask: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    th, tw = target_hw
    h, w = mask.shape
    if (h, w) == (th, tw):
        return mask.astype(np.float32, copy=False)
    r_idx = np.linspace(0, h - 1, th).round().astype(np.int64)
    c_idx = np.linspace(0, w - 1, tw).round().astype(np.int64)
    return mask[r_idx[:, None], c_idx[None, :]].astype(np.float32)


def _load_homography_matrix(path_or_matrix: Union[str, Path, Sequence[Sequence[float]]]) -> Tuple[Tuple[float, float, float], ...]:
    if isinstance(path_or_matrix, (str, Path)):
        mat = np.loadtxt(Path(path_or_matrix), dtype=np.float64)
    else:
        mat = np.asarray(path_or_matrix, dtype=np.float64)
    if mat.shape != (3, 3):
        raise ValueError(f"Expected 3x3 homography matrix, got shape {mat.shape}")
    return tuple(tuple(float(v) for v in row) for row in mat)


def load_scene_layout_from_spec(
    spec: Mapping[str, Any],
    base_dir: Optional[Union[str, Path]] = None,
    raster_shape: Optional[Tuple[int, int]] = None,
    sdf_clip_m: float = 5.0,
) -> SceneLayoutRaster:
    """Build a ``SceneLayoutRaster`` from a real-scene annotation specification.

    Expected keys in ``spec``:
      - ``scene_id``: str
      - ``dataset_units``: ``"meters"`` or ``"pixels"``
      - ``meters_per_pixel``: float (default 1.0)
      - ``bounds_m``: ``[min_x, min_y, max_x, max_y]``
      - ``homography_path`` or ``homography_world_to_image``: optional 3x3 world->image homography
      - ``walkable_mask_path``: optional path to verified walkable mask image/npy
      - ``obstacle_mask_path``: optional path to verified obstacle mask image/npy
      - ``exit_mask_path``: optional path to verified exit/destination mask image/npy
      - ``exit_regions_m``: optional list of genuine annotated exit boxes ``[min_x, min_y, max_x, max_y]``
      - ``scene_image_path``: optional reference scene image path (recorded in provenance only;
        never guessed-segmented into fake obstacle labels)
    """
    scene_id = str(spec["scene_id"])
    root = Path(base_dir) if base_dir is not None else Path(".")
    shape = tuple(int(v) for v in (raster_shape or spec.get("raster_shape", (64, 64))))
    h, w = shape
    bounds_m = tuple(float(v) for v in spec.get("bounds_m", (0.0, 0.0, 20.0, 20.0)))

    def _resolve(p: Optional[str]) -> Optional[Path]:
        if not p:
            return None
        path = Path(p)
        return path if path.is_absolute() else (root / path)

    homography = None
    if spec.get("homography_world_to_image") is not None:
        homography = _load_homography_matrix(spec["homography_world_to_image"])
    elif spec.get("homography_path"):
        hp = _resolve(spec["homography_path"])
        if hp is not None and hp.is_file():
            homography = _load_homography_matrix(hp)

    image_shape = None
    img_path = _resolve(spec.get("scene_image_path"))
    if img_path is not None and img_path.is_file():
        arr_img = _load_image_gray_01(img_path)
        image_shape = (int(arr_img.shape[0]), int(arr_img.shape[1]))

    transform = SceneCoordinateTransform(
        dataset_units=str(spec.get("dataset_units", "meters")),
        meters_per_pixel=float(spec.get("meters_per_pixel", 1.0)),
        world_offset_m=tuple(float(v) for v in spec.get("world_offset_m", (0.0, 0.0))),
        homography_world_to_image=homography,
        bounds_m=bounds_m,
        raster_shape=shape,
        image_shape=image_shape,
    )

    channels = np.zeros((4, h, w), dtype=np.float32)
    avail = {name: False for name in LAYOUT_CHANNEL_NAMES}
    exit_centers: list[Tuple[float, float]] = []

    walk_path = _resolve(spec.get("walkable_mask_path"))
    if walk_path is not None and walk_path.is_file():
        walk = (_resize_mask_nearest(_load_image_gray_01(walk_path), shape) >= 0.5).astype(np.float32)
        channels[0] = walk
        avail["walkable"] = True

    obst_path = _resolve(spec.get("obstacle_mask_path"))
    if obst_path is not None and obst_path.is_file():
        obst = (_resize_mask_nearest(_load_image_gray_01(obst_path), shape) >= 0.5).astype(np.float32)
        channels[1] = obst
        avail["obstacles"] = True
    elif avail["walkable"] and bool(spec.get("derive_obstacles_from_walkable_complement", False)):
        channels[1] = (1.0 - channels[0]).astype(np.float32)
        avail["obstacles"] = True

    exit_path = _resolve(spec.get("exit_mask_path"))
    if exit_path is not None and exit_path.is_file():
        ex = (_resize_mask_nearest(_load_image_gray_01(exit_path), shape) >= 0.5).astype(np.float32)
        channels[2] = ex
        avail["exits"] = True
        ys, xs = np.where(ex >= 0.5)
        if len(ys) > 0:
            cx_m, cy_m = transform.raster_to_world_m(float(ys.mean()), float(xs.mean()))
            exit_centers.append((cx_m, cy_m))
    elif spec.get("exit_regions_m"):
        ex = np.zeros((h, w), dtype=np.float32)
        for box in spec["exit_regions_m"]:
            x0, y0, x1, y1 = [float(v) for v in box]
            r0, c0 = transform.world_m_to_raster(x0, y0)
            r1, c1 = transform.world_m_to_raster(x1, y1)
            ra, rb = max(0, int(math.floor(min(r0, r1)))), min(h, int(math.ceil(max(r0, r1))))
            ca, cb = max(0, int(math.floor(min(c0, c1)))), min(w, int(math.ceil(max(c0, c1))))
            if rb > ra and cb > ca:
                ex[ra:rb, ca:cb] = 1.0
                exit_centers.append(((x0 + x1) * 0.5, (y0 + y1) * 0.5))
        if np.any(ex > 0.0):
            channels[2] = ex
            avail["exits"] = True

    if avail["walkable"] or avail["obstacles"]:
        walk_bool = channels[0] >= 0.5 if avail["walkable"] else (channels[1] < 0.5)
        obst_bool = channels[1] >= 0.5 if avail["obstacles"] else (channels[0] < 0.5)
        channels[3] = compute_signed_distance_channel(
            walkable_mask=walk_bool,
            obstacle_mask=obst_bool,
            resolution_xy_m=transform.resolution_xy_m,
            clip_distance_m=sdf_clip_m,
        )
        avail["signed_distance"] = True

    unavailable_reason = None
    if not any(avail.values()):
        unavailable_reason = "No verified walkable, obstacle, or exit mask files found for scene"

    return SceneLayoutRaster(
        scene_id=scene_id,
        channels=channels,
        transform=transform,
        channel_availability=avail,
        provenance={
            "source": str(spec.get("source", "real_scene_config")),
            "scene_image_path": str(img_path) if img_path is not None else None,
            "walkable_mask_path": str(walk_path) if walk_path is not None else None,
            "obstacle_mask_path": str(obst_path) if obst_path is not None else None,
            "exit_mask_path": str(exit_path) if exit_path is not None else None,
            "has_ground_truth_geometry": any(avail.values()),
        },
        unavailable_reason=unavailable_reason,
        annotated_exit_centers_m=tuple(exit_centers),
    )


def load_scene_layout_manifest(manifest_path: Union[str, Path]) -> Dict[str, SceneLayoutRaster]:
    """Load a JSON manifest mapping scene_id -> SceneLayoutRaster."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Scene layout manifest not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    scenes = raw.get("scenes", raw) if isinstance(raw, dict) else raw
    result: Dict[str, SceneLayoutRaster] = {}
    if isinstance(scenes, dict):
        for sid, spec in scenes.items():
            entry = dict(spec)
            entry.setdefault("scene_id", sid)
            result[sid] = load_scene_layout_from_spec(entry, base_dir=path.parent)
    elif isinstance(scenes, list):
        for spec in scenes:
            raster = load_scene_layout_from_spec(spec, base_dir=path.parent)
            result[raster.scene_id] = raster
    else:
        raise ValueError("Scene layout manifest must contain a dict or list of scene specs")
    return result


__all__ = [
    "LAYOUT_CHANNEL_NAMES",
    "SceneCoordinateTransform",
    "SceneLayoutRaster",
    "compute_signed_distance_channel",
    "load_scene_layout_from_spec",
    "load_scene_layout_manifest",
]
