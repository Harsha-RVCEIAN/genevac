"""Visualization package for GenEvac-Sentinel.

Provides:
- 2D Pygame rendering, viewport coordinate conversions, and interactive viewer app (Person A)
- Headless layout image export to PNG/JPG format (Person A/B)
- Live trajectory plotting and congestion heatmaps using matplotlib (Person B)
"""

from typing import List, Tuple
import matplotlib.pyplot as plt
import numpy as np

from genevac.visualization.coordinates import Viewport
from genevac.visualization.editor import AppMode, EditorController, EditorTool
from genevac.visualization.renderer import EnvironmentRenderer, draw_building, export_building_render


def run_app(*args, **kwargs):
    """Launch interactive Pygame simulation app."""
    from genevac.visualization.app import run_app as _run_app
    return _run_app(*args, **kwargs)


def plot_trajectories(trajectories: List[List[Tuple[float, float]]], title: str = "Pedestrian Trajectories") -> plt.Figure:
    """Plot 2D pedestrian trajectories using matplotlib."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for traj in trajectories:
        xs = [pt[0] for pt in traj]
        ys = [pt[1] for pt in traj]
        ax.plot(xs, ys, alpha=0.7)
    ax.set_title(title)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    return fig


def plot_heatmap(density_matrix: np.ndarray, title: str = "Congestion Heatmap") -> plt.Figure:
    """Plot a spatial congestion heatmap using matplotlib."""
    fig, ax = plt.subplots(figsize=(8, 6))
    cax = ax.imshow(density_matrix, cmap="hot", interpolation="nearest", origin="lower")
    fig.colorbar(cax, ax=ax)
    ax.set_title(title)
    return fig


__all__ = [
    "AppMode",
    "EditorController",
    "EditorTool",
    "Viewport",
    "EnvironmentRenderer",
    "draw_building",
    "export_building_render",
    "run_app",
    "plot_trajectories",
    "plot_heatmap",
]
