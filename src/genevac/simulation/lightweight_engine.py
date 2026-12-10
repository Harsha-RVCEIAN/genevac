"""Lightweight simulation engine for scenario runner and standalone tests."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from genevac.environment.environment_map import EnvironmentMap
from genevac.pedestrians import Pedestrian, PedestrianStatus
from genevac.simulation.engine import SimulationEngine


class LightweightSimulationEngine(SimulationEngine):
    """Lightweight simulation loop, state updates, and orchestration."""

    get_events = None

    def __init__(
        self,
        environment: Optional[EnvironmentMap] = None,
        max_steps: int = 1000,
        timestep: float = 0.1,
        seed: int = 42,
        **kwargs: Any,
    ):
        self.environment = environment if environment is not None else EnvironmentMap()
        self.max_steps = max_steps
        self.timestep = timestep
        self.seed = seed
        self.pedestrians: List[Pedestrian] = []
        self.current_step: int = 0
        self._events: List[Any] = []
        self._latest_events: List[Any] = []

    @property
    def events(self) -> List[Any]:
        return self._events

    @events.setter
    def events(self, val: List[Any]) -> None:
        self._events = val

    @property
    def latest_events(self) -> List[Any]:
        return self._latest_events

    @latest_events.setter
    def latest_events(self, val: List[Any]) -> None:
        self._latest_events = val

    @property
    def timestamp(self) -> float:
        return self.current_step * self.timestep

    def add_pedestrian(self, ped: Pedestrian) -> None:
        self.pedestrians.append(ped)

    def step(self) -> None:
        self.current_step += 1
        for ped in self.pedestrians:
            ped.update_position(self.timestep)

    def is_finished(self) -> bool:
        if self.current_step >= self.max_steps:
            return True
        active_peds = [p for p in self.pedestrians if getattr(p, "status", None) == PedestrianStatus.ACTIVE]
        return len(active_peds) == 0 and len(self.pedestrians) > 0

    def run(self) -> Dict[str, Any]:
        while not self.is_finished():
            self.step()
        return {
            "total_steps": self.current_step,
            "pedestrians_total": len(self.pedestrians),
            "evacuated": len([p for p in self.pedestrians if getattr(p, "status", None) == PedestrianStatus.EVACUATED]),
        }
