"""Isolated Python 3.11 / PyTorch 2.x compatibility layer for StanfordASL/Trajectron-plus-plus.

Keeps all legacy shims strictly contained in this module so no monkey patches
are scattered across GenEvac's core prediction modules and no upstream code is
vendored into ``src/genevac/``.

Upstream source:
- Repository: https://github.com/StanfordASL/Trajectron-plus-plus
- License: MIT
- Original target: Python 3.6, torch==1.4.0, numpy==1.16.4, ncls==0.0.51

Documented compatibility shims applied only when loading upstream Trajectron++:
1. ``collections.Sequence`` -> ``collections.abc.Sequence`` (removed in Python 3.10).
2. ``numpy.float`` / ``numpy.int`` -> built-in ``float`` / ``int`` (removed in NumPy 1.24).
3. ``ncls.NCLS`` -> pure-NumPy exact interval-overlap drop-in (used only by
   ``environment/node.py:MultiNode`` for ``find_overlap(start, end)``).
4. ``orjson.dumps`` -> ``json.dumps(..., sort_keys=True).encode('utf-8')`` fallback
   (used only by ``environment/data_structures.py`` memoization key).
"""

from __future__ import annotations

import collections
import collections.abc
import importlib
import json
import os
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np


class _PureNumpyNCLS:
    """Exact interval-overlap drop-in for ``ncls.NCLS(starts, ends, ids)``."""

    def __init__(self, starts: Any, ends: Any, ids: Any) -> None:
        self._starts = np.asarray(starts, dtype=np.int64)
        self._ends = np.asarray(ends, dtype=np.int64)
        self._ids = np.asarray(ids, dtype=np.int64)

    def find_overlap(self, start: int, end: int) -> Any:
        mask = (self._starts < end) & (self._ends > start)
        return zip(
            self._starts[mask].tolist(),
            self._ends[mask].tolist(),
            self._ids[mask].tolist(),
        )


@dataclass(frozen=True)
class UpstreamTrajectronModules:
    """Container holding genuine imported upstream Trajectron++ classes/functions."""

    repo_root: Path
    Environment: Any
    Scene: Any
    Node: Any
    derivative_of: Any
    ModelRegistrar: Any
    Trajectron: Any
    EnvironmentDataset: Any
    collate: Any
    shims_applied: Tuple[str, ...]


def apply_trajectron_compat_shims() -> Tuple[str, ...]:
    """Apply minimal, idempotent compatibility shims for upstream Trajectron++."""
    applied: list[str] = []

    if not hasattr(collections, "Sequence"):
        collections.Sequence = collections.abc.Sequence  # type: ignore[attr-defined]
        applied.append("collections.Sequence->collections.abc.Sequence")

    if not hasattr(np, "float"):
        np.float = float  # type: ignore[attr-defined]
        applied.append("numpy.float->float")
    if not hasattr(np, "int"):
        np.int = int  # type: ignore[attr-defined]
        applied.append("numpy.int->int")

    if "ncls" not in sys.modules:
        try:
            importlib.import_module("ncls")
        except ImportError:
            ncls_mod = types.ModuleType("ncls")
            ncls_mod.NCLS = _PureNumpyNCLS  # type: ignore[attr-defined]
            sys.modules["ncls"] = ncls_mod
            applied.append("ncls.NCLS->PureNumpyNCLS")

    if "orjson" not in sys.modules:
        try:
            importlib.import_module("orjson")
        except ImportError:
            oj_mod = types.ModuleType("orjson")
            oj_mod.dumps = lambda obj: json.dumps(obj, sort_keys=True, default=str).encode("utf-8")  # type: ignore[attr-defined]
            sys.modules["orjson"] = oj_mod
            applied.append("orjson.dumps->json.dumps")

    return tuple(applied)


def resolve_upstream_repo_path(explicit_path: Optional[str | Path] = None) -> Optional[Path]:
    """Resolve an external StanfordASL/Trajectron-plus-plus checkout path."""
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    env_var = os.environ.get("GENEVAC_TRAJECTRON_REPO")
    if env_var:
        candidates.append(Path(env_var))

    for cand in candidates:
        if (cand / "trajectron" / "model" / "trajectron.py").is_file():
            return cand
        if (cand / "model" / "trajectron.py").is_file():
            return cand.parent
    return None


def load_upstream_trajectron_modules(
    upstream_repo_path: Optional[str | Path] = None,
) -> UpstreamTrajectronModules:
    """Import genuine upstream StanfordASL/Trajectron-plus-plus modules with compat shims."""
    repo_root = resolve_upstream_repo_path(upstream_repo_path)
    if repo_root is None:
        raise FileNotFoundError(
            "Upstream StanfordASL/Trajectron-plus-plus repository not found. "
            "Pass upstream_repo_path or set GENEVAC_TRAJECTRON_REPO."
        )

    shims = apply_trajectron_compat_shims()
    trajectron_pkg_dir = str(repo_root / "trajectron")
    if trajectron_pkg_dir not in sys.path:
        sys.path.insert(0, trajectron_pkg_dir)

    env_mod = importlib.import_module("environment")
    reg_mod = importlib.import_module("model.model_registrar")
    tr_mod = importlib.import_module("model.trajectron")
    ds_mod = importlib.import_module("model.dataset")

    return UpstreamTrajectronModules(
        repo_root=repo_root,
        Environment=env_mod.Environment,
        Scene=env_mod.Scene,
        Node=env_mod.Node,
        derivative_of=env_mod.derivative_of,
        ModelRegistrar=reg_mod.ModelRegistrar,
        Trajectron=tr_mod.Trajectron,
        EnvironmentDataset=ds_mod.EnvironmentDataset,
        collate=ds_mod.collate,
        shims_applied=shims,
    )


__all__ = [
    "UpstreamTrajectronModules",
    "apply_trajectron_compat_shims",
    "resolve_upstream_repo_path",
    "load_upstream_trajectron_modules",
]
