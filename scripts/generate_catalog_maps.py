"""Write every catalog layout (10 bases x 5 features + 10 plain bases = 60) as a JSON map.

Usage:
    PYTHONPATH=src python3 scripts/generate_catalog_maps.py [--out maps/catalog] [--seed 42]

The maps can be opened in the interactive app with ``--map maps/catalog/<name>.json``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from genevac.environment.generation.catalog import build_catalog_layout, list_catalog
from genevac.environment.serialization import save_building


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="maps/catalog")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    failed = 0
    for e in list_catalog():
        r = build_catalog_layout(e.name, seed=args.seed)
        if not r.is_valid or r.building is None:
            failed += 1
            print(f"FAIL {e.name}: {r.errors}")
            continue
        save_building(r.building, out / f"{e.name}.json")
        b = r.building
        index.append(
            {
                "name": e.name, "base": e.base, "feature": e.feature, "family": e.family,
                "description": e.description, "width_m": b.width, "height_m": b.height,
                "exits": len(b.exits), "obstacles": len(b.obstacles), "doorways": len(b.doorways),
                "exit_widths_m": [round(x.width, 2) for x in b.exits],
            }
        )
    (out / "index.json").write_text(json.dumps(index, indent=2))
    print(f"wrote {len(index)} maps to {out} ({failed} failed)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
