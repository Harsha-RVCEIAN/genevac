"""Run the 60-layout catalog benchmark (core engine, with / without crowd recovery).

Usage:
    PYTHONPATH=src python3 scripts/run_catalog_benchmark.py \
        --out data/experiments/catalog_benchmark --pops 20,40,60,80 --seeds 1,2,3 \
        --legacy-pops 40,80 --workers 8 [--layouts a,b,...] [--max-steps 2500]

Writes results.jsonl (one run per line; resumable) and summary.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

DT = 0.1


def run_one(job: dict) -> dict:
    from genevac.environment.generation.catalog import build_catalog_layout
    from genevac.pedestrian.models import PedestrianStatus
    from genevac.prediction.sfm import spawn_sfm_population
    from genevac.simulation.engine import SimulationEngine
    from genevac.simulation.movement import generate_deterministic_route

    name, n, seed, rec, max_steps = job["layout"], job["n"], job["seed"], job["recovery"], job["max_steps"]
    res = dict(job)
    t0 = time.time()
    try:
        b = build_catalog_layout(name).building
        peds = spawn_sfm_population(b, n, seed=seed)
        for p in peds:
            p.waypoints = list(generate_deterministic_route(b, p.position, p.current_area_id, p.target_exit_id, radius=p.radius))
        eng = SimulationEngine(b, peds, dt=DT, crowd_recovery=rec)
        done_step: dict[str, int] = {}
        step = 0
        for step in range(1, max_steps + 1):
            eng.step()
            for p in eng.registry:
                if p.status != PedestrianStatus.ACTIVE and p.id not in done_step:
                    done_step[p.id] = step
            if all(p.status != PedestrianStatus.ACTIVE for p in eng.registry):
                break
        c = Counter(p.status.name for p in eng.registry)
        evac_steps = [done_step[p.id] for p in eng.registry if p.status.name == "EVACUATED" and p.id in done_step]
        exit_load = Counter(p.target_exit_id for p in eng.registry if p.status.name == "EVACUATED")
        res.update(
            ok=True, steps=step, n_actual=len(peds),
            evacuated=c.get("EVACUATED", 0), blocked=c.get("BLOCKED", 0), active=c.get("ACTIVE", 0),
            clear_time_s=round(max(evac_steps) * DT, 2) if (evac_steps and c.get("ACTIVE", 0) == 0 and c.get("BLOCKED", 0) == 0) else None,
            last_evac_s=round(max(evac_steps) * DT, 2) if evac_steps else None,
            mean_evac_s=round(sum(evac_steps) / len(evac_steps) * DT, 2) if evac_steps else None,
            exit_load=dict(exit_load), n_exits=len(b.exits),
        )
        if eng.recovery is not None:
            s = eng.recovery.stats
            res.update(revived=s.revived, sidesteps=s.sidesteps, replans=s.replans, exit_switches=s.exit_switches, gave_up=s.gave_up)
    except Exception as exc:  # noqa: BLE001
        res.update(ok=False, error=f"{type(exc).__name__}: {exc}")
    res["wall_s"] = round(time.time() - t0, 1)
    return res


def key(j: dict) -> tuple:
    return (j["layout"], j["n"], j["seed"], bool(j["recovery"]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/experiments/catalog_benchmark")
    ap.add_argument("--pops", default="20,40,60,80")
    ap.add_argument("--legacy-pops", default="40,80")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--layouts", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=2500)
    args = ap.parse_args()

    from genevac.environment.generation.catalog import list_catalog

    names = [x for x in args.layouts.split(",") if x] or [e.name for e in list_catalog()]
    pops = [int(x) for x in args.pops.split(",")]
    legacy = {int(x) for x in args.legacy_pops.split(",") if x}
    seeds = [int(x) for x in args.seeds.split(",")]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jl = out / "results.jsonl"
    done = set()
    if jl.exists():
        for line in jl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add(key(r))
    jobs = []
    for nm in names:
        for n in pops:
            for s in seeds:
                for rec in (True, False):
                    if not rec and n not in legacy:
                        continue
                    j = dict(layout=nm, n=n, seed=s, recovery=rec, max_steps=args.max_steps)
                    if key(j) not in done:
                        jobs.append(j)
    # longest-looking jobs first for better packing
    jobs.sort(key=lambda j: -j["n"])
    print(f"{len(jobs)} runs to do ({len(done)} already done)", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex, jl.open("a") as f:
        futs = [ex.submit(run_one, j) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 25 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} done, {time.time()-t0:.0f}s elapsed", flush=True)

    rows = [json.loads(l) for l in jl.read_text().splitlines() if l.strip()]
    cols = ["layout", "n", "seed", "recovery", "ok", "n_actual", "evacuated", "blocked", "active", "steps",
            "clear_time_s", "last_evac_s", "mean_evac_s", "n_exits", "exit_switches", "replans", "sidesteps", "revived", "gave_up", "wall_s", "error"]
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["layout"], r["n"], not r["recovery"], r["seed"])):
            w.writerow(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
