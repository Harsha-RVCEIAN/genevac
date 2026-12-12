"""Summarise data/experiments/catalog_benchmark/results.jsonl into Markdown tables."""
from __future__ import annotations

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

src = Path(sys.argv[1] if len(sys.argv) > 1 else "data/experiments/catalog_benchmark/results.jsonl")
rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
ok = [r for r in rows if r.get("ok")]
bad = [r for r in rows if not r.get("ok")]
FEATS = ["base", "exit_near", "exit_far", "obstacles", "wide", "narrow"]


def split(name):
    return name.split("__") if "__" in name else (name, "base")


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def f(x, p=1):
    return "-" if x is None else f"{x:.{p}f}"


out = []
out.append(f"Runs: {len(rows)} ({len(ok)} ok, {len(bad)} errors)\n")
if bad:
    for r in bad[:10]:
        out.append(f"- ERROR {r['layout']} n={r['n']} seed={r['seed']}: {r.get('error')}")

# 1. evacuated fraction by N, recovery on/off
out.append("\n## Evacuated fraction by population\n")
out.append("| N | recovery on | recovery off (legacy) |\n|---|---|---|")
for n in sorted({r["n"] for r in ok}):
    on = [r["evacuated"] / r["n_actual"] for r in ok if r["n"] == n and r["recovery"]]
    off = [r["evacuated"] / r["n_actual"] for r in ok if r["n"] == n and not r["recovery"]]
    out.append(f"| {n} | {f(mean(on) * 100)}% | {(f(mean(off) * 100) + "%") if off else "not run"} |")

# 2. per-layout table at the heaviest N (on vs off at n=80)
out.append("\n## Per layout, N=80 (mean of seeds): recovery on vs legacy\n")
out.append("| Layout | exits | on: evac | on: clear s | off: evac | off: blocked |\n|---|---|---|---|---|---|")
by = defaultdict(list)
for r in ok:
    by[(r["layout"], r["n"], r["recovery"])].append(r)
for name in sorted({r["layout"] for r in ok}):
    on = by.get((name, 80, True), [])
    off = by.get((name, 80, False), [])
    if not on:
        continue
    out.append(
        f"| {name} | {on[0]['n_exits']} | {f(mean([r['evacuated'] for r in on]))}/80 | {f(mean([r['clear_time_s'] for r in on]))} | "
        f"{f(mean([r['evacuated'] for r in off]))}/80 | {f(mean([r['blocked'] for r in off]))} |"
    )

# 3. feature effect on clearance time vs its base (recovery on)
out.append("\n## Feature effect on clearance time (recovery on, mean over seeds), as % change vs base\n")
out.append("| Base | N | base s | " + " | ".join(FEATS[1:]) + " |\n|---|---|---|" + "---|" * 5)
ct = defaultdict(list)
for r in ok:
    if r["recovery"] and r["clear_time_s"] is not None:
        b, feat = split(r["layout"])
        ct[(b, feat, r["n"])].append(r["clear_time_s"])
bases = sorted({split(r["layout"])[0] for r in ok})
for b in bases:
    for n in (40, 80):
        base = mean(ct.get((b, "base", n), []))
        cells = []
        for ft in FEATS[1:]:
            v = mean(ct.get((b, ft, n), []))
            cells.append("-" if (v is None or base is None) else f"{(v - base) / base * 100:+.0f}%")
        out.append(f"| {b} | {n} | {f(base)} | " + " | ".join(cells) + " |")

# 4. still not cleared with recovery on
out.append("\n## Runs with recovery on that did not fully clear\n")
nc = [r for r in ok if r["recovery"] and (r["blocked"] or r["active"])]
out.append(f"{len(nc)} of {sum(1 for r in ok if r['recovery'])} runs")
for r in sorted(nc, key=lambda r: (r["layout"], r["n"]))[:25]:
    out.append(f"- {r['layout']} N={r['n']} seed={r['seed']}: evac {r['evacuated']}/{r['n_actual']}, blocked {r['blocked']}, active {r['active']}")
print("\n".join(out))
