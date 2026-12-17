"""ERSI weight/threshold sensitivity on layout_sfm_ersi_metrics.csv (12 runs: 4 families x 3 seeds).
Recomputes ERSI from raw columns with the same formulas as src/genevac/metrics/ersi.py."""
import numpy as np, pandas as pd, itertools
from scipy.stats import kendalltau, spearmanr

df = pd.read_csv("results/layout_4family_benchmark/layout_sfm_ersi_metrics.csv")
fams = list(df.layout_family.unique())
clip = lambda x: np.clip(x, 0, 1)
BASE = dict(dmax=0.5, csafe=1.0, rho=4.0, q=20.0, vref=10.0)
NAMES = ["detour","clearance","density","queue","visibility"]

def risks(d, th):
    return np.stack([
        clip((d.route_length_m/d.shortest_direct_m - 1)/th["dmax"]),
        clip(1 - d.min_clearance_m/th["csafe"]),
        clip(d.peak_route_density_ped_per_m2/th["rho"]),
        clip(d.peak_exit_queue_peds/th["q"]),
        clip(1 - d.visibility_m/th["vref"]),
    ], axis=1)                                   # (runs, 5)

def ersi(R, w):                                  # R:(runs,5) w:(5,)
    return 100*np.prod((1-R)**w, axis=1)

def fam_means(scores):
    return pd.Series(scores).groupby(df.layout_family.values).mean().reindex(fams)

w0 = np.full(5, .2)
R0 = risks(df, BASE)
base = fam_means(ersi(R0, w0))
print("check vs stored ersi_score (max abs diff):", np.abs(ersi(R0,w0)-df.ersi_score).max().round(3))
print("\nRaw means per family:"); print(df.groupby("layout_family")[["clearance_time_s","completion_rate","min_clearance_m","peak_route_density_ped_per_m2","peak_exit_queue_peds","r_detour","r_visibility"]].mean().round(3))
print("\nBaseline ERSI by family:\n", base.round(2))
print("Baseline ranking (safest first):", list(base.sort_values(ascending=False).index))

# which terms vary across families?
print("\nStd of each risk term across runs:", dict(zip(NAMES, R0.std(0).round(4))))

rng = np.random.default_rng(0)
def order(s): return list(s.sort_values(ascending=False).index)
base_order = order(base)
pairs = list(itertools.combinations(fams,2))

def study(label, draws):
    taus, worst_ok, pair_ok = [], [], {p:0 for p in pairs}
    for R, w in draws:
        s = fam_means(ersi(R, w))
        taus.append(kendalltau(base.values, s.values)[0])
        worst_ok.append(order(s)[-1] == base_order[-1])
        for a,b in pairs:
            pair_ok[(a,b)] += (s[a]>s[b]) == (base[a]>base[b])
    n = len(draws)
    print(f"\n[{label}] draws={n}  Kendall tau median={np.nanmedian(taus):.2f}  5th pct={np.nanpercentile(taus,5):.2f}  "
          f"worst-layout ('{base_order[-1]}') unchanged in {100*np.mean(worst_ok):.1f}%")
    for p,c in pair_ok.items(): print(f"   {p[0]:>10} vs {p[1]:<10} same order as baseline: {100*c/n:5.1f}%")

# 1. Dirichlet weights, uniform (alpha=1) and near-equal (alpha=5)
for a in (1, 5):
    study(f"Dirichlet weights alpha={a}", [(R0, w) for w in rng.dirichlet(np.full(5,a), 1000)])

# 2. Threshold sweeps (equal weights)
dr = []
for _ in range(1000):
    th = dict(dmax=rng.uniform(.25,1.0), csafe=rng.uniform(.5,1.5), rho=rng.uniform(3,6), q=rng.uniform(10,30), vref=rng.uniform(5,15))
    dr.append((risks(df, th), w0))
study("random thresholds (equal weights)", dr)

# 3. Joint
dr = []
for _ in range(1000):
    th = dict(dmax=rng.uniform(.25,1.0), csafe=rng.uniform(.5,1.5), rho=rng.uniform(3,6), q=rng.uniform(10,30), vref=rng.uniform(5,15))
    dr.append((risks(df, th), rng.dirichlet(np.full(5,5))))
study("joint weights(alpha=5)+thresholds", dr)

# 4. Validation vs simulator outcomes (run level, n=12)
for col in ("clearance_time_s","throughput_ped_per_s"):
    r = spearmanr(df.ersi_score, df[col])
    print(f"\nSpearman(ERSI, {col}) over 12 runs = {r.correlation:.2f} (p={r.pvalue:.3f})")
print("\nclearance-time ranking (fastest first):", list(df.groupby('layout_family').clearance_time_s.mean().sort_values().index))
print("one-at-a-time: clearance-only ERSI ranking:", order(fam_means(ersi(R0, np.array([0,1,0,0,0.])))))