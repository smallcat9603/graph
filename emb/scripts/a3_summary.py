"""A3: moved-node share q against P, read by the rules of measurement_log #32. PARSES out/a3/*.jsonl.

    .venv/bin/python scripts/a3_summary.py
"""

import json
from collections import defaultdict
from itertools import permutations

import numpy as np
from scipy import stats

from embkg import paths

CHANCE = np.sum(1 / np.arange(1, 102)) / 101  # 100 random negatives
runs = defaultdict(dict)
for f in sorted((paths.OUT_DIR / "a3").glob("*.jsonl")):
    for line in f.read_text().splitlines():
        d = json.loads(line)
        runs[(d["dataset"], d["P"], d["move"], d["arm"])][d["seed"]] = d


def ratio(ds, P, q, arm, m="mrr"):
    x, g = runs[(ds, P, q, arm)], runs[(ds, P, q, "global")]
    return np.array([x[s][m] / g[s][m] for s in sorted(x)])


for ds in sorted({k[0] for k in runs}):
    curve = {}
    Ps, qs = sorted({k[1] for k in runs if k[0] == ds}), sorted({k[2] for k in runs if k[0] == ds})
    arms = [a for a in ("local_drop", "global_randdrop") if (ds, Ps[0], qs[0], a) in runs]
    g = runs[(ds, Ps[0], qs[0], "global")]
    print(f"\n{ds}: seeds {sorted(g)}, global mrr {np.mean([d['mrr'] for d in g.values()]):.3f}, chance {CHANCE:.3f}")
    for P in Ps:
        for q in qs:
            info = runs[(ds, P, q, "info")].values()
            share = np.mean([d["cross_test"] for d in info])
            line = f"  P={P:<3d} q={q:<4g} cross test {share:.3f} pairs {np.mean([d['cross_pair'] for d in info]):.3f}"
            for a in arms:
                r = ratio(ds, P, q, a)
                line += f" | {a} {r.mean():.3f}±{r.std(ddof=1) if len(r) > 1 else 0:.3f} n={len(r)}"
                line += f" same {ratio(ds, P, q, a, 'mrr_same').mean():.2f} cross {ratio(ds, P, q, a, 'mrr_cross').mean():.2f}"
            print(line)
            curve[P, q] = share, ratio(ds, P, q, "local_drop").mean()
        print(f"  rule 1, P={P}: rank correlation with q {stats.spearmanr(qs, [curve[P, q][1] for q in qs])[0]:.2f}")
    for a, b in permutations(Ps, 2):  # points of a against the interpolated curve of b
        x, y = np.array(sorted(curve[b, q] for q in qs)).T
        diff = [(round(r - np.interp(s, x, y), 3), round(s, 3)) for s, r in (curve[a, q] for q in qs) if x[0] <= s <= x[-1]]
        print(f"  rule 2, P={a} minus P={b} at equal share: {[(float(d), float(s)) for d, s in diff]}")
    # post hoc (log #34): x = part of global's MRR that comes from cross-shard edges, instead of their share
    mean = lambda P, q, k, a="global": np.mean([d[k] for d in runs[(ds, P, q, a)].values()])
    mass = {(P, q): curve[P, q][0] * mean(P, q, "mrr_cross") / mean(P, q, "mrr") for P in Ps for q in qs}
    err = [curve[k][1] - (1 - mass[k]) for k in mass]
    print(f"  post hoc: ratio minus (1 - cross-shard part of global's MRR): {min(err):.3f} to {max(err):.3f}, "
          f"rank correlation over all points {stats.spearmanr(list(mass.values()), [curve[k][1] for k in mass])[0]:.2f} "
          f"(with the share {stats.spearmanr([curve[k][0] for k in mass], [curve[k][1] for k in mass])[0]:.2f})")
    for a, b in permutations(Ps, 2):
        x, y = np.array(sorted((mass[b, q], curve[b, q][1]) for q in qs)).T
        d = [curve[a, q][1] - np.interp(mass[a, q], x, y) for q in qs if x[0] <= mass[a, q] <= x[-1]]
        print(f"  post hoc, P={a} minus P={b} at equal part: {min(d):.3f} to {max(d):.3f}")
