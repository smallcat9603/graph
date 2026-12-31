"""Reads out/unseen/ (measurement_log #56): checks the totals against the shard sweep, prints cut shares and ratios.   .venv/bin/python scripts/unseen_summary.py"""

from collections import defaultdict

import numpy as np
from exhibits import lines, mean, ratio, simulator

r, cuts, s = defaultdict(dict), {}, simulator()
for d in lines("unseen/*.jsonl"):
    if d["arm"] == "cuts":
        cuts[d["dataset"], d["P"]] = d
    else:
        r[d["dataset"], d["P"], d["arm"]][d["seed"]] = d
for (g, P), c in sorted(cuts.items()):
    print(g, P, {k: round(100 * v, 1) for k, v in c.items() if k.startswith(("cut", "unseen"))})
for g, P in sorted({k[:2] for k in r}):
    G, L = r[g, P, "global"], r[g, P, "local_drop"]
    if not L:
        continue
    G = {k: G[k] for k in L}
    off = max(abs(x[k]["mrr"] - s[g, P, a][k]["mrr"]) for a, x in (("global", G), ("local_drop", L)) for k in x)
    print(g, P, f"seeds {len(L)}, largest difference from the sweep {off:.5f}")
    for q in ("mrr", "mrr_seen", "mrr_unseen", "mrr_seen_same", "mrr_seen_cross", "mrr_unseen_same", "mrr_unseen_cross"):
        v = [L[k][q] / G[k][q] for k in L]
        print(f"   {q:17s} global {mean(G, q):.3f}  shard-only {mean(L, q):.3f}  ratio {np.mean(v):.3f}")
