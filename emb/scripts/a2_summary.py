"""A2: ratios to `global` by partition count, paired by seed, from out/<dir>/*.jsonl. PARSES its inputs.

    .venv/bin/python scripts/a2_summary.py [a2b]
"""

import json
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

from embkg import paths

runs = defaultdict(dict)
for f in sorted((paths.OUT_DIR / (sys.argv[1] if len(sys.argv) > 1 else "a2b")).glob("*.jsonl")):
    for line in f.read_text().splitlines():
        d = json.loads(line)
        runs[((d["dataset"], d["epochs"]), d["P"], d["arm"])][d["seed"]] = d

METRICS = ("hist_mrr", "hist_mrr_same", "hist_mrr_cross", "mrr", "mrr_same", "mrr_cross", "hist_auc", "auc")
for ds in sorted({k[0] for k in runs}):
    for P in sorted({k[1] for k in runs if k[0] == ds}):
        info, ref = runs[(ds, P, "info")], runs[(ds, P, "global")]
        mean = lambda k: np.mean([d[k] for d in info.values()])
        print(f"\n{ds[0]} {ds[1]} epochs P={P} nodes/shard {mean('n') / P:.0f} cross: pairs {mean('cross_pair'):.3f} "
              f"test {mean('cross_test'):.3f} hist. test {mean('cross_hist'):.3f} seeds {sorted(ref)}")
        print("  global absolute  " + " ".join(f"{m} {np.mean([d[m] for d in ref.values()]):.3f}" for m in METRICS))
        for arm in ("local_train", "local_drop", "global_randdrop"):
            x = runs.get((ds, P, arm))
            if not x:
                continue
            cells = []
            for m in METRICS:
                r = np.array([x[s][m] / ref[s][m] for s in sorted(ref)])
                cells.append(f"{m} {r.mean():.3f}±{r.std(ddof=1):.3f}")
            p = stats.ttest_1samp([x[s]["hist_mrr"] - ref[s]["hist_mrr"] for s in ref], 0).pvalue
            print(f"  {arm:16s} " + " ".join(cells) + f" p(hist_mrr) {p:.2g}")
