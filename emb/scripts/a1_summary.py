"""Table of ratios to `global`, paired by seed, from out/a1/*.jsonl. PARSES its inputs.

    .venv/bin/python scripts/a1_summary.py
"""

import json
from collections import defaultdict

import numpy as np
from scipy import stats

from embkg import paths

runs = defaultdict(dict)
for f in sorted((paths.OUT_DIR / "a1").glob("*.jsonl")):
    for line in f.read_text().splitlines():
        d = json.loads(line)
        if d["arm"] != "info":
            runs[(f.stem.rsplit("_s", 1)[0], d["arm"])][d["seed"]] = d

for run in sorted({k[0] for k in runs}):
    ref = runs[(run, "global")]
    print(f"\n{run}")
    for arm in ("global", "local_all", "local_train", "local_drop"):
        x = runs[(run, arm)]
        seeds = sorted(set(x) & set(ref))
        if not seeds:
            continue
        cells = []
        for m in ("mrr", "auc", "hist_mrr", "hist_auc"):
            r = np.array([x[s][m] / ref[s][m] for s in seeds])
            sd = r.std(ddof=1) if len(r) > 1 else float("nan")
            cells.append(f"{m} {np.mean([x[s][m] for s in seeds]):.4f} ratio {r.mean():.3f}±{sd:.3f} [{r.min():.3f},{r.max():.3f}]")
        print(f"  {arm:12s} n={len(seeds)} " + " | ".join(cells))
    a, b = runs[(run, "local_all")], runs[(run, "local_train")]
    seeds = sorted(set(a) & set(b))
    if len(seeds) > 1:
        for m in ("mrr", "hist_mrr"):
            d = np.array([a[s][m] - b[s][m] for s in seeds])
            print(f"  local_all - local_train, {m}: {np.round(d, 4).tolist()} paired t p={stats.ttest_1samp(d, 0).pvalue:.3g}")
