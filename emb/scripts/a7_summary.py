"""A7: recovered share of the gap for anchor copies and alignment, paired by seed.

PARSES out/a7/*.jsonl; `global` and `local_drop` come from out/a4 (small graphs) and out/a2c (tgbl_review).

    .venv/bin/python scripts/a7_summary.py [valid|test] [rows]
"""

import json
import sys
from collections import defaultdict

import numpy as np

from embkg import paths

part = sys.argv[1] if len(sys.argv) > 1 else "valid"
rows = int(sys.argv[2]) if len(sys.argv) > 2 else 99
runs = defaultdict(lambda: defaultdict(dict))
for f in sorted((paths.OUT_DIR / "a7").glob(f"*_{part}_*s*.jsonl")):
    for d in map(json.loads, f.read_text().splitlines()):
        runs[d["dataset"], d["P"], d["epochs"]][d["arm"]][d["seed"]] = d
base = defaultdict(dict)
for f in [*sorted((paths.OUT_DIR / "a4").glob(f"*_{part}_s*.jsonl")), *sorted((paths.OUT_DIR / "a2c").glob("*.jsonl"))]:
    for d in map(json.loads, f.read_text().splitlines()):
        if (d["test_from"] == 0.7) == (part == "valid"):
            base[d["dataset"], d["P"], d["epochs"], d["arm"]][d["seed"]] = d

for key, arms in runs.items():
    ref, low = base[(*key, "global")], base[(*key, "local_drop")]
    seeds = sorted(arms["info"])
    assert all(arms["local_drop"][s]["mrr"] == low[s]["mrr"] for s in seeds), "local_drop differs from the earlier run"
    gap = np.array([ref[s]["mrr"] - low[s]["mrr"] for s in seeds])
    gap_auc = np.array([ref[s]["auc"] - low[s]["auc"] for s in seeds])
    n = arms["info"][seeds[0]]["n"]
    show = lambda k, x: np.mean([x[s][k] for s in seeds])
    print(f"\n{key[0]} P={key[1]} epochs={key[2]} {part} seeds {seeds}")
    for name, x in (("global", ref), ("local_drop", low)):
        print(f"  {name:16s} mrr {show('mrr', x):.3f} same {show('mrr_same', x):.3f} cross {show('mrr_cross', x):.3f} auc {show('auc', x):.3f} pairs {show('pairs', x):.0f}")
    opts = {a: x for a, x in arms.items() if a not in ("info", "local_drop", "global")}
    for a, x in sorted(opts.items(), key=lambda t: -show("mrr", t[1]))[:rows]:
        assert sorted(x) == seeds, (a, sorted(x))
        gain = np.array([x[s]["mrr"] - low[s]["mrr"] for s in seeds])
        gain_auc = np.mean([x[s]["auc"] - low[s]["auc"] for s in seeds])
        r = gain / gap
        print(f"  {a:16s} mrr {show('mrr', x):.3f} same {show('mrr_same', x):.3f} cross {show('mrr_cross', x):.3f} auc {show('auc', x):.3f}"
              f"  recovered {gain.mean() / gap.mean():+.2f} ({r.min():+.2f}..{r.max():+.2f}) auc {gain_auc / gap_auc.mean():+.2f}"
              f"  volume {show('volume', x):.3%} extra nodes {show('extra_nodes', x) / n:.2f}x pairs {show('pairs', x):.0f} full rank {show('full_rank_shards', x):.2f}")
