"""A4: recovered share of the gap and communication volume per option, paired by seed. PARSES out/a4/*.jsonl.

    .venv/bin/python scripts/a4_summary.py [valid|test]
"""

import json
import sys
from collections import defaultdict

import numpy as np

from embkg import paths

part = sys.argv[1] if len(sys.argv) > 1 else "valid"
runs = defaultdict(lambda: defaultdict(dict))
for f in sorted((paths.OUT_DIR / "a4").glob(f"*_{part}_s*.jsonl")):
    for line in f.read_text().splitlines():
        d = json.loads(line)
        runs[(d["dataset"], d["P"], d["epochs"])][d["arm"]][d["seed"]] = d

for key, arms in runs.items():
    ref, low = arms["global"], arms["local_drop"]
    seeds = sorted(ref)
    print(f"\n{key[0]} P={key[1]} epochs={key[2]} {part} seeds {seeds}")
    gap = np.mean([ref[s]["mrr"] - low[s]["mrr"] for s in seeds])
    for arm, x in arms.items():
        if arm == "info":
            continue
        assert sorted(x) == seeds, (arm, sorted(x))
        m = lambda k: np.mean([x[s][k] for s in seeds])
        diff = np.array([x[s]["mrr"] - low[s]["mrr"] for s in seeds])
        vol = f"{m('volume'):7.2%}" if "volume" in x[seeds[0]] else "      -"
        sd = diff.std(ddof=1) if len(seeds) > 1 else 0.0
        print(f"  {arm:11s} volume {vol}  mrr {m('mrr'):.3f} same {m('mrr_same'):.3f} cross {m('mrr_cross'):.3f}"
              f"  minus local_drop {diff.mean():+.3f}±{sd:.3f}  recovered {diff.mean() / gap:+.2f}")
