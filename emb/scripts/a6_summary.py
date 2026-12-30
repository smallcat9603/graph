"""A6: ratio of the engine at P ranks to the engine at one rank, next to the simulator's local_drop / global.

PARSES out/a6/*_test.jsonl and the A2 runs.   .venv/bin/python scripts/a6_summary.py
"""

import json
from collections import defaultdict

import numpy as np

from embkg import paths

EPOCHS = {"reddit": 3, "wikipedia": 30, "tgbl_review": 3}  # split ids on tgbl_review
sim, eng = defaultdict(dict), defaultdict(dict)
for f in sorted(paths.OUT_DIR.glob("a2*/*.jsonl")):
    for d in map(json.loads, f.read_text().splitlines()):
        if (d["dataset"] in EPOCHS and d["epochs"] == EPOCHS[d["dataset"]] and d.get("move", 0) == 0 and d.get("test_from", 0.8) == 0.8
                and d["train_frac"] == 0.7 and d.get("accumulate_u") and d["batch"] == 256
                and d.get("split_ids", False) == (d["dataset"] == "tgbl_review")):
            sim[d["dataset"], d["P"], d["arm"]][d["seed"]] = d
for f in sorted((paths.OUT_DIR / "a6").glob("*_test.jsonl")):
    for d in map(json.loads, f.read_text().splitlines()):
        eng[d["dataset"], d["P"]][d["seed"]] = d


for f in sorted((paths.OUT_DIR / "a6").glob("*_ref.jsonl")):  # P=1 again, with its scores split by each P's shards
    for d in map(json.loads, f.read_text().splitlines()):
        assert d["mrr"] == eng[d["dataset"], 1][d["seed"]]["mrr"], "the engine did not repeat"
        eng[d["dataset"], 1][d["seed"]] = d


def ratio(x, ref, k):
    r = np.array([x[s][k] / ref[s][k] for s in sorted(x)])
    return r.mean(), r.std(ddof=1)


for ds in sorted({d for d, _ in eng}):
    ref = eng[ds, 1]
    print(f"\n{ds}: engine at P=1 MRR {np.mean([d['mrr'] for d in ref.values()]):.3f} AUC {np.mean([d['auc'] for d in ref.values()]):.3f}")
    for P in sorted(P for d, P in eng if d == ds and P > 1):
        x, s, g = eng[ds, P], sim[ds, P, "local_drop"], sim[ds, P, "global"]
        same, cross = (np.mean([x[k][m] / ref[k][f"{m}_at{P}"] for k in x]) for m in ("mrr_same", "mrr_cross"))
        e, es = ratio(x, ref, "mrr")
        m, ms = ratio(s, g, "mrr")
        ok = abs(e - m) <= 2 * ms
        print(f"  P={P:3d} n={len(x)}/{len(s)} engine {e:.3f}±{es:.3f}  simulator {m:.3f}±{ms:.3f}  within 2 std: {ok}"
              f"   MRR engine {np.mean([d['mrr'] for d in x.values()]):.3f} simulator {np.mean([d['mrr'] for d in s.values()]):.3f}"
              f"   engine same/cross ratio {same:.2f}/{cross:.2f}"
              f"   simulator same/cross ratio {ratio(s, g, 'mrr_same')[0]:.2f}/{ratio(s, g, 'mrr_cross')[0]:.2f}"
              f"   cut test edges {x[0]['cross_test']:.3f} win cross {np.mean([d['win_pos_cross_neg_cross'] for d in x.values()]):.2f}")
