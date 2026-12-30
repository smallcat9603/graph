"""Chance level of the two link-prediction endpoints, and how many test edges repeat a training edge. No training.

    ../dnp/mpi/rw-temporal/.venv_part/bin/python scripts/chance_level.py      (run from emb/)

A scorer that knows nothing puts the answer at a uniform rank among its m negatives, so its expected MRR is
H(m+1)/(m+1) and its AUC 0.5. The untrained initial vectors are scored as a check.
"""

import sys

import numpy as np

sys.path.insert(0, ".")
from embkg import partition_lp as lp

sys.path.insert(0, str(lp.RWT))
H = np.cumsum(1 / np.arange(1, 102))
print("dataset part | hist rows, median negs, chance hist_mrr, untrained hist_mrr/auc | chance mrr | repeats: test, hist rows")
for ds, split in (("wikipedia", False), ("reddit", False), ("tgbl_review", True)):
    edges, t, n = lp.load(ds, split)
    train = edges[:int(0.7 * len(edges))]
    seen = np.unique(train[:, 0] * n + train[:, 1])
    W0 = (np.random.default_rng(0).random((n, 64)) - 0.5) / 64
    for part, lo, hi in (("valid", 0.7, 0.8), ("test", 0.8, 1.0)):
        test = edges[int(lo * len(edges)):int(hi * len(edges))]
        rows, negs = lp.historical_negatives(train, test, n)
        m = (negs >= 0).sum(axis=1)
        u = lp.eval_historical(W0, test, rows, negs)
        rep = np.isin(test[:, 0] * n + test[:, 1], seen)
        print(f"{ds} {part} | {len(rows)} {np.median(m):.0f} {(H[m] / (m + 1)).mean():.3f} "
              f"{u['hist_mrr']:.3f}/{u['hist_auc']:.3f} | {H[100] / 101:.3f} | {rep.mean():.3f} {rep[rows].mean():.3f}", flush=True)
