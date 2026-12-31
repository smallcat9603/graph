"""Many METIS cuts per shard count (measurement_log #49). Prints one JSON line per cut.

    ../dnp/mpi/rw-temporal/.venv_part/bin/python scripts/cuts.py reddit --parts 32,64 [--cuts 10] [--no-train]     (from emb/)

Cut 0 is the partition of the other experiments; the others come from METIS on renumbered nodes.
"""

import argparse
import json
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from embkg import partition_lp as lp

EPOCHS = {"reddit": 3, "wikipedia": 30, "tgbl_review": 3}
p = argparse.ArgumentParser()
p.add_argument("dataset")
p.add_argument("--parts", required=True)
p.add_argument("--cuts", type=int, default=10)
p.add_argument("--no-train", action="store_true")
a = p.parse_args()
sys.path.insert(0, str(lp.RWT))
edges, t, n = lp.load(a.dataset, a.dataset == "tgbl_review")
m = len(edges)
train, valid, test = edges[:int(0.7 * m)], edges[int(0.7 * m):int(0.8 * m)], edges[int(0.8 * m):]
if not a.no_train:
    rng = np.random.default_rng(0)
    pairs = lp.skipgram_pairs(lp.build_walks(*lp.time_csr(train, t[:len(train)], n), rng))
    W0, C0 = (rng.random((n, 64)) - 0.5) / 64, np.zeros((n, 64))
    freq = np.bincount(pairs[:, 0], minlength=n) + 1
    pool = lp.destination_pool(edges, n)
share = lambda s, e: round(float((s[e[:, 0]] != s[e[:, 1]]).mean()), 5)
for P in map(int, a.parts.split(",")):
    for cut in range(a.cuts):
        t0 = time.time()
        new = np.arange(n) if cut == 0 else np.random.default_rng(5000 + cut).permutation(n)
        s = lp.metis(new[train], n, P)[new]
        out = dict(dataset=a.dataset, P=P, cut=cut, cut_train=share(s, train), cut_valid=share(s, valid), cut_test=share(s, test),
                   shards_used=len(np.unique(s)))
        if not a.no_train:
            use = pairs[s[pairs[:, 0]] == s[pairs[:, 1]]]
            W = lp.train_sgns(use, W0, C0, lp.UnigramSampler(freq, s), s, 42, EPOCHS[a.dataset], bs=256, accumulate_u=True)
            res = lp.eval_random(W, test, pool, same=s[test[:, 0]] == s[test[:, 1]])
            out |= dict(pairs=len(use), **{k: round(v, 5) for k, v in res.items() if v is not None})
        print(json.dumps(dict(out, seconds=round(time.time() - t0, 1))), flush=True)
