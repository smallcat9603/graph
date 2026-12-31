"""Test edges with a node that never occurs in training, scored apart (measurement_log #56). One JSON line per arm.

    ../dnp/mpi/rw-temporal/.venv_part/bin/python scripts/unseen.py reddit --parts 32,64 --seed 0 [--no-train]     (from emb/)

Repeats the runs of the shard sweep; only the split of the scores is new.
"""

import argparse
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from embkg import partition_lp as lp

EPOCHS = {"reddit": 3, "wikipedia": 30, "tgbl_review": 3}
p = argparse.ArgumentParser()
p.add_argument("dataset")
p.add_argument("--parts", required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--no-train", action="store_true")
a = p.parse_args()
sys.path.insert(0, str(lp.RWT))
edges, t, n = lp.load(a.dataset, a.dataset == "tgbl_review")
m = len(edges)
train, valid, test = edges[:int(0.7 * m)], edges[int(0.7 * m):int(0.8 * m)], edges[int(0.8 * m):]
known = np.zeros(n, dtype=bool)
known[train.reshape(-1)] = True
seen = {k: known[e].all(axis=1) for k, e in (("valid", valid), ("test", test))}
parts = {P: lp.metis(train, n, P) for P in map(int, a.parts.split(","))}
cut = lambda s, e: s[e[:, 0]] != s[e[:, 1]]
for P, s in parts.items():
    out = dict(dataset=a.dataset, P=P, seed=a.seed, arm="cuts", unseen_test=1 - seen["test"].mean(), cut_train=cut(s, train).mean())
    for k, e in (("valid", valid), ("test", test)):
        c = cut(s, e)
        out |= {f"cut_{k}": c.mean(), f"cut_{k}_seen": c[seen[k]].mean(), f"cut_{k}_unseen": c[~seen[k]].mean()}
    print(json.dumps({k: round(float(v), 5) if isinstance(v, (float, np.floating)) else v for k, v in out.items()}), flush=True)
if a.no_train:
    sys.exit()

rng = np.random.default_rng(a.seed)
pairs = lp.skipgram_pairs(lp.build_walks(*lp.time_csr(train, t[:len(train)], n), rng))
W0, C0 = (rng.random((n, 64)) - 0.5) / 64, np.zeros((n, 64))
freq = np.bincount(pairs[:, 0], minlength=n) + 1
pool = lp.destination_pool(edges, n)


def rr(W, Kn=100, seed=7):
    """Reciprocal rank of every test edge, with the draws of eval_random."""
    g, out = np.random.default_rng(seed), []
    for b in range(0, len(test), 4096):
        u, v = test[b:b + 4096, 0], test[b:b + 4096, 1]
        neg = np.einsum("pd,pkd->pk", W[u], W[pool[g.integers(len(pool), size=(len(u), Kn))]])
        out.append(1.0 / ((neg >= np.sum(W[u] * W[v], axis=1)[:, None]).sum(axis=1) + 1))
    return np.concatenate(out)


def train_arm(s):
    use = pairs if s is None else pairs[s[pairs[:, 0]] == s[pairs[:, 1]]]
    return rr(lp.train_sgns(use, W0, C0, lp.UnigramSampler(freq, s), s, a.seed + 42, EPOCHS[a.dataset], bs=256, accumulate_u=True))


scores = {"global": train_arm(None)}
for P, s in parts.items():
    scores["local_drop"] = train_arm(s)
    c, k = cut(s, test), seen["test"]
    for arm, x in scores.items():
        g = dict(mrr=x, mrr_seen=x[k], mrr_unseen=x[~k], mrr_seen_same=x[k & ~c], mrr_seen_cross=x[k & c], mrr_unseen_same=x[~k & ~c], mrr_unseen_cross=x[~k & c])
        print(json.dumps(dict(dataset=a.dataset, P=P, seed=a.seed, arm=arm, **{q: round(float(v.mean()), 5) for q, v in g.items()})), flush=True)
