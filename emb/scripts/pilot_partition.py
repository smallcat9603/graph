"""Pilot for measurement_log #5/#6: partition leakage and the joint effect of local negatives + dropped pairs.

Imports the unmodified functions of dnp/mpi/rw-temporal/e2_negsample.py. PARSES its data file.

    ../dnp/mpi/rw-temporal/.venv_part/bin/python scripts/pilot_partition.py wikipedia <P> <seed>
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
RWT = Path(__file__).resolve().parents[2] / "dnp" / "mpi" / "rw-temporal"
sys.path.insert(0, str(RWT))
import e2_negsample as e2
from partition_metis import load_edges, partition_with_metis

DIM, EPOCHS, WIN = 64, 3, 5


def metis(edges, n, P):
    a = np.concatenate([edges[:, 0], edges[:, 1]])
    b = np.concatenate([edges[:, 1], edges[:, 0]])
    o = np.argsort(a, kind="stable")
    xadj = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(np.bincount(a, minlength=n), out=xadj[1:])
    return np.asarray(partition_with_metis(xadj, b[o].astype(np.int32), P)[1], dtype=np.int64)


def main():
    ds, P, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    t0 = time.time()
    e2.RNG = np.random.default_rng(seed)
    edges = load_edges(str(RWT / "data" / f"{ds}.txt"))
    edges = edges[np.argsort(edges[:, 2], kind="stable")]
    nodes, inv = np.unique(edges[:, :2].reshape(-1), return_inverse=True)
    inv, n, split = inv.reshape(-1, 2), len(nodes), int(0.8 * len(edges))
    tr, te = inv[:split], inv[split:]

    adj = [[] for _ in range(n)]
    for (a, b), t in zip(tr.tolist(), edges[:split, 2].tolist()):
        adj[a].append((int(t), b))
        adj[b].append((int(t), a))
    for x in adj:
        x.sort()
    adj_t = [np.array([e[0] for e in x], dtype=np.int64) for x in adj]
    walks = e2.build_walks(adj, adj_t, n, n_walks=5, max_steps=10)
    pairs = np.array([(w[i], w[j]) for w in walks for i in range(len(w))
                      for j in range(max(0, i - WIN), min(len(w), i + WIN + 1)) if i != j], dtype=np.int64)

    freq = np.bincount(pairs[:, 0], minlength=n) + 1
    gtab = e2.unigram_table(freq, np.arange(n))
    W0, C0 = (e2.RNG.random((n, DIM)) - 0.5) / DIM, np.zeros((n, DIM))
    pool = e2.detect_dst_pool(inv, n)
    rng = np.random.default_rng(1000 + seed)

    def run(arm, p, shard=None):
        tables = None if shard is None else [e2.unigram_table(freq[m], m) if len(m) else gtab
                                             for m in (np.where(shard == s)[0] for s in range(P))]
        W = e2.train_sgns(p, W0, C0, shard, tables, None, "global" if shard is None else "local",
                          epochs=EPOCHS, global_table=gtab, seed=seed + 42)
        auc, mrr, h10 = e2.eval_lp(W, te, n, np.random.default_rng(7), dst_pool=pool)
        print(json.dumps(dict(ds=ds, P=P, seed=seed, arm=arm, auc=round(auc, 4), mrr=round(mrr, 4), h10=round(h10, 4), pairs=len(p))), flush=True)

    s_all, s_tr = metis(inv, n, P), metis(tr, n, P)
    same = s_tr[pairs[:, 0]] == s_tr[pairs[:, 1]]
    run("global", pairs)
    run("local_metis_all", pairs, s_all)
    run("local_metis_train", pairs, s_tr)
    run("local_random", pairs, rng.integers(P, size=n))
    run("local_drop", pairs[same], s_tr)
    run("global_randdrop", pairs[np.sort(rng.permutation(len(pairs))[:same.sum()])])
    print(json.dumps(dict(ds=ds, P=P, seed=seed, arm="info", n=n, cross_pair=round(1 - same.mean(), 4), seconds=round(time.time() - t0, 1))), flush=True)


if __name__ == "__main__":
    main()
