"""Link-prediction quality of partitioned temporal walk embedding (plan.md, Track A).

One simulator for every arm, replacing e2_negsample.py and inc2_crosspair.py of
dnp/mpi/rw-temporal. Walks, pairs, initial vectors and evaluation negatives are
the same for all arms of a seed; only the partition, the negatives and the kept
pairs differ. numpy only; METIS comes from rw-temporal. Run from emb/:

    ../dnp/mpi/rw-temporal/.venv_part/bin/python -m embkg.partition_lp wikipedia --parts 4 --seed 0

Arms
    global           negatives from all nodes
    local_all        shard-local negatives, METIS on all edges, test edges included (published setup)
    local_train      shard-local negatives, METIS on training edges
    local_drop       local_train, and pairs that cross shards are dropped (what the engine does)
    global_randdrop  global negatives, as many pairs dropped at random as in local_drop
    local_random     shard-local negatives, random shards
"""

import argparse
import json
import sys
import time

import numpy as np

from embkg import paths

RWT = paths.GRAPH_ROOT / "dnp" / "mpi" / "rw-temporal"
ARMS = ("global", "local_all", "local_train", "local_drop", "global_randdrop", "local_random")


# --- walks and pairs -------------------------------------------------------

def time_csr(edges, t, n):
    """Undirected adjacency, sorted by (time, neighbour) within each node."""
    a = np.concatenate([edges[:, 0], edges[:, 1]])
    b = np.concatenate([edges[:, 1], edges[:, 0]])
    tt = np.concatenate([t, t]).astype(np.int64)
    o = np.lexsort((b, tt, a))
    xadj = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(a, minlength=n), out=xadj[1:])
    return xadj, b[o], tt[o]


def build_walks(xadj, nbr, tt, rng, n_walks=5, max_steps=10):
    """Time-respecting walks, n_walks from every node. Same draws as e2_negsample.build_walks."""
    walks = []
    x = xadj.tolist()
    for s in range(len(x) - 1):
        for _ in range(n_walks):
            cur, tcur, path = s, -1, [s]
            for _ in range(max_steps):
                hi = x[cur + 1]
                lo = x[cur] + int(tt[x[cur]:hi].searchsorted(tcur, side="right"))
                if hi <= lo:
                    break
                k = lo + int(rng.integers(hi - lo))
                cur, tcur = int(nbr[k]), int(tt[k])
                path.append(cur)
            if len(path) >= 2:
                walks.append(path)
    return walks


def skipgram_pairs(walks, window=5):
    """(centre, context) pairs in walk order, then centre, then context position."""
    lens = np.array([len(w) for w in walks])
    flat = np.concatenate([np.asarray(w, dtype=np.int64) for w in walks])
    start = np.concatenate([[0], np.cumsum(lens)[:-1]])
    tmpl = {L: np.array([(i, j) for i in range(L) for j in range(max(0, i - window), min(L, i + window + 1)) if i != j])
            for L in np.unique(lens).tolist()}
    npair = np.array([len(tmpl[L]) for L in lens.tolist()])
    off = np.concatenate([[0], np.cumsum(npair)[:-1]])
    out = np.empty((int(npair.sum()), 2), dtype=np.int64)
    for L, tp in tmpl.items():
        m = np.where(lens == L)[0]
        out[off[m][:, None] + np.arange(len(tp))] = flat[start[m][:, None, None] + tp]
    return out


# --- negatives -------------------------------------------------------------

class UnigramSampler:
    """freq^0.75 sampling per shard by binary search; O(n) memory for any number of shards.

    With one shard the draws equal indexing e2_negsample.unigram_table.
    """

    def __init__(self, freq, shard=None, power=0.75, size=10_000_000):
        n = len(freq)
        shard = np.zeros(n, dtype=np.int64) if shard is None else shard
        self.ids = np.argsort(shard, kind="stable")
        s = shard[self.ids]
        P = int(shard.max()) + 1
        p = freq[self.ids].astype(np.float64) ** power
        # per-shard sums; for one shard the summation order matches the old table
        tot = np.array([p.sum()]) if P == 1 else np.bincount(s, weights=p, minlength=P)
        counts = np.maximum(1, np.round(p / tot[s] * size)).astype(np.int64)
        self.cum = np.cumsum(counts)
        self.total = np.bincount(s, weights=counts, minlength=P).astype(np.int64)
        self.base = np.concatenate([[0], np.cumsum(self.total)[:-1]])

    def draw(self, rng, B, K, shard=None):
        """(B, K) negatives: from the shard given for each row, or from all nodes."""
        if shard is None:
            r = rng.integers(int(self.total[0]), size=(B, K))
        else:
            r = self.base[shard][:, None] + rng.integers(0, self.total[shard][:, None], size=(B, K))
        return self.ids[np.searchsorted(self.cum, r, side="right")]


# --- training --------------------------------------------------------------

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def add_rows(A, rows, vals):
    """np.add.at(A, rows, vals) for 2-D A: same additions in the same order, through numpy's fast 1-D path."""
    d = A.shape[1]
    np.add.at(A.reshape(-1), (rows[:, None] * d + np.arange(d)).reshape(-1), vals.reshape(-1))


def train_sgns(pairs, W0, C0, sampler, shard, seed, epochs=3, K=5, lr0=0.025, bs=4096, accumulate_u=False,
               neg_share=0.0, global_sampler=None, repartition=None, inplace=False):
    """Mini-batch SGNS as in e2_negsample.train_sgns; shard=None means global negatives.

    The old code updates a centre that occurs several times in a batch only once
    (`W[u] -= ...`). accumulate_u=True applies all of its gradients.

    neg_share: this share of the negatives comes from global_sampler instead of the shard.
    repartition: list of (shard, sampler); training steps through it round by round, as many
    rounds per epoch as fit, and a round trains only the pairs that its shards keep together.
    """
    W, C = (W0, C0) if inplace else (W0.copy(), C0.copy())
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        lr = lr0 * (1 - ep / (epochs + 1))
        order = rng.permutation(len(pairs))
        if repartition is None:
            batches = (order[b0:b0 + bs] for b0 in range(0, len(pairs), bs))
        else:
            batches = []
            R = len(repartition) // epochs
            for k, part in enumerate(np.array_split(order, R)):
                s = repartition[ep * R + k][0]
                part = part[s[pairs[part, 0]] == s[pairs[part, 1]]]
                batches += [(ep * R + k, part[b0:b0 + bs]) for b0 in range(0, len(part), bs)]
        for idx in batches:
            if repartition is not None:
                k, idx = idx
                shard, sampler = repartition[k]
            u, v = pairs[idx, 0], pairs[idx, 1]
            neg = sampler.draw(rng, len(u), K, None if shard is None else shard[u])
            if neg_share:
                neg = np.where(rng.random(neg.shape) < neg_share, global_sampler.draw(rng, len(u), K), neg)
            zu, zv, zn = W[u], C[v], C[neg]
            g_pos = (sigmoid(np.sum(zu * zv, axis=1)) - 1.0)[:, None]
            g_neg = sigmoid(np.einsum("bd,bkd->bk", zu, zn))
            gu = g_pos * zv + np.einsum("bk,bkd->bd", g_neg, zn)
            gn = g_neg[:, :, None] * zu[:, None, :]
            if accumulate_u:
                add_rows(W, u, -lr * gu)
            else:
                W[u] -= lr * gu
            add_rows(C, v, -lr * (g_pos * zu))
            add_rows(C, neg.reshape(-1), -lr * gn)
    return W


# --- evaluation ------------------------------------------------------------

def destination_pool(edges, n):
    """Destination nodes if the graph is (near-)bipartite, else all nodes."""
    src, dst = np.unique(edges[:, 0]), np.unique(edges[:, 1])
    if len(np.intersect1d(src, dst)) <= 0.02 * min(len(src), len(dst)):
        return dst
    return np.arange(n)


def split_mean(name, x, same):
    """Mean of a per-edge score, overall and for test edges inside a shard / across shards."""
    out = {name: float(x.mean())}
    if same is not None:
        out |= {f"{name}_{k}": float(x[m].mean()) if m.any() else None for k, m in (("same", same), ("cross", ~same))}
    return out


def eval_random(W, test, pool, Kn=100, seed=7, same=None):
    """Rank the true destination against Kn random ones. Negatives and tie rule as in e2_negsample.eval_lp.

    A random negative can be the true destination itself; mrr counts it against
    the positive (as published), mrr_clean ignores it.
    """
    rng = np.random.default_rng(seed)
    auc, mrr, hit, clean = [], [], [], []
    for b0 in range(0, len(test), 4096):
        u, v = test[b0:b0 + 4096, 0], test[b0:b0 + 4096, 1]
        pos = np.sum(W[u] * W[v], axis=1)[:, None]
        negi = pool[rng.integers(len(pool), size=(len(u), Kn))]
        neg = np.einsum("pd,pkd->pk", W[u], W[negi])
        ge = neg >= pos
        rank = ge.sum(axis=1) + 1
        auc.append((neg < pos).mean(axis=1))
        mrr.append(1.0 / rank)
        hit.append(rank <= 10)
        clean.append(1.0 / ((ge & (negi != v[:, None])).sum(axis=1) + 1))
    out = {}
    for k, x in dict(auc=auc, mrr=mrr, h10=hit, mrr_clean=clean).items():
        out |= split_mean(k, np.concatenate(x), same)
    return out


def win_by_shard(W, test, pool, shard, Kn=100, seed=7):
    """Share of random negatives beaten by the positive, by whether the negative is in the source's shard."""
    rng = np.random.default_rng(seed)
    test = test[:50_000]
    u = test[:, 0]
    negi = pool[rng.integers(len(pool), size=(len(u), Kn))]
    pos_same = shard[u] == shard[test[:, 1]]
    win, same = np.empty(negi.shape, dtype=bool), shard[negi] == shard[u][:, None]
    for b0 in range(0, len(u), 4096):
        s = slice(b0, b0 + 4096)
        win[s] = np.einsum("pd,pkd->pk", W[u[s]], W[negi[s]]) < np.sum(W[u[s]] * W[test[s, 1]], axis=1)[:, None]
    return {f"win_pos_{pn}_neg_{nn}": float(win[(pm[:, None]) & nm].mean())
            for pn, pm in (("same", pos_same), ("cross", ~pos_same)) for nn, nm in (("same", same), ("cross", ~same))}


def historical_negatives(train, test, n, Kn=100, min_past=2, cap=50_000, seed=7):
    """For each test edge (u, v): up to Kn distinct training destinations of u other than v.

    Test edges whose source has fewer than min_past such destinations are left out.
    Returns (test rows, negatives padded with -1).
    """
    rng = np.random.default_rng(seed)
    key = np.unique(train[:, 0].astype(np.int64) * n + train[:, 1])
    src, dst = key // n, key % n
    x = np.searchsorted(src, np.arange(n + 1))
    rows = np.arange(len(test))
    if len(rows) > cap:
        rows = np.sort(rng.choice(len(rows), cap, replace=False))
    keep, negs = [], []
    for r in rows.tolist():
        u, v = test[r]
        past = dst[x[u]:x[u + 1]]
        past = past[past != v]
        if len(past) < min_past:
            continue
        if len(past) > Kn:
            past = rng.choice(past, Kn, replace=False)
        row = np.full(Kn, -1, dtype=np.int64)
        row[:len(past)] = past
        keep.append(r)
        negs.append(row)
    return np.array(keep), np.array(negs)


def eval_historical(W, test, rows, negs, same=None):
    u, v = test[rows, 0], test[rows, 1]
    valid = negs >= 0
    pos = np.sum(W[u] * W[v], axis=1)[:, None]
    neg = np.einsum("pd,pkd->pk", W[u], W[negs])
    ge = ((neg >= pos) & valid).sum(axis=1)
    same = None if same is None else same[rows]
    return split_mean("hist_mrr", 1.0 / (ge + 1), same) | split_mean("hist_auc", 1 - ge / valid.sum(axis=1), same)


# --- partition and run -----------------------------------------------------

def metis(edges, n, P):
    from partition_metis import partition_with_metis
    a = np.concatenate([edges[:, 0], edges[:, 1]])
    b = np.concatenate([edges[:, 1], edges[:, 0]])
    o = np.argsort(a, kind="stable")
    xadj = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(np.bincount(a, minlength=n), out=xadj[1:])
    return np.asarray(partition_with_metis(xadj, b[o].astype(np.int32), P)[1], dtype=np.int64)


def move_nodes(shard, share, P, rng):
    """Give a random share of the nodes a uniformly random shard. The same rng state moves nested node sets."""
    order, target = rng.permutation(len(shard)), rng.integers(P, size=len(shard))
    m = order[:round(share * len(shard))]
    out = shard.copy()
    out[m] = target[m]
    return out


def remote_negatives(pairs, freq, shard, P):
    """Probability that a negative drawn from all nodes lies outside the shard of its source."""
    p = freq.astype(np.float64) ** 0.75
    return 1 - float(np.bincount(shard[pairs[:, 0]], minlength=P) / len(pairs) @ np.bincount(shard, weights=p, minlength=P) / p.sum())


def anchor_copies(pairs, shard, anchor, P, rng):
    """local_drop with a copy of every anchor in each shard that trains it.

    Returns (kept pairs on copy ids, node of each copy id, shard of each copy id). Other nodes have
    one id; an anchor also keeps one in its home shard. Without anchors the ids are the node ids.
    """
    u, v = pairs[:, 0], pairs[:, 1]
    s = np.where(~anchor[u], shard[u], np.where(~anchor[v], shard[v], rng.integers(P, size=len(pairs))))
    keep = (anchor[u] | (shard[u] == s)) & (anchor[v] | (shard[v] == s))
    ku, kv = u[keep] * P + s[keep], v[keep] * P + s[keep]
    keys = np.unique(np.concatenate([np.arange(len(shard)) * P + shard, ku, kv]))
    return np.stack([np.searchsorted(keys, ku), np.searchsorted(keys, kv)], axis=1), keys // P, keys % P


def align(X, node, shard, weight, n, how, rounds=5):
    """Map every shard's vectors into one frame through its anchor copies (rows with weight > 0).

    how: "orth" is a rotation, "sim" adds scale and shift. Returns the mapped rows.
    """
    order = np.argsort(shard, kind="stable")
    cut = np.concatenate([[0], np.flatnonzero(np.diff(shard[order])) + 1, [len(order)]])
    groups = [order[a:b] for a, b in zip(cut[:-1], cut[1:])]
    first = max(groups, key=lambda g: weight[g].sum())
    ref, seen = np.zeros((n, X.shape[1])), np.zeros(n, dtype=bool)
    m = first[weight[first] > 0]
    ref[node[m]], seen[node[m]] = X[m], True
    size = np.linalg.norm(ref[seen])
    Y = X.copy()
    for _ in range(rounds):
        for g in groups:
            m = g[(weight[g] > 0) & seen[node[g]]]
            if len(m) == 0:
                continue
            A, B = X[m], ref[node[m]]
            ma, mb = (A.mean(0), B.mean(0)) if how == "sim" else (0.0, 0.0)
            U, _, Vt = np.linalg.svd((A - ma).T @ (B - mb))
            c = np.linalg.norm(B - mb) / max(np.linalg.norm(A - ma), 1e-12) if how == "sim" and len(m) > 1 else 1.0
            Y[g] = c * (X[g] - ma) @ (U @ Vt) + mb
        ref, seen = anchor_mean(Y, node, weight, n)
        if how == "sim" and seen.any():
            ref *= size / np.linalg.norm(ref)
    return Y


def anchor_mean(Y, node, weight, n):
    """Weighted mean of the copies of each anchor, and which nodes have one."""
    m, total = weight > 0, np.bincount(node, weights=weight, minlength=n)
    out = np.zeros((n, Y.shape[1]))
    add_rows(out, node[m], Y[m] * weight[m, None])
    out[total > 0] /= total[total > 0, None]
    return out, total > 0


def load(dataset, split_ids=False):
    """Edges in time order with dense node ids. split_ids: give destinations their own id space."""
    from partition_metis import load_edges
    e = load_edges(str(RWT / "data" / f"{dataset}.txt"))
    e = e[np.argsort(e[:, 2], kind="stable")]
    uv = e[:, :2].astype(np.int64)
    if split_ids:
        uv[:, 1] += uv.max() + 1
    nodes, inv = np.unique(uv.reshape(-1), return_inverse=True)
    return inv.reshape(-1, 2), e[:, 2], len(nodes)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset")
    p.add_argument("--parts", default="4", help="comma-separated; global is trained once for all of them")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--arms", default="global,local_all,local_train,local_drop")
    p.add_argument("--train-frac", type=float, default=0.8)
    p.add_argument("--test-from", type=float, default=0.8, help="test = edges after this fraction")
    p.add_argument("--test-to", type=float, default=1.0, help="and up to this one; 0.7 and 0.8 give the validation part")
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--accumulate-u", action="store_true")
    p.add_argument("--split-ids", action="store_true")
    p.add_argument("--move", default="0", help="comma-separated shares (%%) of nodes moved from METIS to random shards")
    p.add_argument("--copy-dtype", default="float64", help="A7 only: float32 halves the memory of the copies")
    p.add_argument("--recover", default="", help="A4: comma-separated n<%%>p<%%> (shares of global negatives and of "
                   "cross-shard pairs added to local_drop), r<rounds per epoch> (new METIS cut each round) or a<%%> (A7: "
                   "anchors copied to the shards, then alignment; a5s/none/home for one variant)")
    a = p.parse_args()
    arms = a.arms.split(",")
    assert set(arms) <= set(ARMS), arms
    assert a.train_frac <= a.test_from
    moves = [float(q) for q in a.move.split(",")]
    assert moves == [0] or "local_all" not in arms, "local_all ignores --move"
    sys.path.insert(0, str(RWT))
    t0 = time.time()

    edges, t, n = load(a.dataset, a.split_ids)
    train, test = edges[:int(a.train_frac * len(edges))], edges[int(a.test_from * len(edges)):int(a.test_to * len(edges))]
    rng = np.random.default_rng(a.seed)
    pairs = skipgram_pairs(build_walks(*time_csr(train, t[:len(train)], n), rng))
    W0, C0 = (rng.random((n, a.dim)) - 0.5) / a.dim, np.zeros((n, a.dim))
    freq = np.bincount(pairs[:, 0], minlength=n) + 1
    pool = destination_pool(edges, n)
    rows, negs = historical_negatives(train, test, n)

    W_global = None
    setup_s = round(time.time() - t0, 1)
    parts = {P: metis(train, n, P) for P in map(int, a.parts.split(","))}
    for P, move in [(P, q) for P in parts for q in moves]:
        aux = np.random.default_rng(1000 + a.seed)  # random shards and random drops only
        s_train = move_nodes(parts[P], move / 100, P, np.random.default_rng(2000 + a.seed))
        same = s_train[pairs[:, 0]] == s_train[pairs[:, 1]]
        same_test = s_train[test[:, 0]] == s_train[test[:, 1]]
        base = dict(dataset=a.dataset, split_ids=a.split_ids, P=P, move=move, seed=a.seed, dim=a.dim, epochs=a.epochs, batch=a.batch,
                    accumulate_u=a.accumulate_u, train_frac=a.train_frac, test_from=a.test_from, test_to=a.test_to)
        print(json.dumps(dict(base, arm="info", n=n, train=len(train), test=len(test), pool=len(pool), pairs=len(pairs),
                              shards_used=len(np.unique(s_train)), cross_pair=round(1 - float(same.mean()), 4),
                              cross_test=round(1 - float(same_test.mean()), 4),
                              cross_hist=round(1 - float(same_test[rows].mean()), 4), hist_rows=len(rows),
                              hist_median_negs=float(np.median((negs >= 0).sum(axis=1))), setup_s=setup_s)), flush=True)

        for arm in arms:
            t1 = time.time()
            shard = {"local_train": s_train, "local_drop": s_train}.get(arm)
            if arm == "local_all":
                shard = metis(edges, n, P)
            elif arm == "local_random":
                shard = aux.integers(P, size=n)
            use = pairs
            if arm == "local_drop":
                use = pairs[same]
            elif arm == "global_randdrop":
                use = pairs[np.sort(aux.permutation(len(pairs))[:int(same.sum())])]
            if arm == "global" and W_global is not None:
                W = W_global
            else:
                W = train_sgns(use, W0, C0, UnigramSampler(freq, shard), shard, a.seed + 42, a.epochs,
                               bs=a.batch, accumulate_u=a.accumulate_u)
            if arm == "global":
                W_global = W
            res = dict(eval_random(W, test, pool, same=same_test), **eval_historical(W, test, rows, negs, same_test),
                       **win_by_shard(W, test, pool, s_train))
            print(json.dumps(dict(base, arm=arm, pairs=len(use), **{k: v if v is None else round(v, 5) for k, v in res.items()},
                                  seconds=round(time.time() - t1, 1))), flush=True)

        # Remote vectors read per epoch; `global` reads one per cross-shard pair and one per remote negative.
        full = int((~same).sum()) + 5 * len(pairs) * remote_negatives(pairs, freq, s_train, P)
        for spec in filter(None, a.recover.split(",")):
            t1 = time.time()
            aux = np.random.default_rng(3000 + a.seed)
            kw = dict(epochs=a.epochs, bs=a.batch, accumulate_u=a.accumulate_u)
            if spec[0] == "a":
                cut = s_train[train[:, 0]] != s_train[train[:, 1]]
                border = np.bincount(train[cut].reshape(-1), minlength=n)
                anchor = np.zeros(n, dtype=bool)
                anchor[np.argsort(-border, kind="stable")[:round(float(spec[1:].split("/")[0].rstrip("si")) / 100 * n)]] = True
                use, node, where = anchor_copies(pairs, s_train, anchor, P, aux)
                trained = np.bincount(use.reshape(-1), minlength=len(node))
                f = np.where(anchor[node], np.bincount(use[:, 0], minlength=len(node)) + 1, freq[node])
                weight = np.where(anchor[node], trained, 0).astype(np.float64)
                home = where == s_train[node]
                share, *one = spec.split("/")  # a5 runs every variant, a5s/none/home only that one
                for start in "si":
                    if one and share[-1] != start:
                        continue
                    V0 = W0.astype(a.copy_dtype)[node]
                    if start == "i":
                        V0 = np.where(home[:, None], V0, (aux.random(V0.shape) - 0.5) / a.dim)
                    X = train_sgns(use, V0, C0.astype(a.copy_dtype)[node], UnigramSampler(f, where), where, a.seed + 42, inplace=True, **kw)
                    for how in one[:1] or ("none", "orth", "sim"):
                        Y = X if how == "none" else align(X, node, where, weight, n, how)
                        W = np.empty((n, a.dim))
                        W[node[home]] = Y[home]
                        for final in one[1:] or ("home", "mean"):
                            if final == "mean":
                                mean, has = anchor_mean(Y, node, weight, n)
                                W[has] = mean[has]
                            moved = 0 if (how, final) == ("none", "home") else 2 * int((weight > 0).sum())
                            res = dict(eval_random(W, test, pool, same=same_test), **win_by_shard(W, test, pool, s_train))
                            print(json.dumps(dict(base, copy_dtype=a.copy_dtype, arm=f"{share if one else share + start}/{how}/{final}", pairs=len(use),
                                                  volume=round(moved / (full * a.epochs), 6), extra_nodes=len(node) - n,
                                                  full_rank_shards=round(float((np.bincount(where[weight > 0], minlength=P) >= a.dim).mean()), 3),
                                                  **{k: v if v is None else round(v, 5) for k, v in res.items()},
                                                  seconds=round(time.time() - t1, 1))), flush=True)
                continue
            if spec[0] == "r":
                rounds = []
                for _ in range(int(spec[1:]) * a.epochs):
                    new = aux.permutation(n)  # METIS on renumbered nodes gives another cut
                    s = metis(new[train], n, P)[new]
                    rounds.append((s, UnigramSampler(freq, s)))
                kept = np.mean([(s[pairs[:, 0]] == s[pairs[:, 1]]).mean() for s, _ in rounds])
                W = train_sgns(pairs, W0, C0, None, None, a.seed + 42, repartition=rounds, **kw)
                used, remote = int(kept * len(pairs)), 2 * n * int(spec[1:])  # both vectors of every node, per round
            else:
                ns, ps = (float(x) / 100 for x in spec[1:].split("p"))
                use = pairs[same | (aux.random(len(pairs)) < ps)]
                W = train_sgns(use, W0, C0, UnigramSampler(freq, s_train), s_train, a.seed + 42, neg_share=ns,
                               global_sampler=UnigramSampler(freq), **kw)
                used = len(use)
                remote = used - int(same.sum()) + ns * 5 * used * remote_negatives(use, freq, s_train, P)
            res = dict(eval_random(W, test, pool, same=same_test), **win_by_shard(W, test, pool, s_train))
            print(json.dumps(dict(base, arm=spec, pairs=used, volume=round(remote / full, 5),
                                  **{k: v if v is None else round(v, 5) for k, v in res.items()},
                                  seconds=round(time.time() - t1, 1))), flush=True)


if __name__ == "__main__":
    main()
