"""The simulator must draw exactly what e2_negsample.py drew, and must not leak the answer."""

import sys

import numpy as np
import pytest

from embkg import partition_lp as pl

sys.path.insert(0, str(pl.RWT))
sys.dont_write_bytecode = True
e2 = pytest.importorskip("e2_negsample")


@pytest.fixture
def graph():
    rng = np.random.default_rng(3)
    n = 60
    edges = np.column_stack([rng.integers(0, 40, 800), rng.integers(40, n, 800)])
    return edges, np.sort(rng.integers(0, 300, 800)), n


def test_walks_and_pairs_equal_old_code(graph):
    edges, t, n = graph
    adj = [[] for _ in range(n)]
    for (a, b), x in zip(edges.tolist(), t.tolist()):
        adj[a].append((x, b))
        adj[b].append((x, a))
    for x in adj:
        x.sort()
    e2.RNG = np.random.default_rng(0)
    old = e2.build_walks(adj, [np.array([e[0] for e in x], dtype=np.int64) for x in adj], n, 5, 10)
    new = pl.build_walks(*pl.time_csr(edges, t, n), np.random.default_rng(0))
    assert new == old
    pairs = [(w[i], w[j]) for w in old for i in range(len(w)) for j in range(max(0, i - 5), min(len(w), i + 6)) if i != j]
    assert np.array_equal(pl.skipgram_pairs(new), np.array(pairs))


def test_sampler_equals_old_tables():
    rng = np.random.default_rng(1)
    freq, shard = rng.integers(1, 500, 200), rng.integers(0, 5, 200)
    table = e2.unigram_table(freq, np.arange(200))
    got = pl.UnigramSampler(freq).draw(np.random.default_rng(9), 1000, 5)
    assert np.array_equal(got, table[np.random.default_rng(9).integers(len(table), size=(1000, 5))])
    s = pl.UnigramSampler(freq, shard)
    for k in range(5):
        m = np.where(shard == k)[0]
        tab = e2.unigram_table(freq[m], m)
        lo, hi = s.base[k], s.base[k] + s.total[k]
        assert np.array_equal(s.ids[np.searchsorted(s.cum, np.arange(lo, hi, 997), side="right")], tab[::997])
    rows = rng.integers(0, 5, 2000)
    assert (shard[s.draw(rng, len(rows), 5, rows)] == rows[:, None]).all()


def test_historical_negatives_are_past_and_exclude_the_answer(graph):
    edges, _, n = graph
    train, test = edges[:600], edges[600:]
    rows, negs = pl.historical_negatives(train, test, n)
    past = {u: set(train[train[:, 0] == u, 1].tolist()) for u in range(n)}
    for r, row in zip(rows, negs):
        got = row[row >= 0].tolist()
        assert len(got) == len(set(got)) >= 2
        assert set(got) == past[test[r, 0]] - {test[r, 1]}


def test_random_eval_equals_old_eval(graph):
    edges, _, n = graph
    W = np.random.default_rng(0).random((n, 8))
    pool = pl.destination_pool(edges, n)
    assert np.array_equal(pool, np.unique(edges[:, 1]))
    new = pl.eval_random(W, edges, pool)
    old = e2.eval_lp(W, edges, n, np.random.default_rng(7), dst_pool=pool)
    assert (new["auc"], new["mrr"], new["h10"]) == pytest.approx(old, abs=1e-12)
    assert new["mrr_clean"] >= new["mrr"]


def test_training_equals_old_code(graph):
    """Old update rule, global negatives: bit-identical to e2_negsample.train_sgns."""
    edges, t, n = graph
    pairs = pl.skipgram_pairs(pl.build_walks(*pl.time_csr(edges, t, n), np.random.default_rng(0)))
    freq = np.bincount(pairs[:, 0], minlength=n) + 1
    W0, C0 = (np.random.default_rng(1).random((n, 8)) - 0.5) / 8, np.zeros((n, 8))
    old = e2.train_sgns(pairs, W0, C0, None, None, None, "global", global_table=e2.unigram_table(freq, np.arange(n)), seed=42)
    assert np.array_equal(pl.train_sgns(pairs, W0, C0, pl.UnigramSampler(freq), None, 42), old)


def test_add_rows_equals_add_at():
    rng = np.random.default_rng(0)
    a = rng.random((30, 8))
    b, rows, vals = a.copy(), rng.integers(0, 30, 500), rng.random((500, 8))
    pl.add_rows(a, rows, vals)
    np.add.at(b, rows, vals)
    assert np.array_equal(a, b)


def test_same_and_cross_shard_means_add_up(graph):
    edges, _, n = graph
    train, test = edges[:600], edges[600:]
    rng = np.random.default_rng(0)
    W, shard = rng.random((n, 8)), rng.integers(0, 3, n)
    same = shard[test[:, 0]] == shard[test[:, 1]]
    rows, negs = pl.historical_negatives(train, test, n)
    r = pl.eval_random(W, test, pl.destination_pool(edges, n), same=same)
    h = pl.eval_historical(W, test, rows, negs, same)
    for res, k, m in ((r, "mrr", same), (h, "hist_mrr", same[rows])):
        assert res[k] == pytest.approx(m.mean() * res[f"{k}_same"] + (~m).mean() * res[f"{k}_cross"])


def test_move_nodes_keeps_metis_at_zero_and_moves_nested_sets():
    shard = np.random.default_rng(0).integers(0, 4, 1000)
    a, b, c = (pl.move_nodes(shard, q, 4, np.random.default_rng(5)) for q in (0, 0.25, 1))
    assert np.array_equal(a, shard)
    moved = b != shard
    assert 0.15 < moved.mean() < 0.22  # a quarter of the random targets are the old shard
    assert np.array_equal(b[moved], c[moved])
    assert abs((c == shard).mean() - 0.25) < 0.05


def test_recovery_options_reduce_to_known_arms(graph):
    edges, t, n = graph
    pairs = pl.skipgram_pairs(pl.build_walks(*pl.time_csr(edges, t, n), np.random.default_rng(0)))
    freq, rng = np.bincount(pairs[:, 0], minlength=n) + 1, np.random.default_rng(1)
    W0, C0, shard = (rng.random((n, 8)) - 0.5) / 8, np.zeros((n, 8)), rng.integers(0, 3, n)
    local, glob = pl.UnigramSampler(freq, shard), pl.UnigramSampler(freq)
    kw = dict(epochs=2, bs=64, accumulate_u=True)
    # one shard for everybody keeps every pair and draws globally: the global arm
    one = np.zeros(n, dtype=np.int64)
    ref = pl.train_sgns(pairs, W0, C0, glob, None, 5, **kw)
    assert np.array_equal(pl.train_sgns(pairs, W0, C0, None, None, 5, repartition=[(one, pl.UnigramSampler(freq, one))] * 2, **kw), ref)
    # without global negatives a shard learns nothing about the others; with them it does
    keep = pairs[shard[pairs[:, 0]] == shard[pairs[:, 1]]]
    drop = pl.train_sgns(keep, W0, C0, local, shard, 5, **kw)
    assert np.array_equal(pl.train_sgns(keep, W0, C0, local, shard, 5, neg_share=0.0, global_sampler=glob, **kw), drop)
    assert not np.array_equal(pl.train_sgns(keep, W0, C0, local, shard, 5, neg_share=0.1, global_sampler=glob, **kw), drop)


def test_remote_negatives_matches_a_draw():
    rng = np.random.default_rng(2)
    freq, shard = rng.integers(1, 50, 300), rng.integers(0, 4, 300)
    pairs = rng.integers(0, 300, (5000, 2))
    neg = pl.UnigramSampler(freq).draw(rng, len(pairs), 20)
    assert pl.remote_negatives(pairs, freq, shard, 4) == pytest.approx((shard[neg] != shard[pairs[:, :1]]).mean(), abs=0.01)


def test_anchor_copies(graph):
    edges, t, n = graph
    pairs = pl.skipgram_pairs(pl.build_walks(*pl.time_csr(edges, t, n), np.random.default_rng(0)))
    shard = np.random.default_rng(1).integers(0, 3, n)
    # no anchors: exactly local_drop, on the same ids
    use, node, where = pl.anchor_copies(pairs, shard, np.zeros(n, dtype=bool), 3, np.random.default_rng(2))
    assert np.array_equal(use, pairs[shard[pairs[:, 0]] == shard[pairs[:, 1]]])
    assert np.array_equal(node, np.arange(n)) and np.array_equal(where, shard)
    # with anchors: pairs stay inside a shard, and exactly the pairs of two non-anchors across shards are dropped
    anchor = np.arange(n) % 4 == 0
    use, node, where = pl.anchor_copies(pairs, shard, anchor, 3, np.random.default_rng(2))
    assert np.array_equal(where[use[:, 0]], where[use[:, 1]])
    cross = ~anchor[pairs].any(axis=1) & (shard[pairs[:, 0]] != shard[pairs[:, 1]])
    assert np.array_equal(node[use], pairs[~cross])
    assert np.array_equal(where[~anchor[node]], shard[node[~anchor[node]]])
    assert ((where == shard[node]) & anchor[node]).sum() == anchor.sum()


@pytest.mark.parametrize("how", ["orth", "sim"])
def test_align_undoes_what_it_allows(how):
    rng = np.random.default_rng(0)
    n, d, P = 200, 6, 4
    true, home = rng.normal(size=(n, d)), rng.integers(0, P, n)
    anchor = np.arange(n) < 20
    node = np.concatenate([np.arange(20, n), np.repeat(np.arange(20), P)])
    where = np.concatenate([home[20:], np.tile(np.arange(P), 20)])
    X = np.empty((len(node), d))
    for s in range(P):
        Q = np.linalg.qr(rng.normal(size=(d, d)))[0]
        c, b = (rng.uniform(0.5, 2), rng.normal(size=d)) if how == "sim" else (1.0, 0.0)
        X[where == s] = c * true[node[where == s]] @ Q + b
    w = anchor[node].astype(float)
    Y = pl.align(X, node, where, w, n, how)
    W, has = pl.anchor_mean(Y, node, w, n)
    assert np.array_equal(has, anchor)
    W[node[w == 0]] = Y[w == 0]
    D = lambda A: np.linalg.norm(A[:, None] - A[None], axis=2)
    ratio = D(W)[~np.eye(n, dtype=bool)] / D(true)[~np.eye(n, dtype=bool)]
    assert np.allclose(ratio, ratio[0])  # the common frame is the true one up to one rotation, shift and scale
