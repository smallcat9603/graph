"""Diagnostic for measurement_log #3/#4: label leakage, edge weights, asymmetric R, link prediction.

PARSES graph/data/airport*. Prints one JSON line per result and writes them to out/pilot_leakage.jsonl.
Uses embkg.rwemb stages, but calls eigsh with a fixed start vector (log #2, finding B).

    .venv/bin/python scripts/pilot_leakage.py
"""

import json
import time

import numpy as np
from scipy.sparse.linalg import eigsh
from sklearn import svm
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from embkg import graphio, paths, rwemb

TAU, DIM, SEEDS = 3, 128, range(5)
OUT = paths.OUT_DIR / "pilot_leakage.jsonl"
D = paths.GRAPH_DATA_DIR
records = []


def emit(**rec):
    records.append(rec)
    print(json.dumps(rec), flush=True)


def load(edges, tool="igraph"):
    return rwemb.standard_random_walk_transition_matrix(graphio.build_graph(graphio.read_edges(D / edges), tool), tool)


def mix(M, labels, alpha):
    """M_attr with one label layer; labels[i] == -1 means unlabeled.

    Vectorized for single-valued labels: the shared-label count is 1 if equal.
    """
    S = ((labels[:, None] == labels[None, :]) & (labels[:, None] >= 0)).astype(float)
    np.fill_diagonal(S, 0)
    deg = S.sum(axis=1)
    has = deg > 0
    out = M.copy()
    out[has] = alpha * M[has] + (1 - alpha) * S[has] / deg[has][:, None]
    return out


def embed(M, symmetrize=True):
    R = rwemb.preprocess_similarity_matrix(rwemb.autocovariance_matrix(M, TAU))
    asym = np.linalg.norm(R - R.T) / np.linalg.norm(R)
    if symmetrize:
        R = (R + R.T) / 2
    s, u = eigsh(R, k=DIM, which="LA", maxiter=R.shape[0] * 20, v0=np.ones(R.shape[0]))
    return rwemb.postprocess_decomposition(u, s), asym, s.min()


def classify(u, y, seed):
    tr, te = train_test_split(np.arange(len(y)), test_size=0.25, random_state=seed)
    pred = svm.SVC(kernel="linear", class_weight="balanced").fit(u[tr], y[tr]).predict(u[te])
    return accuracy_score(y[te], pred), f1_score(y[te], pred, average="macro")


def report(arm, embs, y, **extra):
    """embs: one embedding for all splits, or a list with one per split."""
    res = [classify(embs[s] if isinstance(embs, list) else embs, y, s) for s in SEEDS]
    acc, f1 = np.array(res).T
    emit(task="classify", arm=arm, acc=acc.round(4).tolist(), acc_mean=round(acc.mean(), 4), acc_std=round(acc.std(ddof=1), 4),
         macro_f1_mean=round(f1.mean(), 4), macro_f1_std=round(f1.std(ddof=1), 4), n=len(res), **extra)


def clean_embs(M, y, alpha):
    embs = []
    for s in SEEDS:
        tr, _ = train_test_split(np.arange(len(y)), test_size=0.25, random_state=s)
        masked = np.full(len(y), -1)
        masked[tr] = y[tr]
        embs.append(embed(mix(M, masked, alpha))[0])
    return embs


def link_prediction(arm, u, M_train, removed):
    """Rank all pairs that are not training edges by dot product; hits are the removed edges."""
    n = len(u)
    iu = np.triu_indices(n, 1)
    keep = M_train[iu] == 0
    score = (u @ u.T)[iu][keep]
    hit = np.zeros((n, n), dtype=bool)
    hit[removed[:, 0], removed[:, 1]] = hit[removed[:, 1], removed[:, 0]] = True
    hit = hit[iu][keep]
    order = np.argsort(-score, kind="stable")
    k = int(hit.sum())
    ranks = np.empty(len(score))
    ranks[order[::-1]] = np.arange(1, len(score) + 1)
    auc = (ranks[hit].sum() - k * (k + 1) / 2) / (k * (len(score) - k))
    emit(task="linkpred", arm=arm, auc=round(float(auc), 4), p_at_k=round(float(hit[order[:k]].mean()), 4),
         p_at_k10=round(float(hit[order[:k // 10]].mean()), 4), k=k)


def main():
    t0 = time.perf_counter()
    cont = graphio.read_labels(D / "airport.continent_0.labels").sort_values(0)[1].to_numpy()
    ctry = graphio.read_labels(D / "airport.country_0.labels").sort_values(0)[1].to_numpy()
    perm = np.random.default_rng(0).permutation(cont)

    M = load("airport_0.edges")
    ref = rwemb.M_attr(len(M), M.copy(), {i: [c] for i, c in enumerate(cont)}, None, 0.5, 1.0)
    assert np.allclose(mix(M, cont, 0.5), ref), "mix() disagrees with rwemb.M_attr"

    emit(task="info", majority=round(float(np.bincount(cont).max() / len(cont)), 4), n=len(cont),
         countries_in_two_continents=int(sum(len(set(cont[ctry == c])) > 1 for c in set(ctry))))

    topo, asym, smin = embed(M)
    report("topo", topo, cont, asym=float(asym), min_eig=float(smin))
    report("topo_weighted", embed(load("airport_0.edges", "networkx"))[0], cont)
    for sym in (True, False):
        u, asym, smin = embed(mix(M, cont, 0.5), sym)
        report("leak_sym" if sym else "leak_raw", u, cont, asym=float(asym), min_eig=float(smin))
    report("country", embed(mix(M, ctry, 0.5))[0], cont)
    for alpha in (0.9, 0.7, 0.5, 0.3):
        report(f"clean_a{alpha}", clean_embs(M, cont, alpha), cont)
    report("perm_topo", topo, perm)
    report("perm_leak", embed(mix(M, perm, 0.5))[0], perm)
    report("perm_clean", clean_embs(M, perm, 0.5), perm)

    removed = graphio.read_edges(D / "airport_0_removed.edges")[["source", "target"]].to_numpy()
    Mr = load("airport_0_remaining.edges")
    link_prediction("topo", embed(Mr)[0], Mr, removed)
    for name, lab in (("continent", cont), ("country", ctry), ("perm_continent", perm)):
        for alpha in (0.9, 0.5):
            link_prediction(f"{name}_a{alpha}", embed(mix(Mr, lab, alpha))[0], Mr, removed)
    deg = (Mr > 0).sum(axis=1).astype(float)
    link_prediction("baseline_degree_product", deg[:, None], Mr, removed)

    emit(task="done", seconds=round(time.perf_counter() - t0, 1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(json.dumps(r) for r in records) + "\n")


if __name__ == "__main__":
    main()
