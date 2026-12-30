"""A6: link-prediction quality of the real MPI engine (rw-temporal, copied unchanged) at P ranks.

Run from emb/ with the partitioning venv; prints one JSON line per run:

    ../dnp/mpi/rw-temporal/.venv_part/bin/python scripts/a6_engine.py reddit --parts 1,4 --seeds 0 --walks 30 [--valid]
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from embkg import paths
from embkg.partition_lp import RWT, destination_pool, eval_random, load, metis, win_by_shard

A6 = paths.OUT_DIR / "a6"
MPI = os.environ.get("MPI_BIN", "/Users/smallcat/venv/qcsched/bin")  # Homebrew's Open MPI does not start (PMIx mismatch)


def build():
    d = A6 / "build"
    if not (d / "rw").exists():
        d.mkdir(parents=True, exist_ok=True)
        for f in [*RWT.glob("*.c"), *RWT.glob("*.h"), RWT / "Makefile"]:
            shutil.copy(f, d)
        subprocess.run(["make", f"CC={MPI}/mpicc"], cwd=d, check=True, stdout=subprocess.DEVNULL)
    return d / "rw"


def write_parts(root, name, train, t, shard, P):
    """Files in the format of partition_metis.py: local edges per rank, and routing entries for cut edges."""
    if P == 1:
        np.savetxt(root / f"{name}.txt", np.column_stack([train, t]), fmt="%d")
        return
    d = root / str(P)
    d.mkdir(exist_ok=True)
    su, sv = shard[train[:, 0]], shard[train[:, 1]]
    rt = [{} for _ in range(P)]
    for i in np.where(su != sv)[0].tolist():
        u, v, tt = int(train[i, 0]), int(train[i, 1]), int(t[i])
        rt[su[i]].setdefault(u, []).append((v, int(sv[i]), tt))
        rt[sv[i]].setdefault(v, []).append((u, int(su[i]), tt))
    for r in range(P):
        m = (su == r) & (sv == r)
        np.savetxt(d / f"{name}.sub{r}.txt", np.column_stack([train[m], t[m]]), fmt="%d")
        (d / f"{name}.rt{r}.txt").write_text("".join(f'{u} "{x}"\n' for u, x in rt[r].items()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset")
    p.add_argument("--parts", default="1")
    p.add_argument("--seeds", default="0")
    p.add_argument("--walks", default="30", help="comma-separated walks per node")
    p.add_argument("--valid", action="store_true", help="score the validation part (70-80%%) instead of the test part")
    p.add_argument("--split-ids", action="store_true")
    p.add_argument("--split-by", default="", help="also split the scores by the shards of these partition counts (for P=1)")
    a = p.parse_args()
    sys.path.insert(0, str(RWT))
    rw = build()
    edges, t, n = load(a.dataset, a.split_ids)
    m = len(edges)
    train, t = edges[:int(0.7 * m)], t[:int(0.7 * m)]
    test = edges[int(0.7 * m):int(0.8 * m)] if a.valid else edges[int(0.8 * m):]
    pool = destination_pool(edges, n)
    splits = {q: metis(train, n, int(q)) for q in filter(None, a.split_by.split(","))}
    for P in map(int, a.parts.split(",")):
        shard = metis(train, n, P) if P > 1 else np.zeros(n, dtype=np.int64)
        work = A6 / "work" / f"{a.dataset}_p{P}_{os.getpid()}"
        (work / "data").mkdir(parents=True)
        (work / "log").mkdir()
        write_parts(work / "data", a.dataset, train, t, shard, P)
        same = shard[test[:, 0]] == shard[test[:, 1]]
        for walks in map(int, a.walks.split(",")):
            for seed in map(int, a.seeds.split(",")):
                t0 = time.time()
                env = dict(os.environ, RNG_SEED=str(1 + seed), EMBED_DIM="64", EMBED_WIN="5", EMBED_NEG="5",
                           EMBED_MODE="fused", NO_LOG="1")
                r = subprocess.run([f"{MPI}/mpirun", "--oversubscribe", "-np", str(P), str(rw), a.dataset,
                                    str(walks * n // P), "11", "0", "0"], cwd=work, env=env, capture_output=True, text=True)
                assert r.returncode == 0, r.stderr[-2000:]
                rows = np.concatenate([np.loadtxt(f, ndmin=2) for f in work.glob("log/embed_*.txt") if f.stat().st_size])
                ids = rows[:, 0].astype(np.int64)
                assert len(np.unique(ids)) == len(ids), "a node is stored on two ranks"
                W = (np.random.default_rng(seed).random((n, 64)) - 0.5) / 64
                W[ids] = rows[:, 1:]
                for f in work.glob("log/embed_*.txt"):
                    f.unlink()
                e1 = next(x for x in r.stdout.splitlines() if x.startswith("E1 cross-rank pairs"))
                res = dict(eval_random(W, test, pool, same=same), **(win_by_shard(W, test, pool, shard) if P > 1 else {}))
                for q, sq in splits.items():
                    x = eval_random(W, test, pool, same=sq[test[:, 0]] == sq[test[:, 1]])
                    res |= {f"{k}_at{q}": x[k] for k in ("mrr_same", "mrr_cross")}
                print(json.dumps(dict(dataset=a.dataset, part="valid" if a.valid else "test", P=P, seed=seed, walks=walks,
                                      arm="engine", n=n, seen=len(ids), hops=e1.split()[3], cross_test=round(1 - float(same.mean()), 4),
                                      **{k: v if v is None else round(v, 5) for k, v in res.items()},
                                      seconds=round(time.time() - t0, 1))), flush=True)
        shutil.rmtree(work)


if __name__ == "__main__":
    main()
