"""Table bodies of the paper: tab:data, tab:abs, tab:wins, tab:cause, tab:repair, tab:hist. PARSES out/a2*, out/a4, out/a6, out/a7.

    .venv/bin/python scripts/tab_all.py
"""

from exhibits import *

sim, eng = simulator(), engine()
f3 = lambda x: f"{x:.3f}"


# tab:data
from embkg import partition_lp as pl

sys.path.insert(0, str(pl.RWT))

rows = []
for g in GRAPHS:
    e, t, n = pl.load(g, g == "tgbl_review")
    m = int(0.7 * len(e))
    seen, test = np.unique(e[:m, 0] * n + e[:m, 1]), e[int(0.8 * len(e)):]
    rep = np.isin(test[:, 0] * n + test[:, 1], seen).mean()
    rows.append(f"{NAME[g]} & {len(e):,} & {n:,} & {100 * rep:.1f}\\% & {EPOCHS[g]} & {30 if g == 'tgbl_review' else 100} \\\\\n".replace(",", "{,}"))
write_table("data", "".join(rows))

# tab:abs
rows = []
NODES = {"wikipedia": 9227, "reddit": 10984, "tgbl_review": 651226}
for g in GRAPHS:
    rows.append(f"{NAME[g]} & 1 & {NODES[g]:,} & --- & {f3(mean(eng[g, 1], 'mrr'))} & {f3(mean(sim[g, 4, 'global'], 'mrr'))} & 1 & 1 & "
                f"{f3(mean(eng[g, 1], 'auc'))} & {f3(mean(sim[g, 4, 'global'], 'auc'))} \\\\\n".replace(",", "{,}"))
    for P in sorted({P for d, P, a in sim if d == g and a == "local_drop"}):
        s = sim[g, P, "local_drop"]
        ms, ss = ratio(s, sim[g, P, "global"])
        e = eng.get((g, P))
        me, se = ratio(e, eng[g, 1]) if e else (0, 0)
        rows.append(f" & {P} & {NODES[g] / P:,.0f} & {100 * mean(sim[g, P, 'info'], 'cross_test'):.1f}\\% & {f3(mean(e, 'mrr')) if e else '---'} & {f3(mean(s, 'mrr'))} & "
                    f"{f'{me:.3f}$' + chr(92) + f'pm${se:.3f}' if e else '---'} & {ms:.3f}$\\pm${ss:.3f} & {f3(mean(e, 'auc')) if e else '---'} & {f3(mean(s, 'auc'))} \\\\\n".replace(",", "{,}"))
    rows.append("\\midrule\n" if g != GRAPHS[-1] else "")
write_table("abs", "".join(rows))

# tab:wins
rows = []
W = ["win_pos_same_neg_same", "win_pos_same_neg_cross", "win_pos_cross_neg_same", "win_pos_cross_neg_cross"]
for g, P in (("wikipedia", 128), ("reddit", 64), ("tgbl_review", 128)):
    for k, (name, x) in enumerate((("\\arm{global}", sim[g, P, "global"]), ("\\arm{shard-only}", sim[g, P, "local_drop"]), ("engine", eng[g, P]))):
        rows.append(f"{f'{NAME[g]}, $P={P}$' if k == 0 else ''} & {name} & " + " & ".join(f"{100 * mean(x, w):.0f}" for w in W) + " \\\\\n")
    rows.append("\\midrule\n" if g != "tgbl_review" else "")
write_table("wins", "".join(rows))

# tab:cause, tgbl-review
rows = []
ref = sim["tgbl_review", 4, "global"]
more = defaultdict(dict)
for d in lines("a2d/*.jsonl"):
    more[d["P"], d["arm"]][d["seed"]] = d
for P in (4, 128, 1536):
    cells = []
    for x in (sim["tgbl_review", P, "local_train"], sim["tgbl_review", P, "local_drop"], more.get((P, "local_drop")),
              sim["tgbl_review", P, "global_randdrop"], more.get((P, "global_randdrop"))):
        cells.append(f3(ratio(x, ref)[0]) if x else "---")
    kept = mean(sim["tgbl_review", P, "local_drop"], "pairs") / mean(ref, "pairs")
    rows.append(f"{P} & {100 * kept:.1f}\\% & " + " & ".join(cells) + " \\\\\n")
write_table("cause", "".join(rows))

# tab:repair, test part
rows = []
for g, P, cheap in (("wikipedia", 128, "n0p10"), ("reddit", 64, "r1"), ("tgbl_review", 128, None), ("tgbl_review", 1536, "r1")):
    glob, low = sim[g, P, "global"], sim[g, P, "local_drop"]
    copy = {d["seed"]: d for d in lines(f"a7/{g}_test_*.jsonl") if d["P"] == P and d["arm"] == "a5s/none/home"}
    c = {d["seed"]: d for d in lines(f"a4/{g}_test_*.jsonl") if d["P"] == P and d["arm"] == cheap}
    assert {s: d["mrr"] for s, d in copy.items()}.keys() == low.keys()
    rec = lambda x, k="mrr": (mean(x, k) - mean(low, k)) / (mean(glob, k) - mean(low, k))
    row = f"{NAME[g]} & {P} & {f3(mean(glob, 'mrr'))} & {f3(mean(low, 'mrr'))} & "
    row += f"{f3(mean(c, 'mrr'))} & ${rec(c):+.2f}$ & {100 * mean(c, 'volume'):.2f}\\% & " if c else "--- & --- & --- & "
    rows.append(row + f"{f3(mean(copy, 'mrr'))} & ${rec(copy):+.2f}$ & {1 + mean(copy, 'extra_nodes') / {'wikipedia': 9227, 'reddit': 10984, 'tgbl_review': 651226}[g]:.1f}$\\times$ \\\\\n")
    print(g, P, "AUC global/low/cheap/copy", [round(mean(x, "auc"), 3) for x in (glob, low, c, copy) if x], "pairs", round(mean(copy, "pairs") / mean(low, "pairs"), 1))
write_table("repair", "".join(rows))

# tab:hist, both kinds of negatives; chance level of the historical lists from scripts/chance_level.py (measurement_log #30)
rows = []
for g, Ps, chance in (("wikipedia", (4, 32, 128), 0.398), ("reddit", (4, 32, 64, 128), 0.340), ("tgbl_review", (4, 128, 1536), 0.344)):
    for k, P in enumerate(Ps):
        glob, low = sim[g, P, "global"], sim[g, P, "local_drop"]
        rows.append(f"{NAME[g] if k == 0 else ''} & {P} & {f3(ratio(low, glob)[0])} & {f3(chance) if k == 0 else ''} & {f3(mean(glob, 'hist_mrr')) if k == 0 else ''} & "
                    f"{f3(mean(low, 'hist_mrr'))} & {f3(ratio(low, glob, 'hist_mrr')[0])} \\\\\n")
    rows.append("\\midrule\n" if g != "tgbl_review" else "")
write_table("hist", "".join(rows))
