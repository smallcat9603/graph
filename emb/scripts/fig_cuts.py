"""fig:cuts: ten METIS cuts per shard count on reddit, and the cut share known before the test part. PARSES out/cuts, out/a2*."""

from scipy import stats

from exhibits import *

sim, runs = simulator(), defaultdict(dict)
for d in lines("cuts/*.jsonl"):
    runs[d["dataset"], d["P"]][d["cut"]] = d
fig, (a, b) = plt.subplots(1, 2, figsize=(COL, 1.95), layout="constrained")
for (P, color, marker) in ((8, GREY, "v"), (16, "#CC79A7", "D"), (32, ORANGE, "s"), (64, GREEN, "^"), (128, BLUE, "o")):
    x = runs["reddit", P]
    ref = sim["reddit", P, "global"][0]["mrr"]
    a.plot([100 * d["cut_test"] for d in x.values()], [d["mrr"] / ref for d in x.values()], ls="", marker=marker, ms=2.4, mew=0.7, mfc="none", mec=color, label=f"{P}")
    a.plot(100 * x[0]["cut_test"], x[0]["mrr"] / ref, ls="", marker="*", ms=6, mfc=color, mec="black", mew=0.5, zorder=5)
a.set(xlabel="test edges cut (%)", ylabel="MRR ratio to global", xlim=(0, 100), ylim=(0, 1.05))
a.legend(title="$P$", loc="lower left", handletextpad=0.1, borderpad=0, labelspacing=0.25, title_fontsize=7)
for g, color, marker in (("wikipedia", BLUE, "o"), ("reddit", ORANGE, "s"), ("tgbl_review", GREEN, "^")):
    d = [d for (h, _), x in runs.items() if h == g for d in x.values()]
    for key, fill in (("cut_train", "none"), ("cut_valid", color)):
        b.plot([100 * v[key] for v in d], [100 * v["cut_test"] for v in d], ls="", marker=marker, ms=2.8, mew=0.7, mfc=fill, mec=color,
               label=NAME[g] if fill != "none" else None)
b.plot([0, 100], [0, 100], color=GREY, lw=0.6)
b.set(xlabel="other edges cut (%)", ylabel="test edges cut (%)", xlim=(0, 100), ylim=(0, 102))
b.legend(loc="lower right", handletextpad=0.1, borderpad=0, labelspacing=0.25, bbox_to_anchor=(1.04, 0))
save(fig, "cuts")
for (g, P), x in sorted(runs.items()):
    v = list(x.values())
    line = f"{g} P={P} n={len(v)} test cut {min(d['cut_test'] for d in v):.3f}-{max(d['cut_test'] for d in v):.3f}"
    line += " | max |valid-test| %.3f, |train-test| %.3f" % tuple(max(abs(d[k] - d["cut_test"]) for d in v) for k in ("cut_valid", "cut_train"))
    if "mrr" in v[0]:
        ref = sim[g, P, "global"][0]["mrr"]
        r = [d["mrr"] / ref for d in v]
        assert x[0]["mrr"] == sim[g, P, "local_drop"][0]["mrr"], "cut 0 did not repeat"
        line += f" | ratio {min(r):.3f}-{max(r):.3f} mean {np.mean(r):.3f} std {np.std(r, ddof=1):.3f} (seeds {ratio(sim[g, P, 'local_drop'], sim[g, P, 'global'])[1]:.3f})"
        line += f" | rank corr {stats.spearmanr([d['cut_test'] for d in v], r)[0]:.2f} | same {min(d['mrr_same'] for d in v):.2f}-{max(d['mrr_same'] for d in v):.2f} cross {min(d['mrr_cross'] for d in v):.3f}-{max(d['mrr_cross'] for d in v):.3f}"
    print(line)
curve = {P: np.array(sorted((d["cut_test"], d["mrr"]) for d in runs["reddit", P].values())).T for P in (8, 16, 32, 64, 128)}
for lo in curve:
    for hi in curve:
        if hi > lo:
            x, y = curve[lo]
            u, v = curve[hi]
            k = (u >= x[0]) & (u <= x[-1])
            if k.any():
                print(f"rule 3, P={hi} minus P={lo}, equal share, n={k.sum()}: {((v[k] - np.interp(u[k], x, y)) / 0.687).round(3)}")
