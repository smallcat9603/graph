"""fig:trade: MRR of same-shard against cross-shard edges for every repair, validation part. PARSES out/a4, out/a7."""

from exhibits import *

STYLE = {"global negatives / pairs": (GREEN, "^"), "new partitions": ("#CC79A7", "D"), "copies": (BLUE, "o"), "alignment": (ORANGE, "x")}


def family(arm):
    if arm[0] in "nr":
        return ("global negatives / pairs", "new partitions")[arm[0] == "r"]
    return "copies" if arm.split("/")[1] == "none" else "alignment"


fig, axes = plt.subplots(1, 2, figsize=(COL, 2.1), layout="constrained", sharey=True)
for ax, g in zip(axes, ("wikipedia", "reddit")):
    runs = defaultdict(dict)
    for d in [*lines(f"a7/{g}_valid_s*.jsonl"), *lines(f"a4/{g}_valid_s*.jsonl")]:
        runs[d["arm"]][d["seed"]] = d
    for name, (color, marker) in STYLE.items():
        pts = [(mean(x, "mrr_cross"), mean(x, "mrr_same")) for arm, x in runs.items() if arm not in ("info", "global", "local_drop") and family(arm) == name]
        ax.plot(*zip(*pts), ls="", marker=marker, ms=3.2, mfc="none", mec=color, label=name)
        print(g, name, "cross %.3f-%.3f same %.3f-%.3f" % (min(p[0] for p in pts), max(p[0] for p in pts), min(p[1] for p in pts), max(p[1] for p in pts)))
    c = mean(runs["info"], "cross_test") if "info" in runs else None
    lo, hi = ((mean(runs[a], "mrr_cross"), mean(runs[a], "mrr_same")) for a in ("local_drop", "global"))
    ax.plot(*lo, "ks", ms=4.5)
    ax.plot(*hi, "k*", ms=7)
    ax.annotate("shard-only", lo, (0, 7), textcoords="offset points", fontsize=6.5)
    ax.annotate("global", hi, (-4, 6), textcoords="offset points", fontsize=6.5, ha="right" if g == "reddit" else "center")
    low = mean(runs["local_drop"], "mrr")
    x = np.array([0, 0.7])
    y = (low - c * x) / (1 - c)
    ax.plot(x, y, color=GREY, lw=0.8, ls=":")
    print(g, "cut", c, "shard-only", lo, "global", hi, "slope", round(-c / (1 - c), 2))
    ax.set_title(g)
    ax.set_xlabel("MRR, cross-shard edges")
    ax.set_xlim(0, (0.32, 0.7)[g == "reddit"])
axes[0].set_ylim(0, 1.05)
axes[0].set_ylabel("MRR, same-shard edges")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, handletextpad=0.1)
save(fig, "trade")
