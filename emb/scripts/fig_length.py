"""fig:length: MRR on the validation part over the number of epochs. PARSES out/epochs."""

from exhibits import *

runs = defaultdict(dict)
for d in lines("epochs/*.jsonl"):
    runs[d["dataset"], d["P"], d["arm"], d["epochs"]][d["seed"]] = d
fig, axes = plt.subplots(1, 3, figsize=(COL, 1.75), sharey=True, layout="constrained")
for ax, g in zip(axes, GRAPHS):
    for P, arm, label, st in ((4, "global", "global", dict(color=GREY, marker="D", ls="-")), (4, "local_drop", "shard-only, $P=4$", dict(color=BLUE, marker="o", ls="-")),
                              (128, "local_drop", "shard-only, $P=128$", dict(color=ORANGE, marker="s", ls="--"))):
        ep = sorted(e for d, p, a, e in runs if (d, p, a) == (g, P, arm))
        if ep:
            y = [mean(runs[g, P, arm, e], "mrr") for e in ep]
            sd = [np.std([d["mrr"] for d in runs[g, P, arm, e].values()], ddof=1) for e in ep]
            ax.errorbar(ep, y, sd, label=label, capsize=1.5, ms=3, **{k: v for k, v in st.items() if k != "ms"})
            print(g, label, [(e, round(v, 3)) for e, v in zip(ep, y)])
    ax.axvline(EPOCHS[g], color=GREY, lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 10, 30], [1, 3, 10, 30])
    ax.minorticks_off()
    ax.set_title(NAME[g])
axes[1].set_xlabel("epochs")
axes[0].set_ylabel("MRR (validation)")
axes[0].set_ylim(0, 0.8)
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3, columnspacing=0.8, handlelength=1.4)
save(fig, "length")
