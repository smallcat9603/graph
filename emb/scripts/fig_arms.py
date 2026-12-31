"""fig:arms: local negatives alone and dropped pairs alone against shard-only training. PARSES out/a2*."""

from exhibits import *

sim = simulator()
fig, axes = plt.subplots(1, 2, figsize=(COL, 1.85), sharey=True, layout="constrained")
for ax, g in zip(axes, ("wikipedia", "reddit")):
    Ps = [4, 8, 16, 32, 64, 128]
    for arm, label, st in (("global_randdrop", "random-drop", dict(color=GREEN, marker="^", ls=":")), ("local_train", "local-negatives", dict(color=BLUE, marker="o", ls="-")),
                           ("local_drop", "shard-only", dict(color=ORANGE, marker="s", ls="--", mfc="white"))):
        m, s = np.array([ratio(sim[g, P, arm], sim[g, P, "global"]) for P in Ps]).T
        ax.errorbar(Ps, m, s, label=label, capsize=1.5, **st)
        print(g, label, m.round(3))
    print(g, "pairs kept", [round(mean(sim[g, P, "local_drop"], "pairs") / mean(sim[g, P, "global"], "pairs"), 3) for P in Ps])
    ax.axhline(1, color=GREY, lw=0.6)
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ps, Ps)
    ax.minorticks_off()
    ax.set_title(g)
    ax.set_xlabel("shards $P$")
axes[0].set_ylim(0, 1.08)
axes[0].set_ylabel("MRR ratio to global")
axes[0].legend(loc="lower left")
save(fig, "arms")
