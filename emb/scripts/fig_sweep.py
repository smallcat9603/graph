"""fig:sweep: ratio to one rank (engine) and to the global arm (simulator) over P. PARSES out/a2*, out/a6."""

from exhibits import *

sim, eng = simulator(), engine()
fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.95), sharey=True, layout="constrained")
for ax, g in zip(axes, GRAPHS):
    for runs, ref, label, style in (
            ({P: sim[g, P, "local_drop"] for d, P, a in sim if (d, a) == (g, "local_drop")}, lambda P: sim[g, P, "global"], "simulator",
             dict(color=ORANGE, marker="s", ls="--", mfc="white")),
            ({P: eng[g, P] for d, P in eng if d == g and P > 1}, lambda P: eng[g, 1], "engine", dict(color=BLUE, marker="o", ls="-"))):
        Ps = sorted(runs)
        m, s = np.array([ratio(runs[P], ref(P)) for P in Ps]).T
        ax.errorbar(Ps, m, s, label=label, capsize=2, **style)
        print(g, label, [(P, round(a, 3), round(b, 3), len(runs[P])) for P, a, b in zip(Ps, m, s)])
    ax.axhline(1, color=GREY, lw=0.6)
    ax.set_xscale("log", base=2)
    ticks = [4, 8, 16, 32, 64, 128] if g != "tgbl_review" else [4, 32, 128, 512, 1536]
    ax.set_xticks(ticks, ticks)
    ax.minorticks_off()
    ax.set_title(NAME[g])
    ax.set_xlabel("shards $P$")
axes[0].set_ylim(0, 1.12)
axes[0].set_ylabel("MRR ratio to unpartitioned")
axes[0].legend(loc="lower left")
save(fig, "sweep")
