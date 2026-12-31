"""fig:edges: the engine's ratio on test edges inside a shard and across shards. PARSES out/a6."""

from exhibits import *

eng = engine()
fig, axes = plt.subplots(1, 3, figsize=(COL, 1.75), sharey=True, layout="constrained", width_ratios=(3, 4, 3))
for ax, g in zip(axes, GRAPHS):
    Ps = sorted(P for d, P in eng if d == g and P > 1)
    for k, (key, label, color, hatch) in enumerate((("mrr_same", "same shard", BLUE, ""), ("mrr_cross", "across shards", ORANGE, "////"))):
        m, s = np.array([ratio(eng[g, P], eng[g, 1], key, f"{key}_at{P}") for P in Ps]).T
        ax.bar(np.arange(len(Ps)) + 0.4 * k - 0.2, m, 0.38, yerr=s, label=label, color=color if not hatch else "white", edgecolor=color,
               hatch=hatch, error_kw=dict(lw=0.8, capsize=1.5))
        print(g, key, [(P, round(a, 3), round(b, 3)) for P, a, b in zip(Ps, m, s)])
    ax.axhline(1, color=GREY, lw=0.6)
    ax.set_xticks(range(len(Ps)), Ps)
    ax.set_title(NAME[g])
axes[0].set_ylabel("MRR ratio to one rank")
axes[1].set_xlabel("ranks $P$")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
save(fig, "edges")
