"""fig:parts: MRR of the engine split into the parts from same-shard and cross-shard test edges. PARSES out/a6."""

from exhibits import *

eng = engine()
fig, axes = plt.subplots(1, 3, figsize=(COL, 1.8), sharey=True, layout="constrained", width_ratios=(3, 4, 3))
for ax, g in zip(axes, GRAPHS):
    Ps = sorted(P for d, P in eng if d == g and P > 1)
    for i, P in enumerate(Ps):
        c = mean(eng[g, P], "cross_test")
        for k, (x, s, t) in enumerate(((eng[g, 1], f"mrr_same_at{P}", f"mrr_cross_at{P}"), (eng[g, P], "mrr_same", "mrr_cross"))):
            same, cross = (1 - c) * mean(x, s), c * mean(x, t)
            assert abs(same + cross - mean(x, "mrr")) < 2e-3
            pos = i + 0.4 * k - 0.2
            ax.bar(pos, same, 0.36, color=BLUE, alpha=(0.45, 1)[k], label=("one rank, same", "$P$ ranks, same")[k] if i == 0 else None)
            ax.bar(pos, cross, 0.36, bottom=same, color="white", edgecolor=ORANGE, hatch=("..", "////")[k], lw=0.8,
                   label=("one rank, across", "$P$ ranks, across")[k] if i == 0 else None)
            print(g, P, ("one rank", "engine")[k], round(same, 3), round(cross, 3))
    ax.set_xticks(range(len(Ps)), Ps)
    ax.set_title(NAME[g])
axes[0].set_ylabel("MRR")
axes[1].set_xlabel("ranks $P$")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, columnspacing=1.2)
save(fig, "parts")
