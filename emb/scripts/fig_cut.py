"""fig:cut: simulator, METIS shards with nodes moved at random: ratio against the share of cut test edges (top) and against the share of
the unpartitioned MRR that came from these edges (bottom). PARSES out/a3."""

from exhibits import *

runs = defaultdict(dict)
for d in lines("a3/*.jsonl"):
    runs[d["dataset"], d["P"], d["move"], d["arm"]][d["seed"]] = d
fig, axes = plt.subplots(2, 2, figsize=(COL, 3.3), sharey=True, layout="constrained")
off = []
for col, g in enumerate(("wikipedia", "reddit")):
    curve = {}
    for P, color, marker in ((4, BLUE, "o"), (16, ORANGE, "s"), (64, GREEN, "^")):
        qs = sorted(q for d, p, q, a in runs if (d, p, a) == (g, P, "local_drop"))
        cut = np.array([mean(runs[g, P, q, "info"], "cross_test") for q in qs])
        carried = cut * [mean(runs[g, P, q, "global"], "mrr_cross") / mean(runs[g, P, q, "global"], "mrr") for q in qs]
        m, s = np.array([ratio(runs[g, P, q, "local_drop"], runs[g, P, q, "global"]) for q in qs]).T
        for ax, x in zip(axes[:, col], (cut, carried)):
            ax.errorbar(100 * x, m, s, color=color, marker=marker, ls="-", lw=0.9, label=f"$P={P}$", capsize=1.5)
        curve[P] = (carried, m)
        off += list(m - (1 - carried))
        print(g, P, [(q, round(100 * a), round(100 * b), round(c, 3)) for q, a, b, c in zip(qs, cut, carried, m)])
    for lo, hi in ((4, 16), (16, 64), (4, 64)):
        (a, b), (c, d) = curve[lo], curve[hi]
        xs = np.linspace(max(a[0], c[0]), min(a[-1], c[-1]), 201)
        e = np.interp(xs, c, d) - np.interp(xs, a, b)
        print(f"{g}: P={hi} minus P={lo} at equal carried share: {e.min():+.3f} to {e.max():+.3f}")
    axes[0, col].set_title(g)
    axes[0, col].set_xlabel("test edges cut (%)")
    axes[1, col].plot([0, 100], [1, 0], color=GREY, lw=0.6, ls=":")
    axes[1, col].set_xlabel("MRR from cut edges (%)")
print(f"ratio minus (1 - carried share), {len(off)} points: {min(off):+.3f} to {max(off):+.3f}")
for ax in axes.flat:
    ax.set(xlim=(0, 104), ylim=(0, 1.05))
fig.supylabel("MRR ratio to global", fontsize=8)
axes[0, 0].legend(loc="lower left")
save(fig, "cut")
