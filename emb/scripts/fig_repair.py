"""fig:repair: share of the MRR gap recovered on the validation part, every option. PARSES out/a4, out/a7."""

from exhibits import *

FAMILY = ("global negatives / pairs", "new partitions", "copies, home", "copies, mean", "alignment")


def family(arm):
    if arm[0] in "nr":
        return FAMILY[arm[0] == "r"]
    how, final = arm.split("/")[1:]
    return FAMILY[4] if how != "none" else FAMILY[2 + (final == "mean")]


fig, axes = plt.subplots(1, 2, figsize=(COL, 1.75), sharey=True, layout="constrained")
for ax, g in zip(axes, ("wikipedia", "reddit")):
    runs = defaultdict(dict)
    for d in [*lines(f"a7/{g}_valid_s*.jsonl"), *lines(f"a4/{g}_valid_s*.jsonl")]:
        runs[d["arm"]][d["seed"]] = d
    top, low = mean(runs["global"], "mrr"), mean(runs["local_drop"], "mrr")
    seen = [0] * 5
    for arm, x in sorted(runs.items()):
        if arm in ("info", "global", "local_drop"):
            continue
        assert len(x) == 5, arm
        k = FAMILY.index(family(arm))
        r = (mean(x, "mrr") - low) / (top - low)
        equal = arm[0] == "a" and arm.split("/")[0].endswith("s")
        ax.plot(r, k + 0.09 * (seen[k] % 5 - 2), marker="o" if equal or arm[0] != "a" else "D", ms=2.6, mfc=BLUE if equal or arm[0] != "a" else "white", mec=BLUE, alpha=0.8, ls="")
        seen[k] += 1
        print(g, FAMILY[k], arm, round(r, 2))
    ax.axvline(0, color=GREY, lw=0.6)
    ax.axvline(0.5, color=ORANGE, lw=0.8, ls="--")
    ax.set_title(g)
    ax.set_xlim(right=0.6)
    ax.set_xlabel("share of gap recovered")
axes[0].set_yticks(range(5), FAMILY)
axes[0].invert_yaxis()
save(fig, "repair")
