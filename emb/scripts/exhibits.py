"""Shared by the fig_*.py and tab_*.py generators of the paper: run loading, colours, sizes. Draws nothing."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT, PAPER = ROOT / "out", ROOT / "arxiv" / "v1"
COL, FULL = 3.45, 7.1  # inches, IEEEtran column and text width
GRAPHS = ("wikipedia", "reddit", "tgbl_review")
NAME = {"wikipedia": "wikipedia", "reddit": "reddit", "tgbl_review": "tgbl-review"}
EPOCHS = {"wikipedia": 30, "reddit": 3, "tgbl_review": 3}
CHANCE = float(np.sum(1 / np.arange(1, 102)) / 101)  # expected MRR against 100 random negatives
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#666666"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.2,
                     "lines.markersize": 4, "pdf.fonttype": 42, "legend.frameon": False})


def lines(pattern):
    for f in sorted(OUT.glob(pattern)):
        yield from map(json.loads, f.read_text().splitlines())


def simulator():
    """{(dataset, P, arm): {seed: record}} of the shard sweep at the chosen epochs, test part."""
    runs = defaultdict(dict)
    for d in lines("a2*/*.jsonl"):
        if (d["epochs"] == EPOCHS.get(d["dataset"]) and d.get("move", 0) == 0 and d.get("test_from", 0.8) == 0.8 and d["train_frac"] == 0.7
                and d.get("accumulate_u") and d["batch"] == 256 and d.get("split_ids", False) == (d["dataset"] == "tgbl_review")):
            runs[d["dataset"], d["P"], d["arm"]][d["seed"]] = d
    return runs


def engine():
    """{(dataset, P): {seed: record}}; P=1 carries its scores split by each P's shards."""
    runs = defaultdict(dict)
    for pattern in ("a6/*_test.jsonl", "a6/*_ref.jsonl"):
        for d in lines(pattern):
            runs[d["dataset"], d["P"]][d["seed"]] = {**runs[d["dataset"], d["P"]].get(d["seed"], {}), **d}
    return runs


def ratio(x, ref, key="mrr", ref_key=None):
    """Mean and sample std over seeds of x / ref, paired by seed."""
    r = np.array([x[s][key] / ref[s][ref_key or key] for s in sorted(x)])
    return r.mean(), r.std(ddof=1)


def mean(x, key):
    return float(np.mean([d[key] for d in x.values()]))


def save(fig, name):
    fig.savefig(PAPER / "figs" / f"{name}.pdf")
    print("wrote", PAPER / "figs" / f"{name}.pdf")


def write_table(name, text):
    (PAPER / "tabs" / f"{name}.tex").write_text(text)
    print(text)
