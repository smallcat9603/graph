"""Is the MRR ratio of shard-only above one minus the cut share of the validation edges, for every METIS cut trained?   .venv/bin/python scripts/bound.py"""

from exhibits import engine, lines, ratio, simulator

sim, eng, rows = simulator(), engine(), []
valid = {(d["dataset"], d["P"]): d["cut_valid"] for d in lines("unseen/*.jsonl") if d["arm"] == "cuts"}
valid |= {(d["dataset"], d["P"]): d["cut_valid"] for d in lines("cuts/*.jsonl") if d["cut"] == 0}
for (g, P, arm), x in sim.items():
    if arm == "local_drop":
        rows.append((ratio(x, sim[g, P, "global"])[0] - 1 + valid[g, P], "simulator", g, P))
for (g, P), x in eng.items():
    if P > 1:
        rows.append((ratio(x, eng[g, 1])[0] - 1 + valid[g, P], "engine", g, P))
for d in lines("cuts/*.jsonl"):
    if "mrr" in d and d["cut"]:
        rows.append((d["mrr"] / sim[d["dataset"], d["P"], "global"][0]["mrr"] - 1 + d["cut_valid"], f"cut {d['cut']}", d["dataset"], d["P"]))
rows.sort()
print(len(rows), "runs; ratio minus (1 - validation cut share):", [(round(float(r[0]), 3), *r[1:]) for r in rows[:4]], "largest", round(float(rows[-1][0]), 3))
