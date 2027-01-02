# emb — plan

Edited in place: this file shows the current state, not its history.
Settled discussion goes to `measurement_log.md`; this file cites log entries by number.

## Current state

- **Two lines** (author's decision, log #64, replaces the order in log #8):
  - **Line A, main:** Track A, partitioned temporal embedding. v1 is public; v2 comes first.
  - **Line B/C, separate paper:** node embedding in a graph database, continuing `dnp/kg`. Main question is Track C, keeping embeddings usable while the graph grows; Track B, attributes in the walk, is an optional extension behind gate B0. Nothing has been run.
- **Done:** refactored copy of `dnp/kg` (log #1, #2); label-leakage diagnostic (log #3, #4); partition pilot (log #5, #6); first look at prior work (log #7); A0 simulator, reproduces the old numbers (log #9).
- **A1:** done; all three published ratios contain test leakage (log #12, #15). The tgbl-review loss is real in the simulator, not a batch artefact (log #17).
- **Split ids:** user and product ids are kept apart on tgbl-review. The engine-like arm there reaches 0.674 on random negatives at P=4 (80/20 split); all of the loss is on test edges that cross shards (log #18, #21).
- **Primary endpoint:** MRR on random negatives (author, log #32). Historical negatives do not measure quality on tgbl-review (`global` is below chance) and barely do on wikipedia; they stay as a second endpoint on reddit only (log #30).
- **A2:** done (log #30–#35). In the simulator, on random negatives, the engine-like arm misses 0.95 on every graph at the largest P: wikipedia 0.902, reddit 0.390, tgbl-review 0.529. Edges inside a shard keep their quality, edges across shards keep 11–53%.
- **Epochs**, chosen on the validation part by random-negative MRR: wikipedia 30, reddit 3, tgbl-review 3 (log #31).
- **Dropped pairs on tgbl-review:** the loss is not a lack of training. At P=1536, 12% of the pairs chosen at random and repeated to the same number of updates reach 1.007, while the engine-like arm gets worse with more training (0.529 → 0.436). The loss comes from locality: local negatives and losing exactly the cross-shard pairs (log #37, which corrects #33 and #35). At P=4 more than a third of the loss is due to the common length of three epochs, which favours `global` (log #51).
- **A3:** done (log #34). At fixed P, quality falls steadily as the cut gets worse; at an equal share of the MRR carried by cut edges the shard count changes the ratio by at most 0.07 (log #57). Edges inside a shard keep 0.96–1.14 of the quality at every point. Across shards the embeddings are not comparable: a cross-shard positive beats a foreign negative half of the time, which is chance.
- **Local negatives on tgbl-review:** enough on their own to cause a loss at every P (0.561–0.639); A2 is complete (log #35).
- **A4:** done, negative (log #38, #39). None of 12 low-volume options recovers half of the gap. On the test part the chosen ones recover 0.16 (reddit), 0.16 (wikipedia) and 0.02 (tgbl-review). On reddit re-cutting once per epoch recovers 57% of the AUC gap; report both.
- **A6, small graphs:** done on the Mac with the real engine (log #40, #41). It scores as the simulator does at every P > 1 (within 0.011 MRR), but its own one-rank reference is weaker, so its ratios are higher: reddit 0.987 / 0.855 / 0.400 / 0.647 at P=4 / 16 / 32 / 64, wikipedia 1.041 / 1.019 / 0.978 at P=4 / 32 / 128. Loss on cross-shard edges and the order over P hold; a loss above 5% on wikipedia does not. Numbers in the paper come from the engine.
- **A6, tgbl-review:** the engine agrees with the simulator up to P=128: 0.718 / 0.634 / 0.571 at P=4 / 32 / 128 against 0.710 / 0.608 / 0.555 (log #42).
- **A7:** done, negative (log #44–#47). Aligning the shards through shared anchors, the published remedy, lowers MRR on both small graphs in every seed; not run on tgbl-review. Copying 5% of the nodes as anchors, without a map, recovers 0.48 on reddit and 0.36 on wikipedia but makes tgbl-review worse (−0.16 at P=128, −0.33 at P=1536). None reaches half.
- **Paper:** arXiv v1 is **public**: [arXiv:2612.50335](https://arxiv.org/abs/2612.50335) (cs.DC), submitted by the author on 2026-12-31 (log #62, #63), from `arxiv/v1/` (`main.tex`, 10 pages, sole author; log #48, #50, #51; citations and numbers checked and revised after a simulated review, log #55–#57). No [CONFIRM] item is left: by the author's decision of 2026-12-31 there is no code-availability statement and no AI-use statement, and the JSPS grant stays. **Next:** keep `arxiv/v1/` as submitted and start v2 in `arxiv/v2/` (list in *For v2*). The P=1536 engine run is put aside by the author. No experiment is running.
- **METIS cuts:** done, simulated (log #49, #50). Ten cuts per P: on reddit the spread over cuts is 4–15 times the one over seeds (P=128: 0.297–0.585), quality follows the cut share where the cuts differ enough (rank correlation −1.00 at P=128, −0.68 at P=32), and the dip at P=32 holds for all ten cuts. Validation edges give the test cut share to within 8 points, training edges are off by up to 32.
- **Found on the way:** the old large-batch update can produce artefacts, and local negatives fail on cross-shard test edges (log #14).
- **Open:** two numbers of the Track C pilot rule (see *Line B/C*); D1–D3; correction question for ADMA 2025 / Innovation Discovery 2026 (author, with the co-author); target venue.
- **Latest log entry:** #64.

## To do

### Decisions for the author

- **Primary endpoint** — **decided:** random-negative MRR on all graphs, historical negatives on reddit only, chance level reported with both (log #32). The paper must say that the endpoint was changed after seeing the A2 results.

- **HPCC 2026 "87–102%"** — **decided** (2026-12-31, log #59, replaces log #20): the new paper does not mention this result, so it is not corrected anywhere for now. Replacement values, P=4, random-negative MRR ratio to `global` (log #12, #14, #15, #17):

  | Dataset | Published | No leakage, published training | No leakage, corrected training | Same, cross-shard pairs dropped (as the engine does) |
  |---|---|---|---|---|
  | wikipedia | 102% | 100.3% | 101.5% | 98.9% |
  | reddit | 97% | 95.3% | 97.3% | 95.4% |
  | tgbl-review | 87% | 51.0% | 49.2% | 79.3% |

  The range is stated in the abstract, contributions, negatives section, quality section with its table, limitations and conclusion. The paper's "item side" explanation for tgbl-review does not stand either (log #9). The table uses the published merged ids; with separate ids the engine-like tgbl-review value is lower still (67.4% at the corrected setting, log #21).
- **HPCC 2026 temporal vs static table** — on wikipedia and reddit most historical-negative lists contain the answer; tgbl-review is unaffected (log #9, #11). Re-evaluate wikipedia and reddit before the new paper reuses or cites it; not in the plan yet.
- **D1 — fixed `v0` for eigsh** and **D2 — symmetrize R** (log #2 and its correction in #4). Needed only for Track B. Recommended: both.
- **D3 — verify the cached read-back in `dnp/kg` tuning** (log #2, finding A). Run it only if the APCC 2025 tuning claim is reused. Needs Neo4j and APOC Extended.

### Experiment plan

This replaces the sweep in `../dnp/mpi/rw-temporal/next_paper_plan.md`, whose "no code changes needed" does not hold (log #5, #6).

**Question (Track A).** In temporal random-walk embedding without embedding communication, what decides the quality loss as the graph is split further: shard size, partition quality, or dropped pairs? Can a small amount of communication recover it?

**Rules for every run**
- Partition, walks, vocabulary and tuning see training edges only. Split by time 70/10/20: train / validation / test. Test is read once per configuration.
- Same walks, pairs, initial vectors and evaluation negatives in every arm of a seed; compare paired by seed. METIS gives one partition per P for all seeds, so the seed spread leaves out partition variation (log #25); measured separately in log #50.
- Report MRR *and* AUC with their chance level. Primary endpoint: MRR on random negatives; historical negatives on reddit only (log #32).
- 5 seeds on wikipedia and reddit, 3 on tgbl-review; mean ± std with n, and the paired test in the log.
- x-axis: nodes per shard and measured cross-pair rate, not P alone.
- "Acceptable" means a ratio to `global` of at least 0.95 (fixed by the author, log #8).
- tgbl-review: `--split-ids`; the merged ids are reported only as the published setup (log #18).
- Training: `--accumulate-u --batch 256`; epoch count per dataset from the validation part (log #31); report absolute scores next to every ratio, because an overtrained `global` inflates it; the old update at batch 4,096 is kept only to reproduce published numbers (log #14).
- Report test edges within a shard and across shards separately; the average hides the difference (log #14).
- Historical negatives: up to 100 distinct training destinations of the source, never the answer (log #9).

| Id | Experiment | Arms / sweep | Rule fixed in advance | Cost |
|---|---|---|---|---|
| **A0** | One simulator, `embkg/partition_lp.py` | — | **Done:** equals the old `global` numbers (log #9) | — |
| **A1** | Re-measure the HPCC quality table at P=4 without leakage | global, local (all-edge), local (train-edge), local+drop; 3 datasets | If all-edge > train-edge on a dataset, its published ratio is replaced | ~3 h, mostly tgbl-review |
| **A2** | Fragmentation sweep | global, local, local+drop, random-drop control; P = 4…128 (small graphs), 32 / 128 / 512 / 1536 (tgbl-review) | Holds if local+drop ≥ 0.95 at the largest P on all datasets; otherwise report the nodes-per-shard where it first falls below | ~10 h |
| **A3** | What decides the loss | At P = 4, 16, 64, move a share q of nodes to random shards; reddit and wikipedia | **Done:** cut quality decides, small shards do not add loss (log #34) | — |
| **A4** | Cheap recovery | 12 options: global-negative share, share of cross-shard pairs kept, re-cutting | **Done:** none recovers half of the gap at under 10% volume (log #39) | — |
| **A5** | Convergence control | 3, 10, 30 epochs for global and local+drop | If the ratio at convergence differs from 3 epochs by more than the seed spread, A2 is reported at convergence | ~2 h |
| **A6** | Real-engine anchor | reddit, wikipedia and tgbl-review up to P=128 on the Mac; tgbl-review P=1536 on Wisteria | Rule in log #40 and #41. **Done up to P=128** (log #41, #42) | author's job only for P=1536 |

Order: A0 → A1 → A5 on wikipedia → A2 → A3 → A4 → A6. **Stop point after A1/A5:** if tgbl-review also shows no loss once the protocol is clean, the paper becomes A3 (why it works), and A4 is dropped.
Costs are estimated from log timings (one arm: 14 s wikipedia, about 30 s reddit, about 11 min tgbl-review) and are compute time on this Mac, run one job at a time.

### Line B/C: node embedding in a graph database

Own paper, own folder (not created yet); not part of v2, which mentions it in one outlook sentence at most. Order: v2 item 1, then pilot C0. C0 uses graph structure only and does not wait for B0.

**Track C, pilot C0.** When new edges keep arriving, how cheaply can the embeddings be kept usable?
- Motive, a guess so far: v1 found that vectors trained apart, in different shards, are not comparable. Vectors trained at different *times* may have the same problem.
- Data: wikipedia and reddit, in time order; no Neo4j. Train on the first 40% of the edges, then add 10% three times; after each step evaluate on the next 10%. The last 20% stay the test part, read once.
- Arms: no update; continue training from the old vectors on walks that end in new edges; full retraining (reference).
- Report: random-negative MRR ratio to full retraining, paired by seed (5 seeds); trained pairs per update; edges between an old and a new or updated node apart from the rest.
- Rule (**proposed, author to confirm before the run**): stop if *no update* reaches 0.95 at every step on both graphs, since there is then no problem to solve. Stop too if *continued training* reaches 0.95 at every step on both graphs with at most 25% of the pairs of full retraining. Otherwise go on.
- The final rule goes into the log before the run.
- If it goes on: a proper literature check first (one quick search, log #64, is no proof of novelty), then Neo4j with write-back, vector index and query latency, and Streamlit as the demonstration.

**Track B, gate B0** (~1 h), optional extension of Track C. Does side information help a random-walk embedding without leakage?
- Airport is unsuitable: topology alone reaches 0.966 (log #4). Use Cora (`../data/cora_papers.csv`: 2,708 papers, word attributes, subject as target), then one larger attributed graph.
- The mixed layer is built from attributes only, never from the target or anything that determines it.
- Arms: topology only; attributes only; both concatenated; mixed walk (RWEM); mixed walk with permuted attributes (must fall to topology or below).
- Rule: continue only if the mixed walk beats *concatenation* in at least 8 of 10 splits. If not, Track B stops, and automatic α/β tuning stops with it; Track C goes on without attributes.
- FastRP and node2vec get the same attributes, or the comparison is not reported.

### For v2 (asked for by the simulated review, log #57)

1. The test of both causes (`local negatives` against `cross-shard pairs dropped`) with five seeds, on the test part, on wikipedia too, and at a second P on reddit.
2. Negatives from the shard of the second node, the rule of PyTorch-BigGraph, as a further arm.
3. The two chosen repairs from several cuts, and combined with the best cut; copies on tgbl-review at an equal number of trained pairs.
4. Why the one-rank engine is weaker: simulator with uniform negatives, with a constant rate; more walks for the engine.
5. Walks per node of the engine at 128 ranks on tgbl-review; `random-drop` between 12% and 16% of the pairs (jump from 0.81 to 0.37).
6. Cut share, then training, with the walk-weighted partitioner of the HPCC paper.
7. A mixed list of historical and random negatives of fixed length, as in TGB.
8. One larger graph; time of METIS and of training next to quality on the same graph.
9. Alignment at 4 or 8 large shards; loss per source node; a control with static walks.

### Dropped or deferred

- Node classification on airport with continent or country layers: leakage (log #4).
- Automatic or node-adaptive α/β, heterogeneous layers, R-GCN/HGT baselines: only after B0 passes.
- Importance-weighted local negatives: worse than plain local in the earlier probe (one seed); not rerun.

### Other work

- Target venue, page limit and deadline — **author to decide.** Tie the A2 scope to it.
- Full literature check for Track A before any novelty claim (first passes in log #7, #43).
- Viewer: the experiments do not need Neo4j. Add a results page that reads `out/*.jsonl` once A1 exists.
- APOC Extended is missing from the local DBMS (log #1); needed for URL loading, Online mode and the CYPHER datasets.
- Environment runbook (spec §6): A0–A5 on the Mac (algorithm behaviour, simulated shards), A6 on the Mac with the real engine up to 128 ranks, on Wisteria above that and for timing.

### Artifact structure and page budget

**Status: public as arXiv:2612.50335v1 (log #48, #62, #63).** The table of sections below is the outline as planned; the draft in `arxiv/v1/main.tex` is the current structure. Layout follows the author's earlier preprint (IEEEtran conference). `fig:volume` became `fig:repair` and `tab:repair`; `tab:abs` was added. No conference venue is set yet.

**Title** (author, 2026-12-31, log #54). *The Quality Cost of Training Temporal Node Embeddings Without Cross-Shard Communication*

**Question.** A temporal walk embedder can avoid all embedding traffic by training each shard alone. What does that cost in link-prediction quality as the graph is split further, which edges pay, and can a little communication buy it back?

**Argument in four steps.** The cost ranges from nothing to more than half, depending on the graph. All of it falls on test edges that cross shards. It follows how well the graph can be cut, not how small the shards are. No repair tested, cheap communication, alignment or copied hubs, brings half of it back on any graph.

**Contributions** (K-labels; C, D, A, B are taken)

| | Claim, with its bound | Backing | Strength | Reviewer will probe |
|---|---|---|---|---|
| **K1** | On the real MPI engine the ratio to a one-rank run falls to 0.40 and 0.65 on reddit (32 and 64 ranks) and 0.57 on tgbl-review (128 ranks), and stays at 0.98 on wikipedia (128 ranks) | #41, #42 | STRONG for these graphs, n=5/5/3 | three graphs; weak one-rank reference; nothing measured on the engine above 128 |
| **K2** | The loss sits on test edges that cross shards: same-shard edges keep at least all of their quality on the engine, cross-shard edges keep 10–54% | #31, #34, #41, #42 | STRONG, three graphs | whether this is just "different embedding spaces" (known, #43) |
| **K3** | In the simulator on two small graphs, at a fixed shard count, quality falls steadily as the cut gets worse, and more shards at an equal cut share do not lower it | #34, #50 | BOUNDARY | METIS cuts confirm it at P=64 and 128 on reddit, not clearly at 32; no third graph |
| **K4** | On tgbl-review the loss is not a lack of training: 12% of the pairs at matched updates reach 1.01 with global negatives, while shard-only training drops from 0.53 to 0.44 | #37 | BOUNDARY, one graph, simulator, n=3 | baseline not monotone in training (#33) |
| **K5** | No repair tested recovers half of the MRR gap on any of three graphs in the simulator. Twelve options under 10% of the full volume recover 2–16% on the test part. Aligning shards through shared anchors lowers MRR on the two small graphs. Copying 5% of the nodes into the shards recovers 48% on reddit and 36% on wikipedia, and lowers MRR on tgbl-review | #38, #39, #47 | BOUNDARY | alignment not run on tgbl-review and is our own implementation; on reddit AUC recovers 55–59% where MRR does not |
| **K6** | Three evaluation choices hide or distort the loss: a partitioner that saw test edges, historical negatives scored below chance on tgbl-review, and a ratio without its absolute reference | #12, #15, #17, #30, #41 | STRONG for the first two | our own earlier paper made the first one; say so plainly |

**Sections**

| § | Title | Pages | Content | Exhibits | Backing |
|---|---|---|---|---|---|
| — | Abstract | 0.2 | Question, K1, K2, K3, K5, what it means for system designers | | |
| 1 | Introduction | 1.0 | Embedding traffic limits scaling, so engines drop it (HPCC: two-stage exchange up to 2.5× slower at 32 nodes). The price was measured at 4 shards only, and that measurement had a leak. Question, answer, contributions with bounds | `fig:loss` (TikZ): one cut edge, the pair that is dropped, the negatives never seen | HPCC, #15 |
| 2 | Background and related work | 1.0 | Walks and skip-gram with negatives; distributed embedding systems; local negatives and partitioning in KGE and GNNs; alignment of parts trained apart; temporal GNN systems; evaluation with negatives. Ends with what is known and what is open | | #7, #43 |
| 3 | What is measured, and how | 1.3 | 3.1 Engine and simulator, their five differences. 3.2 Arms: `global`, engine-like, local negatives only, random drop. 3.3 Protocol: split by time 70/10/20, partition from training edges only, choices on validation. 3.4 Endpoint, chance level, and that it was **changed after A2 was seen**. 3.5 Same-shard and cross-shard edges | `tab:data`: graphs, chance levels, repeated test edges | #24, #30, #32, #40 |
| 4 | Quality against the number of shards | 1.3 | 4.1 Engine and simulator curves; reddit's drop at P=32. 4.2 Which edges pay. 4.3 Simulator to P=1536 on tgbl-review, labelled simulated. 4.4 Replacement of the HPCC range | `fig:sweep`, `fig:edges`, `tab:restate` | #31, #41, #42, #20 |
| 5 | What decides the loss | 1.3 | 5.1 Cut quality against shard size. 5.2 Local negatives, dropped pairs, amount of training. 5.3 Mechanism: a cross-shard positive beats a foreign negative half of the time | `fig:cut`, `tab:cause` | #34, #35, #37 |
| 6 | Can the loss be bought back? | 0.9 | Options and volume measure; validation picks, test confirms; alignment through anchors; copied anchors help small graphs and hurt the large one; MRR and AUC disagree on reddit; contrast with repartitioning in KGE | `fig:volume` | #36, #38, #39, #44–#47 |
| 7 | Discussion | 0.7 | When communication-free training is safe: check the cut share of the edges you must predict before choosing P. Evaluation advice (K6). Limitations | | #30, #41 |
| 8 | Conclusion | 0.2 | | | |
| — | Statements and references | 0.7 | Data and code availability, funding, conflicts, AI use, ethics if the venue asks; 25–30 references | | |

Total 8.6 pages, over by more than half a page. First candidates to shorten, least valuable first: §4.3, `tab:cause` into text, §3.1.

**Must appear in the text**
- That the primary endpoint was changed after seeing results (§3.4, log #32).
- Absolute scores next to every ratio (log #41).
- One METIS partition per P in the main runs; the spread over cuts is measured in simulation only (§5.1, §7, log #50).
- "Simulated" on every simulator series.

**Undone but expected** (ordered by value)
1. **Alignment on tgbl-review** (rest of G1; the baseline itself is done, log #47).
2. **TRP partitions** (G2): HPCC's partitioner cuts fewer walk steps. K3 predicts better quality; not measured. Links the two papers.
3. **Full literature check** (G3) before any "we are not aware of" sentence; must cover replication of high-degree nodes (vertex cuts).
4. **Engine at P=1536** (G4): put aside by the author on 2026-12-31. Until then §4.3 is simulator only.
5. **Why the engine's one-rank reference is weaker** (G5): one run per listed difference (log #41).

**Decisions for the author**
1. G1: decided, done (log #47).
2. Venue, page limit, deadline.
3. Title and lead: the loss and its cause (as above, recommended), or the evaluation pitfalls (K6) as the lead.
4. HPCC's "quality holds at cluster scale" rests on historical negatives on tgbl-review: measure the chance level of that version first (recommended, short), then decide whether to restate it too (log #43).
5. Location of the paper folder: decided, `arxiv/v1` (log #48).

## Results

One entry per artifact id, each with a claim block (spec §4) and a reproduction block (spec §2).
Figure and table generators share `scripts/exhibits.py`; run all of them after any new result, then rebuild (`pdflatex`, `bibtex`, `pdflatex` twice in `arxiv/v1`, intermediates deleted first).

### fig:loss — what shard-only training leaves out (§1)

**Claim.** None; a drawing of the method. TikZ inside `main.tex`.

### fig:sweep — ratio over the number of shards (§4.1)

**Claim.** On the engine the ratio is 0.978 on wikipedia (128 ranks), 0.647 on reddit (64) and 0.571 on tgbl-review (128) · **Backing:** log #31, #41, #42 · **Strength:** STRONG for these graphs · **Reviewer will probe:** three graphs; weak one-rank reference; one METIS cut per P here, spread over cuts in `fig:cuts`

**Reproduction.** Raw numbers: log #31, #41, #42. Data-gen: commands in log #29–#31 (`embkg/partition_lp.py`, `out/a2`, `out/a2b`, `out/a2c`) and `scripts/a6_engine.py` (log #40–#42, `out/a6`). Generator: `.venv/bin/python scripts/fig_sweep.py` — PARSES → `arxiv/v1/figs/sweep.pdf`, wired at `fig:sweep`.

### tab:abs — absolute scores next to every ratio (§4.1)

**Claim.** Engine and simulator agree within 0.011 MRR at every P > 1 measured on both · **Backing:** log #31, #41, #42 · **Strength:** STRONG · **Reviewer will probe:** why the engine is weaker at one rank (not tested)

**Reproduction.** Raw numbers: log #31, #41, #42. Data-gen: commands in log #29–#31 (`embkg/partition_lp.py`, `out/a2`, `out/a2b`, `out/a2c`) and `scripts/a6_engine.py` (log #40–#42, `out/a6`). Generator: `.venv/bin/python scripts/tab_all.py` — PARSES → `arxiv/v1/tabs/abs.tex`, wired at `tab:abs`.

### fig:edges — same-shard and cross-shard edges (§4.3)

**Claim.** On the engine, same-shard edges keep all of their MRR and cross-shard edges 10–54% · **Backing:** log #41, #42 · **Strength:** STRONG, three graphs · **Reviewer will probe:** known effect of separate vector spaces; the paper says so

**Reproduction.** Raw numbers: log #41, #42. Data-gen: `scripts/a6_engine.py`, `*_ref.jsonl` in `out/a6`. Generator: `.venv/bin/python scripts/fig_edges.py` — PARSES → `arxiv/v1/figs/edges.pdf`, wired at `fig:edges`.

### tab:data — graphs and settings (§3.2)

**Claim.** Repeated test edges: 61.2 / 84.3 / 0.1% · **Backing:** log #30, #31, #41 · **Strength:** STRONG · **Reviewer will probe:** —

**Reproduction.** Raw numbers: log #30, #31, #41. Data-gen: none, loads the graphs. Generator: `.venv/bin/python scripts/tab_all.py` — PARSES → `arxiv/v1/tabs/data.tex`, wired at `tab:data`.

### fig:cut — cut quality at a fixed number of shards (§5.2)

**Claim.** Simulated, two smaller graphs, P = 4, 16, 64: the ratio falls with every worse cut; at an equal share of the MRR carried by cut edges the shard count changes it by at most 0.07 (one exception at P=8 on reddit named in the text) · **Backing:** log #34, #57 · **Strength:** BOUNDARY · **Reviewer will probe:** random moves are not real cuts; no third graph

**Reproduction.** Raw numbers: log #34. Data-gen: `--move`, `out/a3` (log #32). Generator: `.venv/bin/python scripts/fig_cut.py` — PARSES → `arxiv/v1/figs/cut.pdf`, wired at `fig:cut`.

### tab:cause — amount of training against locality (§5.4)

**Claim.** Simulated, tgbl-review: at equal updates 12% random pairs reach 1.007, shard-only falls to 0.436 at P=1536 · **Backing:** log #33, #35, #37 · **Strength:** BOUNDARY, one graph, n=3 · **Reviewer will probe:** baseline not monotone in training

**Reproduction.** Raw numbers: log #33, #35, #37. Data-gen: `out/a2c`, `out/a2d`. Generator: `.venv/bin/python scripts/tab_all.py` — PARSES → `arxiv/v1/tabs/cause.tex`, wired at `tab:cause`.

### fig:repair — all repairs on the validation part (§6.2)

**Claim.** Simulated, reddit P=64 and wikipedia P=128: none of the 48 options recovers half of the MRR gap · **Backing:** log #38, #45, #47 · **Strength:** BOUNDARY · **Reviewer will probe:** own alignment code; not run on tgbl-review

**Reproduction.** Raw numbers: log #38, #45, #47. Data-gen: `--recover`, `out/a4`, `out/a7`. Generator: `.venv/bin/python scripts/fig_repair.py` — PARSES → `arxiv/v1/figs/repair.pdf`, wired at `fig:repair`.

### tab:repair — chosen repairs on the test part (§6.2)

**Claim.** Simulated: cheap options recover 0.02–0.16; copying 5% of the nodes recovers 0.48 on reddit and 0.36 on wikipedia and lowers MRR on tgbl-review · **Backing:** log #39, #47 · **Strength:** BOUNDARY · **Reviewer will probe:** AUC on reddit recovers more than half; reported in the text

**Reproduction.** Raw numbers: log #39, #47. Data-gen: `--recover`, `out/a4`, `out/a7` (tgbl-review copies in float32, log #46). Generator: `.venv/bin/python scripts/tab_all.py` — PARSES → `arxiv/v1/tabs/repair.tex`, wired at `tab:repair`.

### fig:protocol, fig:anchors — drawings of the protocol (§3.2) and of copied anchors (§6.1)

**Claim.** None; TikZ inside `main.tex`.

### fig:length — MRR over training length (§4.2)

**Claim.** Simulated, validation part: longer training does not close the gap; at each rule's own best length the ratio is 0.90 (wikipedia, P=128), 0.41 (reddit, P=128), 0.82 (tgbl-review, P=4) · **Backing:** log #31 · **Strength:** BOUNDARY, n=3 · **Reviewer will probe:** tgbl-review only at P=4

**Reproduction.** Raw numbers: log #31. Data-gen: `out/epochs` (log #31). Generator: `.venv/bin/python scripts/fig_length.py` — PARSES → `arxiv/v1/figs/length.pdf`, wired at `fig:length`.

### fig:parts — MRR split into the parts from same-shard and cross-shard edges (§4.3)

**Claim.** On the engine, the cut edges carry 0.067 of 0.536 on wikipedia (128 ranks) and 0.466 of 0.649 on reddit (32 ranks) before partitioning · **Backing:** log #41, #42 · **Strength:** STRONG, three graphs · **Reviewer will probe:** an exact split, no new measurement

**Reproduction.** Raw numbers: log #41, #42. Data-gen: `scripts/a6_engine.py`, `*_ref.jsonl` in `out/a6`. Generator: `.venv/bin/python scripts/fig_parts.py` — PARSES → `arxiv/v1/figs/parts.pdf`, wired at `fig:parts`.

### tab:wins — single comparisons by shard of the destination and of the negative (§4.3)

**Claim.** A cross-shard destination beats a foreign negative in half of the cases on every graph, and loses to the own shard · **Backing:** log #34, #41, #42 · **Strength:** STRONG, three graphs · **Reviewer will probe:** known effect of separate vector spaces

**Reproduction.** Raw numbers: log #34, #41, #42. Data-gen: `out/a2*`, `out/a6`. Generator: `.venv/bin/python scripts/tab_all.py` — PARSES → `arxiv/v1/tabs/wins.tex`, wired at `tab:wins`.

### fig:cuts — ten METIS cuts per shard count; cut share known in advance (§5.1)

**Claim.** Simulated, reddit: the ratio follows the cut share, and the choice of the cut outweighs the seed; validation edges estimate the test cut share to within 8 points, training edges only to within 32 · **Backing:** log #50 · **Strength:** BOUNDARY, one seed · **Reviewer will probe:** not clear at P=32 and on wikipedia, where cuts are alike; engine not run on several cuts

**Reproduction.** Raw numbers: log #50. Data-gen: `../dnp/mpi/rw-temporal/.venv_part/bin/python scripts/cuts.py <dataset> --parts … [--no-train]` (log #49), `out/cuts`. Generator: `.venv/bin/python scripts/fig_cuts.py` — PARSES → `arxiv/v1/figs/cuts.pdf`, wired at `fig:cuts`.

### fig:arms — one change at a time (§5.3)

**Claim.** Simulated, two smaller graphs: local negatives alone cause nearly the whole loss, random dropping of as many pairs costs at most 0.10 · **Backing:** log #31 · **Strength:** BOUNDARY · **Reviewer will probe:** the 2×2 on reddit in the text is one seed on validation (log #38)

**Reproduction.** Raw numbers: log #31. Data-gen: `out/a2*` (log #29–#31). Generator: `.venv/bin/python scripts/fig_arms.py` — PARSES → `arxiv/v1/figs/arms.pdf`, wired at `fig:arms`.

### tab:hist — random against historical negatives (§7.2)

**Claim.** Simulated: with historical negatives the ratio on reddit is closer to one (0.87 against 0.61 at P=64), and on tgbl-review `global` is below chance · **Backing:** log #30, #57 · **Strength:** STRONG for these graphs · **Reviewer will probe:** no mixed list of fixed length

**Reproduction.** Raw numbers: log #30. Data-gen: `out/a2*`; chance levels from `scripts/chance_level.py`, HARDCODED in the generator. Generator: `.venv/bin/python scripts/tab_all.py` — PARSES → `arxiv/v1/tabs/hist.tex`, wired at `tab:hist`. The split by unseen nodes (§4.3, §7.1): `scripts/unseen.py`, `scripts/unseen_summary.py`; the lower bound (§7.1): `scripts/bound.py`.

### fig:trade — every repair as same-shard against cross-shard MRR (§6.2)

**Claim.** Simulated, validation part: most repairs raise cross-shard MRR at the price of same-shard MRR · **Backing:** log #38, #47 · **Strength:** BOUNDARY · **Reviewer will probe:** own alignment code

**Reproduction.** Raw numbers: log #38, #47. Data-gen: `--recover`, `out/a4`, `out/a7`. Generator: `.venv/bin/python scripts/fig_trade.py` — PARSES → `arxiv/v1/figs/trade.pdf`, wired at `fig:trade`.

<!-- Entry template
### fig:x — <short name> (§N)

**Claim.** <claim, bound inside the sentence> · **Backing:** log #N · **Strength:** STRONG | BOUNDARY · **Reviewer will probe:** <...>

**Reproduction.**
- Environment: <link to runbook>
- Raw numbers: log #N
- Data-gen: `<exact command>`
- Generator: `<script>` — PARSES | HARDCODES → `<output path>`, wired at `fig:x`
-->
