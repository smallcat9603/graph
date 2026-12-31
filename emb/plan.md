# emb — plan

Edited in place: this file shows the current state, not its history.
Settled discussion goes to `measurement_log.md`; this file cites log entries by number.

## Current state

- **Main line:** Track A, partitioned temporal embedding; Track B only if it passes gate B0 (author's decision, log #8).
- **Done:** refactored copy of `dnp/kg` (log #1, #2); label-leakage diagnostic (log #3, #4); partition pilot (log #5, #6); first look at prior work (log #7); A0 simulator, reproduces the old numbers (log #9).
- **A1:** done; all three published ratios contain test leakage (log #12, #15). The tgbl-review loss is real in the simulator, not a batch artefact (log #17).
- **Split ids:** user and product ids are kept apart on tgbl-review. The engine-like arm there reaches 0.674 on random negatives at P=4 (80/20 split); all of the loss is on test edges that cross shards (log #18, #21).
- **Primary endpoint:** MRR on random negatives (author, log #32). Historical negatives do not measure quality on tgbl-review (`global` is below chance) and barely do on wikipedia; they stay as a second endpoint on reddit only (log #30).
- **A2:** done (log #30–#35). In the simulator, on random negatives, the engine-like arm misses 0.95 on every graph at the largest P: wikipedia 0.902, reddit 0.390, tgbl-review 0.529. Edges inside a shard keep their quality, edges across shards keep 11–53%.
- **Epochs**, chosen on the validation part by random-negative MRR: wikipedia 30, reddit 3, tgbl-review 3 (log #31).
- **Dropped pairs on tgbl-review:** the loss is not a lack of training. At P=1536, 12% of the pairs chosen at random and repeated to the same number of updates reach 1.007, while the engine-like arm gets worse with more training (0.529 → 0.436). The loss comes from locality: local negatives and losing exactly the cross-shard pairs (log #37, which corrects #33 and #35).
- **A3:** done (log #34). At fixed P, quality falls steadily as the cut gets worse; at an equal cross-shard share more shards do not hurt (they score slightly higher). Edges inside a shard keep 0.96–1.14 of the quality at every point. Across shards the embeddings are not comparable: a cross-shard positive beats a foreign negative half of the time, which is chance.
- **Local negatives on tgbl-review:** enough on their own to cause a loss at every P (0.561–0.639); A2 is complete (log #35).
- **A4:** done, negative (log #38, #39). None of 12 low-volume options recovers half of the gap. On the test part the chosen ones recover 0.16 (reddit), 0.16 (wikipedia) and 0.02 (tgbl-review). On reddit re-cutting once per epoch recovers 57% of the AUC gap; report both.
- **A6, small graphs:** done on the Mac with the real engine (log #40, #41). It scores as the simulator does at every P > 1 (within 0.011 MRR), but its own one-rank reference is weaker, so its ratios are higher: reddit 0.987 / 0.855 / 0.400 / 0.647 at P=4 / 16 / 32 / 64, wikipedia 1.041 / 1.019 / 0.978 at P=4 / 32 / 128. Loss on cross-shard edges and the order over P hold; a loss above 5% on wikipedia does not. Numbers in the paper come from the engine.
- **A6, tgbl-review:** the engine agrees with the simulator up to P=128: 0.718 / 0.634 / 0.571 at P=4 / 32 / 128 against 0.710 / 0.608 / 0.555 (log #42).
- **A7:** done, negative (log #44–#47). Aligning the shards through shared anchors, the published remedy, lowers MRR on both small graphs in every seed; not run on tgbl-review. Copying 5% of the nodes as anchors, without a map, recovers 0.48 on reddit and 0.36 on wikipedia but makes tgbl-review worse (−0.16 at P=128, −0.33 at P=1536). None reaches half.
- **Next:** the author decides on starting the arXiv v1 draft (December slot ends 2027-01-01 09:00 JST). The P=1536 engine run is put aside by the author. No experiment is running.
- **Found on the way:** the old large-batch update can produce artefacts, and local negatives fail on cross-shard test edges (log #14).
- **Open:** D1–D3; correction question for ADMA 2025 / Innovation Discovery 2026 (author, with the co-author); target venue; artifact folder.
- **Latest log entry:** #47.

## To do

### Decisions for the author

- **Primary endpoint** — **decided:** random-negative MRR on all graphs, historical negatives on reddit only, chance level reported with both (log #32). The paper must say that the endpoint was changed after seeing the A2 results.

- **HPCC 2026 "87–102%"** — **decided:** restated in the new paper only, no separate correction; required content in log #20. Replacement values, P=4, random-negative MRR ratio to `global` (log #12, #14, #15, #17):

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
- Same walks, pairs, initial vectors and evaluation negatives in every arm of a seed; compare paired by seed. METIS gives one partition per P for all seeds, so the seed spread leaves out partition variation (log #25).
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

**Track B, gate B0** (~1 h). Does side information help a random-walk embedding without leakage?
- Airport is unsuitable: topology alone reaches 0.966 (log #4). Use Cora (`../data/cora_papers.csv`: 2,708 papers, word attributes, subject as target), then one larger attributed graph.
- The mixed layer is built from attributes only, never from the target or anything that determines it.
- Arms: topology only; attributes only; both concatenated; mixed walk (RWEM); mixed walk with permuted attributes (must fall to topology or below).
- Rule: continue only if the mixed walk beats *concatenation* in at least 8 of 10 splits. If not, Track B stops, and automatic α/β tuning stops with it.
- FastRP and node2vec get the same attributes, or the comparison is not reported.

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

**Status: proposed outline, waiting for the author.** Nothing here is a settled claim. Assumed until decided: research paper in English, IEEE two-column, 8 pages with references. Venue criteria are not applied because no venue is set.

**Working title.** *Where Communication-Free Partitioned Training Loses Quality: Temporal Walk Embedding from 4 to 128 Shards*

**Question.** A temporal walk embedder can avoid all embedding traffic by training each shard alone. What does that cost in link-prediction quality as the graph is split further, which edges pay, and can a little communication buy it back?

**Argument in four steps.** The cost ranges from nothing to more than half, depending on the graph. All of it falls on test edges that cross shards. It follows how well the graph can be cut, not how small the shards are. No repair tested, cheap communication, alignment or copied hubs, brings half of it back on any graph.

**Contributions** (K-labels; C, D, A, B are taken)

| | Claim, with its bound | Backing | Strength | Reviewer will probe |
|---|---|---|---|---|
| **K1** | On the real MPI engine the ratio to a one-rank run falls to 0.40 and 0.65 on reddit (32 and 64 ranks) and 0.57 on tgbl-review (128 ranks), and stays at 0.98 on wikipedia (128 ranks) | #41, #42 | STRONG for these graphs, n=5/5/3 | three graphs; weak one-rank reference; nothing measured on the engine above 128 |
| **K2** | The loss sits on test edges that cross shards: same-shard edges keep at least all of their quality on the engine, cross-shard edges keep 10–54% | #31, #34, #41, #42 | STRONG, three graphs | whether this is just "different embedding spaces" (known, #43) |
| **K3** | In the simulator on two small graphs, at a fixed shard count, quality falls steadily as the cut gets worse, and more shards at an equal cut share do not lower it | #34 | BOUNDARY | random node moves are not real cuts; no third graph |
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
- The restatement of the HPCC range, with the points listed in log #20 (§4.4).
- That the primary endpoint was changed after seeing results (§3.4, log #32).
- Absolute scores next to every ratio (log #41).
- One METIS partition per P; the spread over seeds leaves out partition variation (§7).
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
5. Location of the paper folder.

## Results

One entry per artifact id (`fig:x` / `tab:x` / `§x`), each with a claim block (spec §4) and a reproduction block (spec §2).
No entries yet.

<!-- Entry template
### fig:x — <short name> (§N)

**Claim.** <claim, bound inside the sentence> · **Backing:** log #N · **Strength:** STRONG | BOUNDARY · **Reviewer will probe:** <...>

**Reproduction.**
- Environment: <link to runbook>
- Raw numbers: log #N
- Data-gen: `<exact command>`
- Generator: `<script>` — PARSES | HARDCODES → `<output path>`, wired at `fig:x`
-->
