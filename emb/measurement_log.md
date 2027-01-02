# emb — measurement log

Append only: never edit an entry after it is written.
The one exception: when a result later feeds an exhibit, add a one-line pointer to the exhibit's id at the end of its entry.
Number entries consecutively (#1, #2, …).
Each entry records the date, the exact command, script and environment, the raw numbers, the finding, the boundary, and any exclusion with its reason and timestamp (spec §1, §8).
For a decision experiment, write the interpretation rule in an entry before the data exists.

## #1 — 2026-10-19 — Project origin and refactor of dnp/kg

**Positioning (author, 2026-10-19).** This project continues `graph/dnp/kg`, mainly by extending its node-embedding work.
Ideas may also be combined with `graph/dnp/mpi/rw-temporal` (HPCC 2026).
The Streamlit + Neo4j app stays the viewer for code progress and outputs.
`dnp/kg` itself must not be modified.

**Prior publications built on dnp/kg** (sources under `$DB` = the author's Dropbox `胡曜/`):
- ADMA 2025, "RWEM: An In-memory Random Walk Based Node Embedding Framework on Multiplex User-Item Graphs" — `$DB/2026/Innovation_Discovery/adma2024/main.tex`.
  Uses `pages/50_RW_Emb.py` → `flow.node_emb` / `M_attr` on OpenFlights airport (3,158 nodes, 18,606 edges; continent and country labels; 20%-edge-removed variant). Baselines FastRP and node2vec via GDS.
- APCC 2025, "A Parallelized GDB-Driven Framework for Scalable Knowledge Reasoning" — `$DB/2025/apcc2025(accept)/main.tex`.
  Uses graph construction (four load modes), node similarity, FastRP/node2vec/RWEM and Optuna tuning (`objective_n2v` on the newfood graph).
- Innovation Discovery 2026, "From Topology to Cognition: …" — `$DB/2026/Innovation_Discovery/ID20260046_compressed_hu.pdf`.
  Combines ICICN 2023, ADMA and APCC. Its Sec. 5 lists as limitations: hand-tuned α/β; the layer reduction assumes one shared node set and memoryless linear mixing; no comparison with R-GCN/HGT, Laplacian eigenmaps, GraRep/HOPE, MNE/PMNE/DANE, DyRep/TGAT/TGN.

**Paper ↔ code mismatches noticed while reading** (not yet raised in any paper):
- ADMA describes mixing adjacency matrices and then row-normalizing; `M_attr` mixes transition matrices that are already row-normalized per layer.
- In code `beta` splits the label share between label 1 and label 2; the paper's β values (0.5/0.25/0.05) correspond to (1−α)·β, and the saved files use beta 1.0/0.5/0.1.

**Refactor decisions (author, 2026-10-19).**
- Carry over all app features: RW and GDS embedding, graph construction and node similarity, Chart page, Bot page. Old versions `neo4j_v0`–`v5`, notebooks and `streamlit/` demos are not carried over.
- Data stays where it is, read only: `graph/dnp/kg/data`, `graph/data`, `graph/cypher` (Neo4j reads them from GitHub raw URLs). New outputs go to `emb/out/` (git-ignored).
- New environment `emb/.venv`: Homebrew Python 3.13.14; versions pinned in `requirements.txt` (streamlit 1.66.0, graphdatascience 2.2, numpy 2.5.4, scipy 1.18.1, igraph 1.0.0, networkx 3.7, optuna 5.0.0, spacy 3.8.16, langchain-neo4j 0.11.0).
- Local Neo4j DBMS (Desktop 2.1.3, server 2026.02.2) has GDS 2.27.0 and APOC core 2026.02.2 only. APOC Extended (`apoc.load.html`, `apoc.nlp.gcp.*`, `apoc.cypher.runFile`) is absent, so URL loading, the Online mode and the CYPHER datasets will fail until it is installed.

**Structure.** `embkg/` library without Streamlit; `app/` Streamlit pages over it; `scripts/rwemb.py` headless runs; `tests/` regression. See `README.md`.

**Behaviour changes against dnp/kg** (everything else ported unchanged):
- Embeddings are read back from Neo4j uncached (see #2, finding A).
- The RW page's cache is keyed by the edge-file name as well, since the graph object is not hashed.
- Optuna plots are drawn in the page (`st.plotly_chart`) instead of `fig.show()`, which opened a separate browser tab.
- The Bot page calls `GraphCypherQAChain` directly (LangChain 1.x has no `initialize_agent`); the 5-turn chat memory is gone.
- `evaluate.svm_accuracy` takes an optional `seed`; the app keeps the original unseeded splits.
- Saved RW embeddings go to `emb/out/emb/` instead of `dnp/kg/emb/`.

## #2 — 2026-10-19 — Regression check of the refactor, and two reproducibility findings

**Environment.** MacBook (darwin), `emb/.venv` as in #1. No Neo4j running, so only the database-free path was run.

**Regression.** `.venv/bin/python -m pytest -q` → 9 passed (68.5 s).
- Transition matrix (igraph and networkx), `M_attr` at (α,β) = (0.5,0.5), (0.5,0.1), (0.8,1.0), autocovariance and PMI at τ=3: bit-identical to `dnp/kg/pages/lib/flow.py`.
- Topology-only embedding (airport_0, igraph, τ=3, dim 128) vs the saved `dnp/kg/emb/airport_0_tau3_dim128_alpha1.0_beta1.0.txt`: max abs difference 0.0 in one run, 1.38e-6 in others. So the saved file was made with igraph, not networkx (networkx: column match median |cos| 0.37).

**Finding A — cached read-back in dnp/kg (code reading; not yet confirmed by a run).**
`cypher.get_emb_result` runs its query through `run()`, which is `@st.cache_data` keyed by the query text.
The text does not change when the embedding is recomputed.
So within one session, `objective_frp` / `objective_n2v` would score every Optuna trial on the first trial's embedding, and "Plot embeddings" would show a stale embedding.
Trial-to-trial differences would then come only from the unseeded SVM splits.
This bears on the APCC 2025 tuning result (node2vec on newfood, mean accuracy 0.62 → 0.71, parameter importances).
To confirm, rerun the tuning with Neo4j in both versions (an experiment for the author to approve).

**Finding B — eigsh is not reproducible with label mixing.**
- `eigsh` starts from a random vector (scipy default `v0`).
- With labels, the clean autocovariance R is not symmetric (max |R−Rᵀ| = 2.73e-5), although `eigsh` assumes it is.
  Its eigenvalues near k=128 are about 2.2e-5, with gaps of about 1e-7.
- Two runs in one process, identical input (airport_0, continent+country, α=β=0.5, τ=3, dim 128): max abs difference 70.6 after rescaling.
- Same input with a fixed `v0 = ones(n)`: difference 0.0.
- vs the saved `dnp/kg/emb/airport_0_tau3_dim128_alpha0.5_beta0.5.txt`: no label-file combination matches (max abs 48–104).
  Subspace angles to our run: median 2.88°, max 44.1°. The leading directions agree; the tail rotates.
- Topology only (R symmetric up to rounding, well-separated spectrum) is stable to ~1e-6.
- Boundary: one dataset, one (τ, dim). Effect on downstream accuracy not yet measured.

**CLI smoke run.**
`.venv/bin/python scripts/rwemb.py --edges ../data/airport_0.edges --labels ../data/airport.continent_0.labels --labels2 ../data/airport.country_0.labels --alpha 0.5 --beta 0.5 --seed 0`
→ `out/emb/airport_0_tau3_dim128_alpha0.5_beta0.5.{txt,json}`; 3,158 nodes; embed 5.26 s; SVM accuracy over 5 seeded splits [0.997468, 0.997468, 0.996203, 0.997468, 0.997468], mean 0.997215, std 0.000506.
One embedding only (eigsh unseeded, finding B), so this is not a measurement of variance across embeddings.

**App check without Neo4j.** Streamlit `AppTest` ran the DATA, RW_Emb, Chart and Changelog pages with no exception. Pages that need Neo4j are not yet checked.

## #3 — 2026-12-29 — Interpretation rule for the label-leakage diagnostic (written before the run)

**Question.** ADMA 2025 predicts the continent label (SVC, 75/25 split) from embeddings whose transition matrix already contains the continent layer of *all* nodes, test nodes included (`main.tex` §4.1 setup and "Node Classification"; same in `scripts/rwemb.py`).
The CLI smoke run in #2 (accuracy 0.997) used the same setup, and #2 did not say so.
Is the gain over topology-only information, or leakage of the test labels?

**Arms** (airport_0, igraph, autocovariance, τ=3, dim 128, α=0.5; 5 split seeds, the same splits in every arm):
topo (α=1) · leak (continent layer, all nodes) · clean (continent layer built from training nodes only) · country (country layer, all nodes) · topo and leak again with continent labels randomly permuted over nodes.

**Rule.**
- Permuted labels carry no information about the graph. If `leak` stays far above `topo` on permuted labels, the score measures leakage, and node classification with the target's own layer cannot be used as evidence in the new paper.
- The benefit of labels is `clean` − `topo`, paired over splits. If it is not positive in at least 4 of 5 splits, there is no evidence here that label mixing helps classification.
- `country` counts as leakage too, because country determines continent.

**Also recorded, no rule attached.** Weighted vs unweighted topology; symmetrized vs raw R; link prediction on the 20% removed edges, where labels are legitimate side information.

## #4 — 2026-12-29 — Label-leakage diagnostic: the label gain on airport is leakage

**Run.** `.venv/bin/python scripts/pilot_leakage.py` (99 s, environment as in #1, fixed `v0`, R symmetrized unless noted). Raw lines: `out/pilot_leakage.jsonl`.
SVC accuracy, mean ± sample std over n=5 splits; one embedding per arm, except `clean`, which has one per split.

| Arm | Accuracy | Macro-F1 |
|---|---|---|
| topo (α=1) | 0.9658 ± 0.0047 | 0.9641 |
| topo, weighted edges (networkx) | 0.9646 ± 0.0030 | 0.9628 |
| leak (continent, all nodes, α=0.5) | 0.9995 ± 0.0007 | 0.9995 |
| leak, raw R (published form) | 0.9977 ± 0.0006 | 0.9982 |
| country layer, all nodes | 0.9876 ± 0.0029 | 0.9825 |
| clean (training labels only), α=0.9 / 0.7 / 0.5 / 0.3 | 0.9686 ± 0.0062 / 0.9218 ± 0.0187 / 0.8177 ± 0.0594 / 0.6884 ± 0.0914 | 0.9676 / 0.9106 / 0.8188 / 0.6642 |
| **permuted labels:** topo | 0.1823 ± 0.0101 | 0.1576 |
| **permuted labels:** leak | 0.9843 ± 0.0032 | 0.9858 |
| **permuted labels:** clean, α=0.5 | 0.2451 ± 0.0135 | 0.1385 |

**Reading by the rule in #3.**
- Permuted labels are predicted at 0.984 when they are in the walk, against 0.182 from topology. The published node-classification setup measures leakage. This covers ADMA 2025's `topo_0.5_label_*` classification results, and the same results repeated in Innovation Discovery 2026. It also covers the 0.997 in #2.
- `clean` beats `topo` in 3 of 5 splits at α=0.9 and in 0 of 5 at α ≤ 0.7. There is no evidence that label mixing helps classification here.
- Every country lies in one continent (0 exceptions), so the country layer leaks as well.
- Topology alone already reaches 0.966, so airport leaves almost no room to show a benefit.

**Boundary.** One graph, one (τ, dim). In `clean`, training nodes have a label layer and test nodes do not, so part of the loss may be this mismatch and not the labels themselves. K-means/t-SNE against continent labels share the leakage, but were not rerun.

**Link prediction** (embed `airport_0_remaining`, rank all non-training pairs by dot product, k=3,721 removed edges; one embedding per arm, one edge split, so no variance).

| Arm | AUC | P@k | P@(k/10) |
|---|---|---|---|
| topo | 0.9468 | 0.3440 | 0.6640 |
| continent, α=0.9 / 0.5 | 0.9514 / 0.9242 | 0.2884 / 0.1857 | 0.3844 / 0.3602 |
| country, α=0.9 / 0.5 | 0.9490 / 0.9086 | 0.2870 / 0.1739 | 0.4435 / 0.2473 |
| permuted continent, α=0.9 / 0.5 | 0.9538 / 0.9338 | 0.2429 / 0.1363 | 0.3145 / 0.2366 |
| degree product (no embedding) | 0.9242 | 0.1285 | 0.2984 |

Labels lower P@k at both α values. At α=0.9 AUC rises slightly, but permuted labels raise it more, so that rise is not label information. (3,722 removed edges are listed; the count used is 3,721 because one is a self-loop.)

**Correction to #2, finding B.** The asymmetry was given as max |R−Rᵀ| = 2.73e-5, which reads as small. Relative to R it is large: ‖R−Rᵀ‖/‖R‖ = 0.27 with labels, 4e-11 without.

**Other facts found while reading.**
- The igraph path ignores the edge-weight column (`get_adjacency()` is unweighted), and the saved files were made with igraph (#2). ADMA describes a weighted walk. On airport the effect is nil (0.9658 vs 0.9646).
- `embkg/rwemb.py` descends from the reference code of Huang, Silva and Singh, "A Broader Picture of Random-walk Based Graph Embedding", KDD 2021 (`graph/random-walk-embedding-master/src/factorization.py`). That code uses `svds` in its directed case and `eigsh` otherwise. Innovation Discovery cites the paper. No mention was found in the ADMA source or PDF.

## #5 — 2026-12-29 — Interpretation rule for the partition pilot (written before the run)

**Question.** `rw-temporal/next_paper_plan.md` plans a sweep of the shard count P with `e2_negsample.py` (E1) and `inc2_crosspair.py` (E2), "no code changes needed". Reading the scripts shows otherwise:
- E1 partitions with METIS on **all** edges, test edges included; E2 uses training edges only. So the two do not share partitions, and E1's shards carry test information.
- `inc2_crosspair.py` has a hardcoded seed (0), so its "3 seeds" cannot be run.
- E2's `drop` arm also trains on fewer pairs; there is no control for the lost volume.
- The engine uses local negatives *and* drops cross-shard pairs. No script measures both together.

**Pilot** (`scripts/pilot_partition.py`, wikipedia.txt, dim 64, 3 epochs, P ∈ {4, 32, 128}, seeds 0–2): global · local with METIS on all edges · local with METIS on training edges · local with random shards · local + drop cross pairs · global negatives with the same number of pairs dropped at random.

**Rule** (MRR ratio to `global`, paired by seed).
- If `local, all-edge partition` exceeds `local, train-edge partition` in all 3 seeds at P=4, the 102% end of the HPCC claim for wikipedia contains leakage and must be re-measured before reuse.
- If the train-edge ratio changes with P by more than the seed spread, the sweep is worth running in full.
- With 3 seeds this decides what to run, not what to claim.

## #6 — 2026-12-29 — Partition pilot: test edges leak into the published setup; quality is nearly flat to P=128 on wikipedia

**Run.** For P in 4 32 128 and seed in 0 1 2: `../dnp/mpi/rw-temporal/.venv_part/bin/python scripts/pilot_partition.py wikipedia <P> <seed>`, four jobs at a time, 2 BLAS threads each. Raw lines: `out/pilot_partition/*.jsonl`.
wikipedia.txt: 9,227 nodes, 157,474 edges, chronological 80/20 split, 100 random destination negatives, dim 64, 3 epochs.
**Harness check.** The `global` arm gives MRR 0.5837 / 0.5885 / 0.5843, the same as `rw-temporal/log/e2_rho0_wikipedia_s{0,1,2}.txt`.

Ratio to `global`, paired by seed, mean ± sample std, n=3 seeds:

| Arm | MRR P=4 | MRR P=32 | MRR P=128 | AUC P=4 | AUC P=32 | AUC P=128 |
|---|---|---|---|---|---|---|
| local, METIS on all edges (published setup) | 1.019 ± 0.002 | 1.062 ± 0.005 | 1.066 ± 0.001 | 1.079 | 1.062 | 1.033 |
| local, METIS on training edges | 1.000 ± 0.006 | 1.019 ± 0.004 | 0.986 ± 0.002 | 1.058 | 1.035 | 0.992 |
| local + drop cross pairs (what the engine does) | 0.972 ± 0.008 | 0.974 ± 0.005 | 0.961 ± 0.001 | 1.027 | 1.024 | 0.997 |
| global, same number of pairs dropped at random | 0.956 ± 0.005 | 0.904 ± 0.004 | 0.849 ± 0.006 | 0.985 | 0.967 | 0.949 |
| local, random shards | 0.315 ± 0.008 | 0.294 ± 0.006 | 0.280 ± 0.011 | 0.852 | 0.853 | 0.789 |

Cross-shard pairs (mean over seeds): 17.0% / 28.7% / 36.8% at P = 4 / 32 / 128.

**Reading by the rule in #5.**
- The all-edge partition beats the training-edge one in 3 of 3 seeds at P=4 (and at 32 and 128). The gap grows with P, from 0.019 to 0.080 in MRR ratio. The 102% end of the HPCC 2026 range (wikipedia) contains test leakage; without it the ratio is 1.000. reddit and tgbl-review used the same script and are not yet re-measured.
- The training-edge ratio moves by 0.033 across P, more than the seed spread, so the full sweep is worth running. On this graph the change is small.

**Other observations (exploratory).**
- Clustering, not shard size, seems to decide: random shards lose about 70% of MRR at every P.
- Dropping METIS-cut pairs costs far less than dropping the same number at random.
- MRR and AUC can disagree. In the old 3-seed logs at P=4, reddit local/global is about 0.97 in MRR but 0.95 in AUC, and tgbl-review is about 0.87 in MRR but 0.82 in AUC. Both metrics must be reported.

**Boundary.** One small bipartite graph; at P=128 it has 72 nodes per shard. Three seeds vary walks, init and order, not the split. Random negatives only, although HPCC itself calls historical negatives the honest test. Three epochs, so a faster start and a better optimum are not separated.

**Blocker for larger P.** `e2_negsample.unigram_table` allocates about 10M int64 entries (80 MB) *per shard*: about 10 GB at P=128 and 120 GB at P=1536. It needs a compact sampler before any sweep beyond 128. This does not affect the numbers above.

## #7 — 2026-12-29 — Closest prior work for the partition question

Read from the PDFs' text.
- Kochsiek and Gemulla, PVLDB 15(3), 2022, doi 10.14778/3494124.3494144 (static knowledge-graph embedding). Local sampling with a *static* partition often hurts quality; repartitioning between epochs avoids the large drops; random partitioning can be a good choice when combined with suitable sampling.
- Huang and Lee, arXiv 2506.20818, 2025 (GNNs, static graphs, random 80/10/10 split, METIS, p ∈ {4, 8, 16}). Both partition information loss and local negatives degrade link prediction.
- DGL-KE, arXiv 2004.08532 (search-result summary only, not read): negatives from the local METIS partition, described as harder.

**Consequence.** "Local negatives depend on the partition" is known for static KGE and GNNs. Four web searches found no study of temporal skip-gram embedding over a wide range of P with local negatives and dropped pairs measured together. That is an absence in a short search, not proof of novelty; a proper literature check is needed before claiming it.

## #8 — 2026-12-29 — Author's decisions on the experiment plan

The author agreed to the four recommendations as put to them:
- **D4:** Track A is the paper; Track B joins only if it passes gate B0.
- **D5:** run A1 first, then decide how to handle the HPCC 2026 "87–102%".
- **D6:** discuss a correction of the ADMA 2025 / Innovation Discovery 2026 classification result with the co-author; do not reuse the result meanwhile.
- **Margin:** a ratio to `global` of at least 0.95 counts as acceptable (fixed before A2).

D1–D3 were not put to the author this time and stay open.

## #9 — 2026-12-29 — A0: one simulator, checked against the old numbers; three problems found on the way

**Code.** `embkg/partition_lp.py` (tests: `tests/test_partition_lp.py`; full suite 13 passed). It replaces `e2_negsample.py` and `inc2_crosspair.py` for new work; those files are untouched.
Changes from the old code: training-only partition arm; seed for everything; negatives by binary search instead of an 80 MB table per shard, so P is no longer limited by memory; evaluation negatives restarted for each arm, so arms are paired.

**Check.** Old protocol, P=4, seed 0. The `global` arm equals `rw-temporal/log/e2_rho0_*_s0.txt` in every printed digit: wikipedia AUC 0.8007, MRR 0.5837, H@10 0.6931; reddit 0.9456, 0.7101, 0.8657. The cross-pair rates equal the paper's (16.9%, 23.4%). Tests show walks, pairs and tables identical to the old functions. Shard-local draws come from the same tables but in another order, so `local_all` agrees only statistically (wikipedia 0.5959 vs 0.5930, reddit 0.6842 vs 0.6754; old seed range on reddit 0.6754–0.6938).

**Problems found by reading; not measured unless stated.**
1. **Historical negatives in `m1_eval_lp.py` can contain the answer.** The comment says "other than the true v", but the code samples from all past partners of u, v included. Whenever (u, v) is a repeat of a training edge, some negatives *are* v, tie with it and count against it. This is the script behind the HPCC table of temporal vs static walks on historical negatives. Both arms are affected, so the direction may hold, but the values cannot be relied on. The new code excludes v and uses distinct past partners (up to 100).
2. **`tgbl_review.txt` is not bipartite.** It has 352,637 nodes, of which 352,636 occur as source and 298,590 as destination, 298,589 as both; 56.5% of edges violate a two-colouring. This looks like user i and product i sharing one id. The TGB paper gives the same node count, and TGB's loader uses one shared id dictionary, so the merge appears to come from upstream, not from our export. The HPCC text explains the 87% by a fragmented "item side", but in this file users and products are the same nodes. `--split-ids` gives destinations their own ids.
3. **Repeated centres in a batch are updated once.** `W[u] -= ...` keeps only the last gradient of a node that occurs several times among 4,096 pairs. All arms share this. `--accumulate-u` applies all gradients.

Smaller: random negatives can also be v itself (about 10% of lists when the pool has 1,000 nodes); `mrr` keeps this for comparability and `mrr_clean` removes it.

## #10 — 2026-12-29 — Interpretation rule for A1 (written before the run)

**Runs.** P=4, dim 64, 3 epochs, arms `global, local_all, local_train, local_drop`; training = first 80%, test = last 20%. This keeps the published split, because nothing is tuned here; 70/10/20 starts with A2. Seeds 0–4 on wikipedia and reddit, 0–2 on tgbl_review. (Seed 0 of `global` and `local_all` on the small graphs was already seen in #9.)

**Main rule** (random-negative MRR as published, ratio to `global`, paired by seed), per dataset:
- `local_all` > `local_train` in every seed → the published ratio contains test leakage and is replaced by the `local_train` ratio.
- Otherwise → no evidence of leakage in that ratio; `local_train` is still the number to use from now on.
- `local_drop` is what the engine does. It is reported next to `local_train` and compared with the 0.95 margin on historical-negative MRR (primary) and random-negative MRR.

**Two sensitivity checks** (exploratory; they decide the A2 setup, not a claim):
- `--accumulate-u` on wikipedia and reddit, seeds 0–2: if any arm's ratio moves by more than 0.02 or crosses 0.95, A2 uses the corrected update.
- `--split-ids` on tgbl_review, seeds 0–2: if the `local_train` ratio moves by more than 0.02, A2 uses the split graph and the merged one is reported only as the published setup.

## #11 — 2026-12-29 — How often the old historical negatives contain the answer

Follow-up to #9, problem 1. Counted from the data (80/20 split, test edges whose source has at least 2 past partners, as in `m1_eval_lp.py`):

| Dataset | Test edges | Answer is among the past partners | Mean share of the 100 negatives that are the answer itself |
|---|---|---|---|
| wikipedia | 18,776 | 73.8% | 19.6% |
| reddit | 91,199 | 86.2% | 18.1% |
| tgbl_review | 790,139 | 0.1% | 0.0% |

So the HPCC historical-negative scores on wikipedia (0.132 vs 0.094) and reddit are strongly affected, while the tgbl-review comparison (0.158 vs 0.127) is not. Whether the wikipedia advantage of temporal walks survives a correct evaluation is **not measured**: it needs the temporal and static embeddings from the engine.

## #12 — 2026-12-29 — A1 on wikipedia and reddit

Runs as in #10, raw lines `out/a1/{wikipedia,reddit}_{base,accu}_s*.jsonl`, table by `.venv/bin/python scripts/a1_summary.py`. Ratio to `global`, paired by seed, mean ± sample std, P=4.

| Dataset (n seeds) | Arm | MRR, random neg. | AUC, random neg. | MRR, historical neg. | AUC, historical neg. |
|---|---|---|---|---|---|
| wikipedia (5) | local_all | 1.022 ± 0.002 | 1.077 | 1.066 ± 0.004 | 1.134 |
| | local_train | 1.003 ± 0.005 | 1.056 | 1.031 ± 0.010 | 1.089 |
| | local_drop | 0.972 ± 0.004 | 1.025 | 1.020 ± 0.017 | 1.078 |
| reddit (5) | local_all | 0.965 ± 0.005 | 0.949 | 0.993 ± 0.010 | 0.993 |
| | local_train | 0.953 ± 0.008 | 0.936 | 0.973 ± 0.012 | 0.961 |
| | local_drop | 0.941 ± 0.004 | 0.928 | 0.973 ± 0.007 | 0.959 |

`local_all` − `local_train`, MRR, paired t-test: wikipedia p=0.0006, reddit p=0.020 (historical: 0.0007, 0.002).

**Reading by the main rule in #10.** `local_all` > `local_train` in 5 of 5 seeds on both graphs, so both published ratios contain test leakage. Replacements: wikipedia 102% → 100.3%, reddit 97% → 95.3%.
`local_drop` meets the 0.95 margin on historical negatives (primary) on both graphs. On random negatives wikipedia meets it and reddit does not (0.941).

**Sensitivity, `--accumulate-u` (3 seeds).**

| Dataset | Arm | MRR ratio, old update | MRR ratio, all gradients applied | historical, all gradients applied |
|---|---|---|---|---|
| wikipedia | local_train / local_drop | 1.003 / 0.972 | 1.012 / 0.986 | 1.037 / 1.024 |
| reddit | local_train / local_drop | 0.953 / 0.941 | 0.915 / **0.302** | 0.968 / 0.897 |

By the rule in #10, A2 must use the corrected update. The reddit `local_drop` value is a collapse, not a shift (0.278–0.327 over seeds), and it is the arm that mirrors the engine.

## #13 — 2026-12-29 — Interpretation rule for the reddit collapse (written before the run)

Two explanations:
- **Batch artefact.** All gradients of a node that occurs many times among 4,096 pairs are summed at one stale value, so hubs overshoot. Sequential SGD, as in the engine, would not do this.
- **Real effect.** With local negatives and no cross-shard pairs, nothing relates the vectors of different shards. A destination in another shard can score high by chance.

**Test.** reddit, P=4, seeds 0–2, corrected update, batch 256 instead of 4,096, arms `global, local_train, local_drop`. Also split the random-negative win rate by whether the negative is in the source's shard.
- `local_drop` ratio at batch 256 ≥ 0.90 → batch artefact; A2 uses the small batch.
- ≤ 0.50 → real effect in this simulator; HPCC's P=4 quality claim does not cover the engine's dropped pairs, and A6 (real engine) becomes urgent.
- In between → both; check batch 64 before going on.
- Real effect predicts losses concentrated on negatives from other shards.

## #14 — 2026-12-29 — The collapse is a batch artefact; local negatives fail on cross-shard edges

Runs as in #13, plus the same on wikipedia (all four arms). Raw lines: `out/a1b/*.jsonl`. P=4, corrected update, seeds 0–2, mean ratio to `global`:

| Dataset | Batch | local_train MRR | local_drop MRR | local_train hist. MRR | local_drop hist. MRR |
|---|---|---|---|---|---|
| reddit | 4096 (from #12) | 0.915 | 0.302 | 0.968 | 0.897 |
| reddit | 256 | 0.973 | **0.954** (0.952–0.957) | 0.980 | 0.979 |
| wikipedia | 256 | 1.015 | 0.989 | 1.040 | 1.027 |

**Reading by the rule in #13.** `local_drop` at batch 256 is at least 0.90 in every seed, so the collapse is a batch artefact. A2 uses `--accumulate-u --batch 256`. At this setting `local_drop` meets the 0.95 margin at P=4 on both graphs and both metrics; reddit on random negatives only just does.
The real-effect prediction (losses concentrated on other-shard negatives) does not hold either: see below, the losses sit on same-shard negatives.

**Observation (exploratory): the average hides a failure on cross-shard edges.** Share of random negatives beaten by the true destination, batch 256, range over 3 seeds:

| Dataset | Arm | true dest. in same shard, neg. in same / other shard | true dest. in other shard, neg. in same shard | … neg. in other shard |
|---|---|---|---|---|
| reddit | global | 0.96 / 0.98 | 0.78–0.79 | 0.84 |
| | local_train | 0.96 / 1.00 | **0.05–0.06** | 0.59–0.60 |
| | local_drop | 0.95 / 1.00 | **0.04–0.08** | 0.44–0.51 |
| wikipedia | global | 0.90–0.92 / 0.90–0.91 | 0.45–0.46 | 0.47–0.48 |
| | local_train | 0.90–0.91 / 0.97–0.98 | **0.17–0.19** | 0.60–0.61 |
| | local_drop | 0.89 / 0.97 | **0.16–0.17** | 0.46–0.53 |

With shard-local negatives the model ranks nearly every same-shard node above a true destination in another shard. The overall ratio stays high because such edges are the minority at P=4. That changes with P (METIS on training edges):

| | cross-shard test edges P=4 / 32 / 128 | among test edges not seen in training |
|---|---|---|
| wikipedia | 23.5% / 33.2% / 38.8% | 65.5% / 89.7% / 95.5% |
| reddit | 17.5% / 47.6% / 93.7% | 59.3% / 92.7% / 99.1% |

**Consequence.** Results must be split by same-shard and cross-shard test edges. reddit at P=128 is the hard case, and #6 did not cover it (wikipedia only). Working hypothesis for A2/A3: the loss follows the cross-shard share of the test edges, not shard size.

## #15 — 2026-12-29 — A1 on tgbl_review (merged ids, published setup)

Runs as in #10 (finished 15:50), raw lines `out/a1/tgbl_review_base_s*.jsonl`. P=4, old update, batch 4096. 63.6% of the training pairs cross shards (HPCC gives this rate only for wikipedia, 16.9%, and reddit, 23.4%). Ratio to `global`, n=3 seeds, mean ± sample std:

| Arm | MRR, random neg. | AUC, random neg. | MRR, historical neg. | AUC, historical neg. |
|---|---|---|---|---|
| local_all | 0.868 ± 0.003 | 0.819 | 1.063 ± 0.001 | 1.053 |
| local_train | **0.510 ± 0.012** | 0.592 | 0.940 ± 0.003 | 0.939 |
| local_drop | 0.864 ± 0.025 | 0.813 | 0.975 ± 0.010 | 0.951 |

`local_all` reproduces the published 87%. `local_all` − `local_train`: MRR p=0.0002, historical MRR p=0.0002 (paired t).

**Reading by the main rule in #10.** `local_all` > `local_train` in 3 of 3 seeds: the published ratio contains test leakage; the replacement in the published training setup is 51%.
`local_drop` meets the 0.95 margin on historical negatives (primary) and misses it on random negatives.

**Not explained yet.** Training on fewer pairs (`local_drop`) beats training on all (`local_train`) by a wide margin on random negatives; the absolute AUC of `local_train` is 0.43, below chance. #14 showed that the old large-batch update can produce artefacts, so 51% must not be quoted before #16 is run.

## #16 — 2026-12-29 — Interpretation rule for the 51% (written before the run)

Two explanations:
- **Batch artefact**, as in #14.
- **Uncontrasted attraction.** `local_train` keeps the positive pairs that cross shards, but its negatives never come from another shard. Nodes of different shards are only pulled together, never pushed apart, so other-shard nodes score too high. `local_drop` removes this pull. With 64% cross-shard pairs the effect would be large here and small on wikipedia and reddit.

**Test.** tgbl_review, merged ids, P=4, seeds 0–2, `--accumulate-u --batch 256`, arms `global, local_train, local_drop`.
- `local_train` ratio (random-negative MRR) ≥ 0.80 → mainly artefact; quote the batch-256 value.
- ≤ 0.65 → real in this simulator.
- In between → both contribute; quote both settings.
- Uncontrasted attraction also predicts that `local_train` loses mainly to negatives from *other* shards, and that `local_drop` > `local_train` remains.

## #17 — 2026-12-29 — The 51% is not a batch artefact; its explanation in #16 fails

Runs as in #16 (finished 22:30), raw lines `out/a1c/tgbl_review_b256_*_s*.jsonl`. tgbl_review, merged ids, P=4, corrected update, batch 256. Ratio to `global`, paired by seed, n=3, mean ± sample std:

| Arm | MRR, random neg. | AUC, random neg. | MRR, historical neg. | AUC, historical neg. |
|---|---|---|---|---|
| local_train | **0.492 ± 0.011** (0.482–0.503) | 0.592 | 0.950 ± 0.002 | 0.950 |
| local_drop | 0.793 ± 0.017 (0.774–0.808) | 0.804 | 0.984 ± 0.008 | 0.961 |

Absolute, `global`: MRR 0.208 random, 0.307 historical.

**Reading by the rule in #16.** `local_train` is at most 0.65 in every seed, so the loss is real in this simulator. The published setting gave 0.510 (#15); the corrected one gives 0.492.
`local_drop`, the arm that mirrors the engine, misses 0.95 on random negatives by a wide margin (0.793; 0.864 with the old update) and meets it on historical negatives (primary).

**The explanation in #16 is rejected.** Share of random negatives beaten by the true destination, mean of 3 seeds:

| Arm | dest. in same shard, neg. in same / other shard | dest. in other shard, neg. in same shard | … neg. in other shard |
|---|---|---|---|
| global | 0.71 / 0.74 | 0.73 | 0.71 |
| local_train | 0.75 / 0.97 | **0.05** | 0.33 |
| local_drop | 0.81 / 0.95 | **0.26** | 0.53 |

- Predicted and seen: `local_drop` > `local_train`.
- Predicted and **not** seen: losses mainly to other-shard negatives. The largest loss is to same-shard negatives, and other-shard nodes score too low (0.97), not too high.
- The pattern is the one in #14: shard-local negatives fail on test edges that cross shards. Why keeping the cross-shard pairs makes this worse is **not explained**.

## #18 — 2026-12-29 — Split-id check: the loss on tgbl_review is larger on the graph with separate ids

Runs as in #10 (finished 22:36), raw lines `out/a1/tgbl_review_split_s*.jsonl`. P=4, old update, batch 4096, n=3 seeds. User and product ids kept apart: 651,226 nodes (merged: 352,637), 52.9% of training pairs cross shards (merged: 63.6%). Ratio to `global`, mean ± sample std; merged values from #15 in brackets:

| Arm | MRR, random neg. | AUC, random neg. | MRR, historical neg. | AUC, historical neg. |
|---|---|---|---|---|
| local_all | 0.765 ± 0.006 (0.868) | 0.837 (0.819) | 1.054 ± 0.002 (1.063) | 1.072 (1.053) |
| local_train | 0.568 ± 0.003 (0.510) | 0.699 (0.592) | 0.821 ± 0.001 (0.940) | 0.839 (0.939) |
| local_drop | 0.673 ± 0.002 (0.864) | 0.807 (0.813) | **0.849 ± 0.003** (0.975) | 0.832 (0.951) |

Absolute, `global`: MRR 0.312 random (merged 0.190), 0.304 historical (merged 0.311).

**Reading by the rule in #10.** The `local_train` ratio moves by 0.058, more than 0.02: A2 uses the split graph, and the merged one is reported only as the published setup.

**Consequence.** `local_drop`, the arm that mirrors the engine, misses the 0.95 margin on historical negatives (primary) here, while it met it on the merged graph (#15, #17). So "meets the margin on all three datasets" holds for the merged ids only.

**Limits.**
- Two things change together: the ids, and the pool of random negatives (298,590 destinations instead of all 352,637 nodes). The random-negative columns cannot separate them; historical negatives do not use the pool.
- Old update at batch 4096, which can produce artefacts (#14). See #19.

## #19 — 2026-12-29 — Interpretation rule for the split graph at the corrected setting (written before the run)

**Test.** tgbl_review, `--split-ids`, P=4, seeds 0–2, `--accumulate-u --batch 256`, arms `global, local_train, local_drop`; output `out/a1d/`. This is also the P=4 point of A2 (with the 80/20 split of A1).
- `local_drop` ratio, historical-negative MRR, below 0.95 in every seed → the loss at P=4 is real in this simulator; the A1/A5 stop point does not apply through tgbl_review, and A4 (recovery) stays in the plan.
- At least 0.95 in every seed → the 0.849 was a batch artefact; quote the batch-256 value.
- Otherwise → undecided; add seeds 3 and 4.
- Any HPCC correction quotes this run next to the merged-id values.

## #20 — 2026-12-29 — Author's decision: HPCC range is restated in the new paper only

The author decided: no separate correction to HPCC 2026; the "87–102%" is restated in the new paper.

What the restatement has to contain, from the entries above:
- that it replaces the HPCC range, and why: the partition saw test edges (#12, #15);
- the leakage-free values, with the engine-like arm (cross-shard pairs dropped) next to `local_train` (#12, #14, #15, #17);
- for tgbl_review, that HPCC used merged user/product ids, and the separate-id values (#9, #18; corrected setting pending, #19);
- that HPCC's "item side" explanation for tgbl_review is withdrawn (#9).

HPCC's temporal-vs-static table on wikipedia and reddit (#9, #11) is not covered by this decision: it needs re-evaluation only if the new paper reuses or cites that comparison.

## #21 — 2026-12-30 — tgbl_review with separate ids at the corrected setting: the loss at P=4 is real

Runs as in #19 (finished 00:08), raw lines `out/a1d/*.jsonl`. `--split-ids`, P=4, corrected update, batch 256, 80/20 split. Ratio to `global`, paired by seed, n=3, mean ± sample std:

| Arm | MRR, random neg. | AUC, random neg. | MRR, historical neg. | AUC, historical neg. |
|---|---|---|---|---|
| local_train | 0.572 ± 0.003 | 0.701 | 0.832 ± 0.001 | 0.847 |
| local_drop | 0.674 ± 0.002 | 0.806 | **0.860 ± 0.003** (0.858–0.863) | 0.842 |

Absolute, `global`: MRR 0.317 random, 0.299 historical.

**Reading by the rule in #19.** `local_drop` on historical negatives is below 0.95 in every seed: the loss at P=4 is real in this simulator. The A1/A5 stop point does not apply through tgbl_review, and A4 stays. The old setting gave nearly the same (0.849, #18), so batch size is not the cause here.

**Where the loss is** (share of random negatives beaten by the true destination, mean of 3 seeds):

| Arm | dest. in same shard, neg. in same / other shard | dest. in other shard, neg. in same / other shard |
|---|---|---|
| global | 0.83 / 0.87 | 0.76 / 0.77 |
| local_train | 0.80 / 0.97 | 0.09 / 0.37 |
| local_drop | 0.84 / 0.97 | 0.16 / 0.54 |

For `local_drop`, test edges inside a shard lose nothing; all of the loss is on test edges that cross shards. Same pattern as #14 and #17, now on three datasets; it supports the A2/A3 working hypothesis but does not test it (one P only).

**For the restatement (#20):** tgbl_review, engine-like arm: 79.3% with the published merged ids, 67.4% with separate ids (random-negative MRR).

## #22 — 2026-12-30 — Interpretation rule for A5 on wikipedia (written before the run)

**Test.** wikipedia, P=4, seeds 0–4, `--accumulate-u --batch 256`, train on the first 70%, test on the last 20% (`--train-frac 0.7 --test-from 0.8`), arms `global, local_drop`, 3 / 10 / 30 epochs, output `out/a5/`. The learning-rate schedule depends on the total number of epochs, so each length is its own run. No epoch count is picked by its test score.
- Quantity: `local_drop` ratio, historical-negative MRR (primary); random-negative MRR reported next to it.
- Seed spread = sample std of the ratio at 3 epochs. If the mean paired change of the ratio from 3 to 30 epochs is larger than that, A2 is reported at the longer training; otherwise at 3 epochs.
- Converged = `global` historical MRR changes by less than 2% (relative) from 10 to 30 epochs. If not, say so and do not call 30 epochs converged.
- wikipedia shows no loss at P=4, so this cannot tell whether longer training closes the tgbl_review gap (#21). That needs its own run there.

## #23 — 2026-12-30 — A5: on wikipedia the ratio falls slightly with longer training

Runs as in #22, raw lines `out/a5/*.jsonl`. wikipedia, P=4, 70/10/20 split, corrected update, batch 256, n=5 seeds. `local_drop` ratio to `global`, mean ± sample std:

| Epochs | MRR, historical neg. (primary) | MRR, random neg. | Absolute `global`: historical / random |
|---|---|---|---|
| 3 | 1.030 ± 0.013 | 1.001 ± 0.005 | 0.423 / 0.493 |
| 10 | 1.009 ± 0.016 | 0.993 ± 0.005 | 0.428 / 0.558 |
| 30 | 1.005 ± 0.021 | 0.989 ± 0.002 | 0.428 / 0.574 |

Paired change from 3 to 30 epochs: historical −0.025 (p=0.087), random −0.012 (p=0.002). From 10 to 30 the historical ratio moves by 0.004.

**Reading by the rule in #22.** The change (0.025) is larger than the seed spread at 3 epochs (0.013), so A2 is reported at the longer training. `global` historical MRR changes by 0.1% from 10 to 30 epochs: converged by the rule. Random-negative MRR still rises by 2.8%.
At every length `local_drop` stays above 0.95 on wikipedia at P=4, so the A1 reading does not change. The small advantage of local training at 3 epochs is a short-training effect: `global` catches up.

## #24 — 2026-12-30 — Simulator extension and interpretation rule for A2 on the small graphs (written before the run)

**Code.** `partition_lp.py` takes several partition counts (`--parts 4,8,…`; `global` does not depend on P and is trained once) and reports every score also for test edges inside a shard and across shards. Old results reproduced in every digit (wikipedia `global`, `local_drop`; reddit `local_drop`).

**Runs.** wikipedia and reddit, P = 4, 8, 16, 32, 64, 128, seeds 0–4, 70/10/20 split, corrected update, batch 256, **30 epochs** (#23), arms `global, local_train, local_drop, global_randdrop`; output `out/a2/`. Already seen: a one-epoch smoke test on wikipedia, seed 0, P=4 and 32.

**Rules.** Ratio to `global`, historical-negative MRR (primary), mean over seeds.
1. *Claim "partitioning without communication keeps quality"*: holds for a graph if `local_drop` ≥ 0.95 at P=128. Otherwise report the largest nodes-per-shard at which it is below 0.95. (tgbl_review already fails at P=4, #21, so the claim cannot hold on all three graphs.)
2. *Hypothesis "the loss is on test edges that cross shards"* (#14): supported on a graph if the `local_drop` ratio on same-shard edges is ≥ 0.95 at every P while the ratio on cross-shard edges is < 0.95 at every P. If same-shard edges fall below 0.95 at some P, shard size or dropped pairs matter as well.
3. *Dropped pairs or local negatives*: `global_randdrop` drops as many pairs at random but keeps global negatives. If it is ≥ 0.95 where `local_drop` is below, the number of dropped pairs is not the cause.

**Limits.** The same-/cross-shard groups change with P, so only the ratio to `global` on the same group is compared, not absolute scores. P and cross-shard share move together here; separating them is A3.

## #25 — 2026-12-30 — A2 on the small graphs: the loss follows the cross-shard share, not P; 30 epochs overtrains reddit

Runs as in #24, raw lines `out/a2/*.jsonl`, table by `.venv/bin/python scripts/a2_summary.py` (all metrics, std, p-values). Ratio to `global`, n=5 seeds, 30 epochs. Main columns: historical-negative MRR.

| Dataset | P | nodes/shard | cross-shard share of test edges, all / with hist. neg. | local_drop | on same- / cross-shard edges | local_train | global_randdrop | local_drop, random neg. |
|---|---|---|---|---|---|---|---|---|
| reddit | 4 | 2746 | 17.6% / 24.6% | 1.017 | 1.080 / 0.636 | 1.013 | 1.017 | 0.948 |
| | 8 | 1373 | 22.2% / 31.7% | 1.023 | 1.103 / 0.677 | 1.018 | 1.017 | 0.836 |
| | 16 | 686 | 34.0% / 46.8% | 1.012 | 1.172 / 0.655 | 0.991 | 1.029 | 0.791 |
| | 32 | 343 | **78.6% / 89.4%** | **0.765** | 1.377 / 0.654 | 0.801 | 1.088 | 0.370 |
| | 64 | 172 | 57.3% / 68.1% | 0.959 | 1.217 / 0.691 | 0.949 | 1.061 | 0.683 |
| | 128 | 86 | 77.1% / 84.3% | **0.827** | 1.354 / 0.665 | 0.807 | 1.089 | 0.397 |
| wikipedia | 4 | 2307 | 28.1% / 29.6% | 1.005 | 1.012 / 0.960 | 1.006 | 1.005 | 0.989 |
| | 8 | 1153 | 34.7% / 35.4% | 1.006 | 1.014 / 0.963 | 0.996 | 1.001 | 0.986 |
| | 16 | 577 | 37.5% / 40.7% | 1.010 | 1.018 / 0.975 | 0.989 | 0.996 | 0.971 |
| | 32 | 288 | 39.8% / 44.5% | 1.002 | 1.015 / 0.956 | 0.989 | 0.997 | 0.952 |
| | 64 | 144 | 41.3% / 45.6% | 1.025 | 1.044 / 0.959 | 1.002 | 1.004 | 0.932 |
| | 128 | 72 | 44.5% / 51.3% | 1.035 | 1.075 / 0.932 | 1.027 | 0.993 | 0.902 |

**Reading by the rules in #24.**
1. Quality claim: holds on wikipedia (1.035 at P=128), fails on reddit (0.827). Largest nodes-per-shard below 0.95 on reddit: 343 (P=32); P=64 is above it again (0.959).
2. Loss on cross-shard edges: supported on reddit (same-shard ≥ 1.08, cross-shard ≤ 0.69 at every P). Not supported on wikipedia by the rule as written: cross-shard edges are below 0.95 only at P=128, and there is no overall loss to explain. On random negatives the pattern holds on both graphs (cross-shard 0.09–0.34).
3. Where `local_drop` fails (reddit, P=32 and 128), `global_randdrop` is above 1: the number of dropped pairs is not the cause. `local_train`, which drops nothing, fails there too, so local negatives alone are enough to cause the loss.

**P=32 is a natural experiment** (not planned). METIS cuts reddit much worse at P=32 than at P=64, and the quality follows the cut, not P: rank correlation of the `local_drop` ratio is −0.94 with the cross-shard share and −0.77 with P. A3 has to confirm this under control.

**Limits.**
- **One partition per P.** METIS gives the same partition for every seed, so the seed spread does not include partition variation. At the 80% split reddit had 47.6% (P=32) and 93.7% (P=128) cross-shard test edges (#14) against 78.6% and 77.1% here: the cut on reddit is unstable. METIS also leaves shards empty (reddit: 31 of 32, 63 of 64, 125 of 128 used).
- Ratios above 1 on same-shard edges are partly mechanical: local training pushes the shards apart, so other-shard candidates are easy to beat. This hides the cross-shard loss in the average.
- **30 epochs overtrains reddit.** `global` falls from 0.501 (3 epochs, seeds 0–2, `out/a5/reddit_e3_s*.jsonl`) to 0.448 historical, and from 0.689 to 0.576 random; `global_randdrop` above 1 is another sign. Against the better 3-epoch baseline `local_drop` is lower: 0.699 at P=32 and 0.754 at P=128. The failures stand, but the reddit ratios above understate the loss and must not be quoted. Carrying the epoch count from wikipedia (#23) to reddit was a mistake.

## #26 — 2026-12-30 — Rule for choosing the epoch count (written before the run)

Replaces the 30 epochs of #23 for reddit and tgbl_review.

**Runs.** Train on the first 70%, score on the validation part 70–80% (`--test-from 0.7 --test-to 0.8`); the test part is not read. Seeds 0–2, output `out/epochs/`. wikipedia and reddit: 1, 3, 10, 30 epochs, `global` and `local_drop` at P=4 and 128. tgbl_review (`--split-ids`): 3 and 10 epochs, `global` and `local_drop` at P=4.

**Rule.** Per dataset, take the smallest epoch count whose mean `global` historical-negative MRR is within 1% (relative) of the best one. All arms use it. Choosing on `global` favours the baseline, so it cannot flatter the local arms.
- If `local_drop` has its best validation score at another epoch count, A2 also reports `local_drop` at its own best.
- Seen before on the *test* part: wikipedia at 3/10/30 (#23), reddit at 3 and 30 (#25).
- A2 is rerun at the chosen count where it is not 30.

## #27 — 2026-12-30 — Epoch counts chosen on the validation part; more training is not better

Runs as in #26, raw lines `out/epochs/*.jsonl`. Validation part (70–80%), n=3 seeds, historical-negative MRR. P=4 unless noted.

| Epochs | wikipedia global / local_drop / local_drop P=128 | reddit global / local_drop / local_drop P=128 | tgbl_review (split ids) global / local_drop |
|---|---|---|---|
| 1 | 0.488 / 0.502 / 0.511 | **0.511** / 0.502 / 0.385 | not run |
| 3 | **0.507** / 0.518 / 0.523 | 0.515 / 0.505 / 0.379 | **0.297** / 0.273 |
| 10 | 0.506 / 0.505 / 0.518 | 0.495 / 0.490 / 0.374 | 0.174 / 0.216 |
| 30 | 0.505 / 0.506 / 0.500 | 0.462 / 0.463 / 0.372 | not run |

**Reading by the rule in #26** (smallest count within 1% of the best for `global`): wikipedia **3**, reddit **1** (0.8% below the best), tgbl_review **3**.
`local_drop` on reddit at P=4 is best at 3, not 1, so reddit is reported at 3 epochs as well.

**A trap for the ratio.** On tgbl_review at 10 epochs the ratio is 1.24, only because `global` collapses (0.297 → 0.174) faster than `local_drop` (0.273 → 0.216). A ratio to an overtrained baseline means nothing; absolute scores must be reported next to it.
This also answers the question left open in #22: longer training does not close the tgbl_review gap; both arms get worse.

**Extension, rule set now:** 1 epoch was not in the tgbl_review list, and 3 → 10 drops steeply. It is run on the validation part, seeds 0–2, `global` and `local_drop`, P=4. The rule of #26 is applied again to {1, 3, 10}.

**A2 rerun (rules of #24 unchanged).** wikipedia at 3 epochs, reddit at 1 (main) and 3, seeds 0–4, same P and arms as #24, test part, output `out/a2b/`. These replace the 30-epoch table in #25.

## #28 — 2026-12-30 — A2 on the small graphs at the chosen epoch counts (replaces the table in #25)

Runs as in #27, raw lines `out/a2b/*.jsonl`, full table (all metrics, std, p-values) by `.venv/bin/python scripts/a2_summary.py a2b`. Test part, n=5 seeds, ratio to `global`, historical-negative MRR unless noted; sample std at most 0.02 for `local_drop`.

| Dataset (epochs) | P | nodes/shard | cross-shard share, test edges with hist. neg. | local_drop | on same- / cross-shard edges | local_train | global_randdrop | local_drop, random neg. |
|---|---|---|---|---|---|---|---|---|
| reddit (1) | 4 | 2746 | 24.6% | 0.985 | 1.059 / 0.550 | 0.980 | 1.000 | 0.945 |
| | 8 | 1373 | 31.7% | 0.977 | 1.067 / 0.598 | 0.985 | 0.991 | 0.890 |
| | 16 | 686 | 46.8% | **0.943** | 1.153 / 0.545 | 0.927 | 0.980 | 0.836 |
| | 32 | 343 | 89.4% | **0.728** | 1.264 / 0.641 | 0.687 | 0.909 | 0.413 |
| | 64 | 172 | 68.1% | **0.879** | 1.312 / 0.574 | 0.850 | 0.953 | 0.639 |
| | 128 | 86 | 84.3% | **0.774** | 1.336 / 0.648 | 0.710 | 0.910 | 0.433 |
| reddit (3) | 4 / 8 / 16 | | | 0.982 / 0.977 / 0.941 | | 0.986 / 0.985 / 0.928 | 1.003 / 1.004 / 1.005 | 0.936 / 0.860 / 0.799 |
| | 32 / 64 / 128 | | | 0.702 / 0.868 / 0.755 | | 0.707 / 0.854 / 0.723 | 0.965 / 0.998 / 0.969 | 0.362 / 0.610 / 0.390 |
| wikipedia (3) | 4 | 2307 | 29.6% | 1.030 | 1.047 / 0.918 | 1.024 | 0.996 | 1.001 |
| | 8 | 1153 | 35.4% | 1.036 | 1.055 / 0.938 | 1.036 | 0.995 | 1.018 |
| | 16 | 577 | 40.7% | 1.033 | 1.052 / 0.951 | 1.036 | 0.994 | 1.033 |
| | 32 | 288 | 44.5% | 1.030 | 1.055 / 0.943 | 1.030 | 0.984 | 1.030 |
| | 64 | 144 | 45.6% | 1.042 | 1.071 / 0.942 | 1.056 | 0.981 | 1.041 |
| | 128 | 72 | 51.3% | 1.058 | 1.125 / 0.894 | 1.076 | 0.984 | 1.045 |

Absolute `global`, historical / random: reddit 0.497 / 0.660 (1 epoch), 0.501 / 0.687 (3); wikipedia 0.423 / 0.493.

**Reading by the rules in #24.**
1. Quality claim: holds on wikipedia (1.058 at P=128), fails on reddit (0.774). Largest nodes-per-shard below 0.95 on reddit: 686 (P=16, 0.943). The first pass (#25) put this at 343.
2. Loss on cross-shard edges: supported on reddit at both epoch counts. On wikipedia it misses the rule narrowly (cross-shard 0.951 at P=16, below 0.95 at the other five P), and there is no overall loss.
3. Number of dropped pairs — **corrects #25.** At 1 epoch `global_randdrop` is itself below 0.95 at P=32 and 128 (0.909, 0.910), so having fewer pairs explains part of the loss there; at 3 epochs it is 0.965–1.005 and explains little. Local negatives are enough on their own: `local_train` drops nothing and gives 0.687–0.723 at the same P.

**Loss against P and against the cut.** On reddit the order of the six `local_drop` ratios is exactly the reverse order of the cross-shard share (rank correlation −1.00 at 1 and at 3 epochs; with P −0.83). On wikipedia there is no loss to order.

**Limits.** One METIS partition per P (#25); six points on one graph; P and the share still move together in part. A3 is the controlled test.

## #29 — 2026-12-30 — tgbl_review: 1 epoch chosen; rule for its A2 (written before the run)

**Epoch count.** The extension of #27, `global`, validation part, n=3 seeds, raw lines `out/epochs/tgbl_review_e1_*.jsonl`:

| Epochs | MRR, historical neg. | MRR, random neg. |
|---|---|---|
| 1 | **0.315** | 0.238 |
| 3 | 0.297 | 0.296 |
| 10 | 0.174 | 0.242 |

By the rule of #26 (primary endpoint, within 1% of the best) tgbl_review uses **1** epoch, not 3. The two endpoints disagree: random negatives prefer 3. So A2 is run at 1 epoch (main) and at 3 (sensitivity), and a claim is made only where both give the same reading.
(`local_drop` at 1 epoch was still running when this was written; the choice does not use it.)

**A2 runs.** tgbl_review, `--split-ids`, train 70%, test 80–100%, corrected update, batch 256, seeds 0–2, P = 4, 32, 128, 512, 1536, output `out/a2c/`.
- 1 epoch: `global, local_train, local_drop, global_randdrop`.
- 3 epochs: `global, local_drop`.

**Rules.** Those of #24, with P=1536 as the largest P and historical-negative MRR as the primary endpoint:
1. Quality claim: `local_drop` ≥ 0.95 at P=1536. Seen before: 0.860 at P=4 with 3 epochs and the 80/20 split (#21), so it is expected to fail.
2. Cross-shard hypothesis: same-shard edges ≥ 0.95 and cross-shard edges < 0.95 at every P.
3. Dropped pairs: compare with `global_randdrop` where `local_drop` is below 0.95.
4. Against P: the order of the five ratios is compared with the order of the cross-shard share. If share and P rise together, this graph cannot separate them and says nothing about it.

## #30 — 2026-12-30 — A2 on tgbl_review: the rules of #29 pass, but the endpoint is below chance there

Runs as in #29, raw lines `out/a2c/*.jsonl`, full table by `.venv/bin/python scripts/a2_summary.py a2c`. Test part, n=3 seeds, split ids. Absolute scores, mean; ratio to `global` in brackets.

| Epochs | P | nodes/shard | cross-shard share, test (hist.) | hist. MRR local_drop | hist. MRR global_randdrop | random MRR local_drop | random MRR global_randdrop | random AUC local_drop |
|---|---|---|---|---|---|---|---|---|
| 1 | global | | | 0.308 | | 0.214 | | 0.675 |
| | 4 | 162806 | 67.7% (64.7%) | 0.290 (0.941) | (1.000) | (1.013) | (1.366) | 0.567 |
| | 32 | 20351 | 93.8% (93.0%) | 0.324 (1.053) | (1.108) | (0.617) | (0.303) | 0.508 |
| | 128 | 5088 | 98.1% (97.8%) | 0.329 (1.069) | (1.113) | (0.475) | (0.254) | 0.502 |
| | 512 | 1272 | 99.4% (99.3%) | 0.331 (1.076) | (1.114) | (0.467) | (0.247) | 0.501 |
| | 1536 | 424 | 99.8% (99.7%) | 0.330 (1.073) | (1.114) | (0.486) | (0.245) | 0.500 |
| 3 | global | | | 0.295 | | 0.265 | | 0.667 |
| | 4 | | | 0.270 (0.915) | not run | (0.710) | not run | 0.564 |
| | 32 | | | 0.266 (0.901) | | (0.608) | | 0.516 |
| | 128 | | | 0.282 (0.958) | | (0.555) | | 0.507 |
| | 512 | | | 0.290 (0.985) | | (0.539) | | 0.502 |
| | 1536 | | | 0.295 (1.001) | | (0.529) | | 0.501 |

**Reading by the rules in #29, as written.** Rule 1 passes at both epoch counts (1.073, 1.001 at P=1536). Rule 2 fails: cross-shard edges are at or above 0.95 from P=32 (1 epoch) and P=512 (3 epochs). Rule 4: share and P rise together, so this graph cannot separate them.

**These readings are void: the endpoint does not measure quality on this graph.** Chance level, from `scripts/chance_level.py` (no training; the untrained initial vectors agree within 0.01):

| Dataset | hist. MRR, chance: valid / test | hist. MRR, `global`: valid / test (epochs) | hist. AUC, `global`, test | test edges already seen in training |
|---|---|---|---|---|
| wikipedia | 0.407 / 0.398 | 0.507 / 0.423 (3) | 0.451 | 61.2% |
| reddit | 0.341 / 0.340 | 0.511 / 0.497 (1) | 0.676 | 84.3% |
| tgbl_review | 0.335 / 0.344 | 0.315 / 0.308 (1) | 0.395 | 0.1% |

- Chance is high because the lists are short (median 5, 8 and 7 negatives). On random negatives (100) it is 0.051.
- tgbl_review: `global` scores **below** chance. Almost no test edge repeats a training edge, while its historical negatives are the pairs the model was trained to rank high. Training pushes the score down, so a worse model scores better: `global_randdrop` with 12% of the pairs gives 0.343, which is chance.
- wikipedia: `global` is 0.025 above chance on the test part and its AUC is below 0.5. The 0.95 margin (0.402) is at chance, so the endpoint could not have failed there.
- reddit: usable, but the ratio hides the loss. At P=128 (1 epoch) the ratio is 0.774 and the part of `global`'s lead over chance that is kept is 28%.

**Earlier entries affected (historical-negative part only).**
- #18, #21: the 0.860 on tgbl_review compares two scores below chance. Withdrawn as evidence of loss; the random-negative values of the same runs (0.674) stand.
- #23: wikipedia's stable historical ratio says little. Random negatives at 3 / 10 / 30 epochs: 1.00 / 0.99 / 0.99.
- #27, #29: the epoch choice for tgbl_review picked the least trained model because it is closest to chance. Not valid. The choice for wikipedia rests on a weak endpoint too.
- #28: "holds on wikipedia" is not supported by the historical ratio.
- Not affected: the HPCC replacement values (#12–#17, #20), which use random negatives.

## #31 — 2026-12-30 — The same A2 runs on random negatives (post hoc; no new training)

Chosen after seeing the results, so this is exploratory until the author accepts the endpoint (plan, Decisions). Epoch counts by the rule of #26 applied to random-negative MRR of `global` on the validation part: wikipedia 1 / 3 / 10 / 30 = 0.404 / 0.569 / 0.624 / **0.637** (edge of the grid); reddit 0.682 / **0.713** / 0.697 / 0.604; tgbl_review 1 / 3 / 10 = 0.238 / **0.296** / 0.242. All these runs exist: `out/a2` (wikipedia, 30), `out/a2b` (reddit, 3), `out/a2c` (tgbl_review, 3).

Test part, random-negative MRR of `local_drop`, ratio to `global`; sample std at most 0.014; n=5, 5, 3.

| Dataset (epochs), global MRR | P | cross-shard share, test | local_drop | on same- / cross-shard edges | local_train | global_randdrop |
|---|---|---|---|---|---|---|
| wikipedia (30), 0.574 | 4 | 28.1% | 0.989 | 1.02 / 0.33 | 0.995 | 0.999 |
| | 8 | 34.7% | 0.986 | 1.02 / 0.34 | 0.991 | 1.000 |
| | 16 | 37.5% | 0.971 | 1.02 / 0.30 | 0.980 | 0.995 |
| | 32 | 39.8% | 0.952 | 1.01 / 0.29 | 0.967 | 0.995 |
| | 64 | 41.3% | **0.932** | 1.00 / 0.28 | 0.958 | 0.994 |
| | 128 | 44.5% | **0.902** | 1.00 / 0.23 | 0.933 | 0.992 |
| reddit (3), 0.687 | 4 | 17.6% | **0.936** | 0.99 / 0.15 | 0.960 | 0.995 |
| | 8 | 22.2% | **0.860** | 0.93 / 0.16 | 0.858 | 0.994 |
| | 16 | 34.0% | **0.799** | 0.97 / 0.12 | 0.789 | 0.985 |
| | 32 | 78.6% | **0.362** | 0.97 / 0.13 | 0.388 | 0.897 |
| | 64 | 57.3% | **0.610** | 1.04 / 0.11 | 0.631 | 0.955 |
| | 128 | 77.1% | **0.390** | 1.05 / 0.13 | 0.408 | 0.901 |
| tgbl_review (3), 0.265 | 4 | 67.7% | **0.710** | 1.25 / 0.34 | not run | not run |
| | 32 | 93.8% | **0.608** | 1.73 / 0.50 | | |
| | 128 | 98.1% | **0.555** | 1.63 / 0.52 | | |
| | 512 | 99.4% | **0.539** | 1.48 / 0.53 | | |
| | 1536 | 99.8% | **0.529** | 1.35 / 0.53 | | |

**What it shows.**
- The 0.95 margin is missed on all three graphs at the largest P: 0.902, 0.390, 0.529.
- Test edges inside a shard keep their quality (0.93 or more everywhere; 0.93 is reddit at P=8). Edges across shards keep 11–53%. This is the cross-shard hypothesis, now on all three graphs.
- On reddit the six ratios are in exactly the reverse order of the cross-shard share and not of P. On wikipedia and tgbl_review share and P rise together.
- wikipedia depends on training length: at 3 epochs the ratio is 1.00–1.05, because `local_drop` learns faster than an undertrained `global`. At 1 epoch on tgbl_review the P=4 ratio is 1.013 against 0.710 at 3 epochs, for a reason not established (`global_randdrop` beats `global` there, 1.366).
- On tgbl_review at 1 epoch and P ≥ 32, `global_randdrop` is close to or at chance (0.065 down to 0.052, chance 0.051): so few updates teach nothing, and dropped pairs cannot be separated from local negatives at that setting.

**Missing control, rule set now (written before the run).** `global_randdrop` on tgbl_review at 3 epochs, same P and seeds, output `out/a2c/tgbl_review_e3rd_s*.jsonl`. Read on random-negative MRR: if its ratio is at least 0.95 at a given P, having fewer pairs does not explain the loss there; if it is at or below `local_drop`, having fewer pairs is enough to explain the loss; in between, both contribute or it stays open.

## #32 — 2026-12-30 — Primary endpoint changed; rule for A3 (written before the run)

**Decision (author, 2026-12-30).** Primary endpoint is MRR on **random** negatives on all graphs. Historical negatives stay as a second endpoint on reddit only. The chance level is reported with both. The change was made after seeing the A2 results (#30, #31), and the paper must say so. The readings in #31 are now the A2 result; epochs are 30 / 3 / 3 (wikipedia / reddit / tgbl_review).

**Simulator.** New option `--move q1,q2,…`: a random share q of the nodes leaves its METIS shard for a uniformly random one (a new draw per seed; within a seed the moved sets are nested). q=0 gives the A2 result in every digit (reddit, P=4, 3 epochs, seed 0, `local_drop` and `global_randdrop`); q=100 is a fully random partition. 17 tests pass.

**A3 runs.** Train 70%, test 80–100%, corrected update, batch 256, seeds 0–4, P = 4, 16, 64, output `out/a3/`.
- reddit, 3 epochs, q = 0, 5, 10, 25, 50, 100: `global, local_drop, global_randdrop`.
- wikipedia, 30 epochs, q = 0, 10, 25, 50, 100: `global, local_drop`. The dropped-pairs control is left out for time; that part is read on reddit only.

**Rules** (ratio of `local_drop` to `global`, mean over seeds):
1. *Partition quality matters at fixed P*: at every P the ratio falls as q rises (rank correlation with q at most −0.9).
2. *P adds nothing beyond the cross-shard share*: for each pair of P, wherever the test-edge cross-shard shares overlap, the ratios at equal share (linear interpolation) differ by at most 0.05. If 1 and 2 both hold, the cross-shard share decides and shard size does not. If 2 fails, the size and sign of the largest difference are reported as the effect of P at a fixed share.
3. *Where the loss sits*: same-shard edges at least 0.95 and cross-shard edges below 0.95 at every point.
4. *Dropped pairs* (reddit): `global_randdrop` at least 0.95 means having fewer pairs does not explain the loss at that point.

Known in advance: the overall ratio is a weighted mean of rule 3's two parts, so if both are constant, rule 2 follows from arithmetic. The empirical content is whether they are constant across q and P; both are reported at every point.

**Also run:** `local_train` on tgbl_review at 3 epochs, P = 4, 128, 1536, seeds 0–2 (`out/a2c/tgbl_review_e3lt_s*.jsonl`), the last missing arm of A2. If its ratio is below 0.95, local negatives alone are enough to cause a loss there.

## #33 — 2026-12-30 — Dropped-pairs control on tgbl_review, 3 epochs: at large P having fewer pairs is enough to explain the loss

Runs as in #31, raw lines `out/a2c/tgbl_review_e3rd_s*.jsonl`. Random-negative MRR, ratio to `global` (0.265; chance 0.051), n=3 seeds, mean ± std.

| P | pairs kept | local_drop | global_randdrop | global_randdrop, absolute MRR / AUC | reading by the rule in #31 |
|---|---|---|---|---|---|
| 4 | 48.7% | 0.710 | 0.765 ± 0.002 | 0.202 / 0.673 | in between: open |
| 32 | 22.0% | 0.608 | 1.120 ± 0.006 | 0.296 / 0.677 | fewer pairs does not explain the loss |
| 128 | 15.9% | 0.555 | 0.813 ± 0.043 | 0.215 / 0.606 | in between: open |
| 512 | 13.2% | 0.539 | 0.467 ± 0.037 | 0.123 / 0.535 | fewer pairs is enough |
| 1536 | 12.0% | 0.529 | 0.366 ± 0.026 | 0.097 / 0.518 | fewer pairs is enough |

**The baseline is not monotone in the amount of training.** Global negatives, random-negative MRR on the test part, by pairs × epochs in units of the full pair set (values from this table and #30; learning-rate schedules differ): 0.22 → 0.065, 0.36 → 0.097, 0.40 → 0.123, 0.48 → 0.215, 0.49 → 0.292, 0.66 → 0.296, 1.0 → 0.214, 1.46 → 0.202, 3.0 → 0.265. Cause not established. So on this graph `global` at 3 epochs is not an upper bound, and a ratio to it depends on the amount of training.

**Consequence.** The tgbl_review loss at P ≥ 512 (#31) must not be put down to local negatives: too few updates alone do as much. It takes a run with the number of updates matched (more epochs for `local_drop`) to separate the two. Not run yet.

## #34 — 2026-12-30 — A3: at a fixed P, a worse cut costs quality; smaller shards do not

Runs as in #32, raw lines `out/a3/*.jsonl`, all points and rules by `.venv/bin/python scripts/a3_summary.py`. n=5 seeds, test part, random-negative MRR, ratio of `local_drop` to `global` (reddit 0.687, wikipedia 0.574, chance 0.051); in brackets the cross-shard share of the test edges.

| Nodes moved | reddit P=4 | P=16 | P=64 | wikipedia P=4 | P=16 | P=64 |
|---|---|---|---|---|---|---|
| 0% (METIS) | 0.936 (18%) | 0.799 (34%) | 0.610 (57%) | 0.989 (28%) | 0.971 (38%) | 0.932 (41%) |
| 5% | 0.895 (22%) | 0.750 (39%) | 0.569 (61%) | not run | | |
| 10% | 0.844 (27%) | 0.698 (43%) | 0.531 (64%) | 0.862 (37%) | 0.823 (47%) | 0.785 (51%) |
| 25% | 0.698 (40%) | 0.539 (59%) | 0.418 (75%) | 0.685 (49%) | 0.618 (61%) | 0.584 (65%) |
| 50% | 0.467 (60%) | 0.335 (78%) | 0.281 (88%) | 0.475 (63%) | 0.344 (79%) | 0.316 (83%) |
| 100% (random) | 0.290 (75%) | 0.169 (94%) | 0.187 (99%) | 0.285 (75%) | 0.115 (94%) | 0.091 (98%) |

Sample std at most 0.056 (largest at 10–50%, where the moved nodes differ by seed).

**Reading by the rules in #32.**
1. **Holds.** Rank correlation with q is −1.00 at every P on both graphs.
2. **Fails.** At an equal cross-shard share, *more* shards score *higher*. Largest differences: reddit 0.118 (P=64 over P=4), 0.069 (P=16 over P=4), 0.061 (P=64 over P=16); wikipedia 0.155, 0.123, 0.041. So the share alone does not fix the ratio, but the rest does not point to small shards as a cause of loss.
3. **Holds** at all 33 points: same-shard edges 0.96–1.14, cross-shard edges 0.04–0.33.
4. Dropped pairs, reddit: `global_randdrop` is at least 0.95 at P=4 up to q=50, at P=16 up to q=25, at P=64 only at q=0; below that it falls to 0.775 (P=64, q=100). Fewer pairs adds to the loss at heavy cuts and stays far above `local_drop` everywhere.

**Why cross-shard edges fail (from the same output).** Under `local_drop` a cross-shard positive beats a negative from another shard 49–53% of the time, i.e. chance (`global`: 42–94%), and beats a negative from the source's own shard only 6–34% of the time. Shards never exchange anything, so their embeddings are not comparable, and a node ranks its own shard first. With few shards more of the 100 negatives are in the source's shard, which fits P=4 scoring lowest on these edges (0.023–0.038 absolute, below chance).

**Post hoc: why rule 2 fails.** The edges METIS cuts are ones `global` is poor at too (cross-shard MRR of `global`, wikipedia P=4: 0.086 at q=0, 0.582 at q=100), so equal shares do not mean equal stakes. With the cross-shard part of `global`'s own MRR on the x-axis instead of the share, the differences between P shrink to at most 0.025 on wikipedia and 0.067 on reddit (P=64 still higher), and one minus that part gives the ratio to within −0.003 to +0.173 (wikipedia +0.022 to +0.075). Found after the results; it needs a test on another graph before it is claimed.

**Limits.** Two small graphs; one METIS partition per P; wikipedia has no dropped-pairs control. Moving nodes at random makes cuts that no real partitioner would make.

**For A4.** What is missing is a common frame across shards, not capacity or pairs inside a shard. The candidates are a small share of global negatives, cross-shard pairs, or repartitioning; the target is the cross-shard win rate, 50% today.

## #35 — 2026-12-30 — Last A2 arm: local negatives alone cause a loss on tgbl_review; rule for the matched-update run

`local_train` (all pairs kept, negatives from the source's shard) at 3 epochs, raw lines `out/a2c/tgbl_review_e3lt_s*.jsonl`, n=3, random-negative MRR, ratio to `global` (0.265):

| P | local_train | on same- / cross-shard edges | local_drop | global_randdrop |
|---|---|---|---|---|
| 4 | 0.561 ± 0.004 | 1.03 / 0.24 | 0.710 | 0.765 |
| 128 | 0.571 ± 0.006 | 2.16 / 0.53 | 0.555 | 0.813 |
| 1536 | 0.639 ± 0.003 | 2.39 / 0.63 | 0.529 | 0.366 |

**Reading by the rule in #32:** below 0.95 at every P, so local negatives alone are enough to cause a loss. At P=1536 having fewer pairs alone is also enough (#33). Both causes are present; how much each adds to `local_drop` is open. A2 is complete.

**Matched updates, rule written before the run.** tgbl_review, split ids, test part, seeds 0–2. Epochs are raised so that pairs × epochs is as for `global` at 3 epochs: P=4, 6 epochs (2.9); P=128, 19 (3.0); P=1536, 25 (3.0). `local_drop` at all three, `global_randdrop` at P=1536. Output `out/a2d/`. Ratio to `global` at 3 epochs:
- `local_drop` at least 0.95: too few updates caused the loss, and longer training removes it at no communication.
- within 0.05 of its 3-epoch value: the number of updates is not a cause.
- otherwise: both contribute, and the change is the part due to updates.
- `global_randdrop` at P=1536 shows whether repeating 12% of the pairs can replace the full set at all.

## #36 — 2026-12-30 — A4: options and rule (written before the runs, after one pilot seed)

**Options** (`--recover`), all on top of `local_drop`:
- `n<x>p<y>`: x% of the negatives are drawn from all nodes, and y% of the cross-shard pairs are kept.
- `r<R>`: R times per epoch the graph is cut again (METIS on renumbered nodes gives another cut); a round trains only the pairs that its cut keeps together.

**Volume.** Vectors moved per epoch over those `global` would read from other shards (one per cross-shard pair, one per remote negative, no caching or batching). Re-cutting counts both vectors of every node per round. `global` also writes its vectors back and re-cutting does not, so the figure for re-cutting is on the high side by about a factor of two.

**Pilot, already seen** (reddit, P=64, validation part, seed 0; MRR): `global` 0.713, `local_drop` 0.439, `n5p5` 0.293, `r1` 0.425 with cross-shard MRR 0.225 against 0.058. It was a check of the code; the grid below was widened to more rounds because of it.

**Runs.** reddit P=64 (3 epochs) and wikipedia P=128 (30 epochs), validation part, seeds 0–4: `global, local_drop`, and `n1p0, n5p0, n10p0, n0p1, n0p5, n0p10, n1p1, n5p5, n10p10, r1, r4, r16`. Output `out/a4/`.

**Rule.** Recovered share = (option − local_drop) / (global − local_drop), random-negative MRR, mean over seeds.
1. On each graph, the option with the highest validation MRR at a volume under 10% is chosen.
2. Only the chosen option is run on the test part. It is useful if it recovers at least half of the gap there.
3. It is then run on tgbl_review at P=1536 with the option chosen on reddit, without a new choice; the same limit applies.

## #37 — 2026-12-31 — Matched updates on tgbl_review: the loss is not a lack of training; it comes from locality

Rule in #35. Raw lines `out/a2d/*.jsonl`, n=3, test part, random-negative MRR, ratio to `global` at 3 epochs (0.265), paired by seed. Pairs × epochs is as for `global`.

| P | Arm | Epochs | Ratio | At 3 epochs | same- / cross-shard edges |
|---|---|---|---|---|---|
| 4 | local_drop | 6 | 0.706 ± 0.012 | 0.710 | 1.31 / 0.29 |
| 128 | local_drop | 19 | 0.481 ± 0.002 | 0.555 | 2.14 / 0.43 |
| 1536 | local_drop | 25 | 0.436 ± 0.001 | 0.529 | 2.36 / 0.43 |
| 1536 | global_randdrop | 25 | **1.007 ± 0.004** | 0.366 | 0.80 / 1.01 |

**Reading by the rule.**
- P=4: within 0.05, so the number of updates is not a cause.
- P=128 and 1536: the change is over 0.05 but *downwards*. The rule did not foresee this; its "both contribute" does not fit. More training makes `local_drop` worse, so a lack of updates is not what holds it back.
- `global_randdrop`: 12% of the pairs, chosen at random and repeated 25 times, replace the full set entirely.

**Corrects the reading in #33 and #35.** "Fewer pairs alone is enough to explain the loss at P ≥ 512" holds at 3 epochs only: it was a lack of updates, and at equal updates that arm has no loss. The loss of `local_drop` comes from locality: negatives from the own shard, and the pairs lost being exactly the cross-shard ones. These two are not separated here.

**Limits.** One graph, 3 seeds, one METIS partition per P. The epoch count of the reference was chosen for `global` on validation; `local_drop` at more epochs was run on the test part to answer a question of cause, not to pick a setting.

## #38 — 2026-12-31 — A4 on the validation part: no cheap option comes close; choices fixed for the test part

Options and rule in #36. Raw lines `out/a4/*_valid_s*.jsonl`, n=5, `scripts/a4_summary.py valid`. Random-negative MRR; "recovered" is the share of the gap between `local_drop` and `global`.

| Option | reddit P=64: volume | MRR | recovered | wikipedia P=128: volume | MRR | recovered |
|---|---|---|---|---|---|---|
| global | — | 0.712 | 1 | — | 0.639 | 1 |
| local_drop | 0 | 0.440 | 0 | 0 | 0.565 | 0 |
| n1p0 | 0.33% | 0.392 | −0.18 | 0.60% | 0.537 | −0.38 |
| n5p0 | 1.65% | 0.244 | −0.72 | 2.99% | 0.480 | −1.14 |
| n10p0 | 3.30% | 0.227 | −0.78 | 5.98% | 0.483 | −1.11 |
| n0p1 | 0.11% | 0.436 | −0.02 | 0.07% | 0.565 | +0.01 |
| n0p5 | 0.57% | 0.433 | −0.03 | 0.34% | 0.569 | +0.06 |
| n0p10 | 1.14% | 0.436 | −0.02 | 0.68% | **0.573** | **+0.10** |
| n1p1 | 0.45% | 0.395 | −0.17 | 0.67% | 0.541 | −0.32 |
| n5p5 | 2.36% | 0.293 | −0.54 | 3.41% | 0.522 | −0.58 |
| n10p10 | 4.99% | 0.289 | −0.56 | 6.99% | 0.550 | −0.20 |
| r1 | 0.17% | **0.480** | **+0.15** | 0.27% | 0.474 | −1.22 |
| r4 | 0.68% | 0.303 | −0.50 | 1.08% | 0.471 | −1.26 |
| r16 | 2.71% | 0.226 | −0.79 | 4.32% | 0.456 | −1.47 |

**Choice by rule 1:** reddit `r1`, wikipedia `n0p10`; tgbl_review gets `r1` by rule 3. The reddit choice is weak: `r1` minus `local_drop` is +0.040 with a standard deviation of 0.052 over seeds.

**Check that the negative result is not a bug** (reddit, seed 0, validation, `out/a4chk/`): `n100p100` must equal `global` in distribution, and does (MRR 0.706 against 0.713). In between: `n100p0` 0.509, `n50p50` 0.556, `n25p0` 0.295, `n0p100` 0.456. With all pairs dropped as in `local_drop`, MRR falls from 0.439 to 0.228 at 10% global negatives and then rises to 0.509 at 100%: the curve has a dip.

**MRR and AUC disagree on reddit** (seed 0, post hoc). A few global negatives raise AUC (`n1p0` 0.823, `r1` 0.844, `local_drop` 0.719, `global` 0.949) because cross-shard positives stop losing to nearly everything, while MRR falls because positives inside a shard no longer beat all foreign nodes (0.998 → 0.906 at `n5p0`). On wikipedia AUC falls too (0.814 → 0.737). The primary endpoint stays MRR; the paper must report both.

## #39 — 2026-12-31 — A4 on the test part: cheap communication does not recover the loss on any graph

Rule in #36, choices in #38. Raw lines `out/a4/*_test_s*.jsonl`, `scripts/a4_summary.py test`. Random-negative MRR.

| Graph | Option | n | Volume | global | local_drop | option | Ratio to `global` | Recovered |
|---|---|---|---|---|---|---|---|---|
| reddit P=64 | r1 | 5 | 0.17% | 0.687 | 0.419 | 0.461 | 0.67 (0.60–0.77) | 0.16 (−0.02 to 0.41) |
| wikipedia P=128 | n0p10 | 5 | 0.68% | 0.574 | 0.518 | 0.527 | 0.92 | 0.16 (0.11 to 0.21) |
| tgbl_review P=1536 | r1 | 3 | 0.41% | 0.265 | 0.140 | 0.142 | 0.54 | 0.02 (0.01 to 0.03) |

**Reading by the rule.** None recovers half of the gap, so no option tested here is useful by the rule. On reddit `r1` depends on the seed: two of five show no gain. `global` and `local_drop` on tgbl_review equal the runs of #31 for every seed, so the runs repeat exactly.

**AUC, post hoc** (`global` / `local_drop` / option): reddit 0.935 / 0.706 / 0.836, which is 57% of the gap (56% on validation, n=5); wikipedia 0.777 / 0.773 / 0.782, no gap to recover; tgbl_review 0.667 / 0.501 / 0.505. The reddit figure must be reported next to the MRR result.

**What this does not show.** That no cheap method works: the options are 12 simple ones, without caching, tuning of the learning rate, or alignment of the shards' embeddings after training. Epochs were those chosen for `global`.

## #40 — 2026-12-31 — A6: the engine can be tested on the Mac; setup and rule (written before any run)

**Why no cluster is needed here.** Quality depends on the number of ranks, not on the network. The engine runs under local MPI with up to 64–128 oversubscribed ranks, which covers the partition counts of A2 on the small graphs. Wisteria is still needed for tgbl_review at P=1536 and for anything about time.

**How the engine differs from the simulator** (read from `main.c`, `embed.c`, `walker.c`; not changed):
- negatives uniform over the shard's nodes, not frequency^0.75;
- pairs in one direction only (later node as centre, earlier as context), and only within an unbroken run on one rank;
- constant learning rate 0.025, updated pair by pair;
- walks start at random nodes of each rank, the same number per rank; one pass, so more training means more walks.

**Setup.** Engine sources copied unchanged to `out/a6/build` and compiled with the original flags. Same training edges (first 70%), same METIS shards as the simulator, walks of 11 nodes, window 5, 5 negatives, d=64, fused mode, `delta_t=0`. The reference is the engine at P=1 (all pairs, negatives from all nodes). Scored with the simulator's own evaluation; nodes the engine never saw get a small random vector, as in the simulator.
- Walks per node chosen from 10, 30, 100, 300 on validation at P=1, seed 0, by random-negative MRR, per graph; then fixed for all P.
- Test part, seeds 0–4: reddit P=4, 16, 32, 64; wikipedia P=4, 32, 128. `scripts/a6_engine.py`, output `out/a6/`.

**Rule.**
- Strict, from the plan: the engine's ratio to its own P=1 lies within the simulator's seed spread (mean ± 2 std) at every P. The differences above make a failure likely; the rule stays as it was.
- If it fails, the *numbers* come from the engine, and each claim is checked there by itself:
  - C1: the ratio is below 0.95 at the largest P on both graphs.
  - C2: at the largest P same-shard edges keep at least 0.90 of the quality and cross-shard edges less than 0.60.
  - C3: the ratios over P on reddit have the same order as in the simulator (4 > 16 > 64 > 32), including the drop at P=32.
- A claim that fails here is not made for the engine.

## #41 — 2026-12-31 — A6 on the small graphs: same scores as the simulator, but a weaker reference; the wikipedia loss does not carry over

Rule in #40. `scripts/a6_engine.py`, `scripts/a6_summary.py`; raw lines `out/a6/*_test.jsonl`, `*_ref.jsonl` (P=1 again, split by each P's shards; it repeats exactly). n=5, test part, random-negative MRR. Walks per node chosen on validation at P=1: 10 / 30 / 100 / 300 = 0.573 / 0.658 / **0.673** / 0.637 (reddit), 0.336 / 0.582 / **0.616** / 0.576 (wikipedia).

| Graph | P | MRR engine / simulator | Ratio engine | Ratio simulator | Engine, same- / cross-shard edges | Simulator, same |
|---|---|---|---|---|---|---|
| reddit | 1 | 0.649 / 0.687 | 1 | 1 | | |
| | 4 | 0.640 / 0.644 | 0.987 ± 0.020 | 0.936 ± 0.004 | 1.04 / 0.12 | 0.99 / 0.15 |
| | 16 | 0.555 / 0.549 | 0.855 ± 0.010 | 0.799 ± 0.003 | 1.02 / 0.11 | 0.97 / 0.12 |
| | 32 | 0.260 / 0.249 | 0.400 ± 0.006 | 0.362 ± 0.007 | 1.03 / 0.15 | 0.97 / 0.13 |
| | 64 | 0.420 / 0.419 | 0.647 ± 0.007 | 0.610 ± 0.004 | 1.07 / 0.10 | 1.04 / 0.11 |
| wikipedia | 1 | 0.536 / 0.574 | 1 | 1 | | |
| | 4 | 0.558 / 0.568 | 1.041 ± 0.001 | 0.989 ± 0.002 | 1.07 / 0.35 | 1.02 / 0.33 |
| | 32 | 0.546 / 0.547 | 1.019 ± 0.008 | 0.952 ± 0.004 | 1.08 / 0.31 | 1.01 / 0.29 |
| | 128 | 0.524 / 0.518 | 0.978 ± 0.005 | 0.902 ± 0.004 | 1.08 / 0.23 | 1.00 / 0.23 |

**Reading by the rule.**
- Strict: fails at all seven points; the engine's ratio is 0.04–0.08 higher. The numbers in the paper come from the engine.
- C1: holds on reddit (0.647), **fails on wikipedia** (0.978 at P=128). "The loss exceeds 5% on every graph" is not claimed for the engine.
- C2: holds on both graphs. The loss sits on test edges that cross shards; a cross-shard positive beats a foreign negative half of the time (0.48–0.50).
- C3: holds, including the drop at P=32.

**Where the difference comes from.** At P > 1 the two agree in absolute MRR within 0.011. The whole gap is in the reference: the engine at P=1 is 0.038 below the simulator's `global` on both graphs. The engine draws negatives uniformly and trains one direction, which may weaken it at P=1; which of the listed differences does it was not tested. So a ratio to `global` depends on how good the reference is, and the paper must give absolute scores next to it.

**Rule for tgbl_review (written before the run).** Split ids; P=1, 4, 32, 128 on the Mac; seeds 0–2; walks per node from 3, 10, 30 on validation at P=1, seed 0. Same three checks: C1 the ratio is below 0.95 at P=128; C2 same-shard at least 0.90 and cross-shard under 0.60; C3 order over P as in the simulator (4 > 32 > 128). P=1536 stays for Wisteria and is worth a job only if the trend here agrees with the simulator. If 30 walks is best the grid ends at its edge and this is said.

## #42 — 2026-12-31 — A6 on tgbl_review: the engine shows the same loss as the simulator up to P=128

Rule in #41. Split ids, raw lines `out/a6/tgbl_review_*.jsonl`, n=3, test part, random-negative MRR (chance 0.051). Walks per node on validation at P=1: 3 / 10 / 30 = 0.179 / 0.273 / **0.292**; 30 is the edge of the grid, so more walks might raise the reference further.

| P | MRR engine / simulator | Ratio engine | Ratio simulator | Engine, same- / cross-shard edges | Test edges cut |
|---|---|---|---|---|---|
| 1 | 0.260 / 0.265 | 1 | 1 | | |
| 4 | 0.187 / 0.188 | 0.718 ± 0.004 | 0.710 ± 0.011 | 1.36 / 0.31 | 67.7% |
| 32 | 0.165 / 0.161 | 0.634 ± 0.009 | 0.608 ± 0.014 | 1.81 / 0.53 | 93.8% |
| 128 | 0.149 / 0.147 | 0.571 ± 0.003 | 0.555 ± 0.002 | 1.68 / 0.54 | 98.1% |

**Reading by the rule.** C1 holds (0.571), C2 holds, C3 holds. The strict check passes at P=4 and 32 and fails at P=128 by a small margin (0.016 apart, simulator std 0.002). Absolute MRR agrees within 0.005 at every P, here also at P=1.

**A6 so far, all three graphs.** The engine confirms where the loss sits (cross-shard test edges, with a cross-shard positive at chance against foreign negatives) and its order over P. It confirms a loss above 5% on reddit from P=16 and on tgbl_review from P=4, and not on wikipedia up to P=128. P=1536 is open; the trend agrees, so by the rule a Wisteria job for it is justified.

## #43 — 2026-12-31 — Literature check for the outline; what can be claimed as new

The author put the P=1536 engine run on Wisteria aside and asked for the paper outline (plan, *Artifact structure and page budget*).

**Read** (five web searches, then the papers' text; "part" = not read in full):

| Paper | Relevant content | Read |
|---|---|---|
| Duong et al., *Parallel Computation of Graph Embeddings*, arXiv 1909.02977, 2019 | METIS subgraphs trained apart, 2–10 of them; their embedding spaces differ; aligned through shared anchor vertices (1% of the vertices on the largest graphs) by a linear map. Link prediction on Arxiv with DeepWalk, ROC 0.843 → 0.878 with alignment | part |
| Jeub et al., *Local2Global*, arXiv 2201.04729, 2022 | Overlapping patches trained apart, then aligned by group synchronization on the overlaps | part, partly through a summary |
| Huang and Lee, *Demystifying Distributed Training of Graph Neural Networks for Link Prediction*, arXiv 2506.20818, 2025 | GNN, static graphs, METIS, p ∈ {4, 8, 16}; lost structure and local negatives both hurt; SpLPG shares sparsified graphs | part |
| Kochsiek and Gemulla, PVLDB 15(3), doi 10.14778/3494124.3494144 | Static KGE; a static local sampling pool often hurts; repartitioning between epochs avoids large drops | part (#7) |
| Chen et al., *SPEED*, arXiv 2308.14129, 2023 | Memory-based temporal GNN, streaming edge partitioning, 2 and 4 parts in the count experiment, deleted edges named as information loss | part, partly through a summary |
| Zhang et al., *MemShare* (Effective and Efficient Distributed Temporal Graph Learning through Hotspot Memory Sharing), PVLDB 18, doi 10.14778/3746405.3746430 | Memory-based temporal GNN; reweights negatives from other partitions against local/global sampling bias | part |

**Known, so not claimable as new:** partition-local negatives can hurt; dropping cut edges loses information; parts trained apart end in different embedding spaces; repartitioning helps static KGE.

**Not found in these papers or searches:** quality reported separately for test edges inside a part and across parts; partition quality varied at a fixed P for skip-gram; temporal walk embedding from P=4 to over 100; a partitioner that saw test edges reported as leakage. A short search is not proof; the text says "we are not aware of" at most, and only after a full check.

**Gap this opens in our evidence.** Alignment through anchors is the published remedy for exactly the failure we report (#34), and none of the 12 options in A4 tries it. Without it the negative result (#39) invites an obvious objection.

**A second HPCC statement to check.** HPCC also says quality "holds at cluster scale", from historical-negative MRR 0.157 on tgbl_review at 384 ranks. Our version of that endpoint is below chance on this graph (#30). HPCC's version draws its negatives differently, and its chance level was not measured, so the statement is neither confirmed nor refuted here. The decision in #20 does not cover it.

## #44 — 2026-12-31 — A7, alignment through shared anchors: options and rule (written before any run)

The author chose to run the alignment baseline (G1 in the outline, #43) before drafting.

**Method**, after Duong et al. (arXiv 1909.02977) and Jeub et al. (arXiv 2201.04729), on top of `local_drop`:
- *Anchors:* the x% of nodes with the most training edges that cross shards. Every shard that trains a pair with an anchor keeps its own copy of it, starting from the same initial vector. The copies are trained apart; nothing is exchanged during training.
- *Pairs:* a pair trains in the shard of its non-anchor node if the other node is there or is an anchor. A pair of two anchors trains once, in a shard drawn at random. Negatives come from the shard's own nodes and its copies (copies weighted by how often they are trained there).
- *After training*, each shard is mapped into a common frame by its copies: `orth`, a rotation (Duong); `sim`, rotation, scale and shift (Jeub, without their group synchronization). The frame starts from the shard with the most anchor training and is refined five times as the weighted mean of the mapped copies. An anchor's final vector is that mean.
- *Control `none`:* the same training without the map; an anchor keeps the copy of its home shard. It separates the gain from copying anchors from the gain of alignment.

**Options.** x = 1, 5, 10%, each with `none`, `orth`, `sim`: nine per graph, three trainings per seed.

**Volume.** Every copy is sent once and returned once after training, divided by the full volume over all epochs (same reference as #36). `none` moves nothing. The memory for the copies and their edges is reported as extra nodes, not as volume.

**Runs.** As A4: reddit P=64 (3 epochs), wikipedia P=128 (30 epochs), seeds 0–4, validation part. Output `out/a7/`.

**Rule**, as in #36: per graph the option with the highest validation MRR at a volume under 10% is chosen and is the only one run on the test part; it is useful if it recovers at least half of the gap between `local_drop` and `global`. The option chosen on reddit is then run on tgbl_review at P=1536 without a new choice, and at P=128 as a second point, where the engine confirmed the simulator (#42). The gain is credited to alignment only for the part above `none` at the same x.

**What each outcome changes.** Useful on at least two of the three graphs: K5 becomes "twelve in-training repairs fail, alignment after training works", and §6 a positive result. Useful on none: K5 stands, now including the published remedy. Otherwise it is reported per graph.

## #45 — 2026-12-31 — A7: grid widened after one pilot run (written before the grid)

**Pilot, already seen** (reddit, P=64, validation, seed 0; MRR): x=0% equals `local_drop` in every digit (0.439). x=1%: `none` 0.533, `orth` 0.250, `sim` 0.240; `global` 0.713. Copying alone helped and the map hurt, which was not expected.

**Two choices in #44 could be unfair to alignment**, so both become options:
- *Final vector of an anchor:* `mean` over the mapped copies (Jeub et al. do this) or the mapped `home` copy (Duong et al. do not say which copy they keep). Rotating a shard leaves scores inside it unchanged only if its anchors keep their own copy.
- *Start of the copies:* `s`, all copies of an anchor start from the same vector (as in #44), or `i`, each copy starts from its own random vector, which is the published setting, where parts are trained independently. A shared start may itself give the shards a common frame.

**Grid.** x = 1, 5, 10%; start `s`, `i`; map `none`, `orth`, `sim`; final vector `home`, `mean`: 36 options per graph, 6 trainings per seed. Everything else, the rule and the runs are as in #44. The gain credited to alignment is the part above `none/home` at the same x and start. 36 options on 5 seeds can favour a lucky one on validation; the test part decides.

## #46 — 2026-12-31 — A7: choices made on validation; tgbl_review restarted in single precision

**Choice by the rule in #44, #45:** `a5s/none/home` on both small graphs (5% anchors copied, copies start equal, no map). Best validation MRR of 36 options; volume 0. Both graphs therefore choose the *control*, not an alignment.

**Restart, no result was seen.** Two tgbl_review runs in parallel needed more memory than this machine has (24 GB; 29 GB of swap in use, CPU at 9%) and were stopped after 1–2 hours with only `local_drop` at P=1536 finished. Partial files are kept in `out/a7_stopped/`. Cause: 5% anchors at P=1536 need 11.4M copies, 17.5 extra per node of the graph, 12.3 GB in double precision (seed 0, `count_copies`, not kept as a script).

**Change:** the copies on tgbl_review train in single precision (`--copy-dtype float32`), one P=1536 run at a time. `local_drop` and `global` stay in double precision. Check on reddit, test part, seeds 0–2: MRR 0.5406/0.5410/0.5517 in single against 0.5424/0.5428/0.5530 in double, lower by 0.0013–0.0018 each time, under 1% of the gap. The small graphs keep their double-precision values.

## #47 — 2026-12-31 — A7: alignment lowers MRR on both small graphs; copying anchors helps small graphs and hurts tgbl_review

Rule in #44, options in #45, choice and precision in #46. Raw lines `out/a7/`, `scripts/a7_summary.py [valid|test]`. Random-negative MRR; simulator.

**Validation, alignment** (n=5, 24 aligned options per graph). No aligned option beats `local_drop` in any seed on either graph (0 of 240 option-seed pairs), nor the same copies left unaligned. Best aligned: reddit `a1i/sim/home` 0.384 against 0.440 for `local_drop`; wikipedia `a1i/sim/home` 0.511 against 0.565. Alignment raises cross-shard MRR (reddit 0.062 → 0.297) and lowers same-shard MRR by more (0.899 → 0.489). AUC on reddit rises (0.720 → 0.856, 59% of the gap), so MRR and AUC disagree here as in #38.

**Validation, copies without a map.** An equal start of the copies does the work on reddit: 5% anchors recover 0.46 with an equal start and 0.05 with independent starts. On wikipedia 0.30 and 0.19.

**Test part**, `a5s/none/home` (5% anchors, equal start, no map), volume 0:

| Graph | n | global | local_drop | copies | Recovered | Same-shard: local_drop → copies | Cross-shard | AUC: global / local_drop / copies | Extra vectors per node | Pairs trained, against local_drop |
|---|---|---|---|---|---|---|---|---|---|---|
| reddit P=64 | 5 | 0.687 | 0.419 | 0.547 | +0.48 (0.45–0.50) | 0.899 → 0.822 | 0.062 → 0.342 | 0.935 / 0.706 / 0.832 | 3.1 | 2.2× |
| wikipedia P=128 | 5 | 0.574 | 0.518 | 0.538 | +0.36 (0.33–0.39) | 0.903 → 0.923 | 0.037 → 0.058 | 0.777 / 0.773 / 0.784 | 5.9 | 1.4× |
| tgbl_review P=128 | 3 | 0.265 | 0.147 | 0.127 | −0.16 (−0.17 to −0.15) | 0.604 → 0.421 | 0.138 → 0.122 | 0.667 / 0.507 / 0.523 | 5.4 | 4.1× |
| tgbl_review P=1536 | 3 | 0.265 | 0.140 | 0.099 | −0.33 (−0.33 to −0.32) | 0.497 → 0.271 | 0.139 → 0.098 | 0.667 / 0.501 / 0.501 | 17.5 | 5.2× |

**Reading by the rule.** Below half on all three graphs: not useful on any. K5 stands and now covers the published remedy on the two small graphs. Copying anchors is still the best repair found on the small graphs (A4: 0.16 on both).

**Bounds.** Alignment was not run on tgbl_review: the rule carried the reddit choice there, and that choice has no map. The alignment is our own implementation from the papers' descriptions, not the authors' code; Jeub et al.'s group synchronization is replaced by iterated averaging. Anchors were chosen by cross-shard degree only. Why copies hurt on tgbl_review was not tested; more shard-local training lowers MRR there (#37), and copies train 4–5 times the pairs, which fits but does not show it. Single precision on tgbl_review costs under 1% of the gap (#46).

## #48 — 2026-12-31 — arXiv v1 drafted; what the independent read changed

**Author's decisions (2026-12-31).** Sole author, as for the HPCC 2026 paper. Folder `arxiv/v1` holds the version submitted to arXiv; authors may be added later for a conference version. The author's earlier preprint (IEEEtran conference, arXiv:2612.39019) is the format reference. The author submits.

**Draft.** `arxiv/v1/main.tex`: 8 pages, 24 references, no undefined references, no overfull boxes; `main.tex`, `main.bbl`, `figs/`, `tabs/` alone build the same PDF. Figures and tables come from `scripts/fig_*.py` and `scripts/tab_all.py`, which read `out/`. Reference metadata was checked against Crossref, arXiv or USENIX pages, except `word2vec`, which is taken over from the HPCC bibliography.

**A reader who saw only the PDF** recomputed the ratios and recovered shares from the tables and found them consistent. The problems were in the wording. Changed after checking the raw data:
- *Cross-shard edges are not at chance everywhere.* Engine, absolute MRR: 0.027–0.091 on reddit, 0.028–0.035 on wikipedia, but 0.073 / 0.136 / 0.140 on tgbl-review (P=4 / 32 / 128; chance 0.051), although the true destination beats foreign negatives in only 49–54% of the cases. Reason not known.
- *Same-shard gains are partly an effect of the random negatives.* A same-shard destination beats foreign negatives in 87–100% of the cases, and at large P most random negatives are foreign. "Same-shard edges keep their quality" is about this ranking, not about ranking inside a shard, which was not measured.
- *The cut share does not rank graphs.* Engine: reddit 0.647 at 57% cut, tgbl-review 0.718 at 68%.
- *Shard size:* worded as "no sign that smaller shards cause a loss", because equal cut shares can stand for unequal parts of the MRR (#34).
- *Training length (#37):* the conclusion is limited to P=1536, the only point where `global_randdrop` was run at equal updates.
- *Repairs:* 48 options on each small graph, only two on tgbl-review; stated in the abstract.
- *reddit:* 0.400 at 32 ranks is stated next to 0.647 at 64 in the abstract and conclusion.

**New number: nodes not seen in training.** Share of test edges with at least one such node (70% training part, 80–100% test part): wikipedia 24.7%, reddit 4.2%, tgbl-review 33.8%. They keep a small random vector, METIS still assigns them a shard, and they count in all scores. Computed in the session, not kept as a script.

**Left open in the draft.** Three statements in red need the author's confirmation: code availability, funding (KAKENHI 24K14920, taken over from the HPCC paper) and the use of AI. The paper says only that the HPCC paper's 384-rank score was not repeated (#43).

## #49 — 2026-12-31 — Many METIS cuts per shard count: rule (written before the run)

**Why.** Every result so far uses one METIS partition per P (#25, #34). The author asked for more evidence in the draft; this is the weakest point that existing tools can close today. Moving nodes at random (#34) also made cuts that no partitioner would make.

**Runs.** `scripts/cuts.py`, output `out/cuts/`. Cut 0 is the partition used so far; cuts 1–9 come from METIS on randomly renumbered nodes (as `r1` in #36). Arm `local_drop`, settings as A2, test part, walks and initial vectors of seed 0, ratio to `global` of seed 0. reddit P = 8, 16, 32, 64, 128; wikipedia P = 32, 128. For tgbl-review only the cut shares are measured (P = 4, 32, 128, five cuts), without training. Cut 0 must repeat the A2 value of seed 0 in every digit.

**Rules.**
1. *Spread:* the standard deviation of the ratio over cuts is reported next to the one over seeds. If the value at P=32 on reddit lies outside the range of the other nine cuts, the dip in the sweep belongs to that cut and not to the number 32.
2. *Real cuts:* at each P where the test cut share varies by at least 5 points, the rank correlation of the ratio with the share is at most −0.9 → "a worse cut costs quality" holds for METIS cuts too. Weaker → reported as it is.
3. *Shard size:* reddit, all P together; at equal share (linear interpolation, where ranges overlap) larger P is lower by more than 0.05 → shard size matters after all.
4. *Advice in the paper:* the cut share of the validation edges (70–80%) predicts that of the test edges to within 5 points for every cut on every graph; otherwise the advice is reworded.

## #50 — 2026-12-31 — Many METIS cuts: quality follows the cut on reddit; the choice of the cut outweighs the seed

Runs of #49, complete (85 cuts). Source: `out/cuts/*.jsonl`, `scripts/fig_cuts.py` prints every number below. Simulated, one seed. Cut 0 repeats the A2 value of seed 0 in every digit wherever it was trained.

| Graph | P | cuts | test cut share | ratio, range | mean | std over cuts / seeds | rank corr. |
|---|---|---|---|---|---|---|---|
| reddit | 8 | 10 | 21.7–24.7% | 0.860–0.887 | 0.871 | 0.009 / 0.001 | −0.04 |
| reddit | 16 | 10 | 32.1–36.7% | 0.779–0.833 | 0.800 | 0.018 / 0.003 | −0.85 |
| reddit | 32 | 10 | 74.6–85.2% | 0.275–0.389 | 0.358 | 0.032 / 0.007 | −0.68 |
| reddit | 64 | 10 | 49.6–57.3% | 0.606–0.698 | 0.669 | 0.026 / 0.004 | −0.93 |
| reddit | 128 | 10 | 60.4–88.2% | 0.297–0.585 | 0.465 | 0.091 / 0.006 | −1.00 |
| wikipedia | 32 | 10 | 37.9–39.8% | 0.952–0.963 | 0.958 | 0.004 / 0.004 | −0.33 |
| wikipedia | 128 | 10 | 44.4–46.4% | 0.864–0.905 | 0.883 | 0.012 / 0.004 | −0.61 |
| tgbl-review | 4, 32, 128 | 5 each | 67.5–67.8, 93.7–93.9, 98.0–98.1% | not trained | | | |

**Rules.**
1. *Spread:* reported. The value at P=32 used so far (0.362) lies inside the range of the ten cuts, so the dip belongs to P=32 on this graph.
2. *Real cuts:* the share varies by ≥5 points at P=32, 64, 128. Met at 64 and 128, **not met at 32** (−0.68). Reported as it is.
3. *Shard size:* the ranges overlap only for P=32 and 128, at two cuts; larger P is higher by 0.035 and 0.015. No sign that shard size matters, on two points.
4. *Advice:* validation against test share: ≤3.3 points on reddit, ≤2.8 on tgbl-review, but up to 7.7 on wikipedia → **fails**, advice reworded. The training share is off by up to 32 points (wikipedia) and 31 (tgbl-review).

**Post hoc** (not in the rules): over all 50 reddit cuts the rank correlation is −0.99, partly between shard counts. Taking the cut with the lowest validation share instead of cut 0 raises the ratio from 0.606 to 0.698 at P=64 (0.23 of the gap; against the mean cut 0.09) and from 0.397 to 0.585 at P=128 (0.31; against the mean cut 0.22). Cut 0 is the worst of the ten at P=64 and the best of the ten at P=128 on wikipedia, so single-cut values in A2–A7 carry this uncertainty.

## #51 — 2026-12-31 — arXiv v1 extended to 10 pages; what the second independent read changed

**Author's decisions.** No statement on code availability, no AI-use statement, JSPS KAKENHI 24K14920 stays. More evidence and drawings wanted, without padding.

**Added:** `fig:protocol`, `fig:anchors` (drawings), `fig:length`, `fig:parts`, `fig:cuts`, `fig:arms`, `fig:trade`, `tab:wins`; AUC, seed spread and nodes per shard in `tab:abs`; read volume in `tab:repair`. All but `fig:cuts` (#50) come from runs already logged. Generators: `scripts/fig_{cuts,parts,arms,length,trade}.py`, `scripts/tab_all.py`.

**Corrections after an independent read of the PDF** (reader had only the paper):
- *Cause of the loss.* The draft credited local negatives alone. The 2×2 of #38 (reddit P=64, seed 0, validation) shows that dropping exactly the cross-shard pairs also costs 74% of the gap (0.706 → 0.509), local negatives alone 94% (→ 0.456). `global_randdrop` controls only for the number of pairs. Text, contribution and conclusion changed.
- *Training length on tgbl-review.* Three epochs favour `global`: at P=4 on validation the ratio is 0.72 at three epochs and 0.82 when each arm has its own best length, so more than a third of the loss there is due to the length. Now stated. Affects the reading of #33, #35, #37 on this graph.
- *wikipedia 98%* now carries the simulated 90% in abstract and introduction. Shard size: "no sign" in place of "do not". Repairs: 0.48 on the test part is given next to "none reaches half".
- *HPCC restatement:* the effect of the leaked test edges is 36 points with merged ids and 20 with separate ids; 67.4% is named as the value that replaces 87%.
- The third "evaluation choice" (a ratio without its reference) repeated §4.1 and was cut.

## #52 — 2026-12-31 — All figures of the arXiv version redrawn in greyscale

**Author's decision:** figures follow the rules for 研究会 manuscripts (`~/.claude/specs/REPORT.md` §3); the sync spec §9 now says so for every arXiv paper. Only the look changed: colours became greys, told apart by marker, line style, fill or hatch, in `scripts/exhibits.py` and the nine `scripts/fig_*.py`; the three TikZ drawings share one `\tikzset`. In `fig:loss` dashed lines now mark what is lost (was red); the caption says so. No number changed. Checked: R = G = B at every pixel of all pages.

## #53 — 2026-12-31 — Greyscale redraw (#52) undone; the figures are in colour again

**Author's decision:** the greyscale rule holds only for Japanese 研究会 manuscripts (`~/.claude/specs/REPORT.md` §3), not for arXiv papers. `main.tex`, the generators and the sync spec are back to their state before #52; every figure and page was compared pixel by pixel with the earlier coloured package. No number changed.

## #54 — 2026-12-31 — Title of the arXiv version changed

**Author's decision:** *The Quality Cost of Training Temporal Node Embeddings Without Cross-Shard Communication*, in place of *Where Communication-Free Partitioned Training Loses Quality: Temporal Walk Embedding from 4 to 128 Shards*. Reasons: the old title was long; "4 to 128" matched neither the engine on reddit (up to 64) nor the simulator (up to 1536); and walkers do move between ranks, only training exchanges nothing.

## #55 — 2026-12-31 — Statements about other work checked against the papers; body numbers checked against raw data

**Citations.** Each sentence that describes another work was compared with that paper's text. Not read in full: only the passages on the point at issue. Changed in `main.tex`:

| Work | Before | Now |
|---|---|---|
| PyTorch-BigGraph | trains on pairs of partitions in turn | each machine trains on one pair at a time (disjoint pairs run in parallel) |
| NOMAD | synchronizes vectors between machines | fetches the remote vectors a batch needs and sends updates back |
| SPEED | drops edges between partitions | drops only edges between non-central nodes in different partitions |
| temporal GNNs together | keep a memory or a network that is shared | train networks whose weights apply to every node |
| Zhu et al. (pitfalls) | test edges on the *training* side inflate scores | test edges in the *input graph at test time* do; training targets left in the graph lower quality |
| DGL-KE | reports no loss on Freebase | its authors state so for METIS over several machines (one of its measures, DistMult Hit@1, falls from 0.696 to 0.612 in their Table 7) |
| Duong et al., Local2Global (§VI) | our code "follows the papers' descriptions", "a rotation" | copies neither exactly; the differences are named; the map is orthogonal, so it can include a reflection (`embkg/partition_lp.py`, `align`) |

Confirmed without change: CTDNE, KnightKing, DistGER, TGL, DistTGL, MemShare, Kochsiek and Gemulla, Huang and Lee, PowerGraph, JODIE, EdgeBank, TGB, and the figures taken from the HPCC paper (2.5×, 384 ranks, 87–102%).

**Numbers.** Values in the text that no exhibit shows were recomputed from `out/`: engine edge groups, win shares, engine-simulator differences, historical-negative ratios, the 33 points of A3, per-seed recoveries, the aligned options, the trade-off values. All agree with the text. No number changed. Not recomputed today, compared with the log only: shares of unseen nodes, chance levels, the 2×2 of #38, the cut-choice gains.

## #56 — 2026-12-31 — Test edges with unseen nodes scored apart: rule (written before the run)

**Why.** Four of five simulated reviewers (ARS review of the arXiv version) name the same rival explanation: a node that never occurs in the training part keeps a random vector and gets an arbitrary shard. Such edges are 24.7% of the test edges on wikipedia and 33.8% on tgbl-review, but 4.2% on reddit. They could produce (a) the gap between the training and the test cut share, and (b) the low MRR of the unpartitioned run on the edges that METIS cuts on wikipedia, and so the small loss there.

**Runs.** `scripts/unseen.py`, output `out/unseen/`. Same walks, vectors, partitions and seeds as A2 (test part); no setting changes, only more scores are printed. The total MRR must repeat A2 in every printed digit. wikipedia P = 4, 128 and reddit P = 32, 64, five seeds each; tgbl-review: cut shares for P = 4, 32, 128, and seed 0 trained if time allows.

**Rules.** "Seen" = both nodes occur in the training part.
1. If the test cut share of the seen edges is within 10 points of the training cut share, the gap is due to new nodes, and the text says so. Otherwise both causes are named with their sizes.
2. The ratio of the seen edges alone is reported next to the overall ratio. If it differs by more than 0.03, the paper gives both.

## #57 — 2026-12-31 — Simulated review (ARS) of the arXiv version: what the existing runs answer, what the text now says

**Review.** Five simulated reviewers, one model family, so no independent opinions and no calibrated verdict. Decision by the skill's rule: major revision; 12 required and 13 suggested changes, none of which needs a new experiment if the claims are narrowed. Decision package and letter: `arxiv/review/`. The acronym check could not read LaTeX; the reviewer claim check was not run, the points used were checked against raw data instead.

**#56, result** (`scripts/unseen_summary.py`; every total repeats A2 in all printed digits).

| Graph | P | Cut: train / test / test, seen nodes / test, unseen | Ratio, all | Ratio, seen nodes only |
|---|---|---|---|---|
| wikipedia | 4 | 5.1 / 28.0 / 11.8 / 77.5% | 0.989 | 0.989 |
| wikipedia | 128 | 13.4 / 44.5 / 26.3 / 99.7% | 0.902 | 0.900 |
| reddit | 32 | 78.3 / 78.6 / 77.7 / 98.8% | 0.362 | 0.358 |
| reddit | 64 | 51.5 / 57.3 / 55.4 / 99.6% | 0.610 | 0.609 |
| tgbl-review | 4 | 37.1 / 67.7 / 60.7 / 81.5% | — | — |
| tgbl-review | 128 | 70.4 / 98.1 / 97.4 / 99.3% | — | — |

Rule 1: within 10 points only on reddit and on wikipedia at P=4; both causes are named. Rule 2: the ratio moves by less than 0.01, so new nodes do not explain the loss. On wikipedia P=4, `global` scores 0.20 on cut seen edges against 0.83 on uncut ones, so METIS does cut edges that are harder to predict (0.086 before was mostly new nodes).

**Shard size, second look at #34 (post hoc, `scripts/fig_cut.py`).** x = share of the `global` MRR that came from the cut edges. At equal x the curves for P = 4, 16, 64 lie within 0.03 on wikipedia; on reddit 4 and 16 within 0.03 and 64 higher by 0.03–0.07. Ratio minus (1 − x) over the 33 points: −0.003 to +0.173. The A2 runs at P = 32 and 128 fit. Exception: reddit P=8 lies 0.06 below the curve of P=4 and its same-shard edges keep 0.93. This replaces the caveat in #34 that equal cut shares may hide an effect of shard size.

**Lower bound (post hoc, `scripts/bound.py`).** Over all 90 METIS runs, engine and simulator, the ratio is above one minus the cut share of the validation edges, by 0.054 to 0.559.

**Re-cutting on reddit (#39).** The average of the ten cuts lies 0.16 of the gap above cut 0, as much as `r1` recovers. The gain may only come from leaving a bad cut.

**Historical negatives.** Counted from chance, shard-only keeps 0.59 (historical) and 0.58 (random) on reddit at P=64, but 0.07 and 0.31 at P=32. New table `tab:hist`.

**Text.** Abstract and conclusion rewritten; "no sign" of a shard-size effect replaced by the numbers above; both causes named with "one seed, reddit"; repairs "from one cut per graph"; four corrections of the HPCC figures and what remains of that paper; which shard a local negative comes from; reach of the small graphs; GraphVite and Cluster-GCN added (metadata from Crossref). Now 12 pages, 12 figures, 7 tables, 26 references. **Not done:** the reviewers' suggestion to narrow the title (the author chose it, #54) and to release code (author's decision). Experiments they ask for: plan, *For v2*.

## #58 — 2026-12-31 — Second read of the revised text against `out/`: corrections to #57 and to the draft

An independent check of all changed sentences. Seven points were right, confirmed against the raw data, and changed in the text:
- *tgbl-review, P=128, training length.* Runs exist (`out/a2c`, `out/a2d`, test part, n=3): `local_drop` reaches 0.384 / 0.555 / 0.481 of the three-epoch `global` after 1 / 3 / 19 epochs. The common length favours `global` at P=4 only; the caveat beside the 57% is gone.
- *"Nearly all of the loss on cross-shard edges"* holds on the engine. In the simulator, reddit P=8, same-shard edges carry 49% of the loss (13% at P=4 and 16).
- *Lower bound (#57):* holds for the 90 `local_drop` runs at the final settings, not for every METIS run in `out/` (old large-batch update, `local_train` at 30 epochs).
- *Repairs:* below one half on average; on reddit two of five seeds are at 0.501 and 0.502.
- *Unseen nodes* score 0.03 on wikipedia but 0.08–0.11 on reddit, so not "near chance" there.
- *Choosing the cut on wikipedia, P=128:* 0.879 against an average of 0.883, no gain. Cut 0, used everywhere else, is the best of the ten (0.905).

**#56, tgbl-review, seed 0, P=128** (finished after #57; total repeats A2). Ratio 0.555 on all test edges, 0.497 on those with seen nodes only (0.172 / 0.347), 0.937 on those with an unseen node (0.096 / 0.103). By rule 2 the text gives both: new nodes hide a part of the loss there. The P=4 part of this run was still going when the package was made.

## #59 — 2026-12-31 — The HPCC "87–102%" result is no longer mentioned in the arXiv version

**Author's decision,** replacing the one in #20 (restate it in the new paper): the paper does not mention that result. Removed: the section that corrected it, `tab:restate` and its generator block, and the sentences in abstract, introduction, contributions, related work and conclusion. The protocol figure and §VII-B keep the partitioner leak as a general warning, with our own runs only: `local_all` 0.765 and `local_train` 0.568 on tgbl-review with separate ids (`out/a1/tgbl_review_split_s*.jsonl`, n=3, old update, batch 4096, 80/20), 1–2 points on the two smaller graphs. Now 11 pages, 12 figures, 6 tables. No other number changed.

**Consequence.** The published range has no correction anywhere. The values that replace it stay in #12, #14, #15, #17, #18, #21.

## #60 — 2026-12-31 — Citation check of the arXiv version

ARS citation check, report in `arxiv/review/citation_check.md`: 40 in-text citations, 26 references, no orphans; metadata agree with Crossref, arXiv or USENIX; no retraction notice on Crossref. One sentence was wrong, on the remedy of Huang and Lee: each worker keeps the full neighbor lists of its own nodes, and the sparsified versions of the other subgraphs serve only for negatives. Corrected. Volume, pages and DOI added for EdgeBank and TGB, in place of their arXiv numbers. Two sentences shortened to keep 11 pages. No number changed.

## #61 — 2026-12-31 — Text of the arXiv version shortened from 11 to 10 pages

**Author's decision:** cut repetition, at most 10 pages. About 8,200 words became 6,900. All 12 figures and 6 tables, the abstract and every result stay; no number is new. Cut: repeated results in contributions, body and conclusion; overlap between scope, limitations and conclusion; text that repeated a table or caption. An independent comparison of both versions found eight places where a qualifier or a meaning was lost; all were restored.

**No longer in the text** (still in the log): reddit P=128 over epochs (0.289 → 0.235, #31); the count of 298,589 ids that occur on both sides (#9); MRR of edges with unseen nodes (0.03, 0.08–0.11, #57); random-drop at P=4 as a sentence (still in `tab:cause`).

**After #61, same day.** Page 10 had room, so what had been cut too far came back, until the page was full: the causes in the conclusion; the overlap of the two causes against Huang and Lee; that the cut share does not rank cuts that differ little; what cut and uncut edges lose; how to read the lower bound; the lower bound and the two evaluation choices as separate contributions (six again); the 298,589 shared ids; the coarse measure as a limit. 10 pages, no new number.

## #62 — 2026-12-31 — arXiv v1 submitted

Submitted by the author on the evening of 2026-12-31 (JST) with `arxiv/v1/arxiv-v1.zip` (10 pages, 12 figures, 6 tables; sha256 `101704069af9e036ab582c772d2147e9a35c02d0fad38961c8e74ec906022676`). The arXiv number is not known yet.

**arXiv's file check** called the files in `tabs/` unused. They are used: they are read through the macro `\tabinput`, and without them the paper does not compile. For v2, write the tables into `main.tex` or use plain `\input`.

**#56, last run** (tgbl-review, P=4, seed 0; total repeats A2): ratio 0.703 on all test edges, 0.665 on those with seen nodes only, 0.948 on those with an unseen node. Same direction as at P=128; the paper mentions only P=128.

## #63 — 2027-01-01 — arXiv v1 is public: arXiv:2612.50335

https://arxiv.org/abs/2612.50335, v1 dated 2026-12-31 12:07:19 UTC (21:07 JST), so it counts for December. Checked on the public page: title, author, comments (10 pages, 12 figures, 6 tables) and abstract equal `arxiv/v1/SUBMIT.md`. The PDF on arXiv was not compared with `main.pdf`. Category cs.DC only; `SUBMIT.md` had suggested cs.LG with cross-lists to cs.DC and cs.SI. License: arXiv non-exclusive. The DataCite DOI was still pending.

## #64 — 2027-01-02 — Author's decision: two lines; Track C added

**Decision,** replacing the order in #8 (Track A is the paper, Track B joins only past gate B0):
- **Line A:** Track A goes on as v2 of arXiv:2612.50335.
- **Line B/C:** a separate paper on node embedding in a graph database, continuing `dnp/kg`. Main question: how to keep embeddings usable at low cost while the graph grows (Track C, new). Track B becomes its optional extension; gate B0 is unchanged.
- Order: v2 item 1 first, then the pilot of Track C.

**Why separate.** Track A splits a fixed graph over space and compares with unpartitioned training; Track C changes the graph over time and compares with full retraining. Costs, platform and readers differ.

**State.** Nothing was run. The pilot is described in the plan; its limits (0.95 of full retraining, 25% of its pairs) are proposals the author has not confirmed.

**Prior work,** from one quick search, search summaries only, not read: STAG (arXiv 2309.15875) and InkStream (2309.11071) update GNN representations incrementally; 2109.10896 does so for knowledge-graph embeddings; FILDNE (1904.03423) wraps static methods. None of the results combined temporal-walk embedding, a graph database and vector-index updates. That is no proof of novelty.

**Viewer.** None of the experiments of Track A use Streamlit or Neo4j; no page reads `out/`. The results page noted in the plan is not built.
