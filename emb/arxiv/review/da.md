contract_role: da

## Dimension Scores

### D1: methodology_rigor
score: not_assessed

### D2: domain_accuracy
score: not_assessed

### D3: argumentative_coherence
score: block
trigger: "it is stated as general although the evidence covers a narrower set of conditions and neither the abstract nor the conclusion says so"
block_class: repairable

### D4: cross_disciplinary_relevance
score: not_assessed

### D5: writing_and_structure
score: not_assessed

### D6: venue_fit_and_contribution
score: not_assessed

## Review Body

criteria_binding_unavailable

Calibration status: `NOT_CALIBRATED`.

### Basis for the score

The block rests on M1: a causal claim in both the abstract and the conclusion comes from one graph, one shard count and one seed on validation data, and neither place says so. That meets the trigger I committed to. M2 to M8 weaken other headline claims, but none invalidates the paper alone, so the CRITICAL table is empty. The central measurement survives: shard-only training costs little on one graph and a great deal on two, and the engine shows it. Most of the repair is rewording and re-analysis of existing runs. No severity below rests on a field norm.

### What holds

The paper reports results that hurt its own earlier claims, separates engine from simulated numbers, and warns that a weak reference makes a loss look small. The abstract carries that warning for wikipedia. I do not hold these disclosed points against it.

### Strongest counter-argument

A scholar on the other side would say that the paper measures one obvious fact and then over-explains it. Shards that never exchange anything have unrelated coordinates, so a dot product across them carries almost no information. Once cross-shard edges are near chance and same-shard edges are unchanged, the total MRR must fall with the share of cut edges. "Quality follows the cut" is then close to arithmetic, not a second discovery.

The claims that go beyond this arithmetic are the weak ones. That smaller shards do no harm comes from a comparison the paper itself calls confounded, and from a metric that nearly stops testing ranking inside a shard as shards multiply. That global negatives and crossing pairs must return together comes from a single seed. That repairs fail comes from the worst of ten starting cuts on reddit, a training length tuned for the unpartitioned rival, and a pass mark missed by two points. On AUC, two of the repairs pass the same mark on reddit.

The magnitudes are also soft. With historical negatives on reddit, the measure first planned and one the paper calls usable there, the loss at 64 shards is 0.13 instead of 0.39. On tgbl-review, over a third of the four-shard loss comes from training length.

Finally, the explanations come from graphs of about ten thousand nodes, which need no distribution. On the only large graph the best repair does harm, and local negatives are worse than full shard-only training at four shards. The explanatory half of the paper may therefore not describe the systems it is written for.

### Minor points

1. "Quality follows the cut" is weak for real cuts of wikipedia, where the within-count correlations are only -0.33 and -0.61. The claim there rests on artificially degraded cuts. Evidence Anchor: text: "On wikipedia they lie within 2 points". Confidence: 5, direct reading. Remedy: wording alone.
2. On tgbl-review, `random-drop` scores 0.813 with 15.9% of the pairs and 0.366 with 12.0%. So sharp a fall is unexplained, and the locality conclusion at 1,536 shards is drawn from the anomalous row. The paper advises care but still writes "therefore". Evidence Anchor: table: Table V, `random-drop` at 3 epochs, P = 128 and P = 1536. Confidence: 4, arithmetic is clear but the cause is unknown. Remedy: wording settles the claim; explaining the jump needs new runs at intermediate pair shares.
3. The effect of the test-edge leak is measured only under `local-negatives`. No cell shows a leaked partition under the engine's own rule, so the leak's effect on what the engine does is unknown. Evidence Anchor: table: Table IV, column group "Test edges seen: yes", which has no SO entry. Confidence: 5, direct reading. Remedy: wording alone, or one small simulation.
4. The verdict on tgbl-review is given without any communicating system as a comparison and without running times, so the reader sees the cost but not what it buys. Evidence Anchor: text: "shard-only training is a poor choice for link prediction". Confidence: 4, argument structure. Remedy: wording alone, by limiting the verdict to quality against an unpartitioned run.
5. The engine stops at 64 ranks on reddit and no reason is given, although the simulated ratio at 128 is far lower (0.390). Evidence Anchor: text: "and up to 64 on reddit". Confidence: 5, direct reading. Remedy: one sentence of wording; an engine run at 128 would be stronger.

### Ignored alternative explanations

1. Nodes unseen in training, not METIS fitting its input, may produce most of the gap between training and test cut shares (M4).
2. The apparent advantage of more shards at an equal cut may come only from which edges are cut (M2).
3. The preserved score of same-shard edges may come from easy foreign negatives (M3).

### Missing stakeholder perspectives

Users whose task compares nodes only inside a shard are named and set aside by the paper. Users with graphs too large for one machine are the intended audience but are represented by one graph; because core claims depend on that premise, it is row M8.

### Observations (non-defects)

The near-arithmetic link between cut share and loss is useful to practitioners even if it is not surprising. Stating it as a simple prediction from the MRR carried by cut edges, then showing the residual, would make the contribution sharper and would expose any true shard-size effect.

#### CRITICAL

| # | Dimension | Issue Description | Evidence Anchor | Confidence | Suggested Remedy |
|---|---|---|---|---|---|

#### MAJOR

| # | Dimension | Issue Description | Evidence Anchor | Confidence | Suggested Remedy |
|---|---|---|---|---|---|
| M1 | Overgeneralization | The abstract and conclusion say, in a passage about both smaller graphs, that global negatives help only together with the crossing pairs. The direct test is reddit only, 64 shards, validation data, one seed. Wikipedia was only probed with small mixes of 1 to 10%. Both places also name local negatives as causing most of the loss but omit that dropping exactly the crossing pairs does so too (0.706 to 0.509, about three quarters of the loss), so the cause reads as one-sided. | text: "Global negatives restore quality only together with the pairs that cross shards." and "on the validation part and with one seed" | 5, direct comparison of claim and test | Wording alone settles it: name the graph, shard count and single seed, and give both causes equal standing. Keeping the general claim needs new runs on wikipedia, more seeds and test data. |
| M2 | Logic chain | "No sign that more shards lower it" rests mainly on degraded cuts compared at equal cut share. At an equal share, the few-shard partition has had more nodes moved at random, so it cuts more well-predicted edges. This favours many shards. The paper concedes that it could hide a "small" effect, but the observed advantage of up to 0.16 suggests that the bias is not small. Among real METIS cuts only two allow the comparison. The abstract and conclusion carry no such caveat. | text: "this could hide a small effect of shard size" and "They score up to 0.12 higher on reddit and 0.16 higher on wikipedia." | 4, reasoning from the described design | Re-analysis of existing runs should suffice: compare at an equal share of the `global` MRR carried by cut edges. Otherwise wording: state in the abstract that the test cannot exclude an effect. |
| M3 | Hidden assumption | The claim that same-shard edges lose nothing depends on the metric. With 100 random negatives and evenly spread destinations, only about 1.6 negatives at 64 shards and 0.8 at 128 come from the source's own shard. The comparison that does test in-shard ranking gets worse on reddit: wins fall from 90% to 83%, so errors rise from 10% to 17%. The paper calls this "little changes" and gives the easy-negative caveat only for the gain on tgbl-review. The same blind spot grows with the shard count and so also weakens the no-shard-size-effect claim. | table: Table III, reddit P = 64, same-shard edge, own-shard negatives, `global` against `shard-only` | 4, table values are exact but the negatives per shard are my estimate | Wording settles the scope: say that same-shard edges keep their MRR against random negatives. A claim about ranking inside a shard needs re-scoring of saved vectors with own-shard negatives, not new training if the vectors were kept. |
| M4 | Alternative explanation | The abstract's warning that training edges understate the cut by 30 points is explained by METIS being asked not to cut them. A rival fits as well: nodes absent from training occur in 24.7% of test edges on wikipedia and 33.8% on tgbl-review, the two graphs with the large gaps, but in only 4.2% on reddit, for which no such gap is reported. Such nodes have no training edges to guide METIS. They may also explain why `global` scores only 0.086 on the cut edges of wikipedia, and hence why that graph looks safe. The paper reports these shares but never connects them to either result. | text: "understate it by up to 32 points on wikipedia and 31 on tgbl-review" | 4, the pattern over three graphs is clear but the split is not reported | Re-analysis without new training: report cut share and MRR separately for test edges with and without unseen nodes. Wording alone can only add the rival explanation. The advice to use held-out edges survives either way. |
| M5 | Evidence gap | The 57% headline for tgbl-review is measured at one training length. The paper's own simulation at four shards shows that a common length chosen for `global` accounts for over a third of the loss (0.82 against 0.72). No length study was run at 128 shards, where longer local training is shown to hurt. The engine's walk count was also the largest tried, which could shift the reference the other way. The abstract and conclusion give 57% without either caveat, although wikipedia's 98% gets one. | text: "more than a third of the loss there is due to it" | 4, stated in the paper for P = 4 and inferred for P = 128 | Wording settles the presentation: add the length caveat beside the 57%. Knowing the size of the loss at 128 shards needs new runs with a length chosen for each rule. |
| M6 | Confirmation bias | The primary measure was changed after first results were seen. On reddit, the one graph where the original measure is called usable, it gives simulated ratios of 0.94, 0.70 and 0.87 against 0.80, 0.36 and 0.61 with random negatives. The loss at 64 shards is thus a third as large. The paper says only that this "confirms the loss". A high chance level (0.340) compresses such ratios and may explain the difference, but the paper neither says so nor gives absolute scores. The abstract does not mention that the size of the loss depends on the kind of negative. | text: "the simulated ratio is 0.94 at 16 shards, 0.70 at 32 and 0.87 at 64" | 4, numbers are exact but their cause is open | Reporting of existing results: give absolute and chance-corrected scores for both measures on reddit, and reword "confirms the loss" to cover direction only. No new training is needed. |
| M7 | Overgeneralization | The finding that no repair recovers half holds under conditions unfavourable to repairs. On reddit all options start from the worst of ten cuts, and all use the length best for `global`. The best option scores 0.48 with a seed range up to 0.50, so the miss is marginal. On AUC, two repairs recover more than half of the gap on reddit. Copies were not combined with a better cut. The harm on tgbl-review is shown for one setting transferred from reddit without a new choice. The body discloses most of this; the abstract and conclusion do not. | text: "this cut is the worst of the ten in" and "we did not tune the learning rate for them" | 4, conditions are stated in the paper but their net effect is unknown | Wording settles the claim as reported: name the metric, starting cut and shared length in the abstract, and describe 0.48 as near the bar. Claiming that such repairs fail in general needs new runs from a typical cut, with a length chosen per option. |
| M8 | Unsupported premise | The causal and repair claims assume that graphs of 9,227 and 10,984 nodes (72 and 172 nodes per shard in the repair tests) stand for the systems that need sharding. Such graphs fit in one process. The only graph closer to that use behaves differently: the best repair does harm, `local-negatives` is worse than `shard-only` at four shards, and 98% of test edges are cut at 128 shards, which leaves little for cut selection to gain. The closing advice to compare several cuts is supported by training results on reddit alone. | absence: Limitations (Section VII-C) — expected a statement that the two smaller graphs do not need distribution and may not represent graphs that do; checked abstract, introduction, Sections III to VII and conclusion | 4, clear from the reported sizes and results | Wording settles it if the limitation is stated and the advice is restricted to graphs whose cuts differ. Showing that the causes and advice carry over needs new experiments on at least one more large graph. |
