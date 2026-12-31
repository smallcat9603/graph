contract_role: methodology

## Dimension Scores

### D1: methodology_rigor
score: warn
trigger: "known implementation differences are listed but the effect of one or more is not bounded"

### D2: domain_accuracy
score: not_assessed

### D3: argumentative_coherence
score: warn
trigger: "a core claim is properly limited in the body but stated without that limit in the abstract or conclusion"

### D4: cross_disciplinary_relevance
score: not_assessed

### D5: writing_and_structure
score: not_assessed

### D6: venue_fit_and_contribution
score: not_assessed

## Review Body

criteria_binding_unavailable

Calibration status: `NOT_CALIBRATED`.

### Summary

The study combines an MPI engine, which measures the outcome, with a simulator, which manipulates single factors. The design suits the questions asked. The main effects on reddit and tgbl-review are large compared with the seed spread, and the arms are paired by seed. The central finding, that the loss is concentrated on cross-shard test edges, is well supported on all three graphs. The weaknesses lie mostly in how far the results are carried. Several limits stated openly in the body are missing from the abstract or the conclusion, and three confounds could be resolved largely by rescoring or a few targeted runs.

**Why D1 is `warn` and not `block`.** I checked the committed block conditions one by one. Two came close.

- *Measure change.* It is disclosed with its timing and a reason that does not depend on the outcome (the chance level). Reddit and one tgbl-review point are also shown under the old measure, including a contrary value. Coverage is incomplete (W7), but the headline conclusion is not left unexamined.
- *Single partition or single run.* The engine uses one partition per shard count. Partition spread is estimated in simulation for the two smaller graphs, and the reported losses on reddit and tgbl-review are far larger than the seed spread. The one-seed arm in Section V-C shows a drop of about 0.2, against seed deviations of about 0.004 to 0.007 in neighbouring results.

**Why D3 is `warn` and not `block`.** The causal arms do isolate their factors, and the body states the limits. The problem is that the abstract and conclusion drop those limits (W1, W2, W5).

**Internal arithmetic.** I recomputed the ratios in Table II, the recovered shares in Table VI, the option count (12 + 24 + 12 = 48), the cut-selection gains, the AUC recovery on reddit and the 0.051 chance level. All agree with the text within rounding.

**Statistical reporting.** Effect sizes: `MEETS` (ratios with absolute scores). Uncertainty: `PARTLY_MEETS` (W6, W8). Precision or power justification: `PARTLY_MEETS`; seed counts are given but not justified. Significance testing: `NOT_ASSESSED`, since none is used and none is needed for effects of this size.

### S1: Like-for-like scoring of edge groups
The unpartitioned run is scored on the same same-shard and cross-shard edges as the partitioned run. This removes the difference in difficulty between the groups from the per-group ratios and makes the localisation of the loss credible.
**Evidence Anchor**: text: Section III-C "the unpartitioned run is scored on the same two groups of edges"

### S2: Partition variance is measured separately from seed variance
Ten METIS cuts per shard count show a standard deviation of 0.091 over cuts against 0.006 over seeds on reddit at 128 shards. The paper says plainly that its seed error bars understate the uncertainty.
**Evidence Anchor**: figure: Fig. 7, left panel

### S3: A volume control for dropped pairs
The random-drop arm separates the number of lost pairs from their identity. The paper also states what this arm cannot show and adds the missing arm on reddit.
**Evidence Anchor**: figure: Fig. 9

### S4: Open handling of awkward facts
The change of primary measure, the errors in the earlier paper, the weak one-rank reference and the post hoc status of the cut-selection analysis are all disclosed.
**Evidence Anchor**: text: Section III-C "The primary measure was changed during the study."

### S5: Training length is tested as a rival explanation
The paper checks whether a length chosen for the unpartitioned rule explains the loss, and reports the graph on which it partly does.
**Evidence Anchor**: figure: Fig. 4

### W1: The attribution of the loss is broader and more one-sided in the abstract than in the evidence
**Severity**: Major
**Evidence Anchor**: text: Section V-C "to 0.509 when only the cross-shard pairs are dropped"
**Confidence**: 5 — ablation and factorial design

**Problem.** The statement that global negatives restore quality only together with the cross-shard pairs needs the arm with global negatives and exactly those pairs dropped. That arm was run on reddit only, at 64 shards, on validation data, with one seed and on one cut. The abstract and conclusion state the result for both smaller graphs.

The abstract also says that local negatives alone cause most of the loss while random dropping costs little. It omits that dropping exactly the cross-shard pairs also causes most of the loss. From the reported values, local negatives alone produce 0.250 of the 0.267 total drop (94%), and dropping the cross-shard pairs alone produces 0.197 (74%).

**Why it matters.** The two effects overlap heavily, so neither can be named as the main cause. A reader of the abstract would take negatives as the cause and pairs as secondary.

**Remedy.** Wording alone settles it: say that either change alone causes most of the loss, and limit the joint claim to reddit at 64 shards. To keep the claim for both graphs, new experiments are needed: the missing arm on wikipedia and on reddit at a second shard count, with the usual five seeds, on test data.

### W2: The tgbl-review headline includes a training-length effect that only the body mentions
**Severity**: Major
**Evidence Anchor**: text: Section IV-B "more than a third of the loss there is due to it"
**Confidence**: 5 — training-budget confounds

**Problem.** At four shards, giving each rule its own best length raises the simulated validation ratio from 0.72 to 0.82. The abstract, contribution 1 and the conclusion give 57% at 128 ranks without this caveat. The own-best-length comparison was not run at 128 shards. Table V shows that longer local training hurts there, so a shorter run might score higher. For the engine, 30 walks per node was the largest value tried and the best, so the engine reference may not have reached its best score either.

**Why it matters.** The headline mixes the cost of locality with the cost of a length chosen for the other arm. The size of that share at 128 shards is unknown.

**Remedy.** Wording is enough for honesty: add to the abstract or conclusion that the common length favors the unpartitioned run on this graph. To give the size of the locality cost at 128 shards, new experiments are needed: a short length sweep of shard-only at 128 shards, and one engine setting above 30 walks.

### W3: Engine and simulator disagree in the reference arm, and the cause was not tested
**Severity**: Major
**Evidence Anchor**: table: Table II, rows P=1 and wikipedia P=128
**Confidence**: 5 — validation of simulators against systems

**Problem.** The two implementations agree within 0.011 MRR when partitioned but differ by 0.038 without partitioning on the two smaller graphs. Every loss is measured against that reference. On wikipedia at 128 shards the absolute loss is 0.012 on the engine and 0.056 in simulation. Several differences are listed, and none was tested as the cause. The engine also scores higher at 4 ranks than at one. Section IV-B shows that short training can make partitioning look better than it is, so an under-trained one-rank engine is a plausible explanation that the paper does not examine.

**Why it matters.** All causal and repair results come from the simulator. On wikipedia they explain a loss that the engine barely shows.

**Remedy.** Wording can limit the damage: give wikipedia as "2% on the engine, 10% in simulation" and say that the simulated causes are not confirmed on the engine there. The abstract already gives both figures. Resolving it needs new, inexpensive experiments: run the simulator's unpartitioned rule with uniform negatives and with a constant learning rate, and run the one-rank engine with more walks on wikipedia.

### W4: Test edges with unseen nodes may drive the wikipedia result and the gap between training and test cuts
**Severity**: Major
**Evidence Anchor**: text: Section III-B "They count in all scores."
**Confidence**: 4 — evaluation design; the size of the effect must come from the author's data

**Problem.** Nodes absent from training have untrained random vectors, and their shard carries no information. They are part of 24.7% of the test edges on wikipedia and 33.8% on tgbl-review. No training rule can predict such edges well, yet many will be counted as cut.

Two explanations in the paper may therefore be partly cold-start effects:
- The unpartitioned rule reaches only 0.086 on the edges cut on wikipedia at four shards. The paper reads this as METIS cutting edges that are predicted poorly.
- Training edges understate the test cut by up to 32 points on wikipedia and 31 on tgbl-review. Training edges cannot contain unseen nodes, so part of this gap would exist for any partitioner. The paper attributes it to METIS having been asked not to cut those edges.

**Why it matters.** The apparent safety of wikipedia, and the reason given for the held-out check, may reflect the share of new nodes and not the quality of the cut. The advice to check held-out edges remains sensible either way.

**Remedy.** No new training is needed, but wording alone is not enough. Rescore the existing vectors and recompute the cut shares with unseen-node edges reported separately, then adjust the two explanations.

### W5: The finding of no shard-size effect rests on a comparison that is confounded
**Severity**: Major
**Evidence Anchor**: text: Section V-B "this could hide a small effect of shard size"
**Confidence**: 5 — confounding and absence-of-effect claims

**Problem.** The comparison at an equal cut share treats all cut edges as equal. The paper shows that they are not: on wikipedia at four shards, cut edges have an MRR of 0.086 and the others 0.764. At an equal cut share, larger shard counts score up to 0.16 higher, which shows that cut share does not hold the relevant quantity fixed. Among unmodified METIS cuts, only two allow the comparison. The body states this limit. The abstract, contribution 2 and the conclusion do not, and they also omit the range of 4 to 64 shards.

**Why it matters.** "No sign" is accurate as an observation, but readers will take it as evidence of no effect.

**Remedy.** Wording settles the overreach: add the range and the confound wherever the claim appears. A better test needs reanalysis but probably no new training: replace the cut share by the share of the unpartitioned MRR carried by cut edges, and compare shard counts at equal values of that quantity.

### W6: The repairs were tested on one cut per graph, and on reddit it is the worst of ten
**Severity**: Major
**Evidence Anchor**: text: Section VI-A "this cut is the worst of the ten in"
**Confidence**: 5 — partition-level replication

**Problem.** Two conclusions depend on this single cut.
- *The bar of one half.* The best repair recovers 0.48 on reddit, with 0.45 to 0.50 over seeds. This does not separate it clearly from 0.50, and the spread over cuts is unknown although Section V-A shows that cuts matter far more than seeds.
- *New partitions.* These recover 0.16 on average, with -0.02 to 0.41 over seeds. The cut-selection figures imply a mean ratio of about 0.67 over the ten cuts, against 0.606 for the cut used. Moving from this cut to an average one would thus recover about 0.16 by itself. The reported gain may only reflect leaving an unlucky cut.

**Why it matters.** The statement that no option recovers half is a main contribution, and it holds by 0.02 on one unfavorable partition.

**Remedy.** Wording can fix the claim: "on the one cut tested, none clearly recovers half", with the seed range in the text of the contribution. A general claim needs new experiments: run the two chosen options on several of the existing ten cuts, and compare new partitions with the average static cut.

### W7: Results under the originally planned measure are only partly given
**Severity**: Minor
**Evidence Anchor**: absence: Section VII-B — expected ratios under historical negatives for wikipedia, for the engine and for tgbl-review at 4 to 128 shards; checked Section III-C, Table II, Section VII-B and Section VII-C
**Confidence**: 5 — outcome switching

**Problem.** The reason for the change is sound, and the contrary value of 1.00 on tgbl-review at 1,536 shards is reported. However, no ratio is given for wikipedia, none for the engine, and only one shard count for tgbl-review. The abstract does not mention the change.

**Why it matters.** On tgbl-review the two measures lead to opposite readings, so readers should be able to see the whole comparison.

**Remedy.** No new training is needed. Add a small table with ratios, chance levels and all shard counts under both measures, by rescoring stored vectors where the values do not already exist. One clause in the abstract or introduction would complete the disclosure.

### W8: Table V reports no spread and contains an unexplained jump
**Severity**: Minor
**Evidence Anchor**: table: Table V, random-drop at 3 epochs
**Confidence**: 4 — reporting of replicated runs

**Problem.** Random-drop falls from 0.813 with 15.9% of the pairs to 0.366 with 12.0%, after rising from 0.765 with 48.7%. The text notes this, but no spread over the three seeds is shown. Tables III and IV also give no spread.

**Why it matters.** Such a jump suggests that three-epoch scores on tgbl-review are sensitive to the amount of training. That bears on every simulated ratio for this graph.

**Remedy.** Adding the seed spread to Tables III to V is a reporting change. Explaining the jump needs new experiments, for example random-drop at one or two kept shares between 12% and 16% and at more epochs.

### W9: Table III compares engine rows with a simulated reference
**Severity**: Minor
**Evidence Anchor**: table: Table III, engine rows
**Confidence**: 5 — cross-implementation comparison

**Problem.** The text compares the engine's 9% on reddit with 82% for the simulated unpartitioned rule. The engine's own one-rank values are not shown, although Section IV-A finds that the one-rank runs differ between the implementations.

**Why it matters.** The contrast here is too large to be reversed, but smaller ones, such as the 2 to 4 points inside a shard, could come from the implementation.

**Remedy.** Add one-rank engine rows by rescoring existing runs. If they are not available, a sentence naming the mixed reference is enough.

### W10: The claim that partitioner leakage hides most of a 49% loss holds only for the merged node numbers
**Severity**: Minor
**Evidence Anchor**: table: Table IV, columns with the original update
**Confidence**: 5 — recomputed from the table

**Problem.** With merged numbers, leakage raises the ratio from 51.0% to 86.8%, which hides 36 of 49 points. With the correct separate numbers, it raises the ratio from 56.8% to 76.5%, which hides 20 of 43 points, less than half. Both use the original flawed update and local negatives, not the engine's rule. No leaked-partition value is given for shard-only.

**Remedy.** Wording alone settles it: give the figure for separate numbers and name the training rule. A leaked-partition run with the corrected update and the shard-only rule would be a useful optional experiment.

### W11: The study cannot be repeated from the paper alone
**Severity**: Minor
**Evidence Anchor**: absence: whole manuscript — expected a code, configuration or data availability statement; checked Sections III to VIII, captions and acknowledgment
**Confidence**: 5 — reproducibility practice

**Problem.** No code or configuration is offered for the engine, the simulator or the repairs. Missing details include the METIS version, the scale of the initial vectors, the exact learning-rate schedule of the simulator, the shares of nodes moved in Fig. 8, the number of averaging rounds in the alignment, and the reason why reddit was not run at 128 ranks on the engine.

**Remedy.** No experiments are needed. Release the code and configurations with the preprint, or add a short table of settings.

### W12: The harm on tgbl-review is shown for a transferred setting only
**Severity**: Minor
**Evidence Anchor**: text: Section VI-B "This fits the result but does not prove the cause."
**Confidence**: 4 — tuning and transfer of configurations

**Problem.** The copy option was chosen on reddit and run on tgbl-review at the common length. It trains four to five times as many local pairs there, and more local training hurts on this graph. The harm may therefore come from over-training and not from the copies. The abstract says without qualification that the best repair does harm on the largest graph.

**Remedy.** Wording alone settles it: "the setting chosen on reddit lowers the MRR on tgbl-review". A run with the number of trained pairs held equal would test the cause, but it is a new experiment and optional.

### Fallacy check
- Confounding: found in W2, W4, W5 and W6.
- Selective reporting: no sign of it; unfavorable results are shown.
- Overfitting to test data: none found; the choices named in Section III-B use validation data, and the post hoc cut selection is labelled as such.
- Conclusions beyond the data: limited to the points in W1, W2, W5, W6, W10 and W12.

### Questions for the author
1. Which rank count was used to choose the number of engine walks per node?
2. How many seeds, and how many random draws of moved nodes, lie behind each point in Fig. 8?
3. What share of the cut test edges on wikipedia contains a node that is absent from training?

## Arithmetic Receipts

no_recomputable_statistics: checked the abstract, Sections III to VIII, Tables I to VI and all captions; there are no test statistics, p-values, degrees of freedom, or discrete-scale means with a stated analytic N
