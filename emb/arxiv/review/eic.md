contract_role: eic

## Dimension Scores

### D1: methodology_rigor
score: not_assessed

### D2: domain_accuracy
score: not_assessed

### D3: argumentative_coherence
score: not_assessed

### D4: cross_disciplinary_relevance
score: not_assessed

### D5: writing_and_structure
score: warn
trigger: "a relationship to earlier published work is stated but its consequence for the reader (what still stands and what does not) must be inferred"

### D6: venue_fit_and_contribution
score: warn
trigger: "known and new results are mixed in the contribution list, though the body lets a careful reader separate them"

## Review Body

criteria_binding_unavailable

**Calibration status**: `NOT_CALIBRATED`

**Seat and scope**: Journal-Fit Reviewer, reading as a senior scholar in distributed graph learning systems. No venue is bound, so outlet-specific fit is not assessed. Statistical detail is left to the methodology seat.

### Summary Assessment

The paper measures how much link-prediction quality is lost when skip-gram embeddings of temporal walks are trained shard by shard, with no exchange of vectors. It uses an MPI engine up to 128 ranks and a simulator that changes one factor at a time. The loss ranges from almost nothing to more than half. It sits on test edges that cross shards, follows the cut on two graphs, and is not recovered to the author's preset bar by any of 48 simulated repairs. The paper also corrects quality figures from the author's earlier paper.

The question is useful, the answer is stated early, and title, abstract, body and conclusion agree on the main numbers. The paper is unusually open about its limits. The measured cost map, the test of known remedies in one setting and the held-out check of the cut are worth publishing.

Three matters limit its value to a peer-reviewed readership. The mechanism and repair results come mainly from graphs of about ten thousand nodes. The partitioner, which the paper itself shows to be decisive, is fixed to METIS although the author has another. The negative headline on repairs was obtained from an unfavourable cut. The remaining points concern presentation and can be settled by rewriting.

### Basis for the Scores

**D5 is warn, not block.** The research question and answer can be found from the abstract, introduction and conclusion, headline values agree, exhibits define their conditions, and the earlier paper is summarised well enough to follow. The bound trigger rests on W4. W8 is a lesser contribution.

**D6 is warn, not block.** The main contribution is identifiable and supported. Section II-C names the closest work and says what is not claimed as new, and the abstract states the graphs, the method and the use of simulation. The bound trigger rests on W5; W6 also meets the Phase 1 warn condition on a title broader than the evidence. W1 to W3 limit the strength and reach of the contribution, but none meets a Phase 1 block condition, because the restrictions behind them are disclosed in the manuscript.

### Strengths

### S1: A clear question with a usable, graph-dependent answer
The three questions in the introduction map onto Sections IV to VI, and the conclusion answers each. Reporting that the cost runs from slight to severe is more useful than a single average.
**Evidence Anchor**: text: Sec. I "What does shard-only training cost as the number of shards grows?"

### S2: Engine and simulator are cross-checked and kept apart
Absolute scores are shown side by side, and the text explains why the ratios differ although the partitioned scores agree. This stops the favourable 98% figure from being read alone.
**Evidence Anchor**: table: Table II, engine and simulator MRR and ratio columns

### S3: The loss is located, not only measured
Splitting test edges by shard, and then single comparisons by the shard of the negative, turns an aggregate drop into an explanation a system designer can use.
**Evidence Anchor**: table: Table III, own and foreign columns for same-shard and cross-shard edges

### S4: The author corrects their own published figures openly
The original setting is rerun, matches the published values to within one point, and is then changed step by step. This is good practice and has value beyond this paper.
**Evidence Anchor**: table: Table IV, published and rerun columns

### S5: Negative results are reported against a bar set in advance
All options are shown, including the many that do harm, and the change of primary measure during the study is disclosed.
**Evidence Anchor**: text: Sec. VI-A "We had set the bar in advance"

### Weaknesses

### W1: The mechanism and repair findings rest on graphs too small to need distribution
**Severity**: Major
**Evidence Anchor**: table: Table I, Nodes column (9,227 and 10,984), read with Table II, Nodes per shard column (72 and 86 at P=128)
**Confidence**: 4 — familiar with the scale at which distributed embedding systems are used

The intended reader is someone whose graph must be split over many processes. The cut-quality study, the separation of causes and the selection of repairs use two graphs of about ten thousand nodes, with 72 to 172 nodes per shard at the larger shard counts. The manuscript does not say why results in this regime should inform that reader. The one larger graph departs from the pattern: the chosen copies do harm there, and local negatives with all pairs score below shard-only training at 4 shards. The reach is disclosed, but its consequence for significance is not discussed.

**Remedy**: Wording alone settles the preprint's obligation: say in the introduction and Section VII-C that the small graphs serve as controlled cases, and that contributions 2 to 4 are not established at the scale where distribution is needed. Wording cannot show that the findings transfer. That needs new experiments: the cut study on tgbl-review or, better, on one further large graph.

### W2: The partitioner decides the outcome, yet the author's own alternative is not measured
**Severity**: Major
**Evidence Anchor**: text: Sec. VII-C "Partitioners made for walks, such as the one in the earlier paper, may cut fewer pairs than METIS, and we did not measure them here."
**Confidence**: 4 — familiar with partitioning in graph systems

The paper's main explanatory result is that quality follows the cut. Every measured cost is therefore a cost under METIS, not of removing communication as such. The introduction says the engine shows what a user gets, but the limitations reveal that the earlier paper has a partitioner made for walks. A reader learns this only near the end and cannot tell which partitioner a user of that system would normally have, or which one produced the earlier figures corrected in Section IV-D.

**Remedy**: Wording alone settles the ambiguity: state in Section III-A which partitioners the earlier paper used, which one underlies Table IV, and why METIS was chosen here, and attach "with METIS cuts" to the engine headline. Whether the cost is lower with the walk-based partitioner needs new experiments. Computing its cut share on held-out edges would be a cheap first step; training on its cuts would answer the question.

### W3: The headline that no repair recovers half omits conditions that bear on it
**Severity**: Major
**Evidence Anchor**: text: Abstract "None of 48 options recovers half of the lost MRR on these two graphs" and Sec. VI-A "this cut is the worst of the ten"
**Confidence**: 4 — competence in judging claims against reported evidence

This sentence answers the third research question. Three facts in the body qualify it and are missing from the abstract, the contribution list and the conclusion. First, all options on reddit start from the worst of ten cuts. Second, choosing a better cut recovers part of the gap by itself, but is not counted among the options and was not combined with any of them. Third, two repairs recover more than half of the AUC gap on reddit. The best option also misses the bar narrowly, at 0.48 with a range of 0.45 to 0.50 over seeds. A reader of the abstract would conclude that the loss cannot be bought back, while the evidence shows only that single repairs, from one cut per graph and judged by MRR, fall short.

**Remedy**: Wording alone settles the overstatement: add "applied singly, from one cut per graph" and the AUC result to the abstract and conclusion. To answer the practical question, new experiments are needed: the chosen copies started from the cut selected on validation edges.

### W4: The correction does not say what remains of the earlier paper
**Severity**: Minor
**Evidence Anchor**: text: Sec. IV-D "They need three corrections." and "We repeated neither the timing runs of the earlier paper nor its single score at 384 ranks"
**Confidence**: 5 — editorial experience with corrections to published work

The replacement values are clear, but a reader who has not seen the earlier paper must work out the rest.
- The text announces three corrections, but a fourth, the merged user and product numbers, moves the final tgbl-review figure from 79.3% to 67.4%. It is described in Section III-B and is not in the list.
- The 384-rank score is only said not to have been repeated. Section VII-B finds its measure unusable on that graph, so the reader must infer that the score should no longer be relied on.
- The paper never says whether the earlier conclusion on quality still holds, or that the timing claims are unaffected, if that is so.
- The abstract attributes the correction to the partitioner alone and gives neither the old nor the new range. The conclusion does not mention the correction.

**Remedy**: Wording alone settles this. List four corrections. Add a short statement, or a small table, with three groups: replaced, no longer to be relied on, and not re-examined. Put the old and new ranges in the abstract and one sentence in the conclusion. If the earlier paper can still be amended, a pointer from it to this correction would help.

### W5: The contribution list does not mark what is confirmation and what is new
**Severity**: Minor
**Evidence Anchor**: text: Sec. II-C "Several effects of partitioned training are known, and we do not claim them as new."
**Confidence**: 4 — familiar with the cited work on partitioned embedding training

Section II-C credits earlier work with showing that lost graph information and local negatives both degrade link prediction, and that parts trained apart end up in different spaces. Contributions 2 and 3 then present closely related findings without this qualification. The stated difference from earlier work is that it does not tell users of walk-based temporal embedding what to expect, which is a difference of setting. The results also support sharper differences: the dependence on the cut at fixed shard count, and the finding that restoring either factor alone helps little. Section V-C does not return to the graph neural network study that it most resembles.

**Remedy**: Wording alone settles this. Mark each contribution as new or as confirmed in a new setting, and add two or three sentences in Section V-C on where the results agree with and go beyond that study.

### W6: The title is broader than the evidence
**Severity**: Minor
**Evidence Anchor**: text: Sec. VII-C "The study covers three graphs, one embedding method and one partitioner."
**Confidence**: 4 — competence in judging title and abstract against scope

"Temporal node embeddings" also covers the memory-based neural models that Section II-B sets apart as different in kind. The abstract gives the restriction to skip-gram on time-respecting walks, but the title is what is indexed and cited. The conclusion is adequately restricted on method.

**Remedy**: Wording alone settles this, for example by putting "walk-based" or "skip-gram" in the title. Covering other embedding methods would need new experiments, but is not necessary if the title is narrowed.

### W7: The most practical result is missing from the contributions, and its evidence base is not stated up front
**Severity**: Minor
**Evidence Anchor**: text: Sec. VII-A "hold out the latest edges, make several cuts, and keep the one that cuts the fewest held-out edges"
**Confidence**: 4 — editorial judgement of significance to practitioners

This procedure is what a system user is most likely to adopt. It appears in the abstract and conclusion but in none of the five contributions. The body says that the gain was examined after the results were seen, with one training seed, and that it helps where cuts differ, as on reddit. The abstract gives the advice without that limit.

**Remedy**: Wording alone settles the presentation: list the procedure as a contribution, separate the well-supported part (held-out edges estimate the test cut on all three graphs) from the less tested part (choosing among cuts raises quality), and say that the latter was seen on reddit. Recommending it generally would need new experiments, with several seeds and trained cuts on tgbl-review.

### W8: The right panel of Fig. 7 cannot support the graph-specific statements made from it
**Severity**: Minor
**Evidence Anchor**: figure: Fig. 7, right panel, where markers separate training from validation edges but not the three graphs
**Confidence**: 5 — direct inspection of the rendered figure

Section VII-A uses this panel for separate statements about wikipedia, tgbl-review and the other graphs. The markers do not show which point belongs to which graph, so the reader cannot check them. This exhibit supports the paper's main recommendation.

**Remedy**: Replotting existing data settles this: use one panel or one marker shape per graph, or add a small table of the largest gap per graph. No new experiments are needed.

### W9: The abstract is a dense list of results without a leading message
**Severity**: Minor
**Evidence Anchor**: text: Abstract "is 98\% of a one-rank run on wikipedia (90\% in simulation, against a stronger reference) and 57\% on tgbl-review"
**Confidence**: 5 — editorial experience

The abstract moves through many figures, two reference systems, different rank counts and changing subsets of graphs. "Cut", "METIS" and "local negatives" carry the argument but are explained only briefly or not at all. A reader from outside the subfield will struggle to extract the main message: the cost depends on the graph, is paid by cross-shard edges, and should be estimated from held-out edges.

**Remedy**: Wording alone settles this. Open the results with that one-sentence message, keep perhaps four numbers, define the cut in passing, and leave the reference-strength caveat to the introduction, provided the more cautious figure stays visible.

### Detailed Comments

**Journal fit.** Not assessed against any outlet. The topic would interest readers working on distributed graph learning and on the evaluation of temporal graph methods. The paper reports no running times, so readers from high-performance computing will see the cost side of the trade-off but not the benefit, apart from one cited slowdown figure.

**Originality.** The originality lies in measurement and synthesis rather than in a new method. That is a legitimate contribution if it is named as such.

**Significance.** If the results hold, designers should judge communication-free training by the cut on future edges and not by shard count. W1 and W2 determine how far this can be carried.

**Structural coherence.** The order of sections serves the questions. Section IV-D interrupts the line from where the loss sits to what decides it, and could be placed after Section V or VI, or given its own section.

**Conclusion.** It answers the three questions and repeats the caveat on the 98% figure. It should also carry the qualifications in W3 and the correction in W4.

### Questions for Authors

1. Which partitioner produced the earlier paper's published figures, and which would a user of that engine use by default?
2. Should readers still rely on the 384-rank score of the earlier paper?
3. Does the earlier paper's overall conclusion about quality still hold in your view?
4. Will the engine, the simulator and the corrected evaluation script be released? The manuscript has no availability statement, and one would be especially useful in a paper that corrects an evaluation script.

### Minor Issues

- In Fig. 1 the dropped pair is drawn dashed, while the caption mentions only solid and dotted lines and the legend shows lost items as a solid red line. Wording or a redraw suffices.
- "Shard", "rank", "part" and "partition" are used close together. One sentence in Section III-A stating that one rank owns one shard throughout, and that "part" also names the data splits, would help.
- In Fig. 11 the row labels "copies, home" and "copies, mean" need the text of Section VI-A to be understood. A short gloss in the caption would suffice.
