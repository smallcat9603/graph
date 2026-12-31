# Editorial Decision Package

`calibration_status: NOT_CALIBRATED`

`criteria_binding_unavailable`: all five cards disclose an unbound run. No venue target was resolved, so this package makes no statement about fit to any outlet.

The separate machine-readable roadmap and Schema 6 artifacts were not built; the tables below are the roadmap for this run.

# Part 1: Editorial Decision

## Manuscript Information

- **Title**: The Quality Cost of Training Temporal Node Embeddings Without Cross-Shard Communication
- **Manuscript ID**: not provided
- **Submission Date**: not provided
- **Decision Date**: 2026-12-31
- **Review Round**: Round 1

## Review Panel Provenance (#540/#740)

- **Typed artifact**: `review/panel-provenance.json`
- **Artifact SHA-256**: `e5ee68a45ca92a1b60311b5a538dd143a1d6973857839764877552d11865da00`
- **Panel ID**: `review-round-1`
- **Normalized manifest SHA-256**: `0620ae8a947cc7624dce4ec3f567112524a74ef51867204cb98ac6f39c0e846e`
- **Execution topology SHA-256**: `2e7050560ac24e0a451439a737a960b85de99dd415c00a45eb67e501b20c7080`
- **Fresh-context scope**: `within_panel_attempt_only`

| Seat | Role ID | Actor type | Context ID | Peer outputs visible | Model family | Provider | Human reviewer ID |
|---|---|---|---|---|---|---|---|
| EIC | eic | model | a1e88e16cc41ab9ae | false | claude-opus | anthropic | null |
| R1 | methodology | model | a6bc34df67386f54c | false | claude-opus | anthropic | null |
| R2 | domain | model | a7cf640a075dff9ea | false | claude-opus | anthropic | null |
| R3 | perspective | model | ac04cdd268b89982b | false | claude-opus | anthropic | null |
| DA | da | model | a1bb382f60e14c9f8 | false | claude-opus | anthropic | null |

| Provenance axis | Status |
|---|---|
| Role-separated | true |
| Within-panel invocation-context separation | true |
| Blind to peer outputs | true |
| Model-family distinct | false |
| Provider distinct | false |
| Human-reviewer distinct | false |

- **Binary independence claim**: Not computed. Role diversity proves only `role_separated`.
- **Correlated-error disclosure**: All model-executed review seats used one model family; role separation does not remove correlated-error risk.

## Sprint-Contract Result

| Dimension (priority) | Assessed scores from eligible seats | Verdict |
|---|---|---|
| D1 methodology_rigor (mandatory) | R1 warn | warn |
| D2 domain_accuracy (mandatory) | R2 warn | warn |
| D3 argumentative_coherence (mandatory) | DA block (repairable), R1 warn | block |
| D4 cross_disciplinary_relevance (high) | R3 warn | warn |
| D5 writing_and_structure (normal) | EIC warn | warn |
| D6 venue_fit_and_contribution (mandatory) | EIC warn | warn |

| Condition | Fired | Basis |
|---|---|---|
| F1 (severity 95) | false | No fatal block |
| F2 (90) | true | D3 has a block |
| F3 (70) | true | D1, D2, D3 and D6 are each warn or worse by majority of their eligible seats |
| F4 (60) | false | D4 is warn |
| F5 (40) | true | Every dimension is warn or worse |
| F0 (10) | false | No dimension passes |

F2 has the highest severity among the fired conditions and sets the decision.

dimension_verdicts: [D1=warn, D2=warn, D3=block, D4=warn, D5=warn, D6=warn]
fired_conditions: [F2, F3, F5]
da_critical_adjudications: []
editorial_decision=major_revision

## Decision

### Major Revision

## Blocking Issues (immutable source order)

| Transport ref | Blocking issue | Source reviewer(s) | Evidence anchor | Resolving roadmap item |
|---|---|---|---|---|
| R4 | A causal claim in the abstract and conclusion rests on one graph, one shard count and one seed, on validation data, and neither place says so (D3 block) | R1, DA | text: Section V-C "to 0.509 when only the cross-shard pairs are dropped" | R4 |
| R6 | Engine and simulator differ in the reference run, and the effect of the listed differences is not bounded (D1 trigger) | R1 | table: Table II, rows P=1 and wikipedia P=128 | R6 |
| R7 | Test edges with nodes unseen in training are pooled with the rest and may explain two effects credited to METIS | R1, R2, R3, DA | text: Sec. III-B "A node that does not occur in the training part still gets a shard from METIS and keeps a small random vector." | R7 |

## Reviewer Summary

The reports carry contract scores and per-finding confidence. They state no overall recommendation, and none is inferred here.

| Reviewer | Role | Recommendation | Confidence | Weaknesses | Questions | Minor issues |
|---|---|---|---|---|---|---|
| Journal-Fit Reviewer (EIC) | Senior scholar in distributed graph learning systems | Not stated | 4–5 per finding | 3 major, 6 minor | 4 | 3 |
| Reviewer 1 | Experimental design and statistics of machine-learning studies | Not stated | 4–5 per finding | 6 major, 6 minor | 3 | 0 |
| Reviewer 2 | Graph embedding and temporal link prediction | Not stated | 4 overall, 3–5 per finding | 3 major, 7 minor | 3 | 0 |
| Reviewer 3 | High-performance-computing engineer and user adviser | Not stated | 3–5 per finding | 1 major, 8 minor | 5 | 0 |
| Devil's Advocate | Fixed adversarial seat | N/A, findings only | 4–5 per finding | 0 critical, 8 major | 0 | 5 |

## Consensus Analysis

Counts cover the four non-DA seats. Silence is not agreement. A DA row is shown but never counted.

### Points of Agreement (Consensus)

**[CONSENSUS-4]**: None.

**[CONSENSUS-3]**: None. SC-11 is raised by three seats, but they differ on severity, so it is listed as a split.

The reports also share a positive view. EIC, R2 and R3 name the split of the loss by edge type as a strength, and R1 finds it well supported on all three graphs. All five credit the open reporting of the earlier paper's errors or of unfavourable results.

### Below the Consensus Bar

**[CORROBORATED]**

- SC-3 (EIC, R1; also DA M7): the repair claim omits that all options start from one cut per graph, on reddit the worst of ten, and that the miss is marginal.
- SC-10 (R1, R2; also DA M4): the gap between training and test cut shares may come from nodes unseen in training.
- SC-32 (R1; EIC in Question 4): no code, configuration or availability statement is given.
- SC-38 (R3; EIC in Detailed Comments): the quality loss is not set against the time saved.

**[SINGLE-REVIEWER], DA-corroborated.** The DA reports the same sub-claim. The DA is not an independent seat and does not change the count.

- SC-4 (EIC; DA M7): two repairs recover more than half of the AUC gap on reddit, and copies were not combined with a better cut; the headline omits both.
- SC-6 (R1 minor; DA M7 major): the harm on tgbl-review is shown only for a setting transferred from reddit.
- SC-7 (R1; DA M1): the attribution is one-sided, and the joint claim is wider than its test.
- SC-8 (R1; DA M5): the 57% on tgbl-review includes a training-length effect.
- SC-12 (R1; DA M2): "no sign" of a shard-size effect rests on a confounded comparison.
- SC-14 (R2; DA M6): the size of the loss depends on the type of negative, which the headline figures do not say.
- SC-24 (EIC minor; DA M8 major): the cut-selection advice is absent from the contributions, and its support from training results is limited to reddit.

**[SINGLE-REVIEWER]**

- EIC: SC-2 (cost under METIS only), SC-17 (what remains of the earlier paper), SC-18 (new against confirmed), SC-22 (title), SC-26 (Fig. 7), SC-27 (dense abstract).
- R1: SC-5 (new partitions may only reach an average cut), SC-9 (reference gap between engine and simulator), SC-15 (planned measure only partly reported), SC-29 (Table V), SC-30 (Table III), SC-31 (leakage claim).
- R2: SC-13 (definition of a local negative), SC-19 (closest work), SC-20 (remedy of Huang and Lee), SC-21 (contrast with Kochsiek and Gemulla), SC-23 (static vectors, time order), SC-33 (alignment setting), SC-34 (benchmark comparability), SC-35 (scoring function).
- R3: SC-16 (no go/no-go rule), SC-25 (cost of the three steps), SC-28 ("rank"), SC-36 (volume), SC-37 (memory per rank), SC-39 (which nodes lose), SC-40 (pooling vectors across shards).

One major finding comes from the DA alone and has no sub-claim number: M3, on ranking inside a shard (row R12). No seat disputes it.

### Points of Disagreement

**Disagreement 1 [SPLIT]: weight of the small graphs (SC-1)**
- **EIC view**: major. The mechanism and repair findings rest on graphs too small to need distribution (W1). The DA rates it major too (M8).
- **R3 view**: minor. The gap in scale is not stated, and wording settles it (W6).
- **Disagreement type**: severity. R1 and R2 are silent.
- **Editor's Resolution**: major stands, and the statement is required. A larger graph is not required.
- **Resolution Rationale**: contributions 2 to 4 depend on these graphs, and Section VII-C names three graphs but not the gap in scale. Both seats accept wording as sufficient for this version.

**Disagreement 2 [SPLIT]: weight of unseen nodes (SC-11)**
- **R1 and R2 view**: major. The low score of cut edges on wikipedia, and so its apparent safety, may be a cold-start effect. The DA rates it major too (M4).
- **R3 view**: minor. The same effect is described as a problem in reading the cut share, at confidence 3.
- **Disagreement type**: severity. EIC is silent. All three ask for the same re-analysis.
- **Editor's Resolution**: major stands.
- **Resolution Rationale**: the point concerns evaluation design and link-prediction protocol, the fields of R1 and R2. Section III-B gives shares of 24.7%, 4.2% and 33.8% and says that such edges "count in all scores", but the paper does not connect them to either effect.

No seat disputes that any finding exists, and no two seats ask for incompatible changes.

## Decision Rationale

The decision follows from the contract. The DA scored D3 as a repairable block, which fires F2 and gives Major Revision. The block rests on the claim that global negatives restore quality only together with the crossing pairs (R4). R1 raises the same point and scores D3 as warn. The manuscript confirms the core: Section V-C reports the test on reddit with 64 shards, on validation data and with one seed, while the abstract and conclusion place the claim in a passage on both smaller graphs.

A stricter decision is not supported. No seat declared a fatal block, the DA raised no critical issue, and R1 and the DA both state that the central measurement survives: the loss is small on one graph, large on two, and sits on edges across shards.

A milder decision is not available either. F3 fires independently, because D1, D2, D3 and D6 are each warn or worse. Clearing R4 alone would therefore not change the outcome. The D6 trigger is EIC W5, listed as S2, so that row matters for the next round although its severity is minor.

Two severity splits were resolved as major, on the evidence in the manuscript and, for unseen nodes, on the expertise of R1 and R2.

Most of the revision is narrower wording, because the body already states many of the limits that the abstract and conclusion omit. R7, R10 and R11 also need re-analysis of existing results. No required row needs new experiments, provided the claims are narrowed. New experiments are needed only to keep the broader claims.

---

# Part 2: Revision Roadmap

`R<n>` and `S<n>` are transport references in source order, not a ranking. Severity, anchor and confidence are copied from the driving finding, named first under Source.

## Required Revisions (Must Fix)

| Transport ref | Revision Item | Sub-Claim(s) | Severity | Evidence Anchor | Confidence | Source Reviewer | Obligation class | Cost scope | Bounded consequence |
|---|---|---|---|---|---|---|---|---|---|
| R1 | State that the two small graphs are controlled cases that need no distribution, and that transfer to larger graphs is untested. **Settled by wording**; showing transfer needs new experiments. | SC-1 | major | table: Table I, Nodes column (9,227 and 10,984), read with Table II, Nodes per shard column (72 and 86 at P=128) | 4 — scale of distributed embedding systems | EIC W1; R3 W6 (minor); DA M8 | must_fix | sentence: Sec. I, VII-C | claim_scope_unsupported: contributions 2–4 |
| R2 | Say which partitioners the earlier paper used, which one underlies Table IV and why METIS was chosen; attach "with METIS cuts" to the engine headline. **Settled by wording**; the cost under a walk-based partitioner needs new experiments. | SC-2 | major | text: Sec. VII-C "Partitioners made for walks, such as the one in the earlier paper, may cut fewer pairs than METIS, and we did not measure them here." | 4 — partitioning in graph systems | EIC W2 | must_fix | sentence: abstract, Sec. III-A, IV-D | claim_scope_unsupported: engine headline |
| R3 | Qualify the repair claim: options applied singly, one cut per graph (worst of ten on reddit), shared training length, judged by MRR, near miss at 0.48, AUC result, transferred setting on tgbl-review. **Settled by wording**; a general claim needs new experiments. | SC-3, SC-4, SC-5, SC-6 | major | text: Abstract "None of 48 options recovers half of the lost MRR on these two graphs" and Sec. VI-A "this cut is the worst of the ten" | 4 — claims against reported evidence | EIC W3; R1 W6, W12 (minor); DA M7 | must_fix | sentence: abstract, Sec. I, VI-B, VIII | claim_scope_unsupported: contribution 4 |
| R4 | Give both causes equal standing and limit the joint claim to reddit, 64 shards, validation data, one seed. **Settled by wording**; keeping it for both graphs needs new experiments. | SC-7 | major | text: Section V-C "to 0.509 when only the cross-shard pairs are dropped" | 5 — ablation and factorial design | R1 W1; DA M1 | must_fix | sentence: abstract, Sec. VIII | acceptance_criterion_unmet: D3, causal claim |
| R5 | Put the training-length caveat beside the 57% on tgbl-review. **Settled by wording**; the size of the effect at 128 shards needs new experiments. | SC-8 | major | text: Section IV-B "more than a third of the loss there is due to it" | 5 — training-budget confounds | R1 W2; DA M5 | must_fix | sentence: abstract, Sec. I, VIII | claim_scope_unsupported: tgbl-review headline |
| R6 | Say that the simulated causes are not confirmed on the engine for wikipedia, and name under-training of the one-rank engine as an unexamined explanation. **Wording limits the damage**; finding the cause needs new, small experiments. | SC-9 | major | table: Table II, rows P=1 and wikipedia P=128 | 5 — validation of simulators | R1 W3 | must_fix | section: Sec. IV-A, V | evidence_gap_remains: simulator as evidence for the engine |
| R7 | Report ratio, cut share and the training-against-test comparison separately for test edges with and without unseen nodes, then adjust the two explanations. **Needs re-analysis of existing results**; wording alone does not settle it. | SC-10, SC-11 | major | text: Section III-B "They count in all scores." | 4 — evaluation design; effect size must come from the author's data | R1 W4; R2 W1; R3 W5 (minor); DA M4 | must_fix | re_analysis: Sec. IV-C, V-B, VII-A | evidence_gap_remains: explanations by METIS |
| R8 | Add the range of 4 to 64 shards and the confound wherever "no sign" of a shard-size effect appears, and note that "quality follows the cut" is weak for real cuts of wikipedia. **Settled by wording**; a better test needs re-analysis of existing runs. | SC-12 | major | text: Section V-B "this could hide a small effect of shard size" | 5 — confounding and absence-of-effect claims | R1 W5; DA M2, minor point 1 | must_fix | sentence: abstract, Sec. I, VIII | claim_scope_unsupported: contribution 2 |
| R9 | State from which shard negatives are drawn for a cross-shard pair, and limit the local-negatives claim to that rule. **Settled by wording**; a claim for local negatives in general needs a new simulated arm. | SC-13 | major | text: Sec. III-A "keeps all pairs but draws negatives from the shard" | 4 — partitioned embedding training; rule inferred | R2 W2 | must_fix | sentence: abstract, Sec. III-A, V-C | claim_scope_unsupported: contribution 3 |
| R10 | Name random negatives with the headline figures, say that the loss is smaller with historical ones, and tabulate both measures with chance levels. **Wording for the claim, re-analysis (rescoring) for the table**; no new training. | SC-14, SC-15 | major | text: Sec. VII-B "On reddit the measure is usable, and it confirms the loss" | 4 — both cited evaluation protocols | R2 W3; R1 W7 (minor); DA M6 | must_fix | re_analysis: abstract, Sec. VII-B, VIII | interpretive_ambiguity_remains: size of the loss |
| R11 | Say plainly that the three steps choose a cut but do not decide whether to partition; define "safe" and add a cautious estimate with one worked decision. **Settled by wording and re-analysis of existing numbers.** | SC-16 | major | text: Sec. VII-A "The one-rank engine reaches an MRR of only" | 4 — such run decisions are daily work | R3 W1 | must_fix | section: Sec. VII-A | acceptance_criterion_unmet: D4, usable guidance |
| R12 | Say that same-shard edges keep their MRR against random negatives, and report the drop from 90% to 83% on reddit as a loss inside the shard. **Settled by wording**; a claim on in-shard ranking needs rescoring with own-shard negatives. | — | major | table: Table III, reddit P = 64, same-shard edge, own-shard negatives, `global` against `shard-only` | 4 — table values exact, negatives per shard estimated | DA M3 | must_fix | sentence: Sec. IV-C | claim_scope_unsupported: "lose nothing" |

### Required Item Details

**R1: Reach of the small graphs**
- **Problem**: The cut study, the separation of causes and the choice of repairs use graphs of about ten thousand nodes. The one larger graph behaves differently.
- **Source**: EIC W1; R3 W6; DA M8.
- **Requirement**: Name the intended user, describe the small graphs as controlled cases with a reference, and state in the introduction and Section VII-C that contributions 2 to 4 are not established at the scale where distribution is needed.
- **Acceptance criteria**: Both places state the gap in scale and that transfer is untested.

**R2: Partitioner behind the figures**
- **Problem**: The paper shows that the cut decides the cost, but every measured cost is under METIS. The walk-based partitioner of the earlier paper appears only in the limitations.
- **Source**: EIC W2.
- **Requirement**: Clarify the partitioners in Sections III-A and IV-D and qualify the headline. Computing the cut share of the walk-based partitioner on held-out edges is an optional first step.
- **Acceptance criteria**: A reader can tell which partitioner produced each set of figures, and the engine headline names METIS.

**R3: Scope of the repair result**
- **Problem**: The best option misses the bar by 0.02, with a seed range up to 0.50, from the worst of ten cuts. The 0.16 from new partitions may only reflect a return to an average cut. Contribution 4 already says that the best option comes close; the other conditions are missing from the abstract, contribution list and conclusion.
- **Source**: EIC W3; R1 W6 and W12; DA M7.
- **Requirement**: Add the conditions, the seed range and the AUC result, and write that the setting chosen on reddit lowers the MRR on tgbl-review. Add the average-cut explanation to Section VI-B.
- **Acceptance criteria**: Abstract, contribution 4 and conclusion name the single cut, the measure and the near miss, and make no claim about repairs in general.

**R4: Attribution of the loss**
- **Problem**: Local negatives alone cause 94% of the total drop, and dropping the crossing pairs alone causes 74% (R1's arithmetic). The abstract and conclusion name only the first and extend the joint claim to both graphs.
- **Source**: R1 W1; DA M1.
- **Requirement**: State that either change alone causes most of the loss on reddit, and give the conditions of the joint test.
- **Acceptance criteria**: The abstract and conclusion name both causes and restrict the joint claim to its graph, shard count, data part and seed count.

**R5: Training length on tgbl-review**
- **Problem**: At four shards, own best lengths raise the simulated ratio from 0.72 to 0.82. No such comparison exists at 128 shards, and 30 engine walks was both the largest and the best value tried.
- **Source**: R1 W2; DA M5.
- **Requirement**: Say beside the 57% that the common length favours the unpartitioned run and that the share at 128 shards is unknown.
- **Acceptance criteria**: The caveat stands wherever the 57% is a headline.

**R6: Engine and simulator references**
- **Problem**: The one-rank runs differ by 0.038 MRR on the two smaller graphs, and the cause was not tested. On wikipedia at 128 shards the loss is 0.012 on the engine and 0.056 in simulation.
- **Source**: R1 W3.
- **Requirement**: Limit the simulated explanations for wikipedia and discuss under-training as a candidate cause. R1 suggests three small runs: the simulator with uniform negatives, the simulator with a constant rate, and more walks for the one-rank engine.
- **Acceptance criteria**: The text says which simulated findings the engine does not confirm, or reports the test of the cause.

**R7: Test edges with unseen nodes**
- **Problem**: Such edges make up 24.7% of the test edges on wikipedia, 4.2% on reddit and 33.8% on tgbl-review. They may explain the gap between training and test cut shares and the low score of cut edges on wikipedia.
- **Source**: R1 W4; R2 W1; R3 W5; DA M4.
- **Requirement**: Rescore stored vectors and recompute the cut shares for the two groups. If the vectors no longer exist, name the rival explanation and say that it was not tested.
- **Acceptance criteria**: Both explanations are supported by, or corrected with, values that separate the two groups of edges.

**R8: Shard size and the cut**
- **Problem**: At an equal cut share, cut edges carry unequal parts of the MRR. The advantage of up to 0.16 for more shards suggests that this bias is not small. For real cuts of wikipedia the correlations are only -0.33 and -0.61.
- **Source**: R1 W5; DA M2 and minor point 1.
- **Requirement**: Carry the range and the limit into the abstract, contribution 2 and conclusion. The better test compares shard counts at an equal share of the `global` MRR carried by cut edges.
- **Acceptance criteria**: Every statement of "no sign" gives the range and says that an effect cannot be excluded, or cites the better test.

**R9: Definition of a local negative**
- **Problem**: For a cross-shard pair, "the shard" is ambiguous. If it is the shard of the first node, the rule differs from that of PyTorch-BigGraph and may be harmful in itself.
- **Source**: R2 W2, Question 2.
- **Requirement**: Define the rule in Section III-A and limit the claim to it.
- **Acceptance criteria**: Section III-A names the shard, and the abstract and contribution 3 do not speak for local negatives in general.

**R10: Dependence on the type of negative**
- **Problem**: On reddit the ratios are 0.94, 0.70 and 0.87 with historical negatives against 0.80, 0.36 and 0.61 with random ones. The text says only that this "confirms the loss". No historical ratio is given for wikipedia or the engine, and only one for tgbl-review.
- **Source**: R2 W3; R1 W7; DA M6.
- **Requirement**: Name random negatives in the abstract and conclusion, restrict "confirms" to the direction, and add a table with absolute scores, ratios and chance levels under both measures. R2 suggests a fixed-size mixed list as an alternative.
- **Acceptance criteria**: The headline names the type of negative, and one table lets the reader compare both measures.

**R11: When shard-only training is safe**
- **Problem**: The section names no tolerated loss or cut share, and its account of wikipedia uses the unpartitioned run that such a user wants to avoid.
- **Source**: R3 W1.
- **Requirement**: State the limit of the three steps. R3 proposes one minus the cut share as a rough lower estimate of the ratio, to be confirmed over the existing cuts and presented as loose on wikipedia and nearly empty on tgbl-review.
- **Acceptance criteria**: Section VII-A separates choosing a cut from deciding to partition and gives one worked decision, or says that no such rule can be given.

**R12: Ranking inside a shard**
- **Problem**: With 100 random negatives, only about 1.6 at 64 shards and 0.8 at 128 come from the source's own shard (the DA's estimate). The MRR thus hardly tests ranking inside a shard. On reddit the errors there rise from 10% to 17%, which the paper calls "little changes".
- **Source**: DA M3. No other seat raised it; the table values were checked against the manuscript.
- **Requirement**: Limit "lose nothing" to the MRR against random negatives and extend the easy-negative caveat from tgbl-review to all graphs.
- **Acceptance criteria**: Section IV-C makes no claim about ranking inside a shard beyond the comparisons in Table III.

## Suggested Revisions (Should Fix)

| Transport ref | Revision Item | Sub-Claim(s) | Severity | Evidence Anchor | Confidence | Source Reviewer | Obligation class | Cost scope | Bounded consequence |
|---|---|---|---|---|---|---|---|---|---|
| S1 | Correction of the earlier paper: list four corrections; say what is replaced, no longer to be relied on, or not re-examined; put old and new ranges in the abstract. Give the leakage effect for separate numbers too (20 of 43 points) and name the training rule. **Settled by wording**; a leaked partition under the engine's rule would be a new, optional simulation. | SC-17, SC-31 | minor | text: Sec. IV-D "They need three corrections." and "We repeated neither the timing runs of the earlier paper nor its single score at 384 ranks" | 5 — corrections to published work | EIC W4; R1 W10; DA minor point 3 | should_fix | section: abstract, Sec. IV-D, VII-B, VIII | interpretive_ambiguity_remains: status of the earlier paper |
| S2 | Position against prior work: mark each contribution as new or confirmed; add GraphVite, Cluster-GCN and the quality results of PyTorch-BigGraph; describe the remedy of Huang and Lee and write "several known remedies"; complete the contrast with Kochsiek and Gemulla. **Settled by wording.** | SC-18, SC-19, SC-20, SC-21 | minor | text: Sec. II-C "Several effects of partitioned training are known, and we do not claim them as new." | 4 — work on partitioned embedding training | EIC W5; R2 W4, W5, W7 | should_fix | section: Sec. I, II, V-C, VI-B | acceptance_criterion_unmet: D6, known against new |
| S3 | Narrow the title to walk-based or skip-gram embeddings; say that vectors are static after training and that the role of time order was not tested. **Settled by wording**; a static-walk control would be a new, optional experiment. | SC-22, SC-23 | minor | text: Sec. VII-C "The study covers three graphs, one embedding method and one partitioner." | 4 — title and abstract against scope | EIC W6; R2 W10 | should_fix | sentence: title, Sec. II-A | claim_scope_unsupported: title |
| S4 | Cut-selection advice: list it as a contribution; separate the supported part from the part seen only on reddit; add the cost of making cuts, nearby shard counts and the fate of the held-out edges. **Settled by wording**, plus a short timing of the partitioner; a general recommendation needs new experiments. | SC-24, SC-25 | minor | text: Sec. VII-A "hold out the latest edges, make several cuts, and keep the one that cuts the fewest held-out edges" | 4 — significance to practitioners | EIC W7; R3 W4; DA M8 | should_fix | section: Sec. I, VII-A, VIII | interpretive_ambiguity_remains: practical advice |
| S5 | Figures: separate the graphs in the right panel of Fig. 7; match line styles, caption and legend in Fig. 1; explain the row labels of Fig. 11. **Re-analysis only in the sense of replotting existing data**, plus wording. | SC-26 | minor | figure: Fig. 7, right panel, where markers separate training from validation edges but not the three graphs | 5 — direct inspection | EIC W8, minor issues 1 and 3 | should_fix | other: Fig. 1, 7, 11 | reader_traceability_reduced: Fig. 7 |
| S6 | Abstract and terms: open the results with one message and about four numbers; define the cut; separate "rank" as a process from "rank" in a list; fix the use of shard, rank, part and partition. **Settled by wording.** | SC-27, SC-28 | minor | text: Abstract "is 98\% of a one-rank run on wikipedia (90\% in simulation, against a stronger reference) and 57\% on tgbl-review" | 5 — editorial experience | EIC W9, minor issue 2; R3 W9 | should_fix | section: abstract, Sec. III-A | interpretive_ambiguity_remains: abstract |
| S7 | Tables: add seed spread to Tables III to V; add one-rank engine rows to Table III or name the mixed reference; soften the "therefore" at 1,536 shards. **Settled by wording and re-analysis of existing runs**; explaining the jump from 0.813 to 0.366 needs new experiments. | SC-29, SC-30 | minor | table: Table V, random-drop at 3 epochs | 4 — reporting of replicated runs | R1 W8, W9; DA minor point 2 | should_fix | re_analysis: Tables III–V, Sec. V-D | reporting_requirement_unmet: Tables III–V |
| S8 | Release code and configurations or add a table of settings (METIS version, initial scale, rate schedule, moved shares, averaging rounds); say why reddit stops at 64 engine ranks. **Settled by wording and release of existing material.** | SC-32 | minor | absence: whole manuscript — expected a code, configuration or data availability statement; checked Sections III to VIII, captions and acknowledgment | 5 — reproducibility practice | R1 W11; EIC Question 4 `[SEVERITY-SOURCE: letter-fallback]`; DA minor point 5 | should_fix | section: Sec. III, availability statement | method_reproducibility_unresolved: engine and simulator |
| S9 | Limit the alignment heading and conclusion to many small shards and give the part sizes beside the comparison. **Settled by wording**; a test at 4 or 8 shards would be a new, optional experiment. | SC-33 | minor | text: Sec. VI-A "The code is ours and copies neither method exactly." | 4 — alignment of separately trained embeddings | R2 W6 | should_fix | sentence: Sec. VI-A, VI-B | claim_scope_unsupported: alignment result |
| S10 | Say that tgbl-review values are not comparable with benchmark scores; address the benchmark's own node count; justify the dot product of input vectors and list it as a limitation. **Settled by wording**; rescoring with output vectors is an optional re-analysis. | SC-34, SC-35 | minor | text: Sec. III-B "The earlier paper read these numbers as one set of nodes, which merges unrelated users and products." | 4 — benchmark's published statistics and split | R2 W8, W9 | should_fix | sentence: Sec. III-B, III-C, VII-C | interpretive_ambiguity_remains: tgbl-review scores |
| S11 | Cost of repairs: define what Vol. counts and excludes; give vectors per rank (average and largest) and the factor in trained pairs. **Settled by wording and re-analysis of existing counts**; timing a repartition would be new and optional. | SC-36, SC-37 | minor | table: Table VI, column Vol., reddit at P=64 | 4 — data migration in parallel jobs | R3 W2, W3 | should_fix | re_analysis: Table VI, Sec. VI-B | reporting_requirement_unmet: Table VI |
| S12 | Name the graph and setting behind the factor of 2.5 and set it beside the quality ratio, or say that the trade-off cannot yet be read; limit the verdict on tgbl-review to quality. **Settled by wording**; timing runs would be new and optional. | SC-38 | minor | text: Sec. III-A "Embedding quality depends on the number of ranks and not on the network, so we report no running times." | 4 — cost-benefit advice to users | R3 W7; EIC Detailed Comments `[SEVERITY-SOURCE: letter-fallback]`; DA minor point 4 | should_fix | sentence: Sec. I, VII-A | interpretive_ambiguity_remains: cost against benefit |
| S13 | Warn against pooling vectors from different shards as features without a test (**settled by wording**); show how the loss spreads over source nodes (**needs re-analysis of existing scores**). | SC-39, SC-40 | minor | text: Sec. VII-A "We did not test tasks that compare nodes only within a shard." | 3 — user support; no expertise in recommendation fairness | R3 W8 | consider | re_analysis: Sec. IV-C, VII-A | evidence_gap_remains: who bears the loss |

## Source-Traceability Checklist

- [ ] R1 — obligation `must_fix`: state the reach of the small graphs
- [ ] R2 — obligation `must_fix`: name the partitioners and qualify the headline
- [ ] R3 — obligation `must_fix`: qualify the repair claim
- [ ] R4 — obligation `must_fix`: correct the attribution of the loss
- [ ] R5 — obligation `must_fix`: add the training-length caveat
- [ ] R6 — obligation `must_fix`: limit simulated explanations for wikipedia
- [ ] R7 — obligation `must_fix`: separate edges with unseen nodes
- [ ] R8 — obligation `must_fix`: limit the shard-size claim
- [ ] R9 — obligation `must_fix`: define the local-negatives rule
- [ ] R10 — obligation `must_fix`: report the dependence on the type of negative
- [ ] R11 — obligation `must_fix`: separate choosing a cut from deciding to partition
- [ ] R12 — obligation `must_fix`: limit the claim on same-shard edges
- [ ] S1 — obligation `should_fix`: complete the correction of the earlier paper
- [ ] S2 — obligation `should_fix`: position against prior work
- [ ] S3 — obligation `should_fix`: narrow the title and the term
- [ ] S4 — obligation `should_fix`: complete the cut-selection advice
- [ ] S5 — obligation `should_fix`: repair Figs. 1, 7 and 11
- [ ] S6 — obligation `should_fix`: simplify the abstract and terms
- [ ] S7 — obligation `should_fix`: complete Tables III to V
- [ ] S8 — obligation `should_fix`: supply code or settings
- [ ] S9 — obligation `should_fix`: limit the alignment claim
- [ ] S10 — obligation `should_fix`: state comparability and justify the score
- [ ] S11 — obligation `should_fix`: report repair costs per rank
- [ ] S12 — obligation `should_fix`: set the loss beside the time saved
- [ ] S13 — obligation `consider`: warn on pooling and show who loses

## Journal-Supplied Deadline

- **Exact deadline from source letter**: NOT PROVIDED

## Response Letter Instructions

Please answer every item in the format of `templates/revision_response_template.md`: a response for each R row, a response or a reason for declining for each S row, marked changes, and a table of new locations. Please also answer the 15 questions in the reports; most correspond to a row above.

## Closing

We encourage the author to consider the comments carefully and to submit a substantially revised manuscript. It will undergo another round of review.

---

# Part 3: Reviewer Report Summary

### Journal-Fit Review Report Summary
- Recommendation: not stated (D5 warn, D6 warn) | Confidence: 4–5 per finding
- Key Point: A useful and unusually open measurement study, whose value is limited by small graphs, a single partitioner and a repair headline that omits its conditions. The correction and the line between new and known results need clearer wording.

### Reviewer 1 (Methodology) Summary
- Recommendation: not stated (D1 warn, D3 warn) | Confidence: 4–5 per finding
- Key Point: The design suits the questions and the reported arithmetic checks out, but the abstract and conclusion drop limits that the body states. Unseen nodes, the reference gap and the single repair cut are open confounds.

### Reviewer 2 (Domain) Summary
- Recommendation: not stated (D2 warn) | Confidence: 4 overall
- Key Point: Prior work is mostly described fairly. The results are hard to read because edges with unseen nodes are pooled, the local-negatives rule is particular, and the size of the loss depends on the type of negative. This seat had no access to the cited papers.

### Reviewer 3 (Perspective) Summary
- Recommendation: not stated (D4 warn) | Confidence: 3–5 per finding
- Key Point: The advice tells an operator which cut to keep but not whether to partition at all, and repair costs are not given per rank.

### Devil's Advocate Summary
- Recommendation: N/A, findings only (D3 block, repairable)
- Key Challenge: No critical issue. The strongest counter-argument is that "quality follows the cut" is close to arithmetic once cross-shard edges are near chance, and that the claims beyond this arithmetic rest on narrow or confounded tests.
