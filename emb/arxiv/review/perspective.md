contract_role: perspective

## Dimension Scores

### D1: methodology_rigor
score: not_assessed

### D2: domain_accuracy
score: not_assessed

### D3: argumentative_coherence
score: not_assessed

### D4: cross_disciplinary_relevance
score: warn
trigger: "guidance is supported and usable in principle but lacks a threshold, a worked decision or a stated cost of checking it"

### D5: writing_and_structure
score: not_assessed

### D6: venue_fit_and_contribution
score: not_assessed

## Review Body

criteria_binding_unavailable

Calibration status: `NOT_CALIBRATED`

I read this paper as an engineer who operates large graph-training jobs and advises their users. I am an outsider to embedding research, so some points below may be settled practice in that field. I did not check statistics, prior-work coverage or internal logic; other seats do that.

**Summary.** The paper is readable for a systems audience. It says what is lost, where it is lost, and which remedies fail, and it separates engine from simulated results. Its most useful message for an operator is that a partitioner's report on its own input is not a forecast for future edges. The advice stops one step short, however. It tells an operator which cut to keep, but not whether the best cut is good enough to use shard-only training at all. The costs of the repairs are given as relative averages, which hides what a single rank must hold and compute. Those who benefit, and the nodes behind the lost edges, are only partly described.

**Why D4 is `warn`.** The main terms are defined and the central advice can be carried out, so no block condition holds. The quoted warn trigger is met by W1 and W4. The warn conditions on cost figures (W2, W3) and on beneficiaries and uncovered users (W5 to W8) are also met. I considered the block condition on advice that depends on running the avoided alternative. It does not hold: the go/no-go rule is not offered as a main contribution, and the advice in the abstract, to check the cut on held-out edges, needs no reference run.

### S1: The central advice can be followed before training
The three steps (hold out recent edges, make several cuts, keep the one that cuts the fewest held-out edges) use quantities an operator can obtain. The paper also reports how far the estimate is off, and where the advice does not help.
**Evidence Anchor**: text: Sec. VII-A "hold out the latest edges, make several cuts, and keep the one that cuts the fewest held-out edges"

### S2: Absolute scores stand next to ratios
The absolute scores show that the engine and simulator nearly agree once the graph is partitioned, and that the 0.978 on wikipedia owes much to a weak one-rank run. A reader from another field would otherwise take the ratio at face value.
**Evidence Anchor**: table: Table II, columns MRR and MRR ratio, wikipedia at P=128

### S3: The loss is located, not only averaged
Splitting quality into same-shard and cross-shard edges turns an abstract loss into something a user can reason about: predictions inside a shard survive, and predictions across shards mostly do not.
**Evidence Anchor**: figure: Fig. 5 and its split by same-shard and cross-shard test edges

### S4: Failed repairs and an own earlier error are reported openly
Operators are often offered replication or light communication as an easy fix. A negative result over 48 options, against a bar set in advance, saves them time. The correction of the author's own earlier figures is a warning that transfers to any pipeline with a partitioning step.
**Evidence Anchor**: text: Sec. VI-A "We had set the bar in advance: a repair is useful if it recovers at least half of the MRR gap"

### W1: The section on when shard-only training is safe gives no go/no-go rule
"Safe" is never defined, and no tolerated loss or cut share is named. The paper says that the cut share does not rank different graphs. It then calls wikipedia harmless because the one-rank run already predicts the cut edges poorly. That fact comes from the unpartitioned run, which a user of shard-only training wants to avoid or cannot afford. For a new graph, the operator can therefore choose among cuts but cannot tell whether the best one is acceptable. The paper does not say this.

**Severity**: Major
**Evidence Anchor**: text: Sec. VII-A "The one-rank engine reaches an MRR of only"
**Confidence**: 4 (deciding on such runs is my daily work; the link to MRR is taken from the paper)

**Why this band.** The measured results stand, but the practical answer promised by the section title is missing, and the section needs rewriting around it.

**Suggested remedy.** Wording and re-analysis of existing numbers would settle this; no new experiments are needed. State plainly that the three steps choose a cut and do not decide whether to partition. Then offer a cautious estimate. In every partitioned row of Table II, the MRR ratio lies above one minus the cut share. This is what one expects if same-shard edges lose nothing and the cut edges are no easier than average. If the author confirms it over the existing cuts, it gives a rough worst case that can be computed before training. It is loose on wikipedia and says almost nothing on tgbl-review, and it should be presented with those limits. One worked decision on one graph would make the section usable. Testing the rule on a further graph would be a stronger, costlier option.

### W2: The communication figure for repairs leaves out what repartitioning costs an operator
Volume is given only as a percentage of the vectors that `global` would read. There is no absolute count, no size per rank and no statement of whether it is counted or estimated. For the option chosen on reddit, a new partition per epoch, the paper does not say whether the volume includes moving vectors to their new owners. It also does not mention moving the edges, running the partitioner again, or the pause of all ranks. In practice these can outweigh the vector reads.

**Severity**: Minor
**Evidence Anchor**: table: Table VI, column Vol., reddit at P=64
**Confidence**: 4 (experience with data migration in parallel jobs)

**Suggested remedy.** Wording alone would settle most of this: define what Vol. counts, say that it is a simulated count, and list what is excluded. An absolute number of vectors or bytes per rank and epoch needs only the existing counts. Timing the repartitioning would need new runs and is optional if the omission is stated.

### W3: The price of copied nodes is understated because memory per rank and extra training are missing
The memory column is an average over the whole system. An operator needs the load of one rank. From the paper's own numbers, 4.1 times 172 nodes is about 700 vectors per rank on reddit, and 6.4 times 5,088 is about 32,600 on tgbl-review at 128 shards. On the two smaller graphs the factors are close to those for a copy of every anchor in every shard. If so, memory per rank cannot fall below about 5% of all nodes, however many ranks are added, which works against a main reason to shard. The paper also says that copies train four to five times as many local pairs on tgbl-review, but it uses this only to explain the harm. It is a computing cost too, so memory is not the only price.

**Severity**: Minor
**Evidence Anchor**: text: Sec. VI-B "The price is memory: 4.1 and 6.9 stored vectors per node."
**Confidence**: 4 (memory planning per rank is routine in my work; the per-rank values are my arithmetic)

**Suggested remedy.** Wording and existing counts would settle this. Add the average and the largest number of vectors per rank, say whether one or both vectors of a node are counted, and give the factor in trained pairs for all three graphs. No new experiments are needed. The change would strengthen the negative conclusion about repairs.

### W4: The three steps omit their own cost and the strongest lever, the shard count
The paper says that a better cut costs nothing in training, but it gives no time or memory for making several METIS cuts. On a graph that needs many machines, a partitioner that must hold the whole graph can itself be the bottleneck. The paper does not say how many cuts are enough. It also does not say what happens to the held-out edges afterwards: leaving them out of training discards the most recent data, and putting them back changes the input of the partitioner. Finally, the steps speak only of several cuts, although on reddit the change from 32 to 64 shards lowers the cut share more than most choices among cuts at a fixed count.

**Severity**: Minor
**Evidence Anchor**: text: Sec. VIII "choosing a better one costs nothing in training"
**Confidence**: 4 (partitioning is a regular step in jobs I advise on)

**Suggested remedy.** Wording would settle most of this: advise comparing nearby shard counts as well as cuts, and state whether the held-out edges return to training with the chosen cut kept fixed. The partitioner's time and memory need only a short measurement, not new training.

### W5: The cut share mixes avoidable cuts with edges that no method here could predict
Nodes absent from the training part receive a shard but keep a small random vector. They take part in 24.7% of the test edges on wikipedia. If their placement is unrelated to their later edges, about three quarters of these edges would be cut at four shards. That would be about 18 of the 28.1 points of cut share. This is my estimate, not a result of the paper. It would explain why cut edges on wikipedia are predicted poorly even without partitioning, and why the cut share does not transfer between graphs. An operator who sees a high cut share cannot tell whether it signals real loss or only new nodes.

**Severity**: Minor
**Evidence Anchor**: text: Sec. III-B "A node that does not occur in the training part still gets a shard from METIS and keeps a small random vector."
**Confidence**: 3 (the arithmetic is simple, but the placement of such nodes by METIS is an assumption)

**Suggested remedy.** Re-analysis of existing outputs would settle this; no new training is needed. Report the cut share separately for test edges whose two nodes both occur in training. This share can also be computed on held-out edges before training, and it may be the better input for the rule asked for in W1.

### W6: The users who need sharding are not identified, and the tested graphs do not represent them
All three graphs were also trained on one rank, so their users have no need to accept a loss. At 128 shards on wikipedia, a shard holds 72 nodes, which no operator would choose. Those who might gain are users whose graph or time limit rules out one process. They are also the users who cannot measure their loss. The limitations name three graphs, one method and one partitioner, but do not mention this gap in scale.

**Severity**: Minor
**Evidence Anchor**: absence: Sec. VII-A and Sec. VII-C — expected a statement of which users need sharding and how far the results carry to graphs too large for one process; checked Abstract, Sec. I, Sec. III, Sec. VII, Sec. VIII and Tables I and II
**Confidence**: 4 (knowledge of typical job sizes and user requests)

**Suggested remedy.** Wording alone would settle this: name the intended user, say that the small graphs serve as test cases where a reference exists, and state that transfer to much larger graphs is untested. A larger graph would need new experiments and is not required for this preprint if the limit is stated.

### W7: The reader cannot weigh the quality loss against the time saved
The paper excludes running times because quality does not depend on the network. That is a sound reason for the quality study, but the operator's question has two sides. The only figure on the benefit is that exchange made training up to 2.5 times slower at 32 compute nodes, quoted from the earlier paper without naming the graph. A loss of 43% on tgbl-review may or may not be worth such a factor, and the paper leaves the comparison unspoken.

**Severity**: Minor
**Evidence Anchor**: text: Sec. III-A "Embedding quality depends on the number of ranks and not on the network, so we report no running times."
**Confidence**: 4 (cost-benefit advice to users is part of my role)

**Suggested remedy.** Wording alone would settle this. Name the graph and setting behind the factor of 2.5, place it next to the matching quality ratio if one exists, and say otherwise that the trade-off cannot yet be read for the same graph and rank count. New timing runs would be the stronger option.

### W8: The paper shows which edges pay, but not which nodes, and leaves other uses of the vectors open
An average of 98% on wikipedia is compatible with some nodes losing nearly all useful predictions, because cross-shard edges there keep only 0.23 to 0.35 of their MRR. In a recommendation service, the people behind nodes with many cut edges would carry the loss while the average looks fine. The paper does not say whether these are new, rarely active or highly connected nodes. In addition, the introduction presents embeddings as input to later tasks in general, but the scope statement covers only link prediction and comparisons inside a shard. Users who feed vectors from all shards into one classifier or clustering are not addressed. The paper's own finding that shards do not share a vector space suggests a risk for them.

**Severity**: Minor
**Evidence Anchor**: text: Sec. VII-A "We did not test tasks that compare nodes only within a shard."
**Confidence**: 3 (user-support experience; no expertise in recommendation fairness)

**Suggested remedy.** Wording would settle the scope part: warn that vectors from different shards should not be pooled as features without a test. The node part needs re-analysis of existing scores, for example the distribution of the loss over source nodes grouped by number of training edges. Neither requires new training. A classification test would need new experiments and is optional.

### W9: The word "rank" has two meanings for readers outside MPI
"Rank" means an MPI process in "one-rank run" and a position in a list in "mean reciprocal rank" and "ranked". The abstract uses both in one sentence. The link between a rank and a shard is explained only in Section III. Readers from machine learning, who are part of the intended audience, may stumble here.

**Severity**: Minor
**Evidence Anchor**: text: Abstract "the mean reciprocal rank (MRR) at 128 ranks"
**Confidence**: 5 (a common confusion among users new to MPI)

**Suggested remedy.** Wording alone: at first use, write "128 MPI processes (ranks), one per shard", and prefer "one-process run" for the reference.

### Assumption audit
- **Explicit.** The paper assumes that a repair is useful if it recovers half of the MRR gap. The bar was fixed in advance, which is good, but it ignores the cost. An operator might accept 0.23 of the gap from choosing a cut at no training cost, and refuse 0.48 at four times the memory. Showing recovery against cost per rank would serve practice better than one bar.
- **Implicit.** The paper assumes one partition, made once, for a graph that keeps changing. In operation the graph grows and the vectors are trained again. How fast a chosen cut ages is an open and practical question. The held-out check already contains a first answer, because it measures the drift from the training period to the next one.
- **Paradigmatic.** Quality is one average over edges. In operations we usually look at the tail as well, because users notice the worst cases and not the mean (see W8).

### Cross-disciplinary connections
- Work on dynamic load balancing in scientific computing weighs the communication saved by a new partition against the cost of moving data to it. This is the missing half of the repartitioning result (W2).
- Streaming partitioners assign nodes as they arrive and do not need the whole graph in memory. They fit both the temporal setting and the concern in W4.
- Studies of tail latency show why a mean can hide what users experience. The same argument applies to loss per node (W8).

### Reading recommendations
All three are [UNVERIFIED]: I know them from my own field and have not looked them up for this review. Please treat them as search leads.
- Dean and Barroso, "The Tail at Scale": on why averages mislead in large services.
- Stanton and Kliot, "Streaming Graph Partitioning for Large Distributed Graphs": on partitioning without loading the whole graph.
- Catalyurek et al., "Hypergraph-based Dynamic Load Balancing for Adaptive Scientific Computations": on counting migration together with communication.

~~~yaml suggested-references
- title: "The Tail at Scale"
  authors: ["Dean, J.", "Barroso, L. A."]
  year: "2013"
  doi: "10.1145/2408776.2408794"
  arxiv_id: null
- title: "Streaming Graph Partitioning for Large Distributed Graphs"
  authors: ["Stanton, I.", "Kliot, G."]
  year: "2012"
  doi: null
  arxiv_id: null
- title: "Hypergraph-based Dynamic Load Balancing for Adaptive Scientific Computations"
  authors: ["Catalyurek, U. V.", "Boman, E. G.", "Devine, K. D.", "Bozdag, D.", "Heaphy, R.", "Riesen, L. A."]
  year: "2007"
  doi: null
  arxiv_id: null
~~~

### Questions for the author
1. For a new graph with no one-rank run, what would you tell a user whose best cut leaves 50% of the held-out edges across shards?
2. Does the volume of 0.17% on reddit include moving vectors to their new shards?
3. How many vectors does the fullest rank hold with 5% of the nodes copied?
4. What share of the cut test edges on each graph involves a node that never occurs in training?
5. After the cut is chosen, should the held-out edges be used for training?
