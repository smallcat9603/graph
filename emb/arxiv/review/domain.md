contract_role: domain

## Dimension Scores

### D1: methodology_rigor
score: not_assessed

### D2: domain_accuracy
score: warn
trigger: "the evaluation protocol departs from common temporal link prediction practice, and the departure is disclosed but its effect on interpretation is not discussed"

### D3: argumentative_coherence
score: not_assessed

### D4: cross_disciplinary_relevance
score: not_assessed

### D5: writing_and_structure
score: not_assessed

### D6: venue_fit_and_contribution
score: not_assessed

## Review Body

criteria_binding_unavailable

Calibration status: `NOT_CALIBRATED`. Overall confidence: 4 (graph embedding, partitioned embedding training, temporal link prediction evaluation). I had no access to the cited papers during this review; statements about them rest on my knowledge of them, and the confidence of each finding reflects that.

### Summary

The paper measures the link-prediction loss when skip-gram embeddings of time-respecting walks are trained shard by shard with no exchange of vectors. The descriptions of prior work are mostly fair and the known effects of partitioned training are credited to others. The main empirical picture, that the loss sits on edges across shards and follows the cut, is plausible and useful. I found no misrepresentation of a cited work on which a main claim depends, and no undisclosed departure from a named standard metric, so no block condition is met.

Three points weaken how the results can be read. Test edges with nodes never seen in training are pooled with the rest, although their share lines up with two effects the paper attributes to METIS (W1). The claim about local negatives depends on one particular definition of a local negative for a pair that crosses shards, and this definition differs from that of the closest systems (W2). The size of the loss depends strongly on the type of negative, and this is not stated with the headline figures (W3). W1 and W3 can probably be settled by re-scoring vectors that already exist. The remaining points are minor and mostly need wording.

### S1: Known effects are credited to earlier work
The section on known effects names the relevant results from knowledge-graph embedding and graph neural networks and does not claim them as new. This is accurate positioning.
**Evidence Anchor**: text: Sec. II-C "Several effects of partitioned training are known, and we do not claim them as new."

### S2: The loss is located, not only totalled
Splitting test edges by shard membership, and splitting single comparisons by whether the negative is in the source's shard, shows where the ranking fails. I know of no earlier study of walk-based embeddings that reports this.
**Evidence Anchor**: table: Table III (own and foreign negatives for same-shard and cross-shard edges)

### S3: Open correction of the author's own earlier figures
The leak of test edges through the partitioner is a subtle case that the literature on target-link leakage does not usually cover. The rerun reproduces the published figures before correcting them.
**Evidence Anchor**: table: Table IV (published, rerun and corrected ratios at four shards)

### S4: Chance level of historical-negative MRR
Computing the chance level for short lists of variable length, and showing that the unpartitioned model falls below it on one graph, is a useful warning for this field.
**Evidence Anchor**: text: Sec. VII-B "which gives short lists with a median of 5--8 negatives"

### W1: Edges with unseen nodes are pooled with the rest and may explain two effects credited to METIS
A node absent from the training part has no edges in the graph given to METIS, so its shard carries no information, and its vector stays random. Such nodes are part of 24.7% of the test edges on wikipedia, 4.2% on reddit and 33.8% on tgbl-review. This share lines up with two results.

First, the paper reports that training edges understate the cut of the test edges by up to 32 points on wikipedia and 31 on tgbl-review, while on reddit the training points in Fig. 7 lie close to the line. If unseen nodes were placed independently of their later partners, they alone would add about 18 of the 28.1 points of cut share on wikipedia at four shards (24.7% times three quarters). The gap may thus be largely a matter of new nodes and not of a partitioner fitting its input.

Second, the paper explains the small loss on wikipedia by saying that METIS cuts edges that are predicted poorly anyway (MRR 0.086 against 0.764 at four shards). Edges with a random vector are predicted poorly by any training rule and are likely to be cut. They also pull the ratio toward 1, since they score near chance in both the numerator and the denominator.

The field commonly separates these cases: TGAT (Xu et al., ICLR 2020) and TGN (Rossi et al., 2020) report transductive and inductive link prediction apart.

- **Suggested remedy**: Report the ratio, the cut share and the training-against-test comparison separately for test edges with both nodes seen and for the others. This needs re-analysis of existing vectors and partitions, not new training, if they were kept. Wording alone would not settle it; at the least, the text should name unseen nodes as a possible cause of both effects.
- **Severity**: Major
- **Evidence Anchor**: text: Sec. III-B "A node that does not occur in the training part still gets a shard from METIS and keeps a small random vector."
- **Confidence**: 4 (temporal link prediction protocols; the arithmetic assumes independent placement, which I could not check)

### W2: The finding on local negatives depends on one definition of a local negative
For a pair inside a shard, "the shard" is unambiguous. For a pair that crosses shards it is not, and the paper's rule appears to use the shard of the first node. A cross-shard pair then pulls the source toward a foreign node while every negative pushes it away from its own shard. In PyTorch-BigGraph, which also trains pairs across partitions, the negatives that replace the destination come from the partition of the destination. The positive and its negatives are then drawn from the same shard, and the model has to tell foreign nodes apart, which is the ability that Table III shows to be lost.

The arm *local-negatives* is the only evidence for the statement, in the abstract and in contribution 3, that local negatives alone cause most of the loss. The result on tgbl-review at four shards, where keeping the cross-shard pairs is worse than dropping them (0.561 against 0.710), is what one would expect if this particular rule were harmful in itself. The conclusion may therefore not carry over to local negatives as the cited systems use them.

- **Suggested remedy**: Wording alone can settle the minimum: state which shard is used for a cross-shard pair and limit the claim to this rule. To claim it for local negatives in general, a new simulated arm is needed that draws negatives from the shard of the second node, on reddit and wikipedia.
- **Severity**: Major
- **Evidence Anchor**: text: Sec. III-A "keeps all pairs but draws negatives from the shard"
- **Confidence**: 4 (partitioned embedding training; the reading of the rule for cross-shard pairs is inferred from the definition of the shard-only rule)

### W3: The size of the loss depends on the type of negative, and the headline figures do not say so
All headline ratios use only uniformly random negatives, which the paper itself describes as possibly easy. The practice proposed for this task is harder: Poursafaei et al. (cited) recommend historical negatives in addition to random ones, and the Temporal Graph Benchmark (cited) ranks each edge against a fixed-size list that mixes historical and random negatives. The author's own variant uses historical negatives only, in short lists of unequal length, and is then set aside because of its chance level. A mixed list of fixed length would have a known and low chance level, so the problem described is one of this variant and not of historical negatives as such.

The choice matters for the result. On reddit, where the paper calls the historical measure usable, the simulated ratios are 0.94, 0.70 and 0.87 at 16, 32 and 64 shards, against 0.80, 0.36 and 0.61 with random negatives. The text says that this "confirms the loss". It confirms the direction, but the loss in ratio is about half as large or less. Part of the difference comes from the higher chance level (0.340), which the paper does not separate out. The abstract gives the percentages without saying that the negatives are random.

- **Suggested remedy**: Wording: name random negatives in the abstract and conclusion, and say in Sec. VII-B that the size of the loss differs. Re-scoring of existing vectors, without new training: add one table with a fixed-size mixed list, or correct the ratios for chance.
- **Severity**: Major
- **Evidence Anchor**: text: Sec. VII-B "On reddit the measure is usable, and it confirms the loss"
- **Confidence**: 4 (familiar with both cited evaluation protocols)

### W4: The closest work on partition-restricted negatives is missing or underused
Two results belong in Sec. II-C. PyTorch-BigGraph is cited only for its training schedule, but its paper also reports link-prediction quality against the number of partitions, with negatives restricted to the loaded partitions, and finds little or no loss on its graphs. GraphVite (Zhu et al., WWW 2019) trains DeepWalk, LINE and node2vec embeddings on partitions and restricts negatives to the partition held by each GPU; it is closer to this paper's model than the knowledge-graph systems. Both process all pairs of partitions, so they lose no positive pairs. That contrast would sharpen the paper's own finding that negatives and pairs must be restored together. Cluster-GCN (Chiang et al., KDD 2019) is the usual precedent for training on METIS parts with the edges between them removed, and it also mixes several parts per batch to reduce the damage.

- **Suggested remedy**: Wording alone: add these works and state how the present setting differs. No experiment is needed.
- **Severity**: Minor
- **Evidence Anchor**: text: Sec. II-B "each machine trains on one pair of partitions at a time"
- **Confidence**: 4 (know these systems; exact figures not rechecked)

### W5: "The known remedies" is broader than what was tested
The paper says that it tests the known remedies in the same setting. Huang and Lee, cited for the diagnosis, also propose a remedy: each worker gets a sparsified version of the remote graph, which is reported to keep most of the accuracy at reduced communication. The paper mentions neither this remedy nor its result, although it is the nearest published counterpart to the "cheap communication" family. Alignment during training and caches of remote vectors are listed as untested in the limitations, so the scope is partly given there.

- **Suggested remedy**: Wording alone: describe the remedy of Huang and Lee, say why it does or does not carry over to embeddings without shared weights, and write "several known remedies". A new experiment is optional.
- **Severity**: Minor
- **Evidence Anchor**: text: Sec. II-C "test the known remedies in the same setting"
- **Confidence**: 3 (recall the proposal of that paper, not its details)

### W6: Alignment is tested far from the setting it was designed for
The paper says openly that its code copies neither published method exactly, and it names the differences. It does not weigh the difference that probably matters most, the size of the parts. The tests use shards of 172 nodes on reddit and 72 on wikipedia, with 64 dimensions. From the memory column of Table VI, the copied anchors at 5% outnumber a shard's own nodes by roughly three to one on reddit and six to one on wikipedia. Local2Global and Duong et al. align a moderate number of much larger parts. The heading "Alignment lowers the MRR" thus reads as a result about the method, while the evidence covers one large shard count per graph.

- **Suggested remedy**: Wording alone settles it: limit the heading and the conclusion to many small shards, and give the part sizes next to the comparison. A stronger option is a new simulation at 4 or 8 shards, where alignment would have its best chance.
- **Severity**: Minor
- **Evidence Anchor**: text: Sec. VI-A "The code is ours and copies neither method exactly."
- **Confidence**: 4 (alignment of separately trained embeddings; part sizes in the original papers recalled, not rechecked)

### W7: The contrast with repartitioning in knowledge-graph embedding omits the number of partitions seen
The paper notes that one new partition per epoch recovers little, unlike in Kochsiek and Gemulla, and lists models, sampling and data as differences. A simpler difference is missing. Reddit and tgbl-review are trained for three epochs, so one new partition per epoch gives three partitions in all, while knowledge-graph models are usually trained for many more epochs. In addition, METIS cuts of the same graph resemble each other, as Sec. V-B says, so repeated METIS cuts bring fewer new pairs together than repeated random partitions.

- **Suggested remedy**: Wording alone: add both differences to the sentence that lists them. No experiment is needed.
- **Severity**: Minor
- **Evidence Anchor**: text: Sec. VI-B "Models, sampling and data all differ, and we did not look for the reason."
- **Confidence**: 3 (know the general setup of that study, not its exact epoch counts)

### W8: Results on tgbl-review look like benchmark results but are not comparable with them
The graph comes from the Temporal Graph Benchmark, and Sec. II-D says that the benchmark reports the MRR. The paper then uses its own split (70/10/20, where the benchmark uses 70/15/15), its own negatives and its own node numbering. Each choice is described, but nowhere does the text say that the values cannot be set beside published scores. In addition, the 352,637 nodes that the paper attributes to the reading of its earlier version is also the node count that the benchmark publishes for this graph. The merged numbering is therefore not only a slip of the earlier paper, and readers will notice the conflict with the benchmark.

- **Suggested remedy**: Wording alone: one sentence on comparability, and one that names the benchmark's own node count and says how the overlap of user and product numbers was established.
- **Severity**: Minor
- **Evidence Anchor**: text: Sec. III-B "The earlier paper read these numbers as one set of nodes, which merges unrelated users and products."
- **Confidence**: 4 (familiar with the benchmark's published statistics and split)

### W9: One scoring function, without a reason given
Edges are scored by the dot product of two input vectors. Skip-gram with negative sampling trains the product of an input and an output vector, and node2vec and CTDNE evaluate link prediction with a classifier trained on combined node vectors. The dot product of input vectors is a legitimate choice, but it is sensitive to vector length and to separate vector spaces, which are the effects under study. The paper does not say whether the loss would look the same under another score.

- **Suggested remedy**: Wording settles the minimum: justify the score and list it as a limitation. Re-scoring with input and output vectors would need no new training if the output vectors were kept.
- **Severity**: Minor
- **Evidence Anchor**: text: Sec. III-C "The score is the dot product of the two input vectors"
- **Confidence**: 4 (skip-gram embeddings and their usual evaluation)

### W10: "Temporal node embedding" needs one clarifying sentence
In current usage, temporal or dynamic node embeddings often change with time, as in the memory-based models cited in Sec. II-B. Here each node gets one fixed vector, trained on the first 70% of the edges and never updated during the test period. Time enters only through the order of the walks. The paper also does not show whether any result depends on that order, so a reader cannot tell whether the findings are specific to temporal walks or hold for static walk embeddings as well.

- **Suggested remedy**: Wording alone: say that the vectors are static after training, and that the role of time order was not tested. A control with static walks would be a new experiment and is optional.
- **Severity**: Minor
- **Evidence Anchor**: text: Sec. II-A "The embeddings in this paper are of this kind."
- **Confidence**: 5 (standard terminology of the field)

### Literature audit

- **Reference date**: `unknown`; the manuscript states no date for this version. Coverage date: 2026-12-31 (review date).
- **Coverage**: Adequate for distributed temporal graph networks and knowledge-graph embedding. Thinner for partitioned training of plain node embeddings (W4).
- **Integration**: Sec. II-C is organised by effect and is a synthesis; Sec. II-B is closer to a list.
- **Gap argument**: The claim that earlier studies do not tell a user of walk-based temporal embedding what to expect holds in its narrow form. It would be more convincing after a comparison with GraphVite and PyTorch-BigGraph.
- **Conceptual frame**: Explaining the loss by separate vector spaces is appropriate, is supported by Table III, and is correctly linked to the alignment literature.
- **Contribution**: Empirical. The new parts are the cost curve over shard counts for this model class, the split by edge type, and the negative results on repairs.

### Missing key references

- GraphVite (Zhu et al., 2019): partitioned training of walk-based node embeddings with partition-restricted negatives (W4).
- Cluster-GCN (Chiang et al., 2019): training on METIS parts with the edges between them removed (W4).
- TGAT (Xu et al., 2020) and TGN (Rossi et al., 2020): separate reporting for seen and unseen nodes (W1).

### Later work the authors may want to note

None.

~~~yaml suggested-references
- title: "GraphVite: A High-Performance CPU-GPU Hybrid System for Node Embedding"
  authors: ["Zhu, Z.", "Xu, S.", "Qu, M.", "Tang, J."]
  year: "2019"
  doi: null
  arxiv_id: "1903.00757"
- title: "Cluster-GCN: An Efficient Algorithm for Training Deep and Large Graph Convolutional Networks"
  authors: ["Chiang, W.-L.", "Liu, X.", "Si, S.", "Li, Y.", "Bengio, S.", "Hsieh, C.-J."]
  year: "2019"
  doi: null
  arxiv_id: "1905.07953"
- title: "Inductive Representation Learning on Temporal Graphs"
  authors: ["Xu, D.", "Ruan, C.", "Korpeoglu, E.", "Kumar, S.", "Achan, K."]
  year: "2020"
  doi: null
  arxiv_id: "2002.07962"
- title: "Temporal Graph Networks for Deep Learning on Dynamic Graphs"
  authors: ["Rossi, E.", "Chamberlain, B.", "Frasca, F.", "Eynard, D.", "Monti, F.", "Bronstein, M."]
  year: "2020"
  doi: null
  arxiv_id: "2006.10637"
~~~

### Questions for the author

1. What share of the cross-shard test edges on wikipedia and tgbl-review contains a node that is absent from the training part?
2. For a pair that crosses shards, from which shard does the *local-negatives* rule draw?
3. How was it established that users and products in the tgbl-review file share a number range, given the node count that the benchmark publishes?
