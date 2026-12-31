## Citation Audit Report

对象：`arxiv/v1/main.tex`、`refs.bib`、`main.bbl`（2026-12-31，11 页版）。IEEE 格式按“只报告、不修改”处理，原稿没有改动。
这套检查有几项原本是为 APA 7 写的，下面的格式意见请以 IEEE 自己的规范为准。

### Summary

| Metric | Count |
|---|---|
| Style | IEEE |
| Total in-text citations | 40（26 篇不同文献） |
| Total reference list entries | 26 |
| Orphan in-text citations (no ref) | 0 |
| Orphan references (no in-text) | 0 |
| Attribution errors (claim-source) | 1 |
| Format errors (auto-corrected) | 0（只报告） |
| Format errors (flagged for review) | 5 |
| Missing DOIs | 2（TGB、EdgeBank）；另有 17 条在 `refs.bib` 里有 DOI，但当前样式不打印 |
| Self-citation ratio | 3.8%（1/26） |
| Sources from last 5 years | 46%（12/26） |

编号顺序与首次出现的顺序一致。

### Attribution Errors (claim-source)

| # | Location | Kind | Issue | Suggested action |
|---|---|---|---|---|
| 1 | II-C，引用 [6] 之后的一句 | Paraphrase drift | 原稿："As a remedy, they give each worker a sparsified copy of the remote graph." 原文的做法是：每个 worker 保留自己子图中节点的完整邻居，并通过共享内存访问其他子图的稀疏版本，而且只用来生成负样本。 | 可改为："As a remedy, each worker keeps the full neighbor lists of its own nodes and draws negatives from sparsified versions of the other subgraphs as well." |

### Items Flagged for Review

| # | Location | Issue | Suggested action |
|---|---|---|---|
| 1 | [23] TGB | 缺页码和 DOI。Crossref：pp. 2056–2073，10.52202/075280-0099 | 可补上 |
| 2 | [22] EdgeBank | 缺页码和 DOI。Crossref：pp. 32928–32941，10.52202/068431-2386。没能从官方页面确认属于 Datasets and Benchmarks 分会 | 可补上；确认分会名称 |
| 3 | 全部有 DOI 的条目 | IEEEtran.bst 不打印 DOI。arXiv 不要求 | 投会议时按该会要求决定 |
| 4 | [5] HPCC 2026 | 没有页码和 DOI | 正式出版后补上 |
| 5 | 期刊名缩写 | “SIAM J. Scientific Computing”“Proc. VLDB Endowment”“Machine Learning”没有用 IEEE 的标准缩写 | 投会议时统一 |
| 6 | [3] word2vec | 官方页面没有给出页码，3111–3119 没能确认；当年的会议名是 NIPS，这里写作 NeurIPS | 低优先级 |
| 7 | [9] GraphVite | Crossref 的作者顺序是 Tang 在 Qu 之前；论文本身、arXiv 和作者代码库都是 Qu 在前 | 保持现状 |
| 8 | [8]、[11]、[14]、[19] | [8] 没有查到页码；[11]、[14]、[19] 只有 arXiv 版，没有查到正式发表版（[19] 的查询不完整） | 投会议前再查一次 |

格式问题指第 1–5 行。早于 10 年的文献有 4 篇（DeepWalk、word2vec、PowerGraph、METIS），都是奠基性工作，不必替换。

### Reference List (unchanged; see Attribution Errors and Items Flagged for Review)

见 `arxiv/v1/main.bbl`，26 条，未改动。

### 检查范围

- 17 条有 DOI 的文献逐条对照 Crossref：标题、作者、年份、卷期、页码。除上面的作者顺序外全部一致，也没有撤稿或更正标记。没有另外查 Retraction Watch 数据库。
- 6 条带 arXiv 编号的文献对照 arXiv：标题和作者全部一致。PowerGraph 对照 USENIX 官网，一致。
- 引用句与原文：只读了与该句有关的段落，没有通读全文。DeepWalk、node2vec、word2vec 和 METIS 的一般性描述没有对照原文。
- 没有做：自我抄袭检测（建议用 Turnitin 或 iThenticate）。

### Notes

- PyMetis 2023.1.1 只写了名称和版本，没有列入文献；METIS 本身已引用。

**处理（2026-12-31）：** Attribution Errors 第 1 条已按建议改正；Items 第 1、2 条已补上卷号、页码和 DOI（分会名称未改）。其余留到投会议时处理。
