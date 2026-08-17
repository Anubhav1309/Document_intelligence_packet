# Stage 3 Benchmark — Evidence Retrieval

Retrieval metrics, configuration ablation, failure analysis and resource cost.

33 documents, 44 chunks, split `eval`. 215 queries: 90 `fact`, 80 `paraphrase`, 35 `identifier`, 10 `unanswerable`. Mean query length 8.7 words.

## 1. Query set construction, and why it is built this way

Neither available corpus carries retrieval labels, so any retrieval number depends entirely on how the query set was built.

**Rejected: generating a query from each chunk with an LLM.** The standard shortcut. It draws query vocabulary from the chunk it came from, so lexical retrieval scores near 1.0 and the evaluation mostly measures paraphrase overlap. Worse, the grader inherits the system's failure mode: if Stage 2 mangled a chunk, the generated query is mangled the same way and retrieval still "succeeds".

**Used instead: four families, each isolating one behaviour.** `fact` questions are authored by the document generator *before* this pipeline runs, so their wording is independent of how Stage 2 chunked anything. `identifier` queries are bare identifiers, which isolate the lexical retriever. `paraphrase` queries substitute synonyms and strip the document reference, which isolates the semantic retriever. `unanswerable` queries ask about documents that are not in the corpus and exist only for the false-positive analysis.

**Gold relevance is resolved against the chunks the pipeline actually produced.** When no chunk contains the known answer, the query is *not* scored as a retrieval failure — it is recorded as an answer-recoverability failure, which is a Stage 1/2 defect. Reporting the two separately is what distinguishes a ranking problem from a chunking problem.

## 2. Retrieval quality (shipped configuration)

`fusion=norm`, `dense_weight=0.4`, `span_mode=lexical`, `top_k=5`.

### Chunk-level relevance (strict: the returned chunk contains the answer)

| query family | n | R@1 | R@3 | R@5 | P@1 | P@5 | MRR | nDCG@5 | answers recoverable |
|---|---|---|---|---|---|---|---|---|---|
| **OVERALL** | 205 | 0.6976 | 0.8829 | 0.9317 | 0.6976 | 0.1912 | 0.7950 | 0.8050 | 1.0000 |
| fact | 90 | 0.8111 | 0.9444 | 0.9667 | 0.8111 | 0.2022 | 0.8809 | 0.8709 | 1.0000 |
| identifier | 35 | 0.9429 | 1.0000 | 1.0000 | 0.9429 | 0.2000 | 0.9667 | 0.9752 | 1.0000 |
| paraphrase | 80 | 0.4625 | 0.7625 | 0.8625 | 0.4625 | 0.1750 | 0.6231 | 0.6563 | 1.0000 |

### Page-level relevance (the brief's output format: correct page reference)

| query family | n | R@1 | R@3 | R@5 | P@1 | P@5 | MRR | nDCG@5 | answers recoverable |
|---|---|---|---|---|---|---|---|---|---|
| **OVERALL** | 205 | 0.7463 | 0.9317 | 1.0000 | 0.7463 | 0.3507 | 0.8464 | 0.8600 | — |
| fact | 90 | 0.8444 | 0.9556 | 1.0000 | 0.8444 | 0.3669 | 0.9111 | 0.9047 | — |
| identifier | 35 | 0.9429 | 1.0000 | 1.0000 | 0.9429 | 0.2881 | 0.9667 | 0.9752 | — |
| paraphrase | 80 | 0.5500 | 0.8750 | 1.0000 | 0.5500 | 0.3600 | 0.7210 | 0.7594 | — |

The gap between the two tables is what chunking costs: finding the right page but the wrong chunk is a chunking defect, not a ranking one.

### Latency and indexing

| measurement | value |
|---|---|
| query latency mean | 38.99 ms |
| query latency median | 37.27 ms |
| query latency p95 | 49.2 ms |
| query latency max | 114.9 ms |
| index build, lexical | 11.6 ms |
| index build, dense | 6106.2 ms |
| index build, total | 6117.8 ms (44 chunks) |
| embedding storage | 66.0 KB |
| vocabulary size | 612 |

## 3. Configuration ablation

| configuration | R@1 | R@3 | MRR | nDCG@5 | identifier R@1 | paraphrase R@1 | median ms |
|---|---|---|---|---|---|---|---|
| lexical only (BM25) | 0.6878 | 0.8829 | 0.7859 | 0.7947 | 0.9429 | 0.4500 | 37.4 |
| dense only (e5-small) | 0.6244 | 0.8244 | 0.7351 | 0.7566 | 0.4286 | 0.5375 | 42.3 |
| hybrid RRF | 0.6244 | 0.8585 | 0.7498 | 0.7680 | 0.5143 | 0.4750 | 37.1 |
| hybrid normalised (SHIPPED) | 0.6976 | 0.8829 | 0.7950 | 0.8050 | 0.9429 | 0.4625 | 39.6 |
| hybrid, no span selection | 0.6976 | 0.8829 | 0.7950 | 0.8050 | 0.9429 | 0.4625 | 31.8 |
| hybrid, dense span selection | 0.6976 | 0.8829 | 0.7950 | 0.8050 | 0.9429 | 0.4625 | 1499.3 |

**This table is the argument for the hybrid.** The two retrievers fail in opposite directions: BM25 finds an exact IBAN or passport number and cannot answer "how much do I owe"; the dense retriever does the reverse, because an identifier has no semantics to embed. The `identifier` and `paraphrase` columns make that visible — a single overall average hides it, and a dense-only system can look competitive overall while failing every identifier query.

**Span selection is a deliberate accuracy/latency trade.** The encoder runs at ~65 texts/s on this CPU, so scoring every candidate sentence window with dense similarity costs ~700 ms against a ~70 ms budget for the rest of the query. `lexical` span selection is shipped: the chunk has already been judged relevant by the full hybrid retriever, so span selection only has to locate the answer *inside* it, which term overlap does well.

## 4. Failure analysis

| failure mode | count | attribution |
|---|---|---|
| rank-1 misses (answer recoverable, not returned first) | 62 | retrieval / ranking |
| answers unrecoverable (in no chunk at all) | 0 | Stage 1/2 — extraction or chunking |
| unanswerable queries scoring above the no-answer threshold | 0 | false positives |

### Representative rank-1 misses

- **[paraphrase]** `what is the sum owed in full on bill`
  - wanted: `10,374.75` (Invoice)
  - returned first: p.2 — 'APPLICATION FOR EQUIPMENT ALLOWANCE\nFull name: | Daniel Kim'
- **[paraphrase]** `which account for the transfer should bill be settled into`
  - wanted: `NL69BANK4189933032` (Invoice)
  - returned first: pp.3-4 — 'INVOICE\nBill to'
- **[fact]** `what interest is charged on overdue payments for Brightline Medical`
  - wanted: `8 percent per annum` (Invoice)
  - returned first: p.10 — 'Brightline Medical'
- **[paraphrase]** `what charge is charged on unsettled past the deadline settlements for Brightline Medical`
  - wanted: `8 percent per annum` (Invoice)
  - returned first: p.10 — 'Brightline Medical'
- **[paraphrase]** `what is the figure for VAT was charged on bill`
  - wanted: `1,800.58` (Invoice)
  - returned first: pp.3-4 — 'INVOICE\nBill to'
- **[paraphrase]** `what is the identity document reference of ROSSI`
  - wanted: `NZ2430477` (Passport)
  - returned first: p.1 — 'APPLICATION FOR EQUIPMENT ALLOWANCE\nReference number: | AC-3612 Full name: | Omar Rossi'
- **[paraphrase]** `what is the sum owed in full on bill`
  - wanted: `7,141.42` (Invoice)
  - returned first: p.2 — 'APPLICATION FOR EQUIPMENT ALLOWANCE\nFull name: | Daniel Kim'
- **[paraphrase]** `which account for the transfer should bill be settled into`
  - wanted: `NL41BANK4005952846` (Invoice)
  - returned first: pp.3-4 — 'INVOICE\nBill to'

### False positives: behaviour on queries the corpus cannot answer

A retriever always returns its top *k*, so on an unanswerable query it returns five confidently-ranked irrelevant chunks. The only defence is an **absolute** score threshold — and the fused score cannot provide one, because min-max normalisation forces the top hit to 1.0 whether or not it is relevant. The raw query-chunk cosine is comparable across queries and can.

| measurement | value |
|---|---|
| mean top cosine, answerable | 0.8591 |
| mean top cosine, unanswerable | 0.8007 |
| separation | 0.0584 |
| chosen threshold | 0.8348 |
| true positive rate at that threshold | 0.7659 |
| false positive rate at that threshold | 0.0000 |
| AUC | 0.9005 |

Every result carries `likely_no_answer` derived from this threshold, reported with its measured error rates rather than presented as exact.

## 5. Chunking strategy, end to end through retrieval

| strategy | n chunks | chunk R@1 | chunk MRR | page R@1 | answers recoverable |
|---|---|---|---|---|---|
| structured | 44 | 0.6976 | 0.7950 | 0.7463 | 1.0000 |
| fixed | 33 | 0.7366 | 0.8379 | 0.7805 | 1.0000 |

The structure-aware strategy is compared against fixed-size sliding-window chunking — the standard baseline — so the choice is a result rather than a preference.

**Read this comparison with its caveat.** No document in the synthetic corpus exceeds the 220-token chunk budget, so any strategy that never cuts within a document produces exactly one chunk per document — and with one chunk per document there is nothing *within* a document for the retriever to get wrong. The comparison is therefore dominated by chunks-per-document rather than by cut quality, which favours the coarser strategy for a reason that disappears as soon as a document exceeds the budget. Two decisions were still taken from it, because they hold for the right reason:

- **Table isolation was removed.** Giving every table its own chunk forces a flush before and after it, so an invoice with two tables could not produce fewer than three chunks however short it was (measured mean 47 tokens against a 220-token budget). Packing tables without ever splitting them moved chunk-level R@1 from **0.589 to 0.728** and MRR from **0.679 to 0.818** on the development split. The grid is still never cut, which was the actual requirement — isolation was a stronger constraint than the problem needed.
- **The section break level was lowered from 2 to 1**, cutting only at top-level headings (measured R@1 0.728 → 0.740). Level 0, no heading cuts at all, measured 0.766 and was deliberately **not** adopted: on this corpus it degenerates to one chunk per document, which is exactly what the extra 0.026 R@1 — about four queries out of 158 — is measuring, while the cost of ignoring author-declared topic boundaries would be paid on every document longer than the budget.

## Potential improvements

1. **A cross-encoder reranker over the top 20.** The single largest expected quality gain, and deliberately not shipped: `ms-marco-MiniLM-L6-v2` would add ~90 MB and ~300 ms per query on CPU, against an explicit resource-efficiency criterion. It is the first thing to add if a GPU is available.
2. **Query-type routing.** An identifier-shaped query could skip the dense retriever entirely, and a natural-language question could skip BM25 — cheaper and more accurate than one fixed fusion weight for both.
3. **Field-aware retrieval over the extracted metadata.** Stage 2 already extracts `total_amount`, `iban`, `expiry_date` and friends; a structured lookup path would answer "what is the total" exactly rather than by ranking prose.
4. **Table-cell retrieval.** Table rows are currently retrievable only as part of a grid; indexing rows individually with their header would sharpen numeric queries.
5. **An ANN backend** (`hnswlib`) behind the existing `search_dense` interface, if the corpus ever exceeds ~10⁶ chunks. Below that a flat exact matmul is faster and loses no recall.

## Reproducing

```bash
python scripts/bench_stage3.py --split dev --tune   # fit fusion weight + threshold
python scripts/bench_stage3.py --split eval         # report
```
