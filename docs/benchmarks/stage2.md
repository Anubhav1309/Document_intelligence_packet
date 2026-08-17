# Stage 2 Benchmark — Document Structuring

Structure quality, processing statistics and resource cost.

8 packets, 47 pages, split `eval`, extraction mode `native`.

Structure is scored against the ground truth recorded by the generator when it *built* each document — its headings, its table grids, its field values — so the reference is independent of anything this pipeline inferred.

Two evaluation modes, and the difference between them is the point: **oracle spans** structures each true document and isolates Stage 2; **predicted spans** structures whatever Stage 1 returned and is the end-to-end figure. Reporting only the second would blame Stage 2 for Stage 1's boundary errors.

## 1. Structure quality

| metric | oracle spans | predicted spans | what it catches |
|---|---|---|---|
| token retention | 1.0000 | 1.0000 | text silently lost during structuring |
| heading precision | 1.0000 | 1.0000 | paragraphs promoted to headings |
| heading recall | 1.0000 | 1.0000 | headings missed → lost chunk boundaries |
| heading F1 | 1.0000 | 1.0000 | — |
| table detection rate | 1.0000 | 1.0000 | tables read as prose |
| table cell F1 | 0.9053 | 0.9053 | columns misaligned → corrupted numbers |
| key/value recall | 0.9583 | 0.9583 | identifying fields not extracted |
| **answers recoverable** | **1.0000** | **1.0000** | **the ceiling on Stage 3 recall** |

**`token retention` is the most important number here and the one most often skipped.** A structurer that silently drops a table or the last paragraph of every page still produces beautiful Markdown, and the loss only surfaces as unexplained retrieval failures three stages later. Headers, footers, page numbers and the machine-readable zone of an identity document are *intentionally* excluded from the content, so they are removed from the reference rather than counted as loss.

It earned its place during development. A 0.46% gap turned out to be stripped list markers: removing `1.` from a list item's body is correct — a marker is presentation and pollutes retrieval — but discarding it renders `1. / 2. / 3.` as three identical bullets, so text elsewhere referring to "step 2" stops resolving. Markers are now stored on the block and re-emitted in both projections, and retention is 1.0: the structured representation is losslessly reversible to the extracted text. Nothing about the output looked wrong; only the metric did.

**`table cell F1` is measured separately from detection** because a table can be detected and still be useless: misaligned columns in an invoice are worse than no table at all. Cells are keyed on `(row, value)` rather than `(row, column index)`, so a recovered table with one extra leading empty column is not scored as total failure for a cosmetic offset.

**`answers recoverable`** is the share of known answer strings that survive into some chunk. It ties Stage 2 to the actual objective — structure that loses the answer has failed however clean it looks — and it is the hard ceiling Stage 3 inherits.

## 2. Processing statistics

| statistic | oracle spans | predicted spans |
|---|---|---|
| documents | 33 | 33 |
| blocks | 413 | 413 |
| blocks per page | 8.79 | 8.79 |
| sections | 141 | 141 |
| max heading depth | 4 | 4 |
| tables | 24 | 24 |
| key/value blocks | 75 | 75 |
| documents with extracted metadata | 33 | 33 |
| ms / page | 0.59 | 0.56 |

Block type distribution (predicted spans): `heading` 117, `paragraph` 110, `key_value` 75, `list_item` 45, `table` 24, `title` 20, `page_number` 12, `machine_readable` 10

## 3. Chunking strategy

| strategy | n chunks | mean tokens | p90 | min | max | tiny share | with heading path | answers recoverable | ms/page |
|---|---|---|---|---|---|---|---|---|---|
| structured | 44 | 78.7 | 131 | 5 | 214 | 0.2500 | 0.9091 | 1.0000 | 0.47 |
| fixed | 33 | 104.9 | 137 | 61 | 214 | 0.0000 | 0.0000 | 1.0000 | 0.31 |

Retrieval quality per strategy is in the Stage 3 report, which is where it belongs. What is compared here is what the chunk sets *look like* — size distribution, fragmentation, how much text keeps a heading path — and whether the answers survive at all.

### Design decisions and their reasons

- **Tables are atomic.** Splitting one loses the header row from the second half, which is where the column meaning lives. A table over budget becomes its own chunk and is allowed to exceed it. A table chunk is also never a merge target, so prose cannot be absorbed into a grid.
- **Cut at major section starts, not every heading.** An earlier version cut at every section boundary and produced a mean chunk of 26 tokens against a 220-token budget — one chunk per heading on documents with short sections. Those fragments match nothing individually and still cost an embedding each.
- **Headings are kept inside the chunk text**, not only in metadata. A heading is the author's own summary of the passage that follows and the strongest lexical anchor in it.
- **Small overlap (48 tokens).** Large overlaps compensate for naive fixed-size chunking; structure-aware cutting already puts most cuts at safe places, and overlap costs index size and duplicates evidence in results.
- **JSON is canonical, Markdown is a projection.** Markdown cannot carry a page reference per block and page references are a hard Stage 3 requirement. Markdown is still produced because it is what downstream language models read best and because a wrong heading is obvious in Markdown and invisible in a JSON blob.

## Reproducing

```bash
python scripts/bench_stage2.py --split eval
```
