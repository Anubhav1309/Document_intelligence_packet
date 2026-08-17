# Sample outputs

One packet followed end to end, with every intermediate artifact written out, so the input to
each stage is visibly the output of the previous one.

**Input:** `data\synthetic\eval\packet_01.pdf` — 4 pages, extraction mode `both`. Nothing tells the
system how many documents it contains or where they start.

**Result:** 4 pages → **3 documents** → 5
retrievable chunks → 9 queries answered.

| document | pages | type | topic | title |
|---|---|---|---|---|
| `Document A` | 1–2 | Invoice | Financial | INVOICE |
| `Document B` | 3–3 | Resume | Personal record | Sofia Kim |
| `Document C` | 4–4 | Passport | Personal record | PASSPORT / PASPOORT |

## Files

| file | stage | what to look at |
|---|---|---|
| `00_input.txt` | — | what went in |
| `01_ingest_summary.txt` | 0 | per-page routing: which extractor was chosen and **why**, plus the agreement between the two when both ran |
| `01_ingest_page1.json` | 0 | one `PageRecord` in full: both extractions, the `Line` primitive with font size / bold / column segments, and the pixel layout features |
| `02_stage1.txt` / `.json` | 1 | the brief's output format — page ranges, types, and the two *different* confidences |
| `03_stage2_*.md` | 2 | the Markdown projection: hierarchy, reconstructed tables, YAML front matter carrying provenance |
| `03_stage2_*.json` | 2 | the canonical representation — every block with its type, page and bbox; tables as cell grids |
| `04_stage3_queries.txt` | 3 | evidence with document id, page reference and score. The last query is deliberately unanswerable |
| `04_stage3_queries.json` | 3 | the same, machine-readable, including per-retriever score components |
| `05_summary.json` | all | counts and per-stage timings for the whole run |

## Three things worth noticing

1. **`01_ingest_summary.txt` records a routing decision per page.** The pipeline runs the native
   text layer and OCR, records both, and states which it kept and why. `agree=` is bag-of-words
   F1 between the two — the cheapest available proxy for extraction quality on a page with no
   ground truth.
2. **`02_stage1.txt` reports two confidences that are not the same kind of number.**
   `boundary_confidence` is a calibrated probability; `type_confidence` is a softmax over cosine
   similarities and is **not** calibrated. `type_margin` — standard deviations clear of the
   runner-up — is the interpretable one, and the classifier abstains rather than guessing.
3. **The last query in `04_stage3_queries.txt` has no answer in the corpus**, and neither does
   the feasibility-study one (this packet holds an invoice, a resume and a passport). Both are
   flagged, from the *absolute* query–chunk cosine — comparable across queries, where the fused
   ranking score is not: min–max normalisation forces the top hit to 1.0 whether or not it is
   relevant. Note that one *answerable* query is also flagged. That is the measured operating
   point, not a bug: the threshold was fitted on the development split at **TPR 0.766 / FPR
   0.000**, i.e. deliberately biased toward never missing a genuine no-answer, at the cost of
   ~23% of answerable queries being marked uncertain. For evidence retrieval a confident wrong
   citation is worse than an unnecessary hedge; `artifacts/stage3/config.json` holds the
   threshold if a deployment wants the other trade.

Regenerate with `python scripts/make_samples.py`.
