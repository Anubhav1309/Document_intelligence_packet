# System Architecture

## The whole system in one view

```mermaid
flowchart TB
    PDF["packet.pdf<br/>(N pages, M independent documents)"]

    subgraph S0["Stage 0 · Ingestion"]
        direction TB
        R["render once @150 dpi<br/><i>pypdfium2</i>"]
        L["layout features from PIXELS<br/>ink density · margins · 32-band row profile"]
        NAT["native text layer<br/>char boxes + exact font size + font name"]
        OCR["OCR fallback<br/><i>tesseract, image_to_data</i>"]
        ROUTE{{"router<br/>native clean enough?"}}
        R --> L
        R --> NAT
        R --> OCR
        NAT --> ROUTE
        OCR --> ROUTE
    end

    LINE["<b>Line</b> primitive<br/>text · bbox · font size · bold · column segments<br/><i>identical shape from both extractors</i>"]
    PACKET[("packet.json<br/><b>Packet</b>")]

    subgraph S1["Stage 1 · Packet Intelligence"]
        direction TB
        FEAT["transition features (one row per PAGE PAIR)<br/>lexical · page markers · neighbour similarity · opening cues"]
        GBM["boundary scorer<br/><i>LightGBM, 0.4 MB</i> → isotonic calibration"]
        GEO["geometry prior<br/>bounded log-odds adjustment"]
        VIT["semi-Markov decode<br/>empirical document-length prior"]
        CLS["zero-shot type + topic<br/>centred prototypes, z-margin abstention"]
        FEAT --> GBM --> GEO --> VIT --> CLS
    end

    EMB["<b>shared encoder</b><br/><i>multilingual-e5-small</i><br/>118M params · 384-dim<br/>ONE model, THREE jobs"]

    SPANS[("stage1.json<br/><b>DocumentSpan[]</b><br/>pages · type · confidence")]

    subgraph S2["Stage 2 · Structuring"]
        direction TB
        BLK["block classification<br/>title · heading · paragraph · list<br/>table · key/value · header/footer"]
        HIER["section hierarchy<br/>heading levels → tree"]
        META["metadata extraction<br/>type-aware field patterns"]
        CHK["structure-aware chunking<br/>tables atomic · heading path carried"]
        BLK --> HIER --> META --> CHK
    end

    DOCS[("documents/<br/><b>StructuredDocument</b><br/>JSON (canonical) + Markdown")]

    subgraph S3["Stage 3 · Evidence Retrieval"]
        direction TB
        BM["BM25<br/><i>own implementation</i>"]
        DEN["dense vectors<br/><i>flat numpy, exact</i>"]
        FUSE["normalised score fusion"]
        SPAN["evidence span selection<br/>sentence / table-row windows"]
        BM --> FUSE
        DEN --> FUSE
        FUSE --> SPAN
    end

    Q["query"]
    EV["<b>Evidence[]</b><br/>text · doc_id · page ref · score · components"]

    PDF --> R
    ROUTE --> LINE
    L --> PACKET
    LINE --> PACKET
    PACKET --> FEAT
    EMB -.->|page vectors| FEAT
    EMB -.->|label prototypes| CLS
    EMB -.->|chunk vectors| DEN
    CLS --> SPANS
    SPANS --> BLK
    PACKET -.->|Line objects| BLK
    CHK --> DOCS
    DOCS --> BM
    DOCS --> DEN
    Q --> BM
    Q --> DEN
    SPAN --> EV

    classDef store fill:#1f6f8b,stroke:#0b3c49,color:#fff
    classDef model fill:#6a4c93,stroke:#3d2b57,color:#fff
    class PACKET,SPANS,DOCS store
    class EMB,GBM model
```

## Why the stages are separated by files, not function calls

Every arrow between stages is a JSON document on disk (`packet.json`, `stage1.json`,
`documents/*.json`, `index/`). That is a deliberate cost — serialisation is not free — bought for
three things:

1. **Independent iteration.** Changing a Stage 2 heading rule does not re-OCR the packet.
   During development the Stage 2 rules were re-run hundreds of times against a cached
   `packet.json`; re-ingesting each time would have made that loop 100× slower.
2. **Independent benchmarking.** Each stage is measured on its own inputs *and* on the previous
   stage's real output. The gap between "oracle spans" and "predicted spans" in the Stage 2
   report exists only because the two can be fed separately.
3. **Independent replacement.** Nothing downstream of Stage 0 imports `pypdfium2` or
   `pytesseract`. Swapping the OCR engine is a change to one module.

## The two contracts that carry the design

### `Line` — one primitive from two extractors

```
Line(text, x0, y0, x1, y1, size, bold, conf, segments)
```

The native path reads character boxes from pdfium and gets the **exact** font size and font
name; the OCR path measures word boxes and gets the 80th-percentile height. Both emit `Line`.
Consequences:

- Every Stage 2 heuristic is written once and runs identically on born-digital and scanned pages.
- Thresholds are expressed as ratios to the page's own body size, because the two paths report
  size on different scales (pdfium reports the font size, tesseract measures ink height at
  ~0.7× of it). No absolute point size appears anywhere in Stage 2.
- `segments` preserves gap-separated runs within a line. A PDF has no table object: the *only*
  evidence that four values on one baseline are four cells is that they sit at four repeated x
  offsets, and collapsing a line to one string destroys it permanently.

### `Chunk` — the retrievable unit that remembers where it came from

```
Chunk(chunk_id, packet_id, doc_id, doc_type, text, pages, heading_path, block_types, ...)
```

`pages` and `doc_id` are what turn a retrieved vector back into the citation the brief asks for.
`heading_path` is prepended at embedding time: `Total due EUR 13,840.86` is unretrievable alone,
`INVOICE > Line items > Total due EUR 13,840.86` is not.

## Where the intelligence actually is

Three decisions do most of the work; everything else is plumbing around them.

**1. A boundary is a property of a page *pair*, and a packet is a *sequence*.**
Features are built per transition, and the segmentation is chosen by dynamic programming over
the whole packet rather than by thresholding each page. One spurious boundary in the middle of a
report destroys *two* documents under exact-match scoring — the errors are not independent, so
the decision should not be either.

**2. The two label sources are used for different things.**

| source            | pages  | boundaries | geometry | types | used for                    |
|-------------------|--------|-----------:|:--------:|:-----:|-----------------------------|
| OpenPSS (real)    | 60,133 | yes        | no¹      | no    | training the boundary model |
| synthetic (built) | 83     | yes        | yes      | yes   | fitting priors, all Stage 2/3 metrics |

¹ 224 px thumbnails; pixel-layout features measured at −0.002 F1, inside seed noise.

Training one model on the union would give geometric features a column that is NaN for 99% of
rows — never split on, silently dead at inference exactly where they matter. So geometry enters
as an explicit bounded prior with **one** fitted scalar, not as twelve features fitted on 83
pages.

**3. One encoder, three jobs.**
`multilingual-e5-small` produces page vectors for boundary features, label-description
prototypes for zero-shot classification, and chunk vectors for retrieval. Loading it once costs
one model in memory instead of three and makes type classification essentially free — one
embedding per *document* plus a 384×N matmul. It is also the single largest thing in the
deployment (448 MB of the ~449 MB total), which is why the size table in the Stage 1 report
separates "what this project trained" (< 1 MB) from "one off-the-shelf encoder".

## Resource shape

Measured on 4 CPU threads (no GPU), median over repeats.

```
                        per page        notes
ingest, native text     ~40-85 ms       render + char boxes + layout
ingest, OCR            ~520-720 ms      the dominant cost in the whole system
embed, e5-small          ~6 pages/s     at the 1200-char default truncation
                        ~13 pages/s     at 512 chars (used for training)
features + score           ~1 ms        LightGBM over 17 features
semi-Markov decode        ~0.05 ms      O(n · max_len)
Stage 2 structuring        ~1.5 ms      pure Python over Line objects
query, lexical spans      ~40-90 ms     1 query encode + BM25 + one matmul
query, dense spans      ~900-1200 ms    one batched encode over candidate windows
```

The two encoder rows are why span selection defaults to lexical and why training truncates: the
encoder is the only component whose cost is worth trading quality against, and both trades are
measured in the Stage 3 and Stage 1 reports rather than assumed.

The headline optimisation is therefore *avoiding OCR*, not tuning the model — which is exactly
what the Stage 0 router does. Everything the project trained is under a megabyte; the footprint
is one shared encoder.

## Failure isolation

Each stage's characteristic failure is designed to degrade rather than corrupt:

| stage | failure | designed response |
|-------|---------|-------------------|
| 0 | no text layer and no tesseract | `mode` requiring OCR raises immediately rather than returning empty pages that look like a model failure later |
| 0 | grey scan, background darker than a fixed ink threshold | ink threshold is estimated per page from its own bright majority |
| 1 | no trained model artifact | falls back to the transfer-safe rule cascade, which is also the benchmark baseline |
| 1 | type genuinely ambiguous | abstains with `Unknown` rather than guessing; coverage is reported next to accuracy |
| 2 | table not detected | degrades to ordinary lines that still retrieve on content (detection is deliberately conservative) |
| 2 | text silently dropped | `token_retention` is measured per document and is a defect if < 0.98 |
| 3 | query the corpus cannot answer | absolute cosine, comparable across queries, flags `likely_no_answer`; the fused score cannot do this because min-max forces the top hit to 1.0 |
| 3 | encoder mismatch against a stored index | load warns loudly — query and passage vectors would otherwise be silently incomparable |
| any | no encoder weights available | deterministic hashing encoder keeps every code path exercised; the packet metadata always records which encoder ran |
