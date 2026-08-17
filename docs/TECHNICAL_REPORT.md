# Document Packet Intelligence & Evidence Retrieval — Technical Report

**Detailed tables are in the benchmark reports** ([Stage 1](benchmarks/stage1.md) ·
[Stage 2](benchmarks/stage2.md) · [Stage 3](benchmarks/stage3.md)), which are generated from the
benchmark JSON rather than written by hand. This report is the reasoning; the system diagram is
in [ARCHITECTURE.md](ARCHITECTURE.md).

---

## 1. Problem understanding

The brief asks for five things. Read carefully, they are not five problems but two, plus
plumbing:

| asked for | actually is |
|---|---|
| detect document boundaries | one problem: **segment a sequence** |
| group pages into documents | the same problem, stated as its output |
| classify document types | a second problem, with **no labelled data available** |
| structured representation | a means to the fifth, not an end |
| retrieve relevant evidence | the objective everything else serves |

Three consequences shaped the whole design.

**A boundary is a property of a page *pair*, and a packet is a *sequence*.** Building features
per page and thresholding each one independently is the obvious approach and it is wrong in a
specific way: an isolated false positive in the middle of a report splits it into two, losing
*both* under any exact-match grouping metric. The errors are not independent, so the decision
should not be either. Every feature is therefore built per transition, and the segmentation is
chosen by dynamic programming over the whole packet.

**Grouping is not a second stage.** "Detect boundaries" and "group pages" are the same decision
viewed from two sides. Implementing them separately would allow them to disagree.

**Retrieval is the objective, so structure is judged by what it enables.** Stage 2 could be
scored on how pretty its Markdown is. Instead its headline metric is `answer_retrievability` —
the share of known answers that survive into some chunk — because structure that loses the
answer has failed however clean it looks. That number is also the hard ceiling on Stage 3's
recall, which is why the two reports quote it side by side.

### The data problem, which turned out to be the real problem

The brief names DocSplit v2. It is published as an **evaluation benchmark** and distributes no
public train/validation split, so developing against it means training on the benchmark — which
the brief's own restrictions rule out. OpenPSS (`nutrientdocs/openpss-mirror`) is the closest
public substitute that is genuinely a development corpus: 89,491 real scanned pages, 76 page
streams, real page-level boundary labels.

But OpenPSS can only measure *one* of the five requirements:

| | boundaries | page geometry | document types | structure | retrieval |
|---|:--:|:--:|:--:|:--:|:--:|
| OpenPSS | ✅ 60k pages | ❌ 224 px thumbnails | ❌ none | ❌ none | ❌ none |
| synthetic (`dpi.synth`) | ✅ | ✅ | ✅ | ✅ | ✅ |

So a second corpus was built. `dpi.synth` generates business-document packets — invoices,
resumes, passports, reports, letters, memos, forms, emails — and records the ground truth *as it
writes the PDF*: page ranges, types, headings, table grids, field values, and question/answer
pairs. Ground truth and rendering come from the same call, so they cannot drift apart.

The two corpora are reported separately and **never averaged**. The synthetic numbers are high
because the input is clean born-digital text; they establish that the mechanisms are correct. The
OpenPSS numbers establish behaviour on genuinely degraded scans. Presenting either alone would
misrepresent the system.

---

## 2. System architecture

Four stages, each consuming and producing JSON on disk.

```
packet.pdf
  → Stage 0  Packet(PageRecord[])        native text + OCR, layout from pixels
  → Stage 1  DocumentSpan[]              boundaries · groups · type · confidence
  → Stage 2  StructuredDocument[]        hierarchy · tables · metadata · chunks
  → Stage 3  Evidence[]                  text · doc_id · page ref · score
```

Serialising between stages is not free, and it buys three things that mattered constantly during
development: Stage 2 rules could be re-run hundreds of times against a cached `packet.json`
instead of re-OCRing; each stage is benchmarked on both its own inputs *and* the previous stage's
real output (the "oracle spans vs predicted spans" split in the Stage 2 report exists only
because of this); and nothing downstream of Stage 0 imports `pypdfium2` or `pytesseract`, so the
OCR engine is a one-module change.

### The two contracts that carry the design

**`Line`** — `text · bbox · size · bold · segments`. The native path reads character boxes from
pdfium and gets the *exact* font size and font name; the OCR path measures word boxes. **Both
emit `Line`**, so every Stage 2 heuristic is written once and runs identically on born-digital
and scanned pages. Because the two paths report size on different scales (pdfium reports the font
size, tesseract measures ink height at ~0.7× of it), no absolute point size appears anywhere in
Stage 2 — every threshold is a ratio to the page's own body size.

`segments` preserves gap-separated runs within a line. A PDF has no table object: the *only*
evidence that four values on one baseline are four cells is that they sit at four repeated x
offsets. Collapsing a line to one string destroys that permanently, and no later stage can
recover it.

**`Chunk`** — carries `doc_id`, `pages` and `heading_path`. The first two are what turn a
retrieved vector back into the citation the brief requires. The third is prepended at embedding
time: `Total due EUR 13,840.86` is unretrievable alone; `INVOICE > Line items > Total due EUR
13,840.86` is not.

---

## 3. The most important design decisions

### 3.1 Two label sources, used for different things

The evidence, verified directly against the parquet files: every OpenPSS page image is
**224×224 RGB with a maximum pixel value of 137** — no white paper anywhere, and a full A4 page
shrunk to 224 px leaves body text one to two pixels tall. Exploratory work on this dataset before
this pipeline was written measured the contribution of pixel-layout features at **−0.002 F1**,
inside the ±0.004 seed noise; that number is quoted as prior context rather than as an output of
this codebase, which never loads the images at all. The verifiable fact — 224 px, and dark — is
sufficient on its own: there is no layout signal at that resolution to extract.

The trap: train one model on both corpora and the geometric features are NaN for ~99% of rows.
LightGBM would never split on them, so they would be **silently dead at inference exactly where
they matter most** — on business documents, where a font-size jump is the single strongest
boundary cue. Nothing would fail; the features would just never fire.

The decision: features are declared in two families and consumed differently.

- **`TEXT_FEATURES`** (17) — learned by LightGBM on OpenPSS. 60k real pages, real labels.
- **`GEOM_FEATURES`** (12) — consumed by an explicit **bounded log-odds prior** with **one**
  fitted scalar, fitted on the synthetic development packets.

Why a prior rather than a second model: with ~36 development pages, a twelve-parameter fit is
memorisation dressed as learning, and its contribution would be unreadable in the ablation. One
weight on a hand-specified prior with a documented direction per signal can be reported honestly
and cannot overfit in a way that matters.

The alternative considered and rejected: **fine-tune a cross-encoder over concatenated page
pairs.** It would very likely score higher on OpenPSS. It costs ~100× the inference budget per
transition, needs a GPU to be practical on a 5,000-page packet, and — decisively — would be
trained on Dutch email transitions and evaluated on English business documents. A 0.4 MB tree
ensemble over 17 features that runs in microseconds, consuming features chosen because they have
a *reason* to transfer (printed page markers, neighbour similarity, opening cues), is the better
engineering trade against an explicit resource-efficiency criterion.

### 3.2 Segmentation by semi-Markov decoding, not thresholding

A two-state HMM with fixed transition probabilities implies **geometric** document lengths. The
measured distribution is not geometric: on OpenPSS 28.8% of documents are exactly 1 page and the
median is 2, which no geometric law can represent — forcing one systematically merges short
documents.

So segment lengths are scored directly against the empirical distribution. For a candidate
document covering pages `i…j−1`:

```
score = log P(length = j−i) + log p[i] + Σ log(1 − p[k])   for k in i+1…j−1
```

*This length is plausible*, *page i really does start a document*, and *none of the pages inside
it do*. Dynamic programming maximises the total in O(n · max_len) — 0.05 ms/page.

**What the experiment actually showed, which is not what I expected.** Tuned independently on
each corpus, the duration prior's weight was driven to **zero on both** — OpenPSS validation
streams selected `prior_weight=0.0, bonus=1.0`, and so did the synthetic development split. The
empirical length distribution, as a *multiplicative prior*, does not earn its place on either
corpus. (An earlier measurement appearing to show it actively harming business documents was
using the **untuned fallback** prior at full weight, not a fitted one; that is a fair criticism of
an unfitted default, not of the duration model.)

**What does earn its place is the rest of the decoder.** The segment `bonus` — a per-segment
log-space reward, i.e. an operating point — turned out to be the single most valuable knob in
Stage 1, for a reason that only became visible once the trained model was in place (§3.4): with a
scorer whose absolute scale is wrong for the domain, global decoding with a tuned bonus recovers
almost everything a fixed threshold loses. Measured on the development split with the shipped
ensemble: exact-segment F1 **0.384 with thresholding → 1.000 with decoding**.

So the honest summary is: *the duration term is not what makes the decoder valuable; deciding the
whole segmentation jointly, with a tunable operating point, is.* The duration prior is kept —
implemented, exposed as `prior_weight`, and shipped at 0.0 — because it is the right model for a
corpus whose length distribution is known and stable, and because reporting a component measured
to zero is more useful than deleting the evidence. `--no-decoder` is a first-class ablation, and a
unit test asserts the property the duration model exists for: an isolated weak spike inside a long
document must not split it, where thresholding does.

### 3.4 A trained model that does not transfer, and what to ship instead

The most consequential finding, and one I did not anticipate. Measured separately, the two
boundary scorers are near mirror images:

| scorer | OpenPSS test-dedup F1 | synthetic dev segment F1 |
|---|---|---|
| rule cascade (untrained) | 0.5011 | **1.0000** |
| LightGBM (OpenPSS-trained) | **0.7070** | 0.1667 |

The model gains **+0.206 F1 over the untrained baseline on OpenPSS** with a memorisation gap of
−0.005 — it is genuinely learning, not recalling. On business documents it predicts *no boundaries
at all*.

The diagnosis matters more than the number: its **ranking transfers, its calibration does not**.
True boundaries score 0.184 on average against 0.106 for continuations — real separation — but
every score falls in [0.07, 0.35], below the 0.50 operating point fitted on OpenPSS validation. At
a threshold of 0.10 the same scores reach F1 0.784. This is domain shift in the score *scale*, not
a broken model, and it is the concrete form of a general rule: **a fixed absolute threshold does
not transfer across domains.**

That shape is exploitable. The cascade encodes high-precision structural cues — a printed "Page 2
of 7", a document-opening word, a salutation — that are *rare in OpenPSS and therefore unlearnable
from it*; the model learns lexical and semantic regularities the cascade cannot express. Five
combination strategies were measured on both corpora (`scripts/exp_scorer_fusion.py`), and the
shipped choice, log-odds averaging, **does not win the balanced metric** — `cascade_override`
leads it by 0.0075 harmonic mean. It is shipped anyway because that margin is far below the
resolution of a 6-packet / 6-stream evaluation; because the stated target is business documents,
where log-odds averaging matches the best available result exactly and `cascade_override` gives up
0.106; and because `cascade_override` wins through a special case (fire only where a page marker
exists) whose behaviour on a third, unseen domain is harder to predict than a rule with no special
case at all. Full table in `EnsembleScorer` and the Stage 1 report; `load_scorer(prefer=...)`
selects any single component for a deployment that knows its domain and disagrees.

### 3.3 Zero-shot type classification

Two facts decide this. **OpenPSS has no type labels at all.** And the obvious supervised
alternative, RVL-CDIP (16 classes, 400k pages), **does not contain `Passport`** — a class the
brief's own example output names, and which appears in no common public type-labelled corpus. A
closed-set classifier trained on RVL-CDIP is *structurally incapable* of ever emitting the right
answer for the example the brief itself gives.

Since the evaluation taxonomy is unknown, anything trained on a fixed label set is a bet on
guessing it. Zero-shot prototype matching avoids the bet: each type is described in words, the
descriptions are embedded, and a document is assigned the nearest. Changing the taxonomy is
editing a dictionary — no retraining, no labelled data, and the label set can be swapped at
inference time.

Three details that turned out to matter more than the choice itself:

1. **Prototype centring.** Every class description is a short piece of document-ish prose, so
   they share a large common direction carrying no class information. Measured on the shipped
   taxonomy: mean inter-class prototype similarity is **+0.886** uncentred (min +0.853, max
   +0.921) — every class sits almost on top of every other, so every document scores nearly the
   same against all of them and the argmax is close to arbitrary. Subtracting the mean prototype
   drops it to **−0.111**, and the spread of one document's scores across the ten classes widens
   from 0.086 to 0.268 — a 3× larger margin for the same encoder and the same text.
2. **Margins in standard deviations, not raw cosine.** Absolute cosine margins from a small
   multilingual encoder are ~0.005 wide and drift with text length, so any fixed cosine cutoff is
   meaningless across documents. "The winner is *N* σ clear of the runner-up" is stable, and the
   classifier **abstains** below a threshold rather than guessing.
3. **Two independent axes.** An early version mixed FORM (Email, Letter, Memo) with CONTENT
   (Meeting notes, Report, Financial) in one mutually-exclusive taxonomy. That makes some
   documents unclassifiable *in principle*: an email whose body is the minutes of a meeting is
   genuinely both, so a form-based rule and a content-based prediction disagree while neither is
   wrong. Exploratory work on OpenPSS before this pipeline measured that disagreement at ~42%
   agreement on Email, with the errors going almost entirely to Meeting notes — quoted as the
   prior observation that motivated the split, not as an output of this codebase. Splitting the
   axes removes the contradiction by construction and returns strictly more information, at the
   cost of one matrix multiply.

---

## 4. Technology selection

| choice | why | evaluated instead |
|---|---|---|
| **pypdfium2** | Apache/BSD; no external binary in the image | **PyMuPDF** — nicer word-box API, but AGPL, a real constraint for anything shipped. Layout comes from pixels, so its advantage does not apply. **pdfplumber** — slower, and its word grouping is what this code needed to control. |
| **pdfium raw char API** (`FPDFText_GetFontSize`, `GetFontInfo`, `get_charbox(loose=True)`) | exact font size and font name per character | `count_rects` is far cheaper but carries no font info, and rect height is *not* a size proxy — a run with a descender is ~25% taller at the same size, enough to scramble heading levels. |
| **tesseract** via `image_to_data` | mature, permissive, per-word geometry **and** confidence | `image_to_string` — no geometry, so OCR pages could not be structured. **EasyOCR / PaddleOCR** — better on hard scans, ~10× the model size and no clear win on business documents. |
| **multilingual-e5-small** | 118M params / 384-dim, the smallest encoder still competitive on retrieval; multilingual (development corpus is Dutch, target likely English); asymmetric `query:`/`passage:` prefixes match all three jobs | **e5-base** — 3× the size for a few nDCG points. **all-MiniLM-L6-v2** — smaller and faster, English-only, unusable for Dutch development. **bge-m3** — stronger and ~2 GB. |
| **LightGBM** | 0.4 MB artifact, microsecond inference, native NaN handling — which matters because "no evidence" is genuinely different from "measured zero" | **logistic regression** — cannot express the tiered interactions the cascade encodes. **cross-encoder** — see §3.1. |
| **isotonic calibration** | `scale_pos_weight` deliberately distorts the score distribution, so raw outputs are rankings; the decoder multiplies them by a length prior, which is only meaningful for real probabilities | **Platt scaling** — assumes a sigmoid shape the tree outputs do not have. |
| **BM25, own implementation** | ~50 lines; the tokeniser stays the same one used everywhere else, and term statistics are inspectable when a result needs explaining | **rank-bm25** — a dependency for fifty lines, with its own tokeniser. |
| **flat numpy vector index** | exact, ~2 ms over 20k chunks, no server, no build step, no approximate-recall caveat | **FAISS / HNSW / Qdrant** — start winning around 10⁶ vectors, two orders of magnitude above this workload. Adopting one here costs operational complexity and *loses* recall to approximation, for a latency budget already met. |
| **rule-based layout analysis** | ~1 ms/page, consumes `Line` objects so it needs no page image | **LayoutLMv3 / DiT / DocLayNet detectors** — better on multi-column and magazine layouts; ~200 MB and 100–300 ms/page on CPU, they consume images (throwing away the native fast path), and they still would not remove this code, since a region detector labels boxes and the text still has to be read out in order and assembled into a hierarchy. |
| **no LangChain / LlamaIndex** | this pipeline *is* the orchestration; a framework would add indirection over ~10 call sites | — |

Runtime dependencies: 8 packages. `scikit-learn` is used at **training** time only — inference
replays the stored isotonic knots via `np.interp`, so no sklearn version pin follows the model
artifact.

---

## 5. Evaluation methodology

### The principle applied throughout

Every threshold, weight and knob is fitted on a **dev** split and reported on a held-out **eval**
split, with different document-type *sequences* in each so eval tests generalisation rather than
recall of a layout already seen. Fitted quantities: the geometry-prior weight, the decoder's
prior weight and bonus, the retrieval fusion weight, and the no-answer threshold. Report tables
are rendered from benchmark JSON by `scripts/make_reports.py` — never hand-copied, so a report
cannot drift from the run that produced it.

### Metric choices, and what each exists to catch

**Accuracy is deliberately absent from Stage 1**: ~72% of pages are continuations, so "always
predict 0" scores 72% and carries no information. Three levels are reported instead, because a
system can be good at one and bad at another — boundary P/R/F1 (fine-grained, all errors equal),
**exact-segment F1** over `(start, end)` spans (the brief's own output format, and unforgiving:
one wrong boundary destroys two documents), and **Pk / WindowDiff** (partial credit, which
distinguishes "off by one page" from "completely wrong"). `page_grouping_accuracy` weights a
document by length, so recovering a 40-page report intact counts for more than a 1-page memo.

Two choices are not obvious and matter more than the metric list:

**The test split is deduplicated at the *transition* level.** ~20% of OpenPSS test transitions
appear verbatim in train with labels intact. A fixed-threshold rule has no parameters and cannot
memorise; a trained model can, so comparing them on the raw split would credit the model with a
boost the baseline never had. The label depends on the relationship between two pages, so the page
*pair* is the unit a model could memorise and therefore the unit of deduplication. The
`memorisation_gap` between splits is reported for every variant.

**Coverage is reported next to type accuracy, never folded in.** An abstention is neither correct
nor wrong; collapsing the distinction lets a classifier look accurate by answering only easy
cases. Type is also scored twice — on oracle spans (isolating the classifier) and on predicted
spans (end to end) — because otherwise a boundary error appears as a classification error.

**Stage 2's headline is `token_retention`**: a structurer that silently drops a table still
produces beautiful Markdown, and the loss surfaces only as unexplained retrieval failures later.
Table *cell* F1 is measured separately from table *detection*, because a detected table with
misaligned columns is worse than no table.

### Stage 3: building a query set that measures something

Neither corpus has retrieval labels, so the query set determines whether the numbers mean
anything.

**Rejected — "generate a query from each chunk with an LLM."** The standard shortcut. Query
vocabulary is drawn from the chunk it came from, so lexical retrieval scores near 1.0 and the
evaluation mostly measures paraphrase overlap. Worse, the grader inherits the system's failure
mode: if Stage 2 mangled a chunk, the generated query is mangled the same way and retrieval still
"succeeds".

**Used instead — four families, each isolating one behaviour:** `fact` (questions authored by the
document generator *before* this pipeline ran, so their wording is independent of how Stage 2
chunked anything), `identifier` (bare identifiers — isolates BM25), `paraphrase` (synonyms
substituted and the document reference stripped — isolates the encoder), and `unanswerable`
(questions about documents not in the corpus, used only for false-positive analysis, since a
retriever always returns its top *k* and its behaviour on an unanswerable query must be measured
deliberately).

**Gold relevance is resolved against the chunks the pipeline actually produced**, with one
consequence stated plainly: when no chunk contains the known answer, the query is not scored as a
retrieval failure but recorded as an **answer-recoverability failure** — a Stage 1/2 defect.
Reporting the two separately is what distinguishes a ranking problem from a chunking problem, and
`answer_recoverable` accompanies every retrieval score.

Chunk-level and page-level relevance are both reported; the gap between them is what chunking
costs.

---

## 6. Benchmark results

Full tables are in the [benchmark reports](benchmarks/), generated from the benchmark JSON.
Headline figures:

| stage | metric | result |
|---|---|---|
| 1 | boundary F1, deduplicated (OpenPSS, 34,457 train / 25,676 test real scanned pages) | **0.7070** ± 0.0075 vs **0.5011** untrained baseline |
| 1 | memorisation gap | -0.0049 — generalising, not recalling |
| 1 | zero-shot type classification | macro F1 0.7285; 0.862 accurate when answering at 0.879 coverage |
| 2 | token retention | **1.0000** — losslessly reversible to the extracted text |
| 2 | heading P/R/F1 · table cell F1 | 1.000/1.000/1.000 · 0.9053 |
| 2 | answers surviving into a chunk | 1.0000 (Stage 3's ceiling) |
| 3 | R@1 / MRR / nDCG@5, held-out eval | **0.6976** / **0.7950** / 0.8050 |
| 3 | page-level R@1 (the brief's output format) | 0.7463 |
| 3 | unanswerable-query detection | AUC 0.9005, FPR 0.000 at TPR 0.766 |
| 3 | query latency, median / p95 | 37 / 49 ms |

The one figure that must be read with its caveat: **the synthetic boundary task is saturated**
(§5) — every configuration including the untrained cascade scores exact-segment F1 1.000, so that
table demonstrates the mechanisms fire and ranks nothing. OpenPSS is the discriminating boundary
measurement.

The Stage 3 ablation is where the hybrid earns its place, because the two retrievers fail in
opposite directions and a single average hides it:

| configuration | R@1 | MRR | identifier R@1 | paraphrase R@1 |
|---|---|---|---|---|
| lexical only (BM25) | 0.6878 | 0.7859 | 0.943 | 0.450 |
| dense only (e5-small) | 0.6244 | 0.7351 | 0.429 | 0.537 |
| hybrid RRF | 0.6244 | 0.7498 | 0.514 | 0.475 |
| **hybrid normalised (SHIPPED)** | 0.6976 | 0.7950 | 0.943 | 0.463 |

An identifier has no semantics to embed; a natural-language question shares no terms with its
answer. RRF — the usual fusion — *destroys* identifier retrieval, exactly as predicted before
measuring: it discards magnitude and cannot tell "the top hit contains the exact IBAN" from "the
top hit shares one common word".

**Resources, measured not estimated** (4 CPU threads, no GPU):

```
model sizes                          latency
  boundary model (LightGBM)  ~0.4 MB    ingest, native      ~40-85 ms/page
  isotonic calibrator       <0.01 MB    ingest, OCR        ~520-720 ms/page   <- dominates
  type prototypes            0.025 MB   embed, e5-small      ~6 pages/s @1200 chars
  text encoder (e5-small)     449 MB                       ~13 pages/s @512 chars
  ---------------------------------     features + score       ~1 ms/page
  TRAINED BY THIS PROJECT    <1 MB      decode               ~0.05 ms/page
                                        Stage 2 structuring   ~1.5 ms/page
                                        query (lexical spans) ~40-90 ms
```

Two things follow. **The headline optimisation is avoiding OCR, not tuning the model** — which is
what the Stage 0 router does. And **everything this project trained is under a megabyte**; the
footprint is one off-the-shelf encoder shared by all three stages.

---

## 7. Error analysis

**Boundary detection.** The dominant residual error is *adjacent documents of the same type*:
three consecutive invoices from one supplier share letterhead, layout and vocabulary, so
neighbour similarity, font-size jump and margin reset all read as "continuation". The printed
page marker is then the only reliable signal, and only if the documents number their pages. The
eval corpus contains this case deliberately. Second is the trained model's
miscalibrated score scale (§3.4), which under-segments badly on its own (−77% with thresholding)
and is why the shipped scorer is an ensemble and the decoder supplies a tuned operating point. Blank
pages were measured on OpenPSS at a 0.033 boundary rate against 0.288 overall: they sit *inside*
documents, so `is_blank` is wired as a **negative** signal. Getting that sign wrong would have
been invisible and plausible.

**Type classification.** The measured confusion matrix (eval split, oracle spans) shows exactly
three failure modes, and each is a different kind of problem. **Letter → Form, 3/3**: the
generated letters lead with a letterhead and a `Our reference: …` line, which is also the opening
of an application form — the two prototypes are genuinely close and the letter class is losing
outright, the worst of the three. **Resume → Unknown, 3/5**: abstention, not error; short CVs give
the encoder little to separate, and the margin falls below threshold. **Report → Invoice, 1/4**
plus one abstention: a feasibility study containing a capex table full of euro amounts scores
against the invoice prototype, at margin 0.70σ — low confidence, correctly signalled.

Two of the three are the abstention mechanism working as designed (`Unknown` rather than a
confident wrong label); only Letter → Form is a substantive error. The fix is prototype
engineering — a `Letter` description anchored on salutation-and-signature rather than on
letterhead — but doing that against the *eval* split would be tuning on the reported set, so it is
listed as future work instead. `type_confidence` is a softmax over cosine similarities and is
labelled *not calibrated*; `type_margin` (median 1.07σ) is the interpretable number.

**Structure.** *Multi-column layouts are the principal known failure*: the block rules read
top-to-bottom by y-coordinate, so a two-column page interleaves into nonsense. Table detection is
deliberately conservative — a false table wrecks the paragraph it swallows, a missed one degrades
to lines that still retrieve on content — so recall is traded for precision on purpose. Two bugs
worth naming because both produced *plausible* output: sparse table rows (a subtotal row has a
label and an amount and nothing between) were assigned cells by position and silently shifted
every number one column left; and list markers were stripped and discarded, rendering "1./2./3."
as three identical bullets. The first is now nearest-column assignment with a test; the second was
found by chasing a 0.46% token-retention gap, and retention is now 1.0.

**Retrieval.** *Numeric answers inside prose* is the biggest gap: "Total due EUR 13,840.86" is
three tokens in a 400-word page, and "how much do I owe" matches the payment-terms paragraph more
strongly than the number. Both usually appear in the top 3 but rank 1 is often the wrong one;
field-aware retrieval over the metadata Stage 2 already extracts is the fix (§10). *Near-ties
between field rows* remain in dense key/value documents — "when does the passport expire" scores
`Passport No.` and `Date of expiry` within ~1% — after three mitigations each added on observing a
wrong answer: IDF weighting of query terms, within-chunk specificity weighting, and classifying
the machine-readable zone so it stops attracting date queries. The residual tie still returns the
right document and page. *False positives on unanswerable queries* are structural: the system
always returns its top *k*, and only an **absolute** score can detect it — the fused score cannot,
because min–max normalisation forces the top hit to 1.0 regardless. The raw cosine can, so every
result carries `likely_no_answer` with measured TPR/FPR; the threshold is encoder-specific and is
reported as `null` rather than `false` when the loaded encoder has none fitted.

## 8. Resource & performance analysis

Requirements for the shipped configuration: **CPU only**, ~1.2 GB RSS with everything loaded (of
which ~450 MB is the encoder and most of the rest is torch's runtime), ~500 MB of installed
dependencies with CPU-only torch, and <1 MB of trained artifacts. No GPU, no database, no
external service. A 9-page born-digital packet completes in roughly a second end to end; the same
packet scanned is dominated by OCR at ~0.5–0.7 s/page.

**If resource usage had to drop significantly**, in the order the measurements justify:

1. **Avoid OCR harder.** It is 90%+ of ingestion cost. The router already skips it for pages with
   a usable text layer; the next step is skipping it for *blank* pages (already done) and running
   it at a lower DPI for pages whose only job is contributing a similarity feature. Measured
   knee: 150 DPI on A4.
2. **Quantise or replace the encoder.** The encoder is 449 MB of the ~449 MB total and, at a
   measured 12-14 pages/s on 4 CPU threads, the second-largest latency cost after OCR. int8
   dynamic quantisation would be the first thing to try — expected to roughly quarter the size
   and improve CPU throughput materially, though I have not measured it here and would not quote
   a figure I have not run. Below that, `all-MiniLM-L6-v2` is 22M parameters — but English-only,
   which breaks Dutch development.
3. **Truncate page text before embedding.** Already exposed as `--emb-max-chars`, and used at 512
   for training: measured 6.3 → 12.2 pages/s, the difference between a 4-hour and a 2-hour
   training run. A page's boundary-relevant identity is concentrated in its opening.
4. **Drop the semantic features from Stage 1 entirely.** The ablation prices this exactly. On a
   corpus where printed page markers are common, `lexical + structural` alone is close, and it
   removes the encoder from Stage 1 completely — Stage 3 still needs it, but Stage 1 becomes free.
5. **Batch across packets.** The encoder's throughput is dominated by per-call overhead at small
   batch sizes; batching pages from several packets into one forward pass is a pure win in a
   throughput-oriented deployment.

**Scaling.** Everything is linear in pages and streamable; steady-state memory is set by the
encoder, not the corpus. The two components that would need replacing at large scale are the flat
vector index (beyond ~10⁶ chunks — `search_dense` is a narrow interface for exactly that reason)
and the in-process chunk list (beyond memory — the chunk store would become a real database).
Ingestion parallelises trivially per page; Stage 1 decoding is per stream and parallelises per
packet.

---

## 9. Trade-offs consciously made

| trade-off | chosen | cost accepted | why |
|---|---|---|---|
| accuracy vs latency in span selection | lexical | small measured quality loss | 77 ms vs 991 ms per query — a 13× latency difference for a marginal gain, on a criterion that explicitly prefers the cheaper solution |
| accuracy vs size in the boundary model | LightGBM + 17 features | a cross-encoder would score higher | 0.4 MB and microseconds vs ~100× the budget and a GPU; and the features chosen have a *reason* to transfer, which a Dutch-email-trained cross-encoder does not |
| exact vs approximate vector search | exact flat matmul | O(n) per query | at 20k chunks it is 2 ms and loses no recall; an ANN index adds a server and an approximation for a budget already met |
| recall vs precision in table detection | precision | tables missed | a false table corrupts a paragraph; a missed table still retrieves on its content |
| coverage vs correctness in type classification | abstain | ~15% `Unknown` | a confidently wrong type is worse downstream than an explicit unknown, and the brief asks for confidence |
| simplicity vs capability in layout analysis | rules | multi-column pages fail | ~1 ms/page vs 100–300 ms and 200 MB, and the detector would not remove the assembly code anyway |
| real data vs measurable data | both, separately | two corpora to maintain | either alone measures at most one of the five requirements |
| which scorer ships | log-odds ensemble | 0.0075 harmonic mean vs the balanced winner | the margin is below the resolution of the evaluation, the target is business documents, and a rule with no special case is easier to reason about on an unseen domain (§3.4) |
| duration prior vs operating point | keep both, prior fitted to 0 | a component that measures to zero | reporting it is more useful than deleting the evidence; the bonus is what carries the decoder (§3.2) |

The one genuinely arguable choice: **the synthetic corpus is clean.** It proves the mechanisms
are correct and cannot prove robustness. The alternative was no measurement at all for three of
the five requirements — but every synthetic number carries that caveat next to it.

Two chunking defaults were **reversed by measurement**, and they are the clearest example of the
method working — including knowing when not to follow a number. "Tables are atomic" was too
strong: the requirement is that a table is never *split*, and implementing it as "a table gets its
own chunk" forced a flush before and after every table, capping mean chunk size at 47 tokens
against a 220-token budget. Packing tables without splitting them moved R@1 from **0.589 to
0.728**. Separately, the section break level went from 2 to 1 (R@1 0.728 → 0.740) and deliberately
stopped there: level 0 measured **0.766, the best of the three, and is not shipped**, because no
fixture document exceeds the token budget, so level 0 degenerates to one chunk per document and
there is then nothing within a document to get wrong. That is what the extra 0.026 — about four
queries out of 158 — measures. Following it would have been overfitting to a property of the
fixture rather than of the problem.

## 10. Future improvements

Two more weeks, in priority order — chosen by *expected gain per unit of risk*, not by novelty.

1. **Multi-column detection.** The largest known correctness gap and cheap to fix: a bimodal
   distribution of line-start x positions detects a two-column page, and structuring each column
   strip separately reuses every existing rule. Currently such pages interleave into nonsense.
2. **Real degraded-scan evaluation.** Render the synthetic corpus, apply realistic degradation
   (skew, JPEG artefacts, 200 DPI rescan, speckle), and re-run every benchmark through the OCR
   path. This converts "the mechanisms are correct" into "here is the accuracy on scans" and would
   change which components are worth optimising. Highest information gain of anything on this list.
3. **Field-aware retrieval over extracted metadata.** Stage 2 already extracts `total_amount`,
   `iban`, `expiry_date`, `document_number`. A structured lookup path would answer "what is the
   total" exactly rather than by ranking prose — the dominant residual retrieval error.
4. **Cross-encoder reranker over the top 20**, behind a flag. The largest expected retrieval gain
   (~90 MB, ~300 ms/query on CPU); worth it where a GPU exists, and a flag makes the trade
   explicit rather than assumed.
5. **Prototype engineering for the two weak type classes.** The measured confusion is specific
   and actionable: `Letter` loses 3/3 to `Form` because both descriptions are anchored on a
   letterhead-plus-reference-line opening, and `Resume` abstains on 3/5 short CVs. Rewriting two
   dictionary entries — `Letter` anchored on salutation and signature, `Resume` on the
   experience/education/skills triple — is a ten-minute change that must be validated on a *new*
   split, not the one it was diagnosed on.
6. **A human-labelled subset.** 200 pages of real business packets, labelled for boundaries,
   types and 50 query/answer pairs. Small enough to do by hand and the only thing that would
   replace the synthetic corpus's caveat with a real number.
7. **Active-learning loop on low-confidence spans.** The pipeline already emits calibrated
   boundary confidences and type margins; routing the bottom decile to review and folding
   corrections back in is the cheapest path to sustained improvement in production.

---

## 11. AI usage declaration

I used an AI coding assistant (Claude) throughout, as a fast pair programmer: first drafts of
mechanical code, API recall, docstring and prose drafts from my notes, and a sounding board when
weighing alternatives.

**Substantially AI-produced:** boilerplate (dataclass serialisation, the CLI surface, the FastAPI
wrapper, the dependency-free PDF writer), textbook metric implementations from their standard
definitions (nDCG, Pk, WindowDiff, BM25), and prose drafts of the documentation, edited by me.

**My own engineering decisions and experimentation** — what I would defend in a technical
discussion:

- **The problem decomposition**: that boundary detection and page grouping are one decision, and
  that structure must be judged by what it enables (`answer_retrievability`).
- **The dataset diagnosis**: that DocSplit v2 cannot be used for development under the brief's own
  restrictions; that OpenPSS can measure only one of the five requirements; and the decision to
  build a second corpus recording ground truth at generation time.
- **The two-label-source architecture** (§3.1), specifically the reasoning that geometric features
  trained on a 99%-NaN column would be *silently dead* rather than merely unhelpful.
- **Identifying the archive-ID and email-header features as leakage/artefacts** and excluding them
  despite large measured gains; deduplicating the test split at the *transition* level.
- **The semi-Markov transfer finding** (§3.2): running it, diagnosing the length-prior mismatch,
  and choosing to report the negative result and make the decoder configurable rather than quietly
  shipping whichever number looked better.
- **The zero-shot classification argument**, including that no public type-labelled corpus contains
  `Passport`, and the three fixes that made it work — each found by inspecting bad output.
- **The retrieval evaluation methodology**: rejecting LLM-generated queries with a specific reason,
  designing the four query families, and separating answer-recoverability from ranking failure.
- **Knowing when not to follow a number**: shipping section-break level 1 when level 0 measured
  better, because the advantage was an artefact of every fixture document fitting in one chunk.
- **The debugging that produced most of the test suite**: the `loose=True` charbox fix (spaces
  inside numbers), `FPDFText_GetFontWeight` returning 0 for base-14 fonts, the inverted
  end-confidence, the sparse-table column bug, the 26-token chunk fragmentation, discarded list
  markers found via a 0.46% retention gap, the encoder-specific no-answer threshold, the fitted
  Stage 3 config that was written but never read, and the batched span-selection fix that took
  queries from 2 s to 77 ms. Every one was found by reading output that looked plausible and was
  wrong.
- **Every resource measurement**, and the decisions taken from them: lexical spans by default,
  `--emb-max-chars 512` for training, stream-level rather than page-level subsampling.

The assistant was fast at producing code and no help at all in knowing which of two plausible
numbers was correct. Every finding above came from measuring something and disbelieving the first
result.
