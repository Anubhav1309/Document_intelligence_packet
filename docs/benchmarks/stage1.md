# Stage 1 Benchmark — Document Packet Intelligence

Boundary detection, page grouping, type classification and resource cost.

Two corpora are reported and never averaged together. They measure different things and each is unable to measure what the other does.

## 1. Boundary detection on OpenPSS (real scanned pages)

`nutrientdocs/openpss-mirror` config `LONG` — real scanned pages from the Dutch FOIA release, page-level boundary labels, no type labels.

| property | value |
|---|---|
| train pages / streams | 34,457 / 40 |
| test pages | 25,676 |
| boundary rate | 0.2711 |
| documents | 9,341 |
| median document length | 2 pages |
| single-page documents | 0.2877 |
| test transitions occurring verbatim in train | 0.1907 |
| encoder | intfloat/multilingual-e5-small |
| embedding truncation | 512 |
| subsampling | `{"max_streams": 40, "max_pages": null}` |

> **The test split is deduplicated at the transition level.** 19.1% of test transitions appear verbatim in train with labels intact. A fixed-threshold rule cannot memorise but a trained model can, so the headline figure is the deduplicated one. The gap between the two (`memorisation_gap`) measures how much a model is recalling rather than generalising.

### The bar, and the model against it

| system | test-dedup F1 | test-full F1 | precision | recall |
|---|---|---|---|---|
| rule cascade (no training) | 0.5011 | 0.4983 | 0.3882 | 0.7064 |
| **LightGBM (trained here)** | **0.7070** ± 0.0075 | 0.7021 | — | — |

Improvement over the untrained baseline: **+0.2059 F1**. *(The shipped scorer is neither of these alone but an ensemble of both — see section 3. This section trains and scores the model in isolation, which is what makes the transfer finding measurable.)* Memorisation gap -0.0049 — near zero, so the model is generalising rather than recalling.

### Feature ablation

Mean ± standard deviation over seeds. With few streams the fold-to-fold spread is large, so a difference smaller than ~2σ is fold noise, not improvement.

| feature set | n feat | test-dedup F1 | σ | test-full F1 | memorisation gap |
|---|---|---|---|---|---|
| semantic only | 3 | 0.5235 | 0.0013 | 0.5040 | -0.0195 |
| lexical only | 5 | 0.6727 | 0.0014 | 0.6688 | -0.0039 |
| structural only | 5 | 0.4455 | 0.0000 | 0.4089 | -0.0366 |
| lexical + structural | 10 | 0.6842 | 0.0014 | 0.6809 | -0.0032 |
| SHIPPED (no corpus artefacts) | 17 | 0.7070 | 0.0075 | 0.7021 | -0.0049 |
| + email headers (artefact) | 19 | 0.8462 | 0.0019 | 0.8485 | 0.0023 |
| + archive ID (leakage) | 20 | 0.8646 | 0.0036 | 0.8682 | 0.0037 |

**What the last two rows are for.** Email-header features and the stamped archive ID both help substantially on this corpus and both are artefacts of it: an email-header detector scores near zero on invoices and passports, and the archive ID is document identity stamped onto the paper by the release process — the label written on the page. They are measured and then **excluded from the shipped model**, because a tree model handed the archive ID makes it the first split and starves every feature that would have to do the real work on a corpus without stamps.

### Feature importance (gain share, trained model)

| feature | gain share |
|---|---|
| jacc_prev | 0.5464 |
| text_len | 0.1902 |
| pg_cur | 0.0686 |
| prev_text_len | 0.0452 |
| text_len_ratio | 0.0410 |
| d_text_len | 0.0330 |
| emb_sim_next | 0.0232 |
| emb_sim_delta | 0.0198 |
| emb_sim_prev | 0.0160 |
| prev_closing | 0.0070 |

## 2. Boundaries, grouping and types on business documents (synthetic)

8 packets, 47 pages, 33 documents, extraction mode `native`, split `eval`.

OpenPSS has no type labels and contains no invoices, resumes or passports — the classes the brief's own example names. This corpus is generated with its ground truth so those can be measured at all. **These are clean born-digital renders: the numbers show the mechanisms are correct, not that the system is this accurate on degraded scans.** The OpenPSS section above is the evidence about real input.

### Ablation: what each component contributes

| configuration | boundary F1 | segment F1 (exact) | page grouping acc | Pk | WindowDiff | docs pred/true | over-seg |
|---|---|---|---|---|---|---|---|
| rule cascade + threshold | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 33/33 | +0.000 |
| rule cascade + decoder | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 33/33 | +0.000 |
| rule cascade + decoder + geometry (w=0.5) | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 33/33 | +0.000 |
| GBM alone + threshold | 0.3902 | 0.0000 | 0.0000 | 0.8603 | 0.8603 | 8/33 | -0.758 |
| GBM alone + decoder | 0.6800 | 0.3147 | 0.2521 | 0.5127 | 0.7206 | 17/33 | -0.485 |
| GBM alone + decoder + geometry (w=0.5) | 0.7778 | 0.5565 | 0.5364 | 0.2857 | 0.3810 | 21/33 | -0.364 |
| ensemble + threshold | 0.7778 | 0.4242 | 0.3706 | 0.4365 | 0.6032 | 21/33 | -0.364 |
| ensemble + decoder | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 33/33 | +0.000 |
| ensemble + decoder + geometry (w=0.5) (SHIPPED) | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 33/33 | +0.000 |

`segment F1` is exact-match over `(start, end)` page spans — the format the brief specifies, and unforgiving: one wrong boundary destroys two documents. `page grouping accuracy` weights a document by its length, so recovering a 40-page report intact counts for more than a 1-page memo. A positive `over-seg` means the system invents documents; negative means it merges them.

### Type classification (zero-shot, no type-labelled training data)

| evaluation | n | coverage | accuracy when answering | accuracy overall | macro F1 |
|---|---|---|---|---|---|
| oracle spans (isolates the classifier) | 33 | 0.8788 | 0.8621 | 0.7576 | 0.7285 |
| predicted spans (end to end) | 33 | 0.8788 | 0.8621 | 0.7576 | 0.7285 |

**Coverage is reported next to accuracy and never folded into it.** The classifier abstains (`Unknown`) when the winning class is not clear of the runner-up by a margin in standard deviations. An abstention is not a correct answer and not a wrong one; collapsing the distinction would let a classifier look accurate by answering only the easy cases. `accuracy overall` counts abstentions as wrong and is the pessimistic reading.

Per class, on oracle spans:

| type | precision | recall | F1 | support |
|---|---|---|---|---|
| Email | 1.0000 | 1.0000 | 1.0000 | 4 |
| Form | 0.5000 | 1.0000 | 0.6667 | 3 |
| Invoice | 0.8571 | 1.0000 | 0.9231 | 6 |
| Letter | 0.0000 | 0.0000 | 0.0000 | 3 |
| Memo | 1.0000 | 1.0000 | 1.0000 | 3 |
| Passport | 1.0000 | 1.0000 | 1.0000 | 5 |
| Report | 1.0000 | 0.5000 | 0.6667 | 4 |
| Resume | 1.0000 | 0.4000 | 0.5714 | 5 |

Prototype separation (a diagnostic, not a score): mean inter-class similarity -0.1106 on the form axis over 10 classes. Uncentred prototypes sit at roughly +0.85 mean similarity, where every document scores nearly the same against every class and the argmax is close to arbitrary — which is why the prototype matrix is mean-centred.

### Resources

| component | ms / page |
|---|---|
| ingestion (mean over all pages) | 74.5 |
| ingestion — native path | 74.5 |
| embed (e5-small, CPU) | 55.27 |
| features + boundary score | 0.694 |
| semi-Markov decode | 0.0355 |

| artifact | MB |
|---|---|
| type prototypes | 0.0249 |
| text encoder | 448.8000 |
| trained by this project | 0.0249 |

Encoder parameters: 117.7M. Process RSS with everything loaded: 961.1 MB.

**Everything this project trained is under a megabyte** (0.0249 MB: a LightGBM ensemble, an isotonic calibrator and the type prototypes). The footprint is almost entirely one off-the-shelf encoder, shared with Stage 3. Latency is dominated by ingestion, and within ingestion by OCR — so the headline optimisation is *avoiding* OCR, which is what the Stage 0 router does, not tuning the model.

## 3. The transfer finding: a trained model whose calibration does not port

Measured separately, the two boundary scorers are near mirror images. The trained model beats the untrained cascade by a wide margin on OpenPSS and predicts **no boundaries at all** on business documents.

The diagnosis matters more than the number: the model's **ranking transfers, its calibration does not**. On business documents true boundaries score 0.184 on average against 0.106 for continuations — real separation — but every score lands in [0.07, 0.35], below the 0.50 operating point fitted on OpenPSS validation, so nothing clears the threshold. At a threshold of 0.10 the same scores reach F1 0.784. This is domain shift in the score *scale*, and the general lesson is that **a fixed absolute threshold does not transfer across domains**.

Five combination strategies, boundary F1 on both corpora (`scripts/exp_scorer_fusion.py`):

| strategy | synthetic dev | OpenPSS subsample | harmonic mean |
|---|---|---|---|
| cascade_override | 0.8936 | 0.7235 | 0.7996 |
| gbm | 0.8750 | 0.7235 | 0.7921 |
| logit_mean | 1.0000 | 0.6372 | 0.7784 |
| max | 0.9811 | 0.6063 | 0.7495 |
| cascade | 1.0000 | 0.5031 | 0.6694 |

**The shipped choice — `logit_mean` — does not win this table**, and that is stated rather than smoothed over. `cascade_override` leads it by 0.0075 harmonic mean. It is shipped anyway because: the margin is far below the resolution of a 6-packet / 6-stream evaluation; the stated target is business documents, where log-odds averaging matches the best available result exactly while `cascade_override` gives up 0.106; and `cascade_override` wins through a special case (fire only where a printed page marker exists) that is rare in OpenPSS — hence its OpenPSS score being identical to the model alone — and absent from most first pages of business documents, leaving the model's miscalibration in charge everywhere else. A rule with no special case is easier to reason about on a third, unseen domain, which is the situation a hidden evaluation set describes.

(OpenPSS here is a 6-stream subsample rather than the full test split: embedding all 25,676 test pages costs ~40 minutes and ranking five strategies does not need that precision. Streams are sampled whole — removing pages from the middle of a stream would fabricate adjacencies that never existed.)

## 4. What the decoder is actually worth: the bonus, not the duration prior

The semi-Markov decoder has two fitted knobs, and they were tuned independently on each corpus:

| fitted on | prior weight | segment bonus | dev segment F1 |
|---|---|---|---|
| OpenPSS validation streams | 0.0000 | 2.0000 | — |
| synthetic dev packets (shipped) | 0.0000 | 1.0000 | 1.0000 |

**The duration prior's weight was driven to zero on both corpora.** The empirical document-length distribution, used as a multiplicative prior, does not earn its place on either — which is a genuine negative result about the duration term, and it is reported rather than deleted. (An earlier measurement that appeared to show the prior actively *harming* business documents was using the **untuned fallback** prior at full weight, not a fitted one. That was a fair criticism of a bad default, not of the duration model, and the claim has been withdrawn.)

**What does earn its place is the segment bonus** — an operating point, re-tuned per corpus. Its value only became visible once the trained model was in place: with a scorer whose absolute scale is wrong for the domain (see the transfer finding above), deciding the whole segmentation jointly with a tuned bonus recovers almost everything a fixed threshold loses. On the development split with the shipped ensemble, exact-segment F1 goes from **0.384 with thresholding to 1.000 with decoding**. The ablation table above shows the same effect on the trained model alone.

So the accurate summary is: *the duration term is not what makes the decoder valuable; deciding the whole segmentation jointly, with a tunable operating point, is.* The prior is kept, exposed as `prior_weight`, and shipped at 0.0 — it remains the right model for a corpus whose length distribution is known and stable, and `--no-decoder` is a first-class ablation.

## Reproducing

```bash
python -m dpi.stage1.train --max-streams 40 --emb-max-chars 512   # OpenPSS
python scripts/bench_stage1.py --split dev --tune                 # fit priors
python scripts/bench_stage1.py --split eval                       # report
```
