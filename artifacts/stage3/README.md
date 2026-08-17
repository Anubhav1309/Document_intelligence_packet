# Stage 3 fitted configuration

`config.json` is written by:

```bash
python scripts/bench_stage3.py --split dev --tune
```

and read at inference by `DocumentIntelligence`. It holds:

| key | fitted how |
|---|---|
| `dense_weight` | swept 0.0–1.0 on the development query set, chosen by MRR then R@1 |
| `fusion` / `span_mode` | the shipped variants, recorded so the report and the runtime cannot disagree |
| `no_answer_cosine` | the raw query–chunk cosine that best separates answerable from deliberately-unanswerable development queries, by balanced accuracy |
| `_encoder` | which encoder the threshold was fitted against |

**`_encoder` is not decoration.** The no-answer threshold lives on one encoder's cosine scale:
`multilingual-e5-small` puts unrelated query/passage pairs around 0.78–0.81 and related ones only
a little above, while the hashing fallback produces cosines an order of magnitude smaller. If the
loaded encoder does not match, the threshold is **dropped rather than applied**, and
`likely_no_answer` is reported as `null` (unknown) instead of a value that would be a fabricated
claim.

**If this file is absent** the pipeline falls back to the per-encoder defaults in
`dpi.stage3.retrieve.NO_ANSWER_COSINE_BY_ENCODER`. Nothing fails; the operating point is simply
the hand-set one rather than the fitted one. No placeholder is committed here on purpose — a
guessed threshold that looks fitted is worse than an obviously absent one. During development a
hand-set 0.83 flagged a genuinely answerable query (cosine 0.829) as unanswerable, which is
exactly why this is fitted and reported with its measured true/false-positive rates.
