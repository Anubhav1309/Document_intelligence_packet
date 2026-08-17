# Stage 1 model artifacts

Written by `python -m dpi.stage1.train` and `python scripts/bench_stage1.py --split dev --tune`:

| file | written by | contents |
|---|---|---|
| `boundary_lgbm.txt` | train | the LightGBM booster (text format, ~0.4 MB) |
| `boundary_meta.json` | train | feature names **in column order**, operating threshold, stored isotonic calibration knots, provenance |
| `decoder.json` | bench (dev) | the shipped semi-Markov decoder config: empirical length prior, prior weight, segment bonus |
| `decoder_openpss.json` | bench (dev) | the OpenPSS-fitted decoder, kept for comparison — see the transfer finding in the Stage 1 report |
| `geometry_prior.json` | bench (dev) | the single fitted weight of the geometric boundary prior |

The feature column order is stored with the model on purpose: LightGBM addresses features
positionally, so a reordered matrix produces plausible nonsense rather than an error.

**If this directory is empty the pipeline still runs.** `load_scorer` falls back to the
transfer-safe rule cascade (`HeuristicScorer`), which is also the baseline the trained model is
benchmarked against. The fallback is a warning, not a failure.
