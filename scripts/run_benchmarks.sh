#!/usr/bin/env bash
# Reproduce every benchmark in the submission, in order.
#
# The order matters and is not arbitrary:
#   1. corpora must exist before anything is measured
#   2. the boundary model must be trained before Stage 1 is benchmarked
#   3. priors are fitted on the DEV split, then held fixed for the EVAL split
#   4. reports are rendered from the JSON, never hand-written
#
# Training is the long step (~60 min on 4 CPU threads). Skip it with SKIP_TRAIN=1 to
# benchmark with the rule-cascade fallback, or reuse a previously trained artifacts/stage1.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:src"

: "${SKIP_TRAIN:=0}"
: "${MAX_STREAMS:=40}"
: "${EMB_MAX_CHARS:=512}"
: "${MODE:=native}"

echo "=== 1/7  synthetic corpora (dev + eval) ==============================="
python -m dpi.cli corpus --out-dir data/synthetic

if [ "$SKIP_TRAIN" != "1" ]; then
  echo "=== 2/7  train the boundary model on OpenPSS ==========================="
  python -u -m dpi.stage1.train \
      --max-streams "$MAX_STREAMS" \
      --emb-max-chars "$EMB_MAX_CHARS" \
      --seeds 0 1 2 \
      --out-dir artifacts/stage1 \
      --report-dir docs/benchmarks
else
  echo "=== 2/7  SKIPPED (SKIP_TRAIN=1) ======================================="
fi

echo "=== 3/7  fit Stage 1 priors on the DEV split =========================="
python -u scripts/bench_stage1.py --split dev --tune --mode "$MODE" \
    --out docs/benchmarks/stage1_synthetic_dev.json

echo "=== 4/7  Stage 1 on the EVAL split ==================================="
python -u scripts/bench_stage1.py --split eval --mode "$MODE" \
    --out docs/benchmarks/stage1_synthetic.json

echo "=== 5/7  Stage 2 on the EVAL split ==================================="
python -u scripts/bench_stage2.py --split eval --mode "$MODE" \
    --out docs/benchmarks/stage2.json

echo "=== 6/7  Stage 3: fit on DEV, report on EVAL ========================="
python -u scripts/bench_stage3.py --split dev --tune --mode "$MODE" \
    --out docs/benchmarks/stage3_dev.json
python -u scripts/bench_stage3.py --split eval --mode "$MODE" \
    --out docs/benchmarks/stage3.json

echo "=== 7/7  render the Markdown reports ================================="
python scripts/make_reports.py
python scripts/make_samples.py

echo
echo "done. reports in docs/benchmarks/, sample outputs in samples/"
