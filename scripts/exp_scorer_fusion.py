"""Experiment: how should the trained model and the rule cascade be combined?

### The problem this exists to answer

Measured separately, the two boundary scorers are almost mirror images:

| scorer | OpenPSS test-dedup F1 | synthetic dev segment F1 |
|---|---|---|
| rule cascade (untrained) | 0.5011 | 1.0000 |
| LightGBM (OpenPSS-trained) | 0.7070 | 0.1667 |

The trained model is not broken on business documents -- its *ranking* transfers (true boundaries
score 0.184 mean against 0.106 for continuations) but its *calibration* does not: every score lands
in [0.07, 0.35], well under the 0.50 operating point fitted on OpenPSS validation, so it predicts
no boundaries at all. At a threshold of 0.10 it reaches F1 0.784 on the same pages.

That is a domain-shift problem, not a model-quality problem, and it has an obvious shape: the
cascade encodes high-precision structural cues (a printed "Page 2 of 7", a document-opening word)
that are *rare in OpenPSS* and therefore cannot be learned from it, while the model learns lexical
and semantic regularities the cascade has no way to express.

### What is measured here

Five combination strategies, on **both** corpora, because a strategy that wins on one and loses on
the other is not an answer:

* `gbm` / `cascade` -- the two components alone.
* `max` -- either source of evidence is enough.
* `logit_mean` -- average the log-odds, i.e. treat them as two independent opinions.
* `cascade_override` -- the cascade wins only where it has a *conclusive* structural signal (a
  printed page marker), the model decides everywhere else.

OpenPSS is evaluated on a stream subsample rather than the full test split: embedding all 25,676
test pages costs ~40 minutes and the ranking of five strategies does not need that precision. The
subsample is whole streams, never sampled pages -- removing pages from the middle of a stream
fabricates adjacencies that never existed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dpi.embed import get_encoder                                      # noqa: E402
from dpi.ingest import load_packet                                     # noqa: E402
from dpi.stage1 import (                                               # noqa: E402
    DecoderConfig, GeometryPrior, HeuristicScorer, load_scorer,
    prf1, segment_prf1,
)
from dpi.stage1.features import PageView, build_features               # noqa: E402


def _logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, float)))


def combine(name: str, g: np.ndarray, h: np.ndarray, rows: list[dict]) -> np.ndarray:
    if name == "gbm":
        return g
    if name == "cascade":
        return h
    if name == "max":
        return np.maximum(g, h)
    if name == "logit_mean":
        return _sigmoid(0.5 * (_logit(g) + _logit(h)))
    if name == "cascade_override":
        # The cascade overrides only where it has a conclusive structural signal: a printed page
        # marker on this page. "Page 1 of 7" starts a document and "Page 3 of 7" cannot, whatever
        # else is true -- and neither reading is learnable from a corpus where such markers are
        # rare. Everywhere else the trained model decides.
        out = g.copy()
        for i, r in enumerate(rows):
            pg = r.get("pg_cur", float("nan"))
            if isinstance(pg, float) and not np.isnan(pg):
                out[i] = h[i]
        return out
    raise ValueError(name)


STRATEGIES = ("gbm", "cascade", "max", "logit_mean", "cascade_override")


def score_stream(views, emb, gbm, heur):
    rows, _ = build_features(views, emb)
    g = np.clip(np.nan_to_num(np.asarray(gbm.score(rows), float), nan=0.5), 1e-6, 1 - 1e-6)
    h = np.clip(np.asarray(heur.score(rows), float), 1e-6, 1 - 1e-6)
    return rows, g, h


def eval_synthetic(corpus: Path, cache: Path, encoder, gbm, heur, decoder, geom):
    truth = json.loads((corpus / "ground_truth.json").read_text(encoding="utf-8"))
    per = {s: {"seg": [], "y": [], "pred": []} for s in STRATEGIES}
    for t in truth["packets"]:
        pk = load_packet(cache / f"{Path(t['source_path']).stem}_native.json")
        views = [PageView.from_page_record(p, pk.packet_id) for p in pk.pages]
        emb = encoder.encode([v.text for v in views], kind="passage")
        rows, g, h = score_stream(views, emb, gbm, heur)
        y = np.zeros(len(views), dtype=int)
        for d in t["documents"]:
            y[d["start_page"] - 1] = 1
        y[0] = 1
        for s in STRATEGIES:
            p = combine(s, g, h, rows)
            p = geom.apply(p, rows) if geom else p
            p = np.asarray(p, float).copy()
            p[0] = 1.0
            pred = decoder.decode(p)
            per[s]["seg"].append(segment_prf1(y, pred)["f1"])
            per[s]["y"].append(y)
            per[s]["pred"].append(pred)
    return {s: {"segment_f1": round(float(np.mean(v["seg"])), 4),
                "boundary_f1": prf1(np.concatenate(v["y"]),
                                    np.concatenate(v["pred"]))["f1"]}
            for s, v in per.items()}


def eval_openpss(max_streams: int, emb_max_chars: int, encoder, gbm, heur, decoder, geom):
    from dpi import embed as _embed
    from dpi.stage1.train import load_openpss

    _embed.MAX_CHARS = emb_max_chars
    data = load_openpss(max_streams=max_streams)
    test = data.get("test", [])
    if not test:
        return {}
    print(f"   OpenPSS subsample: {len(test):,} pages / "
          f"{len({v.stream_id for v in test})} streams", flush=True)

    by_stream: dict[str, list] = {}
    for v in test:
        by_stream.setdefault(v.stream_id, []).append(v)

    per = {s: {"seg": [], "y": [], "pred": []} for s in STRATEGIES}
    for k, (sid, views) in enumerate(sorted(by_stream.items()), start=1):
        views = sorted(views, key=lambda v: v.position)
        emb = encoder.encode([v.text for v in views], kind="passage")
        rows, g, h = score_stream(views, emb, gbm, heur)
        y = np.array([v.label for v in views], dtype=int)
        y[0] = 1
        for s in STRATEGIES:
            p = combine(s, g, h, rows)
            p = geom.apply(p, rows) if geom else p
            p = np.asarray(p, float).copy()
            p[0] = 1.0
            pred = decoder.decode(p)
            per[s]["seg"].append(segment_prf1(y, pred)["f1"])
            per[s]["y"].append(y)
            per[s]["pred"].append(pred)
        print(f"   stream {k}/{len(by_stream)} ({len(views)} pages) done", flush=True)
    return {s: {"segment_f1": round(float(np.mean(v["seg"])), 4),
                "boundary_f1": prf1(np.concatenate(v["y"]),
                                    np.concatenate(v["pred"]))["f1"]}
            for s, v in per.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", default="artifacts/stage1")
    ap.add_argument("--corpus", default="data/synthetic/dev")
    ap.add_argument("--cache-dir", default="artifacts/bench_cache/dev")
    ap.add_argument("--max-streams", type=int, default=6)
    ap.add_argument("--emb-max-chars", type=int, default=512)
    ap.add_argument("--out", default="docs/benchmarks/stage1_scorer_fusion.json")
    a = ap.parse_args()

    encoder = get_encoder()
    gbm = load_scorer(a.model_dir)
    heur = HeuristicScorer()
    decoder = DecoderConfig.load(a.model_dir)
    geom = GeometryPrior(**json.loads(
        (Path(a.model_dir) / "geometry_prior.json").read_text(encoding="utf-8")))
    print(f"scorers: {gbm.name} + {heur.name} | decoder {decoder.to_dict()} | "
          f"geometry weight {geom.weight}", flush=True)

    print("\n1. synthetic dev (business documents)...", flush=True)
    syn = eval_synthetic(Path(a.corpus), Path(a.cache_dir), encoder, gbm, heur, decoder, geom)
    for s in STRATEGIES:
        print(f"   {s:18s} segment F1 {syn[s]['segment_f1']:.4f}  "
              f"boundary F1 {syn[s]['boundary_f1']:.4f}", flush=True)

    print("\n2. OpenPSS test subsample (real scans)...", flush=True)
    ops = eval_openpss(a.max_streams, a.emb_max_chars, encoder, gbm, heur, decoder, geom)
    for s in STRATEGIES:
        if s in ops:
            print(f"   {s:18s} segment F1 {ops[s]['segment_f1']:.4f}  "
                  f"boundary F1 {ops[s]['boundary_f1']:.4f}", flush=True)

    # A strategy must be good on BOTH corpora. The harmonic mean of the two boundary F1s
    # penalises winning one at the other's expense, which is exactly the failure to avoid.
    ranked = []
    for s in STRATEGIES:
        if s not in ops:
            continue
        a_, b_ = syn[s]["boundary_f1"], ops[s]["boundary_f1"]
        hm = 2 * a_ * b_ / (a_ + b_) if (a_ + b_) else 0.0
        ranked.append((round(hm, 4), s, a_, b_))
    ranked.sort(reverse=True)
    print("\nranked by harmonic mean of the two boundary F1s "
          "(a strategy must work on both):", flush=True)
    for hm, s, a_, b_ in ranked:
        print(f"   {s:18s} HM {hm:.4f}   synthetic {a_:.4f}   OpenPSS {b_:.4f}", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "synthetic_dev": syn, "openpss_subsample": ops,
        "openpss_streams": a.max_streams, "emb_max_chars": a.emb_max_chars,
        "ranked_by_harmonic_mean": [
            {"strategy": s, "harmonic_mean": hm, "synthetic_boundary_f1": a_,
             "openpss_boundary_f1": b_} for hm, s, a_, b_ in ranked],
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {out}", flush=True)


if __name__ == "__main__":
    main()
