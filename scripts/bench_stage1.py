"""Stage 1 benchmark: boundary detection, page grouping, type classification, resources.

Two corpora, reported separately and never averaged together:

* **OpenPSS** (`docs/benchmarks/stage1_openpss.json`, written by `dpi.stage1.train`) --
  63,815 real scanned pages with real boundary labels. Measures boundary detection on genuine
  degraded input. Has no type labels and no usable page geometry.
* **Synthetic** (this script) -- born-digital business documents with ground-truth boundaries
  *and* types *and* geometry. Measures the parts OpenPSS cannot, on the taxonomy the brief's
  example actually names.

Neither is sufficient alone and neither is presented as if it were. The synthetic numbers are
high because the input is clean; they establish that the mechanisms are correct, not that the
system is accurate on degraded scans. The OpenPSS numbers establish the opposite.

The `--split dev` run is what the geometry prior's weight and the decoder's knobs are fitted
on; `--split eval` is reported.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dpi.contracts import Packet                                      # noqa: E402
from dpi.embed import get_encoder                                     # noqa: E402
from dpi.ingest import ingest_pdf, load_packet, save_packet           # noqa: E402
from dpi.stage1 import (                                              # noqa: E402
    DecoderConfig,
    GeometryPrior,
    HeuristicScorer,
    Stage1Pipeline,
    boundary_distance_report,
    classification_report,
    confusion,
    load_scorer,
    page_grouping_accuracy,
    pk_score,
    prf1,
    segment_prf1,
    threshold_segment,
    window_diff,
)
from dpi.stage1.features import PageView                              # noqa: E402
from dpi.stage1.model import score_pages                              # noqa: E402


def load_or_ingest(pdf: Path, cache_dir: Path, mode: str) -> Packet:
    """Ingest once and cache: the benchmark re-runs Stage 1 many times per packet during the
    configuration sweep, and re-rendering the PDF each time would dominate the runtime."""
    f = cache_dir / f"{pdf.stem}_{mode}.json"
    if f.exists():
        return load_packet(f)
    pk = ingest_pdf(pdf, mode=mode)
    save_packet(pk, f)
    return pk


def truth_labels(packet_truth: dict, n_pages: int) -> np.ndarray:
    """Ground-truth boundary flags, 1 = this page starts a document."""
    y = np.zeros(n_pages, dtype=int)
    for d in packet_truth["documents"]:
        i = d["start_page"] - 1
        if 0 <= i < n_pages:
            y[i] = 1
    if n_pages:
        y[0] = 1
    return y


def prepare(packets, encoder):
    """Featurisation inputs, computed ONCE per packet.

    The configuration sweep evaluates 120 combinations, and re-encoding every page for each of
    them would mean 120 x 36 forward passes for a result that cannot change -- the embeddings do
    not depend on the decoder or the geometry weight. Caching them here turns the sweep from
    minutes of encoder time into milliseconds of arithmetic.
    """
    out = []
    for pk in packets:
        views = [PageView.from_page_record(p, pk.packet_id) for p in pk.pages]
        emb = encoder.encode([v.text for v in views], kind="passage")
        out.append((views, emb))
    return out


def evaluate_config(prepared, truths, pipeline: Stage1Pipeline, use_decoder: bool,
                    geometry: GeometryPrior | None, decoder: DecoderConfig,
                    packets=None) -> dict:
    """Score one configuration over every packet in a split."""
    y_all, p_thr_all, p_vit_all = [], [], []
    seg_f1, group_acc, pks, wds = [], [], [], []
    n_true = n_pred = 0
    per_packet = []

    for (views, emb), truth in zip(prepared, truths):
        pk_id = views[0].stream_id if views else "?"
        proba, _ = score_pages(views, emb, pipeline.scorer, geometry)

        y = truth_labels(truth, len(views))
        pred_thr = threshold_segment(proba, getattr(pipeline.scorer, "threshold", 0.5))
        pred_vit = decoder.decode(proba)
        pred = pred_vit if use_decoder else pred_thr

        y_all.append(y)
        p_thr_all.append(pred_thr)
        p_vit_all.append(pred_vit)

        seg = segment_prf1(y, pred)
        seg_f1.append(seg["f1"])
        group_acc.append(page_grouping_accuracy(y, pred))
        # k = half the mean true document length, the standard choice for Pk / WindowDiff.
        k = max(2, int(round(len(y) / max(y.sum(), 1) / 2)))
        pks.append(pk_score(y, pred, k))
        wds.append(window_diff(y, pred, k))
        n_true += seg["n_true"]
        n_pred += seg["n_pred"]
        per_packet.append({"packet": pk_id, "n_pages": len(y),
                           "segment_f1": seg["f1"], "docs_true": seg["n_true"],
                           "docs_pred": seg["n_pred"]})

    y_cat = np.concatenate(y_all)
    pred_cat = np.concatenate(p_vit_all if use_decoder else p_thr_all)
    return {
        "boundary": prf1(y_cat, pred_cat),
        "boundary_offsets": boundary_distance_report(y_cat, pred_cat),
        "segment_f1_mean": round(float(np.mean(seg_f1)), 4),
        "page_grouping_accuracy": round(float(np.mean(group_acc)), 4),
        "Pk": round(float(np.nanmean(pks)), 4),
        "WindowDiff": round(float(np.nanmean(wds)), 4),
        "docs_true": n_true, "docs_pred": n_pred,
        "over_segmentation": round(n_pred / n_true - 1, 4) if n_true else None,
        "per_packet": per_packet,
    }


def tune_on_dev(prepared, truths, pipeline, base_decoder):
    """Fit the geometry-prior weight and the decoder's two knobs on the development split.

    ### Why the decoder is re-tuned here at all

    `dpi.stage1.train` already fits the duration prior and the segment bonus on OpenPSS
    validation streams. Those values are correct *for OpenPSS* -- Dutch email streams up to
    5,187 pages long, median document 2 pages. The evaluation target is business packets of
    ~9 pages containing invoices, resumes and passports, whose document-length mix is
    different. An OpenPSS-fitted duration prior measurably **merges** short business documents
    (observed: -11.5% under-segmentation, exact-segment F1 0.840 against 1.000 for plain
    thresholding).

    So both configurations are fitted, both are reported, and the one fitted on the corpus that
    resembles the stated target is shipped. The disagreement between them is a finding about
    corpus transfer, not a bug, and hiding it by shipping whichever scores better on its own
    corpus would misrepresent both.

    ### Why a joint sweep

    The geometry prior changes the probabilities the decoder consumes, so the best bonus
    depends on the geometry weight. Tuning them one at a time finds a worse pair. The grid is
    small enough (6 x 4 x 5) to search exhaustively.
    """
    weights = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)
    prior_ws = (0.0, 0.25, 0.5, 1.0)
    bonuses = (0.0, 0.5, 1.0, 1.5, 2.0)

    rows = []
    for gw in weights:
        geom = GeometryPrior(weight=gw)
        for pw in prior_ws:
            for b in bonuses:
                dec = DecoderConfig(base_decoder.length_prior, prior_weight=pw, bonus=b,
                                    max_doc_len=base_decoder.max_doc_len)
                r = evaluate_config(prepared, truths, pipeline, True, geom, dec)
                rows.append({
                    "geometry_weight": gw, "prior_weight": pw, "bonus": b,
                    "segment_f1": r["segment_f1_mean"],
                    "boundary_f1": r["boundary"]["f1"],
                    "page_grouping": r["page_grouping_accuracy"],
                    "over_segmentation": r["over_segmentation"],
                })

    # Among tied settings, prefer the smallest *bonus* and *prior weight*: both shift the operating
    # point, and a smaller shift is a weaker claim.
    #
    # The geometry weight is chosen from the **centre of its tied range** instead, for a specific
    # reason. When the task is saturated the plateau spans the whole grid, and taking the minimum
    # would ship the geometry prior *disabled* on the strength of an experiment that could not see
    # it — while taking the maximum would ship the grid's edge, which is no better justified. The
    # prior is visibly useful where there is headroom: on this same split, with the miscalibrated
    # model alone, it moves exact-segment F1 from 0.359 to 0.636. So when the sweep is indifferent
    # the centre of the plateau is taken: it is the point furthest from being an artefact of where
    # the grid happens to stop.
    best_f1 = max(r["segment_f1"] for r in rows)
    plateau = [r for r in rows if r["segment_f1"] >= best_f1 - 1e-9]

    min_bonus = min(r["bonus"] for r in plateau)
    min_prior = min(r["prior_weight"] for r in plateau
                    if r["bonus"] == min_bonus)
    tied = [r for r in plateau
            if r["bonus"] == min_bonus and r["prior_weight"] == min_prior]
    target = float(np.median([r["geometry_weight"] for r in tied]))
    best = min(tied, key=lambda r: abs(r["geometry_weight"] - target))
    return best, rows


def evaluate_classification(packets, truths, pipeline) -> dict:
    """Type classification on the ORACLE segmentation.

    Deliberately decoupled from boundary detection. If types were scored on predicted spans, a
    boundary error would show up as a classification error too and the two failure modes would
    be impossible to separate. Classification is also reported on predicted spans below, which
    is the end-to-end number; this one isolates the classifier.
    """
    from dpi.stage1.classify import document_text

    gold, pred_oracle, margins = [], [], []
    for pk, truth in zip(packets, truths):
        texts = {p.page_no: (p.text or "") for p in pk.pages}
        bodies, labels = [], []
        for d in truth["documents"]:
            pages = [texts.get(n, "") for n in range(d["start_page"], d["end_page"] + 1)]
            bodies.append(document_text(pages))
            labels.append(d["doc_type"])
        out = pipeline.classifier.classify(bodies)
        gold.extend(labels)
        pred_oracle.extend(o["type"] for o in out)
        margins.extend(o["type_margin"] for o in out)

    # End-to-end: predicted spans, matched to ground truth by page overlap. A predicted span is
    # credited with the type of whichever true document it overlaps most.
    gold_e2e, pred_e2e = [], []
    for pk, truth in zip(packets, truths):
        result = pipeline.run(pk)
        for span in result.documents:
            best, best_ov = None, 0
            for d in truth["documents"]:
                ov = len(set(range(span.start_page, span.end_page + 1))
                         & set(range(d["start_page"], d["end_page"] + 1)))
                if ov > best_ov:
                    best, best_ov = d, ov
            if best:
                gold_e2e.append(best["doc_type"])
                pred_e2e.append(span.doc_type)

    return {
        "oracle_segmentation": classification_report(gold, pred_oracle),
        "oracle_confusion": confusion(gold, pred_oracle),
        "end_to_end": classification_report(gold_e2e, pred_e2e),
        "type_margin_median": round(float(np.median(margins)), 4) if margins else None,
        "prototype_separation": pipeline.classifier.prototype_separation(),
    }


def measure_resources(packets, pipeline, decoder, geometry) -> dict:
    """Latency, model size and memory, broken down by component.

    A single end-to-end number hides which component is worth optimising. Measured per stage,
    with the median over repeats rather than a single timing -- repeated timings of identical
    work on a shared CPU have been observed to vary by 2x, so one measurement is not reportable.
    """
    import os
    import pickle

    def timed(fn, repeats=5):
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1000)
        return round(float(np.median(ts)), 2), round(float(np.percentile(ts, 75)
                                                         - np.percentile(ts, 25)), 2)

    pk = max(packets, key=lambda p: p.n_pages)
    views = [PageView.from_page_record(p, pk.packet_id) for p in pk.pages]
    texts = [v.text for v in views]
    emb = pipeline.encoder.encode(texts, kind="passage")
    proba, _ = score_pages(views, emb, pipeline.scorer, geometry)

    emb_ms, emb_iqr = timed(lambda: pipeline.encoder.encode(texts, kind="passage"), 3)
    feat_ms, _ = timed(lambda: score_pages(views, emb, pipeline.scorer, geometry))
    dec_ms, _ = timed(lambda: decoder.decode(proba))

    ingest = [p.extract_ms for q in packets for p in q.pages]
    by_source: dict[str, list[float]] = {}
    for q in packets:
        for p in q.pages:
            by_source.setdefault(p.source, []).append(p.extract_ms)

    sizes = {}
    booster = getattr(pipeline.scorer, "booster", None)
    if booster is not None:
        import tempfile
        # A plain path, not NamedTemporaryFile: that keeps the handle open and LightGBM cannot
        # then write to it on Windows.
        tmp = os.path.join(tempfile.gettempdir(), "lgb_size_probe.txt")
        booster.save_model(tmp)
        sizes["boundary_model_mb"] = round(os.path.getsize(tmp) / 2**20, 4)
        os.unlink(tmp)
    cal = getattr(pipeline.scorer, "calibrator", None)
    if cal is not None:
        sizes["calibrator_mb"] = round(len(pickle.dumps(cal)) / 2**20, 5)
    sizes["type_prototypes_mb"] = round(pipeline.classifier.size_bytes() / 2**20, 5)
    try:
        n_params = sum(p.numel() for p in pipeline.encoder.model.parameters())
        sizes["text_encoder_mb"] = round(n_params * 4 / 2**20, 1)
        sizes["text_encoder_params_m"] = round(n_params / 1e6, 1)
    except Exception:
        pass
    sizes["trained_by_this_project_mb"] = round(
        sum(v for k, v in sizes.items()
            if k in ("boundary_model_mb", "calibrator_mb", "type_prototypes_mb")), 4)

    rss = None
    try:
        import psutil
        rss = round(psutil.Process(os.getpid()).memory_info().rss / 2**20, 1)
    except Exception:
        pass

    return {
        "timed_packet": {"packet_id": pk.packet_id, "n_pages": pk.n_pages},
        "latency_ms_per_page": {
            "ingest_all_pages_mean": round(float(np.mean(ingest)), 1),
            "ingest_by_source": {k: round(float(np.mean(v)), 1)
                                 for k, v in sorted(by_source.items())},
            "embed": round(emb_ms / pk.n_pages, 2),
            "features_and_score": round(feat_ms / pk.n_pages, 3),
            "decode": round(dec_ms / pk.n_pages, 4),
            "embed_iqr": round(emb_iqr / pk.n_pages, 2),
        },
        "model_sizes": sizes,
        "process_rss_mb": rss,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", default="data/synthetic")
    ap.add_argument("--split", default="eval", choices=["dev", "eval"])
    ap.add_argument("--model-dir", default="artifacts/stage1")
    ap.add_argument("--cache-dir", default="artifacts/bench_cache")
    ap.add_argument("--out", default="docs/benchmarks/stage1_synthetic.json")
    ap.add_argument("--mode", default="native", choices=["native", "auto", "both", "ocr"])
    ap.add_argument("--tune", action="store_true",
                    help="fit the geometry-prior weight on this split (use with --split dev)")
    ap.add_argument("--encoder", default=None,
                    help="encoder id, or 'hashing' for a fast no-download smoke run")
    a = ap.parse_args()

    corpus = Path(a.corpus) / a.split
    truth = json.loads((corpus / "ground_truth.json").read_text(encoding="utf-8"))
    cache = Path(a.cache_dir) / a.split
    cache.mkdir(parents=True, exist_ok=True)

    print(f"loading {len(truth['packets'])} packets from {corpus} (mode={a.mode})",
          flush=True)
    packets, truths = [], []
    t_ing = time.perf_counter()
    for p in truth["packets"]:
        pdf = corpus / Path(p["source_path"]).name
        packets.append(load_or_ingest(pdf, cache, a.mode))
        truths.append(p)
    ingest_wall = time.perf_counter() - t_ing

    encoder = get_encoder(a.encoder) if a.encoder else get_encoder()
    pipeline = Stage1Pipeline(model_dir=a.model_dir, encoder=encoder)
    decoder = pipeline.decoder
    print("embedding pages once for the whole sweep...", flush=True)
    prepared = prepare(packets, encoder)
    print(f"scorer={pipeline.scorer.name}  encoder={encoder.name}  "
          f"decoder(prior_weight={decoder.prior_weight}, bonus={decoder.bonus})", flush=True)

    sweep_rows, chosen = [], None
    if a.tune:
        print("tuning geometry weight + decoder knobs on this split...", flush=True)
        openpss_decoder = decoder.to_dict()
        chosen, sweep_rows = tune_on_dev(prepared, truths, pipeline, decoder)
        print(f"   OpenPSS-fitted decoder : prior_weight="
              f"{openpss_decoder['prior_weight']}, bonus={openpss_decoder['bonus']}",
              flush=True)
        print(f"   dev-fitted             : geometry_weight={chosen['geometry_weight']}, "
              f"prior_weight={chosen['prior_weight']}, bonus={chosen['bonus']}", flush=True)
        print(f"   dev segment F1 {chosen['segment_f1']:.4f}  boundary F1 "
              f"{chosen['boundary_f1']:.4f}  over_seg {chosen['over_segmentation']:+.3f}",
              flush=True)

        Path(a.model_dir).mkdir(parents=True, exist_ok=True)
        (Path(a.model_dir) / "geometry_prior.json").write_text(
            json.dumps(GeometryPrior(weight=chosen["geometry_weight"]).to_dict(), indent=2),
            encoding="utf-8")
        # The OpenPSS-fitted decoder is kept next to the shipped one rather than overwritten,
        # so the Stage 1 report can quote both and the choice stays auditable.
        (Path(a.model_dir) / "decoder_openpss.json").write_text(
            json.dumps(openpss_decoder, indent=2), encoding="utf-8")
        DecoderConfig(decoder.length_prior, prior_weight=chosen["prior_weight"],
                      bonus=chosen["bonus"],
                      max_doc_len=decoder.max_doc_len).save(a.model_dir)

        pipeline.geometry = GeometryPrior(weight=chosen["geometry_weight"])
        pipeline.decoder = DecoderConfig.load(a.model_dir)
        decoder = pipeline.decoder

    geom = pipeline.geometry
    # The ablation's "+ geometry" rows must measure something. When the dev sweep fits the weight
    # to 0 -- which it does whenever the task is saturated and the tie-break prefers the smallest
    # adjustment -- using the fitted prior would make those rows identical to the rows above them
    # and silently report "geometry contributes nothing" when nothing was applied. A fixed
    # reference weight is used instead, and the fitted weight is reported separately.
    geom_ref = geom if (geom and geom.weight > 0) else GeometryPrior(weight=1.0)
    geom_label = (f"geometry (w={geom_ref.weight}"
                  + ("" if geom and geom.weight > 0 else ", reference; fitted weight is 0") + ")")
    print("\nablation:", flush=True)
    # Each component is scored alone and in combination, on identical inputs. `load_scorer`
    # with an explicit `prefer` is what makes "the model alone" measurable after the ensemble
    # became the default.
    try:
        gbm_only = load_scorer(a.model_dir, prefer="gbm")
    except FileNotFoundError:
        gbm_only = None
    rules = HeuristicScorer()
    variants = {
        "rule cascade + threshold": (rules, False, None),
        "rule cascade + decoder": (rules, True, None),
        f"rule cascade + decoder + {geom_label}": (rules, True, geom_ref),
    }
    if gbm_only is not None:
        variants.update({
            "GBM alone + threshold": (gbm_only, False, None),
            "GBM alone + decoder": (gbm_only, True, None),
            f"GBM alone + decoder + {geom_label}": (gbm_only, True, geom_ref),
        })
    variants.update({
        "ensemble + threshold": (pipeline.scorer, False, None),
        "ensemble + decoder": (pipeline.scorer, True, None),
        f"ensemble + decoder + {geom_label} (SHIPPED)": (pipeline.scorer, True, geom_ref),
    })
    results = {}
    for name, (scorer, use_dec, g) in variants.items():
        saved = pipeline.scorer
        pipeline.scorer = scorer
        r = evaluate_config(prepared, truths, pipeline, use_dec, g, decoder)
        pipeline.scorer = saved
        results[name] = r
        print(f"  {name:38s} bF1 {r['boundary']['f1']:.4f}  segF1 "
              f"{r['segment_f1_mean']:.4f}  group {r['page_grouping_accuracy']:.4f}  "
              f"Pk {r['Pk']:.4f}  over_seg {r['over_segmentation']:+.3f}", flush=True)

    print("\nclassification:", flush=True)
    cls = evaluate_classification(packets, truths, pipeline)
    o, e = cls["oracle_segmentation"], cls["end_to_end"]
    print(f"  oracle spans : coverage {o['coverage']:.3f}  acc(answered) "
          f"{o['accuracy_when_answering']}  macroF1 {o['macro_f1']:.4f}  n={o['n']}",
          flush=True)
    print(f"  predicted    : coverage {e['coverage']:.3f}  acc(answered) "
          f"{e['accuracy_when_answering']}  macroF1 {e['macro_f1']:.4f}  n={e['n']}",
          flush=True)

    print("\nresources:", flush=True)
    res = measure_resources(packets, pipeline, decoder, geom)
    print(json.dumps(res["latency_ms_per_page"], indent=2), flush=True)
    print(json.dumps(res["model_sizes"], indent=2), flush=True)

    report = {
        "corpus": {"path": str(corpus), "split": a.split, "mode": a.mode,
                   "n_packets": len(packets),
                   "n_pages": sum(p.n_pages for p in packets),
                   "n_documents": sum(len(t["documents"]) for t in truths),
                   "ingest_wall_seconds": round(ingest_wall, 1)},
        "config": {"scorer": pipeline.scorer.name, "encoder": encoder.name,
                   "geometry_prior_fitted": geom.to_dict() if geom else None,
                   "geometry_prior_ablation_reference": geom_ref.to_dict(),
                   "decoder": decoder.to_dict()},
        "dev_sweep": {"chosen": chosen, "grid": sweep_rows},
        "ablation": results,
        "classification": cls,
        "resources": res,
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {out}", flush=True)


if __name__ == "__main__":
    main()
