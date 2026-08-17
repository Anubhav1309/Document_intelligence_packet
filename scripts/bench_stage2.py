"""Stage 2 benchmark: structure quality, processing statistics, resources.

Structure is scored against the ground truth the generator recorded when it *built* each
document -- its headings, its table grids, its key/value fields -- so the reference is
independent of anything this pipeline inferred.

Two evaluation modes, and the difference between them is the point:

* **oracle spans** -- structure each true document. Isolates Stage 2.
* **predicted spans** -- structure whatever Stage 1 returned. The end-to-end number, which
  includes Stage 1's boundary errors.

Reporting only the second would blame Stage 2 for Stage 1's mistakes; reporting only the first
would overstate what the system delivers.

The most important single number here is `token_retention`: the share of extracted text that
survives structuring. A structurer that silently drops content produces clean-looking Markdown
and unexplained retrieval failures three stages later.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dpi.contracts import DocumentSpan, Stage1Result                  # noqa: E402
from dpi.embed import get_encoder                                     # noqa: E402
from dpi.ingest import ingest_pdf, load_packet, save_packet           # noqa: E402
from dpi.stage1 import Stage1Pipeline, doc_label                      # noqa: E402
from dpi.stage2 import Stage2Pipeline, stage2_summary, to_markdown    # noqa: E402
from dpi.stage2.metrics import (                                      # noqa: E402
    aggregate,
    answer_retrievability,
    heading_prf1,
    key_value_recall,
    table_cell_f1,
    text_fidelity,
)


def load_or_ingest(pdf: Path, cache_dir: Path, mode: str):
    f = cache_dir / f"{pdf.stem}_{mode}.json"
    if f.exists():
        return load_packet(f)
    pk = ingest_pdf(pdf, mode=mode)
    save_packet(pk, f)
    return pk


def oracle_stage1(packet, packet_truth) -> Stage1Result:
    """A Stage1Result built from ground truth, so Stage 2 can be measured in isolation."""
    docs = []
    for k, d in enumerate(packet_truth["documents"]):
        docs.append(DocumentSpan(
            doc_id=f"{packet.packet_id}::oracle{k + 1:02d}",
            label=f"Document {doc_label(k)}",
            start_page=d["start_page"], end_page=d["end_page"],
            doc_type=d["doc_type"], topic=d["topic"],
            boundary_confidence=1.0, type_confidence=1.0,
        ))
    return Stage1Result(packet_id=packet.packet_id, n_pages=packet.n_pages, documents=docs)


def match_truth(span, packet_truth):
    """The true document a predicted span overlaps most, or None."""
    best, best_ov = None, 0
    span_pages = set(range(span.start_page, span.end_page + 1))
    for d in packet_truth["documents"]:
        ov = len(span_pages & set(range(d["start_page"], d["end_page"] + 1)))
        if ov > best_ov:
            best, best_ov = d, ov
    return best


def score_documents(packets, truths, s1_results, stage2, mode_name: str) -> dict:
    per_doc, all_chunks, all_facts = [], [], []
    t0 = time.perf_counter()
    all_docs = []

    for pk, truth, s1 in zip(packets, truths, s1_results):
        docs = stage2.run(pk, s1)
        all_docs.extend(docs)
        by_page = {p.page_no: (p.text or "") for p in pk.pages}
        for doc in docs:
            gold = match_truth(doc, truth)
            if gold is None:
                continue
            raw = "\n".join(by_page.get(n, "")
                            for n in range(doc.start_page, doc.end_page + 1))
            row = {"doc_id": doc.doc_id, "gold_type": gold["doc_type"],
                   "pred_type": doc.doc_type,
                   "n_pages": doc.end_page - doc.start_page + 1}
            row.update({f"fidelity_{k}": v for k, v in text_fidelity(raw, doc).items()})
            h = heading_prf1(gold.get("headings", []), doc)
            row.update({f"heading_{k}": v for k, v in h.items()
                        if isinstance(v, (int, float)) or v is None})
            row["_heading_detail"] = {"missed": h.get("missed"),
                                      "spurious": h.get("spurious")}
            t = table_cell_f1(gold.get("tables", []), doc)
            row.update({f"table_{k}": v for k, v in t.items()})
            row.update({f"kv_{k}": v for k, v in
                        key_value_recall(gold.get("key_values", {}), doc).items()})
            per_doc.append(row)
            all_chunks.extend(doc.chunks)
            all_facts.extend(gold.get("facts", []))

    elapsed = (time.perf_counter() - t0) * 1000
    return {
        "mode": mode_name,
        "aggregate": aggregate([{k: v for k, v in r.items() if not k.startswith("_")}
                                for r in per_doc]),
        "answer_retrievability": answer_retrievability(all_facts, all_chunks),
        "processing": stage2_summary(all_docs, elapsed),
        "per_document": per_doc,
    }


def compare_chunkers(packets, truths, s1_results) -> dict:
    """The chunking strategy comparison, on structure statistics only.

    Retrieval quality per strategy is measured in the Stage 3 benchmark, which is where it
    belongs; what is compared here is what the chunk sets *look like* -- size distribution,
    fragmentation, how much of the text keeps a heading path -- and whether the answers survive
    at all, which is the ceiling any retriever inherits.
    """
    out = {}
    for name in ("structured", "fixed"):
        stage2 = Stage2Pipeline(chunker=name)
        chunks, facts, docs = [], [], []
        t0 = time.perf_counter()
        for pk, truth, s1 in zip(packets, truths, s1_results):
            d = stage2.run(pk, s1)
            docs.extend(d)
            chunks.extend(c for doc in d for c in doc.chunks)
            facts.extend(f for gd in truth["documents"] for f in gd.get("facts", []))
        elapsed = (time.perf_counter() - t0) * 1000
        out[name] = {
            "chunks": stage2_summary(docs, elapsed)["chunks"],
            "answer_retrievability": answer_retrievability(facts, chunks),
            "ms_per_page": round(elapsed / max(sum(p.n_pages for p in packets), 1), 2),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", default="data/synthetic")
    ap.add_argument("--split", default="eval", choices=["dev", "eval"])
    ap.add_argument("--model-dir", default="artifacts/stage1")
    ap.add_argument("--cache-dir", default="artifacts/bench_cache")
    ap.add_argument("--out", default="docs/benchmarks/stage2.json")
    ap.add_argument("--mode", default="native", choices=["native", "auto", "both", "ocr"])
    ap.add_argument("--samples-dir", default="samples")
    ap.add_argument("--encoder", default=None,
                    help="encoder id, or 'hashing' for a fast no-download smoke run")
    a = ap.parse_args()

    corpus = Path(a.corpus) / a.split
    truth = json.loads((corpus / "ground_truth.json").read_text(encoding="utf-8"))
    cache = Path(a.cache_dir) / a.split
    cache.mkdir(parents=True, exist_ok=True)

    packets, truths = [], []
    for p in truth["packets"]:
        packets.append(load_or_ingest(corpus / Path(p["source_path"]).name, cache, a.mode))
        truths.append(p)
    print(f"{len(packets)} packets, {sum(p.n_pages for p in packets)} pages", flush=True)

    encoder = get_encoder(a.encoder) if a.encoder else get_encoder()
    s1_pipeline = Stage1Pipeline(model_dir=a.model_dir, encoder=encoder)
    stage2 = Stage2Pipeline(chunker="structured")

    oracle_s1 = [oracle_stage1(pk, t) for pk, t in zip(packets, truths)]
    pred_s1 = [s1_pipeline.run(pk) for pk in packets]

    print("\nscoring on oracle spans (isolates Stage 2)...", flush=True)
    oracle = score_documents(packets, truths, oracle_s1, stage2, "oracle_spans")
    print("scoring on predicted spans (end to end)...", flush=True)
    predicted = score_documents(packets, truths, pred_s1, stage2, "predicted_spans")

    for label, block in (("oracle", oracle), ("predicted", predicted)):
        ag = block["aggregate"]
        print(f"\n  {label}:", flush=True)
        print(f"    token retention      {ag.get('fidelity_token_retention')}", flush=True)
        print(f"    heading  P/R/F1      {ag.get('heading_precision')} / "
              f"{ag.get('heading_recall')} / {ag.get('heading_f1')}", flush=True)
        print(f"    table cell F1        {ag.get('table_cell_f1')}   detected "
              f"{ag.get('table_tables_detected')}", flush=True)
        print(f"    key/value recall     {ag.get('kv_recall')}", flush=True)
        print(f"    answers recoverable  "
              f"{block['answer_retrievability']['recoverable']}", flush=True)
        print(f"    ms/page              {block['processing']['ms_per_page']}", flush=True)

    print("\nchunker comparison:", flush=True)
    chunkers = compare_chunkers(packets, truths, pred_s1)
    for name, blk in chunkers.items():
        c = blk["chunks"]
        print(f"  {name:11s} n={c['n_chunks']:4d} mean={c['tokens_mean']:6.1f}tk "
              f"p90={c['tokens_p90']:6.1f} tiny={c['tiny_share']:.3f} "
              f"heading_path={c['with_heading_path']:.2f} "
              f"answers={blk['answer_retrievability']['recoverable']}", flush=True)

    # Sample outputs: a deliverable in their own right, and the fastest way for a reviewer to
    # see what the structured representation actually looks like.
    samples = Path(a.samples_dir) / f"stage2_{a.split}"
    samples.mkdir(parents=True, exist_ok=True)
    written = 0
    seen_types = set()
    for pk, t, s1 in zip(packets, truths, pred_s1):
        for doc in stage2.run(pk, s1):
            if doc.doc_type in seen_types and written >= 6:
                continue
            seen_types.add(doc.doc_type)
            safe = doc.doc_id.replace("::", "__").replace("/", "_")
            (samples / f"{safe}.md").write_text(to_markdown(doc), encoding="utf-8")
            (samples / f"{safe}.json").write_text(
                json.dumps(doc.to_dict(), indent=2), encoding="utf-8")
            written += 1

    report = {
        "corpus": {"path": str(corpus), "split": a.split, "mode": a.mode,
                   "n_packets": len(packets),
                   "n_pages": sum(p.n_pages for p in packets)},
        "oracle_spans": oracle,
        "predicted_spans": predicted,
        "chunker_comparison": chunkers,
        "samples_written": written,
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {out}  |  {written} sample documents -> {samples}", flush=True)


if __name__ == "__main__":
    main()
