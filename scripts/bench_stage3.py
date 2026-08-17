"""Stage 3 benchmark: retrieval quality, configuration ablation, failure analysis, resources.

Run `--split dev --tune` first: that fits the fusion weight and the no-answer threshold and
writes them to `artifacts/stage3/config.json`. Then `--split eval` reports using those fitted
values. Fitting and reporting on the same queries would make every number the best of a sweep.

### What is measured, and why each piece exists

* **Per-family metrics.** `fact`, `identifier` and `paraphrase` queries are scored separately as
  well as together. The whole argument for a hybrid retriever is that lexical and dense fail on
  *different* families, and a single average hides exactly that -- a dense-only system can look
  competitive overall while failing every identifier query.
* **Chunk level and page level.** The gap between them is what chunking costs: finding the right
  page but the wrong chunk is a chunking defect, not a ranking one.
* **`answer_recoverable`.** The share of queries whose answer survived ingestion and structuring
  into some chunk. This is the hard ceiling on recall, and a retrieval score quoted without it is
  uninterpretable.
* **No-answer separation.** Ten queries about documents that are not in the corpus. A retriever
  always returns its top k, so its behaviour on an unanswerable query has to be measured
  deliberately -- this is the false-positive analysis.
* **Configuration ablation.** lexical-only, dense-only, RRF, and the shipped normalised fusion,
  plus the two chunking strategies and the two span-selection modes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dpi.embed import get_encoder                                      # noqa: E402
from dpi.ingest import ingest_pdf, load_packet, save_packet            # noqa: E402
from dpi.stage1 import Stage1Pipeline                                  # noqa: E402
from dpi.stage2 import Stage2Pipeline                                  # noqa: E402
from dpi.stage3 import ChunkIndex, Retriever, build_query_set          # noqa: E402
from dpi.stage3.eval_queries import query_set_summary, resolve_relevance   # noqa: E402
from dpi.stage3.metrics import evaluate_queries, no_answer_separation  # noqa: E402

CONFIG_PATH = Path("artifacts/stage3/config.json")


def load_or_ingest(pdf: Path, cache_dir: Path, mode: str):
    f = cache_dir / f"{pdf.stem}_{mode}.json"
    if f.exists():
        return load_packet(f)
    pk = ingest_pdf(pdf, mode=mode)
    save_packet(pk, f)
    return pk


def build_corpus(corpus: Path, truth: dict, cache: Path, mode: str, model_dir: str,
                 encoder, chunker: str):
    """Ingest -> Stage 1 -> Stage 2 for every packet, returning the structured documents."""
    s1 = Stage1Pipeline(model_dir=model_dir, encoder=encoder)
    s2 = Stage2Pipeline(chunker=chunker)
    docs = []
    for p in truth["packets"]:
        pk = load_or_ingest(corpus / Path(p["source_path"]).name, cache, mode)
        docs.extend(s2.run(pk, s1.run(pk)))
    return docs


def run_queries(retriever: Retriever, resolved: list[dict], top_k: int = 5) -> tuple[list, dict]:
    """Execute every query and pair the results with their gold relevance."""
    rows, answerable_cos, unanswerable_cos = [], [], []
    for item in resolved:
        q = item["query"]
        res = retriever.search(q.query, top_k=top_k)
        retrieved_chunks = [e.chunk_id for e in res.evidence]
        retrieved_pages = [p for e in res.evidence for p in e.pages]
        cos = res.meta.get("top_dense_cosine", 0.0)
        if q.family == "unanswerable":
            unanswerable_cos.append(cos)
        elif item["answer_recoverable"]:
            answerable_cos.append(cos)

        rows.append({
            "family": q.family,
            "query": q.query,
            "answer": q.answer,
            "doc_type": q.doc_type,
            "retrieved_chunks": retrieved_chunks,
            "relevant_chunks": item["relevant_chunks"],
            # Page-level relevance is deduplicated *in rank order*: a chunk spanning two pages
            # contributes both, and the same page can be returned by several chunks. Keeping
            # duplicates would let one correct chunk fill the top 5 and inflate precision@5.
            "retrieved_pages": list(dict.fromkeys(retrieved_pages)),
            "relevant_pages": item["relevant_pages"],
            "answer_recoverable": item["answer_recoverable"],
            "latency_ms": res.latency_ms,
            "top_dense_cosine": cos,
            "top_evidence": res.evidence[0].text[:200] if res.evidence else "",
            "top_doc": res.evidence[0].doc_id if res.evidence else "",
            "top_page": res.evidence[0].page_reference if res.evidence else "",
        })
    return rows, {"answerable_cosines": answerable_cos,
                  "unanswerable_cosines": unanswerable_cos}


def summarise(rows: list[dict]) -> dict:
    scored = [r for r in rows if r["family"] != "unanswerable"]
    out = {"overall": evaluate_queries(scored)}
    out["overall"]["answer_recoverable"] = round(
        float(np.mean([bool(r["answer_recoverable"]) for r in scored])), 4) if scored else None
    for fam in sorted({r["family"] for r in scored}):
        sub = [r for r in scored if r["family"] == fam]
        block = evaluate_queries(sub)
        block["answer_recoverable"] = round(
            float(np.mean([bool(r["answer_recoverable"]) for r in sub])), 4)
        out[fam] = block
    return out


def print_block(label: str, block: dict):
    ch = block.get("chunk", {})
    pg = block.get("page", {})
    print(f"  {label:26s} n={block['n_scored']:3d}/{block['n_queries']:3d}  "
          f"chunk R@1 {ch.get('recall@1', 0):.3f} R@3 {ch.get('recall@3', 0):.3f} "
          f"R@5 {ch.get('recall@5', 0):.3f} MRR {ch.get('mrr', 0):.3f} "
          f"nDCG@5 {ch.get('ndcg@5', 0):.3f} | page R@1 {pg.get('recall@1', 0):.3f} "
          f"| recoverable {block.get('answer_recoverable')}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", default="data/synthetic")
    ap.add_argument("--split", default="eval", choices=["dev", "eval"])
    ap.add_argument("--model-dir", default="artifacts/stage1")
    ap.add_argument("--cache-dir", default="artifacts/bench_cache")
    ap.add_argument("--out", default="docs/benchmarks/stage3.json")
    ap.add_argument("--mode", default="native")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--tune", action="store_true",
                    help="fit the fusion weight and no-answer threshold on this split")
    ap.add_argument("--encoder", default=None,
                    help="encoder id, or 'hashing' for a fast no-download smoke run")
    a = ap.parse_args()

    corpus = Path(a.corpus) / a.split
    truth = json.loads((corpus / "ground_truth.json").read_text(encoding="utf-8"))
    cache = Path(a.cache_dir) / a.split
    cache.mkdir(parents=True, exist_ok=True)
    encoder = get_encoder(a.encoder) if a.encoder else get_encoder()

    print(f"building the corpus from {corpus}...", flush=True)
    docs = build_corpus(corpus, truth, cache, a.mode, a.model_dir, encoder, "structured")
    chunks = [c for d in docs for c in d.chunks]
    print(f"  {len(docs)} documents, {len(chunks)} chunks", flush=True)

    queries = build_query_set(truth, seed=0)
    print(f"  query set: {query_set_summary(queries)}", flush=True)

    t0 = time.perf_counter()
    index = ChunkIndex(chunks, encoder=encoder)
    index_wall = time.perf_counter() - t0
    resolved = resolve_relevance(queries, chunks)

    dense_w = None
    fitted = {}
    if CONFIG_PATH.exists() and not a.tune:
        fitted = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        dense_w = fitted.get("dense_weight")
        print(f"  using fitted config: {fitted}", flush=True)

    sweep = []
    if a.tune:
        print("\ntuning the fusion weight...", flush=True)
        for w in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
            r = Retriever(index, dense_weight=w, fusion="norm")
            rows, _ = run_queries(r, resolved, a.top_k)
            s = summarise(rows)["overall"].get("chunk", {})
            if not s:
                raise SystemExit(
                    "no query has a resolvable answer -- the relevance sets are all empty, so "
                    "there is nothing to tune. Check that the corpus was built from the same "
                    "ground_truth.json the query set came from.")
            sweep.append({"dense_weight": w, "recall@1": s["recall@1"],
                          "recall@3": s["recall@3"], "mrr": s["mrr"],
                          "ndcg@5": s["ndcg@5"]})
            print(f"   w={w:<4} R@1 {s['recall@1']:.4f}  R@3 {s['recall@3']:.4f}  "
                  f"MRR {s['mrr']:.4f}", flush=True)
        best = max(sweep, key=lambda r: (r["mrr"], r["recall@1"]))
        dense_w = best["dense_weight"]
        print(f"   chosen dense_weight = {dense_w}", flush=True)

    kw = {} if dense_w is None else {"dense_weight": dense_w}
    shipped = Retriever(index, fusion="norm", span_mode="lexical", **kw)
    rows, cos = run_queries(shipped, resolved, a.top_k)
    summary = summarise(rows)

    print("\nshipped configuration:", flush=True)
    print_block("OVERALL", summary["overall"])
    for fam in ("fact", "identifier", "paraphrase"):
        if fam in summary:
            print_block(fam, summary[fam])

    sep = no_answer_separation(cos["answerable_cosines"], cos["unanswerable_cosines"])
    print(f"\nno-answer separation: {json.dumps(sep)}", flush=True)

    if a.tune:
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_PATH.write_text(json.dumps({
            "dense_weight": dense_w,
            "fusion": "norm",
            "span_mode": "lexical",
            "no_answer_cosine": sep.get("best_threshold"),
            # The threshold lives on one encoder's cosine scale. Recording which one lets the
            # pipeline drop it rather than misapply it if a different encoder is loaded.
            "_encoder": encoder.name,
            "fitted_on": f"{a.corpus}/{a.split}",
            "no_answer_tpr": sep.get("true_positive_rate"),
            "no_answer_fpr": sep.get("false_positive_rate"),
        }, indent=2), encoding="utf-8")
        print(f"wrote fitted config -> {CONFIG_PATH}", flush=True)

    # -- ablation ------------------------------------------------------------------
    print("\nablation:", flush=True)
    ablation = {}
    variants = {
        "lexical only (BM25)": dict(fusion="lexical"),
        "dense only (e5-small)": dict(fusion="dense"),
        "hybrid RRF": dict(fusion="rrf", **kw),
        "hybrid normalised (SHIPPED)": dict(fusion="norm", **kw),
        "hybrid, no span selection": dict(fusion="norm", span_mode="none", **kw),
        "hybrid, dense span selection": dict(fusion="norm", span_mode="hybrid", **kw),
    }
    for name, cfg in variants.items():
        r = Retriever(index, **cfg)
        rws, _ = run_queries(r, resolved, a.top_k)
        s = summarise(rws)
        ablation[name] = {"overall": s["overall"],
                          **{f: s[f] for f in ("fact", "identifier", "paraphrase") if f in s}}
        # `.get` rather than `[...]`: when no query has a resolvable answer, `evaluate_queries`
        # returns counts only and no metric block. That is the correct behaviour -- averaging a
        # NaN into MRR would silently corrupt the headline -- so the reader must tolerate it.
        ch = s["overall"].get("chunk", {})
        lat = s["overall"].get("latency_ms", {})
        ident = s.get("identifier", {}).get("chunk", {}).get("recall@1", float("nan"))
        para = s.get("paraphrase", {}).get("chunk", {}).get("recall@1", float("nan"))
        print(f"  {name:30s} R@1 {ch.get('recall@1', float('nan')):.4f}  "
              f"R@3 {ch.get('recall@3', float('nan')):.4f}  "
              f"MRR {ch.get('mrr', float('nan')):.4f}  | "
              f"ident R@1 {ident:.3f}  para R@1 {para:.3f}  "
              f"| {lat.get('median', 0):.1f} ms", flush=True)

    # -- chunking strategy, end to end through retrieval ----------------------------
    print("\nchunking strategy (retrieval quality):", flush=True)
    chunkers = {}
    for name in ("structured", "fixed"):
        d2 = build_corpus(corpus, truth, cache, a.mode, a.model_dir, encoder, name)
        ck = [c for d in d2 for c in d.chunks]
        idx2 = ChunkIndex(ck, encoder=encoder)
        res2 = resolve_relevance(queries, ck)
        r2 = Retriever(idx2, fusion="norm", span_mode="lexical", **kw)
        rws, _ = run_queries(r2, res2, a.top_k)
        s = summarise(rws)
        chunkers[name] = {"overall": s["overall"], "n_chunks": len(ck),
                          "index_stats": idx2.stats}
        ch = s["overall"].get("chunk", {})
        pg = s["overall"].get("page", {})
        print(f"  {name:11s} n={len(ck):4d}  chunk R@1 {ch.get('recall@1', float('nan')):.4f} "
              f"MRR {ch.get('mrr', float('nan')):.4f}  | "
              f"page R@1 {pg.get('recall@1', float('nan')):.4f}  "
              f"| recoverable {s['overall']['answer_recoverable']}", flush=True)

    # -- failure analysis -----------------------------------------------------------
    fails = [r for r in rows
             if r["family"] != "unanswerable" and r["answer_recoverable"]
             and not (set(r["retrieved_chunks"][:1]) & set(r["relevant_chunks"]))]
    unrecoverable = [r for r in rows
                     if r["family"] != "unanswerable" and not r["answer_recoverable"]]
    false_positives = [r for r in rows if r["family"] == "unanswerable"
                       and r["top_dense_cosine"] >= (sep.get("best_threshold") or 1.0)]

    print(f"\nfailure analysis: {len(fails)} rank-1 misses, "
          f"{len(unrecoverable)} answers unrecoverable, "
          f"{len(false_positives)} unanswerable queries above threshold", flush=True)
    for r in fails[:6]:
        print(f"  MISS [{r['family']}] {r['query'][:64]!r}", flush=True)
        print(f"       wanted {r['answer']!r} | got {r['top_page']} "
              f"{r['top_evidence'][:70]!r}", flush=True)
    for r in unrecoverable[:5]:
        print(f"  UNRECOVERABLE [{r['family']}] answer {r['answer']!r} "
              f"({r['doc_type']})", flush=True)

    report = {
        "corpus": {"path": str(corpus), "split": a.split, "mode": a.mode,
                   "n_documents": len(docs), "n_chunks": len(chunks)},
        "query_set": query_set_summary(queries),
        "config": {"dense_weight": dense_w, "fusion": "norm", "span_mode": "lexical",
                   "top_k": a.top_k, "fitted": fitted or None},
        "fusion_weight_sweep": sweep,
        "shipped": summary,
        "no_answer": sep,
        "ablation": ablation,
        "chunker_comparison": chunkers,
        "index": {**index.stats, "index_wall_seconds": round(index_wall, 2)},
        "failure_analysis": {
            "n_rank1_misses": len(fails),
            "n_unrecoverable": len(unrecoverable),
            "n_false_positives_unanswerable": len(false_positives),
            "rank1_misses": [
                {k: r[k] for k in ("family", "query", "answer", "doc_type",
                                   "top_page", "top_evidence")} for r in fails[:20]],
            "unrecoverable": [
                {k: r[k] for k in ("family", "query", "answer", "doc_type")}
                for r in unrecoverable[:20]],
        },
        "per_query": rows,
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {out}", flush=True)


if __name__ == "__main__":
    main()
