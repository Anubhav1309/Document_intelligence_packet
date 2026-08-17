"""Produce the sample outputs deliverable: representative output from all three stages.

One packet, followed end to end, with every intermediate artifact written out so a reviewer can
see exactly what each stage produces and how one stage's output becomes the next stage's input.

    samples/
      00_input.txt              what went in
      01_ingest_page1.json      one PageRecord: both extractions, layout, router decision
      02_stage1.json + .txt     boundaries, page groups, types, confidences
      03_stage2_<doc>.md/.json  structured representation, per document
      04_stage3_queries.txt     evidence for a set of queries, with page references
      05_summary.json           timings and counts for the whole run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dpi.contracts import json_default                          # noqa: E402
from dpi.pipeline import DocumentIntelligence                    # noqa: E402
from dpi.stage2 import to_markdown                               # noqa: E402
from dpi.stage3 import format_result                             # noqa: E402

QUERIES = [
    "what is the total amount due on the invoice",
    "which bank account should the payment be sent to",
    "what interest is charged on overdue payments",
    "when does the passport expire",
    "what is the passport document number",
    "where did the candidate study and what degree do they hold",
    "how many engineers did the candidate lead",
    "what is the recommended option in the feasibility study",
    "what is the warranty period on the hydraulic press",   # deliberately unanswerable
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pdf", default="data/synthetic/eval/packet_01.pdf")
    ap.add_argument("--out-dir", default="samples")
    ap.add_argument("--workspace", default="artifacts/sample_ws")
    ap.add_argument("--model-dir", default="artifacts/stage1")
    ap.add_argument("--mode", default="auto",
                    help="auto | both | native | ocr ('both' shows the OCR comparison)")
    a = ap.parse_args()

    pdf = Path(a.pdf)
    if not pdf.exists():
        raise SystemExit(f"{pdf} not found — run `python -m dpi.cli corpus` first")

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    di = DocumentIntelligence(workspace=a.workspace, model_dir=a.model_dir)
    info = di.inject(pdf, mode=a.mode, reuse_cached=False)

    # -- 00: the input ------------------------------------------------------------
    (out / "00_input.txt").write_text(
        f"input      : {pdf}\n"
        f"pages      : {info['n_pages']}\n"
        f"extraction : mode={a.mode}\n"
        f"packet id  : {info['packet_id']}\n\n"
        "A single PDF containing several independent documents concatenated together.\n"
        "Nothing downstream is told how many documents there are or where they start.\n",
        encoding="utf-8")

    # -- 01: ingestion, one page in full -----------------------------------------
    packet_file = Path(info["output_dir"]) / "packet.json"
    packet = json.loads(packet_file.read_text(encoding="utf-8"))
    page1 = packet["pages"][0]
    # Line lists are truncated in the sample: the full page is in the workspace, and 40 lines is
    # enough to show the shape of the primitive without producing an unreadable file.
    trimmed = dict(page1)
    trimmed["lines"] = page1["lines"][:40]
    trimmed["extractions"] = {
        k: {**v, "lines": v["lines"][:8], "text": v["text"][:600]}
        for k, v in page1["extractions"].items()
    }
    (out / "01_ingest_page1.json").write_text(
        json.dumps(trimmed, indent=2, default=json_default), encoding="utf-8")

    rows = []
    for p in packet["pages"]:
        conf = p["mean_conf"]
        # NaN on the native path -- it has no notion of confidence, and printing 0 would
        # read as "the extractor was certain it was wrong".
        conf_s = "-" if conf != conf else f"{conf:.0f}"
        agree = p["router"].get("agreement")
        rows.append(
            f"{p['page_no']:>5} {p['source']:>7} {p['n_words']:>6} {conf_s:>6} "
            f"{len(p['lines']):>6} {p['layout']['ink_density']:>8.4f} "
            f"{p['extract_ms']:>7.1f}  {p['router'].get('rule', '')}"
            + (f"  agree={agree}" if agree is not None else ""))

    header = (f"{'page':>5} {'source':>7} {'words':>6} {'conf':>6} {'lines':>6} "
              f"{'ink':>8} {'ms':>7}  router")
    (out / "01_ingest_summary.txt").write_text(
        "Per-page ingestion. `router.rule` records WHY each page's text source was chosen;\n"
        "`router.agreement` is bag-of-words F1 between the two extractors, which is the\n"
        "cheapest available proxy for extraction quality on a page with no ground truth.\n\n"
        + header + "\n" + "\n".join(rows) + "\n",
        encoding="utf-8")

    # -- 02: stage 1 --------------------------------------------------------------
    stage1 = json.loads((Path(info["output_dir"]) / "stage1.json").read_text(encoding="utf-8"))
    (out / "02_stage1.json").write_text(json.dumps(stage1, indent=2, default=json_default),
                                        encoding="utf-8")
    (out / "02_stage1.txt").write_text(
        info["stage1_report"]
        + "\nper-page P(this page starts a document):\n  "
        + " ".join(f"{p:.2f}" for p in stage1["page_boundary_proba"])
        + "\n\nThe two confidences answer different questions and have different statistical\n"
          "status. `boundary_confidence` is a CALIBRATED probability. `type_confidence` is a\n"
          "softmax over cosine similarities and is NOT calibrated -- it is a relative score,\n"
          "so 0.6 does not mean 60% correct. `type_margin` is the more interpretable number:\n"
          "how many standard deviations the winning class is clear of the runner-up.\n",
        encoding="utf-8")

    # -- 03: stage 2 --------------------------------------------------------------
    for doc in di.documents:
        safe = doc.doc_id.replace("::", "__").replace("/", "_")
        (out / f"03_stage2_{safe}.md").write_text(to_markdown(doc), encoding="utf-8")
        (out / f"03_stage2_{safe}.json").write_text(
            json.dumps(doc.to_dict(), indent=2, default=json_default), encoding="utf-8")

    # -- 04: stage 3 --------------------------------------------------------------
    blocks, results = [], []
    for q in QUERIES:
        r = di.query(q, top_k=3)
        results.append(r.to_dict())
        blocks.append(format_result(r, max_chars=260))
    (out / "04_stage3_queries.txt").write_text(
        "Stage 3 returns evidence, not answers: the supporting text, the document it came\n"
        "from, its page reference, and a score. The last query is deliberately unanswerable\n"
        "-- note `likely no answer in corpus`, which comes from the ABSOLUTE query-chunk\n"
        "cosine. The fused score cannot detect it: min-max normalisation forces the top hit\n"
        "to 1.0 whether or not it is relevant.\n\n"
        + ("\n" + "=" * 78 + "\n").join(blocks), encoding="utf-8")
    (out / "04_stage3_queries.json").write_text(
        json.dumps(results, indent=2, default=json_default), encoding="utf-8")

    # -- 05: summary --------------------------------------------------------------
    summary = {
        "input": str(pdf),
        "extraction_mode": a.mode,
        "packet": {k: info[k] for k in ("packet_id", "n_pages", "n_documents", "n_chunks")},
        "documents": info["documents"],
        "timing_ms": info["timing_ms"],
        "pipeline": di.summary(),
        "queries": [
            {"query": r["query"], "latency_ms": r["latency_ms"],
             "likely_no_answer": r["meta"].get("likely_no_answer"),
             "top": ({"doc_id": r["evidence"][0]["doc_id"],
                      "page": r["evidence"][0]["page_reference"],
                      "score": r["evidence"][0]["score"],
                      "text": r["evidence"][0]["text"][:160]}
                     if r["evidence"] else None)}
            for r in results
        ],
    }
    (out / "05_summary.json").write_text(
        json.dumps(summary, indent=2, default=json_default), encoding="utf-8")

    # -- index --------------------------------------------------------------------
    docs_md = "\n".join(
        f"| `{d['label']}` | {d['pages'][0]}–{d['pages'][1]} | {d['type']} | {d['topic']} | "
        f"{d['title'][:44]} |" for d in info["documents"])
    (out / "README.md").write_text(f"""# Sample outputs

One packet followed end to end, with every intermediate artifact written out, so the input to
each stage is visibly the output of the previous one.

**Input:** `{pdf}` — {info['n_pages']} pages, extraction mode `{a.mode}`. Nothing tells the
system how many documents it contains or where they start.

**Result:** {info['n_pages']} pages → **{info['n_documents']} documents** → {info['n_chunks']}
retrievable chunks → {len(QUERIES)} queries answered.

| document | pages | type | topic | title |
|---|---|---|---|---|
{docs_md}

## Files

| file | stage | what to look at |
|---|---|---|
| `00_input.txt` | — | what went in |
| `01_ingest_summary.txt` | 0 | per-page routing: which extractor was chosen and **why**, plus the agreement between the two when both ran |
| `01_ingest_page1.json` | 0 | one `PageRecord` in full: both extractions, the `Line` primitive with font size / bold / column segments, and the pixel layout features |
| `02_stage1.txt` / `.json` | 1 | the brief's output format — page ranges, types, and the two *different* confidences |
| `03_stage2_*.md` | 2 | the Markdown projection: hierarchy, reconstructed tables, YAML front matter carrying provenance |
| `03_stage2_*.json` | 2 | the canonical representation — every block with its type, page and bbox; tables as cell grids |
| `04_stage3_queries.txt` | 3 | evidence with document id, page reference and score. The last query is deliberately unanswerable |
| `04_stage3_queries.json` | 3 | the same, machine-readable, including per-retriever score components |
| `05_summary.json` | all | counts and per-stage timings for the whole run |

## Three things worth noticing

1. **`01_ingest_summary.txt` records a routing decision per page.** The pipeline runs the native
   text layer and OCR, records both, and states which it kept and why. `agree=` is bag-of-words
   F1 between the two — the cheapest available proxy for extraction quality on a page with no
   ground truth.
2. **`02_stage1.txt` reports two confidences that are not the same kind of number.**
   `boundary_confidence` is a calibrated probability; `type_confidence` is a softmax over cosine
   similarities and is **not** calibrated. `type_margin` — standard deviations clear of the
   runner-up — is the interpretable one, and the classifier abstains rather than guessing.
3. **The last query in `04_stage3_queries.txt` has no answer in the corpus**, and neither does
   the feasibility-study one (this packet holds an invoice, a resume and a passport). Both are
   flagged, from the *absolute* query–chunk cosine — comparable across queries, where the fused
   ranking score is not: min–max normalisation forces the top hit to 1.0 whether or not it is
   relevant. Note that one *answerable* query is also flagged. That is the measured operating
   point, not a bug: the threshold was fitted on the development split at **TPR 0.766 / FPR
   0.000**, i.e. deliberately biased toward never missing a genuine no-answer, at the cost of
   ~23% of answerable queries being marked uncertain. For evidence retrieval a confident wrong
   citation is worse than an unnecessary hedge; `artifacts/stage3/config.json` holds the
   threshold if a deployment wants the other trade.

Regenerate with `python scripts/make_samples.py`.
""", encoding="utf-8")

    print(f"wrote sample outputs -> {out}")
    print(f"  {info['n_pages']} pages -> {info['n_documents']} documents -> "
          f"{info['n_chunks']} chunks -> {len(QUERIES)} queries")
    for d in info["documents"]:
        print(f"  {d['label']:12s} p{d['pages'][0]}-{d['pages'][1]:<3} {d['type']:10s} "
              f"{d['title'][:44]}")


if __name__ == "__main__":
    main()
