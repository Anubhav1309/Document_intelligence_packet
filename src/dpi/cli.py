"""Command-line interface.

    dpi ingest   packet.pdf              # stage 0: PDF -> packet.json (native text + OCR)
    dpi split    packet.pdf              # stage 1: boundaries, groups, types, confidence
    dpi structure packet.pdf             # stage 2: hierarchy + chunks (JSON + Markdown)
    dpi inject   packet.pdf [more.pdf]   # stages 0-2 and build the retrieval index
    dpi query    "how much is owed"      # stage 3: evidence with document id + page ref
    dpi run      packet.pdf -q "..."     # everything, in one command
    dpi info                             # what is in the workspace

Every subcommand writes its output under `--workspace`, so the stages compose across separate
invocations: `dpi inject` once, then `dpi query` as often as you like without re-reading a PDF.
`--json` makes any subcommand emit machine-readable output instead of the formatted report.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .contracts import json_default


def _dump(obj):
    print(json.dumps(obj, indent=2, default=json_default))


def _pipeline(args):
    from .pipeline import DocumentIntelligence
    return DocumentIntelligence(
        workspace=args.workspace, model_dir=args.model_dir,
        encoder_name=args.encoder, chunker=args.chunker,
        use_geometry=not args.no_geometry, use_decoder=not args.no_decoder,
    )


# --------------------------------------------------------------------------------
# subcommands
# --------------------------------------------------------------------------------

def cmd_ingest(args) -> int:
    from .ingest import ingest_pdf, save_packet

    pk = ingest_pdf(args.pdf, dpi=args.dpi, lang=args.lang, mode=args.mode,
                    max_pages=args.max_pages)
    out = Path(args.out or (Path(args.workspace) / Path(args.pdf).stem / "packet.json"))
    save_packet(pk, out)

    if args.json:
        _dump({"packet_id": pk.packet_id, "n_pages": pk.n_pages, "meta": pk.meta,
               "output": str(out)})
        return 0

    print(f"{pk.packet_id}: {pk.n_pages} pages -> {out}")
    print(f"  mode={pk.meta['mode']} dpi={pk.meta['dpi']} "
          f"ocr_available={pk.meta['ocr_available']}")
    print(f"  sources: {pk.meta['source_counts']}   "
          f"{pk.meta['ms_per_page']} ms/page")
    print(f"\n  {'page':>4} {'source':>7} {'words':>6} {'conf':>5} {'ink':>7} "
          f"{'lines':>6} {'ms':>7}  router")
    for p in pk.pages:
        conf = "-" if p.mean_conf != p.mean_conf else f"{p.mean_conf:.0f}"
        ink = p.layout.get("ink_density", float("nan"))
        print(f"  {p.page_no:>4} {p.source:>7} {p.n_words:>6} {conf:>5} "
              f"{ink:>7.4f} {len(p.lines):>6} {p.extract_ms:>7.1f}  "
              f"{p.router.get('rule', '')}")
    return 0


def cmd_split(args) -> int:
    from .ingest import ingest_pdf
    from .stage1 import format_stage1

    di = _pipeline(args)
    pk = ingest_pdf(args.pdf, dpi=args.dpi, lang=args.lang, mode=args.mode,
                    max_pages=args.max_pages)
    result = di.stage1.run(pk)
    if args.json:
        _dump(result.to_dict())
        return 0
    print(format_stage1(result))
    print(f"per-page P(starts a document): "
          f"{[round(p, 2) for p in result.page_boundary_proba]}")
    print(f"scorer={result.meta['scorer']}  decoder={result.meta['decoder']}  "
          f"{result.meta['timing_ms']['per_page']} ms/page")
    return 0


def cmd_structure(args) -> int:
    from .ingest import ingest_pdf
    from .stage2 import save_documents, stage2_summary, to_markdown

    di = _pipeline(args)
    pk = ingest_pdf(args.pdf, dpi=args.dpi, lang=args.lang, mode=args.mode,
                    max_pages=args.max_pages)
    s1 = di.stage1.run(pk)
    docs = di.stage2.run(pk, s1)
    out_dir = Path(args.out or (Path(args.workspace) / Path(args.pdf).stem / "documents"))
    save_documents(docs, out_dir)

    if args.json:
        _dump({"n_documents": len(docs), "output_dir": str(out_dir),
               "summary": stage2_summary(docs),
               "documents": [d.to_dict() for d in docs]})
        return 0

    print(json.dumps(stage2_summary(docs), indent=2, default=json_default))
    print(f"\nwrote {len(docs)} documents -> {out_dir}")
    if args.show:
        for d in docs:
            print("\n" + "=" * 78)
            print(to_markdown(d))
    return 0


def cmd_inject(args) -> int:
    di = _pipeline(args)
    infos = di.inject_many(args.pdf, mode=args.mode, dpi=args.dpi, lang=args.lang,
                           max_pages=args.max_pages,
                           reuse_cached=not args.no_cache)
    if args.json:
        _dump({"packets": infos, "workspace": di.summary()})
        return 0
    for info in infos:
        print(info["stage1_report"])
        print(f"  -> {info['n_chunks']} chunks   {info['timing_ms']}")
        print("-" * 78)
    print(json.dumps(di.summary(), indent=2, default=json_default))
    return 0


def cmd_query(args) -> int:
    from .stage3 import format_result

    di = _pipeline(args)
    n = di.load_workspace()
    if n == 0:
        print(f"no documents in {args.workspace}. Run `dpi inject <pdf>` first.",
              file=sys.stderr)
        return 2
    result = di.query(args.question, top_k=args.top_k, doc_type=args.doc_type,
                      packet_id=args.packet_id)
    if args.json:
        _dump(result.to_dict())
        return 0
    print(format_result(result))
    return 0


def cmd_run(args) -> int:
    from .stage3 import format_result

    di = _pipeline(args)
    infos = di.inject_many(args.pdf, mode=args.mode, dpi=args.dpi, lang=args.lang,
                           max_pages=args.max_pages, reuse_cached=not args.no_cache)
    results = [di.query(q, top_k=args.top_k) for q in (args.question or [])]

    if args.json:
        _dump({"packets": infos, "queries": [r.to_dict() for r in results]})
        return 0
    for info in infos:
        print(info["stage1_report"])
    for r in results:
        print("=" * 78)
        print(format_result(r))
    return 0


def cmd_info(args) -> int:
    di = _pipeline(args)
    di.load_workspace()
    s = di.summary()
    if args.json:
        _dump(s)
        return 0
    print(json.dumps(s, indent=2, default=json_default))
    for d in di.documents:
        print(f"  {d.doc_id:44s} p{d.start_page}-{d.end_page:<3} "
              f"{d.doc_type:12s} {len(d.chunks):3d} chunks  {d.title[:40]}")
    return 0


def cmd_corpus(args) -> int:
    """Generate the synthetic benchmark corpus (dev + eval splits)."""
    from .synth import generate_all

    out = generate_all(args.out_dir, seed=args.seed)
    for split, t in out.items():
        print(f"{split}: {t['n_packets']} packets, "
              f"{sum(p['n_pages'] for p in t['packets'])} pages, "
              f"{sum(len(p['documents']) for p in t['packets'])} documents, "
              f"{sum(len(d['facts']) for p in t['packets'] for d in p['documents'])} facts"
              f"  -> {Path(args.out_dir) / split}")
    return 0


# --------------------------------------------------------------------------------
# argument parsing
# --------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="dpi", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workspace", default="artifacts/workspace",
                    help="where stage outputs and the index are stored")
    ap.add_argument("--model-dir", default="artifacts/stage1",
                    help="trained boundary model; falls back to the rule cascade if absent")
    ap.add_argument("--encoder", default=None,
                    help="sentence-transformers model id, or 'hashing' for the "
                         "no-download fallback")
    ap.add_argument("--chunker", default="structured", choices=["structured", "fixed"])
    ap.add_argument("--no-geometry", action="store_true",
                    help="disable the geometric boundary prior (ablation)")
    ap.add_argument("--no-decoder", action="store_true",
                    help="threshold each page independently instead of decoding (ablation)")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    sub = ap.add_subparsers(dest="command", required=True)

    def add_pdf_opts(p, many=False):
        p.add_argument("pdf", nargs="+" if many else None, help="input PDF")
        p.add_argument("--mode", default="auto", choices=["auto", "both", "native", "ocr"],
                       help="auto: native text with OCR fallback; both: run both and record "
                            "both")
        p.add_argument("--dpi", type=int, default=150)
        p.add_argument("--lang", default="eng", help="tesseract languages, e.g. nld+eng")
        p.add_argument("--max-pages", type=int, default=None)

    p = sub.add_parser("ingest", help="stage 0: PDF -> packet JSON")
    add_pdf_opts(p)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("split", help="stage 1: boundaries, page groups, types")
    add_pdf_opts(p)
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("structure", help="stage 2: hierarchy, metadata, chunks")
    add_pdf_opts(p)
    p.add_argument("--out", default=None)
    p.add_argument("--show", action="store_true", help="print the Markdown rendering")
    p.set_defaults(func=cmd_structure)

    p = sub.add_parser("inject", help="stages 0-2 plus indexing")
    add_pdf_opts(p, many=True)
    p.add_argument("--no-cache", action="store_true", help="re-ingest even if cached")
    p.set_defaults(func=cmd_inject)

    p = sub.add_parser("query", help="stage 3: retrieve evidence")
    p.add_argument("question")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--doc-type", default=None, help="restrict to one document type")
    p.add_argument("--packet-id", default=None)
    p.set_defaults(func=cmd_query)

    p = sub.add_parser("run", help="inject and query in one command")
    add_pdf_opts(p, many=True)
    p.add_argument("-q", "--question", action="append")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--no-cache", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("info", help="describe the workspace")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("corpus", help="generate the synthetic benchmark corpus")
    p.add_argument("--out-dir", default="data/synthetic")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_corpus)

    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        return 130
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        # Expected, actionable failures get a message; anything else keeps its traceback,
        # which is what a bug report needs.
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
