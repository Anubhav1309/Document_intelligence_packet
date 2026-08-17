"""Stage 2 end to end: `Packet` + `Stage1Result` -> `StructuredDocument[]`.

    for each document span found by Stage 1:
        collect its pages' Line objects
        -> semantic blocks      (blocks.py:  geometry + typography + lexical rules)
        -> section hierarchy    (structure.py)
        -> metadata             (structure.py: type-aware field extraction)
        -> chunks               (chunk.py:    section-aware, token-budgeted)
        -> JSON (canonical) + Markdown (projection)

Stage 2 does not re-read the PDF. It consumes the `Line` objects ingestion already produced,
which is what makes it identical for native and OCR input and cheap enough to re-run while
iterating on the structure rules.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..contracts import Packet, Stage1Result, StructuredDocument, json_default
from .blocks import document_blocks
from .chunk import CHUNKERS, chunk_stats
from .render import to_markdown
from .structure import build_hierarchy, extract_metadata, infer_title


class Stage2Pipeline:
    def __init__(self, chunker: str = "structured", target_tokens: int | None = None):
        if chunker not in CHUNKERS:
            raise ValueError(f"unknown chunker {chunker!r}; expected {sorted(CHUNKERS)}")
        self.chunker_name = chunker
        self.chunker = CHUNKERS[chunker]
        self.target_tokens = target_tokens

    def run(self, packet: Packet, stage1: Stage1Result) -> list[StructuredDocument]:
        by_page = {p.page_no: p for p in packet.pages}
        docs: list[StructuredDocument] = []

        for span in stage1.documents:
            pages = [(n, by_page[n].lines) for n in span.page_range if n in by_page]
            blocks = document_blocks(pages, block_prefix=f"{span.doc_id}::")
            sections = build_hierarchy(blocks, doc_prefix=f"{span.doc_id}::s")
            raw_text = "\n".join((by_page[n].text or "") for n in span.page_range
                                 if n in by_page)

            doc = StructuredDocument(
                doc_id=span.doc_id,
                packet_id=packet.packet_id,
                doc_type=span.doc_type,
                topic=span.topic,
                title=infer_title(blocks, fallback=span.doc_type),
                start_page=span.start_page,
                end_page=span.end_page,
                sections=sections,
                blocks=blocks,
                metadata={
                    **extract_metadata(raw_text, span.doc_type, blocks),
                    "label": span.label,
                    "n_pages": span.n_pages,
                    "boundary_confidence": span.boundary_confidence,
                    "type_confidence": span.type_confidence,
                    "extraction_sources": sorted({by_page[n].source
                                                  for n in span.page_range
                                                  if n in by_page}),
                },
            )
            kw = {} if self.target_tokens is None else {"target_tokens": self.target_tokens}
            doc.chunks = self.chunker(doc, **kw)
            docs.append(doc)
        return docs


def run_stage2(packet: Packet, stage1: Stage1Result, **kw) -> list[StructuredDocument]:
    return Stage2Pipeline(**kw).run(packet, stage1)


def save_documents(docs: list[StructuredDocument], out_dir: str | Path,
                   write_markdown: bool = True) -> dict:
    """Persist the canonical JSON and, optionally, the Markdown projection.

    One file per document rather than one per packet: documents are the unit the rest of the
    system addresses, and a per-document file means a single re-structured document does not
    invalidate its neighbours' artifacts.
    """
    out_dir = Path(out_dir)
    (out_dir / "json").mkdir(parents=True, exist_ok=True)
    if write_markdown:
        (out_dir / "markdown").mkdir(parents=True, exist_ok=True)

    written = {"json": [], "markdown": []}
    for d in docs:
        safe = d.doc_id.replace("::", "__").replace("/", "_")
        jf = out_dir / "json" / f"{safe}.json"
        jf.write_text(json.dumps(d.to_dict(), indent=2, default=json_default),
                      encoding="utf-8")
        written["json"].append(str(jf))
        if write_markdown:
            mf = out_dir / "markdown" / f"{safe}.md"
            mf.write_text(to_markdown(d), encoding="utf-8")
            written["markdown"].append(str(mf))
    return written


def load_documents(out_dir: str | Path) -> list[StructuredDocument]:
    d = Path(out_dir) / "json"
    if not d.exists():
        return []
    docs = []
    for f in sorted(d.glob("*.json")):
        docs.append(StructuredDocument.from_dict(
            json.loads(f.read_text(encoding="utf-8"))))
    return docs


def stage2_summary(docs: list[StructuredDocument], elapsed_ms: float = 0.0) -> dict:
    """Processing statistics for the Stage 2 benchmark report."""
    all_blocks = [b for d in docs for b in d.blocks]
    all_chunks = [c for d in docs for c in d.chunks]
    by_type: dict[str, int] = {}
    for b in all_blocks:
        by_type[b.block_type] = by_type.get(b.block_type, 0) + 1

    n_pages = sum(d.end_page - d.start_page + 1 for d in docs)
    depth = 0
    for d in docs:
        for s in d.sections:
            for node in s.walk():
                depth = max(depth, node.level)

    return {
        "n_documents": len(docs),
        "n_pages": n_pages,
        "n_blocks": len(all_blocks),
        "blocks_per_page": round(len(all_blocks) / n_pages, 2) if n_pages else 0,
        "block_type_counts": dict(sorted(by_type.items(), key=lambda kv: -kv[1])),
        "n_sections": sum(len(list(s.walk())) for d in docs for s in d.sections),
        "max_heading_depth": depth,
        "n_tables": by_type.get("table", 0),
        "n_key_values": by_type.get("key_value", 0),
        "docs_with_metadata": sum(
            1 for d in docs
            if any(k not in ("label", "n_pages", "boundary_confidence",
                             "type_confidence", "extraction_sources")
                   for k in d.metadata)),
        "chunks": chunk_stats(all_chunks),
        "elapsed_ms": round(elapsed_ms, 1),
        "ms_per_page": round(elapsed_ms / n_pages, 2) if n_pages else 0,
    }
