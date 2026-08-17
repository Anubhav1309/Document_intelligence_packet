"""Data contracts shared by every stage.

The whole system is a pipeline of pure data transforms:

    PDF  --ingest-->  Packet(PageRecord[])       # stage 0
         --stage1-->  Packet + DocumentSpan[]    # boundaries, groups, types
         --stage2-->  StructuredDocument[]       # hierarchy + chunks
         --stage3-->  Evidence[]                 # answers to a query

Every arrow is JSON-serialisable on both ends. That is deliberate: each stage can be
run, cached, inspected and benchmarked in isolation, and a stage can be swapped out
without touching its neighbours. Nothing downstream ever imports pypdfium2, tesseract
or LightGBM -- they only see these dataclasses.

`to_dict`/`from_dict` are hand-written rather than using pickle so the on-disk format
survives a refactor of these classes (a pickle is bound to the class identity that
wrote it, which makes a cache directory a liability instead of an asset).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


# --------------------------------------------------------------------------------
# Stage 0 -- ingestion
# --------------------------------------------------------------------------------

@dataclass
class Line:
    """One reconstructed line of text with its geometry.

    This is the single most important design choice in the ingestion layer: the native
    text path and the OCR path both produce `Line` objects, so every structural
    heuristic in Stage 2 is written once and works identically on born-digital and
    scanned input. Coordinates are normalised to [0, 1] of the page box, which makes
    them comparable across pages of different sizes and across the two extractors
    (pdfium reports PDF points, tesseract reports pixels).

    `size` is the font-size proxy and the two paths derive it differently, which is worth
    stating because heading detection rests on it:

    * native -- the *exact* font size reported by pdfium, normalised by page height.
    * OCR    -- the 80th percentile of word bounding-box heights on the line. The tight
      box of a word without ascenders ("was") is much shorter than one with them
      ("Wright"), so a mean would make the same font size look different from line to
      line; a high percentile recovers the full extent.

    `bold` is the fraction of characters in a bold face. It is only available on the
    native path (pdfium reports the font name); OCR leaves it at 0.0, so every consumer
    must treat it as one cue among several rather than a requirement.
    """

    text: str
    x0: float
    y0: float          # 0.0 = top of page
    x1: float
    y1: float
    size: float        # normalised font size -- see the note above
    bold: float = 0.0  # fraction of chars in a bold face; 0.0 when unknown (OCR)
    conf: float = 100.0  # OCR word confidence; 100 on the native path
    # Runs of text within the line separated by a gap wide enough to be structural
    # rather than a word space, as (x0, x1, text). A PDF has no table object: the ONLY
    # evidence that four values on one baseline are four table cells is that they sit at
    # four repeated x offsets. Collapsing a line to a single string destroys that
    # evidence, so the segmentation is preserved here and consumed by Stage 2.
    segments: list[tuple[float, float, str]] = field(default_factory=list)

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def y_mid(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Line":
        d = {k: v for k, v in d.items() if k in cls.__annotations__}
        # JSON has no tuples; segments come back as lists and are normalised here so
        # code downstream can rely on a single shape.
        if "segments" in d:
            d["segments"] = [(float(a), float(b), str(t)) for a, b, t in d["segments"]]
        return cls(**d)


@dataclass
class Extraction:
    """The result of ONE extraction method on one page.

    Both methods are recorded whenever both were run, rather than only the winner.
    Keeping the loser is what makes the router auditable: a disagreement between the
    two texts is the cheapest available signal that a page was extracted badly.
    """

    method: str                       # "native" | "ocr"
    text: str = ""
    lines: list[Line] = field(default_factory=list)
    n_words: int = 0
    mean_conf: float = float("nan")   # NaN on the native path -- it has no notion of confidence
    ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "text": self.text,
            "lines": [ln.to_dict() for ln in self.lines],
            "n_words": self.n_words,
            "mean_conf": self.mean_conf,
            "ms": self.ms,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Extraction":
        return cls(
            method=d["method"],
            text=d.get("text", ""),
            lines=[Line.from_dict(x) for x in d.get("lines", [])],
            n_words=d.get("n_words", 0),
            mean_conf=d.get("mean_conf", float("nan")),
            ms=d.get("ms", 0.0),
        )


@dataclass
class PageRecord:
    """One page, normalised. The contract between ingestion and everything downstream.

    `layout` holds plain floats and a small profile vector rather than a bitmap: Stage 1
    needs *comparable numbers* between adjacent pages, and keeping images out of the
    record is what allows a 5,000-page packet to stay in memory.
    """

    page_no: int                       # 1-indexed within the packet
    width: int                         # rendered pixels
    height: int
    text: str = ""                     # the chosen text (see `source`)
    source: str = "empty"              # "native" | "ocr" | "empty"
    lines: list[Line] = field(default_factory=list)
    layout: dict = field(default_factory=dict)
    n_words: int = 0
    mean_conf: float = float("nan")
    extract_ms: float = 0.0
    extractions: dict[str, Extraction] = field(default_factory=dict)
    router: dict = field(default_factory=dict)   # why this source was chosen

    def to_dict(self) -> dict:
        return {
            "page_no": self.page_no,
            "width": self.width,
            "height": self.height,
            "text": self.text,
            "source": self.source,
            "lines": [ln.to_dict() for ln in self.lines],
            "layout": self.layout,
            "n_words": self.n_words,
            "mean_conf": self.mean_conf,
            "extract_ms": self.extract_ms,
            "extractions": {k: v.to_dict() for k, v in self.extractions.items()},
            "router": self.router,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PageRecord":
        return cls(
            page_no=d["page_no"],
            width=d.get("width", 0),
            height=d.get("height", 0),
            text=d.get("text", ""),
            source=d.get("source", "empty"),
            lines=[Line.from_dict(x) for x in d.get("lines", [])],
            layout=d.get("layout", {}),
            n_words=d.get("n_words", 0),
            mean_conf=d.get("mean_conf", float("nan")),
            extract_ms=d.get("extract_ms", 0.0),
            extractions={k: Extraction.from_dict(v)
                         for k, v in d.get("extractions", {}).items()},
            router=d.get("router", {}),
        )


@dataclass
class Packet:
    """A whole input PDF after ingestion: the JSON file the user injects downstream."""

    packet_id: str
    source_path: str
    pages: list[PageRecord] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def n_pages(self) -> int:
        return len(self.pages)

    def to_dict(self) -> dict:
        return {
            "packet_id": self.packet_id,
            "source_path": self.source_path,
            "n_pages": self.n_pages,
            "meta": self.meta,
            "pages": [p.to_dict() for p in self.pages],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Packet":
        return cls(
            packet_id=d["packet_id"],
            source_path=d.get("source_path", ""),
            pages=[PageRecord.from_dict(p) for p in d.get("pages", [])],
            meta=d.get("meta", {}),
        )


# --------------------------------------------------------------------------------
# Stage 1 -- boundaries, grouping, type
# --------------------------------------------------------------------------------

@dataclass
class DocumentSpan:
    """One detected document inside a packet.

    Two confidences are carried, not one, because they answer different questions and
    have different statistical status:

    * `boundary_confidence` is a *calibrated* probability from the boundary model --
      "is this page range really one document".
    * `type_confidence` is a softmax over cosine similarities and is **not** calibrated;
      it is a relative score. Reporting them under one name would imply a comparability
      that does not exist.
    """

    doc_id: str
    label: str                    # "Document A", ...
    start_page: int               # 1-indexed, inclusive
    end_page: int                 # 1-indexed, inclusive
    doc_type: str = "Unknown"     # FORM axis: what the document IS
    topic: str = "Unknown"        # TOPIC axis: what it is ABOUT
    boundary_confidence: float = 0.0
    type_confidence: float = 0.0
    topic_confidence: float = 0.0
    type_margin: float = 0.0
    evidence: dict = field(default_factory=dict)   # which signals fired, for audit

    @property
    def n_pages(self) -> int:
        return self.end_page - self.start_page + 1

    @property
    def page_range(self) -> list[int]:
        return list(range(self.start_page, self.end_page + 1))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["n_pages"] = self.n_pages
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "DocumentSpan":
        d = {k: v for k, v in d.items() if k != "n_pages"}
        return cls(**d)


@dataclass
class Stage1Result:
    packet_id: str
    n_pages: int
    documents: list[DocumentSpan] = field(default_factory=list)
    page_boundary_proba: list[float] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "packet_id": self.packet_id,
            "n_pages": self.n_pages,
            "n_documents": len(self.documents),
            "documents": [d.to_dict() for d in self.documents],
            "page_boundary_proba": [round(float(p), 4) for p in self.page_boundary_proba],
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Stage1Result":
        return cls(
            packet_id=d["packet_id"],
            n_pages=d["n_pages"],
            documents=[DocumentSpan.from_dict(x) for x in d.get("documents", [])],
            page_boundary_proba=d.get("page_boundary_proba", []),
            meta=d.get("meta", {}),
        )


# --------------------------------------------------------------------------------
# Stage 2 -- structure
# --------------------------------------------------------------------------------

BLOCK_TYPES = (
    "title", "heading", "paragraph", "list_item", "table",
    "key_value", "caption", "header", "footer", "page_number",
    # The machine-readable zone of an identity document (and its equivalents): a dense
    # run of capitals, digits and filler characters that duplicates fields printed
    # elsewhere on the page. Kept as a block so nothing is lost, excluded from chunks
    # because it is noise for retrieval -- see `blocks.py`.
    "machine_readable",
)


@dataclass
class Block:
    """A semantic block of a document: the leaf unit of the structure tree."""

    block_id: str
    block_type: str              # one of BLOCK_TYPES
    text: str
    page: int                    # 1-indexed page in the ORIGINAL packet
    level: int = 0               # heading level 1..6; 0 for non-headings
    bbox: tuple[float, float, float, float] | None = None
    rows: list[list[str]] | None = None    # populated for tables only
    key: str | None = None                 # populated for key_value only
    value: str | None = None
    # The list marker that was stripped from `text`, for list_item blocks ("1.", "a)", "-").
    # Stripped from the body because a marker is presentation rather than content and would
    # pollute retrieval; kept here because discarding it makes the representation lossy and
    # silently turns an ORDERED list into an unordered one. The fidelity metric counts it as
    # retained, and the Markdown renderer uses it to keep numbering.
    marker: str | None = None
    confidence: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Block":
        bbox = d.get("bbox")
        d = dict(d)
        d["bbox"] = tuple(bbox) if bbox else None
        return cls(**d)


@dataclass
class Section:
    """A node of the logical hierarchy: a heading plus everything under it."""

    section_id: str
    heading: str
    level: int
    page_start: int
    page_end: int
    blocks: list[Block] = field(default_factory=list)
    children: list["Section"] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "section_id": self.section_id,
            "heading": self.heading,
            "level": self.level,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "blocks": [b.to_dict() for b in self.blocks],
            "children": [c.to_dict() for c in self.children],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Section":
        return cls(
            section_id=d["section_id"],
            heading=d.get("heading", ""),
            level=d.get("level", 0),
            page_start=d.get("page_start", 0),
            page_end=d.get("page_end", 0),
            blocks=[Block.from_dict(b) for b in d.get("blocks", [])],
            children=[Section.from_dict(c) for c in d.get("children", [])],
        )

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()


@dataclass
class Chunk:
    """A retrievable unit. Everything Stage 3 indexes is one of these.

    The metadata is not decoration: `doc_id`, `pages` and `heading_path` are what turn a
    retrieved vector back into a citation the assignment asks for (evidence + document
    identifier + page reference).
    """

    chunk_id: str
    packet_id: str
    doc_id: str
    doc_type: str
    text: str
    pages: list[int]
    heading_path: list[str] = field(default_factory=list)
    block_types: list[str] = field(default_factory=list)
    n_chars: int = 0
    n_tokens: int = 0
    order: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)

    def context_header(self) -> str:
        """Heading path prepended to the chunk body when embedding.

        A chunk that reads 'Total due EUR 1452.00' is meaningless on its own; the same
        chunk prefixed with 'Invoice 2024-0781 > Payment terms' is retrievable. This
        costs a handful of tokens and consistently buys recall.
        """
        parts = [p for p in self.heading_path if p]
        return " > ".join(parts)


@dataclass
class StructuredDocument:
    doc_id: str
    packet_id: str
    doc_type: str
    topic: str
    title: str
    start_page: int
    end_page: int
    sections: list[Section] = field(default_factory=list)
    blocks: list[Block] = field(default_factory=list)       # flat, reading order
    chunks: list[Chunk] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "packet_id": self.packet_id,
            "doc_type": self.doc_type,
            "topic": self.topic,
            "title": self.title,
            "start_page": self.start_page,
            "end_page": self.end_page,
            "metadata": self.metadata,
            "sections": [s.to_dict() for s in self.sections],
            "blocks": [b.to_dict() for b in self.blocks],
            "chunks": [c.to_dict() for c in self.chunks],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "StructuredDocument":
        return cls(
            doc_id=d["doc_id"],
            packet_id=d["packet_id"],
            doc_type=d.get("doc_type", "Unknown"),
            topic=d.get("topic", "Unknown"),
            title=d.get("title", ""),
            start_page=d.get("start_page", 0),
            end_page=d.get("end_page", 0),
            sections=[Section.from_dict(s) for s in d.get("sections", [])],
            blocks=[Block.from_dict(b) for b in d.get("blocks", [])],
            chunks=[Chunk.from_dict(c) for c in d.get("chunks", [])],
            metadata=d.get("metadata", {}),
        )


# --------------------------------------------------------------------------------
# Stage 3 -- evidence
# --------------------------------------------------------------------------------

@dataclass
class Evidence:
    """One retrieved piece of supporting evidence. The system's actual output.

    `score` is the fused ranking score; `components` keeps the per-retriever scores so a
    result can be explained ("this ranked first on lexical overlap, not semantics"),
    which is what makes the failure analysis in the benchmark report possible at all.
    """

    rank: int
    score: float
    text: str                       # the evidence span itself
    chunk_id: str
    doc_id: str
    doc_type: str
    packet_id: str
    pages: list[int]
    heading_path: list[str] = field(default_factory=list)
    components: dict = field(default_factory=dict)

    @property
    def page_reference(self) -> str:
        if not self.pages:
            return "n/a"
        if len(self.pages) == 1 or self.pages[0] == self.pages[-1]:
            return f"p.{self.pages[0]}"
        return f"pp.{self.pages[0]}-{self.pages[-1]}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["page_reference"] = self.page_reference
        return d


@dataclass
class RetrievalResult:
    query: str
    evidence: list[Evidence] = field(default_factory=list)
    latency_ms: float = 0.0
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "n_results": len(self.evidence),
            "latency_ms": round(self.latency_ms, 2),
            "evidence": [e.to_dict() for e in self.evidence],
            "meta": self.meta,
        }


def json_default(o: Any):
    """Fallback encoder for numpy scalars that sneak into metadata dicts."""
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")
