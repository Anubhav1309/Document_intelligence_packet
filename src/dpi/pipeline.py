"""The end-to-end pipeline: inject a PDF, ask questions about it.

    inject(pdf)                              # stage 0 -> 1 -> 2 -> 3, all cached
        packet.json          ingestion: native text + OCR, layout, per-page records
        stage1.json          boundaries, page groups, type + confidence per document
        documents/json/*.json + markdown/*.md   structured representation
        index/               chunk embeddings + lexical index

    query("how much is owed on the invoice")  # stage 3 -> Evidence[]

`DocumentIntelligence` holds the loaded encoder and model, so a service pays the ~20 s model
load once rather than per request. Each stage writes its output to disk, which is what makes
the stages independently re-runnable: iterating on the Stage 2 rules does not require
re-OCRing the packet, and iterating on retrieval does not require re-structuring it.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .contracts import Packet, RetrievalResult, Stage1Result, StructuredDocument, json_default
from .embed import get_encoder
from .ingest import ingest_pdf, load_packet, save_packet
from .stage1 import Stage1Pipeline, format_stage1
from .stage2 import Stage2Pipeline, load_documents, save_documents, stage2_summary
from .stage3 import ChunkIndex, Retriever, build_index, format_result


class DocumentIntelligence:
    """One object holding the whole pipeline, models loaded once."""

    def __init__(self, workspace: str | Path = "artifacts/workspace",
                 model_dir: str | Path = "artifacts/stage1",
                 encoder_name: str | None = None, chunker: str = "structured",
                 dense_weight: float | None = None, use_geometry: bool = True,
                 use_decoder: bool = True,
                 stage3_config: str | Path = "artifacts/stage3/config.json"):
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.encoder = get_encoder(encoder_name) if encoder_name else get_encoder()
        self.stage1 = Stage1Pipeline(model_dir=model_dir, encoder=self.encoder,
                                     use_geometry=use_geometry, use_decoder=use_decoder)
        self.stage2 = Stage2Pipeline(chunker=chunker)
        # The retrieval knobs fitted on the development split by `bench_stage3.py --tune`. They
        # were previously written and never read, so inference silently used the hand-set
        # defaults -- fitting a threshold and then not loading it is worse than not fitting one,
        # because the report claims an operating point the system is not at.
        self.retrieval_config = self._load_stage3_config(stage3_config)
        if dense_weight is not None:
            self.retrieval_config["dense_weight"] = dense_weight
        self.dense_weight = self.retrieval_config.get("dense_weight")
        self._index: ChunkIndex | None = None
        self._retriever: Retriever | None = None
        self._documents: list[StructuredDocument] = []

    @staticmethod
    def _load_stage3_config(path: str | Path) -> dict:
        f = Path(path)
        if not f.exists():
            return {}
        try:
            cfg = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        # `_encoder` is carried through so `_make_retriever` can check that the fitted
        # no-answer threshold belongs to the encoder actually loaded.
        return {k: cfg[k] for k in ("dense_weight", "fusion", "span_mode",
                                    "no_answer_cosine", "_encoder") if k in cfg}

    def _make_retriever(self, index: ChunkIndex) -> Retriever:
        cfg = dict(self.retrieval_config)
        # A threshold fitted against one encoder's cosine scale is meaningless under another, so
        # it is dropped rather than misapplied when the encoder differs; `Retriever` then falls
        # back to its own per-encoder table, or to reporting "unknown".
        fitted_for = cfg.pop("_encoder", None)
        if fitted_for and fitted_for != self.encoder.name:
            cfg.pop("no_answer_cosine", None)
        return Retriever(index, **{k: v for k, v in cfg.items() if v is not None})

    # -- stage 0-2 -----------------------------------------------------------------
    def inject(self, pdf_path: str | Path, mode: str = "auto", dpi: int = 150,
               lang: str = "eng", max_pages: int | None = None,
               reuse_cached: bool = True, index: bool = True) -> dict:
        """Run ingestion, Stage 1 and Stage 2 for one PDF; optionally (re)build the index."""
        pdf_path = Path(pdf_path)
        t0 = time.perf_counter()

        packet_dir = self.workspace / pdf_path.stem
        packet_dir.mkdir(parents=True, exist_ok=True)
        packet_file = packet_dir / "packet.json"

        if reuse_cached and packet_file.exists():
            packet = load_packet(packet_file)
            ingest_ms = 0.0
            cached = True
        else:
            t = time.perf_counter()
            packet = ingest_pdf(pdf_path, dpi=dpi, lang=lang, mode=mode,
                                max_pages=max_pages)
            ingest_ms = (time.perf_counter() - t) * 1000
            save_packet(packet, packet_file)
            cached = False

        t = time.perf_counter()
        s1 = self.stage1.run(packet)
        s1_ms = (time.perf_counter() - t) * 1000
        (packet_dir / "stage1.json").write_text(
            json.dumps(s1.to_dict(), indent=2, default=json_default), encoding="utf-8")

        t = time.perf_counter()
        docs = self.stage2.run(packet, s1)
        s2_ms = (time.perf_counter() - t) * 1000
        save_documents(docs, packet_dir / "documents")
        (packet_dir / "stage2_summary.json").write_text(
            json.dumps(stage2_summary(docs, s2_ms), indent=2, default=json_default),
            encoding="utf-8")

        self._documents = [d for d in self._documents
                           if d.packet_id != packet.packet_id] + docs
        if index:
            self.build_index()

        return {
            "packet_id": packet.packet_id,
            "pdf": str(pdf_path),
            "n_pages": packet.n_pages,
            "ingest_cached": cached,
            "n_documents": len(docs),
            "n_chunks": sum(len(d.chunks) for d in docs),
            "documents": [
                {"label": d.metadata.get("label"), "doc_id": d.doc_id,
                 "pages": [d.start_page, d.end_page], "type": d.doc_type,
                 "topic": d.topic, "title": d.title[:80]}
                for d in docs
            ],
            "timing_ms": {
                "ingest": round(ingest_ms, 1), "stage1": round(s1_ms, 1),
                "stage2": round(s2_ms, 1),
                "total": round((time.perf_counter() - t0) * 1000, 1),
            },
            "output_dir": str(packet_dir),
            "stage1_report": format_stage1(s1),
        }

    def inject_many(self, pdf_paths, **kw) -> list[dict]:
        """Ingest several packets into one shared index.

        Indexing is deferred until the last packet: rebuilding after every file would be
        quadratic in embedding work for no benefit.
        """
        kw = {**kw, "index": False}
        out = [self.inject(p, **kw) for p in pdf_paths]
        self.build_index()
        return out

    # -- stage 3 -------------------------------------------------------------------
    def build_index(self) -> ChunkIndex:
        self._index = build_index(self._documents, encoder=self.encoder)
        self._retriever = self._make_retriever(self._index)
        self._index.save(self.workspace / "index")
        return self._index

    def load_workspace(self) -> int:
        """Reload every structured document already in the workspace, then index them.

        This is what makes the CLI usable across invocations: `query` in a fresh process finds
        the documents a previous `inject` wrote, without re-reading a single PDF.
        """
        docs: list[StructuredDocument] = []
        for packet_dir in sorted(self.workspace.iterdir()):
            if packet_dir.is_dir() and (packet_dir / "documents").exists():
                docs.extend(load_documents(packet_dir / "documents"))
        self._documents = docs

        idx_dir = self.workspace / "index"
        if docs:
            # The stored vectors are reused only if BOTH the chunk count and the encoder still
            # match. The chunk count catches documents that changed under the index -- stale
            # vectors would return confident results for text that no longer exists. The encoder
            # matters just as much and is easier to get wrong: vectors written by one encoder are
            # not comparable to queries embedded by another, so dense retrieval silently becomes
            # noise while still returning five ranked results. Rebuilding costs one embedding
            # pass; warning and continuing would leave the system quietly broken.
            n_chunks = sum(len(d.chunks) for d in docs)
            reusable = False
            try:
                stored = json.loads((idx_dir / "chunks.json").read_text(encoding="utf-8"))
                meta = json.loads((idx_dir / "index_meta.json").read_text(encoding="utf-8"))
                reusable = (len(stored) == n_chunks
                            and meta.get("encoder") == self.encoder.name)
            except (OSError, ValueError, json.JSONDecodeError):
                reusable = False

            if reusable:
                self._index = ChunkIndex.load(idx_dir, encoder=self.encoder)
                self._retriever = self._make_retriever(self._index)
            else:
                self.build_index()
        return len(docs)

    def query(self, question: str, top_k: int = 5, doc_type: str | None = None,
              packet_id: str | None = None) -> RetrievalResult:
        if self._retriever is None:
            if not self._documents:
                self.load_workspace()
            if self._retriever is None:
                raise RuntimeError(
                    "no index available -- inject at least one PDF first "
                    "(dpi inject <pdf>) or point --workspace at a populated directory")
        return self._retriever.search(question, top_k=top_k, doc_type=doc_type,
                                      packet_id=packet_id)

    # -- introspection --------------------------------------------------------------
    @property
    def documents(self) -> list[StructuredDocument]:
        return self._documents

    @property
    def index(self) -> ChunkIndex | None:
        return self._index

    def summary(self) -> dict:
        return {
            "workspace": str(self.workspace),
            "encoder": self.encoder.name,
            "boundary_scorer": self.stage1.scorer.name,
            "chunker": self.stage2.chunker_name,
            "n_documents": len(self._documents),
            "n_chunks": sum(len(d.chunks) for d in self._documents),
            "retrieval_config": self.retrieval_config or "defaults (nothing fitted yet)",
            "index": self._index.stats if self._index else None,
        }


def run_all(pdf_path: str | Path, question: str | None = None, **kw):
    """Convenience: inject one PDF and optionally ask one question."""
    di = DocumentIntelligence(**kw)
    info = di.inject(pdf_path)
    if question is None:
        return info, None
    return info, di.query(question)


__all__ = ["DocumentIntelligence", "run_all", "format_stage1", "format_result",
           "Packet", "Stage1Result", "StructuredDocument"]
