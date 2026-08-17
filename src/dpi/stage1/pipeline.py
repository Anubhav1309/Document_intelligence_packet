"""Stage 1 end to end: `Packet` -> `Stage1Result`.

    ingested packet
        -> page views          (adapter: PageRecord -> the fields features need)
        -> embeddings          (one pass, batched, shared with Stages 2/3)
        -> transition features
        -> boundary probability (GBM or rule cascade) + geometry prior
        -> semi-Markov decode  (segmentation, not per-page thresholding)
        -> zero-shot type + topic per document
        -> DocumentSpan[]

The single most consequential line in this file is that decoding happens over the *whole
packet* rather than per page. Everything else is feature engineering.
"""

from __future__ import annotations

import time

import numpy as np

from ..contracts import DocumentSpan, Packet, Stage1Result
from ..embed import TextEncoder, get_encoder
from .classify import TypeClassifier, document_text
from .decode import DecoderConfig, to_segments
from .features import PageView
from .model import (
    DEFAULT_MODEL_DIR,
    BoundaryScorer,
    GeometryPrior,
    load_geometry_prior,
    load_scorer,
    score_pages,
)


def doc_label(n: int) -> str:
    """A, B, ... Z, AA, AB, ... -- the brief's own naming for documents in a packet."""
    s = ""
    n += 1
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(ord("A") + r) + s
    return s


class Stage1Pipeline:
    """Holds the loaded model, encoder and classifier so a service pays for them once."""

    def __init__(self, model_dir=DEFAULT_MODEL_DIR, encoder: TextEncoder | None = None,
                 scorer: BoundaryScorer | None = None,
                 geometry: GeometryPrior | None = None,
                 decoder: DecoderConfig | None = None,
                 classifier: TypeClassifier | None = None,
                 use_geometry: bool = True, use_decoder: bool = True):
        self.encoder = encoder or get_encoder()
        self.scorer = scorer or load_scorer(model_dir)
        self.geometry = (geometry if geometry is not None
                         else (load_geometry_prior(model_dir) if use_geometry else None))
        self.decoder = decoder or DecoderConfig.load(model_dir)
        self.classifier = classifier or TypeClassifier(self.encoder)
        self.use_decoder = use_decoder

    # -- the pipeline ---------------------------------------------------------------
    def run(self, packet: Packet, classify: bool = True) -> Stage1Result:
        t0 = time.perf_counter()
        views = [PageView.from_page_record(p, packet.packet_id) for p in packet.pages]
        if not views:
            return Stage1Result(packet_id=packet.packet_id, n_pages=0,
                                meta={"note": "empty packet"})

        t_emb = time.perf_counter()
        emb = self.encoder.encode([v.text for v in views], kind="passage")
        emb_ms = (time.perf_counter() - t_emb) * 1000

        t_score = time.perf_counter()
        proba, rows = score_pages(views, emb, self.scorer, self.geometry)
        score_ms = (time.perf_counter() - t_score) * 1000

        t_dec = time.perf_counter()
        if self.use_decoder:
            pred = self.decoder.decode(proba)
        else:
            from .decode import threshold_segment
            thr = getattr(self.scorer, "threshold", 0.5)
            pred = threshold_segment(proba, thr)
        decode_ms = (time.perf_counter() - t_dec) * 1000

        segments = to_segments(pred)
        page_texts = [p.text or "" for p in packet.pages]

        docs: list[DocumentSpan] = []
        bodies = [document_text(page_texts[s:e + 1]) for s, e in segments]
        t_cls = time.perf_counter()
        types = self.classifier.classify(bodies) if classify else [{} for _ in bodies]
        cls_ms = (time.perf_counter() - t_cls) * 1000

        for k, ((s, e), tinfo) in enumerate(zip(segments, types)):
            # A span's confidence is the WEAKER of the two decisions that define it: that
            # it starts here and that it ends here. Averaging would let a very confident
            # start hide a coin-flip end, and the end is what determines whether the next
            # document is also wrong.
            #
            # "This document ends at page e" is the same proposition as "page e+1 starts a
            # new document", so the end confidence IS proba[e+1] -- not its complement. A
            # span that runs to the last page of the packet ends there by definition.
            start_conf = float(proba[s])
            end_conf = 1.0 if e + 1 >= len(pred) else float(proba[e + 1])
            docs.append(DocumentSpan(
                doc_id=f"{packet.packet_id}::doc{k + 1:02d}",
                label=f"Document {doc_label(k)}",
                start_page=packet.pages[s].page_no,
                end_page=packet.pages[e].page_no,
                doc_type=tinfo.get("type", "Unknown"),
                topic=tinfo.get("topic", "Unknown"),
                boundary_confidence=round(min(start_conf, end_conf), 4),
                type_confidence=round(tinfo.get("type_confidence", 0.0), 4),
                topic_confidence=round(tinfo.get("topic_confidence", 0.0), 4),
                type_margin=round(tinfo.get("type_margin", 0.0), 4),
                evidence=_span_evidence(rows[s]),
            ))

        total_ms = (time.perf_counter() - t0) * 1000
        return Stage1Result(
            packet_id=packet.packet_id,
            n_pages=len(views),
            documents=docs,
            page_boundary_proba=[float(x) for x in proba],
            meta={
                "scorer": self.scorer.name,
                "encoder": self.encoder.name,
                "geometry_prior": self.geometry.to_dict() if self.geometry else None,
                "decoder": ("semi-markov" if self.use_decoder else "threshold"),
                "decoder_config": self.decoder.to_dict() if self.use_decoder else None,
                "timing_ms": {
                    "total": round(total_ms, 1),
                    "embed": round(emb_ms, 1),
                    "features_and_score": round(score_ms, 1),
                    "decode": round(decode_ms, 1),
                    "classify": round(cls_ms, 1),
                    "per_page": round(total_ms / len(views), 2),
                },
            },
        )


def _span_evidence(row: dict) -> dict:
    """Which signals argued for this document's opening boundary.

    Kept per document rather than per page because this is what an operator reviewing a
    low-confidence split actually needs: not the feature vector, but which of a handful of
    named cues fired.
    """
    keys = ("pg_is_one", "pg_continues", "opener", "ref_line", "salutation",
            "prev_closing", "emb_sim_prev", "jacc_prev", "d_size_ratio", "d_top_margin")
    out = {}
    for k in keys:
        v = row.get(k)
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if np.isnan(fv):
            continue
        if k in ("emb_sim_prev", "jacc_prev", "d_size_ratio", "d_top_margin"):
            out[k] = round(fv, 4)
        elif fv != 0.0:
            out[k] = True
    return out


def run_stage1(packet: Packet, **kw) -> Stage1Result:
    """One-shot convenience wrapper. Prefer `Stage1Pipeline` for repeated calls -- it
    keeps the encoder loaded instead of paying ~20 s of model load per packet."""
    return Stage1Pipeline(**kw).run(packet)


def format_stage1(result: Stage1Result) -> str:
    """The human-readable form of the output the brief specifies."""
    lines = [f"Packet: {result.packet_id}   ({result.n_pages} pages, "
             f"{len(result.documents)} documents)", ""]
    for d in result.documents:
        pages = (f"{d.start_page}" if d.n_pages == 1
                 else f"{d.start_page}-{d.end_page}")
        lines += [
            f"{d.label}",
            f"  Pages      : {pages}  ({d.n_pages}pp)",
            f"  Type       : {d.doc_type:<14} (confidence {d.type_confidence:.2f}, "
            f"margin {d.type_margin:.2f}z)",
            f"  Topic      : {d.topic:<14} (confidence {d.topic_confidence:.2f})",
            f"  Boundary   : {d.boundary_confidence:.2f}",
            "",
        ]
    return "\n".join(lines)
