"""Ranking, fusion, and evidence-span selection.

### Fusion: normalised score blending, with RRF as the measured alternative

Reciprocal Rank Fusion is the usual choice and needs no calibration -- but it discards
magnitude entirely. `rrf` cannot distinguish "BM25's top hit contains the exact IBAN" from
"BM25's top hit shares one common word", because both are rank 1. On identifier queries that
difference is the whole answer.

So the default fuses *normalised scores*: each retriever's scores are min-max scaled over the
candidate set, then combined as `w * dense + (1 - w) * lexical`. Both fusers are implemented
and both are benchmarked; the weight is set on a development query set, never on the reported
one.

### Scoring: what the returned number means

The fused score is a *ranking* score in [0, 1], not a probability. It is reported as such.
Two derived numbers are also returned because they answer questions the fused score cannot:

* `components` -- the per-retriever scores, so a result can be explained.
* `abs_dense` -- the raw cosine similarity between query and chunk. Unlike the fused score
  this is comparable *across queries*, which is what makes an "I found nothing relevant"
  threshold possible at all. Min-max normalisation guarantees the top hit scores 1.0 even
  when it is garbage, so a threshold on the fused score cannot detect an unanswerable query.

### Evidence spans

The brief asks for *evidence*, not for whole chunks. Returning a 220-token chunk when the
answer is one sentence makes the caller do the work. After ranking, the best-matching
sentence window inside the chunk is selected and returned as the evidence text, with the full
chunk still available. Selection is by lexical overlap plus dense similarity over sentences --
cheap, because it runs on at most `top_k` chunks rather than the whole index.
"""

from __future__ import annotations

import re
import time

import numpy as np

from ..contracts import Chunk, Evidence, RetrievalResult
from .index import ChunkIndex, tokenize

DEFAULT_TOP_K = 5
DEFAULT_DENSE_WEIGHT = 0.6      # set on the development query set; see stage3 benchmark
CANDIDATE_POOL = 50             # rank this many before span selection and re-ordering

# Below this raw cosine, the best chunk is not about the query at all. Measured as the
# separation point between answerable and deliberately-unanswerable queries on the development
# set, and reported with its false-positive/false-negative rates rather than presented as exact.
#
# The threshold is a property of a SPECIFIC ENCODER, not of the system. e5 puts unrelated
# passage/query pairs at ~0.75-0.80 and related ones at ~0.85+; the hashing fallback produces
# cosines an order of magnitude smaller, where 0.78 flags every query as unanswerable. So the
# threshold is keyed by encoder and a threshold is only applied when one has been calibrated for
# the encoder actually loaded -- otherwise `likely_no_answer` is reported as None (unknown),
# which is honest, rather than as False, which would be a claim.
NO_ANSWER_COSINE_BY_ENCODER = {
    "intfloat/multilingual-e5-small": 0.78,
}
NO_ANSWER_COSINE = 0.78         # kept for callers that pass one explicitly


def no_answer_threshold_for(encoder_name: str) -> float | None:
    return NO_ANSWER_COSINE_BY_ENCODER.get(encoder_name)

SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")


def _minmax(x: np.ndarray) -> np.ndarray:
    if not len(x):
        return x
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-9:
        # A constant vector carries no ranking information. Returning zeros says that;
        # returning ones would let a retriever that matched nothing dominate the fusion.
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def fuse_scores(lexical: np.ndarray, dense: np.ndarray, dense_weight: float,
                method: str = "norm", candidates: np.ndarray | None = None):
    """Combine the two retrievers' scores. Returns fused scores over the same index."""
    if method == "norm":
        # Normalisation is computed over the CANDIDATE set, not the whole index. Scaling over
        # the full index makes every score tiny and identical once the corpus is large, since
        # the max is set by one unrelated outlier chunk.
        if candidates is not None:
            lex_n = np.zeros_like(lexical, dtype=np.float32)
            den_n = np.zeros_like(dense, dtype=np.float32)
            lex_n[candidates] = _minmax(lexical[candidates])
            den_n[candidates] = _minmax(dense[candidates])
        else:
            lex_n, den_n = _minmax(lexical), _minmax(dense)
        return dense_weight * den_n + (1.0 - dense_weight) * lex_n

    if method == "rrf":
        # Reciprocal Rank Fusion. k=60 is the value from the original paper and is standard.
        k = 60.0
        out = np.zeros(len(lexical), dtype=np.float32)
        for scores, w in ((lexical, 1.0 - dense_weight), (dense, dense_weight)):
            order = np.argsort(-scores)
            ranks = np.empty(len(scores), dtype=np.float32)
            ranks[order] = np.arange(1, len(scores) + 1)
            out += w / (k + ranks)
        return out

    if method == "dense":
        return dense.astype(np.float32)
    if method == "lexical":
        return lexical.astype(np.float32)
    raise ValueError(f"unknown fusion method {method!r}")


def _units(text: str, is_table: bool) -> list[str]:
    """Split a chunk into the smallest units worth returning as evidence.

    Tables are split by **row**, not by sentence. A table has no sentence punctuation, so a
    sentence splitter returns the whole grid as one unit -- and then span selection cannot
    narrow a 12-row invoice table down to the row that answers the query. Rows are the natural
    unit, and the header row is prepended to the chosen window separately (see
    `select_spans`), because a row without its column names is unreadable.
    """
    if is_table:
        rows = [r.strip() for r in (text or "").split("\n") if r.strip()]
        return rows or ([text.strip()] if text.strip() else [])
    parts = [s.strip() for s in SENTENCE.split(text or "") if s.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def _stem_key(t: str, n: int = 4) -> str:
    """A crude morphological key: the first `n` characters of a token.

    Not a real stemmer, and deliberately not one. Span selection scores candidate windows by
    overlap with the query, and exact token matching fails on the commonest case in business
    documents: a question asks when a passport "expires" and the document says "Date of expiry".
    Exact matching scores that window at zero and the machine-readable MRZ line wins instead --
    an observed, plausible-looking wrong answer.

    A 4-character prefix catches expire/expiry, pay/payment/payable, invoice/invoicing without a
    stemming dependency and without language assumptions. It also over-matches (`date`/`dated`,
    but also `part`/`party`), which is why prefix agreement is weighted at HALF an exact match
    rather than counted as one.
    """
    return t[:n] if len(t) > n else t


def _local_specificity(units: list[str], q_terms: set[str]) -> dict[str, float]:
    """How discriminative each query term is *within this chunk*.

    Corpus IDF says how rare a term is across chunks. It does not say whether the term can tell
    one part of a chunk from another -- and that is the question span selection is asking. In a
    passport, "passport" appears in the title and in several field labels: it is evidence that
    this chunk is relevant and no evidence at all about which row answers the query. "expiry"
    appears in exactly one row.

    So a term appearing in most units of the chunk is down-weighted here, on top of its corpus
    IDF. Multiplying the two gives "rare in the corpus AND localised in this chunk", which is
    what a good evidence span is anchored on.
    """
    n = max(len(units), 1)
    unit_tokens = [set(tokenize(u)) for u in units]
    out = {}
    for t in q_terms:
        df = sum(1 for toks in unit_tokens if t in toks)
        # 1.0 when the term is in one unit; -> 0 when it is in all of them.
        out[t] = 1.0 if df == 0 else max(0.05, 1.0 - (df - 1) / n)
    return out


def _overlap_score(windows: list[str], q_terms: set[str], q_stems: set[str],
                   idf: dict[str, float] | None = None,
                   local: dict[str, float] | None = None) -> np.ndarray:
    """Score candidate windows by IDF-weighted query-term overlap.

    Unweighted overlap has a specific failure that is easy to reproduce: ask "when does the
    passport expire" of a passport, and every field label on the page contains the word
    "passport" while only one row contains "expiry". Counting terms equally makes
    `Passport No. | NZ2430477` outscore `Date of expiry | 12 JUN 2029`, and the system returns a
    confident, wrong span.

    The fix is the same one BM25 already uses for chunk ranking: weight each matched term by its
    inverse document frequency, so a term that appears in most chunks of the corpus contributes
    little and a rare, discriminative term dominates. The IDF table is taken straight from the
    index's BM25 -- no extra statistics, no extra pass. Terms absent from the corpus get the
    maximum observed IDF, since a query term the corpus has never seen is maximally specific.
    """
    denom_terms = q_terms or {""}
    if idf:
        default = max(idf.values())
        weights = {t: idf.get(t, default) for t in denom_terms}
    else:
        weights = {t: 1.0 for t in denom_terms}
    if local:
        weights = {t: w * local.get(t, 1.0) for t, w in weights.items()}
    total = sum(weights.values()) or 1.0
    stem_weight = {}
    for t, w in weights.items():
        k = _stem_key(t)
        stem_weight[k] = max(stem_weight.get(k, 0.0), w)

    out = np.zeros(len(windows), dtype=np.float32)
    for i, w in enumerate(windows):
        toks = tokenize(w)
        tok_set = set(toks)
        stem_set = {_stem_key(t) for t in toks}
        score = 0.0
        for t, wt in weights.items():
            if t in tok_set:
                score += wt
            elif _stem_key(t) in stem_set:
                # A prefix match is weaker evidence than an exact one -- `part`/`party` collide
                # as readily as `expire`/`expiry` -- so it counts for half.
                score += 0.5 * wt
        out[i] = score / total
    return out


def _windows(units: list[str], max_units: int) -> list[str]:
    """Contiguous windows of 1..max_units units.

    A *window* rather than a single unit, because the sentence containing the query terms is
    often the one before the sentence containing the answer ("What are the payment terms?" ->
    the terms are stated in the following sentence).
    """
    out = []
    for n in range(1, min(max_units, len(units)) + 1):
        for i in range(len(units) - n + 1):
            out.append(" ".join(units[i:i + n]))
    return out


def select_spans(chunks: list[Chunk], query: str, encoder=None,
                 query_vec: np.ndarray | None = None, max_units: int = 3,
                 max_windows_per_chunk: int = 40,
                 mode: str = "lexical",
                 idf: dict[str, float] | None = None) -> list[tuple[str, float]]:
    """Best evidence span for each of several chunks.

    `mode` is a deliberate accuracy/latency knob, measured in the Stage 3 benchmark:

    * ``lexical`` (default) -- score windows by query-term overlap only. No encoder calls, so
      it is effectively free, and the chunk has *already* been judged relevant by the full
      hybrid retriever -- span selection only has to find where inside it the answer sits,
      which term overlap does well.
    * ``hybrid`` -- additionally score windows by cosine similarity to the query. Better on
      queries whose wording shares no terms with the answer, at the cost of one batched
      encoder pass.
    * ``none`` -- return the whole chunk.

    Measured on this hardware the encoder runs at ~65 texts/s, so scoring ~48 windows costs
    ~700 ms against a ~70 ms budget for the rest of the query. That is why ``lexical`` is the
    default rather than ``hybrid``: it is 20x faster for a small measured loss.

    When dense scoring *is* requested, encoding is a single batched call over every window of
    every chunk. An earlier version encoded window-by-window, which meant ~100 separate
    forward passes and 2-3 s per query.
    """
    if mode not in ("lexical", "hybrid", "none"):
        raise ValueError(f"unknown span mode {mode!r}")
    if mode == "none":
        return [(c.text.strip(), 1.0) for c in chunks]

    q_terms = set(tokenize(query))
    q_stems = {_stem_key(t) for t in q_terms}
    per_chunk: list[list[str]] = []
    per_local: list[dict[str, float]] = []
    for c in chunks:
        is_table = "table" in c.block_types
        units = _units(c.text, is_table)
        if len(units) <= 1:
            per_chunk.append([c.text.strip()] if c.text.strip() else [""])
            per_local.append({})
            continue
        per_local.append(_local_specificity(units, q_terms))
        wins = _windows(units, max_units)
        if mode == "hybrid":
            # Prune before encoding: keep windows that share a term with the query, plus the
            # shortest few as a floor for queries whose wording overlaps nothing. Encoding
            # every window is what made this stage the latency bottleneck.
            hit = [w for w in wins
                   if q_stems & {_stem_key(t) for t in tokenize(w)}]
            wins = (hit or wins)[:max_windows_per_chunk // 3] + wins[:4]
            seen, uniq = set(), []
            for w in wins:
                if w not in seen:
                    seen.add(w)
                    uniq.append(w)
            wins = uniq
        # Cap the candidate set. A 40-row table yields ~120 windows and the marginal value of
        # the 100th is nil -- windows are generated shortest-first, so truncating drops the
        # longest ones, which span selection would not have chosen anyway.
        per_chunk.append(wins[:max_windows_per_chunk])

    flat: list[str] = [w for wins in per_chunk for w in wins]
    dense_flat = None
    if mode == "hybrid" and encoder is not None and query_vec is not None and flat:
        vecs = encoder.encode(flat, kind="passage")
        dense_flat = vecs @ query_vec

    out: list[tuple[str, float]] = []
    pos = 0
    for c, wins, local in zip(chunks, per_chunk, per_local):
        n = len(wins)
        if n == 0:
            out.append((c.text.strip(), 0.0))
            continue
        lex = _overlap_score(wins, q_terms, q_stems, idf, local)
        score = lex
        if dense_flat is not None:
            score = 0.5 * lex + 0.5 * _minmax(dense_flat[pos:pos + n])
        pos += n

        best = int(np.argmax(score))
        best_score = float(score[best])

        if best_score <= 1e-6:
            # NOTHING in the chunk matched the query. The chunk was ranked here by the dense
            # retriever, so narrowing it would be picking a fragment at random -- and the
            # "prefer the shortest near-tie" rule below makes that concrete: with every score at
            # zero, every window is a 0.98 near-tie and the globally shortest one wins, which
            # returned evidence like "Skills" for "where did the candidate study". No evidence
            # for a narrower span means do not narrow.
            out.append((c.text.strip(), 0.0))
            continue

        # Prefer the shortest window among near-ties: the point of span selection is precision,
        # so a 1-sentence window scoring 0.98 of a 3-sentence window's score is the better
        # answer. Guarded on a non-zero best score for the reason above.
        for k, w in enumerate(wins):
            if score[k] >= 0.98 * best_score and len(w) < len(wins[best]):
                best = k

        span = wins[best]
        if "table" in c.block_types:
            header = (c.text or "").split("\n")[0].strip()
            if header and header not in span:
                # Restore the column names. "13,840.86" alone is not evidence; "Total due EUR
                # | 13,840.86" under "Description | Qty | Unit price | Amount" is.
                span = f"{header}\n{span}"
        out.append((span, float(score[best])))
    return out


class Retriever:
    def __init__(self, index: ChunkIndex, dense_weight: float = DEFAULT_DENSE_WEIGHT,
                 fusion: str = "norm", span_mode: str = "lexical",
                 no_answer_cosine: float | None = "auto"):
        self.index = index
        self.dense_weight = dense_weight
        self.fusion = fusion
        self.span_mode = span_mode
        # "auto" resolves the threshold from the loaded encoder; None disables the claim.
        self.no_answer_cosine = (no_answer_threshold_for(index.encoder.name)
                                 if no_answer_cosine == "auto" else no_answer_cosine)

    def search(self, query: str, top_k: int = DEFAULT_TOP_K,
               doc_type: str | None = None, packet_id: str | None = None,
               min_score: float = 0.0) -> RetrievalResult:
        t0 = time.perf_counter()
        chunks = self.index.chunks
        if not chunks:
            return RetrievalResult(query=query, evidence=[],
                                   latency_ms=(time.perf_counter() - t0) * 1000,
                                   meta={"note": "empty index"})

        lexical = self.index.search_lexical(query)
        dense = self.index.search_dense(query)

        # Metadata filters are applied as a mask BEFORE fusion, so normalisation is computed
        # over the surviving candidates. Filtering after ranking would leave the scores scaled
        # against documents the caller excluded.
        allowed = np.ones(len(chunks), dtype=bool)
        if doc_type:
            allowed &= np.array([c.doc_type == doc_type for c in chunks])
        if packet_id:
            allowed &= np.array([c.packet_id == packet_id for c in chunks])
        if not allowed.any():
            return RetrievalResult(query=query, evidence=[],
                                   latency_ms=(time.perf_counter() - t0) * 1000,
                                   meta={"note": "no chunk matched the filters"})

        pool = min(CANDIDATE_POOL, int(allowed.sum()))
        prelim = np.where(allowed, np.maximum(_minmax(lexical), _minmax(dense)), -np.inf)
        candidates = np.argpartition(-prelim, pool - 1)[:pool] if pool > 1 \
            else np.array([int(np.argmax(prelim))])

        fused = fuse_scores(lexical, dense, self.dense_weight, self.fusion, candidates)
        fused = np.where(allowed, fused, -np.inf)
        order = candidates[np.argsort(-fused[candidates])][:top_k]

        kept = [int(i) for i in order if fused[int(i)] >= min_score]
        top_chunks = [chunks[i] for i in kept]

        if top_chunks:
            # The query vector was already computed inside `search_dense`; recomputing it is
            # only needed for the hybrid span mode, so it is not paid for by default.
            q_vec = (self.index.encoder.encode([query], kind="query")[0]
                     if self.span_mode == "hybrid" else None)
            spans = select_spans(top_chunks, query, self.index.encoder, query_vec=q_vec,
                                 mode=self.span_mode,
                                 idf=self.index.bm25.idf if self.index.bm25 else None)
        else:
            spans = []

        evidence: list[Evidence] = []
        for rank, (i, (span, span_score)) in enumerate(zip(kept, spans), start=1):
            c: Chunk = chunks[i]
            full = self.index.chunk_text(c)
            evidence.append(Evidence(
                rank=rank,
                score=round(float(fused[i]), 4),
                text=span,
                chunk_id=c.chunk_id, doc_id=c.doc_id, doc_type=c.doc_type,
                packet_id=c.packet_id, pages=list(c.pages),
                heading_path=list(c.heading_path),
                components={
                    "lexical_bm25": round(float(lexical[i]), 4),
                    "dense_cosine": round(float(dense[i]), 4),
                    "span_score": round(span_score, 4),
                    "chunk_text": full if len(full) <= 2000 else full[:2000] + "...",
                },
            ))

        top_cos = float(dense[order[0]]) if len(order) else 0.0
        return RetrievalResult(
            query=query, evidence=evidence,
            latency_ms=(time.perf_counter() - t0) * 1000,
            meta={
                "fusion": self.fusion,
                "dense_weight": self.dense_weight,
                "span_mode": self.span_mode,
                "candidates_ranked": int(pool),
                "n_chunks": len(chunks),
                # An absolute, cross-query-comparable signal. The fused score cannot serve
                # this purpose: min-max normalisation forces the top hit to 1.0 whether or
                # not it is relevant.
                "top_dense_cosine": round(top_cos, 4),
                # None, not False, when no threshold has been calibrated for this encoder:
                # "unknown" is the honest answer and False would be a claim.
                "likely_no_answer": (None if self.no_answer_cosine is None
                                     else bool(top_cos < self.no_answer_cosine)),
                "no_answer_cosine": self.no_answer_cosine,
            },
        )

    def search_many(self, queries: list[str], top_k: int = DEFAULT_TOP_K) -> list[RetrievalResult]:
        return [self.search(q, top_k=top_k) for q in queries]


def format_result(result: RetrievalResult, max_chars: int = 320) -> str:
    """The human-readable form of Stage 3's output."""
    lines = [f'Query: "{result.query}"',
             f"({len(result.evidence)} results in {result.latency_ms:.1f} ms"
             f"{', likely no answer in corpus' if result.meta.get('likely_no_answer') else ''})",
             ""]
    if not result.evidence:
        lines.append("  no evidence found")
    for e in result.evidence:
        text = e.text if len(e.text) <= max_chars else e.text[:max_chars] + "..."
        # Headings are deliberately kept inside the chunk text (they are the strongest lexical
        # anchor for the passage that follows), so a selected span often already opens with the
        # heading the path would print. Showing both reads as a duplication bug.
        path = " > ".join(e.heading_path)
        if path and text.lstrip().startswith(e.heading_path[0]):
            path = " > ".join(e.heading_path[1:])
        indented = text.replace("\n", "\n      ")
        lines.append(f"  [{e.rank}] score {e.score:.3f}   {e.doc_id}  {e.page_reference}"
                     f"   ({e.doc_type})")
        if path:
            lines.append(f"      {path}")
        lines += [
            f"      {indented}",
            f"      lexical {e.components['lexical_bm25']:.2f} | "
            f"dense {e.components['dense_cosine']:.3f}",
            "",
        ]
    return "\n".join(x for x in lines if x is not None)
