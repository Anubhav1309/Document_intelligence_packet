"""The retrieval index: a hybrid of BM25 and dense vectors.

### Architecture and why it is hybrid

Two retrievers over the same chunks, fused at ranking time.

**BM25 (lexical).** Implemented here rather than pulled in as a dependency -- it is fifty
lines, and owning it means the tokeniser is the same one used everywhere else in the codebase
and the term statistics are inspectable when a result needs explaining.

**Dense (semantic), `multilingual-e5-small`.** The same encoder Stage 1 already loaded, so the
marginal cost of the semantic half is one forward pass per chunk at index time.

They fail in *opposite* directions, which is the entire argument for running both:

| query                                     | BM25              | dense             |
|-------------------------------------------|-------------------|-------------------|
| "IBAN NL13BANK6969183373"                 | exact hit         | poor -- an identifier has no semantics |
| "how much do I owe"                       | misses -- no term overlap | good      |
| "passport number NX9852152"               | exact hit         | poor              |
| "what happens if I pay late"              | weak              | good              |

Business-document queries are a mix of both kinds: identifiers, amounts and reference numbers
on one side, intent-shaped questions on the other. A dense-only system fails the first column
badly, and identifiers are exactly what people search documents for. The benchmark reports
all three configurations (lexical only, dense only, hybrid) so the fusion is priced rather
than assumed.

### Why a flat numpy index and no vector database

A packet is 1-5,000 pages, i.e. 10-20,000 chunks at most. An exact `(n, 384) @ (384,)` matmul
over 20,000 chunks takes ~2 ms, is exact, and adds no dependency, no server, no index build
step and no approximate-recall caveat. FAISS/HNSW/Qdrant start winning around 10^6 vectors --
two orders of magnitude above this workload. Adopting one here would cost operational
complexity and *lose* recall to approximation, for a latency budget that is already met. The
`search_dense` interface is deliberately narrow, so swapping in an ANN backend if the corpus
grows is a contained change.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

from ..contracts import Chunk
from ..embed import TextEncoder, get_encoder

TOKEN = re.compile(r"[a-z0-9à-ÿ]+", re.I)

# Very common words carry no discriminative weight and inflate BM25 scores for long chunks.
# Deliberately short and multilingual rather than a full stop-word list: aggressive stopping
# hurts phrase-like queries ("total due"), and BM25's IDF term already down-weights common
# words. This list only removes words whose IDF is near zero in every corpus.
STOP = frozenset("""
the a an and or of to in on at for is are was were be been by with as from that this these
those it its not no if then than so such which who whom whose what when where how
de het een en of van te in op aan voor is zijn was waren worden door met als dat deze die
der die das und oder von zu im am für ist sind war waren mit als
""".split())


def tokenize(text: str, keep_stop: bool = False) -> list[str]:
    toks = [t.lower() for t in TOKEN.findall(text or "")]
    return toks if keep_stop else [t for t in toks if t not in STOP]


class BM25:
    """Okapi BM25 over a fixed chunk collection.

    k1=1.2 / b=0.75 are the standard defaults and are kept: this corpus has no property that
    argues for retuning them, and tuning them on the same synthetic queries used to report
    retrieval metrics would make those metrics self-congratulatory.
    """

    def __init__(self, docs: list[list[str]], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.lengths = np.array([len(d) for d in docs], dtype=np.float32)
        self.avg_len = float(self.lengths.mean()) if self.n else 0.0

        # Inverted index: term -> (doc ids, term frequencies). Posting lists rather than a
        # dense term-document matrix, because the matrix would be 99.9% zeros.
        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        tmp: dict[str, list[tuple[int, int]]] = {}
        for i, d in enumerate(docs):
            for term, tf in Counter(d).items():
                tmp.setdefault(term, []).append((i, tf))
        for term, pairs in tmp.items():
            ids = np.fromiter((p[0] for p in pairs), dtype=np.int32, count=len(pairs))
            tfs = np.fromiter((p[1] for p in pairs), dtype=np.float32, count=len(pairs))
            self.postings[term] = (ids, tfs)

        self.idf = {
            # The +1 inside the log keeps IDF non-negative. Classic BM25 IDF goes negative
            # for terms in more than half the collection, which lets a common term *reduce*
            # a document's score below a document that lacks it entirely -- nonsense on a
            # small collection where a term can easily appear in most chunks.
            term: math.log(1.0 + (self.n - len(ids) + 0.5) / (len(ids) + 0.5))
            for term, (ids, _) in self.postings.items()
        }

    def score(self, query_terms: list[str]) -> np.ndarray:
        scores = np.zeros(self.n, dtype=np.float32)
        if not self.n:
            return scores
        norm = self.k1 * (1 - self.b + self.b * self.lengths / max(self.avg_len, 1e-9))
        for term in query_terms:
            post = self.postings.get(term)
            if post is None:
                continue
            ids, tfs = post
            scores[ids] += self.idf[term] * (tfs * (self.k1 + 1)) / (tfs + norm[ids])
        return scores


class ChunkIndex:
    """Everything needed to answer a query over one or many packets."""

    def __init__(self, chunks: list[Chunk], encoder: TextEncoder | None = None,
                 embeddings: np.ndarray | None = None, build: bool = True):
        self.chunks = chunks
        self.encoder = encoder or get_encoder()
        self.stats: dict = {}

        if not build:
            self.bm25 = None
            self.embeddings = embeddings
            return

        t0 = time.perf_counter()
        # Both retrievers index the *contextualised* text: heading path + body. A chunk
        # reading "Total due EUR 13,840.86" is unretrievable on its own; the same chunk under
        # "INVOICE > Line items" is. This costs a handful of tokens per chunk and is the
        # single cheapest recall improvement in the system.
        texts = [self.chunk_text(c) for c in chunks]
        self.bm25 = BM25([tokenize(t) for t in texts])
        t_lex = time.perf_counter()

        if embeddings is not None:
            self.embeddings = np.asarray(embeddings, dtype=np.float32)
            if len(self.embeddings) != len(chunks):
                raise ValueError("supplied embeddings do not align with chunks")
        else:
            self.embeddings = (self.encoder.encode(texts, kind="passage")
                               if chunks else np.zeros((0, self.encoder.dim), np.float32))
        t_dense = time.perf_counter()

        self.stats = {
            "n_chunks": len(chunks),
            "n_documents": len({c.doc_id for c in chunks}),
            "n_packets": len({c.packet_id for c in chunks}),
            "vocab_size": len(self.bm25.postings),
            "encoder": self.encoder.name,
            "dim": int(self.embeddings.shape[1]) if len(self.embeddings) else 0,
            "index_ms_lexical": round((t_lex - t0) * 1000, 1),
            "index_ms_dense": round((t_dense - t_lex) * 1000, 1),
            "index_ms_total": round((t_dense - t0) * 1000, 1),
            "embedding_bytes": int(self.embeddings.nbytes),
        }

    @staticmethod
    def chunk_text(c: Chunk) -> str:
        head = c.context_header()
        return f"{head}\n{c.text}" if head else c.text

    # -- retrieval primitives -------------------------------------------------------
    def search_lexical(self, query: str) -> np.ndarray:
        return self.bm25.score(tokenize(query)) if self.bm25 else np.zeros(len(self.chunks))

    def search_dense(self, query: str) -> np.ndarray:
        if not len(self.embeddings):
            return np.zeros(len(self.chunks), dtype=np.float32)
        q = self.encoder.encode([query], kind="query")[0]
        return self.embeddings @ q          # rows are L2-normalised, so this IS cosine

    # -- persistence ----------------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        """Save chunks + vectors. BM25 is rebuilt on load rather than serialised.

        Rebuilding costs milliseconds and removes a whole class of bug: a stored inverted
        index that silently disagrees with the stored chunks after a tokeniser change. The
        embeddings *are* stored, because recomputing them means reloading the encoder.
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "chunks.json").write_text(
            json.dumps([c.to_dict() for c in self.chunks], indent=1), encoding="utf-8")
        np.save(path / "embeddings.npy", self.embeddings)
        (path / "index_meta.json").write_text(json.dumps(self.stats, indent=2),
                                              encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path, encoder: TextEncoder | None = None) -> "ChunkIndex":
        path = Path(path)
        chunks = [Chunk.from_dict(d)
                  for d in json.loads((path / "chunks.json").read_text(encoding="utf-8"))]
        emb = np.load(path / "embeddings.npy")
        idx = cls(chunks, encoder=encoder, embeddings=emb, build=True)
        meta = path / "index_meta.json"
        if meta.exists():
            stored = json.loads(meta.read_text(encoding="utf-8"))
            if stored.get("encoder") and stored["encoder"] != idx.encoder.name:
                import warnings
                warnings.warn(
                    f"index was built with encoder {stored['encoder']!r} but "
                    f"{idx.encoder.name!r} is loaded; query and passage vectors are not "
                    "comparable and dense retrieval will be meaningless.",
                    RuntimeWarning, stacklevel=2)
        return idx


def build_index(documents, encoder: TextEncoder | None = None) -> ChunkIndex:
    """Index every chunk of every structured document handed in."""
    chunks = [c for d in documents for c in d.chunks]
    return ChunkIndex(chunks, encoder=encoder)
