"""The text encoder. One model, shared by Stage 1 and Stage 3.

**Why `intfloat/multilingual-e5-small`.**

* 118M parameters / ~470 MB fp32, 384-dim output. Against an explicit resource-efficiency
  criterion, this is the smallest encoder that is still competitive on retrieval
  benchmarks; `e5-base` is 3x the size for a few points of nDCG.
* Multilingual. The development corpus (OpenPSS) is Dutch and the evaluation set is
  probably English. A monolingual English encoder would have scored better on the target
  and been unusable for development.
* Asymmetric by design: it expects `query:` on the search side and `passage:` on the
  document side. That is exactly the shape of both jobs here -- boundary detection
  compares passage to passage, retrieval compares query to passage, and zero-shot
  classification compares a `query:` label description to a `passage:` document.

**Why one encoder for three jobs.** Boundary features, type classification and retrieval
all need "is this text similar to that text". Loading one 118M-parameter model once and
using it three times costs one model in memory instead of three, and the type classifier
becomes essentially free -- one embedding per document plus a 384xN matrix multiply.

**Why a hashing fallback exists.** The pipeline must be runnable and testable without
downloading half a gigabyte of weights (CI, an air-gapped machine, a smoke test). The
fallback is a deterministic hashed character/word n-gram encoder: far weaker
semantically, but the same interface and the same output shape, so every code path stays
exercised. It is never the default and the packet metadata always records which encoder
produced the vectors.
"""

from __future__ import annotations

import hashlib
import re
import threading

import numpy as np

DEFAULT_MODEL = "intfloat/multilingual-e5-small"
EMB_BATCH = 64
# A page's identity is in its opening -- letterhead, title, header block. Truncating
# bounds cost with almost no loss for the boundary task; Stage 3 chunks are already
# shorter than this.
MAX_CHARS = 1200

_lock = threading.Lock()
_cache: dict[tuple, "TextEncoder"] = {}


class TextEncoder:
    """Interface: `encode(texts, kind) -> (n, dim) float32, L2-normalised rows."""

    name = "abstract"
    dim = 0

    def encode(self, texts: list[str], kind: str = "passage") -> np.ndarray:
        raise NotImplementedError

    def encode_one(self, text: str, kind: str = "passage") -> np.ndarray:
        return self.encode([text], kind=kind)[0]


class E5Encoder(TextEncoder):
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None):
        from sentence_transformers import SentenceTransformer

        if device is None:
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        self.model = SentenceTransformer(model_name, device=device)
        self.name = model_name
        self.device = device
        # `get_sentence_embedding_dimension` was renamed to `get_embedding_dimension`;
        # both names exist across the versions this supports, so try the new one first.
        getter = (getattr(self.model, "get_embedding_dimension", None)
                  or self.model.get_sentence_embedding_dimension)
        self.dim = int(getter())

    def encode(self, texts: list[str], kind: str = "passage") -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        prefix = "query: " if kind == "query" else "passage: "
        prepped = [prefix + (t or "")[:MAX_CHARS] for t in texts]
        v = self.model.encode(prepped, batch_size=EMB_BATCH, convert_to_numpy=True,
                              normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(v, dtype=np.float32)


class HashingEncoder(TextEncoder):
    """Deterministic hashed n-gram encoder. No weights, no download, no network.

    Word unigrams plus character 4-grams, hashed into a fixed number of buckets with
    sublinear term weighting. Character n-grams are what make it usable at all on OCR
    output: they degrade gracefully when a word is misrecognised, where a pure
    bag-of-words representation loses the term entirely.
    """

    _word = re.compile(r"[a-z0-9à-ÿ]+")

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _features(self, text: str):
        t = (text or "").lower()[:MAX_CHARS]
        words = self._word.findall(t)
        yield from words
        squashed = " ".join(words)
        for i in range(len(squashed) - 3):
            yield "#" + squashed[i:i + 4]

    def encode(self, texts: list[str], kind: str = "passage") -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, text in enumerate(texts):
            counts: dict[int, float] = {}
            for feat in self._features(text):
                h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(),
                                   "little")
                idx = h % self.dim
                sign = 1.0 if (h >> 63) & 1 else -1.0   # signed hashing cancels collisions
                counts[idx] = counts.get(idx, 0.0) + sign
            for idx, v in counts.items():
                out[r, idx] = np.sign(v) * np.log1p(abs(v))
            n = np.linalg.norm(out[r])
            if n > 0:
                out[r] /= n
        return out


def get_encoder(model_name: str = DEFAULT_MODEL, device: str | None = None,
                allow_fallback: bool = True) -> TextEncoder:
    """Load (and memoise) the encoder.

    Memoised because the model is loaded by Stage 1, Stage 2 and Stage 3 in the same
    process and loading it three times would triple both the latency and the resident set
    for no benefit.
    """
    key = (model_name, device)
    with _lock:
        if key in _cache:
            return _cache[key]
        if model_name.startswith("hashing"):
            enc: TextEncoder = HashingEncoder()
        else:
            try:
                enc = E5Encoder(model_name, device)
            except Exception as exc:                    # no weights, no network, no torch
                if not allow_fallback:
                    raise
                import warnings
                warnings.warn(
                    f"could not load {model_name} ({type(exc).__name__}: {exc}); "
                    "falling back to the hashing encoder. Retrieval and type "
                    "classification quality will be substantially lower.",
                    RuntimeWarning, stacklevel=2)
                enc = HashingEncoder()
        _cache[key] = enc
        return enc


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity for already-normalised vectors."""
    return np.einsum("ij,ij->i", a, b)
