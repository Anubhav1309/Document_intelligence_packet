"""Turning per-page boundary scores into a segmentation.

The scorer rates each transition **independently**. That is the wrong shape for the actual
task: a packet is a *sequence* of documents, and one isolated false positive in the middle
of a report splits it into two -- losing **both** under any exact-match grouping metric.
One error, two documents wrong. Thresholding also cannot express "a 1-page document here
would be surprising", which is often the only thing that rules a spurious split out.

**Decoding fixes this.** Instead of thresholding each page alone, find the segmentation of
the whole stream with the highest total likelihood, using the empirical document-length
distribution as a prior. A single suspicious page cannot create a 1-page document unless
the evidence outweighs how unusual a 1-page document is in this corpus.

### Why a duration model rather than a plain HMM

A two-state HMM (boundary / continuation) with fixed transition probabilities implies
**geometric** document lengths. Real distributions are not geometric -- on OpenPSS 29.9% of
documents are exactly 1 page and 31.3% are exactly 2, and no geometric law puts a mode at
2 with that much mass at 1. Forcing one would systematically merge short documents.

So this is a **semi-Markov (duration) decode**: segment lengths are scored directly against
the empirical length distribution. For a candidate document covering pages `i..j-1`:

    score = log P(length = j - i)  +  log p[i]  +  sum(log(1 - p[k])) for k in i+1..j-1

Read plainly: *this length is plausible*, *page i really does start a document*, and *none
of the pages inside it do*. Dynamic programming maximises the total over all segmentations
in O(n x max_len) -- milliseconds for a packet, a few seconds for a 5,000-page stream.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MAX_DOC_LEN = 60          # longest document the decoder will consider
# Fallback length prior, used when no empirical one has been fitted. Shaped from the
# OpenPSS distribution (mode at 1-2 pages, long tail) but flattened, because a prior
# borrowed from another corpus should argue more weakly than one measured on this one.
FALLBACK_PRIOR = {1: 0.24, 2: 0.22, 3: 0.14, 4: 0.10, 5: 0.07, 6: 0.05,
                  7: 0.04, 8: 0.03, 9: 0.025, 10: 0.02}


def build_length_logprior(prior: dict | None = None, max_len: int = MAX_DOC_LEN,
                          floor: float = 1e-6, weight: float = 1.0) -> np.ndarray:
    """Empirical document-length distribution -> log probabilities, indexed by length.

    `weight` scales how strongly the prior argues against unusual document lengths. 1.0 is
    the pure probabilistic reading; it is a tunable because the prior is estimated on one
    corpus and applied to another whose document-length mix need not match. `weight=0`
    disables the duration model entirely, which is how the ablation prices it.
    """
    prior = prior or FALLBACK_PRIOR
    lp = np.full(max_len + 1, floor)
    for L, p in prior.items():
        L = int(L)
        if 1 <= L <= max_len:
            lp[L] = max(float(p), floor)
    lp[0] = floor
    lp /= lp.sum()
    return weight * np.log(lp)


def viterbi_segment(probs, len_logprior: np.ndarray | None = None, bonus: float = 0.0,
                    max_len: int = MAX_DOC_LEN, eps: float = 1e-9) -> np.ndarray:
    """Semi-Markov decode: the highest-likelihood segmentation of one stream.

    `probs[i]` is P(page i starts a document). Returns a 0/1 array of the same length,
    with `pred[0] == 1` always -- the first page of a stream starts a document by
    construction, which the backtrace guarantees rather than patches afterwards.

    `bonus` is a per-segment log-space reward. It sets the operating point: a positive
    bonus makes segments cheaper and so produces more documents. It is the decoder's
    equivalent of a classification threshold and is tuned the same way, on validation.
    """
    if len_logprior is None:
        len_logprior = build_length_logprior()
    n = len(probs)
    if n == 0:
        return np.zeros(0, dtype=int)

    p = np.clip(np.asarray(probs, float), eps, 1 - eps)
    lp, lq = np.log(p), np.log(1 - p)
    cq = np.concatenate([[0.0], np.cumsum(lq)])      # cq[k] = sum(lq[:k])

    best = np.full(n + 1, -np.inf)
    best[0] = 0.0
    back = np.zeros(n + 1, dtype=int)

    for j in range(1, n + 1):
        i = np.arange(max(0, j - max_len), j)
        # segment i..j-1: length is plausible + page i starts + pages i+1..j-1 do not
        score = best[i] + len_logprior[j - i] + lp[i] + bonus + (cq[j] - cq[i + 1])
        k = int(np.argmax(score))
        best[j] = score[k]
        back[j] = i[k]

    pred = np.zeros(n, dtype=int)
    j = n
    while j > 0:
        pred[back[j]] = 1
        j = back[j]
    return pred


def to_segments(pred) -> list[tuple[int, int]]:
    """Boundary flags -> [(start, end)] index pairs, end inclusive."""
    pred = np.asarray(pred)
    starts = np.flatnonzero(pred == 1)
    if len(starts) == 0:
        return [(0, len(pred) - 1)] if len(pred) else []
    ends = np.append(starts[1:] - 1, len(pred) - 1)
    return list(zip(starts.tolist(), ends.tolist()))


def threshold_segment(probs, threshold: float = 0.5) -> np.ndarray:
    """The baseline the decoder is measured against: independent per-page thresholding."""
    pred = (np.asarray(probs, float) >= threshold).astype(int)
    if len(pred):
        pred[0] = 1
    return pred


def fit_length_prior(doc_lengths) -> dict:
    """Empirical length distribution from observed documents."""
    lengths = np.asarray(list(doc_lengths), dtype=int)
    if not len(lengths):
        return dict(FALLBACK_PRIOR)
    vals, counts = np.unique(lengths, return_counts=True)
    total = counts.sum()
    return {int(v): float(c / total) for v, c in zip(vals, counts)}


# --------------------------------------------------------------------------------
# persistence of the decoder configuration
# --------------------------------------------------------------------------------

class DecoderConfig:
    """The decoder's fitted knobs, kept together so they travel as one artifact."""

    def __init__(self, length_prior: dict | None = None, prior_weight: float = 1.0,
                 bonus: float = 0.0, max_doc_len: int = MAX_DOC_LEN):
        self.length_prior = length_prior or dict(FALLBACK_PRIOR)
        self.prior_weight = prior_weight
        self.bonus = bonus
        self.max_doc_len = max_doc_len

    def logprior(self) -> np.ndarray:
        return build_length_logprior(self.length_prior, self.max_doc_len,
                                     weight=self.prior_weight)

    def decode(self, probs) -> np.ndarray:
        return viterbi_segment(probs, self.logprior(), bonus=self.bonus,
                               max_len=self.max_doc_len)

    def to_dict(self) -> dict:
        return {"length_prior": {str(k): v for k, v in self.length_prior.items()},
                "prior_weight": self.prior_weight, "bonus": self.bonus,
                "max_doc_len": self.max_doc_len}

    def save(self, model_dir: str | Path) -> Path:
        d = Path(model_dir)
        d.mkdir(parents=True, exist_ok=True)
        f = d / "decoder.json"
        f.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return f

    @classmethod
    def load(cls, model_dir: str | Path) -> "DecoderConfig":
        f = Path(model_dir) / "decoder.json"
        if not f.exists():
            return cls()
        d = json.loads(f.read_text(encoding="utf-8"))
        return cls(length_prior={int(k): v for k, v in d["length_prior"].items()},
                   prior_weight=d.get("prior_weight", 1.0),
                   bonus=d.get("bonus", 0.0),
                   max_doc_len=d.get("max_doc_len", MAX_DOC_LEN))
