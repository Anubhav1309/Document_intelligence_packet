"""Information-retrieval metrics.

Every metric here is computed against a *relevance set* rather than a single gold answer,
because the correct answer to "what is the total on invoice X" may legitimately live in more
than one chunk (the table row and the payment-terms paragraph both contain it). Scoring only
one of them as correct would penalise a retriever for returning the other.

Relevance is graded at two granularities and both are reported:

* **chunk level** -- did the returned chunk contain the answer string. Strict.
* **page level** -- did the returned chunk come from the page that holds the answer. Looser,
  and the one that matters for the brief's output format, which asks for a page reference.

The page-level number is always the higher of the two, and the gap between them measures how
much the *chunking* is costing: a system that finds the right page but the wrong chunk has a
chunking problem, not a retrieval problem.
"""

from __future__ import annotations

import math

import numpy as np


def _hits(retrieved: list[str], relevant: set[str]) -> list[int]:
    return [1 if r in relevant else 0 for r in retrieved]


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Did *any* relevant item appear in the top k.

    This is the "success@k" reading, not the proportion-of-all-relevant reading. It is the
    right one here: the caller wants the evidence, and one correct piece of evidence answers
    the query. Reporting the proportional form would punish a retriever for not returning
    every duplicate mention of the same fact.
    """
    if not relevant:
        return float("nan")
    return 1.0 if any(_hits(retrieved[:k], relevant)) else 0.0


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant or k <= 0:
        return float("nan")
    top = retrieved[:k]
    if not top:
        return 0.0
    return sum(_hits(top, relevant)) / len(top)


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for i, r in enumerate(retrieved, start=1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Binary-gain nDCG@k. Ideal DCG assumes as many relevant items as exist, capped at k."""
    if not relevant:
        return float("nan")
    gains = _hits(retrieved[:k], relevant)
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal_n = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_n))
    return dcg / idcg if idcg else 0.0


def evaluate_queries(results: list[dict], ks=(1, 3, 5)) -> dict:
    """Aggregate metrics over a query set.

    `results` is a list of dicts with keys:
        retrieved_chunks, relevant_chunks, retrieved_pages, relevant_pages, latency_ms

    Queries whose relevance set is empty (nothing in the corpus can answer them) are excluded
    from the ranking metrics and reported separately -- averaging a NaN into MRR would silently
    corrupt the headline number.
    """
    scored = [r for r in results if r.get("relevant_chunks")]
    out: dict = {
        "n_queries": len(results),
        "n_scored": len(scored),
        "n_unanswerable": len(results) - len(scored),
    }
    if not scored:
        return out

    for level, ret_key, rel_key in (("chunk", "retrieved_chunks", "relevant_chunks"),
                                    ("page", "retrieved_pages", "relevant_pages")):
        block: dict = {}
        for k in ks:
            block[f"recall@{k}"] = round(float(np.mean(
                [recall_at_k(r[ret_key], set(r[rel_key]), k) for r in scored])), 4)
            block[f"precision@{k}"] = round(float(np.mean(
                [precision_at_k(r[ret_key], set(r[rel_key]), k) for r in scored])), 4)
            block[f"ndcg@{k}"] = round(float(np.mean(
                [ndcg_at_k(r[ret_key], set(r[rel_key]), k) for r in scored])), 4)
        block["mrr"] = round(float(np.mean(
            [reciprocal_rank(r[ret_key], set(r[rel_key])) for r in scored])), 4)
        out[level] = block

    lat = [r["latency_ms"] for r in results if "latency_ms" in r]
    if lat:
        out["latency_ms"] = {
            "mean": round(float(np.mean(lat)), 2),
            "median": round(float(np.median(lat)), 2),
            "p95": round(float(np.percentile(lat, 95)), 2),
            "max": round(float(np.max(lat)), 2),
        }
    return out


def no_answer_separation(answerable_cosines: list[float],
                         unanswerable_cosines: list[float]) -> dict:
    """How well the absolute cosine separates answerable from unanswerable queries.

    This is the false-positive analysis the brief asks for. A retriever always returns its top
    k, so on a query the corpus cannot answer it returns five confidently-ranked irrelevant
    chunks. The only defence is an absolute score threshold, and the only honest way to
    present one is with its measured error rates at the chosen operating point.
    """
    a = np.asarray(answerable_cosines, dtype=float)
    u = np.asarray(unanswerable_cosines, dtype=float)
    if not len(a) or not len(u):
        return {"note": "need both answerable and unanswerable queries"}

    # Best threshold by balanced accuracy over the observed values.
    candidates = np.unique(np.concatenate([a, u]))
    best = max(
        candidates,
        key=lambda t: 0.5 * (float((a >= t).mean()) + float((u < t).mean())),
    )
    return {
        "answerable_cosine_mean": round(float(a.mean()), 4),
        "unanswerable_cosine_mean": round(float(u.mean()), 4),
        "separation": round(float(a.mean() - u.mean()), 4),
        "best_threshold": round(float(best), 4),
        "true_positive_rate": round(float((a >= best).mean()), 4),
        "false_positive_rate": round(float((u >= best).mean()), 4),
        "auc": round(float(np.mean(a[:, None] > u[None, :])
                          + 0.5 * np.mean(a[:, None] == u[None, :])), 4),
    }
