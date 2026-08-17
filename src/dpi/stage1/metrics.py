"""Stage 1 metrics.

Three levels, because they answer different questions and a system can be good at one and
bad at another:

* **boundary level** -- precision/recall/F1 over transitions. Fine-grained, but treats every
  error as equally bad.
* **segment level** -- exact-match precision/recall/F1 over `(start, end)` document spans.
  This is what the assignment's output format actually asks for, and it is unforgiving:
  one wrong boundary destroys two documents.
* **windowed** -- Pk and WindowDiff, the standard text-segmentation measures. They give
  partial credit for a *nearly* correct boundary, which exact-match cannot, and so
  distinguish "off by one page" from "completely wrong".

Accuracy is deliberately absent. Roughly 72% of pages are continuations, so "always predict
0" scores 72% and the number carries no information.
"""

from __future__ import annotations

import numpy as np

from .decode import to_segments


def prf1(y_true, y_pred) -> dict:
    """Precision / recall / F1 for the BOUNDARY class."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "tp": tp, "fp": fp, "fn": fn}


def segment_prf1(y, pred) -> dict:
    """Exact-match precision / recall / F1 over (start, end) document spans."""
    t, p = set(to_segments(y)), set(to_segments(pred))
    tp = len(t & p)
    prec = tp / len(p) if p else 0.0
    rec = tp / len(t) if t else 0.0
    f = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f, 4),
            "n_true": len(t), "n_pred": len(p), "exact": tp}


def page_grouping_accuracy(y, pred) -> float:
    """Share of pages assigned to a document with the correct extent.

    Complements exact-segment F1 by weighting a document by its length: getting a 40-page
    report right is worth more than getting a 1-page memo right, because 40 pages are then
    correctly retrievable. Segment F1 alone treats the two as equal.
    """
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    if not len(y):
        return 0.0
    true_seg = {}
    for s, e in to_segments(y):
        for i in range(s, e + 1):
            true_seg[i] = (s, e)
    pred_seg = {}
    for s, e in to_segments(pred):
        for i in range(s, e + 1):
            pred_seg[i] = (s, e)
    hits = sum(1 for i in range(len(y)) if true_seg.get(i) == pred_seg.get(i))
    return hits / len(y)


def _windows(y, pred, k):
    rb, hb = np.asarray(y)[1:], np.asarray(pred)[1:]   # a boundary sits between i and i+1
    cr = np.concatenate([[0], np.cumsum(rb)])
    ch = np.concatenate([[0], np.cumsum(hb)])
    n = len(rb)
    if n <= k:
        return None
    i = np.arange(0, n - k + 1)
    return cr[i + k] - cr[i], ch[i + k] - ch[i]


def pk_score(y, pred, k: int) -> float:
    """Probability that two pages k apart are wrongly judged same/different document."""
    w = _windows(y, pred, k)
    if w is None:
        return float("nan")
    r, h = w
    return float(((r == 0) != (h == 0)).mean())


def window_diff(y, pred, k: int) -> float:
    """As Pk, but sensitive to the NUMBER of boundaries in the window, not just presence."""
    w = _windows(y, pred, k)
    if w is None:
        return float("nan")
    r, h = w
    return float((r != h).mean())


def boundary_distance_report(y, pred) -> dict:
    """How far off were the wrong boundaries?

    A system whose errors are all off-by-one is qualitatively different from one whose
    errors are random, and exact-match metrics cannot tell them apart. This is the
    diagnostic that decides whether the next thing to fix is the scorer or the decoder.
    """
    yt = np.flatnonzero(np.asarray(y).astype(int) == 1)
    yp = np.flatnonzero(np.asarray(pred).astype(int) == 1)
    if not len(yt) or not len(yp):
        return {"mean_abs_offset": float("nan"), "within_1": 0.0, "exact": 0.0}
    d = [int(np.min(np.abs(yp - t))) for t in yt]
    d = np.asarray(d)
    return {
        "mean_abs_offset": round(float(d.mean()), 3),
        "exact": round(float((d == 0).mean()), 4),
        "within_1": round(float((d <= 1).mean()), 4),
    }


def classification_report(y_true: list[str], y_pred: list[str],
                          abstain_label: str = "Unknown") -> dict:
    """Type-classification metrics that account for abstention.

    Coverage is reported next to accuracy and never folded into it. An abstention is not a
    correct answer, and it is not a wrong one either -- collapsing the distinction would
    let a classifier look accurate by answering only the easy cases.
    """
    n = len(y_true)
    if n == 0:
        return {"n": 0}
    answered = [(t, p) for t, p in zip(y_true, y_pred) if p != abstain_label]
    correct = sum(1 for t, p in answered if t == p)
    labels = sorted(set(y_true) | {p for _, p in answered})

    per_class = {}
    for lab in labels:
        tp = sum(1 for t, p in answered if t == lab and p == lab)
        fp = sum(1 for t, p in answered if t != lab and p == lab)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p != lab)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        per_class[lab] = {
            "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / (prec + rec), 4) if (prec + rec) else 0.0,
            "support": sum(1 for t in y_true if t == lab),
        }

    macro_f1 = float(np.mean([v["f1"] for v in per_class.values()])) if per_class else 0.0
    return {
        "n": n,
        "coverage": round(len(answered) / n, 4),
        "accuracy_when_answering": round(correct / len(answered), 4) if answered else None,
        "accuracy_overall": round(correct / n, 4),      # abstention counted as wrong
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
    }


def confusion(y_true: list[str], y_pred: list[str]) -> dict:
    out: dict[str, dict[str, int]] = {}
    for t, p in zip(y_true, y_pred):
        out.setdefault(t, {})
        out[t][p] = out[t].get(p, 0) + 1
    return out
