"""Stage 2 metrics: how good is the structured representation?

There is no single accepted score for "document structuring", so the brief's instruction to
use "metrics that you believe best represent the quality of your structured output" is taken
literally. Four families, each answering a question that would otherwise be answered by
assertion:

**1. Fidelity -- did any text get lost?**
The most important and most often skipped check. A structuring stage that silently drops a
table, a footer, or the last paragraph of every page will still produce beautiful Markdown, and
the loss only surfaces as unexplained retrieval failures. Measured as the share of the raw
extracted tokens that survive into the structured representation. Should be ~1.0; anything
below 0.98 is a defect, not a trade-off.

**2. Structure detection -- are headings and tables found?**
Precision/recall against the ground-truth headings and tables the generator recorded when it
built each document. Both directions matter and they fail differently: a missed heading loses
a chunk boundary and a heading path; a false heading fragments a paragraph and injects a
nonsense path.

**3. Table reconstruction -- are the cells right?**
Cell-level F1 against the ground-truth grid. A table can be "detected" and still be useless if
the columns are misaligned, and misaligned numbers in an invoice are worse than no table at
all, so this is measured separately from detection.

**4. Retrievability -- can the answers still be found?**
The share of known answer strings that survive into some chunk. This is the metric that ties
Stage 2 to the actual objective: structure that loses the answer has failed regardless of how
clean it looks. It is also the ceiling on Stage 3's recall, and reporting it next to the
retrieval numbers is what separates a chunking problem from a ranking problem.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

from ..contracts import StructuredDocument

_WORD = re.compile(r"\w+")


def _norm_tokens(text: str) -> list[str]:
    return _WORD.findall((text or "").lower())


def _norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def text_fidelity(raw_text: str, doc: StructuredDocument) -> dict:
    """Share of raw extracted tokens that survive into the structured representation.

    Compared as multisets, so a repeated word must survive the right number of times. Headers,
    footers and page numbers are *intentionally* dropped by the structurer, so they are
    excluded from the reference rather than counted as loss -- otherwise the metric would
    penalise a deliberate design decision.
    """
    from .render import to_plain_text

    dropped = {"header", "footer", "page_number", "machine_readable"}
    dropped_tokens: Counter = Counter()
    for b in doc.blocks:
        if b.block_type in dropped:
            dropped_tokens.update(_norm_tokens(b.text))

    ref = Counter(_norm_tokens(raw_text)) - dropped_tokens
    got = Counter(_norm_tokens(to_plain_text(doc)))
    # Tables are re-serialised cell by cell, so their tokens survive but in a different order;
    # a multiset comparison is order-insensitive by construction, which is why it is used here
    # rather than a sequence alignment.
    kept = sum((ref & got).values())
    total = sum(ref.values())
    return {
        "n_reference_tokens": total,
        "n_kept": kept,
        "token_retention": round(kept / total, 4) if total else 1.0,
        "n_extra": sum((got - ref).values()),
    }


def heading_prf1(truth_headings: list[str], doc: StructuredDocument) -> dict:
    """Precision/recall/F1 of heading detection, matched on normalised text."""
    pred = {_norm_key(b.text) for b in doc.blocks
            if b.block_type in ("heading", "title") and b.text.strip()}
    gold = {_norm_key(h) for h in truth_headings if h.strip()}
    if not gold and not pred:
        return {"precision": None, "recall": None, "f1": None, "n_gold": 0, "n_pred": 0}
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else float("nan")
    f = 2 * p * r / (p + r) if (p + r) and not np.isnan(r) else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4) if not np.isnan(r) else None,
            "f1": round(f, 4), "n_gold": len(gold), "n_pred": len(pred),
            "missed": sorted(gold - pred), "spurious": sorted(pred - gold)}


def table_cell_f1(truth_tables: list[list[list[str]]], doc: StructuredDocument) -> dict:
    """Cell-level F1 over all tables in a document.

    Cells are compared as a multiset of `(row_index_within_table, normalised_value)` pairs
    against the best-matching predicted table. Column *index* is deliberately not part of the
    key: a table recovered with an extra leading empty column has every cell shifted by one and
    would score zero, which would report a cosmetic offset as total failure. Row grouping is
    what actually matters for reading a table back.
    """
    pred_tables = [b.rows for b in doc.blocks if b.block_type == "table" and b.rows]
    if not truth_tables:
        return {"n_gold_tables": 0, "n_pred_tables": len(pred_tables),
                "cell_f1": None, "tables_detected": None}

    def cells(grid):
        return Counter((i, _norm_key(c)) for i, row in enumerate(grid)
                       for c in row if _norm_key(c))

    total_tp = total_pred = total_gold = 0
    detected = 0
    for gold in truth_tables:
        g = cells(gold)
        total_gold += sum(g.values())
        best_tp, best_pred = 0, 0
        for pred in pred_tables:
            pc = cells(pred)
            tp = sum((g & pc).values())
            if tp > best_tp:
                best_tp, best_pred = tp, sum(pc.values())
        total_tp += best_tp
        total_pred += best_pred
        if best_tp >= 0.5 * sum(g.values()):
            detected += 1

    p = total_tp / total_pred if total_pred else 0.0
    r = total_tp / total_gold if total_gold else 0.0
    return {
        "n_gold_tables": len(truth_tables),
        "n_pred_tables": len(pred_tables),
        "tables_detected": round(detected / len(truth_tables), 4),
        "cell_precision": round(p, 4),
        "cell_recall": round(r, 4),
        "cell_f1": round(2 * p * r / (p + r), 4) if (p + r) else 0.0,
    }


def key_value_recall(truth_kv: dict, doc: StructuredDocument) -> dict:
    """Did the extracted metadata recover the ground-truth field VALUES?

    Matched on value, not on key name. The key a document prints ("Passport No. /
    Documentnummer") and the key the schema uses ("document_number") are different strings by
    design, so requiring the key to match would measure naming convention rather than
    extraction.
    """
    if not truth_kv:
        return {"n_gold": 0, "recall": None}
    have = {_norm_key(str(v)) for v in doc.metadata.values() if v is not None}
    for b in doc.blocks:
        if b.block_type == "key_value" and b.value:
            have.add(_norm_key(b.value))
    gold = {_norm_key(str(v)) for v in truth_kv.values()}
    hit = len({g for g in gold if g and any(g in h or h in g for h in have if h)})
    return {"n_gold": len(gold), "n_found": hit,
            "recall": round(hit / len(gold), 4) if gold else None}


def answer_retrievability(facts: list[dict], chunks) -> dict:
    """Share of known answer strings that survive into at least one chunk.

    The ceiling on Stage 3's recall, and the metric that distinguishes a chunking failure from
    a ranking failure. Normalisation folds whitespace and thousands separators so that
    "13,840.86" matches "13840.86" -- the same value written two ways, which extraction and
    OCR both produce.
    """
    if not facts:
        return {"n_facts": 0, "recoverable": None}

    def norm(s):
        return re.sub(r"[\s,.]", "", (s or "").lower())

    texts = [norm(c.text) for c in chunks]
    found = 0
    missing = []
    for f in facts:
        needle = norm(str(f.get("answer", "")))
        if needle and any(needle in t for t in texts):
            found += 1
        else:
            missing.append(f.get("answer"))
    return {"n_facts": len(facts), "n_recoverable": found,
            "recoverable": round(found / len(facts), 4),
            "missing_answers": missing[:10]}


def aggregate(per_doc: list[dict]) -> dict:
    """Mean each numeric metric across documents, ignoring None (not applicable)."""
    if not per_doc:
        return {}
    keys: set[str] = set()
    for d in per_doc:
        keys |= {k for k, v in d.items() if isinstance(v, (int, float))}
    out = {}
    for k in sorted(keys):
        vals = [d[k] for d in per_doc
                if isinstance(d.get(k), (int, float)) and not np.isnan(float(d[k]))]
        if vals:
            out[k] = round(float(np.mean(vals)), 4)
            out[f"{k}__n"] = len(vals)
    return out
