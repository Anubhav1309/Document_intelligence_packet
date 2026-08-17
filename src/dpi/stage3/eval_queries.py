"""Building a retrieval evaluation set, and the methodology behind it.

### The problem

Neither available corpus carries retrieval labels. OpenPSS has boundary labels and nothing
else. So any retrieval number has to come from a query set built here, and how it is built
determines whether the number means anything.

### What is rejected, and why

**Rejected: "generate a query from each chunk with an LLM."** The standard shortcut. It
produces queries whose vocabulary is drawn from the chunk they came from, so lexical retrieval
scores near 1.0 and the evaluation mostly measures paraphrase overlap. It also makes the
grader and the system share a failure mode: if Stage 2 mangled a chunk, the generated query is
mangled in the same way and retrieval still "succeeds".

**Rejected: querying a sentence verbatim.** Trivially solved by exact match, and it measures
string search rather than retrieval.

### What is done instead: four families, each isolating one behaviour

1. **`fact`** -- natural-language questions authored *with the document*, by the generator in
   `dpi.synth`, before any of this pipeline ran. The wording is independent of how Stage 2
   happened to chunk the text, and the answer string is known. This is the closest thing to
   genuine supervision available here.
2. **`identifier`** -- the bare identifier as the query ("NL13BANK6969183373"). Isolates the
   lexical half; a dense-only system fails these and the failure is invisible in a mixed
   average.
3. **`paraphrase`** -- the fact question with its content words replaced by near-synonyms and
   the document reference dropped. Isolates the semantic half.
4. **`unanswerable`** -- questions about documents that are not in the corpus. There is no
   correct result, so these are excluded from ranking metrics and used only for the
   false-positive analysis, which is otherwise impossible: a retriever always returns its top
   k, so its behaviour on a query it cannot answer has to be measured separately.

### Gold relevance, and the metric it exposes

Relevance is resolved by locating the known answer string in the *actual* chunks the pipeline
produced. That has a consequence worth stating plainly: when no chunk contains the answer, the
query is not scored as a retrieval failure -- it is recorded as an **answer-recoverability
failure**, which is a Stage 1/2 defect (the text was lost in extraction, or split across a
chunk boundary). Reporting the two separately is what makes it possible to tell a retrieval
problem from a chunking problem, and `answer_recoverable` is reported alongside every
retrieval score.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

# Content-word substitutions used to build the paraphrase family. Hand-written rather than
# model-generated so the transformation is auditable and deterministic: a paraphrase set that
# changes between runs cannot support a comparison between two configurations.
SYNONYMS = {
    "total amount due": "sum owed in full",
    "total": "sum", "amount": "sum", "due": "owed",
    "invoice": "bill", "paid": "settled", "payment": "settlement",
    "bank account": "account for the transfer",
    "interest": "charge", "overdue": "unpaid past the deadline",
    "study": "degree", "studied": "graduated from",
    "expire": "stop being valid", "expires": "stops being valid",
    "born": "birthplace of", "passport number": "identity document reference",
    "reduce": "cut", "handling time": "processing duration",
    "recommended": "advised", "payback period": "time to recover the cost",
    "requested": "asked for", "submitted": "filed",
    "take effect": "come into force", "delivery": "shipment",
    "how much": "what is the figure for", "when": "on what date",
    "who": "which person", "where": "in which place",
}

UNANSWERABLE = [
    "what is the warranty period on the hydraulic press",
    "which airline operates the Reykjavik to Osaka route",
    "what dosage of amoxicillin is recommended for children",
    "when does the tenancy agreement for the Lisbon office expire",
    "what is the melting point of the alloy used in the casing",
    "how many goals were scored in the second half",
    "what is the refund policy for cancelled language courses",
    "which vaccine batch was recalled in March",
    "what is the maximum towing capacity of the vehicle",
    "who won the architecture competition for the new library",
]

_WORD = re.compile(r"\w+")


@dataclass
class EvalQuery:
    query: str
    family: str                       # fact | identifier | paraphrase | unanswerable
    answer: str = ""                  # the known answer string, "" when unanswerable
    packet_id: str = ""
    doc_type: str = ""
    expected_page: int | None = None
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"query": self.query, "family": self.family, "answer": self.answer,
                "packet_id": self.packet_id, "doc_type": self.doc_type,
                "expected_page": self.expected_page, "meta": self.meta}

    @classmethod
    def from_dict(cls, d: dict) -> "EvalQuery":
        return cls(**d)


def _paraphrase(q: str, rng: random.Random) -> str:
    """Replace content words with near-synonyms and drop the document reference.

    Dropping the reference matters: "what is the total on invoice 2024-0781" is answerable by
    exact match on the number alone, which tests nothing about semantics. Removing it forces
    the retriever to find the right document from the question's meaning.
    """
    out = q
    for src in sorted(SYNONYMS, key=len, reverse=True):
        if src in out:
            out = out.replace(src, SYNONYMS[src])
    # Strip identifier-shaped tokens (they are what the `identifier` family tests).
    out = re.sub(r"\b[A-Z0-9]{2,}[-/]?\d{3,}[A-Z0-9\-/]*\b", "", out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out or q


def _identifier_queries(truth_doc: dict) -> list[str]:
    """Bare identifiers taken from the ground-truth key/value fields and fact answers."""
    out = []
    for v in list(truth_doc.get("key_values", {}).values()):
        v = str(v).strip()
        if re.fullmatch(r"[A-Z0-9][A-Z0-9\-/]{4,}", v) or re.search(r"\d{4,}", v):
            out.append(v)
    for f in truth_doc.get("facts", []):
        a = str(f.get("answer", "")).strip()
        if re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{8,}", a) or re.fullmatch(r"N[A-Z]\d{7}", a):
            out.append(a)
    return sorted(set(out))[:2]


def build_query_set(ground_truth: dict, seed: int = 0,
                    n_unanswerable: int | None = None) -> list[EvalQuery]:
    """Ground truth from `dpi.synth` -> an evaluation query set."""
    rng = random.Random(seed)
    queries: list[EvalQuery] = []

    for pk in ground_truth["packets"]:
        pid = pk["packet_id"]
        for doc in pk["documents"]:
            for f in doc.get("facts", []):
                queries.append(EvalQuery(
                    query=f["query"], family="fact", answer=str(f["answer"]),
                    packet_id=pid, doc_type=doc["doc_type"],
                    expected_page=f.get("page"),
                ))
                para = _paraphrase(f["query"], rng)
                if para != f["query"]:
                    queries.append(EvalQuery(
                        query=para, family="paraphrase", answer=str(f["answer"]),
                        packet_id=pid, doc_type=doc["doc_type"],
                        expected_page=f.get("page"),
                        meta={"original": f["query"]},
                    ))
            for ident in _identifier_queries(doc):
                queries.append(EvalQuery(
                    query=ident, family="identifier", answer=ident,
                    packet_id=pid, doc_type=doc["doc_type"],
                    expected_page=doc.get("start_page"),
                ))

    n_un = n_unanswerable if n_unanswerable is not None else len(UNANSWERABLE)
    for q in UNANSWERABLE[:n_un]:
        queries.append(EvalQuery(query=q, family="unanswerable"))
    return queries


# --------------------------------------------------------------------------------
# resolving gold relevance against the chunks the pipeline actually produced
# --------------------------------------------------------------------------------

def _same_packet(chunk_packet_id: str, truth_packet_id: str) -> bool:
    """Do a chunk and a ground-truth entry belong to the same packet?

    Not an equality test, deliberately. The ground truth is written by the generator, which knows
    the packet only by its filename stem (`packet_01`); the pipeline derives a content-addressed
    id (`packet_01-43da00ae`) so that two different PDFs with the same name cannot collide in a
    shared workspace. Comparing them for equality silently resolved EVERY relevance set to empty
    and reported recall 0.000 across the board -- a metric bug that looks exactly like a broken
    retriever.
    """
    if not truth_packet_id:
        return True
    return (chunk_packet_id == truth_packet_id
            or chunk_packet_id.startswith(truth_packet_id + "-"))


def _normalise(s: str) -> str:
    """Fold whitespace and separators so an answer matches across extraction differences.

    "13,840.86" and "13.840,86" and "13 840.86" are the same number written three ways, and
    which one a chunk contains depends on the locale of the generator and on OCR. Comparing
    raw strings would score correct retrievals as failures.
    """
    s = s.lower()
    s = re.sub(r"[\s,.]", "", s)
    return s


def resolve_relevance(queries: list[EvalQuery], chunks) -> list[dict]:
    """Attach the gold chunk ids and pages for each query.

    Returns one dict per query with `relevant_chunks`, `relevant_pages` and
    `answer_recoverable`. A query whose answer appears in no chunk keeps an empty relevance set
    and `answer_recoverable=False`; the metrics module excludes it from ranking scores and
    reports it separately.
    """
    norm_chunks = [(c, _normalise(c.text)) for c in chunks]
    out = []
    for q in queries:
        if q.family == "unanswerable" or not q.answer:
            out.append({"query": q, "relevant_chunks": [], "relevant_pages": [],
                        "answer_recoverable": None})
            continue
        needle = _normalise(q.answer)
        hits = [c for c, txt in norm_chunks
                if needle and needle in txt and _same_packet(c.packet_id, q.packet_id)]
        out.append({
            "query": q,
            "relevant_chunks": [c.chunk_id for c in hits],
            "relevant_pages": sorted({p for c in hits for p in c.pages}),
            "answer_recoverable": bool(hits),
        })
    return out


def save_query_set(queries: list[EvalQuery], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([q.to_dict() for q in queries], indent=2), encoding="utf-8")
    return path


def load_query_set(path: str | Path) -> list[EvalQuery]:
    return [EvalQuery.from_dict(d)
            for d in json.loads(Path(path).read_text(encoding="utf-8"))]


def query_set_summary(queries: list[EvalQuery]) -> dict:
    fam: dict[str, int] = {}
    for q in queries:
        fam[q.family] = fam.get(q.family, 0) + 1
    return {"n_queries": len(queries), "by_family": fam,
            "mean_query_words": round(
                sum(len(_WORD.findall(q.query)) for q in queries) / max(len(queries), 1), 1)}
