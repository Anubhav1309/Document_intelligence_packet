"""Document type classification, zero-shot.

### Why zero-shot rather than a trained classifier

Two facts decide this.

**The development corpus has no type labels at all.** OpenPSS labels boundaries only. So a
supervised classifier needs a different corpus, and the obvious candidate is RVL-CDIP
(16 classes, 400k pages). That fails for a specific reason: the brief's own example output
includes **Passport** -- a class RVL-CDIP does not contain, and which appears in no common
public type-labelled corpus. A closed-set classifier trained on RVL-CDIP is *structurally
incapable* of ever emitting the right answer for the example the brief itself gives.

**The evaluation taxonomy is unknown.** Anything trained on a fixed label set is a bet on
guessing it. Zero-shot prototype matching avoids the bet: each type is described in words,
the description is embedded, and a document is assigned the nearest description. Changing
the taxonomy is editing a dictionary -- no retraining, no labelled data, and the label set
can be swapped at inference time once the real one is known.

### Why it is nearly free

It reuses the **same encoder already loaded** for the boundary features and for retrieval.
Total additional cost: one embedding per *document* (not per page) plus a 384xN matrix
multiply. The prototypes are a few hundred kilobytes of floats. No second model, no extra
weights to ship -- which matters against an explicit resource-efficiency criterion.

### Two axes, not one flat list

An early version mixed FORM (Email, Letter, Memo) with CONTENT (Meeting notes, Report,
Financial) in one mutually-exclusive taxonomy. That makes some documents unclassifiable in
principle: an email whose body *is* the minutes of a meeting is genuinely both, so a
form-based rule and a content-based prediction disagree while neither is wrong. Exploratory
work on OpenPSS put that disagreement at ~42% agreement on Email, with the errors going
almost entirely to Meeting notes -- prior context that motivated the split, not an output of
this codebase.

Splitting the axes removes the contradiction and returns strictly more information. `type`
answers *what the document is*; `topic` answers *what it is about*. Both come from one
document embedding, so the second axis costs a matrix multiply.

Also note `MIN_TYPE_MARGIN_Z` below: absolute cosine margins are narrow and drift with text
length, so the abstention threshold is expressed in standard deviations of the per-document
score distribution rather than in raw cosine.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..embed import TextEncoder, get_encoder

# Three prompts per class -- English, Dutch, and surface cues -- averaged into one
# prototype. The Dutch prompt matters because e5 matches same-language text far better than
# across languages, and the development corpus is Dutch. The "surface cues" prompt is a bag
# of the literal strings that appear on such a document, which is what actually anchors the
# prototype for form-like classes (a passport is recognisable by its field labels).

FORM_TAXONOMY = {
    "Email": [
        "an email message with sender, recipient, subject line and reply history",
        "een e-mailbericht met afzender, ontvanger, onderwerp en antwoordgeschiedenis",
        "From: To: Cc: Sent: Subject: RE: FW: reply thread",
    ],
    "Letter": [
        "a formal letter on letterhead with a salutation, body and signature",
        "een formele brief met briefhoofd, aanhef, tekst en ondertekening",
        "Dear Sir, Geachte heer mevrouw, yours sincerely, met vriendelijke groet",
    ],
    "Memo": [
        "an internal memorandum or note to file within an organisation",
        "een interne memo of nota aan de minister of directie",
        "internal memorandum, to from date subject, ter informatie, ter besluitvorming",
    ],
    "Report": [
        "a multi-page report or study document with chapters and numbered sections",
        "een rapport of onderzoeksdocument met hoofdstukken en secties",
        "executive summary, introduction, method, findings, conclusion, appendix",
    ],
    "Presentation": [
        "presentation slides with short titles and bullet points",
        "presentatiedia's met korte titels en opsommingstekens",
        "slide, sheet, agenda, overview, short bullets",
    ],
    "Form": [
        "a structured application form with labelled fields to be completed",
        "een formulier met invulvelden en aankruisvakjes",
        "application form, reference number, full name, signature, date, tick box",
    ],
    "Invoice": [
        "an invoice or bill requesting payment, with line items, amounts and a total",
        "een factuur of rekening met regels, bedragen, btw en totaal",
        "invoice number, quantity unit price amount, subtotal, VAT, total due, IBAN",
    ],
    "Resume": [
        "a curriculum vitae listing work experience, education and skills",
        "een curriculum vitae met werkervaring, opleiding en vaardigheden",
        "curriculum vitae, work experience, education, skills, references, profile",
    ],
    "Passport": [
        "a passport or identity document page with personal details and a photograph",
        "een paspoort of identiteitsbewijs met persoonsgegevens en pasfoto",
        "passport, document number, nationality, date of birth, place of birth, date of expiry",
    ],
    "Contract": [
        "a contract or agreement setting out obligations between parties, with clauses",
        "een contract of overeenkomst met artikelen en verplichtingen tussen partijen",
        "this agreement is made between, clause, term, governing law, signed by",
    ],
}

TOPIC_TAXONOMY = {
    "Financial": [
        "budgets, costs, payments, invoicing and financial reporting",
        "begroting, kosten, betalingen, facturering en financiele verantwoording",
        "amount, budget, cost, payment, VAT, euro, total",
    ],
    "Personal record": [
        "information about an individual person: identity, employment or history",
        "gegevens over een persoon: identiteit, dienstverband of loopbaan",
        "name, date of birth, nationality, position, career history",
    ],
    "Policy & analysis": [
        "policy advice, analysis of options, findings and recommendations",
        "beleidsadvies, analyse van opties, bevindingen en aanbevelingen",
        "advice, trade-off, scenario, recommendation, risk",
    ],
    "Planning & logistics": [
        "scheduling, planning, capacity and operational coordination",
        "planning, roosters, capaciteit en operationele coordinatie",
        "planning, capacity, delivery, stock, deadline, schedule",
    ],
    "Legal & compliance": [
        "legal terms, obligations, compliance requirements and liability",
        "juridische voorwaarden, verplichtingen en aansprakelijkheid",
        "clause, liability, governing law, obligation, compliance",
    ],
    "Meeting notes": [
        "minutes or notes of a meeting listing attendees and action points",
        "verslag of notulen van een overleg met aanwezigen en actiepunten",
        "present, absent, agenda item, action point, decision",
    ],
    "Technical": [
        "technical specification, engineering detail or system description",
        "technische specificatie of systeembeschrijving",
        "specification, architecture, throughput, configuration, interface",
    ],
}

# Expressed in STANDARD DEVIATIONS, not raw cosine. Absolute cosine margins from a small
# multilingual encoder are ~0.005 wide and drift with text length, so any fixed cosine
# cutoff is meaningless across documents. "The winner is N sigma clear of the runner-up" is
# stable and interpretable.
MIN_TYPE_MARGIN_Z = 0.25


def build_prototypes(taxonomy: dict[str, list[str]], encoder: TextEncoder,
                     centre: bool = True) -> tuple[list[str], np.ndarray]:
    """Average the prompts per class, then CENTRE the prototype matrix.

    Centring matters more than it looks. Every class description is a short piece of
    document-ish prose, so they share a large common direction that carries no class
    information -- it is what compresses all cosine similarities into a narrow band and
    makes the argmax nearly arbitrary. Subtracting the mean prototype removes that shared
    component and leaves only what distinguishes the classes. Measured on the shipped taxonomy:
    mean inter-class similarity +0.886 uncentred (min +0.853), -0.111 centred, and the spread of
    one document's scores across the ten classes widens from 0.086 to 0.268.
    """
    names = list(taxonomy)
    protos = []
    for n in names:
        e = encoder.encode(taxonomy[n], kind="query")
        v = e.mean(0)
        nv = np.linalg.norm(v)
        protos.append(v / nv if nv > 0 else v)
    p = np.vstack(protos).astype(np.float32)

    if centre:
        p = p - p.mean(0, keepdims=True)
        norms = np.linalg.norm(p, axis=1, keepdims=True)
        p = p / np.maximum(norms, 1e-9)
    return names, p


def document_text(page_texts: list[str], head_chars: int = 1200, tail_pages: int = 2,
                  tail_chars: int = 250) -> str:
    """Assemble one document's text for classification.

    The FIRST page carries the identifying signal -- letterhead, title, header block -- so
    it dominates; later pages contribute a little context without swamping it. Feeding the
    whole document instead makes a 40-page report's type decided by its appendices.
    """
    if not page_texts:
        return ""
    head = (page_texts[0] or "")[:head_chars]
    rest = " ".join((t or "")[:tail_chars] for t in page_texts[1:1 + tail_pages])
    return f"{head} {rest}".strip()


def _softmax(x: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = (x - x.max(axis=-1, keepdims=True)) / temp
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class TypeClassifier:
    """Zero-shot classifier over one or two independent taxonomy axes."""

    def __init__(self, encoder: TextEncoder | None = None,
                 form_taxonomy: dict | None = None, topic_taxonomy: dict | None = None,
                 min_margin_z: float = MIN_TYPE_MARGIN_Z):
        self.encoder = encoder or get_encoder()
        self.form_taxonomy = form_taxonomy or FORM_TAXONOMY
        self.topic_taxonomy = topic_taxonomy or TOPIC_TAXONOMY
        self.min_margin_z = min_margin_z
        self.form_names, self.form_proto = build_prototypes(self.form_taxonomy, self.encoder)
        self.topic_names, self.topic_proto = build_prototypes(self.topic_taxonomy, self.encoder)

    # -- core ----------------------------------------------------------------------
    def _assign(self, emb: np.ndarray, names: list[str], proto: np.ndarray,
                min_margin_z: float | None = None):
        if len(emb) == 0:
            return [], np.array([]), np.array([])
        thr = self.min_margin_z if min_margin_z is None else min_margin_z
        sims = emb @ proto.T

        # Standardise EACH DOCUMENT's scores across classes. This removes the
        # per-document offset (some texts are simply closer to everything) and puts every
        # document on a comparable scale, which is what makes one threshold work for all.
        z = (sims - sims.mean(1, keepdims=True)) / (sims.std(1, keepdims=True) + 1e-9)

        order = np.argsort(z, axis=1)
        top, second = order[:, -1], order[:, -2]
        rows = np.arange(len(z))
        margin = z[rows, top] - z[rows, second]
        prob = _softmax(z)[rows, top]

        # Abstaining beats guessing: a confidently wrong type is worse downstream than an
        # explicit "Unknown", and the brief asks for confidence, not bravado.
        labels = [names[t] if m >= thr else "Unknown" for t, m in zip(top, margin)]
        return labels, prob, margin

    def classify(self, texts: list[str], emb: np.ndarray | None = None) -> list[dict]:
        """Classify documents on both axes from ONE embedding per document."""
        if not texts and emb is None:
            return []
        if emb is None:
            emb = self.encoder.encode(texts, kind="passage")
        forms, fp, fm = self._assign(emb, self.form_names, self.form_proto)
        topics, tp, tm = self._assign(emb, self.topic_names, self.topic_proto)
        return [
            {"type": forms[i], "type_confidence": float(fp[i]),
             "type_margin": float(fm[i]),
             "topic": topics[i], "topic_confidence": float(tp[i]),
             "topic_margin": float(tm[i])}
            for i in range(len(forms))
        ]

    def classify_one(self, text: str) -> dict:
        out = self.classify([text])
        return out[0] if out else {"type": "Unknown", "type_confidence": 0.0,
                                   "type_margin": 0.0, "topic": "Unknown",
                                   "topic_confidence": 0.0, "topic_margin": 0.0}

    # -- diagnostics ---------------------------------------------------------------
    def prototype_separation(self) -> dict:
        """Inter-class prototype similarity -- the check that centring actually worked.

        If these numbers are high, every document scores nearly the same against every
        class and the argmax is close to arbitrary. Worth asserting rather than assuming,
        because the failure is silent.
        """
        out = {}
        for label, p in (("form", self.form_proto), ("topic", self.topic_proto)):
            s = p @ p.T
            off = s[~np.eye(len(s), dtype=bool)]
            out[label] = {"mean": round(float(off.mean()), 4),
                          "max": round(float(off.max()), 4),
                          "n_classes": len(p)}
        return out

    def size_bytes(self) -> int:
        return int(self.form_proto.nbytes + self.topic_proto.nbytes)


def load_taxonomy(path: str | Path) -> dict:
    """Load a taxonomy override from JSON.

    This is the whole point of the zero-shot design: when the real label set turns out to
    be different, it is a JSON file, not a training run.
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))
