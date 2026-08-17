"""Blocks -> a logical hierarchy, plus the metadata schema.

Two jobs:

1. **Hierarchy.** Turn a flat, reading-order block list into a tree of `Section`s using the
   heading levels found in `blocks.py`. Levels in real documents are not well-formed -- a
   document may jump from level 1 to level 3, or start with body text before any heading --
   so the assembly is tolerant by construction rather than assuming a valid outline.

2. **Metadata extraction.** Pull the small number of fields that make a document
   *identifiable* (its reference number, date, total, parties) into a flat dict.

### Why extract metadata at all when the text is already indexed

Because the questions that matter about a business document are usually about exactly these
fields, and they are exactly the fields that retrieve worst as free text. "Total due EUR
13,840.86" is three tokens of context in a 400-word page; a query for "how much is owed"
matches the payment-terms paragraph more strongly than the number itself. Promoting these
into typed metadata gives Stage 3 a second, precise route to them, and gives the caller
something to filter on.

The extractors are type-aware but never *require* the type to be correct: an invoice
extractor run over a resume finds nothing and returns nothing, so a Stage 1 misclassification
degrades the metadata rather than corrupting it.
"""

from __future__ import annotations

import re

from ..contracts import Block, Section

# --------------------------------------------------------------------------------
# hierarchy
# --------------------------------------------------------------------------------

_STRUCTURAL = ("header", "footer", "page_number", "machine_readable")


def build_hierarchy(blocks: list[Block], doc_prefix: str = "s") -> list[Section]:
    """Flat blocks -> a `Section` tree.

    Content appearing before the first heading is not discarded: it goes into an implicit
    preamble section. That content is often the most identifying part of the document (the
    letterhead, the invoice header block), so losing it to satisfy a tree invariant would be
    the wrong trade.
    """
    sections: list[Section] = []
    stack: list[Section] = []
    n = 0

    def new_section(heading: str, level: int, page: int) -> Section:
        nonlocal n
        n += 1
        return Section(section_id=f"{doc_prefix}{n:03d}", heading=heading, level=level,
                       page_start=page, page_end=page)

    def attach(sec: Section):
        while stack and stack[-1].level >= sec.level:
            stack.pop()
        if stack:
            stack[-1].children.append(sec)
        else:
            sections.append(sec)
        stack.append(sec)

    for b in blocks:
        if b.block_type in _STRUCTURAL:
            # Running headers and page numbers belong to the page, not to the logical
            # document. Keeping them out of the tree keeps them out of every chunk.
            continue
        if b.block_type in ("title", "heading"):
            attach(new_section(b.text, max(1, b.level or 1), b.page))
            continue
        if not stack:
            attach(new_section("", 1, b.page))     # implicit preamble
        stack[-1].blocks.append(b)
        for s in stack:
            s.page_end = max(s.page_end, b.page)
    return sections


def flatten_sections(sections: list[Section]):
    """Depth-first walk yielding (section, heading_path)."""
    def walk(secs, path):
        for s in secs:
            p = path + ([s.heading] if s.heading else [])
            yield s, p
            yield from walk(s.children, p)
    yield from walk(sections, [])


# --------------------------------------------------------------------------------
# metadata extraction
# --------------------------------------------------------------------------------

AMOUNT = r"(?:EUR|USD|GBP|€|\$|£)?\s*(\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{2})?|\d+[.,]\d{2})"
DATE_ANY = re.compile(
    r"\b(\d{1,2}[\s./-](?:\d{1,2}|jan\w*|feb\w*|mar\w*|maa\w*|apr\w*|may|mei|jun\w*|"
    r"jul\w*|aug\w*|sep\w*|o[kc]t\w*|nov\w*|de[cz]\w*)[\s./-]\d{2,4})\b", re.I)

FIELD_PATTERNS = {
    # The captured reference must contain a digit. Without that guard an "INVOICE" title line
    # immediately followed by "Invoice number:" captures the literal word "Invoice" -- a
    # plausible-looking value that is silently wrong, which is the worst kind of wrong.
    "invoice_number": re.compile(
        r"\b(?:invoice|factuur|rechnung)\s*(?:no\.?|number|nummer|#)?\s*[:.]?\s*"
        r"([A-Z0-9\-/]*\d[A-Z0-9\-/]*)", re.I),
    "total_amount": re.compile(
        r"\b(?:total\s*(?:due|amount|incl[^\s]*)?|totaal(?:\s*te\s*betalen)?|"
        r"gesamt(?:betrag)?|amount\s*due|balance\s*due)\b[^\n\d]{0,20}" + AMOUNT, re.I),
    "vat_amount": re.compile(r"\b(?:vat|btw|mwst|tax)\b[^\n\d]{0,12}(?:\d{1,2}\s*%)?"
                             r"[^\n\d]{0,12}" + AMOUNT, re.I),
    "iban": re.compile(r"\b([A-Z]{2}\d{2}[A-Z0-9]{8,26})\b"),
    "due_date": re.compile(r"\b(?:due\s*date|payment\s*due|vervaldatum|"
                           r"f[aä]llig)\b\s*[:.]?\s*([^\n]{4,40})", re.I),
    "document_number": re.compile(
        r"\b(?:passport|document|reference|ref|our\s*ref|policy|claim|dossier|kenmerk)\s*"
        r"(?:no\.?|number|nummer|#)?\s*[:.]?\s*([A-Z0-9\-/]*\d[A-Z0-9\-/]{2,})", re.I),
    "date_of_birth": re.compile(r"\b(?:date\s*of\s*birth|geboortedatum|dob|geburtsdatum)"
                                r"\b[^\n]{0,20}?([0-9]{1,2}\s*[A-Z]{3,}\s*[0-9]{4}|"
                                r"[0-9]{1,2}[./-][0-9]{1,2}[./-][0-9]{2,4})", re.I),
    "expiry_date": re.compile(r"\b(?:date\s*of\s*expiry|geldig\s*tot|expiry|expires)"
                              r"\b[^\n]{0,20}?([0-9]{1,2}\s*[A-Z]{3,}\s*[0-9]{4}|"
                              r"[0-9]{1,2}[./-][0-9]{1,2}[./-][0-9]{2,4})", re.I),
    "nationality": re.compile(r"\bnationalit(?:y|eit)\b\s*[:/]?\s*(?:nationaliteit\s*)?"
                              r"([A-Z][A-Za-z ]{2,24})", re.I),
    "email": re.compile(r"\b([\w.+-]+@[\w-]+\.[\w.]{2,})\b"),
    "subject": re.compile(r"^\s*(?:subject|onderwerp|betreff|re)\s*:\s*(\S[^\n]{2,120})",
                          re.I | re.M),
}

# Which fields are worth looking for, given the predicted type. Running every pattern over
# every document produced noisy cross-type hits (a resume's phone number matching an IBAN
# shape), so the search is scoped -- but any type not listed falls back to the generic set
# rather than getting nothing.
TYPE_FIELDS = {
    "Invoice": ["invoice_number", "total_amount", "vat_amount", "iban", "due_date",
                "document_number"],
    "Passport": ["document_number", "date_of_birth", "expiry_date", "nationality"],
    "Email": ["subject", "email"],
    "Letter": ["document_number", "email", "subject"],
    "Memo": ["subject", "document_number"],
    "Form": ["document_number", "total_amount", "email"],
    "Resume": ["email"],
    "Report": ["document_number"],
    "Contract": ["document_number", "total_amount"],
}
GENERIC_FIELDS = ["document_number", "email", "subject", "total_amount"]


def extract_metadata(text: str, doc_type: str = "Unknown",
                     blocks: list[Block] | None = None) -> dict:
    """Pull identifying fields out of a document's text.

    Key/value blocks found by the layout analysis are consulted first: a form or a passport
    states its fields explicitly and reading them off the layout is exact, where a regex over
    flowing text is a guess. Regexes then fill whatever the layout did not label.
    """
    out: dict[str, str] = {}

    if blocks:
        for b in blocks:
            if b.block_type == "key_value" and b.key and b.value:
                key = re.sub(r"[^a-z0-9]+", "_", b.key.lower()).strip("_")
                if key and key not in out:
                    out[f"kv_{key}"] = b.value

    fields = TYPE_FIELDS.get(doc_type, GENERIC_FIELDS)
    for name in fields:
        pat = FIELD_PATTERNS.get(name)
        if not pat:
            continue
        m = pat.search(text)
        if m:
            out[name] = m.group(1).strip()

    d = DATE_ANY.search(text or "")
    if d:
        out["first_date_mentioned"] = d.group(1).strip()
    return out


def infer_title(blocks: list[Block], fallback: str = "") -> str:
    """A document's display title.

    Preference order: an explicit `title` block, then the first heading, then the first
    non-trivial line. The first line of a letter is the letterhead, which is a perfectly
    good title; the first line of an email is "From: ...", which is not -- so a line that
    looks like a key/value pair is skipped when better evidence exists.
    """
    for b in blocks:
        if b.block_type == "title":
            return b.text.strip()
    for b in blocks:
        if b.block_type == "heading":
            return b.text.strip()
    for b in blocks:
        if b.block_type in ("paragraph", "key_value") and len(b.text.strip()) > 3:
            return b.text.strip()[:120]
    return fallback
