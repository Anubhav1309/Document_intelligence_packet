"""Hand-built boundary signals, each independently scorable.

Every signal here is scored **as a standalone classifier** during development, so its real
contribution is visible before any model is trained -- and so it is clear which signals are
genuine structure and which are artefacts of one corpus.

The signals are deliberately grouped by how likely they are to *transfer* to an unseen
document mix, because that is the axis the hidden evaluation set moves along:

* **structural** -- printed page markers, geometry. Language- and domain-independent.
* **lexical** -- text length and overlap. Weakly domain-dependent.
* **semantic** -- embedding similarity between neighbouring pages. Broad but shallow.
* **corpus-specific** -- email header blocks, stamped archive IDs. Strong on one corpus,
  worthless or actively misleading on another. Isolated so an ablation can price them.
"""

from __future__ import annotations

import re

import numpy as np

# --------------------------------------------------------------------------------
# printed page numbers -- legitimate and language-independent
# --------------------------------------------------------------------------------
# A bare "X / Y" pattern cannot be used naively: it matches dates. "Sent: Mon 8/24/2020"
# parses as "page 8 of 24", producing impossible markers like "page 15 of 9". Two guards
# fix it: require 1 <= current <= total, and reject matches embedded in a longer
# digit/slash run.
#
# The useful signal is a **reset to 1**, or a break in the prev+1 sequence -- not the
# presence of a marker.

PAGE_PATTERNS = [
    re.compile(r"pagina\s*(\d{1,3})\s*(?:van|/)\s*(\d{1,3})", re.I),      # Dutch
    re.compile(r"page\s*(\d{1,3})\s*(?:of|/)\s*(\d{1,3})", re.I),         # English
    re.compile(r"seite\s*(\d{1,3})\s*(?:von|/)\s*(\d{1,3})", re.I),       # German
    re.compile(r"p[aá]gina\s*(\d{1,3})\s*(?:de|/)\s*(\d{1,3})", re.I),    # ES/PT
]
BARE_PATTERN = re.compile(r"(?<![\d/])(\d{1,3})\s*/\s*(\d{1,3})(?![\d/])")


def _valid(cur: int, tot: int) -> bool:
    return 1 <= cur <= tot <= 999


def find_page_number(text: str, tail_chars: int = 300, allow_bare: bool = False,
                     validate: bool = True):
    """Search the footer region for an 'X of Y' marker. Returns (current, total) or None.

    `allow_bare` defaults to False: the bare `2/7` form has a much worse false-positive
    rate against dates and fractions than the keyworded forms, and measured on OpenPSS it
    added coverage without adding accuracy.
    """
    if not isinstance(text, str) or not text:
        return None
    tail = text[-tail_chars:]
    for pat in PAGE_PATTERNS + ([BARE_PATTERN] if allow_bare else []):
        for m in pat.finditer(tail):
            cur, tot = int(m.group(1)), int(m.group(2))
            if not validate or _valid(cur, tot):
                return cur, tot
    return None


# --------------------------------------------------------------------------------
# stamped archive IDs -- leakage, not a feature
# --------------------------------------------------------------------------------
# Pages in some archival corpora (OpenPSS among them) carry a stamped numeric ID.
# Presence is uninformative, but a CHANGE between consecutive pages predicts boundaries
# almost perfectly -- because the release process stamped document identity onto the
# paper. That is the label written on the page, not a structural insight, so it is
# measured and then deliberately excluded from the shipped feature set.
#
# The guards reject two false-positive classes found by auditing disagreements: 8-digit
# date-shaped values (20200812) and single-repeated-digit OCR artefacts (3333333).

LEADING_ID = re.compile(r"^\s*(\d{5,9})\b")


def leading_id(t) -> str | None:
    if not isinstance(t, str):
        return None
    m = LEADING_ID.match(t)
    if not m:
        return None
    v = m.group(1)
    if len(v) == 8 and v.startswith(("19", "20")):   # 20200812 is a date
        return None
    if len(set(v)) == 1:                             # 3333333 is OCR noise
        return None
    return v


# --------------------------------------------------------------------------------
# email headers -- the domain artefact
# --------------------------------------------------------------------------------
# The strongest *content* signal on an email-heavy corpus, and the least transferable: an
# email-header detector scores near zero on invoices and passports. Measuring it
# explicitly turns a hidden liability into a reportable generalisation estimate.

EMAIL_HDR = re.compile(
    r"(?:^|\n|\s)(From|Van|To|Aan|Sent|Verzonden|Subject|Onderwerp|Cc|Bcc|Received)\s*:",
    re.I)


def email_header_score(t, head_chars: int = 500) -> int:
    """Count DISTINCT email header keys near the top of the page."""
    if not isinstance(t, str):
        return 0
    return len({m.group(1).lower() for m in EMAIL_HDR.finditer(t[:head_chars])})


# --------------------------------------------------------------------------------
# first-page cues -- transferable, and what the target taxonomy actually needs
# --------------------------------------------------------------------------------
# OpenPSS is email correspondence, so the signals that win there are email signals. The
# hidden set is business documents, whose first pages announce themselves differently: a
# document-type word in a large font near the top, a reference-number line, a salutation.
# These are cheap, multilingual, and cover the classes the brief names.

DOC_OPENER = re.compile(
    r"\b(invoice|factuur|rechnung|facture|receipt|kwitantie|"
    r"curriculum\s+vitae|resume|r[eé]sum[eé]|"
    r"passport|paspoort|identity\s+card|identiteitsbewijs|"
    r"purchase\s+order|bill\s+of\s+lading|packing\s+list|"
    r"statement\s+of\s+account|credit\s+note|creditnota|"
    r"agreement|contract|overeenkomst|"
    r"memorandum|memo|nota|"
    r"report|rapport|study|feasibility|"
    r"application\s+form|formulier|declaration|verklaring|"
    r"certificate|certificaat|policy\s+schedule)\b", re.I)

REF_LINE = re.compile(
    r"\b(invoice|document|reference|ref|order|our\s+ref|your\s+ref|policy|claim|"
    r"factuur|kenmerk|referentie|dossier)\s*(no\.?|number|nummer|#)?\s*[:.]?\s*"
    r"[A-Z0-9][A-Z0-9\-/]{3,}", re.I)

SALUTATION = re.compile(
    r"\b(dear\s+(sir|madam|mr|mrs|ms|dr)|geachte\s+(heer|mevrouw)|"
    r"sehr\s+geehrte|madame|monsieur|to\s+whom\s+it\s+may\s+concern)\b", re.I)

CLOSING = re.compile(
    r"\b(yours\s+(sincerely|faithfully)|kind\s+regards|best\s+regards|"
    r"met\s+vriendelijke\s+groet|hoogachtend|mit\s+freundlichen\s+gr)\b", re.I)


def first_page_cues(text: str, head_chars: int = 700) -> dict:
    """Signals that a page *opens* a document, and that the previous one *closed* one.

    The closing signal matters as much as the opening one: "Yours sincerely" near the
    bottom of page N is evidence about the boundary between N and N+1 even when page N+1
    itself looks unremarkable.
    """
    t = text or ""
    head = t[:head_chars]
    tail = t[-head_chars:]
    return {
        "opener": 1.0 if DOC_OPENER.search(head) else 0.0,
        "ref_line": 1.0 if REF_LINE.search(head) else 0.0,
        "salutation": 1.0 if SALUTATION.search(head) else 0.0,
        "prev_closing": 1.0 if CLOSING.search(tail) else 0.0,
    }


# --------------------------------------------------------------------------------
# lexical overlap -- the cheap proxy for embeddings
# --------------------------------------------------------------------------------

TOKEN_RE = re.compile(r"[a-zà-ÿ0-9]+", re.I)


def tokens(t) -> set[str]:
    return set(TOKEN_RE.findall(t.lower())) if isinstance(t, str) else set()


def jaccard(a: set, b: set) -> float:
    """Overlap between two pages' vocabularies. NaN when either side is empty --
    zero would be a lie (it asserts dissimilarity where there is no evidence), and
    the gradient-boosted model handles NaN natively as 'no information'."""
    if not a or not b:
        return float("nan")
    return len(a & b) / len(a | b)


# --------------------------------------------------------------------------------
# layout cues from Line geometry -- available on both extraction paths
# --------------------------------------------------------------------------------

def line_layout_cues(lines: list) -> dict:
    """Structural statistics from reconstructed lines rather than from pixels.

    These complement `ingest.layout` rather than duplicating it: pixel features describe
    where ink sits on the page, these describe how the *text* is organised. Both are
    language-independent, which is the property that makes them worth having.
    """
    if not lines:
        return {"n_lines": 0.0, "max_size": float("nan"), "body_size": float("nan"),
                "size_ratio": float("nan"), "bold_frac": float("nan"),
                "first_line_size_z": float("nan"), "mean_line_len": float("nan")}

    sizes = np.array([ln.size for ln in lines], float)
    body = float(np.median(sizes))
    mx = float(np.max(sizes))
    lens = np.array([len(ln.text) for ln in lines], float)
    return {
        "n_lines": float(len(lines)),
        "max_size": mx,
        "body_size": body,
        # A big headline relative to body text is the single most reliable "this page
        # starts something" cue in business documents.
        "size_ratio": mx / body if body > 0 else float("nan"),
        "bold_frac": float(np.mean([ln.bold for ln in lines])),
        "first_line_size_z": float((sizes[0] - sizes.mean()) / (sizes.std() + 1e-9)),
        "mean_line_len": float(lens.mean()),
    }
