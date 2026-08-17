"""Lines -> semantic blocks. The layout-analysis half of Stage 2.

A PDF has no notion of a paragraph, a heading or a table. It has glyphs at coordinates.
Everything Stage 2 produces is therefore *inferred*, and the quality of the inference is
what decides whether Stage 3 can retrieve anything useful.

### The approach, and what was rejected

**Chosen: geometric + typographic rules over the `Line` primitive.**
Font size relative to the page's own body size, boldness, vertical gaps, indentation,
x-alignment across consecutive lines, and a small set of multilingual lexical patterns.

**Rejected: a layout-detection model (LayoutLMv3, DiT, Detectron-based DocLayNet).**
These are genuinely better at magazine-style and multi-column layouts. Three reasons they
lose here:

1. *Cost.* A ~200 MB model and 100-300 ms/page on CPU, against ~1 ms/page for these rules,
   for the same downstream retrieval outcome on business documents. The brief explicitly
   prefers the cheaper solution at comparable quality.
2. *Input mismatch.* They consume page images. Half the value of the ingestion layer is that
   born-digital pages never need rendering at full resolution, and forcing a vision model
   back into the path throws that away.
3. *They do not remove the need for this code.* A region detector labels boxes; the text
   still has to be read out of them in order and assembled into a hierarchy. That assembly
   is most of this module.

The honest cost of the choice is recorded in the Stage 2 benchmark: these rules degrade on
multi-column layouts, which is their principal failure mode.

### Why size is always *relative*

A 12 pt line is body text in a report and a heading in a dense form. Worse, the two
extraction paths report size on different scales -- pdfium reports the font size, tesseract
reports measured ink height (~0.7x of it). Every threshold here is therefore expressed as a
ratio to the page's own body size, which makes the rules identical for native and OCR input.
"""

from __future__ import annotations

import re
import statistics

from ..contracts import Block, Line

# --- thresholds, all relative -----------------------------------------------------
HEADING_SIZE_RATIO = 1.15     # >= this multiple of body size is heading-sized
TITLE_SIZE_RATIO = 1.6        # >= this, and near the page top, is a title
MAX_HEADING_WORDS = 18        # a heading is short; a long line is a paragraph
PARA_GAP_RATIO = 0.75         # vertical gap > this * line pitch starts a new block
COLUMN_TOL = 0.02             # normalised x tolerance when matching table columns
MIN_TABLE_ROWS = 2
HEADER_ZONE = 0.07            # top 7% of the page
FOOTER_ZONE = 0.90            # bottom 10%
# A line that is *only* a page number is treated as one anywhere below this, because
# generators place them anywhere from 0.90 to 0.97 down the page and a hard zone boundary
# leaks them into the last paragraph of every page.
PAGE_NUMBER_ZONE = 0.85

LIST_MARKER = re.compile(
    r"^\s*(?:[-•·*•●⁃∙]|\(?\d{1,2}[.)]|[a-z][.)]|[ivxlc]{1,4}[.)])\s+",
    re.I)
# A numbered heading ("3.1 Findings") -- distinguishable from a numbered list item by
# having no sentence-ending punctuation and being short.
NUM_HEADING = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s+(\S.*)$")
KEY_VALUE = re.compile(r"^\s*([A-Z][^:]{1,60}?)\s*:\s*(\S.*)$")
PAGE_NUMBER_LINE = re.compile(
    r"^\s*(?:page|pagina|seite|p[aá]gina|p\.)?\s*\d{1,4}"
    r"(?:\s*(?:of|van|/|von|de)\s*\d{1,4})?\s*$", re.I)
SECTION_WORD = re.compile(
    r"^\s*(section|chapter|part|appendix|annex|schedule|article|clause|"
    r"hoofdstuk|paragraaf|bijlage|artikel|deel|abschnitt|anlage)\b", re.I)
SENTENCE_END = re.compile(r"[.!?;:,]\s*$")
# The machine-readable zone of a passport or ID card: a long run of capitals, digits and the
# filler character '<'. It duplicates the fields printed above it, so it carries no information
# a reader needs -- but it is dense with digits and date-like substrings, which makes it a strong
# attractor for identifier and date queries. Observed: it outranked "Date of expiry | 12 JUN 2029"
# for the query "when does the passport expire". Classified so it can be excluded from chunks
# while still being preserved in the block list.
MRZ_LINE = re.compile(r"^[A-Z0-9<]{18,}$")


def _is_machine_readable(text: str) -> bool:
    t = text.replace(" ", "")
    if len(t) < 18 or not MRZ_LINE.match(t):
        return False
    # Require filler characters or an implausible density of digits: a genuine all-caps heading
    # ("KINGDOMOFTHENETHERLANDS") also matches the character class, and demoting a heading to
    # noise would be a worse error than missing an MRZ line.
    fillers = t.count("<")
    digits = sum(c.isdigit() for c in t)
    return fillers >= 3 or digits >= len(t) * 0.4


def _body_size(lines: list[Line]) -> float:
    """The page's own body text size: the most common size, weighted by characters.

    Weighting by characters rather than by line count is what makes this robust. A form can
    have more heading lines than body lines, so an unweighted mode picks the heading size as
    "body" and then nothing is a heading. Characters are a proxy for how much of the page a
    size actually covers.
    """
    if not lines:
        return 0.0
    weights: dict[float, int] = {}
    for ln in lines:
        key = round(ln.size, 4)
        weights[key] = weights.get(key, 0) + max(len(ln.text), 1)
    return max(weights.items(), key=lambda kv: kv[1])[0]


def _line_pitch(lines: list[Line]) -> float:
    """Typical baseline-to-baseline distance, used to judge whether a gap is a paragraph
    break. Median of observed gaps, which is robust to the large gaps between sections."""
    if len(lines) < 2:
        return 0.02
    gaps = [b.y0 - a.y0 for a, b in zip(lines, lines[1:]) if 0 < (b.y0 - a.y0) < 0.2]
    return statistics.median(gaps) if gaps else 0.02


def _is_heading_like(ln: Line, body: float, page_top: bool) -> tuple[bool, int]:
    """(is a heading, level). Level 0 means 'not a heading'.

    Evidence is combined rather than required: a heading in a real document may be larger,
    bold, capitalised, numbered, or a known section word, and rarely all five. Requiring a
    size increase alone misses every bold-but-same-size heading, which is the commonest form
    in business correspondence.
    """
    text = ln.text.strip()
    if not text:
        return False, 0
    words = text.split()
    if len(words) > MAX_HEADING_WORDS:
        return False, 0
    # A line ending in a comma or a full stop is prose, whatever its size. This single
    # guard removes most of the false positives from large first lines of paragraphs.
    if SENTENCE_END.search(text) and not SECTION_WORD.match(text):
        return False, 0

    ratio = ln.size / body if body > 0 else 1.0
    letters = [c for c in text if c.isalpha()]
    caps_ratio = (sum(c.isupper() for c in letters) / len(letters)) if letters else 0.0

    score = 0.0
    if ratio >= TITLE_SIZE_RATIO:
        score += 3.0
    elif ratio >= HEADING_SIZE_RATIO:
        score += 2.0
    if ln.bold >= 0.6:
        score += 1.5
    if caps_ratio > 0.85 and len(text) > 3:
        score += 1.0
    if NUM_HEADING.match(text):
        score += 1.0
    if SECTION_WORD.match(text):
        score += 1.5
    if len(words) <= 6:
        score += 0.5

    if score < 2.0:
        return False, 0

    # Level from the size ratio, so a document's own typography decides the hierarchy
    # rather than an absolute table of point sizes.
    if ratio >= TITLE_SIZE_RATIO and page_top:
        level = 1
    elif ratio >= TITLE_SIZE_RATIO:
        level = 2
    elif ratio >= 1.3:
        level = 2
    elif ratio >= HEADING_SIZE_RATIO:
        level = 3
    else:
        level = 4              # bold or capitalised at body size: a run-in heading
    m = NUM_HEADING.match(text)
    if m:
        # "3.1.2" is unambiguous about depth; trust it over the font size.
        level = min(6, len(m.group(1).split(".")) + 1)
    return True, level


def _detect_table_rows(lines: list[Line]) -> list[list[int]]:
    """Find runs of consecutive lines that share column positions.

    This is the only reliable table evidence a PDF offers: there is no table object, so a
    table *is* a set of lines whose text segments start at the same x offsets. Two or more
    consecutive multi-segment lines whose segment starts agree within a tolerance are
    treated as a table.

    Deliberately conservative. A false table wrecks the text of a paragraph it swallows,
    while a missed table degrades to a set of ordinary lines that still retrieve on their
    content -- an asymmetry that argues for requiring agreement rather than guessing.
    """
    runs: list[list[int]] = []
    current: list[int] = []
    prev_cols: list[float] | None = None

    for i, ln in enumerate(lines):
        cols = [s[0] for s in ln.segments]
        multi = len(cols) >= 2
        if multi and prev_cols is not None and len(cols) >= 2:
            shared = sum(1 for c in cols
                         if any(abs(c - p) <= COLUMN_TOL for p in prev_cols))
            # Require most columns to line up, not just one: a paragraph line that happens
            # to have one wide internal gap would otherwise chain onto a real table.
            aligned = shared >= max(2, min(len(cols), len(prev_cols)) - 1)
        else:
            aligned = False

        if multi and aligned:
            if not current:
                current = [i - 1, i]
            else:
                current.append(i)
        else:
            if len(current) >= MIN_TABLE_ROWS:
                runs.append(current)
            current = []
        prev_cols = cols if multi else None

    if len(current) >= MIN_TABLE_ROWS:
        runs.append(current)
    return runs


def _table_from_lines(rows: list[Line]) -> list[list[str]]:
    """Snap segments onto a shared column grid.

    Rows can have gaps -- a subtotal row has a label and an amount but no quantity -- so
    cells are assigned to the nearest column centre rather than by position in the row.
    Positional assignment would shift the amount into the quantity column and silently
    corrupt every number in the table.
    """
    centres: list[float] = []
    for ln in rows:
        for x0, x1, _ in ln.segments:
            c = x0
            if not any(abs(c - e) <= COLUMN_TOL for e in centres):
                centres.append(c)
    centres.sort()

    out = []
    for ln in rows:
        cells = [""] * len(centres)
        for x0, _, txt in ln.segments:
            j = min(range(len(centres)), key=lambda k: abs(centres[k] - x0))
            cells[j] = (cells[j] + " " + txt).strip() if cells[j] else txt
        out.append(cells)
    return out


def page_blocks(lines: list[Line], page_no: int, block_prefix: str = "b",
                body_size: float | None = None) -> list[Block]:
    """One page's lines -> semantic blocks, in reading order.

    Order of operations matters: tables are detected before paragraphs are merged, because
    merging would destroy the per-line segment structure the table detector reads. Headers
    and footers are classified before anything else, because a running header repeated on
    every page would otherwise be merged into the first paragraph of each one and pollute
    every chunk.
    """
    if not lines:
        return []

    lines = sorted(lines, key=lambda ln: (round(ln.y0, 4), ln.x0))
    # A document-level body size is passed in when available. Computing it per page makes
    # heading LEVELS inconsistent across a document: a 13 pt heading on a page of 11 pt body
    # text and a 14 pt heading on a page whose body is also 11 pt should be the same level,
    # but a page whose body happens to be 10 pt would rank its 13 pt heading higher. The
    # per-page value remains the fallback for a page too sparse to estimate from.
    body = body_size if (body_size and len(lines) >= 3) else _body_size(lines)
    pitch = _line_pitch(lines)
    blocks: list[Block] = []
    n = 0

    def new_id() -> str:
        nonlocal n
        n += 1
        return f"{block_prefix}p{page_no}_{n:03d}"

    table_runs = _detect_table_rows(lines)
    in_table = {i: k for k, run in enumerate(table_runs) for i in run}

    i = 0
    para: list[Line] = []

    def flush_para():
        nonlocal para
        if not para:
            return
        text = " ".join(ln.text.strip() for ln in para).strip()
        if text:
            blocks.append(Block(
                block_id=new_id(), block_type="paragraph", text=text, page=page_no,
                bbox=(min(l.x0 for l in para), min(l.y0 for l in para),
                      max(l.x1 for l in para), max(l.y1 for l in para)),
            ))
        para = []

    while i < len(lines):
        ln = lines[i]
        text = ln.text.strip()

        if i in in_table:
            flush_para()
            run = table_runs[in_table[i]]
            rows = [lines[j] for j in run]
            grid = _table_from_lines(rows)
            blocks.append(Block(
                block_id=new_id(), block_type="table",
                text="\n".join(" | ".join(c for c in r if c) for r in grid),
                page=page_no, rows=grid,
                bbox=(min(l.x0 for l in rows), min(l.y0 for l in rows),
                      max(l.x1 for l in rows), max(l.y1 for l in rows)),
                confidence=0.8,
            ))
            i = run[-1] + 1
            continue

        if not text:
            i += 1
            continue

        # Running headers / footers / page numbers -- positional, so language-independent.
        if ln.y1 <= HEADER_ZONE and ln.size <= body * 1.05 and i == 0:
            flush_para()
            blocks.append(Block(block_id=new_id(), block_type="header", text=text,
                                page=page_no, bbox=(ln.x0, ln.y0, ln.x1, ln.y1)))
            i += 1
            continue
        if ln.y0 >= PAGE_NUMBER_ZONE and PAGE_NUMBER_LINE.match(text):
            flush_para()
            blocks.append(Block(block_id=new_id(), block_type="page_number", text=text,
                                page=page_no, bbox=(ln.x0, ln.y0, ln.x1, ln.y1)))
            i += 1
            continue
        if ln.y0 >= FOOTER_ZONE:
            flush_para()
            blocks.append(Block(block_id=new_id(), block_type="footer", text=text,
                                page=page_no, bbox=(ln.x0, ln.y0, ln.x1, ln.y1)))
            i += 1
            continue

        if _is_machine_readable(text):
            flush_para()
            blocks.append(Block(block_id=new_id(), block_type="machine_readable",
                                text=text, page=page_no,
                                bbox=(ln.x0, ln.y0, ln.x1, ln.y1)))
            i += 1
            continue

        is_head, level = _is_heading_like(ln, body, page_top=ln.y0 < 0.25)
        if is_head:
            flush_para()
            btype = "title" if (level == 1 and not any(
                b.block_type == "title" for b in blocks)) else "heading"
            blocks.append(Block(block_id=new_id(), block_type=btype, text=text,
                                page=page_no, level=level,
                                bbox=(ln.x0, ln.y0, ln.x1, ln.y1)))
            i += 1
            continue

        m_list = LIST_MARKER.match(text)
        if m_list:
            flush_para()
            blocks.append(Block(block_id=new_id(), block_type="list_item",
                                text=LIST_MARKER.sub("", text).strip(), page=page_no,
                                marker=m_list.group(0).strip(),
                                bbox=(ln.x0, ln.y0, ln.x1, ln.y1)))
            i += 1
            continue

        kv = KEY_VALUE.match(text)
        # A key/value line is only meaningful when the value is short. "Subject: the long
        # discussion we had about..." is prose that happens to contain a colon.
        if kv and len(kv.group(2).split()) <= 12 and len(ln.segments) <= 3:
            flush_para()
            blocks.append(Block(block_id=new_id(), block_type="key_value", text=text,
                                page=page_no, key=kv.group(1).strip(),
                                value=kv.group(2).strip(),
                                bbox=(ln.x0, ln.y0, ln.x1, ln.y1)))
            i += 1
            continue

        # Ordinary text: accumulate into a paragraph until a vertical gap, a size change or
        # a structural line breaks it.
        if para:
            gap = ln.y0 - para[-1].y0
            if gap > pitch * (1.0 + PARA_GAP_RATIO) or abs(ln.size - para[-1].size) > 1e-6:
                flush_para()
        para.append(ln)
        i += 1

    flush_para()
    return blocks


def document_blocks(pages: list[tuple[int, list[Line]]],
                    block_prefix: str = "b") -> list[Block]:
    """Blocks for a whole document, page by page, in reading order.

    The body text size is estimated once over the whole document and reused for every page,
    so heading levels are consistent document-wide rather than relative to whichever page a
    heading happens to sit on.
    """
    all_lines = [ln for _, lines in pages for ln in lines]
    doc_body = _body_size(all_lines)
    out: list[Block] = []
    for page_no, lines in pages:
        out.extend(page_blocks(lines, page_no, block_prefix, body_size=doc_body))
    return out
