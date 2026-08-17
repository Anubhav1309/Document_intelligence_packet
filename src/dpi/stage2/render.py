"""Rendering a `StructuredDocument`.

Two representations are produced from the same tree, because they serve different consumers
and the brief leaves the format open:

* **JSON** is canonical. Every block keeps its type, page, bbox and confidence, tables keep
  their cell grid, and nothing is lossy. This is what the pipeline stores and what Stage 3
  chunks from.
* **Markdown** is the human- and LLM-facing view. It is a *projection* of the JSON, not the
  storage format.

Why not make Markdown canonical: it cannot carry a page reference per block, and page
references are a hard requirement of Stage 3's output. Encoding them in HTML comments would
be a private format wearing Markdown's clothes. Why produce Markdown at all: it is the
format downstream language models read best, it is diffable, and it makes structure errors
visible at a glance -- a heading that should not be a heading is obvious in Markdown and
invisible in a JSON blob.
"""

from __future__ import annotations

from ..contracts import Block, Section, StructuredDocument


def _table_md(rows: list[list[str]]) -> str:
    """Render a cell grid as a GitHub pipe table.

    The first row is treated as a header only if it is not itself data-shaped. Getting this
    wrong is cosmetic in Markdown but not in retrieval: a header row demoted into the body
    loses the column names that make the numbers under them meaningful.
    """
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    norm = [list(r) + [""] * (width - len(r)) for r in rows]

    def esc(c: str) -> str:
        return c.replace("|", "\\|").strip()

    # Is the first row actually a header? The real question is whether it *differs* from the
    # rows below it -- that is what a header does. A field list ("Type / Type | P", "Code / Code
    # | NLD", ...) has a first row shaped exactly like every other, and promoting it to a header
    # both loses a field and tells the reader that the columns are named "Type / Type" and "P",
    # which is a false statement about the document.
    def shape(row: list[str]) -> tuple:
        # How many cells are filled, and which of them contain digits. Cell *length* was tried as
        # a third component and made the signature too sensitive -- "Passport No. /
        # Documentnummer" and "Code / Code" then looked like different kinds of row when they are
        # plainly the same kind. Digits are the discriminating feature: a header names columns
        # and a body row usually carries a value.
        return (sum(1 for c in row if c.strip()),
                tuple(any(ch.isdigit() for ch in c) for c in row))

    if len(norm) >= 3:
        rest = [shape(r) for r in norm[1:]]
        majority = max(set(rest), key=rest.count)
        looks_like_body = shape(norm[0]) == majority and rest.count(majority) >= len(rest) / 2
    else:
        # Too few rows to tell "different from the others" apart from noise; fall back to the
        # older, cruder signal -- a first row full of numbers is data, not column names.
        looks_like_body = sum(any(ch.isdigit() for ch in c) for c in norm[0]) > width / 2

    if looks_like_body:
        head = ["Field", "Value"] if width == 2 else [f"col{i + 1}" for i in range(width)]
        body = norm
    else:
        head = norm[0]
        body = norm[1:]

    out = ["| " + " | ".join(esc(c) for c in head) + " |",
           "|" + "|".join(["---"] * width) + "|"]
    for r in body:
        out.append("| " + " | ".join(esc(c) for c in r) + " |")
    return "\n".join(out)


def _block_md(b: Block) -> str:
    if b.block_type == "table" and b.rows:
        return _table_md(b.rows)
    if b.block_type == "list_item":
        # Preserve the original marker so an ordered list stays ordered. Rendering every list
        # item as "- " silently renumbers "1. / 2. / 3." into three identical bullets, which
        # matters when the text refers to "step 2".
        mk = (b.marker or "").rstrip()
        if mk and mk[0].isalnum():
            return f"{mk} {b.text}"
        return f"- {b.text}"
    if b.block_type == "key_value":
        return f"**{b.key}:** {b.value}"
    if b.block_type in ("footer", "page_number", "header", "machine_readable"):
        return ""
    return b.text


def _sections_md(sections: list[Section], out: list[str], base_level: int = 2,
                 suppress_heading: str | None = None):
    for s in sections:
        if s.heading and s.heading.strip() == (suppress_heading or "\0"):
            suppress_heading = None          # only the first occurrence is the title
        elif s.heading:
            level = min(6, base_level + max(0, s.level - 1))
            out.append(f"{'#' * level} {s.heading}")
            out.append("")
        grouped: list[str] = []
        for b in s.blocks:
            md = _block_md(b)
            if not md:
                continue
            # Consecutive list items become one list rather than a paragraph each.
            if md.startswith("- ") and grouped and grouped[-1].startswith("- "):
                grouped.append(md)
            else:
                if grouped:
                    out.append("\n".join(grouped) if grouped[0].startswith("- ")
                               else "\n\n".join(grouped))
                    out.append("")
                    grouped = []
                grouped.append(md)
        if grouped:
            out.append("\n".join(grouped) if grouped[0].startswith("- ")
                       else "\n\n".join(grouped))
            out.append("")
        _sections_md(s.children, out, base_level, suppress_heading)


def to_markdown(doc: StructuredDocument, front_matter: bool = True) -> str:
    """Render a structured document as Markdown with a YAML front-matter block.

    The front matter is where the machine-readable identity lives -- doc id, type, page
    range, extracted fields. It means a Markdown file dropped into any other tool still
    carries its provenance, which is what makes "which document and which page did this come
    from" answerable outside this codebase.
    """
    out: list[str] = []
    if front_matter:
        out.append("---")
        out.append(f"doc_id: {doc.doc_id}")
        out.append(f"packet_id: {doc.packet_id}")
        out.append(f"type: {doc.doc_type}")
        out.append(f"topic: {doc.topic}")
        out.append(f"pages: {doc.start_page}-{doc.end_page}")
        if doc.metadata:
            out.append("metadata:")
            for k, v in doc.metadata.items():
                sv = str(v).replace('"', "'")
                out.append(f'  {k}: "{sv}"')
        out.append("---")
        out.append("")

    title = (doc.title or doc.doc_type).strip()
    out.append(f"# {title}")
    out.append("")
    # The title text is also a heading in the section tree, so rendering both produces
    # "# INVOICE" followed by "## INVOICE". The duplicate is suppressed wherever it sits --
    # not only at the top -- because a letterhead heading often precedes the title block and
    # so the title is not always the first section.
    _sections_md(doc.sections, out, base_level=2, suppress_heading=title)

    # Collapse runs of blank lines that the recursive walk can leave behind.
    text, blank = [], 0
    for line in out:
        if line.strip() == "":
            blank += 1
            if blank > 1:
                continue
        else:
            blank = 0
        text.append(line)
    return "\n".join(text).rstrip() + "\n"


def to_plain_text(doc: StructuredDocument) -> str:
    """Structure-free text, used by the fidelity check in `metrics.py`."""
    parts = []
    for b in doc.blocks:
        if b.block_type in ("header", "footer", "page_number", "machine_readable"):
            continue
        # A list marker is part of the recovered content even though it is stored apart from the
        # body, so it belongs in the plain-text projection the fidelity check compares against.
        parts.append(f"{b.marker} {b.text}" if b.marker else b.text)
    return "\n".join(parts)
