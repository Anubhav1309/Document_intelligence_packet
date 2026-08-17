"""Chunking: the bridge from structure to retrieval.

Chunking is the highest-leverage decision in the whole system, because it sets a ceiling
Stage 3 cannot exceed. If the answer to a query is split across two chunks, no retriever can
return it intact; if a chunk contains six unrelated topics, its embedding is the average of
six things and matches none of them well.

### The strategy: pack in reading order, cut at top-level section starts

1. Flatten the section tree back into reading order, carrying each block's heading path.
2. Accumulate blocks into a chunk until either the token budget is reached **or** a *top-level*
   heading starts (level <= `section_break_level`, default 1). A top-level section start is an
   author-declared topic boundary and the cheapest correct place to cut; a subsection start
   usually is not, and cutting at every one fragments the index.
3. **Headings are kept inside the chunk text**, not only in the metadata. "Payment terms" is
   the strongest lexical anchor in the paragraph that follows it, and a retriever that never
   sees it is throwing away the author's own summary of the passage.
4. **A table is never split, but it is not isolated either.** Splitting one loses the header row
   from its second half, where the column meaning lives. Giving each table a chunk of its own
   also forces a flush before and after it -- see the measurement below.
5. Every chunk also carries its heading path as structured metadata (see
   `Chunk.context_header`), which is prepended at embedding time. "Total due EUR 13,840.86"
   is unretrievable alone; "Invoice 2024-0781 > Line items > Total due EUR 13,840.86" is not.

### Two defaults that were measured, not assumed

Both were originally the other way round, and retrieval on the development split changed them.

**Table isolation, removed.** Isolating tables produced a mean chunk of 47 tokens against a
220-token budget: an invoice with two tables cannot yield fewer than three chunks, however short
it is. Packing tables instead (never splitting them) moved chunk-level R@1 from **0.589 to
0.728** and MRR from **0.679 to 0.818**.

**Section break level, 2 -> 1.** Cutting at every level-2 heading over-fragmented short
documents. Measured R@1: 0.728 at level 2, **0.740 at level 1**, 0.766 at level 0 (no heading
cuts at all).

Level 0 measures best and is *not* shipped, on purpose. No document in the development corpus
exceeds the token budget, so level 0 degenerates to exactly one chunk per document -- and with
one chunk per document there is nothing within a document for the retriever to get wrong, which
is what the 0.766 is measuring. That advantage disappears the moment a document is longer than
the budget, while the cost -- ignoring author-declared topic boundaries entirely -- does not.
Level 1 keeps the structural principle for a 0.026 R@1 difference that is roughly four queries
out of 158. The full comparison is in the Stage 3 report with this caveat attached.

### Overlap

Adjacent chunks *within a section* overlap by a configurable number of tokens, taken from the
end of the previous chunk. Overlap costs index size and duplicates evidence in results; it
buys robustness to a fact that happens to straddle a cut. The default is deliberately small
(48 tokens) because the section-aware cutting already puts most cuts at safe places -- large
overlaps are a way of compensating for naive fixed-size chunking, which this is not.

### Why not fixed-size or sentence-window chunking

Fixed-size character chunking is the standard baseline and is genuinely simpler. It cuts
mid-table and mid-sentence, and loses the heading path entirely. Both alternatives are
implemented (`chunk_fixed`) and measured against this one in the Stage 3 benchmark, so the
choice is a result rather than a preference.
"""

from __future__ import annotations

import re

from ..contracts import Block, Chunk, Section, StructuredDocument

TARGET_TOKENS = 220       # ~900 characters: comfortably inside e5's 512-token window
MAX_TOKENS = 400
OVERLAP_TOKENS = 48
MIN_TOKENS = 12           # below this a chunk is noise, not evidence

_WORD = re.compile(r"\S+")


def count_tokens(text: str) -> int:
    """Whitespace token count as a proxy for model tokens.

    Deliberately not the encoder's tokeniser. It is within ~30% for European prose, costs
    nothing, and makes chunk boundaries independent of which encoder is loaded -- so swapping
    the encoder does not silently re-chunk the corpus and invalidate a stored index.
    """
    return len(_WORD.findall(text or ""))


def _block_text(b: Block) -> str:
    if b.block_type == "table" and b.rows:
        return "\n".join(" | ".join(c for c in row if c) for row in b.rows)
    if b.block_type == "key_value" and b.key:
        return f"{b.key}: {b.value}"
    if b.block_type == "list_item":
        return f"{b.marker or '-'} {b.text}"
    return b.text


def _tail_overlap(text: str, n_tokens: int) -> str:
    if n_tokens <= 0:
        return ""
    words = _WORD.findall(text)
    return " ".join(words[-n_tokens:]) if words else ""


def _reading_order(sections: list[Section]):
    """Flatten the section tree back to reading order.

    Yields (heading_path, heading_text_or_None, level, block). A heading is yielded once, as
    its own item with `block=None`, so the packer can both write it into the chunk text and
    decide whether it is a cut point -- two jobs that need the heading before its blocks.
    """
    def walk(secs, path):
        for s in secs:
            p = path + ([s.heading] if s.heading else [])
            if s.heading:
                yield p, s.heading, s.level, None
            for b in s.blocks:
                yield p, None, s.level, b
            yield from walk(s.children, p)
    yield from walk(sections, [])


def chunk_document(doc: StructuredDocument, target_tokens: int = TARGET_TOKENS,
                   max_tokens: int = MAX_TOKENS, overlap_tokens: int = OVERLAP_TOKENS,
                   min_tokens: int = MIN_TOKENS,
                   section_break_level: int = 1,
                   merge_undersized: bool = True,
                   isolate_tables: bool = False) -> list[Chunk]:
    """Structure-aware chunking of one structured document.

    `isolate_tables` controls whether a table gets a chunk to itself (True) or is packed into the
    running chunk like any other block, never split (False, the default). Both preserve the grid;
    see the measurement in the Stage 3 report for why the packing variant is shipped.
    """
    chunks: list[Chunk] = []
    order = 0
    buf: list[str] = []
    buf_pages: set[int] = set()
    buf_types: list[str] = []
    buf_path: list[str] = []
    buf_tokens = 0
    carry = ""

    def emit(force_path: list[str] | None = None, atomic: str | None = None,
             atomic_page: int | None = None, atomic_type: str | None = None):
        nonlocal order, buf, buf_pages, buf_types, buf_tokens, carry
        if atomic is not None:
            body, pages, types = atomic, {atomic_page}, [atomic_type]
            prefix = ""
        else:
            if not buf:
                return
            body = "\n".join(t for t in buf if t).strip()
            pages, types = set(buf_pages), list(buf_types)
            prefix = carry
        if not body:
            buf, buf_pages, buf_types, buf_tokens = [], set(), [], 0
            return

        full = f"{prefix}\n{body}".strip() if prefix else body
        path = force_path if force_path is not None else list(buf_path)

        # A table chunk is never a merge target. Absorbing a stray paragraph into it would put
        # prose inside the grid, and the grid is the only thing that makes its numbers readable.
        can_absorb = bool(chunks) and "table" not in chunks[-1].block_types
        if count_tokens(full) < min_tokens and can_absorb:
            # Too small to stand alone: append to the previous chunk rather than creating a
            # fragment that will never be the best match for anything.
            prev = chunks[-1]
            prev.text = f"{prev.text}\n{body}".strip()
            prev.pages = sorted(set(prev.pages) | pages)
            prev.block_types = sorted(set(prev.block_types) | set(t for t in types if t))
            prev.n_chars = len(prev.text)
            prev.n_tokens = count_tokens(prev.text)
        else:
            order += 1
            chunks.append(Chunk(
                chunk_id=f"{doc.doc_id}::c{order:03d}",
                packet_id=doc.packet_id, doc_id=doc.doc_id, doc_type=doc.doc_type,
                text=full, pages=sorted(pages) or [doc.start_page],
                heading_path=[p for p in path if p],
                block_types=sorted(set(t for t in types if t)),
                n_chars=len(full), n_tokens=count_tokens(full), order=order,
            ))
        if atomic is None:
            carry = _tail_overlap(body, overlap_tokens)
            buf, buf_pages, buf_types, buf_tokens = [], set(), [], 0

    for path, heading, level, b in _reading_order(doc.sections):
        if heading is not None:
            # A major heading is a cut point; a minor one is written into the running chunk
            # so the text it introduces keeps its own label.
            if level <= section_break_level and buf:
                emit()
                carry = ""            # a topic changed: overlap would carry the wrong context
            if not buf:
                buf_path = list(path)
            buf.append(heading)
            buf_types.append("heading")
            buf_tokens += count_tokens(heading)
            continue

        if b.block_type in ("header", "footer", "page_number", "machine_readable"):
            continue
        text = _block_text(b)
        if not text.strip():
            continue
        n = count_tokens(text)

        # A table is INDIVISIBLE, which is not the same as isolated. Splitting one loses the
        # header row from its second half, where the column meaning lives -- so a table is never
        # cut. But giving every table a chunk of its own also forces a flush before and after it,
        # and on short business documents that dominates: measured mean chunk size 47 tokens
        # against a 220-token budget, because an invoice with two tables cannot produce fewer
        # than three chunks. So by default a table is packed into the running chunk like any
        # other block, and only starts a new one when it does not fit.
        oversized = n > max_tokens
        if oversized or (isolate_tables and b.block_type == "table"):
            emit()
            emit(force_path=list(path), atomic=text, atomic_page=b.page,
                 atomic_type=b.block_type)
            carry = ""
            continue

        if buf_tokens + n > target_tokens and buf:
            emit()
        if not buf:
            buf_path = list(path)
        buf.append(text)
        buf_pages.add(b.page)
        buf_types.append(b.block_type)
        buf_tokens += n

    emit()
    return _merge_undersized(chunks, target_tokens) if merge_undersized else chunks


def _merge_undersized(chunks: list[Chunk], target_tokens: int) -> list[Chunk]:
    """Greedily merge adjacent chunks while the result stays within budget.

    Cutting at every major heading and before every table is right for a long report and
    wrong for a two-page invoice, where it yields one chunk per heading -- an "Acme Industrial
    BV / 156 Industrieweg" chunk of six tokens that will never be the best match for anything
    and still costs an embedding and an index entry.

    This pass only ever merges *within* the budget, so it cannot create an oversized chunk,
    and it never merges a table into prose (a table's value is its intact grid). The heading
    path of the first chunk is kept, and the merged chunk's `heading_path` therefore names
    where it starts rather than everything it covers -- the honest reading, since a merged
    chunk genuinely spans more than one heading.
    """
    if len(chunks) < 2:
        return chunks
    out: list[Chunk] = []
    for c in chunks:
        prev = out[-1] if out else None
        is_table = "table" in c.block_types
        prev_is_table = bool(prev and "table" in prev.block_types)
        if (prev is not None and not is_table and not prev_is_table
                and prev.n_tokens + c.n_tokens <= target_tokens):
            prev.text = f"{prev.text}\n{c.text}".strip()
            prev.pages = sorted(set(prev.pages) | set(c.pages))
            prev.block_types = sorted(set(prev.block_types) | set(c.block_types))
            prev.n_chars = len(prev.text)
            prev.n_tokens = count_tokens(prev.text)
            continue
        out.append(c)
    for i, c in enumerate(out, start=1):
        c.order = i
        c.chunk_id = f"{c.doc_id}::c{i:03d}"
    return out


def chunk_fixed(doc: StructuredDocument, target_tokens: int = TARGET_TOKENS,
                overlap_tokens: int = OVERLAP_TOKENS) -> list[Chunk]:
    """Fixed-size sliding-window chunking, ignoring structure.

    The baseline the structure-aware strategy is measured against in the Stage 3 benchmark.
    It keeps page attribution (so results stay comparable) but has no heading path and cuts
    wherever the budget runs out.
    """
    words: list[tuple[str, int]] = []
    for b in doc.blocks:
        if b.block_type in ("header", "footer", "page_number", "machine_readable"):
            continue
        for w in _WORD.findall(_block_text(b)):
            words.append((w, b.page))

    chunks: list[Chunk] = []
    step = max(1, target_tokens - overlap_tokens)
    order = 0
    for start in range(0, max(len(words), 1), step):
        window = words[start:start + target_tokens]
        if not window:
            break
        order += 1
        text = " ".join(w for w, _ in window)
        chunks.append(Chunk(
            chunk_id=f"{doc.doc_id}::f{order:03d}",
            packet_id=doc.packet_id, doc_id=doc.doc_id, doc_type=doc.doc_type,
            text=text, pages=sorted({p for _, p in window}),
            heading_path=[], block_types=["fixed"],
            n_chars=len(text), n_tokens=len(window), order=order,
        ))
        if start + target_tokens >= len(words):
            break
    return chunks


CHUNKERS = {"structured": chunk_document, "fixed": chunk_fixed}


def chunk_stats(chunks: list[Chunk]) -> dict:
    """Distributional health of a chunk set.

    Reported in the Stage 2 benchmark because the failure modes are visible here before they
    are visible in retrieval scores: a long tail of 5-token chunks means the block classifier
    is fragmenting, and a mean at the budget ceiling means sections are not being found.
    """
    if not chunks:
        return {"n_chunks": 0}
    import statistics
    tk = [c.n_tokens for c in chunks]
    return {
        "n_chunks": len(chunks),
        "tokens_mean": round(statistics.mean(tk), 1),
        "tokens_median": round(statistics.median(tk), 1),
        "tokens_min": min(tk),
        "tokens_max": max(tk),
        "tokens_p90": round(sorted(tk)[int(0.9 * (len(tk) - 1))], 1),
        "with_heading_path": round(sum(1 for c in chunks if c.heading_path) / len(chunks), 4),
        "multi_page": round(sum(1 for c in chunks if len(c.pages) > 1) / len(chunks), 4),
        "tiny_share": round(sum(1 for c in chunks if c.n_tokens < MIN_TOKENS) / len(chunks), 4),
    }
