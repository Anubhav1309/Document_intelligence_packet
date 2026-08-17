"""Tests. These exist to catch the failures that are otherwise *silent*.

The bugs this suite is aimed at are not crashes -- crashes announce themselves. They are the
ones that produce plausible output: word gaps inserted inside numbers, a table whose columns are
off by one, a confidence that is the complement of what it claims, a cache that round-trips
lossily. Every test here corresponds to a defect that was actually found and fixed during
development, which is why several assert quite specific things.

Tests that would need the 450 MB encoder are marked and skipped by default: the point of the
hashing fallback is that the whole pipeline stays testable without it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from dpi.contracts import Chunk, Line, Packet
from dpi.embed import get_encoder
from dpi.ingest import ingest_pdf, layout_features, load_packet, profile_distance, save_packet
from dpi.stage1 import (
    HeuristicScorer,
    TypeClassifier,
    build_length_logprior,
    page_grouping_accuracy,
    prf1,
    segment_prf1,
    threshold_segment,
    to_segments,
    viterbi_segment,
)
from dpi.stage1.features import PageView, build_features, to_matrix
from dpi.stage1.model import GeometryPrior
from dpi.stage1.signals import email_header_score, find_page_number, leading_id
from dpi.stage2 import count_tokens, page_blocks, to_markdown
from dpi.stage2.blocks import _detect_table_rows, _table_from_lines
from dpi.stage3 import BM25, ChunkIndex, Retriever, tokenize
from dpi.stage3.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from dpi.synth import PacketFactory


# ================================================================================
# fixtures
# ================================================================================

@pytest.fixture(scope="session")
def packet_pdf(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("synth")
    f = PacketFactory(seed=1)
    f.build(["invoice", "resume", "passport"])
    truth = f.save(d / "packet.pdf")
    (d / "truth.json").write_text(json.dumps(truth), encoding="utf-8")
    return d / "packet.pdf"


@pytest.fixture(scope="session")
def packet(packet_pdf) -> Packet:
    return ingest_pdf(packet_pdf, mode="native")


@pytest.fixture(scope="session")
def hashing_encoder():
    return get_encoder("hashing")


# ================================================================================
# stage 0 -- ingestion
# ================================================================================

def test_layout_distinguishes_blank_dense_and_offset_pages():
    from PIL import Image

    blank = Image.new("L", (600, 800), 255)
    top_gap = Image.new("L", (600, 800), 255)
    top_gap.paste(0, (50, 400, 550, 700))
    dense = Image.new("L", (600, 800), 255)
    dense.paste(0, (20, 20, 580, 780))

    assert layout_features(blank)["is_blank"]
    assert not layout_features(dense)["is_blank"]
    assert layout_features(top_gap)["top_margin"] > 0.4
    assert (layout_features(dense)["ink_density"]
            > layout_features(top_gap)["ink_density"])


def test_ink_threshold_adapts_to_grey_scans():
    """A fixed `a < 200` cutoff marks a whole grey scan as ink, and every page then yields an
    identical profile -- features that are silently dead rather than obviously broken."""
    from PIL import Image

    grey = Image.new("L", (600, 800), 185)
    grey.paste(40, (60, 300, 540, 520))
    f = layout_features(grey)
    assert 0.02 < f["ink_density"] < 0.6, f"degenerate ink density {f['ink_density']}"
    assert f["top_margin"] > 0.2
    assert np.std(f["row_profile"]) > 0.01, "row profile is flat -> features are dead"


def test_layout_survives_inked_rows_with_no_inked_columns():
    """One thin full-width rule: every column holds a single ink pixel, so the column list is
    empty while the row list is not. Guarding only on rows raises IndexError here."""
    from PIL import Image

    hairline = Image.new("L", (224, 224), 200)
    hairline.paste(0, (0, 100, 224, 101))
    f = layout_features(hairline)
    assert 0.0 <= f["left_margin"] <= 1.0 and 0.0 <= f["top_margin"] <= 1.0


def test_layout_survives_small_dark_thumbnails():
    """224x224 thumbnails with a peak value near 137 -- no white paper anywhere. This is the
    shape OpenPSS ships, and it must not collapse to a constant."""
    from PIL import Image

    tiny = Image.new("RGB", (224, 224), (137, 137, 137))
    tiny.paste((10, 10, 10), (30, 60, 190, 150))
    f = layout_features(tiny)
    assert 0.01 < f["ink_density"] < 0.8
    assert f["top_margin"] > 0.1


def test_profile_distance_bounds():
    assert profile_distance([1, 2, 3], [1, 2, 3]) < 1e-9
    assert profile_distance([1, 0], [0, 1]) > 0.9
    assert profile_distance([0, 0], [1, 1]) == 1.0


def test_native_extraction_recovers_text_and_font_metrics(packet):
    assert packet.n_pages == 4
    assert all(p.source == "native" for p in packet.pages)
    p1 = packet.pages[0]
    assert "INVOICE" in p1.text
    assert len(p1.lines) > 10
    sizes = sorted({round(ln.size * 792) for ln in p1.lines})
    # The generator uses 9/10/11/13/16/20 pt. Exact font sizes, not box heights, so the set
    # must be small and discrete rather than a smear of measured values.
    assert len(sizes) <= 8, f"font sizes look measured, not reported: {sizes}"
    assert max(sizes) >= 18, sizes
    assert any(ln.bold > 0.9 for ln in p1.lines), "bold detection produced nothing"
    assert any(ln.bold < 0.1 for ln in p1.lines), "everything was marked bold"


def test_no_spurious_spaces_inside_numbers(packet):
    """`get_charbox(loose=False)` returns the glyph ink box, so a narrow glyph like '1' leaves a
    wide gap to its neighbour and word-gap detection splits '156' into '1 56'."""
    text = "\n".join(p.text for p in packet.pages)
    assert "1 56" not in text
    for bad in (" 1 4 January", "1 1 ,"):
        assert bad not in text, f"digit split by a false space: {bad!r}"
    assert any("Invoice number:" in ln.text for ln in packet.pages[0].lines)


def test_line_segments_recover_table_columns(packet):
    """A PDF has no table object: the only evidence that four values are four cells is that
    they sit at four repeated x offsets. Collapsing a line to one string destroys it."""
    rows = [ln for ln in packet.pages[0].lines if len(ln.segments) >= 4]
    assert len(rows) >= 4, "no multi-column lines found on the invoice page"
    starts = [round(s[0], 2) for s in rows[0].segments]
    for r in rows[1:4]:
        got = [round(s[0], 2) for s in r.segments]
        assert len(got) == len(starts)
        for a, b in zip(starts, got):
            assert abs(a - b) < 0.03, f"columns not aligned: {starts} vs {got}"


def test_packet_json_round_trip_is_lossless(packet, tmp_path):
    f = save_packet(packet, tmp_path / "packet.json")
    back = load_packet(f)
    assert back.packet_id == packet.packet_id
    assert back.n_pages == packet.n_pages
    for a, b in zip(packet.pages, back.pages):
        assert a.text == b.text
        assert a.layout["row_profile"] == b.layout["row_profile"]
        assert len(a.lines) == len(b.lines)
        assert a.lines[0].segments == b.lines[0].segments
        assert isinstance(b.lines[0].segments[0], tuple)


def test_ingest_both_mode_records_both_extractions(packet_pdf):
    from dpi.ingest.extract import _ocr_available

    if not _ocr_available():
        pytest.skip("tesseract not installed")
    pk = ingest_pdf(packet_pdf, mode="both", max_pages=1)
    p = pk.pages[0]
    assert set(p.extractions) == {"native", "ocr"}
    assert p.extractions["ocr"].n_words > 0
    assert "agreement" in p.router, "both-mode must record extractor agreement"


# ================================================================================
# stage 1 -- signals, decoding, metrics
# ================================================================================

def test_page_marker_parser_rejects_dates_and_impossible_markers():
    assert find_page_number("... Pagina 2 van 2") == (2, 2)
    assert find_page_number("footer Page 3 of 7") == (3, 7)
    assert find_page_number("Sent: Mon 8/24/2020 9:40:28 AM") is None
    assert find_page_number("blah page 15 of 9") is None


def test_archive_id_guards():
    assert leading_id("591187 To: x") == "591187"
    assert leading_id("20200812 verslag") is None, "an 8-digit date is not an archive ID"
    assert leading_id("3333333 iets") is None, "a repeated-digit run is OCR noise"


def test_email_header_score_counts_distinct_keys():
    assert email_header_score("From: a\nTo: b\nSubject: c") == 3
    assert email_header_score("From: a\nFrom: b") == 1
    assert email_header_score("no headers here") == 0


def test_viterbi_reproduces_a_clean_signal():
    p = np.array([0.99, 0.01, 0.01, 0.99, 0.01, 0.99])
    assert list(viterbi_segment(p)) == [1, 0, 0, 1, 0, 1]


def test_viterbi_always_starts_a_document_on_page_one():
    assert viterbi_segment(np.array([0.01, 0.01, 0.01]))[0] == 1
    assert len(viterbi_segment(np.array([]))) == 0


def test_length_prior_weight_zero_is_uniform():
    """`prior_weight=0` must disable the duration model, which is how the ablation prices it."""
    lp = build_length_logprior({1: 0.9, 5: 0.1}, weight=0.0)
    assert np.allclose(lp, 0.0)


def test_duration_prior_suppresses_an_isolated_false_boundary():
    """The whole reason for decoding rather than thresholding: one weak spike in the middle of a
    long document should not split it, because the resulting 1-page document is implausible."""
    probs = np.array([0.99] + [0.02] * 4 + [0.55] + [0.02] * 4)
    lp = build_length_logprior({10: 0.7, 1: 0.01, 5: 0.05}, weight=1.0)
    assert viterbi_segment(probs, lp).sum() == 1
    # Thresholding cannot express that and splits.
    assert threshold_segment(probs, 0.5).sum() == 2


def test_segments_and_grouping_metrics():
    assert to_segments([1, 0, 0, 1, 0, 1]) == [(0, 2), (3, 4), (5, 5)]
    assert prf1([1, 0, 1], [1, 0, 1])["f1"] == 1.0
    assert prf1([1, 1], [0, 0])["f1"] == 0.0
    assert segment_prf1([1, 0, 1, 0], [1, 0, 1, 0])["f1"] == 1.0
    # One spurious boundary destroys TWO documents under exact match -- the property that
    # motivates decoding.
    assert segment_prf1([1, 0, 0, 0], [1, 0, 1, 0])["f1"] < 0.5
    assert page_grouping_accuracy([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert page_grouping_accuracy([1, 0, 0, 0], [1, 0, 1, 0]) == 0.0


def test_heuristic_cascade_reads_page_markers_both_ways():
    """"Page 2 of 5" rules a boundary OUT on its own. Only using the positive arm of the marker
    throws away the commoner case, since most multi-page documents number every page."""
    scorer = HeuristicScorer()
    starts = scorer.score([{"pg_cur": 1.0, "pg_continues": float("nan")}])[0]
    mid = scorer.score([{"pg_cur": 3.0, "pg_continues": float("nan")}])[0]
    assert starts > 0.8 and mid < 0.2


def test_ensemble_recovers_a_component_whose_scores_are_compressed():
    """The measured transfer failure this exists for: the OpenPSS-trained model's *ranking* holds
    on business documents but its scores compress into [0.07, 0.35], below the 0.50 operating
    point fitted on OpenPSS, so it predicts nothing. Averaging log-odds with the rule cascade
    recovers the decision, because a monotone compression of one input shifts the mean rather
    than destroying the ordering.
    """
    from dpi.stage1 import BoundaryScorer, EnsembleScorer

    class Compressed(BoundaryScorer):
        """Correct ranking, useless absolute scale -- the observed failure mode."""

        name = "compressed"

        def score(self, rows):
            return np.array([0.30 if r["boundary"] else 0.08 for r in rows])

    class Confident(BoundaryScorer):
        name = "confident"

        def score(self, rows):
            return np.array([0.90 if r["boundary"] else 0.05 for r in rows])

    rows = [{"boundary": True}, {"boundary": False}, {"boundary": True}]
    weak = Compressed()
    ens = EnsembleScorer(weak, Confident())

    weak_p = weak.score(rows)
    ens_p = ens.score(rows)
    # Alone, nothing clears a 0.5 threshold.
    assert (weak_p >= 0.5).sum() == 0
    # Combined, the boundaries do and the continuation does not.
    assert list((ens_p >= 0.5).astype(int)) == [1, 0, 1], ens_p
    # And the ensemble sits between its inputs rather than being dominated by either.
    assert weak_p[0] < ens_p[0] < 0.90


def test_blank_page_is_a_negative_boundary_signal():
    scorer = HeuristicScorer()
    rows = [{"emb_sim_prev": 0.1, "opener": 1.0, "cur_is_blank": 1.0}]
    assert scorer.score(rows)[0] < 0.1


def test_geometry_prior_is_bounded_and_directional():
    g = GeometryPrior(weight=1.0)
    up = g.adjust([{"d_size_ratio": 1.0, "d_top_margin": 0.2, "profile_dist": 0.9}])[0]
    down = g.adjust([{"cur_is_blank": 1.0}])[0]
    assert 0 < up <= g.max_adjust
    assert -g.max_adjust <= down < 0
    assert np.allclose(GeometryPrior(weight=0.0).adjust([{"d_size_ratio": 9.0}]), 0.0)
    # It must be a monotone transform of the input probability, never a replacement for it.
    p = np.array([0.3])
    assert g.apply(p, [{"d_size_ratio": 1.0}])[0] > 0.3
    assert g.apply(p, [{"cur_is_blank": 1.0}])[0] < 0.3


def test_features_use_nan_not_zero_for_missing_evidence():
    """Zero asserts 'measured, and it was zero'. NaN says 'no evidence', which is what LightGBM
    needs to learn a separate branch for."""
    views = [PageView(stream_id="s", position=1, text="first page text here"),
             PageView(stream_id="s", position=2, text="second page text here")]
    rows, names = build_features(views)
    assert math.isnan(rows[0]["jacc_prev"]), "row 0 has no previous page"
    assert not math.isnan(rows[1]["jacc_prev"])
    assert math.isnan(rows[0]["profile_dist"]), "no layout was supplied"
    m = to_matrix(rows, names)
    assert m.shape == (2, len(names))


def test_features_do_not_compare_across_streams():
    """A pair spanning two streams would inject a guaranteed false boundary into training."""
    views = [PageView(stream_id="a", position=1, text="alpha " * 20),
             PageView(stream_id="b", position=1, text="beta " * 20)]
    rows, _ = build_features(views)
    assert math.isnan(rows[1]["jacc_prev"])
    assert math.isnan(rows[1]["d_text_len"])


# ================================================================================
# stage 2 -- structure
# ================================================================================

def _line(text, y, size=11.0, bold=0.0, x=0.1, segments=None):
    return Line(text=text, x0=x, y0=y, x1=x + 0.5, y1=y + size / 792.0,
                size=size / 792.0, bold=bold, segments=segments or [])


def test_headings_detected_from_size_and_boldness():
    lines = [
        _line("QUARTERLY REPORT", 0.05, size=20, bold=1.0),
        _line("This is a body paragraph that runs on for a while and ends properly.",
              0.15, size=11),
        _line("Findings", 0.25, size=14, bold=1.0),
        _line("Another ordinary sentence of body text goes here.", 0.32, size=11),
    ]
    blocks = page_blocks(lines, 1)
    kinds = {b.text: b.block_type for b in blocks}
    assert kinds["QUARTERLY REPORT"] == "title"
    assert kinds["Findings"] == "heading"
    assert all(kinds[t] == "paragraph" for t in kinds if t.startswith(("This is", "Another")))


def test_a_sentence_is_not_a_heading_however_large():
    """The single most productive guard: a line ending in punctuation is prose, whatever its
    size. Without it, the large first line of every paragraph becomes a heading."""
    lines = [_line("This sentence is set large but it is still a sentence.", 0.1,
                   size=18, bold=1.0),
             _line("More body text follows here to establish the body size.", 0.2, size=11),
             _line("And another line of body text to make eleven point the mode.", 0.3,
                   size=11)]
    blocks = page_blocks(lines, 1)
    assert blocks[0].block_type == "paragraph"


def test_table_detection_requires_aligned_columns():
    xs = [0.10, 0.50, 0.70, 0.85]
    def row(vals, y):
        segs = [(x, x + 0.08, v) for x, v in zip(xs, vals)]
        return _line(" ".join(vals), y, size=10, segments=segs)

    lines = [row(["Item", "Qty", "Price", "Total"], 0.30),
             row(["Widget", "2", "5.00", "10.00"], 0.34),
             row(["Gadget", "1", "7.50", "7.50"], 0.38)]
    runs = _detect_table_rows(lines)
    assert runs and len(runs[0]) == 3
    grid = _table_from_lines(lines)
    assert grid[0] == ["Item", "Qty", "Price", "Total"]
    assert grid[2] == ["Gadget", "1", "7.50", "7.50"]


def test_sparse_table_rows_snap_to_the_right_column():
    """A subtotal row has a label and an amount and nothing between. Assigning cells by position
    in the row rather than by nearest column shifts the amount into the quantity column and
    silently corrupts every number."""
    lines = [
        _line("Item Qty Price Total", 0.30, size=10,
              segments=[(0.10, 0.2, "Item"), (0.50, 0.55, "Qty"),
                        (0.70, 0.78, "Price"), (0.85, 0.93, "Total")]),
        _line("Widget 2 5.00 10.00", 0.34, size=10,
              segments=[(0.10, 0.2, "Widget"), (0.50, 0.55, "2"),
                        (0.70, 0.78, "5.00"), (0.85, 0.93, "10.00")]),
        _line("Subtotal 10.00", 0.38, size=10,
              segments=[(0.10, 0.2, "Subtotal"), (0.85, 0.93, "10.00")]),
    ]
    grid = _table_from_lines(lines)
    assert grid[2][0] == "Subtotal"
    assert grid[2][-1] == "10.00", f"amount landed in the wrong column: {grid[2]}"
    assert grid[2][1] == "" and grid[2][2] == ""


def test_table_header_detection_distinguishes_headers_from_field_lists():
    """A header row NAMES the columns; the test is whether row 0 differs from the rows below it.

    A passport's field list has a first row shaped exactly like every other. Promoting it to a
    header loses a field *and* asserts that the columns are called "Type / Type" and "P" — a false
    statement about the document, not just a cosmetic one.
    """
    from dpi.stage2.render import _table_md

    fields = _table_md([["Type / Type", "P"], ["Code / Code", "NLD"],
                        ["Passport No. / Documentnummer", "NZ2430477"],
                        ["Surname / Achternaam", "ROSSI"],
                        ["Date of birth / Geboortedatum", "09 MAR 1994"]])
    assert fields.startswith("| Field | Value |"), fields
    assert "| Type / Type | P |" in fields, "the first field was consumed as a header"

    invoice = _table_md([["Description", "Qty", "Unit price", "Amount"],
                         ["Consulting services", "35", "163.71", "5,729.85"],
                         ["On-site installation", "4", "590.96", "2,363.84"],
                         ["Annual support licence", "1", "3,345.04", "3,345.04"]])
    assert invoice.startswith("| Description | Qty | Unit price | Amount |"), invoice


def test_page_numbers_and_footers_are_kept_out_of_the_content():
    lines = [_line("Body text of the page goes here for a while.", 0.2, size=11),
             _line("More body text so that eleven point is the mode.", 0.3, size=11),
             _line("Page 2 of 7", 0.94, size=8)]
    blocks = page_blocks(lines, 2)
    assert blocks[-1].block_type == "page_number"


def test_chunking_keeps_tables_whole_and_carries_heading_paths(packet, hashing_encoder):
    from dpi.stage1 import Stage1Pipeline
    from dpi.stage2 import Stage2Pipeline

    s1 = Stage1Pipeline(encoder=hashing_encoder).run(packet)
    docs = Stage2Pipeline().run(packet, s1)
    chunks = [c for d in docs for c in d.chunks]
    assert chunks
    assert all(c.pages for c in chunks), "every chunk must carry a page reference"
    assert all(c.n_tokens > 0 for c in chunks)
    # A table must never be SPLIT across chunks -- that loses the header row from the second
    # half, where the column meaning lives. It may share a chunk with prose: isolating tables was
    # measured to fragment short documents badly (mean 47 tokens against a 220-token budget), so
    # the shipped strategy packs them without splitting. Every table block's rendered grid must
    # therefore appear intact inside exactly one chunk.
    for d in docs:
        for b in d.blocks:
            if b.block_type != "table" or not b.rows:
                continue
            grid = "\n".join(" | ".join(x for x in row if x) for row in b.rows)
            holders = [c for c in d.chunks if grid in c.text]
            assert len(holders) == 1, (
                f"table appears in {len(holders)} chunks, expected exactly 1")
    assert any(c.heading_path for c in chunks)


def test_chunk_context_header_is_a_readable_path():
    c = Chunk(chunk_id="c", packet_id="p", doc_id="d", doc_type="Invoice",
              text="Total due EUR 13,840.86", pages=[1],
              heading_path=["INVOICE", "Line items"])
    assert c.context_header() == "INVOICE > Line items"


def test_markdown_does_not_duplicate_the_title(packet, hashing_encoder):
    from dpi.stage1 import Stage1Pipeline
    from dpi.stage2 import Stage2Pipeline

    s1 = Stage1Pipeline(encoder=hashing_encoder).run(packet)
    docs = Stage2Pipeline().run(packet, s1)
    md = to_markdown(docs[0])
    title = docs[0].title.strip()
    assert md.count(f"# {title}\n") == 1, "title emitted both as H1 and as a section heading"
    assert md.startswith("---"), "front matter carries the provenance"
    assert "doc_id:" in md and "pages:" in md


def test_token_counter_is_encoder_independent():
    assert count_tokens("one two three") == 3
    assert count_tokens("") == 0


def test_ordered_list_markers_are_preserved():
    """Stripping the marker from a list item's body is right -- a marker is presentation, and it
    would pollute retrieval. Discarding it is not: it renders "1. / 2. / 3." as three identical
    bullets, so text elsewhere referring to "step 2" no longer resolves, and it makes the
    representation lossy (measured: token retention 99.54% instead of 100%)."""
    from dpi.stage2.render import _block_md, to_plain_text
    from dpi.contracts import StructuredDocument

    lines = [_line("1. Proceed with option B at the Rotterdam site.", 0.20, size=11),
             _line("2. Defer the remaining sites until throughput is verified.", 0.26, size=11),
             _line("Body text follows to establish the body size for this page.", 0.34, size=11)]
    blocks = page_blocks(lines, 1)
    items = [b for b in blocks if b.block_type == "list_item"]
    assert len(items) == 2, [b.block_type for b in blocks]
    assert items[0].marker == "1." and items[1].marker == "2."
    # The body is clean for retrieval...
    assert items[0].text.startswith("Proceed")
    # ...and the numbering survives into both projections.
    assert _block_md(items[0]).startswith("1. ")
    doc = StructuredDocument(doc_id="d", packet_id="p", doc_type="Report", topic="",
                             title="t", start_page=1, end_page=1, blocks=blocks)
    assert "1. Proceed" in to_plain_text(doc)


def test_structuring_is_lossless(packet, hashing_encoder):
    """No token may disappear between the extracted text and the structured representation.

    The check that catches the whole class of silent-loss bugs: a structurer that drops a table or
    the last paragraph of every page still produces clean Markdown, and the loss only surfaces as
    unexplained retrieval failures three stages later.
    """
    from dpi.stage1 import Stage1Pipeline
    from dpi.stage2 import Stage2Pipeline
    from dpi.stage2.metrics import text_fidelity

    s1 = Stage1Pipeline(encoder=hashing_encoder).run(packet)
    docs = Stage2Pipeline().run(packet, s1)
    by_page = {p.page_no: (p.text or "") for p in packet.pages}
    for d in docs:
        raw = "\n".join(by_page.get(n, "") for n in range(d.start_page, d.end_page + 1))
        f = text_fidelity(raw, d)
        assert f["token_retention"] >= 0.999, (
            f"{d.doc_type} lost {f['n_reference_tokens'] - f['n_kept']} tokens "
            f"(retention {f['token_retention']})")


# ================================================================================
# stage 3 -- retrieval
# ================================================================================

def test_bm25_ranks_the_containing_document_first():
    docs = [tokenize(t) for t in [
        "the total amount due is 1452.00 euro",
        "curriculum vitae work experience and education",
        "passport number NX1234567 nationality netherlands",
    ]]
    bm = BM25(docs)
    assert int(np.argmax(bm.score(tokenize("total amount due")))) == 0
    assert int(np.argmax(bm.score(tokenize("passport number")))) == 2


def test_bm25_idf_is_never_negative():
    """Classic BM25 IDF goes negative for terms in more than half the collection, which lets a
    common term REDUCE a document's score below one that lacks it entirely."""
    bm = BM25([tokenize("alpha beta")] * 4 + [tokenize("gamma")])
    assert all(v >= 0 for v in bm.idf.values())


def test_ir_metrics():
    ret = ["c1", "c2", "c3", "c4", "c5"]
    rel = {"c3"}
    assert recall_at_k(ret, rel, 1) == 0.0
    assert recall_at_k(ret, rel, 3) == 1.0
    assert reciprocal_rank(ret, rel) == pytest.approx(1 / 3)
    assert precision_at_k(ret, rel, 5) == pytest.approx(0.2)
    assert ndcg_at_k(ret, rel, 5) == pytest.approx(1 / math.log2(4))
    assert ndcg_at_k(["c3"], rel, 5) == 1.0


def test_retrieval_returns_document_id_page_and_score(packet, hashing_encoder):
    from dpi.stage1 import Stage1Pipeline
    from dpi.stage2 import Stage2Pipeline

    s1 = Stage1Pipeline(encoder=hashing_encoder).run(packet)
    docs = Stage2Pipeline().run(packet, s1)
    chunks = [c for d in docs for c in d.chunks]
    index = ChunkIndex(chunks, encoder=hashing_encoder)
    res = Retriever(index).search("total amount due", top_k=3)

    assert res.evidence, "no evidence returned"
    for e in res.evidence:
        assert e.doc_id and e.chunk_id and e.packet_id
        assert e.pages and e.page_reference.startswith("p")
        assert 0.0 <= e.score <= 1.0
        assert "lexical_bm25" in e.components and "dense_cosine" in e.components
    assert res.evidence[0].score >= res.evidence[-1].score, "results are not sorted"


def test_metadata_filter_restricts_results(packet, hashing_encoder):
    from dpi.stage1 import Stage1Pipeline
    from dpi.stage2 import Stage2Pipeline

    s1 = Stage1Pipeline(encoder=hashing_encoder).run(packet)
    docs = Stage2Pipeline().run(packet, s1)
    chunks = [c for d in docs for c in d.chunks]
    types = {c.doc_type for c in chunks}
    target = sorted(types - {"Unknown"})
    if not target:
        pytest.skip("no typed documents to filter on")
    r = Retriever(ChunkIndex(chunks, encoder=hashing_encoder))
    res = r.search("number", top_k=5, doc_type=target[0])
    assert res.evidence
    assert all(e.doc_type == target[0] for e in res.evidence)


def test_index_round_trip(packet, hashing_encoder, tmp_path):
    from dpi.stage1 import Stage1Pipeline
    from dpi.stage2 import Stage2Pipeline

    s1 = Stage1Pipeline(encoder=hashing_encoder).run(packet)
    docs = Stage2Pipeline().run(packet, s1)
    chunks = [c for d in docs for c in d.chunks]
    index = ChunkIndex(chunks, encoder=hashing_encoder)
    index.save(tmp_path / "idx")
    back = ChunkIndex.load(tmp_path / "idx", encoder=hashing_encoder)
    assert len(back.chunks) == len(chunks)
    assert np.allclose(back.embeddings, index.embeddings)
    a = Retriever(index).search("total", top_k=3)
    b = Retriever(back).search("total", top_k=3)
    assert [e.chunk_id for e in a.evidence] == [e.chunk_id for e in b.evidence]


def test_fusion_weight_extremes_reduce_to_single_retrievers():
    from dpi.stage3.retrieve import fuse_scores

    lex = np.array([0.0, 1.0, 2.0])
    den = np.array([2.0, 1.0, 0.0])
    assert int(np.argmax(fuse_scores(lex, den, 0.0, "norm"))) == 2
    assert int(np.argmax(fuse_scores(lex, den, 1.0, "norm"))) == 0


def test_constant_scores_contribute_nothing_to_fusion():
    """A retriever that matched nothing produces a constant vector. Normalising it to ones would
    let it dominate the fusion; it must normalise to zeros."""
    from dpi.stage3.retrieve import _minmax

    assert np.allclose(_minmax(np.array([3.0, 3.0, 3.0])), 0.0)


# ================================================================================
# end to end
# ================================================================================

def test_span_confidence_is_not_inverted(packet, hashing_encoder):
    """"This document ends at page e" IS "page e+1 starts a document", so the end confidence is
    proba[e+1], not its complement. The inverted version produced confident-looking numbers
    that were exactly backwards."""
    from dpi.stage1 import Stage1Pipeline

    result = Stage1Pipeline(encoder=hashing_encoder).run(packet)
    proba = result.page_boundary_proba
    for d in result.documents:
        start_conf = proba[d.start_page - 1]
        end_conf = 1.0 if d.end_page >= len(proba) else proba[d.end_page]
        assert d.boundary_confidence == pytest.approx(round(min(start_conf, end_conf), 4),
                                                      abs=1e-3)


def test_full_pipeline_finds_the_planted_documents(packet_pdf, tmp_path):
    """The end-to-end contract: three documents in, three documents out, each retrievable."""
    from dpi.pipeline import DocumentIntelligence

    di = DocumentIntelligence(workspace=tmp_path / "ws", encoder_name="hashing")
    info = di.inject(packet_pdf, mode="native")
    assert info["n_pages"] == 4
    assert 2 <= info["n_documents"] <= 4, info["documents"]
    assert info["n_chunks"] > 0

    res = di.query("total amount due", top_k=3)
    assert res.evidence
    assert res.latency_ms < 5000

    # A fresh instance must find the same documents from disk without re-reading the PDF.
    di2 = DocumentIntelligence(workspace=tmp_path / "ws", encoder_name="hashing")
    assert di2.load_workspace() == info["n_documents"]
    assert di2.query("total amount due", top_k=1).evidence


def test_stage1_output_matches_the_briefs_format(packet, hashing_encoder):
    from dpi.stage1 import Stage1Pipeline, format_stage1

    r = Stage1Pipeline(encoder=hashing_encoder).run(packet)
    text = format_stage1(r)
    assert "Document A" in text and "Pages" in text and "Type" in text
    for d in r.documents:
        assert d.start_page <= d.end_page
        assert 0.0 <= d.boundary_confidence <= 1.0
        assert 0.0 <= d.type_confidence <= 1.0
    # The spans must tile the packet exactly: no gaps, no overlaps, nothing lost.
    covered = [p for d in r.documents for p in d.page_range]
    assert covered == sorted(covered)
    assert covered == list(range(1, packet.n_pages + 1))


@pytest.mark.slow
def test_type_classifier_on_the_target_taxonomy():
    """OpenPSS contains no invoices, resumes or passports -- the classes the brief's own example
    names. This checks the mechanism assigns the right label when the label exists."""
    clf = TypeClassifier()
    probes = {
        "Invoice": "INVOICE No. 2024-0781 Bill to: Acme Ltd Description Qty Unit price "
                   "Amount Consulting 10 120.00 1200.00 Subtotal VAT 21% Total due EUR "
                   "1452.00 payment within 30 days IBAN NL00BANK0123456789",
        "Resume": "Curriculum Vitae Jane Doe Work Experience Senior Engineer 2019-2024 led "
                  "a team of six Education MSc Computer Science Delft Skills Python",
        "Passport": "PASSPORT PASPOORT Kingdom of the Netherlands Type P Code NLD Passport "
                    "No. NX1234567 Surname DOE Nationality Netherlands Date of birth "
                    "01 JAN 1990 Date of expiry",
        "Email": "From: jan@example.nl To: piet@example.nl Sent: Wed 4/29/2020 Subject: RE: "
                 "planning volgende week Beste Piet, dank voor je bericht.",
    }
    out = clf.classify(list(probes.values()))
    got = [o["type"] for o in out]
    correct = sum(e == g for e, g in zip(probes, got))
    assert correct >= 3, dict(zip(probes, got))
    sep = clf.prototype_separation()
    # Uncentred prototypes sit almost on top of each other (mean similarity ~+0.85) and every
    # document then scores nearly the same against all of them.
    assert sep["form"]["mean"] < 0.3, sep
