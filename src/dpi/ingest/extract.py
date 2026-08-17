"""Ingestion: raw PDF -> `Packet`. The only entry point is `ingest_pdf`.

Three decisions shape this module.

**1. Both extraction methods produce the same primitive.** Native text and OCR are read
into `Line` objects with normalised geometry. Stage 2's structure heuristics therefore
never branch on the extractor, and a scanned invoice and a born-digital invoice take the
same code path.

**2. Native text layer first, OCR only when needed.** Born-digital pages carry exact text;
extracting it is ~10x faster and perfectly accurate. One cheap check routes them around
OCR entirely. `mode="both"` runs both anyway -- that is what makes the router auditable
and the OCR-vs-native benchmark an A/B on identical input rather than on two samples.

**3. `pypdfium2`, not PyMuPDF.** PyMuPDF has a nicer word-box API but is AGPL-licensed,
which is a real constraint for anything shipped. pypdfium2 is Apache/BSD and needs no
external binary in the image. Since layout features come from pixels (see `layout.py`),
PyMuPDF's word-box advantage does not apply here.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image

from ..contracts import Extraction, Line, Packet, PageRecord, json_default
from .layout import layout_features

# --- routing / quality thresholds ------------------------------------------------
# The native-text threshold is a genuine trade-off: too low and a scan carrying stray
# metadata is mistaken for born-digital, silently producing garbage; too high and clean
# pages are re-OCR'd for nothing. 32 characters errs toward OCR -- slower but safe.
MIN_NATIVE_CHARS = 32
MIN_NATIVE_WORDS = 8          # a page with 40 chars of junk metadata is not "born-digital"
DEFAULT_DPI = 150             # the accuracy/latency knee for Tesseract on A4
OCR_LANG = "eng"              # override per corpus, e.g. "nld+eng"
MIN_WORD_CONF = 30            # tesseract confidence floor; below this is speckle
LINE_TOL = 0.006              # normalised y-tolerance when grouping chars into a line
# Gap thresholds, as multiples of the font size. A word space in Helvetica is ~0.28em, so
# 0.25 catches real spaces the PDF omitted; 1.0em is far wider than any inter-word space
# and reliably marks column separation.
SPACE_GAP = 0.25
SEGMENT_GAP = 1.0

_WS = re.compile(r"\s+")


# --------------------------------------------------------------------------------
# native text path
# --------------------------------------------------------------------------------

def _char_records(textpage, pw: float, ph: float) -> list[dict]:
    """Per-character geometry, exact font size and font name from pdfium.

    The obvious alternative is `count_rects` / `get_rect`, which returns one box per
    contiguous style run. It is far cheaper but carries no font information, and its box
    height is *not* a usable font-size proxy: a run containing a descender ("January") is
    ~25% taller than one without ("Invoice") at the same font size, which is enough to
    scramble any heading-level assignment built on it.

    The character API instead reports the font size pdfium actually resolved, plus the
    font name -- which is where bold detection comes from, and bold is one of the
    strongest heading cues in real business documents.
    """
    import ctypes

    import pypdfium2.raw as raw

    try:
        n = textpage.count_chars()
    except Exception:
        return []

    buf = ctypes.create_string_buffer(160)
    flags = ctypes.c_int()
    tp = textpage.raw
    out: list[dict] = []
    bold_by_name: dict[str, bool] = {}

    for i in range(n):
        try:
            ch = textpage.get_text_range(i, 1)
        except Exception:
            continue
        if not ch or ch in "\r\n":
            continue
        try:
            # `loose=True` is essential, not a detail. The tight box is the glyph's ink
            # bounding box, so a narrow glyph like "1" leaves a wide gap to its neighbour
            # even with zero spacing -- word-gap detection on tight boxes inserts spaces
            # inside numbers ("1 56 Industrieweg"). The loose box is the advance box, so
            # consecutive characters abut exactly and a real gap means a real space.
            left, bottom, right, top = textpage.get_charbox(i, loose=True)
        except Exception:
            continue

        size_pt = float(raw.FPDFText_GetFontSize(tp, i))
        # `FPDFText_GetFontWeight` looks like the right call but returns 0 for the base-14
        # fonts that most generated PDFs use -- there is no embedded font descriptor to
        # read a weight from. The font *name* is always present, so bold is detected from
        # it. Resolved per character (a C call, tens of nanoseconds) and memoised on the
        # name: caching on font size instead would make one bold table header mark every
        # regular row at the same size as bold.
        try:
            raw.FPDFText_GetFontInfo(tp, i, buf, 160, ctypes.byref(flags))
            name = buf.value.decode("utf-8", "ignore")
        except Exception:
            name = ""
        is_bold = bold_by_name.get(name)
        if is_bold is None:
            low = name.lower()
            is_bold = any(k in low for k in ("bold", "black", "heavy", "semib"))
            bold_by_name[name] = is_bold

        out.append({
            "ch": ch,
            # PDF space has its origin bottom-left; everything downstream assumes y
            # grows downward from the top of the page, so flip here, once.
            "x0": left / pw, "x1": right / pw,
            "y0": 1.0 - top / ph, "y1": 1.0 - bottom / ph,
            "size": size_pt / ph,
            "bold": 1.0 if is_bold else 0.0,
        })
    return out


def _native_lines(page, textpage) -> list[Line]:
    """Reconstruct lines from pdfium character boxes.

    Lines are grouped on the character *baseline* rather than the box top, because a
    superscript or a larger inline glyph shares a baseline with its line but not a top
    edge. Within a line, a space is inserted where the horizontal gap exceeds a fraction
    of the font size -- PDFs are free to omit space characters entirely and position words
    by advance instead.
    """
    pw, ph = page.get_size()
    if pw <= 0 or ph <= 0:
        return []

    chars = _char_records(textpage, pw, ph)
    if not chars:
        return []

    # Group by baseline (the bottom edge of the char box, in top-down coordinates).
    chars.sort(key=lambda c: (round(c["y1"] / LINE_TOL), c["x0"]))
    groups: list[list[dict]] = []
    for c in chars:
        if groups and abs(groups[-1][-1]["y1"] - c["y1"]) <= LINE_TOL:
            groups[-1].append(c)
        else:
            groups.append([c])

    lines: list[Line] = []
    for g in groups:
        g.sort(key=lambda c: c["x0"])
        # A robust font size for the line: the most common size among its characters.
        # A median would be pulled by a long run of small text in a mixed line, while
        # the mode picks the dominant style, which is what a reader perceives.
        sizes = [c["size"] for c in g]
        size = max(set(sizes), key=sizes.count)

        parts: list[str] = []
        # A run is a stretch of characters with no structural gap. Two thresholds, because
        # the two gaps mean different things: a small gap is a word space, a wide one is
        # column separation and starts a new segment.
        runs: list[list] = []          # [x0, x1, [chars]]
        prev_x1 = None
        for c in g:
            if prev_x1 is not None:
                gap = c["x0"] - prev_x1
                if gap > SEGMENT_GAP * size:
                    runs.append(None)              # marks a segment break
                elif gap > SPACE_GAP * size and parts and not parts[-1].isspace() \
                        and not c["ch"].isspace():
                    parts.append(" ")
            parts.append(c["ch"])
            if runs and runs[-1] is None:
                runs[-1] = [c["x0"], c["x1"], [c["ch"]]]
            elif runs:
                runs[-1][1] = c["x1"]
                runs[-1][2].append(c["ch"])
            else:
                runs.append([c["x0"], c["x1"], [c["ch"]]])
            prev_x1 = c["x1"]

        text = _WS.sub(" ", "".join(parts)).strip()
        if not text:
            continue

        segments = []
        for r in runs:
            if not r:
                continue
            seg_txt = _WS.sub(" ", "".join(r[2])).strip()
            if seg_txt:
                segments.append((float(r[0]), float(r[1]), seg_txt))

        lines.append(Line(
            text=text,
            x0=min(c["x0"] for c in g), x1=max(c["x1"] for c in g),
            y0=min(c["y0"] for c in g), y1=max(c["y1"] for c in g),
            size=size,
            bold=float(np.mean([c["bold"] for c in g])),
            segments=segments,
        ))

    lines.sort(key=lambda ln: (round(ln.y1 / LINE_TOL), ln.x0))
    return lines


def extract_native(page) -> Extraction:
    t0 = time.perf_counter()
    tp = page.get_textpage()
    try:
        lines = _native_lines(page, tp)
        text = "\n".join(ln.text for ln in lines)
        if not text.strip():
            # No usable rects (rotated or unusual encoding) -- fall back to the flat
            # string, so `text` is never worse than the naive extractor.
            text = (tp.get_text_range() or "").strip()
    finally:
        tp.close()
    return Extraction(
        method="native",
        text=text,
        lines=lines,
        n_words=len(text.split()),
        mean_conf=float("nan"),
        ms=(time.perf_counter() - t0) * 1000,
    )


# --------------------------------------------------------------------------------
# OCR path
# --------------------------------------------------------------------------------

_TESS_HINTS = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    "/usr/bin/tesseract",
    "/usr/local/bin/tesseract",
    "/opt/homebrew/bin/tesseract",
)


def _locate_tesseract() -> str | None:
    """Find the tesseract binary, PATH or not.

    Tesseract is a system binary, not a Python package, and the common Windows installers
    put it somewhere that is not on PATH. Failing in that case would produce empty OCR
    output that looks exactly like a modelling problem three stages later, so the search
    is explicit and the outcome is recorded in the packet metadata.
    """
    import os
    import shutil

    env = os.environ.get("TESSERACT_CMD")
    if env and Path(env).exists():
        return env
    found = shutil.which("tesseract")
    if found:
        return found
    for hint in _TESS_HINTS:
        if Path(hint).exists():
            return hint
    local = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Tesseract-OCR/tesseract.exe"
    return str(local) if local.exists() else None


def _ocr_available() -> bool:
    try:
        import pytesseract
    except Exception:
        return False
    cmd = _locate_tesseract()
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def extract_ocr(img: Image.Image, lang: str = OCR_LANG,
                min_conf: int = MIN_WORD_CONF) -> Extraction:
    """OCR one page bitmap into lines.

    `image_to_data` is used rather than `image_to_string` because it returns per-word
    geometry and confidence. The geometry is what lets Stage 2 treat OCR output as
    structurally as native text; the confidence is both a downstream quality signal and a
    filter for low-confidence speckle.
    """
    t0 = time.perf_counter()
    try:
        import pytesseract
    except Exception:
        return Extraction(method="ocr", text="", ms=0.0)

    try:
        data = pytesseract.image_to_data(img, lang=lang,
                                         output_type=pytesseract.Output.DICT)
    except Exception:
        # A missing language pack must degrade, not crash the whole packet.
        try:
            data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
        except Exception:
            return Extraction(method="ocr", text="",
                              ms=(time.perf_counter() - t0) * 1000)

    W, H = float(img.width), float(img.height)
    groups: dict[tuple, list[int]] = {}
    for i, txt in enumerate(data["text"]):
        if not txt or not txt.strip():
            continue
        if float(data["conf"][i]) < min_conf:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        groups.setdefault(key, []).append(i)

    lines, confs, n_words = [], [], 0
    for key in sorted(groups):
        idx = sorted(groups[key], key=lambda i: data["left"][i])
        words = [data["text"][i].strip() for i in idx]
        cs = [float(data["conf"][i]) for i in idx]
        x0 = min(data["left"][i] for i in idx) / W
        x1 = max(data["left"][i] + data["width"][i] for i in idx) / W
        y0 = min(data["top"][i] for i in idx) / H
        y1 = max(data["top"][i] + data["height"][i] for i in idx) / H
        # 80th percentile of word heights, not the mean and not the line box. A word with
        # no ascender or descender ("was") has a much shorter tight box than one with both
        # ("Wright") at the same font size, so a mean makes one font size look like
        # several. A high percentile recovers the full glyph extent; the line box would
        # instead be inflated by any single outlier.
        heights = [data["height"][i] for i in idx]
        size = float(np.percentile(heights, 80)) / H

        # Segment on word gaps, exactly as the native path does, so Stage 2's table
        # detector sees the same structure whichever extractor produced the page.
        segments: list[tuple[float, float, str]] = []
        for i in idx:
            wx0, wx1 = data["left"][i] / W, (data["left"][i] + data["width"][i]) / W
            word = data["text"][i].strip()
            if segments and (wx0 - segments[-1][1]) <= SEGMENT_GAP * size:
                px0, _, ptxt = segments[-1]
                segments[-1] = (px0, wx1, f"{ptxt} {word}")
            else:
                segments.append((wx0, wx1, word))

        lines.append(Line(text=" ".join(words), x0=x0, y0=y0, x1=x1, y1=y1,
                          size=size, bold=0.0, conf=float(np.mean(cs)),
                          segments=segments))
        confs.extend(cs)
        n_words += len(words)

    return Extraction(
        method="ocr",
        text="\n".join(ln.text for ln in lines),
        lines=lines,
        n_words=n_words,
        mean_conf=float(np.mean(confs)) if confs else float("nan"),
        ms=(time.perf_counter() - t0) * 1000,
    )


# --------------------------------------------------------------------------------
# the router
# --------------------------------------------------------------------------------

def _alpha_ratio(text: str) -> float:
    """Share of characters that are letters, digits or ordinary punctuation.

    A page of mojibake still has plenty of characters, so length alone cannot tell a good
    extraction from a broken one. This can.
    """
    if not text:
        return 0.0
    good = sum(ch.isalnum() or ch.isspace() or ch in ".,;:!?-()/%€$&'\"" for ch in text)
    return good / len(text)


def choose_extraction(native: Extraction | None, ocr: Extraction | None,
                      layout: dict) -> tuple[Extraction | None, dict]:
    """Pick the text a page will be represented by, and record why.

    Order of preference, with the reasoning:

    1. A native layer that is long enough AND clean enough. It is exact and free.
    2. Otherwise whichever extraction carries more usable words. On a scanned page the
       native layer is typically empty or a few stray characters, so OCR wins on its own
       merits rather than by a hard-coded rule.
    3. Nothing, if the page is blank -- which is information, not a failure. Blank pages
       sit *inside* documents, so `is_blank` is a negative boundary signal for Stage 1.
    """
    reason: dict = {}
    nat_ok = bool(native and len(native.text.strip()) >= MIN_NATIVE_CHARS
                  and native.n_words >= MIN_NATIVE_WORDS
                  and _alpha_ratio(native.text) >= 0.85)
    reason["native_words"] = native.n_words if native else 0
    reason["native_clean"] = round(_alpha_ratio(native.text), 3) if native else 0.0
    reason["ocr_words"] = ocr.n_words if ocr else 0
    reason["ocr_conf"] = round(ocr.mean_conf, 1) if (ocr and ocr.n_words) else None

    if native and ocr and native.n_words and ocr.n_words:
        # Agreement between two independent extractors is the cheapest available proxy for
        # extraction quality on a page with no ground truth. Recorded whenever both ran, not
        # only when the native layer was rejected -- in `mode="both"` the agreement figure IS
        # the reason for running both, and computing it only on the fallback path meant a
        # clean-native page (the common case) recorded nothing.
        reason["agreement"] = round(token_f1(native.text, ocr.text), 3)

    if nat_ok:
        reason["rule"] = "native text layer is present and clean"
        return native, reason

    candidates = [e for e in (native, ocr) if e and e.n_words > 0]
    if not candidates:
        reason["rule"] = "blank page" if layout.get("is_blank") else "no text recovered"
        return None, reason

    best = max(candidates, key=lambda e: e.n_words)
    reason["rule"] = f"fallback: {best.method} recovered the most words"
    return best, reason


def token_f1(ref: str, hyp: str) -> float:
    """Bag-of-words F1: robust to reading-order differences, unlike exact match."""
    from collections import Counter
    r = re.findall(r"\w+", (ref or "").lower())
    h = re.findall(r"\w+", (hyp or "").lower())
    if not r or not h:
        return 0.0
    overlap = sum((Counter(r) & Counter(h)).values())
    p, rc = overlap / len(h), overlap / len(r)
    return 2 * p * rc / (p + rc) if (p + rc) else 0.0


# --------------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------------

def ingest_pdf(pdf_path: str | Path, dpi: int = DEFAULT_DPI, lang: str = OCR_LANG,
               mode: str = "auto", max_pages: int | None = None,
               packet_id: str | None = None) -> Packet:
    """Raw PDF -> `Packet`.

    mode:
      ``auto``   native text where usable, OCR only as a fallback (production default)
      ``both``   run both methods on every page and record both (audit / benchmark)
      ``native`` never OCR
      ``ocr``    always OCR, ignore the text layer
    """
    import pypdfium2 as pdfium

    pdf_path = Path(pdf_path)
    if mode not in ("auto", "both", "native", "ocr"):
        raise ValueError(f"unknown mode {mode!r}")

    ocr_ready = _ocr_available()
    want_ocr = mode in ("ocr", "both") or (mode == "auto" and ocr_ready)
    if mode in ("ocr", "both") and not ocr_ready:
        # Requested explicitly and unavailable: say so once, loudly, rather than
        # returning empty pages that look like a modelling failure later.
        raise RuntimeError(
            "mode requires OCR but the tesseract binary was not found. Install it "
            "(apt-get install tesseract-ocr) or use --mode native."
        )

    pid = packet_id or f"{pdf_path.stem}-{_file_hash(pdf_path)[:8]}"
    pdf = pdfium.PdfDocument(str(pdf_path))
    n = len(pdf) if max_pages is None else min(len(pdf), max_pages)
    pages: list[PageRecord] = []
    t_start = time.perf_counter()

    try:
        for i in range(n):
            t0 = time.perf_counter()
            page = pdf[i]

            # Render once. Both the layout features and OCR need the bitmap, and
            # rendering is not free.
            img = page.render(scale=dpi / 72).to_pil()
            lay = layout_features(img)

            native = extract_native(page) if mode != "ocr" else None
            ocr = None
            if want_ocr and not lay["is_blank"]:
                need = mode in ("ocr", "both")
                if not need:                      # mode == "auto"
                    nat_ok = bool(native and len(native.text.strip()) >= MIN_NATIVE_CHARS
                                  and native.n_words >= MIN_NATIVE_WORDS
                                  and _alpha_ratio(native.text) >= 0.85)
                    need = not nat_ok
                if need:
                    ocr = extract_ocr(img, lang=lang)

            chosen, reason = choose_extraction(native, ocr, lay)
            extractions = {e.method: e for e in (native, ocr) if e is not None}

            pages.append(PageRecord(
                page_no=i + 1,
                width=img.width, height=img.height,
                text=chosen.text if chosen else "",
                source=chosen.method if chosen else "empty",
                lines=chosen.lines if chosen else [],
                layout=lay,
                n_words=chosen.n_words if chosen else 0,
                mean_conf=chosen.mean_conf if chosen else float("nan"),
                extract_ms=(time.perf_counter() - t0) * 1000,
                extractions=extractions,
                router=reason,
            ))
    finally:
        pdf.close()

    total_ms = (time.perf_counter() - t_start) * 1000
    src = [p.source for p in pages]
    return Packet(
        packet_id=pid,
        source_path=str(pdf_path),
        pages=pages,
        meta={
            "mode": mode,
            "dpi": dpi,
            "ocr_lang": lang,
            "ocr_available": ocr_ready,
            "total_ms": round(total_ms, 1),
            "ms_per_page": round(total_ms / max(len(pages), 1), 1),
            "source_counts": {k: src.count(k) for k in set(src)},
            "file_sha1": _file_hash(pdf_path),
        },
    )


def _file_hash(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------------
# caching
# --------------------------------------------------------------------------------
# JSON, not pickle. Pickling binds the cache file to the exact class identity that wrote
# it, so a cache written before a refactor cannot be read after one. These are plain data
# objects, so JSON round-trips safely and stays inspectable by hand.

def save_packet(packet: Packet, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(packet.to_dict(), indent=2, default=json_default),
                    encoding="utf-8")
    return path


def load_packet(path: str | Path) -> Packet:
    return Packet.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def ingest_pdf_cached(pdf_path: str | Path, cache_dir: str | Path = "artifacts/cache",
                      **kw) -> tuple[Packet, bool]:
    """`ingest_pdf` with a content-addressed cache. Returns (packet, was_cache_hit)."""
    pdf_path = Path(pdf_path)
    key = (f"{_file_hash(pdf_path)[:16]}_dpi{kw.get('dpi', DEFAULT_DPI)}"
           f"_{kw.get('mode', 'auto')}_{kw.get('lang', OCR_LANG).replace('+', '-')}.json")
    f = Path(cache_dir) / key
    if f.exists():
        return load_packet(f), True
    packet = ingest_pdf(pdf_path, **kw)
    save_packet(packet, f)
    return packet, False
