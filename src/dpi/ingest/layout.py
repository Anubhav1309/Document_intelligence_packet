"""Layout primitives computed from rendered pixels.

Why pixels and not OCR word boxes: deriving margins from OCR output forces OCR on every
page even when the PDF already carries perfect text, and it makes the most *transferable*
features (structural ones, which are language-independent) hostage to the most fragile
component in the system. Reading ink density and margins straight off the bitmap works
identically for born-digital and scanned pages, costs a few milliseconds, and makes no
language assumptions at all.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

N_BANDS = 32              # resolution of the vertical ink signature
BLANK_MAX_INK = 0.002     # below this a page is treated as blank
LAYOUT_MAX_SIDE = 800     # bitmaps are downscaled before any statistic is computed


def ink_mask(a: np.ndarray) -> np.ndarray:
    """Separate ink from background, ADAPTIVELY per page.

    A fixed cutoff (e.g. ``a < 200``) fails on real scans: many are grey enough that the
    *background itself* sits below the threshold, so the entire page is marked as ink.
    Every page then yields an identical profile and the features silently become useless
    -- which looks exactly like "layout does not help" in an ablation table.

    Instead the background is estimated from the page's own bright majority and ink is
    whatever is clearly darker than it.
    """
    bg = np.percentile(a, 90)              # the paper, not the text
    thr = max(40.0, float(bg) * 0.75)      # ink must be meaningfully darker than paper
    return a < thr


def layout_features(img: Image.Image, max_side: int = LAYOUT_MAX_SIDE) -> dict:
    """Structural statistics from a page bitmap. No OCR, no language assumptions.

    | feature          | captures                       | why it matters                     |
    |------------------|--------------------------------|-------------------------------------|
    | ``top_margin``   | whitespace above the first ink | first pages start lower (letterhead)|
    | ``ink_density``  | fraction of dark pixels        | blank pages are *continuations*     |
    | ``row_profile``  | 32-band vertical signature     | lets Stage 1 compare two structures |
    | ``is_blank``     | ink below a threshold          | high-precision NEGATIVE signal      |
    """
    g = img.convert("L")
    g.thumbnail((max_side, max_side))
    a = np.asarray(g)
    ink = ink_mask(a)

    h, w = ink.shape
    row = ink.mean(axis=1)
    density = float(ink.mean())

    # Work in PIXEL COUNTS, not fractions. Thumbnail-sized inputs (224x224 is common in
    # public page-stream corpora) make a fraction threshold of 0.005 amount to "about one
    # pixel", which is pure noise.
    min_px = max(1, int(round(0.005 * max(h, w))))
    inked_rows = np.flatnonzero(ink.sum(axis=1) > min_px)
    inked_cols = np.flatnonzero(ink.sum(axis=0) > min_px)

    # Rows and columns are guarded SEPARATELY. Text concentrates ink into rows while
    # spreading it thinly across columns, so a page can have inked rows and no inked
    # columns -- guarding only on rows and then indexing columns raises IndexError.
    top = float(inked_rows[0] / h) if len(inked_rows) else 1.0
    bottom = float(1.0 - inked_rows[-1] / h) if len(inked_rows) else 1.0
    left = float(inked_cols[0] / w) if len(inked_cols) else 1.0
    right = float(1.0 - inked_cols[-1] / w) if len(inked_cols) else 1.0

    return {
        "ink_density": density,
        "top_margin": top,
        "bottom_margin": bottom,
        "left_margin": left,
        "right_margin": right,
        "inked_row_frac": float(len(inked_rows) / h),
        "is_blank": bool(density < BLANK_MAX_INK),
        "row_profile": [float(b.mean()) for b in np.array_split(row, N_BANDS)],
    }


def profile_distance(a, b) -> float:
    """Cosine distance between two pages' vertical ink profiles. 0 = identical layout.

    This is the bridge from ingestion into Stage 1: a boundary is a property of a
    *transition*, and this is the cheapest language-independent measure of "did the page
    structure change here".
    """
    u, v = np.asarray(a, float), np.asarray(b, float)
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu == 0 or nv == 0:
        return 1.0
    return float(1.0 - (u @ v) / (nu * nv))


def empty_layout() -> dict:
    """A neutral layout dict for pages whose bitmap was never rendered."""
    return {
        "ink_density": float("nan"),
        "top_margin": float("nan"),
        "bottom_margin": float("nan"),
        "left_margin": float("nan"),
        "right_margin": float("nan"),
        "inked_row_frac": float("nan"),
        "is_blank": False,
        "row_profile": [float("nan")] * N_BANDS,
    }
