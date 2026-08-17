"""Transition-level feature construction.

A boundary is a property of a **page pair**, not of a page, so every row of the feature
matrix is a transition: "does page i start a new document, given page i-1". Building the
matrix per page and then thresholding each page independently is the usual mistake; it
throws away the only thing that makes the decision tractable.

### The split that shapes this module

The two label sources available do not carry the same information:

| source            | pages  | boundary labels | page geometry | document types |
|-------------------|--------|-----------------|---------------|----------------|
| OpenPSS (real)    | 63,815 | yes             | **no**¹       | no             |
| synthetic (built) | ~250   | yes             | yes           | yes            |

¹ Verified directly against the parquet files: every OpenPSS page image is 224x224 RGB with a
maximum pixel value of 137 -- no white paper anywhere, and a full A4 page at 224 px leaves body
text one to two pixels tall. Exploratory work on this dataset measured the contribution of
pixel-layout features at -0.002 F1, inside the +/-0.004 seed noise (prior context, not an output
of this codebase -- it never loads the images). For practical purposes OpenPSS has no usable
geometry.

Training one model on the union would mean training geometric features on a column that is
NaN for 99% of rows: they would never be chosen as a split, and would therefore be silently
dead at inference exactly when they matter most. So features are declared in two families
and consumed differently:

* `TEXT_FEATURES`  -- learned by the gradient-boosted model on OpenPSS. Real scanned pages,
  real labels, 63k rows.
* `GEOM_FEATURES`  -- consumed by an explicit, bounded log-odds prior whose single weight
  is fitted on the synthetic development packets. Font-size jumps and margin resets are
  the dominant boundary cue in business documents and OpenPSS cannot teach them.

Both are ablated separately in the Stage 1 benchmark, so the split is a measurement rather
than an assertion.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..contracts import Line
from ..ingest.layout import profile_distance
from .signals import (
    email_header_score,
    find_page_number,
    first_page_cues,
    jaccard,
    leading_id,
    line_layout_cues,
    tokens,
)


@dataclass
class PageView:
    """The minimum a page must expose to be featurised.

    This adapter is what lets one feature builder serve both worlds: an OpenPSS row
    (text and nothing else) and an ingested `PageRecord` (text, lines, pixel layout).
    Absent information is `None` and becomes NaN in the matrix -- never 0.0, which would
    assert "measured, and it was zero".
    """

    stream_id: str
    position: int
    text: str
    lines: list[Line] | None = None
    layout: dict | None = None
    label: int | None = None          # ground truth, when known

    @classmethod
    def from_page_record(cls, rec, stream_id: str, label: int | None = None) -> "PageView":
        return cls(stream_id=stream_id, position=rec.page_no, text=rec.text or "",
                   lines=rec.lines, layout=rec.layout, label=label)


# --------------------------------------------------------------------------------
# feature groups
# --------------------------------------------------------------------------------

TEXT_FEATURES = [
    # lexical
    "jacc_prev", "text_len", "d_text_len", "text_len_ratio", "prev_text_len",
    # structural (printed page markers -- language-independent)
    "pg_cur", "pg_is_one", "pg_gt_one", "pg_continues", "pg_present",
    # semantic (neighbour similarity in embedding space)
    "emb_sim_prev", "emb_sim_next", "emb_sim_delta",
    # first-page / last-page lexical cues (multilingual, target-taxonomy oriented)
    "opener", "ref_line", "salutation", "prev_closing",
]

GEOM_FEATURES = [
    "size_ratio", "d_size_ratio", "d_max_size", "d_body_size",
    "d_top_margin", "cur_top_margin", "d_ink", "profile_dist",
    "cur_is_blank", "prev_is_blank", "d_n_lines", "d_bold_frac",
]

# Isolated, never shipped, measured for the report. `email_hdr` is the strongest content
# signal on an email-heavy corpus and near-worthless on invoices; `archive_id_changed` is
# the label stamped onto the paper by the archival process. Handing either to a tree model
# lets it explain most of the variance and starves every feature that has to do the real
# work on an unseen corpus.
CORPUS_FEATURES = ["email_hdr", "email_hdr_ge3"]
LEAK_FEATURES = ["archive_id_changed"]

ALL_FEATURES = TEXT_FEATURES + GEOM_FEATURES + CORPUS_FEATURES + LEAK_FEATURES

FEATURE_GROUPS = {
    "lexical": TEXT_FEATURES[:5],
    "structural": TEXT_FEATURES[5:10],
    "semantic": TEXT_FEATURES[10:13],
    "opening_cues": TEXT_FEATURES[13:17],
    "geometry": GEOM_FEATURES,
    "email": CORPUS_FEATURES,
    "archive": LEAK_FEATURES,
}

NAN = float("nan")


def _page_scalars(v: PageView) -> dict:
    """Everything computable from a single page, before any pairing."""
    text = v.text or ""
    pg = find_page_number(text)
    cues = first_page_cues(text)
    out = {
        "text_len": float(len(text.strip())),
        "pg_cur": float(pg[0]) if pg else NAN,
        "pg_total": float(pg[1]) if pg else NAN,
        "tokens": tokens(text),
        "email_hdr": float(email_header_score(text)),
        "lead_id": leading_id(text),
        **cues,
    }
    lay = line_layout_cues(v.lines) if v.lines is not None else {}
    out["max_size"] = lay.get("max_size", NAN)
    out["body_size"] = lay.get("body_size", NAN)
    out["size_ratio"] = lay.get("size_ratio", NAN)
    out["n_lines"] = lay.get("n_lines", NAN)
    out["bold_frac"] = lay.get("bold_frac", NAN)

    pl = v.layout or {}
    out["top_margin"] = float(pl.get("top_margin", NAN))
    out["ink_density"] = float(pl.get("ink_density", NAN))
    out["is_blank"] = float(bool(pl.get("is_blank", False))) if pl else NAN
    out["row_profile"] = pl.get("row_profile")
    return out


def build_features(views: list[PageView], emb: np.ndarray | None = None):
    """Featurise a page sequence. Returns (rows, feature_names).

    `rows` has one entry per page, in input order. Row 0 of each stream has no previous
    page, so its pair features are NaN; the caller decides what to do with it (at
    inference the first page of a packet is forced to be a boundary, which is free and
    always correct).

    Streams are respected: a feature is only computed across a pair when both pages belong
    to the same stream. Comparing the last page of one stream with the first of the next
    would inject a guaranteed false boundary signal into training.
    """
    n = len(views)
    scal = [_page_scalars(v) for v in views]
    same_prev = [False] + [views[i].stream_id == views[i - 1].stream_id
                           for i in range(1, n)]
    same_next = [views[i].stream_id == views[i + 1].stream_id
                 for i in range(n - 1)] + [False]

    if emb is not None and len(emb) != n:
        raise ValueError(f"embeddings ({len(emb)}) do not align with views ({n})")

    rows: list[dict] = []
    for i in range(n):
        s = scal[i]
        p = scal[i - 1] if same_prev[i] else None
        r: dict[str, float] = {}

        # --- lexical ---------------------------------------------------------
        r["text_len"] = s["text_len"]
        r["prev_text_len"] = p["text_len"] if p else NAN
        r["jacc_prev"] = jaccard(s["tokens"], p["tokens"]) if p else NAN
        r["d_text_len"] = s["text_len"] - p["text_len"] if p else NAN
        r["text_len_ratio"] = s["text_len"] / (p["text_len"] + 1.0) if p else NAN

        # --- structural page markers -----------------------------------------
        r["pg_cur"] = s["pg_cur"]
        r["pg_present"] = 0.0 if np.isnan(s["pg_cur"]) else 1.0
        r["pg_is_one"] = 1.0 if s["pg_cur"] == 1 else 0.0
        # The negative reading of the same marker, stated explicitly. Most multi-page
        # documents number every page, so "this page says it is page 3" fires far more
        # often than "page 1 of N" does -- and it rules a boundary out on its own.
        r["pg_gt_one"] = (1.0 if (not np.isnan(s["pg_cur"]) and s["pg_cur"] > 1)
                          else (NAN if np.isnan(s["pg_cur"]) else 0.0))
        # "the marker continues the previous one" is evidence AGAINST a boundary, and is
        # only meaningful when both pages carry a marker.
        if p and not np.isnan(s["pg_cur"]) and not np.isnan(p["pg_cur"]):
            r["pg_continues"] = 1.0 if s["pg_cur"] == p["pg_cur"] + 1 else 0.0
        else:
            r["pg_continues"] = NAN

        # --- semantic --------------------------------------------------------
        if emb is not None:
            sim_prev = float(emb[i] @ emb[i - 1]) if same_prev[i] else NAN
            sim_next = float(emb[i] @ emb[i + 1]) if same_next[i] else NAN
            r["emb_sim_prev"] = sim_prev
            r["emb_sim_next"] = sim_next
            # A page matching what FOLLOWS but not what PRECEDES is the classic
            # document-start shape, and the difference states it directly instead of
            # asking the model to discover it.
            r["emb_sim_delta"] = (sim_next - sim_prev
                                  if not (np.isnan(sim_prev) or np.isnan(sim_next))
                                  else NAN)
        else:
            r["emb_sim_prev"] = r["emb_sim_next"] = r["emb_sim_delta"] = NAN

        # --- opening / closing cues ------------------------------------------
        r["opener"] = s["opener"]
        r["ref_line"] = s["ref_line"]
        r["salutation"] = s["salutation"]
        r["prev_closing"] = p["prev_closing"] if p else NAN

        # --- geometry --------------------------------------------------------
        r["size_ratio"] = s["size_ratio"]
        r["cur_top_margin"] = s["top_margin"]
        r["cur_is_blank"] = s["is_blank"]
        r["prev_is_blank"] = p["is_blank"] if p else NAN
        for key, name in (("size_ratio", "d_size_ratio"), ("max_size", "d_max_size"),
                          ("body_size", "d_body_size"), ("top_margin", "d_top_margin"),
                          ("ink_density", "d_ink"), ("n_lines", "d_n_lines"),
                          ("bold_frac", "d_bold_frac")):
            r[name] = (s[key] - p[key]) if p else NAN
        r["profile_dist"] = (
            profile_distance(p["row_profile"], s["row_profile"])
            if p and p.get("row_profile") and s.get("row_profile")
            and not np.isnan(np.asarray(s["row_profile"], float)).all()
            else NAN
        )

        # --- corpus-specific and leakage, isolated ---------------------------
        r["email_hdr"] = s["email_hdr"]
        r["email_hdr_ge3"] = 1.0 if s["email_hdr"] >= 3 else 0.0
        if p and s["lead_id"] and p["lead_id"]:
            r["archive_id_changed"] = 1.0 if s["lead_id"] != p["lead_id"] else 0.0
        else:
            r["archive_id_changed"] = NAN

        rows.append(r)

    return rows, list(ALL_FEATURES)


def to_matrix(rows: list[dict], names: list[str]) -> np.ndarray:
    """Feature dicts -> a float32 matrix in a fixed column order.

    The column order is pinned by `names` and stored alongside the model, because
    LightGBM addresses features positionally: a reordered matrix silently produces
    plausible nonsense rather than an error.
    """
    m = np.empty((len(rows), len(names)), dtype=np.float32)
    for i, r in enumerate(rows):
        for j, k in enumerate(names):
            m[i, j] = r.get(k, NAN)
    return m
