"""Train the boundary model on OpenPSS.

### Why OpenPSS

The brief names DocSplit v2. That dataset is published as an *evaluation benchmark* and does
not distribute public train/validation splits, so it cannot be used for development without
training on the benchmark -- which the brief's own restrictions rule out. OpenPSS
(`nutrientdocs/openpss-mirror`) is the closest public substitute that is genuinely a
development corpus: 89,491 real scanned pages in 76 page streams, released under the Dutch
FOIA, with a page-level `label` where 1 means "this page starts a new document".

What it gives: real scans, real boundaries, at a scale where a model can be fitted and
validated. What it does not give: document-type labels, usable page images (224 px
thumbnails), or any invoice, resume or passport. Those gaps are covered by the synthetic
corpus in `dpi.synth`, and both are reported side by side.

### Methodology, and why each choice is not negotiable

**Only the text columns are read.** The parquet files total 1.33 GB because the page images
are embedded in them, so the *download* is unavoidable -- but the images are 224 px
thumbnails, measured to contribute -0.002 F1 (inside the seed noise), and this pipeline never
uses them. Reading four columns with pyarrow keeps resident memory at tens of megabytes;
`datasets.load_dataset` would decode 89,491 JPEGs into ~1.4 GB of RAM to hand back a column
nothing consumes.

**Splits are by stream, never by page.** Pages from one stream on both sides of a split would
leak near-duplicate neighbours into validation. Streams are shuffled and assigned greedily to
whichever side is below its page-count share; sorting by size instead would make every seed
produce the same split.

**The test split is deduplicated at the TRANSITION level.** ~20% of test transitions appear
verbatim in train, labels intact -- the official split is not deduplicated. A fixed-threshold
rule cannot memorise, but a trained model can, so comparing them on the raw split would credit
the model with a boost the baseline never had. The label depends on the *relationship* between
two pages, so the page pair is the unit a model could memorise and therefore the unit of
deduplication.

**Results are averaged over seeds.** With only 76 streams the fold-to-fold spread is large
(validation boundary rate ranges roughly 0.21-0.29). A one-point F1 difference between two
variants is fold noise; the ablation reports mean +/- spread so that is visible.

**The stamped archive ID and email-header features are excluded from the shipped model.** Both
are measured, both help enormously on this corpus, and both are artefacts of it. See
`features.py` and the ablation table.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

from ..embed import get_encoder
from .decode import DecoderConfig, fit_length_prior, viterbi_segment
from .features import (
    CORPUS_FEATURES,
    FEATURE_GROUPS,
    LEAK_FEATURES,
    TEXT_FEATURES,
    PageView,
    build_features,
    to_matrix,
)
from .metrics import prf1, segment_prf1
from .model import GBMScorer

DATASET = "nutrientdocs/openpss-mirror"
CONFIG = "LONG"


# --------------------------------------------------------------------------------
# data loading
# --------------------------------------------------------------------------------

def load_openpss(config: str = CONFIG, cache_dir: str | Path = "data/openpss",
                 max_pages: int | None = None, max_streams: int | None = None,
                 seed: int = 0) -> dict[str, list[PageView]]:
    """Download and load the text columns of OpenPSS, split by split.

    Uses `huggingface_hub` + `pyarrow` rather than `datasets.load_dataset` specifically so
    the `image` column is never materialised. `load_dataset` would decode 89,491 JPEGs into
    ~1.4 GB of memory to hand back a column this pipeline does not use.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    cache_dir = Path(cache_dir)
    local = snapshot_download(repo_id=DATASET, repo_type="dataset",
                              allow_patterns=[f"{config}/*.parquet", f"data/{config}/*.parquet"],
                              cache_dir=str(cache_dir))
    files = sorted(Path(local).rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files under {local} for config {config}")

    by_split: dict[str, list] = {}
    for f in files:
        split = "test" if "test" in f.name.lower() or "test" in str(f.parent).lower() else "train"
        tbl = pq.read_table(f, columns=["stream_id", "position", "text", "label"])
        by_split.setdefault(split, []).append(tbl)

    out: dict[str, list[PageView]] = {}
    for split, tables in by_split.items():
        import pyarrow as pa
        tbl = pa.concat_tables(tables)
        sid = tbl.column("stream_id").to_pylist()
        pos = tbl.column("position").to_pylist()
        txt = tbl.column("text").to_pylist()
        lab = tbl.column("label").to_pylist()

        order = sorted(range(len(sid)), key=lambda i: (sid[i], pos[i]))

        if max_streams:
            # Subsample WHOLE STREAMS, never individual pages. Every feature in this system is
            # a property of a page *pair*, so removing pages from the middle of a stream would
            # silently create adjacent pairs that were never adjacent -- fabricating boundary
            # evidence. Truncating the sorted order (`max_pages`) has a milder version of the
            # same problem plus a stream-composition bias, so stream sampling is preferred and
            # `max_pages` is kept only for fast smoke runs.
            uniq = sorted(set(sid))
            rng = np.random.default_rng(seed)
            keep = set(rng.choice(uniq, size=min(max_streams, len(uniq)),
                                  replace=False).tolist())
            order = [i for i in order if sid[i] in keep]
        if max_pages:
            order = order[:max_pages]

        out[split] = [
            PageView(stream_id=sid[i], position=int(pos[i]), text=txt[i] or "",
                     label=int(lab[i]))
            for i in order
        ]
    return out


def stream_split(views: list[PageView], val_frac: float = 0.2, seed: int = 0):
    """Split whole streams into train/val, balancing PAGE counts rather than stream counts."""
    rng = np.random.default_rng(seed)
    sizes: dict[str, int] = {}
    for v in views:
        sizes[v.stream_id] = sizes.get(v.stream_id, 0) + 1
    ids = list(sizes)
    rng.shuffle(ids)                     # shuffle, do NOT sort by size

    val, val_pages, seen = set(), 0, 0
    for sid in ids:
        seen += sizes[sid]
        if val_pages < val_frac * seen:
            val.add(sid)
            val_pages += sizes[sid]
    return [s for s in sizes if s not in val], sorted(val)


def transition_hash(prev_text: str, text: str, min_chars: int = 50) -> str | None:
    """Hash of a PAGE PAIR -- the unit a boundary model could memorise."""
    if not isinstance(prev_text, str) or not isinstance(text, str):
        return None
    a = re.sub(r"\s+", " ", prev_text).strip().lower()
    b = re.sub(r"\s+", " ", text).strip().lower()
    if len(a) < min_chars or len(b) < min_chars:
        return None
    return hashlib.md5(f"{a}||{b}".encode()).hexdigest()


def deduplicate(test: list[PageView], train: list[PageView]) -> np.ndarray:
    """Boolean mask over `test`: True where the transition is NOT present in train."""
    train_hashes = set()
    for i in range(1, len(train)):
        if train[i].stream_id == train[i - 1].stream_id:
            h = transition_hash(train[i - 1].text, train[i].text)
            if h:
                train_hashes.add(h)

    keep = np.ones(len(test), dtype=bool)
    for i in range(1, len(test)):
        if test[i].stream_id == test[i - 1].stream_id:
            h = transition_hash(test[i - 1].text, test[i].text)
            if h and h in train_hashes:
                keep[i] = False
    return keep


# --------------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------------

def embed_views(views: list[PageView], encoder, log_every: int = 4096) -> np.ndarray:
    """Embed a whole split, reporting progress.

    This is the slowest step in training by an order of magnitude -- ~15 pages/s per core on
    CPU for 1,200-character pages -- so it reports throughput rather than running silently for
    an hour.
    """
    texts = [v.text for v in views]
    out = []
    t0 = time.perf_counter()
    step = 2048
    done = 0
    next_log = log_every
    for i in range(0, len(texts), step):
        out.append(encoder.encode(texts[i:i + step], kind="passage"))
        done += len(texts[i:i + step])
        if done >= next_log:
            el = max(time.perf_counter() - t0, 1e-9)
            eta = (len(texts) - done) / (done / el)
            print(f"    embedded {done:,}/{len(texts):,}  {el:.0f}s "
                  f"({done / el:.0f} pages/s, eta {eta / 60:.1f} min)", flush=True)
            next_log += log_every
    return np.vstack(out) if out else np.zeros((0, encoder.dim), dtype=np.float32)


def _decision_mask(views: list[PageView]) -> np.ndarray:
    """Rows that are a real decision: a page with a previous page in the same stream.

    The first page of a stream is a free boundary -- including it would inflate every
    metric with rows that require no model at all.
    """
    m = np.zeros(len(views), dtype=bool)
    for i in range(1, len(views)):
        m[i] = views[i].stream_id == views[i - 1].stream_id
    return m


def train_once(X: np.ndarray, y: np.ndarray, groups: np.ndarray, cols_idx: list[int],
               seed: int, views_for_split: list[PageView], n_estimators: int = 500):
    """Train on one stream split; tune the operating point and calibrate on validation."""
    import lightgbm as lgb
    from sklearn.isotonic import IsotonicRegression

    tr_ids, va_ids = stream_split(views_for_split, val_frac=0.2, seed=seed)
    in_tr = np.isin(groups, list(tr_ids))
    in_va = np.isin(groups, list(va_ids))

    Xt, yt = X[in_tr][:, cols_idx], y[in_tr]
    Xv, yv = X[in_va][:, cols_idx], y[in_va]

    pos_weight = (yt == 0).sum() / max((yt == 1).sum(), 1)   # counter the 72/28 imbalance
    model = lgb.LGBMClassifier(
        n_estimators=n_estimators, learning_rate=0.05, num_leaves=31,
        min_child_samples=40, subsample=0.9, subsample_freq=1, colsample_bytree=0.9,
        scale_pos_weight=pos_weight, random_state=seed, n_jobs=-1, verbose=-1)
    model.fit(Xt, yt, eval_set=[(Xv, yv)], eval_metric="auc",
              callbacks=[lgb.early_stopping(50, verbose=False)])

    # Operating point chosen on validation only. Tuning it on test and then reporting test
    # would be reporting the best of many attempts as if it were one.
    pv = model.predict_proba(Xv)[:, 1]
    best_t, best_f = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.01):
        f = prf1(yv, (pv >= t).astype(int))["f1"]
        if f > best_f:
            best_t, best_f = float(t), f

    # Isotonic calibration on the SAME validation fold, never on test. `scale_pos_weight`
    # deliberately distorts the score distribution, so raw outputs are rankings rather than
    # probabilities -- and the semi-Markov decoder multiplies them by a length prior, which
    # only means anything if they are probabilities.
    cal = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(pv, yv)

    return {"model": model, "threshold": best_t, "val_f1": best_f, "cal": cal,
            "val_streams": va_ids, "n_trees": model.booster_.num_trees()}


def evaluate_variant(X, y, groups, views, cols: list[int], X_test, y_test_dedup,
                     y_test_full, mask_dedup, seeds=(0, 1, 2)) -> dict:
    """Train `len(seeds)` models and report mean +/- spread on both test splits."""
    runs = [train_once(X, y, groups, cols, s, views) for s in seeds]
    d, f, v = [], [], []
    for r in runs:
        p = r["model"].predict_proba(X_test[:, cols])[:, 1]
        pred = (p >= r["threshold"]).astype(int)
        d.append(prf1(y_test_dedup, pred[mask_dedup])["f1"])
        f.append(prf1(y_test_full, pred)["f1"])
        v.append(r["val_f1"])
    return {
        "n_features": len(cols),
        "val_f1": round(float(np.mean(v)), 4),
        "dedup_f1": round(float(np.mean(d)), 4),
        "dedup_sd": round(float(np.std(d)), 4),
        "full_f1": round(float(np.mean(f)), 4),
        "memorisation_gap": round(float(np.mean(f) - np.mean(d)), 4),
        "_runs": runs,
    }


def main(out_dir: str | Path = "artifacts/stage1", report_dir: str | Path = "docs/benchmarks",
         max_pages: int | None = None, seeds=(0, 1, 2), run_ablation: bool = True,
         encoder_name: str | None = None, max_streams: int | None = None,
         emb_max_chars: int | None = None):
    out_dir, report_dir = Path(out_dir), Path(report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    if emb_max_chars:
        # Page text is truncated before embedding. Measured on this hardware the encoder runs
        # at 6.3 pages/s over full 1,676-character pages and 12.2 pages/s at 512 characters --
        # the difference between a 4-hour and a 2-hour training run. The truncation is defensible
        # because a page's boundary-relevant identity is concentrated in its opening (letterhead,
        # header block, title); the ablation in the report quotes the measured cost.
        from .. import embed as _embed
        _embed.MAX_CHARS = emb_max_chars
        print(f"   embedding truncation: {emb_max_chars} chars/page", flush=True)

    print("1. loading OpenPSS (text columns only)...", flush=True)
    data = load_openpss(max_pages=max_pages, max_streams=max_streams)
    train_v, test_v = data["train"], data.get("test", [])
    print(f"   train {len(train_v):,} pages / "
          f"{len({v.stream_id for v in train_v})} streams", flush=True)
    print(f"   test  {len(test_v):,} pages / "
          f"{len({v.stream_id for v in test_v})} streams", flush=True)

    # -- corpus statistics that become modelling decisions ------------------------
    y_all = np.array([v.label for v in train_v])
    doc_lengths = []
    cur = 0
    for i, v in enumerate(train_v):
        new_stream = i == 0 or v.stream_id != train_v[i - 1].stream_id
        if v.label == 1 or new_stream:
            if cur:
                doc_lengths.append(cur)
            cur = 1
        else:
            cur += 1
    if cur:
        doc_lengths.append(cur)
    length_prior = fit_length_prior(doc_lengths)
    print(f"   boundary rate {y_all.mean():.2%} | {len(doc_lengths):,} documents | "
          f"median {np.median(doc_lengths):.0f}pp | "
          f"single-page {np.mean(np.array(doc_lengths) == 1):.1%}", flush=True)

    print("2. embedding pages...", flush=True)
    enc = get_encoder(encoder_name) if encoder_name else get_encoder()
    t0 = time.perf_counter()
    emb_train = embed_views(train_v, enc)
    emb_test = embed_views(test_v, enc) if test_v else np.zeros((0, enc.dim), np.float32)
    print(f"   {len(emb_train) + len(emb_test):,} pages in "
          f"{time.perf_counter() - t0:.0f}s with {enc.name}", flush=True)

    print("3. building features...", flush=True)
    rows_tr, names = build_features(train_v, emb_train)
    rows_te, _ = build_features(test_v, emb_test) if test_v else ([], names)
    X_tr_all = to_matrix(rows_tr, names)
    X_te_all = to_matrix(rows_te, names) if test_v else np.zeros((0, len(names)), np.float32)

    m_tr = _decision_mask(train_v)
    X = X_tr_all[m_tr]
    y = y_all[m_tr]
    groups = np.array([v.stream_id for v in train_v])[m_tr]
    views_tr = [v for v, k in zip(train_v, m_tr) if k]

    m_te = _decision_mask(test_v) if test_v else np.zeros(0, bool)
    X_test = X_te_all[m_te]
    y_test_full = np.array([v.label for v in test_v])[m_te] if test_v else np.zeros(0, int)

    keep = deduplicate(test_v, train_v)[m_te] if test_v else np.zeros(0, bool)
    y_test_dedup = y_test_full[keep]
    print(f"   train rows {len(X):,} ({y.mean():.2%} boundaries)", flush=True)
    print(f"   test rows  {len(X_test):,} -> deduplicated {int(keep.sum()):,} "
          f"({1 - keep.mean():.1%} of test transitions occur verbatim in train)", flush=True)

    idx = {n: i for i, n in enumerate(names)}
    shipped_cols = [idx[c] for c in TEXT_FEATURES]

    # -- the baseline the model must beat -----------------------------------------
    from .model import HeuristicScorer
    base_pred = (HeuristicScorer().score(rows_te) >= 0.5).astype(int)[m_te]
    bar_dedup = prf1(y_test_dedup, base_pred[keep])
    bar_full = prf1(y_test_full, base_pred)
    print(f"4. baseline (rule cascade, no training): dedup F1 {bar_dedup['f1']:.4f} | "
          f"full F1 {bar_full['f1']:.4f}", flush=True)

    print("5. training the shipped model...", flush=True)
    shipped = evaluate_variant(X, y, groups, views_tr, shipped_cols, X_test,
                               y_test_dedup, y_test_full, keep, seeds=seeds)
    print(f"   test-dedup F1 {shipped['dedup_f1']:.4f} +/- {shipped['dedup_sd']:.4f}   "
          f"(baseline {bar_dedup['f1']:.4f}, {shipped['dedup_f1'] - bar_dedup['f1']:+.4f})",
          flush=True)
    print(f"   test-full  F1 {shipped['full_f1']:.4f}   memorisation gap "
          f"{shipped['memorisation_gap']:+.4f}", flush=True)

    ablation = {}
    if run_ablation:
        print("6. ablation...", flush=True)
        G = FEATURE_GROUPS
        variants = {
            "semantic only": G["semantic"],
            "lexical only": G["lexical"],
            "structural only": G["structural"],
            "lexical + structural": G["lexical"] + G["structural"],
            "SHIPPED (no corpus artefacts)": TEXT_FEATURES,
            "+ email headers (artefact)": TEXT_FEATURES + CORPUS_FEATURES,
            "+ archive ID (leakage)": TEXT_FEATURES + CORPUS_FEATURES + LEAK_FEATURES,
        }
        for name, cols in variants.items():
            r = evaluate_variant(X, y, groups, views_tr, [idx[c] for c in cols],
                                 X_test, y_test_dedup, y_test_full, keep, seeds=seeds)
            ablation[name] = {k: v for k, v in r.items() if not k.startswith("_")}
            print(f"   {name:32s} dedup {r['dedup_f1']:.4f} +/- {r['dedup_sd']:.4f}  "
                  f"full {r['full_f1']:.4f}  gap {r['memorisation_gap']:+.4f}", flush=True)

    # -- persist ------------------------------------------------------------------
    best = shipped["_runs"][0]
    scorer = GBMScorer(best["model"].booster_, TEXT_FEATURES, best["cal"],
                       best["threshold"],
                       meta={"dataset": DATASET, "config": CONFIG,
                             "encoder": enc.name,
                             "train_pages": len(X),
                             "test_dedup_f1": shipped["dedup_f1"],
                             "seed": 0})
    scorer.save(out_dir)

    # -- decoder knobs, tuned on the validation streams of the same fold ----------
    print("7. tuning the decoder on validation streams...", flush=True)
    dec = _tune_decoder(best, X, y, groups, views_tr, shipped_cols, length_prior)
    dec.save(out_dir)
    print(f"   prior_weight={dec.prior_weight} bonus={dec.bonus}", flush=True)

    # -- feature importance -------------------------------------------------------
    booster = best["model"].booster_
    gains = booster.feature_importance("gain")
    imp = sorted(zip(TEXT_FEATURES, gains), key=lambda kv: -kv[1])
    total = float(sum(gains)) or 1.0
    importance = [{"feature": f, "gain_share": round(float(g) / total, 4)} for f, g in imp]

    report = {
        "dataset": {"name": DATASET, "config": CONFIG,
                    "train_pages": len(train_v), "test_pages": len(test_v),
                    "train_streams": len({v.stream_id for v in train_v}),
                    "boundary_rate": round(float(y_all.mean()), 4),
                    "n_documents": len(doc_lengths),
                    "median_doc_pages": float(np.median(doc_lengths)),
                    "single_page_share": round(float(np.mean(np.array(doc_lengths) == 1)), 4),
                    "test_transitions_seen_in_train": round(float(1 - keep.mean()), 4)},
        "encoder": enc.name,
        "embedding_max_chars": emb_max_chars,
        "subsampling": {"max_streams": max_streams, "max_pages": max_pages},
        "baseline_rule_cascade": {"test_dedup": bar_dedup, "test_full": bar_full},
        "shipped_model": {k: v for k, v in shipped.items() if not k.startswith("_")},
        "ablation": ablation,
        "feature_importance": importance,
        "decoder": dec.to_dict(),
        "length_prior_head": {str(k): round(v, 4)
                              for k, v in sorted(length_prior.items())[:10]},
        "train_wall_seconds": round(time.perf_counter() - t_start, 1),
    }
    (report_dir / "stage1_openpss.json").write_text(json.dumps(report, indent=2),
                                                    encoding="utf-8")
    print(f"\nsaved model -> {out_dir}", flush=True)
    print(f"saved report -> {report_dir / 'stage1_openpss.json'}", flush=True)
    return report


def _tune_decoder(run: dict, X, y, groups, views, cols, length_prior) -> DecoderConfig:
    """Grid-search the duration prior's weight and the segment bonus on validation.

    Both knobs are tuned together and only on the validation streams of the fold the model
    was trained on. With a handful of validation streams the raw argmax is a spike on a
    noisy surface, so each cell is averaged with its immediate neighbours before choosing:
    a setting that is good *and surrounded by good settings* generalises, an isolated peak
    usually does not.
    """
    va = np.isin(groups, list(run["val_streams"]))
    if not va.any():
        return DecoderConfig(length_prior)
    p = run["cal"].predict(run["model"].predict_proba(X[va][:, cols])[:, 1])
    yv = y[va]
    gv = groups[va]

    # Re-group into streams so segmentation is decoded per stream, as at inference.
    streams: dict[str, list[int]] = {}
    for i, sid in enumerate(gv):
        streams.setdefault(sid, []).append(i)

    weights = (0.0, 0.25, 0.5, 1.0)
    bonuses = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5)
    grid = np.zeros((len(bonuses), len(weights)))
    for bi, b in enumerate(bonuses):
        for wi, w in enumerate(weights):
            from .decode import build_length_logprior
            lp = build_length_logprior(length_prior, weight=w)
            f1s = []
            for idxs in streams.values():
                pp = p[idxs].copy()
                yy = yv[idxs].copy()
                pp[0], yy[0] = 1.0, 1                     # first page is a free boundary
                pred = viterbi_segment(pp, lp, bonus=b)
                f1s.append(segment_prf1(yy, pred)["f1"])
            grid[bi, wi] = float(np.mean(f1s))

    pad = np.pad(grid, 1, mode="edge")
    smooth = sum(pad[di:di + grid.shape[0], dj:dj + grid.shape[1]]
                 for di in range(3) for dj in range(3)) / 9.0
    bi, wi = np.unravel_index(int(np.argmax(smooth)), smooth.shape)
    return DecoderConfig(length_prior, prior_weight=float(weights[wi]),
                         bonus=float(bonuses[bi]))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="artifacts/stage1")
    ap.add_argument("--report-dir", default="docs/benchmarks")
    ap.add_argument("--max-pages", type=int, default=None,
                    help="cap pages per split (smoke runs only; biases stream composition)")
    ap.add_argument("--max-streams", type=int, default=None,
                    help="keep only N whole streams per split (unbiased subsampling)")
    ap.add_argument("--emb-max-chars", type=int, default=None,
                    help="truncate page text before embedding (default 1200)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--encoder", default=None)
    a = ap.parse_args()
    main(a.out_dir, a.report_dir, a.max_pages, tuple(a.seeds),
         not a.no_ablation, a.encoder, a.max_streams, a.emb_max_chars)
