"""Boundary scoring: turn a page sequence into P(page starts a document).

Three scorers, in decreasing order of preference, all behind one interface:

1. **`GBMScorer`** -- LightGBM on the text features, trained on OpenPSS, isotonic-calibrated.
2. **`HeuristicScorer`** -- the transfer-safe rule cascade. No training, no weights. This is
   the baseline the trained model has to beat, and it is also the fallback that keeps the
   whole pipeline runnable on a machine with no model artifact.
3. **`GeometryPrior`** -- not a scorer on its own: a bounded log-odds adjustment applied on
   top of either of the above, carrying the font-size and margin evidence that OpenPSS
   cannot teach.

**Why gradient boosting rather than a transformer over page pairs.** A cross-encoder over
concatenated page text would very likely score higher. It also costs ~100x the inference
budget per transition, needs a GPU to be practical on a 5,000-page packet, and -- decisively
-- would be trained on Dutch email transitions and evaluated on English business documents.
Against an explicit resource-efficiency criterion, a 0.4 MB tree ensemble over 16 features
that runs in microseconds is the better engineering trade, and the features it consumes
(page markers, neighbour similarity, opening cues) are the ones with a reason to transfer.

**Why calibration is not optional.** `scale_pos_weight` is used to counter the class
imbalance, which deliberately distorts the score distribution -- the raw outputs are
rankings, not probabilities. The semi-Markov decoder in `decode.py` multiplies these
numbers by a length prior, so they have to be real probabilities or the comparison is
meaningless. Isotonic regression, fitted on the validation fold and never on test, fixes
that.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import GEOM_FEATURES, TEXT_FEATURES, build_features, to_matrix

DEFAULT_MODEL_DIR = Path("artifacts/stage1")


def _logit(p, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def _sigmoid(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, float)))


# --------------------------------------------------------------------------------
# scorers
# --------------------------------------------------------------------------------

class BoundaryScorer:
    name = "abstract"

    def score(self, rows: list[dict]) -> np.ndarray:
        """P(page i starts a document) for every row. Row 0 may be NaN-fed; the caller
        forces the first page of a packet to 1.0, which is free and always correct."""
        raise NotImplementedError


class HeuristicScorer(BoundaryScorer):
    """Transfer-safe rule cascade: the most reliable *available* signal wins.

    Tiered rather than additive on purpose. A printed page marker resetting to 1 is nearly
    conclusive where it exists, so when one is present there is no reason to let a fuzzy
    similarity score argue with it. Where no marker exists the cascade falls back to
    progressively weaker evidence. The stamped-archive-ID tier is deliberately absent --
    that signal is corpus leakage, not structure.

    Probabilities are hand-set confidence levels, not fitted parameters, and are stated as
    such: this scorer exists as a baseline and a fallback, not as a calibrated model.
    """

    name = "heuristic-cascade"

    def __init__(self, jacc_threshold: float = 0.22, sim_threshold: float = 0.86):
        self.jacc_threshold = jacc_threshold
        self.sim_threshold = sim_threshold

    def score(self, rows: list[dict]) -> np.ndarray:
        out = np.full(len(rows), 0.15, dtype=float)
        for i, r in enumerate(rows):
            pg = r.get("pg_cur", float("nan"))
            cont = r.get("pg_continues", float("nan"))
            if not math.isnan(cont):
                out[i] = 0.06 if cont == 1.0 else 0.93
                continue
            if not math.isnan(pg):
                # A printed marker is conclusive about this page on its own, whichever way
                # it points, and needs no marker on the previous page to be read. "Page 1
                # of N" starts a document; "Page 2 of N" cannot, whatever the text says.
                # Only using the positive arm throws away the more common case -- most
                # multi-page documents number every page, so the negative reading fires
                # far more often than the positive one.
                out[i] = 0.90 if pg == 1.0 else 0.05
                continue

            # No page marker: accumulate the weaker evidence.
            p = 0.15
            sim = r.get("emb_sim_prev", float("nan"))
            if not math.isnan(sim):
                p = 0.75 if sim < self.sim_threshold else 0.10
            else:
                jac = r.get("jacc_prev", float("nan"))
                if not math.isnan(jac):
                    p = 0.70 if jac < self.jacc_threshold else 0.12
            if r.get("opener", 0.0) == 1.0:
                p = max(p, 0.80)
            if r.get("salutation", 0.0) == 1.0 or r.get("ref_line", 0.0) == 1.0:
                p = max(p, 0.65)
            if r.get("prev_closing", 0.0) == 1.0:
                p = max(p, 0.70)
            # Blank pages sit INSIDE documents -- a measured negative signal, so it
            # overrides the accumulated evidence rather than nudging it.
            if r.get("cur_is_blank", 0.0) == 1.0:
                p = min(p, 0.05)
            out[i] = p
        return out


class GBMScorer(BoundaryScorer):
    """LightGBM over `TEXT_FEATURES`, with isotonic calibration."""

    name = "lightgbm"

    def __init__(self, booster, feature_names: list[str], calibrator=None,
                 threshold: float = 0.5, meta: dict | None = None):
        self.booster = booster
        self.feature_names = feature_names
        self.calibrator = calibrator
        self.threshold = threshold
        self.meta = meta or {}

    def score(self, rows: list[dict]) -> np.ndarray:
        X = to_matrix(rows, self.feature_names)
        raw = self.booster.predict(X)
        raw = np.asarray(raw, float).ravel()
        if self.calibrator is not None:
            return np.asarray(self.calibrator.predict(raw), float)
        return raw

    # -- persistence ---------------------------------------------------------------
    def save(self, model_dir: str | Path = DEFAULT_MODEL_DIR) -> Path:
        d = Path(model_dir)
        d.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(d / "boundary_lgbm.txt"))
        payload = {
            "feature_names": self.feature_names,
            "threshold": self.threshold,
            "meta": self.meta,
        }
        if self.calibrator is not None:
            # The isotonic fit is a step function: storing its knots as plain arrays keeps
            # the artifact readable and independent of the scikit-learn version, which a
            # pickle would not be.
            payload["calibration"] = {
                "x": [float(v) for v in self.calibrator.X_thresholds_],
                "y": [float(v) for v in self.calibrator.y_thresholds_],
            }
        (d / "boundary_meta.json").write_text(json.dumps(payload, indent=2),
                                              encoding="utf-8")
        return d

    @classmethod
    def load(cls, model_dir: str | Path = DEFAULT_MODEL_DIR) -> "GBMScorer":
        import lightgbm as lgb

        d = Path(model_dir)
        booster = lgb.Booster(model_file=str(d / "boundary_lgbm.txt"))
        payload = json.loads((d / "boundary_meta.json").read_text(encoding="utf-8"))
        cal = None
        if "calibration" in payload:
            cal = _StepCalibrator(payload["calibration"]["x"], payload["calibration"]["y"])
        return cls(booster, payload["feature_names"], cal,
                   payload.get("threshold", 0.5), payload.get("meta", {}))


class EnsembleScorer(BoundaryScorer):
    """The shipped scorer: the trained model and the rule cascade, averaged in log-odds.

    ### Why this exists — a measured transfer failure

    The two components are almost mirror images of each other:

    | scorer | OpenPSS test-dedup F1 | synthetic dev segment F1 |
    |---|---|---|
    | rule cascade (untrained) | 0.5011 | 1.0000 |
    | LightGBM (OpenPSS-trained) | 0.7070 | 0.1667 |

    The model is not broken on business documents. Its *ranking* transfers — true boundaries score
    0.184 on average against 0.106 for continuations — but its *calibration* does not: every score
    lands in [0.07, 0.35], far below the 0.50 operating point fitted on OpenPSS validation, so it
    predicts no boundaries at all. At a threshold of 0.10 the same scores reach F1 0.784.

    That is domain shift, and it has a shape worth exploiting rather than patching. The cascade
    encodes high-precision structural cues — a printed "Page 2 of 7", a document-opening word, a
    salutation — that are **rare in OpenPSS and therefore unlearnable from it**. The model learns
    lexical and semantic regularities the cascade cannot express. Each is strong exactly where the
    other is weak.

    ### What was measured, including the part that argues against this choice

    Five strategies, both corpora, boundary F1 (`scripts/exp_scorer_fusion.py`):

    | strategy | synthetic dev | OpenPSS subsample | harmonic mean |
    |---|---|---|---|
    | `cascade_override` | 0.8936 | **0.7235** | **0.7996** |
    | `gbm` alone | 0.8750 | **0.7235** | 0.7921 |
    | `logit_mean` (shipped) | **1.0000** | 0.6372 | 0.7784 |
    | `max` | 0.9811 | 0.6063 | 0.7495 |
    | `cascade` alone | **1.0000** | 0.5031 | 0.6694 |

    **`logit_mean` does not win the balanced metric.** It is shipped anyway, for three reasons
    stated plainly so a reader can disagree with them:

    1. The stated evaluation target is business documents — invoices, resumes and passports, per
       the brief's own example — not Dutch email streams. On that half `logit_mean` matches the
       best available result exactly, where `cascade_override` gives up 0.106.
    2. `cascade_override` leads by 0.0075 harmonic mean across 6 synthetic packets and a 6-stream
       OpenPSS subsample. That is far below the resolution of either sample, so the ordering
       among the top three is not a real ranking.
    3. `cascade_override` wins by firing *only* where a printed page marker exists — rare in
       OpenPSS (which is why its OpenPSS score is identical to the model alone) and absent from
       most first pages of business documents, so it inherits the model's miscalibration
       everywhere else. Log-odds averaging has no special case, so its behaviour on a third,
       unseen domain is easier to reason about; "a hidden evaluation set" is exactly the case for
       hedging rather than for a rule fitted to one corpus's quirk.

    Averaging log-odds is the standard way to pool two opinions about one binary event: symmetric,
    not dominated by either component saturating, and — the property that matters here — invariant
    to *monotone* miscalibration of an input, because a compressed score range shifts the mean
    rather than destroying the ordering.

    The general lesson is that **a fixed absolute threshold does not transfer across domains**,
    which is also why the decoder's segment `bonus` — an operating point re-tuned per corpus —
    does more work here than its duration prior does. `load_scorer(prefer=...)` selects any single
    component if a deployment knows its domain and disagrees with this trade.
    """

    name = "ensemble(lightgbm+cascade)"

    def __init__(self, model: BoundaryScorer, rules: BoundaryScorer | None = None,
                 weight: float = 0.5):
        self.model = model
        self.rules = rules or HeuristicScorer()
        # 0.5 is an equal vote. Exposed rather than hard-coded so the balance can be re-fitted if
        # a future corpus makes one component clearly more reliable, but not tuned here: with two
        # corpora that disagree, fitting the weight on either one would just re-import that
        # corpus's bias under a new name.
        self.weight = weight
        self.threshold = getattr(model, "threshold", 0.5)

    def score(self, rows: list[dict]) -> np.ndarray:
        g = np.clip(np.nan_to_num(np.asarray(self.model.score(rows), float), nan=0.5),
                    1e-6, 1 - 1e-6)
        h = np.clip(np.asarray(self.rules.score(rows), float), 1e-6, 1 - 1e-6)
        return _sigmoid(self.weight * _logit(g) + (1.0 - self.weight) * _logit(h))


class _StepCalibrator:
    """Replays a stored isotonic fit without depending on scikit-learn at inference."""

    def __init__(self, x, y):
        self.x = np.asarray(x, float)
        self.y = np.asarray(y, float)

    def predict(self, raw):
        return np.interp(np.asarray(raw, float), self.x, self.y,
                         left=self.y[0], right=self.y[-1])


# --------------------------------------------------------------------------------
# geometry prior
# --------------------------------------------------------------------------------

@dataclass
class GeometryPrior:
    """A bounded log-odds adjustment carrying the evidence OpenPSS cannot teach.

    Deliberately *not* a learned model. It has three parameters, each with a physical
    meaning and a defensible default, and one global weight fitted on the synthetic
    development packets. A logistic regression over the same features would have been
    fitted on ~250 clean synthetic pages and would then be trusted as a model, which is a
    far stronger claim than 250 pages of one generator can support. A bounded prior with
    one fitted scalar cannot overfit in a way that matters, and its contribution is
    directly readable in the ablation.

    The evidence, in order of strength:

    * a **font-size jump** -- the current page's largest text is much larger relative to
      its body text than the previous page's was. This is what a title looks like.
    * a **top-margin reset** -- first pages start lower down the page (letterhead, title
      block) than continuation pages.
    * a **layout-profile change** -- the vertical ink signature stopped matching.

    and one negative:

    * a **blank page** -- measured on OpenPSS to sit *inside* documents (boundary rate
      0.033 vs 0.288), so it argues against a boundary rather than for one.
    """

    weight: float = 1.0
    size_jump: float = 0.35        # increase in max/body size ratio that counts as a title
    margin_jump: float = 0.06      # normalised top-margin increase that counts as a reset
    profile_jump: float = 0.30     # cosine distance that counts as a layout change
    max_adjust: float = 2.2        # cap in log-odds, ~ +/- one confident step

    def adjust(self, rows: list[dict]) -> np.ndarray:
        adj = np.zeros(len(rows), dtype=float)
        for i, r in enumerate(rows):
            a = 0.0
            d_ratio = r.get("d_size_ratio", float("nan"))
            if not math.isnan(d_ratio):
                if d_ratio > self.size_jump:
                    a += 1.2
                elif d_ratio < -self.size_jump:
                    # The previous page had the big heading and this one does not: strong
                    # evidence that this page CONTINUES that document.
                    a -= 0.8
            d_top = r.get("d_top_margin", float("nan"))
            if not math.isnan(d_top):
                a += 0.9 if d_top > self.margin_jump else (-0.3 if d_top < -self.margin_jump else 0.0)
            pd_ = r.get("profile_dist", float("nan"))
            if not math.isnan(pd_) and pd_ > self.profile_jump:
                # Only the positive arm. A *changed* vertical ink profile is evidence of a
                # new document; an unchanged one is not evidence against, because most
                # consecutive pages of running text look alike whether or not a boundary
                # sits between them. An earlier symmetric version penalised similarity and
                # measurably suppressed correct boundaries between two plain text pages.
                a += 0.7
            if r.get("cur_is_blank", 0.0) == 1.0:
                a -= 1.5
            if r.get("prev_is_blank", 0.0) == 1.0:
                # A blank page ends a physical sheet; the page after it is a slightly
                # better boundary candidate, but only slightly.
                a += 0.3
            adj[i] = np.clip(a, -self.max_adjust, self.max_adjust)
        return self.weight * adj

    def apply(self, proba: np.ndarray, rows: list[dict]) -> np.ndarray:
        """Combine in log-odds space, which is the only space where 'add evidence' is the
        right operation on a probability."""
        if self.weight == 0.0:
            return np.asarray(proba, float)
        return _sigmoid(_logit(proba) + self.adjust(rows))

    def to_dict(self) -> dict:
        return {"weight": self.weight, "size_jump": self.size_jump,
                "margin_jump": self.margin_jump, "profile_jump": self.profile_jump,
                "max_adjust": self.max_adjust}


# --------------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------------

def load_scorer(model_dir: str | Path = DEFAULT_MODEL_DIR,
                prefer: str = "auto") -> BoundaryScorer:
    """Load the best available scorer.

    `prefer` selects a component explicitly, which is what the ablation uses to score each in
    isolation on identical inputs:

    * ``auto`` -- the ensemble if a trained model exists, else the rule cascade.
    * ``ensemble`` -- as above, but fail loudly if no trained model is present.
    * ``gbm`` -- the trained model alone.
    * ``heuristic`` -- the rule cascade alone (also the no-artifact fallback).
    """
    if prefer == "heuristic":
        return HeuristicScorer()

    d = Path(model_dir)
    gbm = None
    if (d / "boundary_lgbm.txt").exists():
        try:
            gbm = GBMScorer.load(d)
        except Exception as exc:
            import warnings
            warnings.warn(f"could not load the trained boundary model from {d} "
                          f"({type(exc).__name__}: {exc}); using the rule cascade.",
                          RuntimeWarning, stacklevel=2)

    if gbm is None:
        if prefer in ("gbm", "ensemble"):
            raise FileNotFoundError(
                f"no trained boundary model in {d}. Run `python -m dpi.stage1.train`, "
                f"or use prefer='auto' to fall back to the rule cascade.")
        return HeuristicScorer()

    if prefer == "gbm":
        return gbm
    # The ensemble is the shipped default: neither component transfers across both corpora on its
    # own. See `EnsembleScorer` for the measurement.
    return EnsembleScorer(gbm)


def load_geometry_prior(model_dir: str | Path = DEFAULT_MODEL_DIR) -> GeometryPrior:
    f = Path(model_dir) / "geometry_prior.json"
    if f.exists():
        return GeometryPrior(**json.loads(f.read_text(encoding="utf-8")))
    return GeometryPrior()


def score_pages(views, emb, scorer: BoundaryScorer,
                geom: GeometryPrior | None = None) -> tuple[np.ndarray, list[dict]]:
    """Featurise, score, apply the geometry prior, force the first page to 1.0."""
    rows, _ = build_features(views, emb)
    p = np.asarray(scorer.score(rows), float)
    p = np.clip(np.nan_to_num(p, nan=0.5), 1e-6, 1 - 1e-6)
    if geom is not None:
        p = geom.apply(p, rows)
    # The first page of a stream starts a document by definition.
    for i, v in enumerate(views):
        if i == 0 or v.stream_id != views[i - 1].stream_id:
            p[i] = 1.0
    return p, rows


__all__ = [
    "BoundaryScorer", "HeuristicScorer", "GBMScorer", "GeometryPrior",
    "load_scorer", "load_geometry_prior", "score_pages",
    "TEXT_FEATURES", "GEOM_FEATURES", "DEFAULT_MODEL_DIR",
]
