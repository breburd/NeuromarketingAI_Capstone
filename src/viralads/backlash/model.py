"""Backlash-risk model:  B_hat = reach_hat x neg_hat.

This mirrors the label definition (and the capstone idea that backlash needs
both high engagement and strongly negative response):

  neg model    ridge on pre-posting features -> logit(neg_share)
  reach model  ridge on the same features    -> reach percentile (pilot only)

In the app, reach_hat comes from the virality model trained on SMP-Video (its
predicted popularity percentile), so virality and backlash share one engagement
estimate and the pilot only has to teach the negativity side.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EPS = 1e-3


def _ridge():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         RidgeCV(alphas=np.logspace(-2, 4, 13)))


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def expit(x):
    return 1 / (1 + np.exp(-np.asarray(x, float)))


def _spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[ok], b[ok]).statistic) if ok.sum() > 2 else float("nan")


class BacklashModel:
    def __init__(self, feature_cols: list[str]):
        self.feature_cols = feature_cols
        self.neg = _ridge()
        self.reach = _ridge()

    def fit(self, X: pd.DataFrame, neg_share, reach_pct):
        self.neg.fit(X[self.feature_cols], logit(neg_share))
        self.reach.fit(X[self.feature_cols], np.asarray(reach_pct, float))
        return self

    def predict(self, X: pd.DataFrame, reach_pct=None) -> pd.DataFrame:
        neg = expit(self.neg.predict(X[self.feature_cols]))
        reach = (np.clip(self.reach.predict(X[self.feature_cols]), 0, 1) if reach_pct is None
                 else np.asarray(reach_pct, float))
        return pd.DataFrame({"neg_hat": neg, "reach_hat": reach, "B_hat": neg * reach}, index=X.index)

    def drivers(self, x: pd.DataFrame, top: int = 5) -> list[tuple[str, float]]:
        """Features pushing predicted negativity up or down for one video (standardised value x coef)."""
        imp, sc, rg = self.neg.named_steps.values()
        z = sc.transform(imp.transform(x[self.feature_cols]))[0]
        contrib = z * rg.coef_
        order = np.argsort(-np.abs(contrib))[:top]
        return [(self.feature_cols[i], float(contrib[i])) for i in order]


def cross_validate_backlash(df: pd.DataFrame, feature_cols: list[str], n_folds: int = 5) -> tuple[pd.DataFrame, dict]:
    """Creator-grouped CV. Returns out-of-fold predictions and summary metrics."""
    groups = df["channel_id"]
    k = min(n_folds, groups.nunique())
    oof = pd.DataFrame(index=df.index, columns=["neg_hat", "reach_hat", "B_hat", "fold"], dtype=float)
    for f, (tr, te) in enumerate(GroupKFold(n_splits=k).split(df, groups=groups)):
        m = BacklashModel(feature_cols).fit(df.iloc[tr], df["neg_share"].iloc[tr], df["reach_pct"].iloc[tr])
        p = m.predict(df.iloc[te])
        oof.iloc[te, :3] = p.values
        oof.iloc[te, 3] = f
    # reference: every video gets the training mean negativity
    ref_neg = np.array([df["neg_share"][oof["fold"] != f].mean() for f in oof["fold"]])
    metrics = {
        "n_videos": int(len(df)), "n_creators": int(groups.nunique()), "n_folds": int(k),
        "spearman_neg": _spearman(df["neg_share"], oof["neg_hat"]),
        "spearman_reach": _spearman(df["reach_pct"], oof["reach_hat"]),
        "spearman_B": _spearman(df["B"], oof["B_hat"]),
        "mae_B": float(np.nanmean(np.abs(df["B"] - oof["B_hat"]))),
        "mae_B_mean_neg_reference": float(np.nanmean(np.abs(df["B"] - ref_neg * oof["reach_hat"]))),
    }
    # hypothesis check for the report: does evoked valence relate to backlash?
    for col in ("img_valence", "img_arousal", "img_emo_anger", "img_emo_disgust", "disclosure", "hard_sell",
                "log_followers"):
        if col in df:
            metrics[f"spearman_{col}_vs_neg"] = _spearman(df[col], df["neg_share"])
    return oof, metrics


FEATURE_LABELS = {
    "img_valence": "pleasant imagery in the opening", "img_arousal": "exciting, high-energy opening",
    "img_emo_anger": "angry-looking opening", "img_emo_disgust": "disgust-looking opening",
    "img_emo_joy": "joyful opening", "img_emo_sadness": "sad opening", "img_emo_fear": "fearful opening",
    "img_emo_surprise": "surprising opening", "disclosure": "ad disclosure in caption (#ad etc.)",
    "hard_sell": "hard-sell phrases (codes, links, % off)", "txt_caps_ratio": "ALL-CAPS caption",
    "txt_exclaims_per_word": "exclamation marks", "txt_has_question": "question in caption",
    "txt_hashtags": "number of hashtags", "txt_emoji": "number of emoji", "log_followers": "creator size",
}


def make_bundle(df: pd.DataFrame, feature_cols: list[str], metrics: dict, oof: pd.DataFrame) -> dict:
    """Final model on all pilot videos, in the bundle format the app loads (models/backlash.joblib)."""
    from datetime import datetime, timezone

    model = BacklashModel(feature_cols).fit(df, df["neg_share"], df["reach_pct"])
    return {
        "name": "backlash", "kind": "reach_x_neg", "title": "Backlash pilot (YouTube Shorts)",
        "model": model, "columns": feature_cols, "n_train": int(len(df)),
        "cv": {"spearman": metrics["spearman_B"], "mae": metrics["mae_B"],
               "spearman_neg": metrics["spearman_neg"]},
        "metrics": metrics,
        "label_values": np.sort(df["B"].to_numpy(float)),
        "neg_values": np.sort(df["neg_share"].to_numpy(float)),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def score_with_bundle(bundle: dict, X: pd.DataFrame, reach_pct: float | None = None) -> dict:
    """Score one video. reach_pct (0-1) should come from the virality model when available."""
    m: BacklashModel = bundle["model"]
    X = X.reindex(columns=m.feature_cols)
    p = m.predict(X, reach_pct=None if reach_pct is None else [reach_pct]).iloc[0]
    b = float(p["B_hat"])
    pct = 100.0 * np.searchsorted(bundle["label_values"], b) / len(bundle["label_values"])
    drivers = pd.DataFrame([{"factor": FEATURE_LABELS.get(f, f),
                             "effect on hostility": "raises" if c > 0 else "lowers",
                             "weight": round(c, 3)} for f, c in m.drivers(X)])
    return {"score": b, "percentile": pct, "negativity": float(p["neg_hat"]),
            "reach_percentile": float(p["reach_hat"]) * 100, "reach_source": "pilot" if reach_pct is None
            else "virality model", "drivers": drivers}
