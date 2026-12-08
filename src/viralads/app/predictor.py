"""Score one new influencer ad video with the trained models.

Two halves:

* `fit_bundles` trains a final model per feature combination on the whole
  sample (plus creator-grouped CV metrics, so the app can say how much to trust
  it) and saves each as models/<name>.joblib.
* `Predictor` loads those bundles, extracts the same features from an uploaded
  mp4 (plus optional creator/post details), and returns predictions.

Backlash: scripts/11_train_backlash.py saves models/backlash.joblib from the
YouTube comment pilot. Its score is B_hat = reach x predicted hostility, where
reach is the virality model's percentile for this video. Until that bundle
exists, `Predictor` only reports descriptive warning signals (anger, disgust,
negative valence vs. the sample), never a backlash prediction.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from viralads.evaluation.cv import cross_validate, restrict_to_common_features
from viralads.evaluation.metrics import regression_metrics
from viralads.features.metadata import build_metadata_features
from viralads.models.regressors import make_model

# name -> (feature sets, what the model needs from the user, plain-English label)
BUNDLES = {
    "video_only":     (["emotion"],             "video",          "Video only (CLIP emotion)"),
    "creator_only":   (["metadata"],            "creator",        "Creator + post details only"),
    "video_creator":  (["metadata", "emotion"], "video+creator",  "Video + creator details"),
    "brain":          (["tribe"],               "tribe",          "Brain response (TRIBE v2)"),
    "brain_emotion":  (["tribe", "emotion"],    "tribe",          "Brain + emotion (TRIBE v2 + CLIP)"),
}
MIN_TRAIN = 50  # don't ship a model fitted on fewer videos than this


# ----------------------------------------------------------------------------- training
def _load_feature_table(paths: dict, fs: str, pid: str) -> pd.DataFrame | None:
    f = paths["features"] / f"{fs}.parquet"
    if not f.exists():
        return None
    df = pd.read_parquet(f)
    return df.rename(columns={c: f"{fs}:{c}" for c in df.columns if c != pid})


def fit_bundles(cfg: dict, keys: dict, model: str = "gbm", names: list[str] | None = None,
                verbose: bool = True, restrict_to_tribe: bool = False) -> pd.DataFrame:
    """Fit and save every bundle whose feature tables exist. Returns a summary table."""
    import joblib

    paths, pid, label = cfg["paths"], keys["post_id"], keys["label"]
    out_dir = paths["models"] / "controlled" if restrict_to_tribe else paths["models"]
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = pd.read_parquet(paths["sample"])[[pid, label]]
    folds = pd.read_csv(paths["folds"])[[pid, "fold"]]
    base = sample.merge(folds, on=pid)
    if restrict_to_tribe:
        base = restrict_to_common_features(base, paths, pid)
    definitions = dict(BUNDLES)
    if restrict_to_tribe:
        definitions.update({
            "creator_brain": (["metadata", "tribe"], "tribe+creator", "Creator + brain response"),
            "all_features": (["metadata", "tribe", "emotion"], "tribe+creator", "Creator + brain + emotion"),
        })
    rows = []
    for name in names or definitions:
        sets, needs, title = definitions[name]
        tables = [_load_feature_table(paths, fs, pid) for fs in sets]
        missing = [fs for fs, t in zip(sets, tables) if t is None]
        if missing:
            rows.append({"bundle": name, "status": f"skipped: no {', '.join(missing)}.parquet"})
            continue
        df = base
        for t in tables:
            df = df.merge(t, on=pid, how="inner", validate="one_to_one")  # only videos that have every feature set
        if len(df) < MIN_TRAIN:
            rows.append({"bundle": name, "n_train": len(df),
                         "status": f"skipped: only {len(df)} videos have these features (need {MIN_TRAIN})"})
            continue
        cols = [c for c in df.columns if c not in (pid, label, "fold")]
        X, y = df[cols], df[label].astype(float)
        oof, _ = cross_validate(X, y, df["fold"], model, cfg["sample"]["seed"])
        ref = pd.Series(np.nan, index=df.index)
        for f in df["fold"].unique():
            test = df["fold"] == f
            ref[test] = y[~test].mean()
        final = make_model(model, cfg["sample"]["seed"]).fit(X, y)
        bundle = {
            "name": name, "title": title, "needs": needs, "feature_sets": sets, "columns": cols,
            "model": final, "model_type": model, "target": label, "n_train": len(df), "controlled": restrict_to_tribe,
            "cv": regression_metrics(y, oof), "mean_predictor": regression_metrics(y, ref),
            "label_values": np.sort(y.to_numpy()),
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        joblib.dump(bundle, out_dir / f"{name}.joblib")
        rows.append({"bundle": name, "n_train": len(df), "n_features": len(cols),
                     "cv_spearman": bundle["cv"]["spearman"], "cv_mae": bundle["cv"]["mae"],
                     "mean_predictor_mae": bundle["mean_predictor"]["mae"], "status": "saved"})
    summary = pd.DataFrame(rows)
    if verbose:
        print(summary.round(3).to_string(index=False))
    return summary


# ----------------------------------------------------------------------------- inference
def _ratio_label(height: float, width: float) -> str:
    """SMP-Video stores resolution as e.g. '540p' (the short side)."""
    short = min(height, width)
    return f"{min((360, 480, 540, 720), key=lambda r: abs(r - short))}p"


def tribe_available() -> tuple[bool, str]:
    """TRIBE v2 runs only with the tribev2 package and a CUDA GPU (it needs ~30-40 GB)."""
    import importlib
    import importlib.util

    importlib.invalidate_caches()  # see packages pip-installed after the kernel started
    if importlib.util.find_spec("tribev2") is None:
        return False, "tribev2 package not installed (run the install cell on a GPU runtime)"
    try:
        import torch
    except ImportError:
        return False, "PyTorch not installed"
    if not torch.cuda.is_available():
        return False, "no CUDA GPU on this machine"
    gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    name = torch.cuda.get_device_name(0)
    if gb < 30:
        return True, f"{name} ({gb:.0f} GB), below the ~30 GB TRIBE needs; it may run out of memory"
    return True, f"{name} ({gb:.0f} GB)"


def probe_video(path: str | Path) -> dict:
    """Height, width and duration (s) of an mp4, read with OpenCV."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open {path}. Is it a valid video file?")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    info = {"video_height": cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
            "video_width": cap.get(cv2.CAP_PROP_FRAME_WIDTH),
            "video_duration": round(n / fps) if n else np.nan}
    cap.release()
    return info


class Predictor:
    """Loads saved bundles and scores new videos. Heavy models load on first use."""

    def __init__(self, cfg: dict, keys: dict):
        import joblib

        self.cfg, self.keys = cfg, keys
        self.paths, self.pid = cfg["paths"], keys["post_id"]
        mdir = self.paths["models"]
        self.bundles = {p.stem: joblib.load(p) for p in sorted(mdir.glob("*.joblib"))} if mdir.exists() else {}
        self.backlash = self.bundles.pop("backlash", None)
        self._scorer = None
        self._sample = None
        self._emotion_ref = None

    # -- lazy resources
    @property
    def scorer(self):
        if self._scorer is None:
            from viralads.features.emotion import ClipEmotionScorer
            self._scorer = ClipEmotionScorer(self.cfg["emotion"]["clip_model"])
        return self._scorer

    @property
    def sample(self) -> pd.DataFrame:
        if self._sample is None:
            self._sample = pd.read_parquet(self.paths["sample"])
        return self._sample

    @property
    def emotion_reference(self) -> pd.DataFrame | None:
        if self._emotion_ref is None:
            f = self.paths["features"] / "emotion.parquet"
            self._emotion_ref = pd.read_parquet(f) if f.exists() else pd.DataFrame()
        return self._emotion_ref if len(self._emotion_ref) else None

    # -- features
    def emotion_features(self, video_path) -> tuple[dict, pd.DataFrame]:
        """Same per-video features as scripts/06, plus the per-frame timeline for plotting."""
        from viralads.features.emotion import summarize_frame_scores
        from viralads.features.frames import sample_frames

        e = self.cfg["emotion"]
        frames, times = sample_frames(video_path, e["frames_per_second"], e["max_seconds"])
        if not frames:
            raise IOError(f"No frames could be read from {video_path}")
        scores = self.scorer.score(frames)
        feats = summarize_frame_scores(scores, times, e["opening_seconds"])
        timeline = scores.assign(t=times)
        return feats, timeline

    def metadata_features(self, video_path, creator: dict) -> dict:
        """Build model-1 features for one new post exactly as scripts/02 did for the sample.

        The new row is appended to the training sample before encoding, so log
        transforms and one-hot columns come out identical, then only that row is kept.
        """
        raw = {**probe_video(video_path)}
        raw["video_ratio"] = _ratio_label(raw["video_height"], raw["video_width"])
        raw["video_format"] = "mp4"
        raw["post_time"] = pd.Timestamp(creator.get("post_time") or datetime.now()).tz_localize(None)
        raw["post_suggested_words"] = np.array([], dtype=object)
        for k in ("post_content", "post_text_language", "post_location", "music_title",
                  "user_follower_count", "user_following_count", "user_heart_count",
                  "user_likes_count", "user_video_count", "user_digg_count", "music_duration"):
            v = creator.get(k)
            raw[k] = v if v not in ("", None) else np.nan
        if pd.isna(raw.get("music_duration")):
            raw["music_duration"] = raw["video_duration"]
        # Heart and likes counts are the same quantity in SMP-Video.
        if pd.isna(raw["user_likes_count"]):
            raw["user_likes_count"] = raw["user_heart_count"]
        sample = self.sample
        new = pd.DataFrame([{c: raw.get(c, np.nan) for c in sample.columns}])
        new[self.pid] = "__new__"
        both = pd.concat([sample, new], ignore_index=True)
        # Same id columns as scripts/02_build_sample.py.
        id_cols = [self.keys["post_id"], self.keys["user_id"], self.keys.get("video_path"),
                   self.keys["label"]]
        feats, _ = build_metadata_features(both, [c for c in id_cols if c],
                                           self.cfg["features"]["exclude_patterns"],
                                           self.cfg["features"]["max_onehot_levels"])
        return feats.iloc[-1].to_dict()

    # -- prediction
    def _score_bundle(self, b: dict, feats: dict) -> float:
        x = pd.DataFrame([{c: feats.get(c, np.nan) for c in b["columns"]}])
        return float(b["model"].predict(x)[0])

    def predict(self, video_path, creator: dict | None = None, use_tribe: bool | None = None) -> dict:
        """Run every applicable model on one video. Returns features, predictions and signals.

        use_tribe=None runs TRIBE v2 only when tribe_available() says it can.
        """
        creator = creator or {}
        if use_tribe is None:
            use_tribe = tribe_available()[0]
        has_creator = creator.get("user_follower_count") not in (None, "")
        emo, timeline = self.emotion_features(video_path)
        feats = {f"emotion:{k}": v for k, v in emo.items()}
        if has_creator:
            meta = self.metadata_features(video_path, creator)
            feats.update({f"metadata:{k}": v for k, v in meta.items()})
        if use_tribe:
            feats.update({f"tribe:{k}": v for k, v in self.tribe_features(video_path).items()})

        rows = []
        for name, b in self.bundles.items():
            sets = set(b["feature_sets"])
            if "metadata" in sets and not has_creator:
                status = "needs creator details"
            elif "tribe" in sets and not use_tribe:
                status = "needs TRIBE (GPU)"
            else:
                status = "ok"
            row = {"model": b["title"], "bundle": name, "status": status,
                   "cv_spearman": b["cv"]["spearman"], "cv_mae": b["cv"]["mae"], "n_train": b["n_train"]}
            if status == "ok":
                s = self._score_bundle(b, feats)
                row["score"] = s
                row["percentile"] = 100.0 * np.searchsorted(b["label_values"], s) / len(b["label_values"])
            rows.append(row)
        preds = pd.DataFrame(rows)
        if len(preds):  # runnable models first, most reliable (CV Spearman) on top
            preds = (preds.assign(_skip=preds["status"].ne("ok"))
                     .sort_values(["_skip", "cv_spearman"], ascending=[True, False])
                     .drop(columns="_skip").reset_index(drop=True))
        return {"features": feats, "timeline": timeline, "virality": preds, "used_tribe": use_tribe,
                "backlash": self.backlash_report(feats, timeline, creator, preds)}

    def tribe_features(self, video_path) -> dict:
        from viralads.config import REPO_ROOT
        from viralads.features.tribe import TribeRunner, load_destrieux_masks, summarize_tribe

        t = self.cfg["tribe"]
        if not hasattr(self, "_tribe"):
            self._tribe = TribeRunner(t["model_id"], str(REPO_ROOT / t["cache_folder"]))
            self._masks = load_destrieux_masks()
        preds = self._tribe.predict(str(video_path))
        return summarize_tribe(preds, self._masks, t["seconds_per_timestep"], t["opening_seconds"])

    def backlash_report(self, feats: dict, timeline: pd.DataFrame | None = None, creator: dict | None = None,
                        virality: pd.DataFrame | None = None) -> dict:
        """A real prediction if models/backlash.joblib exists; otherwise descriptive signals only."""
        if self.backlash is not None and self.backlash.get("kind") == "reach_x_neg" and timeline is not None:
            from viralads.backlash.features import app_features
            from viralads.backlash.model import score_with_bundle

            creator = creator or {}
            X = app_features(timeline, self.cfg["emotion"]["opening_seconds"],
                             creator.get("post_content"), creator.get("user_follower_count"))
            # Engagement half of B: the most reliable virality model that ran on this video.
            reach, reach_model = None, None
            if virality is not None and len(virality) and "percentile" in virality:
                ok = virality[virality["status"] == "ok"]
                if len(ok):
                    reach, reach_model = float(ok.iloc[0]["percentile"]) / 100.0, ok.iloc[0]["model"]
            out = score_with_bundle(self.backlash, X, reach)
            return {"kind": "model", "title": self.backlash["title"], "cv_spearman": self.backlash["cv"]["spearman"],
                    "cv_spearman_neg": self.backlash["cv"].get("spearman_neg"),
                    "n_train": self.backlash["n_train"], "reach_model": reach_model, **out}
        if self.backlash is not None:
            b = self.backlash
            s = self._score_bundle(b, feats)  # missing features become NaN (gbm handles them)
            pct = 100.0 * np.searchsorted(b["label_values"], s) / len(b["label_values"])
            return {"kind": "model", "title": b["title"], "score": s, "percentile": pct,
                    "cv_spearman": b["cv"]["spearman"]}
        ref = self.emotion_reference
        signals = []
        checks = [("emo_anger_mean", "Anger in frames", True),
                  ("emo_disgust_mean", "Disgust in frames", True),
                  ("valence_min", "Most negative moment (valence low point)", False),
                  ("valence_mean", "Overall negativity (valence)", False)]
        for col, label, higher_is_risk in checks:
            v = feats.get(f"emotion:{col}")
            if v is None:
                continue
            pct = None
            if ref is not None and col in ref and len(ref) >= 20:
                r = np.sort(ref[col].dropna().to_numpy())
                pct = 100.0 * np.searchsorted(r, v) / len(r)
                if not higher_is_risk:
                    pct = 100.0 - pct
            signals.append({"signal": label, "value": v, "risk_percentile": pct})
        return {"kind": "signals", "signals": pd.DataFrame(signals),
                "n_reference": 0 if ref is None else len(ref)}


def bundle_status(cfg: dict) -> pd.DataFrame:
    """What's trained, for a quick look in the notebook."""
    import joblib

    mdir = cfg["paths"]["models"]
    rows = []
    for p in sorted(mdir.glob("*.joblib")) if mdir.exists() else []:
        b = joblib.load(p)
        rows.append({"bundle": p.stem, "model": b["title"], "n_train": b["n_train"],
                     "cv_spearman": b["cv"]["spearman"], "cv_mae": b["cv"]["mae"],
                     "trained_at": b["trained_at"]})
    return pd.DataFrame(rows)
