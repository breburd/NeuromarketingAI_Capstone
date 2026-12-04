"""Compute backlash labels B, train the backlash model, and save it for the app.

    python scripts/11_train_backlash.py
    python scripts/11_train_backlash.py --no-images   # skip CLIP thumbnail scoring (text + size only)

B = reach percentile x shrunk negativity share (see viralads.backlash.labels).
Model: B_hat = reach_hat x neg_hat, evaluated with creator-grouped CV.
Saves models/backlash.joblib, which the Gradio app (scripts/08_app.py) picks up
automatically; in the app, reach comes from the virality model's percentile.

Outputs:
    data/processed/backlash_pilot.parquet   labels + features per video
    reports/runs/backlash/                  metrics.json, oof.csv
    models/backlash.joblib
"""
import argparse
import json

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from viralads.backlash.features import build_pilot_features
from viralads.backlash.labels import backlash_labels
from viralads.backlash.model import cross_validate_backlash, make_bundle
from viralads.config import REPO_ROOT, load_config

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--no-images", action="store_true")
args = p.parse_args()

cfg = load_config(args.config)
bc, paths = cfg["backlash"], cfg["paths"]
yt_dir = REPO_ROOT / bc["out_dir"]

videos = pd.read_parquet(yt_dir / "videos.parquet").drop_duplicates("video_id")
if (yt_dir / "candidates.csv").exists():  # honour the screening sheet
    keep = pd.read_csv(yt_dir / "candidates.csv").set_index("video_id")["keep"]
    keep = keep.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
    videos["keep"] = videos["video_id"].map(keep).fillna(videos["keep"]).astype(bool)
comments = pd.read_parquet(yt_dir / "comments_labeled.parquet")

n_all = len(videos)
videos = videos[videos["keep"]]
labels = backlash_labels(videos, comments[comments["video_id"].isin(videos["video_id"])], bc["prior_strength"])
disabled = int((labels["comments_status"] == "disabled").sum())
labels = labels[labels["n_comments_sampled"].fillna(0) >= bc["min_comments"]].reset_index(drop=True)
print(f"{n_all} collected -> {len(videos)} kept as sponsored -> {len(labels)} with >= {bc['min_comments']} "
      f"comments ({disabled} had comments disabled; list them in your limitations)")
if len(labels) < 15:
    raise SystemExit("Too few labelled videos to train. Collect more with scripts/09_collect_youtube.py.")

# Thumbnail emotion (same CLIP scorer as model 2)
thumbs = None
if not args.no_images:
    from PIL import Image

    from viralads.features.emotion import ClipEmotionScorer

    cache = yt_dir / "thumb_scores.parquet"
    thumbs = pd.read_parquet(cache) if cache.exists() else pd.DataFrame(columns=["video_id"])
    todo = [v for v in labels["video_id"] if v not in set(thumbs["video_id"])
            and (yt_dir / "thumbnails" / f"{v}.jpg").exists()]
    if todo:
        scorer = ClipEmotionScorer(cfg["emotion"]["clip_model"])
        imgs = [np.asarray(Image.open(yt_dir / "thumbnails" / f"{v}.jpg").convert("RGB")) for v in todo]
        new = scorer.score(imgs).assign(video_id=todo)
        thumbs = pd.concat([thumbs, new], ignore_index=True)
        thumbs.to_parquet(cache, index=False)
    print(f"Thumbnail emotion for {labels['video_id'].isin(thumbs['video_id']).sum()} videos")

feats = build_pilot_features(labels, thumbs)
df = labels.merge(feats, on="video_id")
feature_cols = [c for c in feats.columns if c != "video_id" and df[c].notna().any() and df[c].nunique() > 1]
print(f"{len(feature_cols)} features: {', '.join(feature_cols)}")

oof, metrics = cross_validate_backlash(df, feature_cols, cfg["cv"]["n_folds"])
run_dir = paths["runs"] / "backlash"
run_dir.mkdir(parents=True, exist_ok=True)
pd.concat([df[["video_id", "channel_id", "reach_pct", "neg_share", "B"]], oof], axis=1).to_csv(
    run_dir / "oof.csv", index=False)
(run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
paths["sample"].parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(paths["sample"].parent / "backlash_pilot.parquet", index=False)

print(f"\nCreator-grouped CV on {metrics['n_videos']} videos from {metrics['n_creators']} creators:")
print(f"  Spearman, negativity share: {metrics['spearman_neg']:.2f}")
print(f"  Spearman, reach percentile: {metrics['spearman_reach']:.2f}")
print(f"  Spearman, backlash B:       {metrics['spearman_B']:.2f}")
print(f"  MAE of B: {metrics['mae_B']:.3f} (reference using mean negativity: "
      f"{metrics['mae_B_mean_neg_reference']:.3f})")
print("Hypothesis checks (Spearman with negativity share):")
for k, v in metrics.items():
    if k.startswith("spearman_") and k.endswith("_vs_neg"):
        print(f"  {k[9:-7]:<18} {v:+.2f}")

import joblib  # noqa: E402

paths["models"].mkdir(parents=True, exist_ok=True)
joblib.dump(make_bundle(df, feature_cols, metrics, oof), paths["models"] / "backlash.joblib")
print(f"\nSaved {paths['models'] / 'backlash.joblib'}. Restart the app to use it.")
