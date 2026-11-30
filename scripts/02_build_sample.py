"""Merge the tables, draw the sample, assign creator-grouped folds, build model 1 features.

    python scripts/02_build_sample.py            # 500 videos (config default)
    python scripts/02_build_sample.py --n 200    # smaller, if TRIBE is slow

Outputs (all git-ignored):
    data/interim/smp_train_merged.parquet   every labelled train post
    data/processed/sample.parquet           the sample
    data/processed/folds.csv                post id -> fold (shared by all models)
    data/processed/keys.json                detected column names
    data/features/metadata.parquet          model 1 features
"""
import argparse
import json

import _bootstrap  # noqa: F401
from viralads.config import load_config, load_env
from viralads.data.sample import assign_folds, stratified_sample
from viralads.data.smp_video import detect_keys, load_tables, merge_tables
from viralads.features.metadata import build_metadata_features

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--n", type=int, default=None, help="sample size (default from config)")
args = p.parse_args()

cfg = load_config(args.config)
load_env()
ds, paths = cfg["dataset"], cfg["paths"]

tables = load_tables(ds["repo_id"], ds["configs"], ds["split"], paths["raw_tables"])
keys = detect_keys(tables, ds)
if not keys["label"]:
    raise SystemExit("No label column found. Set dataset.label_col in the config.")
print("Keys:", keys)

merged = merge_tables(tables, keys)
paths["merged"].parent.mkdir(parents=True, exist_ok=True)
merged.to_parquet(paths["merged"], index=False)
print(f"Merged: {len(merged):,} labelled posts from {merged[keys['user_id']].nunique():,} creators")

n = args.n or cfg["sample"]["n_videos"]
sample = stratified_sample(merged, keys["label"], n, cfg["sample"]["n_strata"], cfg["sample"]["seed"])
paths["sample"].parent.mkdir(parents=True, exist_ok=True)
sample.to_parquet(paths["sample"], index=False)

folds = assign_folds(sample, keys["post_id"], keys["user_id"], cfg["cv"]["n_folds"])
folds.to_csv(paths["folds"], index=False)
(paths["sample"].parent / "keys.json").write_text(json.dumps(keys, indent=2))
print(f"Sample: {len(sample)} posts, {sample[keys['user_id']].nunique()} creators, "
      f"label mean {sample[keys['label']].mean():.2f} (full set {merged[keys['label']].mean():.2f})")
print("Fold sizes:", folds["fold"].value_counts().sort_index().to_dict())

id_cols = [c for c in (keys["post_id"], keys["user_id"], keys["video_path"]) if c]
feats, dropped = build_metadata_features(sample, id_cols + [keys["label"]],
                                         cfg["features"]["exclude_patterns"],
                                         cfg["features"]["max_onehot_levels"])
feats.insert(0, keys["post_id"], sample[keys["post_id"]].values)
paths["features"].mkdir(parents=True, exist_ok=True)
feats.to_parquet(paths["features"] / "metadata.parquet", index=False)
print(f"Metadata features: {feats.shape[1] - 1} columns")
if dropped:
    print("Dropped as possible leakage (check this list):", dropped)
