"""Train and cross-validate one model on one or more feature sets.

The four capstone models are the same script with different feature sets:

    python scripts/04_train.py --features metadata        --name m1_baseline
    python scripts/04_train.py --features emotion         --name m2_emotion
    python scripts/04_train.py --features tribe           --name m3_tribe
    python scripts/04_train.py --features tribe emotion   --name m4_tribe_emotion

Each feature set is data/features/<name>.parquet keyed by post id. All runs use
data/processed/folds.csv, so their out-of-fold predictions can be compared pairwise
with scripts/05_compare.py.
"""
import argparse
import json

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from viralads.config import load_config
from viralads.evaluation.cv import cross_validate, restrict_to_common_features
from viralads.evaluation.metrics import regression_metrics

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--features", nargs="+", default=["metadata"])
p.add_argument("--model", choices=["ridge", "gbm"], default="gbm")
p.add_argument("--name", default=None, help="run name (default: features_model)")
p.add_argument("--target", default=None, help="label column (default: detected SMP label)")
p.add_argument("--restrict-to-tribe", action="store_true", help="Use the shared metadata/emotion/TRIBE cohort")
args = p.parse_args()

cfg = load_config(args.config)
paths = cfg["paths"]
keys = json.loads((paths["sample"].parent / "keys.json").read_text())
pid = keys["post_id"]
target = args.target or keys["label"]

sample = pd.read_parquet(paths["sample"])[[pid, target]]
folds = pd.read_csv(paths["folds"])[[pid, "fold"]]
df = sample.merge(folds, on=pid)
if args.restrict_to_tribe:
    df = restrict_to_common_features(df, paths, pid)
feature_cols = []
for fs in args.features:
    f = pd.read_parquet(paths["features"] / f"{fs}.parquet")
    f = f.rename(columns={c: f"{fs}:{c}" for c in f.columns if c != pid})
    feature_cols += [c for c in f.columns if c != pid]
    df = df.merge(f, on=pid, how="inner", validate="one_to_one")

X, y = df[feature_cols], df[target].astype(float)
oof, per_fold = cross_validate(X, y, df["fold"], args.model, cfg["sample"]["seed"])

# Reference: predict the training-fold mean. Any useful model must beat this.
ref = pd.Series(np.nan, index=df.index)
for f in df["fold"].unique():
    test = df["fold"] == f
    ref[test] = y[~test].mean()

name = args.name or f"{'+'.join(args.features)}_{args.model}"
if args.restrict_to_tribe:
    name += "_controlled"
run_dir = paths["runs"] / name
run_dir.mkdir(parents=True, exist_ok=True)
pd.DataFrame({pid: df[pid], "fold": df["fold"], "y": y, "pred": oof}).to_csv(run_dir / "oof.csv", index=False)
per_fold.to_csv(run_dir / "per_fold.csv", index=False)
summary = {"name": name, "features": args.features, "model": args.model, "target": target,
           "controlled": args.restrict_to_tribe, "n": len(df), "n_features": len(feature_cols),
           "overall": regression_metrics(y, oof), "mean_predictor": regression_metrics(y, ref)}
(run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

print(f"Run {name}: {len(df)} videos, {len(feature_cols)} features, {args.model}")
print(per_fold.round(3).to_string(index=False))
for k in ("spearman", "mae", "mape"):
    print(f"  {k:<9} model {summary['overall'][k]:.3f}   mean-predictor {summary['mean_predictor'][k]:.3f}")
print(f"Saved to {run_dir}")
