"""Download the mp4s for the sampled posts only (about 7 MB each, ~3.5 GB for 500).

    python scripts/03_download_videos.py
    python scripts/03_download_videos.py --limit 10    # quick test

Needs HF_TOKEN in .env (or `hf auth login`) and the SMP license accepted.
Videos stay local and git-ignored: the license does not allow redistribution.
"""
import argparse
import json

import pandas as pd

import _bootstrap  # noqa: F401
from viralads.config import load_config, load_env
from viralads.data.videos import download_sample_videos

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--limit", type=int, default=None)
args = p.parse_args()

cfg = load_config(args.config)
load_env()
keys = json.loads((cfg["paths"]["sample"].parent / "keys.json").read_text())
sample = pd.read_parquet(cfg["paths"]["sample"])
if args.limit:
    sample = sample.head(args.limit)
manifest = download_sample_videos(sample, keys, cfg["dataset"]["repo_id"], cfg["paths"]["videos"])
out = cfg["paths"]["sample"].parent / "video_manifest.csv"
manifest.to_csv(out, index=False)
print(f"{manifest['ok'].sum()}/{len(manifest)} videos available. Manifest: {out}")
