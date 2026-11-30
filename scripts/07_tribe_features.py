"""Write data/features/tribe.parquet (model 3) from the downloaded sample videos.

Run this on a big GPU (Colab A100 or a cluster). TRIBE v2 needs roughly
30-40 GB of GPU memory for full video + audio + text input.

    pip install -e ".[tribe]"
    pip install "tribev2 @ git+https://github.com/facebookresearch/tribev2.git"
    python scripts/07_tribe_features.py --limit 3    # time it first
    python scripts/07_tribe_features.py              # all videos, resumes if stopped

Raw predictions are saved per video in data/interim/tribe/*.npy (float16), so
you can re-summarise with different regions later without rerunning TRIBE:
    python scripts/07_tribe_features.py --summarize-only
"""
import argparse
import json
import time

import numpy as np

import _bootstrap  # noqa: F401
from viralads.config import REPO_ROOT, load_config, load_env
from viralads.features.cache import safe_name, video_paths_from_manifest, write_feature_table
from viralads.features.tribe import TribeRunner, load_destrieux_masks, summarize_tribe

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--limit", type=int, default=None)
p.add_argument("--summarize-only", action="store_true", help="skip TRIBE, rebuild features from saved .npy")
args = p.parse_args()

cfg = load_config(args.config)
load_env()
paths, tcfg = cfg["paths"], cfg["tribe"]
keys = json.loads((paths["sample"].parent / "keys.json").read_text())
pid = keys["post_id"]
videos = video_paths_from_manifest(paths["sample"].parent / "video_manifest.csv", pid, args.limit)

raw_dir = paths["interim"] / "tribe"
row_dir = paths["interim"] / "tribe_rows"
raw_dir.mkdir(parents=True, exist_ok=True)
row_dir.mkdir(parents=True, exist_ok=True)

if not args.summarize_only:
    todo = {k: v for k, v in videos.items() if not (raw_dir / f"{safe_name(k)}.npy").exists()}
    print(f"{len(videos)} videos, {len(videos) - len(todo)} already predicted, {len(todo)} to run")
    if todo:
        runner = TribeRunner(tcfg["model_id"], str(REPO_ROOT / tcfg["cache_folder"]))
        for i, (k, path) in enumerate(todo.items(), 1):
            t0 = time.time()
            try:
                preds = runner.predict(path)
            except Exception as e:
                print(f"  skip {k}: {e}")
                continue
            np.save(raw_dir / f"{safe_name(k)}.npy", preds.astype(np.float16))
            print(f"  {i}/{len(todo)} {k}: preds {preds.shape} in {time.time() - t0:.0f}s")

masks = load_destrieux_masks()
for k in videos:
    f = raw_dir / f"{safe_name(k)}.npy"
    if not f.exists():
        continue
    feats = summarize_tribe(np.load(f), masks, tcfg["seconds_per_timestep"], tcfg["opening_seconds"])
    (row_dir / f"{safe_name(k)}.json").write_text(json.dumps({pid: k, **feats}))

df = write_feature_table(row_dir, pid, paths["features"] / "tribe.parquet")
print(f"Wrote {paths['features'] / 'tribe.parquet'}: {len(df)} videos x {df.shape[1] - 1} features")
