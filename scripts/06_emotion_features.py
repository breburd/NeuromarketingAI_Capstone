"""Write data/features/emotion.parquet (model 2) from the downloaded sample videos.

    pip install -e ".[emotion]"
    python scripts/06_emotion_features.py --limit 5     # try a few first
    python scripts/06_emotion_features.py               # all videos (resumes if stopped)

Uses zero-shot CLIP as a stand-in for a LIRIS-ACCEDE readout. Runs on CPU
(slow, roughly 5-20 s per video) or GPU. Needs scripts/03_download_videos.py first.
"""
import argparse
import json

import _bootstrap  # noqa: F401
from viralads.config import load_config, load_env
from viralads.features.cache import safe_name, video_paths_from_manifest, write_feature_table
from viralads.features.emotion import ClipEmotionScorer, emotion_features_for_video

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--limit", type=int, default=None)
args = p.parse_args()

cfg = load_config(args.config)
load_env()
paths, ecfg = cfg["paths"], cfg["emotion"]
keys = json.loads((paths["sample"].parent / "keys.json").read_text())
pid = keys["post_id"]
videos = video_paths_from_manifest(paths["sample"].parent / "video_manifest.csv", pid, args.limit)

cache = paths["interim"] / "emotion"
cache.mkdir(parents=True, exist_ok=True)
todo = {k: v for k, v in videos.items() if not (cache / f"{safe_name(k)}.json").exists()}
print(f"{len(videos)} videos, {len(videos) - len(todo)} already done, {len(todo)} to score")

if todo:
    scorer = ClipEmotionScorer(ecfg["clip_model"])
    print(f"CLIP on {scorer.device}")
    for i, (k, path) in enumerate(todo.items(), 1):
        try:
            feats = emotion_features_for_video(path, scorer, ecfg["frames_per_second"],
                                               ecfg["max_seconds"], ecfg["opening_seconds"])
        except Exception as e:  # skip unreadable videos, keep going
            print(f"  skip {k}: {e}")
            continue
        (cache / f"{safe_name(k)}.json").write_text(json.dumps({pid: k, **feats}))
        if i % 10 == 0:
            print(f"  {i}/{len(todo)}")

df = write_feature_table(cache, pid, paths["features"] / "emotion.parquet")
print(f"Wrote {paths['features'] / 'emotion.parquet'}: {len(df)} videos x {df.shape[1] - 1} features")
