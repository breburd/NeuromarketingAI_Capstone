"""Collect the backlash pilot: sponsored YouTube Shorts, their thumbnails and comments.

    python scripts/09_collect_youtube.py                       # search with the queries in the config
    python scripts/09_collect_youtube.py --video-ids seeds.txt # add specific videos (one id or URL per line)

Needs YOUTUBE_API_KEY in .env. No video files are downloaded: only metadata,
the thumbnail image and comment text. Re-running adds new videos and skips
ones already collected.

Outputs (git-ignored) in data/raw/youtube/:
    videos.parquet       one row per video, with creator subscribers and baseline views
    comments.parquet     top-level comments with like counts
    thumbnails/<id>.jpg
    candidates.csv       screening sheet: set keep to FALSE for videos that are not
                         sponsored influencer ads, then rerun scripts 10 and 11
"""
import argparse
import re
from datetime import datetime, timedelta, timezone

import pandas as pd

import _bootstrap  # noqa: F401
from viralads.backlash.youtube import YouTubeClient, YouTubeError, creator_baselines, parse_video
from viralads.config import REPO_ROOT, load_config, load_env

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--video-ids", default=None, help="text file of video ids or URLs to include")
p.add_argument("--no-search", action="store_true", help="only collect --video-ids")
p.add_argument("--max-duration", type=float, default=180, help="seconds; Shorts are up to 3 minutes")
args = p.parse_args()

cfg = load_config(args.config)
load_env()
bc = cfg["backlash"]
out = REPO_ROOT / bc["out_dir"]
(out / "thumbnails").mkdir(parents=True, exist_ok=True)
yt = YouTubeClient()

old_videos = pd.read_parquet(out / "videos.parquet") if (out / "videos.parquet").exists() else pd.DataFrame()
old_comments = pd.read_parquet(out / "comments.parquet") if (out / "comments.parquet").exists() else pd.DataFrame()
have = set(old_videos["video_id"]) if len(old_videos) else set()

# 1. candidate ids
ids = []
if args.video_ids:
    for line in open(args.video_ids):
        m = re.search(r"(?:v=|shorts/|youtu\.be/)?([A-Za-z0-9_-]{11})", line.strip())
        if m:
            ids.append(m.group(1))
if not args.no_search:
    before = (datetime.now(timezone.utc) - timedelta(days=bc["min_age_days"])).strftime("%Y-%m-%dT%H:%M:%SZ")
    for q in bc["queries"]:
        try:
            found = yt.search_ids(q, pages=bc["pages_per_query"], published_before=before)
        except YouTubeError as e:
            print(f"  search '{q}' failed: {e.reason}")
            if e.reason in ("quotaExceeded", "dailyLimitExceeded"):
                break
            continue
        print(f"  '{q}': {len(found)} results")
        ids += found
ids = [i for i in dict.fromkeys(ids) if i not in have]
print(f"{len(ids)} new candidate videos")
if not ids:
    raise SystemExit("Nothing new to collect.")

# 2. details, filtered to short videos
videos = pd.DataFrame([parse_video(v) for v in yt.videos(ids)])
videos = videos[videos["duration_s"] <= args.max_duration].reset_index(drop=True)
print(f"{len(videos)} are {args.max_duration:.0f} s or shorter")

# 3. creators: subscribers and typical views (for relative reach)
channels = yt.channels(videos["channel_id"].dropna().unique().tolist())
base = creator_baselines(yt, channels, exclude=set(videos["video_id"]), n_recent=bc["creator_baseline_videos"])
videos = videos.merge(base, on="channel_id", how="left")

# 4. thumbnails and comments
import requests  # noqa: E402

rows, status = [], {}
for i, r in enumerate(videos.itertuples(index=False), 1):
    if r.thumbnail_url:
        try:
            img = requests.get(r.thumbnail_url, timeout=30)
            if img.ok:
                (out / "thumbnails" / f"{r.video_id}.jpg").write_bytes(img.content)
        except requests.RequestException:
            pass
    c, st = yt.comments(r.video_id, bc["max_comments"])
    rows += c
    status[r.video_id] = st
    if i % 20 == 0:
        print(f"  {i}/{len(videos)} videos, {len(rows)} comments, {yt.units} quota units used")
videos["comments_status"] = videos["video_id"].map(status)
videos["keep"] = videos["paid_placement"] | videos["disclosure_in_text"]
videos["collected_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

all_videos = pd.concat([old_videos, videos], ignore_index=True)
all_comments = pd.concat([old_comments, pd.DataFrame(rows)], ignore_index=True)
all_videos.to_parquet(out / "videos.parquet", index=False)
all_comments.to_parquet(out / "comments.parquet", index=False)

# Screening sheet. Keeps any edits you already made to older rows.
sheet = all_videos[["video_id", "channel_title", "title", "paid_placement", "disclosure_in_text",
                    "views", "comment_count", "comments_status", "keep"]].copy()
sheet.insert(1, "url", "https://www.youtube.com/shorts/" + sheet["video_id"])
if (out / "candidates.csv").exists():
    prev = pd.read_csv(out / "candidates.csv")[["video_id", "keep"]]
    sheet = sheet.drop(columns="keep").merge(prev, on="video_id", how="left")
    default_keep = all_videos.set_index("video_id")["keep"]
    sheet["keep"] = sheet["keep"].where(sheet["keep"].notna(), sheet["video_id"].map(default_keep))
sheet.to_csv(out / "candidates.csv", index=False)

print(f"\nTotal: {len(all_videos)} videos ({int(all_videos['keep'].sum())} flagged as sponsored), "
      f"{len(all_comments)} comments. Comments disabled on "
      f"{int((all_videos['comments_status'] == 'disabled').sum())} videos.")
print(f"Quota used this run: about {yt.units} units (free limit 10,000/day).")
print(f"Next: open {out / 'candidates.csv'}, set keep to FALSE for non-ads, then run scripts/10_label_comments.py")
