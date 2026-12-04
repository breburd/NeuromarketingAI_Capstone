"""Collect sponsored YouTube Shorts with the YouTube Data API v3 (no video download).

What it collects, per video: title, description, tags, duration, publish time,
views/likes/comment count, the paid-product-placement flag, channel subscriber
count, the creator's typical views over recent uploads (for relative reach),
the thumbnail image, and up to N top-level comments with like counts.

Quota (default 10,000 units/day): search costs 100 per call, everything else 1.
Twelve queries x 1 page plus details and comments for ~300 videos is about 2,000.
The API key is read from YOUTUBE_API_KEY in .env. Never put it in code.
"""
from __future__ import annotations

import os
import re
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

API = "https://www.googleapis.com/youtube/v3/"


class YouTubeClient:
    def __init__(self, api_key: str | None = None, session=None, pause: float = 0.05):
        self.key = api_key or os.environ.get("YOUTUBE_API_KEY")
        if not self.key:
            raise SystemExit("Set YOUTUBE_API_KEY in .env")
        if session is None:
            import requests
            session = requests.Session()
        self.s = session
        self.pause = pause
        self.units = 0

    def get(self, endpoint: str, cost: int = 1, **params) -> dict:
        params["key"] = self.key
        r = self.s.get(API + endpoint, params=params, timeout=30)
        self.units += cost
        time.sleep(self.pause)
        if r.status_code != 200:
            try:
                reason = r.json()["error"]["errors"][0]["reason"]
            except Exception:
                reason = f"http_{r.status_code}"
            raise YouTubeError(reason)
        return r.json()

    # --- endpoints ---------------------------------------------------------
    def search_ids(self, query: str, pages: int = 1, published_before: str | None = None,
                   language: str = "en") -> list[str]:
        ids, token = [], None
        for _ in range(pages):
            params = dict(part="id", q=query, type="video", videoDuration="short", maxResults=50,
                          relevanceLanguage=language, order="relevance")
            if published_before:
                params["publishedBefore"] = published_before
            if token:
                params["pageToken"] = token
            data = self.get("search", cost=100, **params)
            ids += [it["id"]["videoId"] for it in data.get("items", []) if "videoId" in it.get("id", {})]
            token = data.get("nextPageToken")
            if not token:
                break
        return ids

    def videos(self, ids: list[str]) -> list[dict]:
        out = []
        for i in range(0, len(ids), 50):
            data = self.get("videos", part="snippet,statistics,contentDetails,paidProductPlacementDetails",
                            id=",".join(ids[i:i + 50]))
            out += data.get("items", [])
        return out

    def channels(self, ids: list[str]) -> list[dict]:
        out = []
        for i in range(0, len(ids), 50):
            data = self.get("channels", part="statistics,contentDetails", id=",".join(ids[i:i + 50]))
            out += data.get("items", [])
        return out

    def recent_upload_ids(self, uploads_playlist: str, n: int = 25) -> list[str]:
        data = self.get("playlistItems", part="contentDetails", playlistId=uploads_playlist, maxResults=n)
        return [it["contentDetails"]["videoId"] for it in data.get("items", [])]

    def comments(self, video_id: str, max_comments: int = 200) -> tuple[list[dict], str]:
        """Top-level comments by relevance. Returns (rows, status) where status is ok/disabled/error."""
        rows, token = [], None
        try:
            while len(rows) < max_comments:
                params = dict(part="snippet", videoId=video_id, maxResults=100, order="relevance",
                              textFormat="plainText")
                if token:
                    params["pageToken"] = token
                data = self.get("commentThreads", **params)
                for it in data.get("items", []):
                    sn = it["snippet"]["topLevelComment"]["snippet"]
                    rows.append({"video_id": video_id, "comment_id": it["id"],
                                 "text": sn.get("textOriginal") or sn.get("textDisplay", ""),
                                 "likes": int(sn.get("likeCount", 0)),
                                 "replies": int(it["snippet"].get("totalReplyCount", 0)),
                                 "published_at": sn.get("publishedAt")})
                token = data.get("nextPageToken")
                if not token:
                    break
        except YouTubeError as e:
            return rows, "disabled" if e.reason == "commentsDisabled" else f"error:{e.reason}"
        return rows[:max_comments], "ok"


class YouTubeError(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


# --- parsing ---------------------------------------------------------------
def iso_duration_seconds(d: str | None) -> float:
    m = re.fullmatch(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", d or "")
    if not m:
        return float("nan")
    days, h, mi, s = (int(x) if x else 0 for x in m.groups())
    return float(days * 86400 + h * 3600 + mi * 60 + s)


DISCLOSURE = re.compile(r"#ad\b|#sponsored|#partner|paid partnership|sponsored by|#gifted|in partnership with|"
                        r"thanks to .{1,40} for sponsoring|#collab", re.I)


def parse_video(item: dict, now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    sn, st, cd = item.get("snippet", {}), item.get("statistics", {}), item.get("contentDetails", {})
    published = pd.Timestamp(sn.get("publishedAt"))
    age_days = max((now - published.to_pydatetime()).total_seconds() / 86400, 1.0)
    text = f"{sn.get('title', '')}\n{sn.get('description', '')}"
    thumbs = sn.get("thumbnails", {})
    thumb = next((thumbs[k]["url"] for k in ("maxres", "standard", "high", "medium", "default") if k in thumbs), None)
    return {
        "video_id": item["id"], "channel_id": sn.get("channelId"), "channel_title": sn.get("channelTitle"),
        "title": sn.get("title", ""), "description": sn.get("description", ""),
        "tags": "|".join(sn.get("tags", [])), "published_at": sn.get("publishedAt"),
        "age_days": age_days, "duration_s": iso_duration_seconds(cd.get("duration")),
        "views": float(st.get("viewCount", np.nan)), "likes": float(st.get("likeCount", np.nan)),
        "comment_count": float(st.get("commentCount", np.nan)),
        "paid_placement": bool(item.get("paidProductPlacementDetails", {}).get("hasPaidProductPlacement", False)),
        "disclosure_in_text": bool(DISCLOSURE.search(text)),
        "thumbnail_url": thumb, "language": sn.get("defaultAudioLanguage") or sn.get("defaultLanguage"),
    }


def creator_baselines(client: YouTubeClient, channel_items: list[dict], exclude: set[str],
                      n_recent: int = 25) -> pd.DataFrame:
    """Median log1p(views) over each creator's recent uploads, excluding the pilot videos themselves."""
    rows = []
    for ch in channel_items:
        uploads = ch.get("contentDetails", {}).get("relatedPlaylists", {}).get("uploads")
        med, n = np.nan, 0
        if uploads:
            try:
                ids = [v for v in client.recent_upload_ids(uploads, n_recent) if v not in exclude]
                views = [float(v["statistics"].get("viewCount", np.nan)) for v in client.videos(ids)]
                views = [v for v in views if np.isfinite(v)]
                if views:
                    med, n = float(np.median(np.log1p(views))), len(views)
            except YouTubeError:
                pass
        rows.append({"channel_id": ch["id"],
                     "subscribers": float(ch.get("statistics", {}).get("subscriberCount", np.nan)),
                     "channel_video_count": float(ch.get("statistics", {}).get("videoCount", np.nan)),
                     "baseline_log_views": med, "baseline_n": n})
    return pd.DataFrame(rows)
