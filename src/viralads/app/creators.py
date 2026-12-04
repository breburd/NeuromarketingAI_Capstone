"""Look up a creator's public stats from a name, through each platform's official API.

Returns the same fields the creator model uses (SMP-Video names in brackets):
    followers  [user_follower_count]   following [user_following_count]
    likes      [user_heart_count]      videos    [user_video_count]

| Platform  | Route                                  | Needs (in .env)                          | Fields              |
|-----------|----------------------------------------|------------------------------------------|---------------------|
| YouTube   | Data API v3 channels.list              | YOUTUBE_API_KEY                          | followers, videos   |
| TikTok    | Research API user/info                 | TIKTOK_CLIENT_KEY, TIKTOK_CLIENT_SECRET  | all four            |
|           | (approved academic research access)    |                                          |                     |
| Instagram | Graph API Business Discovery           | IG_ACCESS_TOKEN, IG_USER_ID              | followers, following, videos (posts) |
|           | (business/creator accounts only)       |                                          |                     |

Anything not returned stays blank, and you can type it in. No scraping: every
route is an official API used with your own credentials.
"""
from __future__ import annotations

import os
import re

PLATFORMS = ["YouTube", "TikTok", "Instagram"]
YT = "https://www.googleapis.com/youtube/v3/"
TIKTOK_TOKEN = "https://open.tiktokapis.com/v2/oauth/token/"
TIKTOK_USER = "https://open.tiktokapis.com/v2/research/user/info/"
GRAPH = "https://graph.facebook.com/v21.0/"


class CreatorLookupError(Exception):
    """Message is shown to the person in the app, so keep it plain."""


def _session(session=None):
    if session is not None:
        return session
    import requests
    return requests.Session()


def configured(platform: str) -> tuple[bool, str]:
    need = {"YouTube": ["YOUTUBE_API_KEY"], "TikTok": ["TIKTOK_CLIENT_KEY", "TIKTOK_CLIENT_SECRET"],
            "Instagram": ["IG_ACCESS_TOKEN", "IG_USER_ID"]}[platform]
    missing = [k for k in need if not os.environ.get(k)]
    return (not missing, "" if not missing else f"add {' and '.join(missing)} to .env")


def clean_name(name: str) -> str:
    """Accept '@name', a profile URL or a plain name."""
    name = (name or "").strip()
    m = re.search(r"(?:youtube\.com/|tiktok\.com/|instagram\.com/)(@?[\w.\-]+)", name)
    if m:
        name = m.group(1)
    return name.strip("/ ")


def _int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def lookup_youtube(name: str, session=None) -> dict:
    s, key = _session(session), os.environ.get("YOUTUBE_API_KEY")
    name = clean_name(name)

    def channels(**params):
        r = s.get(YT + "channels", params={"part": "snippet,statistics", "key": key, **params}, timeout=20)
        if r.status_code != 200:
            raise CreatorLookupError(f"YouTube API error ({r.status_code}). Check YOUTUBE_API_KEY and quota.")
        return r.json().get("items", [])

    if re.fullmatch(r"UC[\w-]{22}", name):
        items = channels(id=name)
    else:
        items = channels(forHandle=name if name.startswith("@") else "@" + name)
        if not items:  # not a handle: fall back to search by name (costs 100 quota units)
            r = s.get(YT + "search", params={"part": "snippet", "type": "channel", "q": name, "maxResults": 1,
                                             "key": key}, timeout=20)
            hits = r.json().get("items", []) if r.status_code == 200 else []
            items = channels(id=hits[0]["snippet"]["channelId"]) if hits else []
    if not items:
        raise CreatorLookupError(f"No YouTube channel found for '{name}'. Try the @handle from the channel URL.")
    ch = items[0]
    st = ch.get("statistics", {})
    note = "YouTube doesn't publish following or total likes; leave them blank or type them in."
    if st.get("hiddenSubscriberCount"):
        note = "This channel hides its subscriber count. " + note
    return {"display_name": ch["snippet"]["title"], "followers": _int(st.get("subscriberCount")),
            "following": None, "likes": None, "videos": _int(st.get("videoCount")), "note": note}


def lookup_tiktok(name: str, session=None) -> dict:
    s = _session(session)
    tok = s.post(TIKTOK_TOKEN, data={"client_key": os.environ.get("TIKTOK_CLIENT_KEY"),
                                     "client_secret": os.environ.get("TIKTOK_CLIENT_SECRET"),
                                     "grant_type": "client_credentials"},
                 headers={"Content-Type": "application/x-www-form-urlencoded"}, timeout=20).json()
    if "access_token" not in tok:
        raise CreatorLookupError("TikTok rejected the client key. The Research API needs an approved "
                                 "research application.")
    r = s.post(TIKTOK_USER, params={"fields": "display_name,follower_count,following_count,likes_count,video_count"},
               json={"username": clean_name(name).lstrip("@")},
               headers={"Authorization": f"Bearer {tok['access_token']}", "Content-Type": "application/json"},
               timeout=20).json()
    err = r.get("error", {})
    if err.get("code") not in (None, "ok") or not r.get("data"):
        raise CreatorLookupError(f"TikTok lookup failed: {err.get('message') or 'user not found'}.")
    d = r["data"]
    return {"display_name": d.get("display_name"), "followers": _int(d.get("follower_count")),
            "following": _int(d.get("following_count")), "likes": _int(d.get("likes_count")),
            "videos": _int(d.get("video_count")), "note": ""}


def lookup_instagram(name: str, session=None) -> dict:
    s, user = _session(session), clean_name(name).lstrip("@")
    fields = f"business_discovery.username({user}){{username,name,followers_count,follows_count,media_count}}"
    r = s.get(GRAPH + os.environ.get("IG_USER_ID", ""), params={"fields": fields,
                                                                 "access_token": os.environ.get("IG_ACCESS_TOKEN")},
              timeout=20)
    data = r.json()
    if r.status_code != 200 or "business_discovery" not in data:
        msg = data.get("error", {}).get("message", "")
        raise CreatorLookupError("Instagram lookup failed. Business Discovery only works for business or "
                                 f"creator accounts, with a valid token. {msg}".strip())
    d = data["business_discovery"]
    return {"display_name": d.get("name") or d.get("username"), "followers": _int(d.get("followers_count")),
            "following": _int(d.get("follows_count")), "likes": None, "videos": _int(d.get("media_count")),
            "note": "Instagram doesn't publish total likes; 'videos' is the total number of posts."}


LOOKUPS = {"YouTube": lookup_youtube, "TikTok": lookup_tiktok, "Instagram": lookup_instagram}


def lookup_creator(platform: str, name: str, session=None) -> dict:
    if platform not in LOOKUPS:
        raise CreatorLookupError(f"Unknown platform '{platform}'.")
    if not clean_name(name):
        raise CreatorLookupError("Type a creator name or @handle first.")
    ok, why = configured(platform)
    if not ok:
        raise CreatorLookupError(f"{platform} lookup isn't set up: {why}. You can type the numbers in instead.")
    try:
        out = LOOKUPS[platform](name, session)
    except CreatorLookupError:
        raise
    except Exception as e:  # network trouble etc.
        raise CreatorLookupError(f"{platform} lookup failed ({type(e).__name__}). Type the numbers in instead.")
    out["platform"] = platform
    return out
