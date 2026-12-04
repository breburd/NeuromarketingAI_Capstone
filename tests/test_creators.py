import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from viralads.app.creators import CreatorLookupError, clean_name, lookup_creator  # noqa: E402


class Resp:
    def __init__(self, data, code=200):
        self._d, self.status_code = data, code

    def json(self):
        return self._d


class Fake:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def _hit(self, url, kw):
        self.calls.append((url, kw))
        for key, fn in self.routes.items():
            if key in url:
                return fn(kw)
        raise AssertionError(url)

    def get(self, url, **kw):
        return self._hit(url, kw)

    def post(self, url, **kw):
        return self._hit(url, kw)


def test_clean_name():
    assert clean_name("https://www.youtube.com/@MrBeast/videos") == "@MrBeast"
    assert clean_name(" https://www.tiktok.com/@some.one ") == "@some.one"
    assert clean_name("@handle") == "@handle"


def test_youtube_handle_then_search_fallback(monkeypatch):
    monkeypatch.setenv("YOUTUBE_API_KEY", "K")

    def channels(kw):
        p = kw["params"]
        if p.get("forHandle") == "@known" or p.get("id") == "UCfound":
            return Resp({"items": [{"snippet": {"title": "Known"},
                                    "statistics": {"subscriberCount": "1200", "videoCount": "45"}}]})
        return Resp({"items": []})

    s = Fake({"channels": channels,
              "search": lambda kw: Resp({"items": [{"snippet": {"channelId": "UCfound"}}]})})
    c = lookup_creator("YouTube", "known", s)
    assert c["followers"] == 1200 and c["videos"] == 45 and c["following"] is None
    c2 = lookup_creator("YouTube", "Some Display Name", s)
    assert c2["display_name"] == "Known" and any("search" in u for u, _ in s.calls)


def test_tiktok_research_api(monkeypatch):
    monkeypatch.setenv("TIKTOK_CLIENT_KEY", "a")
    monkeypatch.setenv("TIKTOK_CLIENT_SECRET", "b")
    s = Fake({"oauth/token": lambda kw: Resp({"access_token": "T"}),
              "research/user/info": lambda kw: Resp({"data": {"display_name": "Tik", "follower_count": 9,
                                                              "following_count": 8, "likes_count": 7,
                                                              "video_count": 6}, "error": {"code": "ok"}})})
    c = lookup_creator("TikTok", "@tik", s)
    assert (c["followers"], c["following"], c["likes"], c["videos"]) == (9, 8, 7, 6)
    body = [kw for u, kw in s.calls if "user/info" in u][0]
    assert body["json"] == {"username": "tik"} and body["headers"]["Authorization"] == "Bearer T"


def test_instagram_business_discovery(monkeypatch):
    monkeypatch.setenv("IG_ACCESS_TOKEN", "T")
    monkeypatch.setenv("IG_USER_ID", "123")
    s = Fake({"graph.facebook.com": lambda kw: Resp({"business_discovery": {
        "username": "brand", "followers_count": 500, "follows_count": 50, "media_count": 70}})})
    c = lookup_creator("Instagram", "@brand", s)
    assert c["followers"] == 500 and c["following"] == 50 and c["likes"] is None
    assert "username(brand)" in s.calls[0][1]["params"]["fields"]


def test_missing_keys_give_plain_message(monkeypatch):
    for k in ("TIKTOK_CLIENT_KEY", "TIKTOK_CLIENT_SECRET"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(CreatorLookupError, match="TIKTOK_CLIENT_KEY"):
        lookup_creator("TikTok", "someone")
    with pytest.raises(CreatorLookupError, match="name"):
        lookup_creator("YouTube", "  ")


def test_network_errors_are_caught(monkeypatch):
    monkeypatch.setenv("YOUTUBE_API_KEY", "K")

    class Boom:
        def get(self, *a, **k):
            raise ConnectionError("down")
    with pytest.raises(CreatorLookupError, match="(?i)type the numbers in"):
        lookup_creator("YouTube", "@x", Boom())
