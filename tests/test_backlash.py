import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from viralads.backlash.features import app_features, build_pilot_features, text_features  # noqa: E402
from viralads.backlash.labels import backlash_labels, negativity_table  # noqa: E402
from viralads.backlash.model import cross_validate_backlash, make_bundle, score_with_bundle  # noqa: E402
from viralads.backlash.stance import agreement  # noqa: E402
from viralads.backlash.youtube import YouTubeClient, iso_duration_seconds, parse_video  # noqa: E402

STANCES = ["attack_creator", "attack_brand", "defend", "positive", "neutral"]


def make_pilot(n_videos=60, n_channels=20, seed=0):
    """Synthetic pilot where hard-sell captions and angry thumbnails draw more attacks."""
    rng = np.random.default_rng(seed)
    ch = [f"UC{i:03d}" for i in range(n_channels)]
    vids, comments, thumbs = [], [], []
    for i in range(n_videos):
        hard = rng.random() < 0.4
        anger = rng.uniform(0, 0.5)
        vid = f"vid{i:08d}"
        vids.append({"video_id": vid, "channel_id": ch[i % n_channels],
                     "title": "USE CODE SAVE20 for 30% off!!" if hard else "my morning routine",
                     "description": "#ad thanks to brand" if rng.random() < 0.7 else "",
                     "views": float(rng.lognormal(10, 1.5)), "likes": float(rng.lognormal(6, 1)),
                     "comment_count": float(rng.integers(20, 500)), "age_days": float(rng.integers(7, 300)),
                     "subscribers": float(rng.lognormal(11, 1.5)), "baseline_log_views": float(rng.normal(10, 1)),
                     "duration_s": 30.0, "paid_placement": True, "comments_status": "ok", "keep": True})
        p_attack = 0.05 + 0.3 * hard + 0.6 * anger
        for j in range(int(rng.integers(15, 60))):
            attack = rng.random() < p_attack
            st = rng.choice(STANCES[:2]) if attack else rng.choice(STANCES[2:])
            comments.append({"video_id": vid, "comment_id": f"{vid}_{j}", "text": "x",
                             "likes": int(rng.integers(0, 50)), "stance": st})
        thumbs.append({"video_id": vid, "valence": rng.uniform(-1, 1), "arousal": rng.uniform(-1, 1),
                       "emo_joy": 0.2, "emo_anger": anger, "emo_sadness": 0.1, "emo_fear": 0.1,
                       "emo_disgust": rng.uniform(0, 0.2), "emo_surprise": 0.1})
    return pd.DataFrame(vids), pd.DataFrame(comments), pd.DataFrame(thumbs)


def test_negativity_is_shrunk_for_few_comments():
    c = pd.DataFrame({"video_id": ["a"] * 3 + ["b"] * 200, "text": "x", "likes": 0,
                      "stance": ["attack_creator"] * 2 + ["positive"] + ["positive"] * 190 + ["attack_brand"] * 10})
    g = negativity_table(c, prior_strength=20).set_index("video_id")
    assert g.loc["a", "neg_share_raw"] == pytest.approx(2 / 3)
    assert g.loc["a", "neg_share"] < 0.25          # 3 comments can't make a scandal
    assert g.loc["b", "neg_share"] == pytest.approx(g.loc["b", "neg_share_raw"], abs=0.02)


def test_labels_bounded_and_ordered():
    v, c, _ = make_pilot()
    lab = backlash_labels(v, c)
    assert lab["B"].between(0, 1).all() and lab["reach_pct"].between(0, 1).all()
    assert np.allclose(lab["B"], lab["reach_pct"] * lab["neg_share"])


def test_text_features():
    f = text_features("USE MY CODE now!! #ad link in bio")
    assert f["disclosure"] == 1 and f["hard_sell"] == 1 and f["txt_caps_ratio"] > 0.3
    assert text_features("")["disclosure"] == 0


def test_cv_learns_and_bundle_scores_app_video():
    v, c, t = make_pilot(n_videos=120, n_channels=30)
    lab = backlash_labels(v, c)
    feats = build_pilot_features(lab, t)
    df = lab.merge(feats, on="video_id")
    cols = [col for col in feats.columns if col != "video_id" and df[col].nunique() > 1]
    oof, m = cross_validate_backlash(df, cols, 5)
    assert m["spearman_neg"] > 0.3, m                      # signal is recoverable
    assert m["spearman_img_emo_anger_vs_neg"] > 0.2
    bundle = make_bundle(df, cols, m, oof)

    timeline = pd.DataFrame({"t": [0.0, 1.0, 2.0, 5.0], "valence": [-0.5, -0.4, -0.6, 0.9],
                             "arousal": 0.5, "emo_joy": 0.1, "emo_anger": [0.5, 0.5, 0.5, 0.0],
                             "emo_sadness": 0.1, "emo_fear": 0.1, "emo_disgust": 0.1, "emo_surprise": 0.1})
    X = app_features(timeline, 3.0, "USE CODE SAVE20 for 30% off!! #ad", 50_000)
    assert X.loc[0, "img_emo_anger"] == pytest.approx(0.5)     # opening frames only
    hot = score_with_bundle(bundle, X, reach_pct=0.9)
    calm = score_with_bundle(bundle, app_features(timeline.assign(emo_anger=0.0), 3.0, "my morning routine",
                                                  50_000), reach_pct=0.9)
    assert hot["negativity"] > calm["negativity"]
    assert hot["score"] == pytest.approx(0.9 * hot["negativity"])
    assert 0 <= hot["percentile"] <= 100 and len(hot["drivers"]) > 0
    assert score_with_bundle(bundle, X)["reach_source"] == "pilot"


def test_agreement():
    labelled = pd.DataFrame({"comment_id": list("abcd"), "stance": ["attack_creator", "positive", "neutral", "defend"]})
    sheet = pd.DataFrame({"comment_id": list("abcd"), "human_stance": ["attack_brand", "positive", "neutral", ""]})
    r = agreement(sheet, labelled)
    assert r["n"] == 3 and r["kappa_attack"] == pytest.approx(1.0)


class FakeResp:
    def __init__(self, data, code=200):
        self._d, self.status_code = data, code

    def json(self):
        return self._d


class FakeSession:
    def __init__(self):
        self.calls = []

    def get(self, url, params, timeout):
        self.calls.append((url.rsplit("/", 1)[-1], params))
        ep = url.rsplit("/", 1)[-1]
        if ep == "search":
            return FakeResp({"items": [{"id": {"videoId": "abcdefghijk"}}, {"id": {"channelId": "x"}}]})
        if ep == "commentThreads":
            if params["videoId"] == "off":
                return FakeResp({"error": {"errors": [{"reason": "commentsDisabled"}]}}, 403)
            item = {"id": "c1", "snippet": {"totalReplyCount": 2, "topLevelComment": {"snippet": {
                "textOriginal": "paid shill", "likeCount": 7, "publishedAt": "2026-01-01T00:00:00Z"}}}}
            return FakeResp({"items": [item]})
        raise AssertionError(ep)


def test_youtube_client_parsing():
    s = FakeSession()
    yt = YouTubeClient("KEY", session=s, pause=0)
    assert yt.search_ids("#ad") == ["abcdefghijk"] and yt.units == 100
    rows, st = yt.comments("abcdefghijk")
    assert st == "ok" and rows[0]["likes"] == 7 and rows[0]["text"] == "paid shill"
    assert yt.comments("off") == ([], "disabled")
    assert iso_duration_seconds("PT1M5S") == 65 and iso_duration_seconds("PT45S") == 45
    v = parse_video({"id": "abcdefghijk", "snippet": {"publishedAt": "2026-11-01T00:00:00Z", "title": "Try this #ad",
                                                      "channelId": "UC1", "thumbnails": {"high": {"url": "u"}}},
                     "statistics": {"viewCount": "1000", "likeCount": "10"}, "contentDetails": {"duration": "PT30S"},
                     "paidProductPlacementDetails": {"hasPaidProductPlacement": True}})
    assert v["disclosure_in_text"] and v["paid_placement"] and v["views"] == 1000 and v["thumbnail_url"] == "u"
    assert "KEY" not in json.dumps(v)


def test_train_script_and_app_predictor(tmp_path):
    import subprocess

    import joblib
    import yaml

    from viralads.app.predictor import Predictor
    from viralads.config import DEFAULT_CONFIG

    v, c, _ = make_pilot(n_videos=80, n_channels=25)
    yt = tmp_path / "youtube"
    yt.mkdir()
    v.to_parquet(yt / "videos.parquet", index=False)
    c.to_parquet(yt / "comments_labeled.parquet", index=False)
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
    cfg["paths"] = {k: str(tmp_path / Path(val).name) for k, val in cfg["paths"].items()}
    cfg["backlash"]["out_dir"] = str(yt)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    script = Path(__file__).resolve().parents[1] / "scripts" / "11_train_backlash.py"
    r = subprocess.run([sys.executable, str(script), "--config", str(cfg_path), "--no-images"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / "models" / "backlash.joblib").exists()
    assert json.loads((tmp_path / "runs" / "backlash" / "metrics.json").read_text())["n_videos"] == 80

    # The app's Predictor picks the bundle up and combines it with the virality percentile.
    from viralads.config import load_config
    loaded = load_config(cfg_path)
    pred = Predictor(loaded, {"post_id": "pid", "user_id": "uid", "label": "popularity"})
    assert pred.backlash is not None and pred.backlash["kind"] == "reach_x_neg"
    timeline = pd.DataFrame({"t": [0.0, 1.0], "valence": 0.0, "arousal": 0.0, "emo_joy": 0.2, "emo_anger": 0.1,
                             "emo_sadness": 0.1, "emo_fear": 0.1, "emo_disgust": 0.1, "emo_surprise": 0.1})
    virality = pd.DataFrame([{"model": "Video only", "status": "ok", "percentile": 80.0}])
    out = pred.backlash_report({}, timeline, {"post_content": "USE CODE SAVE20!! #ad",
                                              "user_follower_count": 1e5}, virality)
    assert out["kind"] == "model" and out["reach_source"] == "virality model"
    assert out["reach_percentile"] == pytest.approx(80.0)
    assert out["score"] == pytest.approx(0.8 * out["negativity"])
