"""Pre-posting features for the backlash model.

Only things a brand knows before posting: the creative (scored for evoked
emotion), the caption text, ad disclosure, and the creator's size. Comments
and view counts are labels, never inputs.

Training (YouTube pilot) and the app see slightly different inputs, so every
feature is defined to mean the same thing in both:
  image   pilot: the video's thumbnail   app: mean over the opening seconds
          (on Shorts the thumbnail is usually an early frame, the scroll-stopping hook)
  text    pilot: title + description     app: the caption
          only flags and ratios, no lengths, because YouTube descriptions run longer
  size    pilot: subscribers             app: follower count

Neuromarketing mapping:
  valence / arousal / anger / disgust     negativity bias, moral-outrage triggers
  disclosure, hard-sell phrases           Persuasion Knowledge Model: recognised persuasion
                                          shifts viewers from trust to skepticism
  creator size                            reach and parasocial scale
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from viralads.backlash.youtube import DISCLOSURE

HARD_SELL = re.compile(r"link in (my )?bio|discount code|use (my )?code|promo code|\d+ ?% off|limited time|"
                       r"buy now|shop now|giveaway|affiliate|swipe up", re.I)
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
IMAGE_COLS = ["valence", "arousal", "emo_joy", "emo_anger", "emo_sadness", "emo_fear", "emo_disgust",
              "emo_surprise"]


def text_features(text: str) -> dict:
    text = text or ""
    letters = [c for c in text if c.isalpha()]
    words = max(len(text.split()), 1)
    hs = HARD_SELL.findall(text)
    return {
        "txt_caps_ratio": float(sum(c.isupper() for c in letters) / len(letters)) if letters else 0.0,
        "txt_exclaims_per_word": text.count("!") / words,
        "txt_has_question": float("?" in text),
        "txt_hashtags": float(min(text.count("#"), 15)),
        "txt_emoji": float(min(len(EMOJI.findall(text)), 15)),
        "disclosure": float(bool(DISCLOSURE.search(text))),
        "hard_sell": float(bool(hs)),
    }


def size_features(followers) -> dict:
    try:
        f = float(followers)
    except (TypeError, ValueError):
        f = np.nan
    return {"log_followers": float(np.log1p(f)) if np.isfinite(f) and f >= 0 else np.nan}


def image_features(scores: pd.DataFrame) -> dict:
    """Average CLIP scores (valence, arousal, emo_*) over the given frames into one row."""
    return {f"img_{c}": float(scores[c].mean()) for c in IMAGE_COLS if c in scores}


def build_pilot_features(videos: pd.DataFrame, thumb_scores: pd.DataFrame | None) -> pd.DataFrame:
    """videos: one row per pilot video (title, description, subscribers).
    thumb_scores: video_id + valence/arousal/emo_* for each thumbnail."""
    rows = [{"video_id": r.video_id,
             **text_features(f"{r.title}\n{r.description}"),
             **size_features(getattr(r, "subscribers", np.nan))}
            for r in videos.itertuples(index=False)]
    df = pd.DataFrame(rows)
    if thumb_scores is not None and len(thumb_scores):
        img = thumb_scores.set_index("video_id")[[c for c in IMAGE_COLS if c in thumb_scores]]
        img.columns = [f"img_{c}" for c in img.columns]
        df = df.merge(img, left_on="video_id", right_index=True, how="left")
    return df


def app_features(timeline: pd.DataFrame, opening_seconds: float, caption: str | None, followers) -> pd.DataFrame:
    """The same features for one uploaded video in the app.

    timeline: per-frame CLIP scores with a `t` column (Predictor.emotion_features returns it).
    """
    t = timeline["t"] if "t" in timeline else pd.Series(range(len(timeline)))
    opening = timeline[t < opening_seconds]
    if opening.empty:
        opening = timeline.head(1)
    row = {**text_features(caption or ""), **size_features(followers), **image_features(opening)}
    return pd.DataFrame([row])
