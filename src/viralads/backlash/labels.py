"""Backlash label B = reach percentile x shrunk negativity share.

reach      log1p(views) minus the creator's median log1p(views) over recent uploads
           (over-performance), falling back to log1p(views per day) when no baseline.
neg_share  like-weighted share of sampled comments that attack the creator or brand,
           shrunk toward the dataset mean so a video with 3 comments, 2 hostile,
           doesn't score as a scandal:  (sum w*attack + k*m) / (sum w + k)
B          percentile(reach) x neg_share, in [0, 1]: high only when a video is both
           widely seen and broadly attacked.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ATTACK = ("attack_creator", "attack_brand")


def comment_weights(likes: pd.Series) -> pd.Series:
    # log weights: liked comments count more, without one viral comment dominating
    return 1.0 + np.log1p(likes.clip(lower=0).fillna(0))


def negativity_table(comments: pd.DataFrame, prior_strength: float = 20.0) -> pd.DataFrame:
    c = comments.copy()
    c["w"] = comment_weights(c["likes"])
    c["attack"] = c["stance"].isin(ATTACK).astype(float)
    c["w_attack"] = c["w"] * c["attack"]
    g = c.groupby("video_id").agg(n_comments_sampled=("text", "size"), w_sum=("w", "sum"),
                                  w_attack=("w_attack", "sum"), raw_attack_share=("attack", "mean"),
                                  defend_share=("stance", lambda s: (s == "defend").mean()))
    # pooled share over all comments, so a tiny video can't drag the prior toward itself
    prior = float(g["w_attack"].sum() / g["w_sum"].sum())
    g["neg_share_raw"] = g["w_attack"] / g["w_sum"]
    g["neg_share"] = (g["w_attack"] + prior_strength * prior) / (g["w_sum"] + prior_strength)
    g.attrs["prior"] = prior
    return g.reset_index()


def reach_measure(videos: pd.DataFrame) -> pd.Series:
    per_day = np.log1p(videos["views"] / videos["age_days"].clip(lower=1))
    if "baseline_log_views" in videos:
        rel = np.log1p(videos["views"]) - videos["baseline_log_views"]
        return rel.where(rel.notna(), per_day - per_day.median())
    return per_day


def backlash_labels(videos: pd.DataFrame, comments: pd.DataFrame, prior_strength: float = 20.0) -> pd.DataFrame:
    """One row per video with reach, reach_pct, neg_share and B. Videos with comments off get B = NaN."""
    v = videos.copy()
    v["reach"] = reach_measure(v)
    v["reach_pct"] = v["reach"].rank(pct=True)
    neg = negativity_table(comments, prior_strength)
    v = v.merge(neg, on="video_id", how="left")
    v["B"] = v["reach_pct"] * v["neg_share"]
    # supporting controversy signal: many comments relative to likes (the "ratio")
    v["comment_like_ratio"] = v["comment_count"] / v["likes"].clip(lower=1)
    return v
