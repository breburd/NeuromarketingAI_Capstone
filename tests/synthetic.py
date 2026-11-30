"""Fake SMP-Video-shaped tables so the pipeline can be tested without downloading."""
import numpy as np
import pandas as pd


def make_tables(n_posts=300, n_users=60, seed=0):
    rng = np.random.default_rng(seed)
    uids = [f"USER{i:08d}" for i in range(n_users)]
    users = pd.DataFrame({
        "uid": uids,
        "user_follower_count": rng.lognormal(9, 2, n_users).round(),
        "user_following_count": rng.integers(0, 2000, n_users),
        "user_heart_count": rng.lognormal(10, 2, n_users).round(),
        "user_verified": rng.random(n_users) < 0.1,
    })
    post_uid = rng.choice(uids, n_posts)
    pids = [f"VIDEO{i:08d}" for i in range(n_posts)]
    posts = pd.DataFrame({
        "pid": pids, "uid": post_uid,
        "post_content": [" ".join(["word"] * rng.integers(0, 30)) + " #ad" * rng.integers(0, 3) for _ in pids],
        "post_time": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 600, n_posts), unit="D"),
        "post_location": rng.choice(["US", "UK", "CA", None], n_posts),
        "post_tags": [list(rng.choice(["fyp", "ad", "beauty", "food"], rng.integers(0, 4))) for _ in pids],
        "video_path": [f"train/{u}/{p}.mp4" for u, p in zip(post_uid, pids)],
    })
    videos = pd.DataFrame({"pid": pids, "uid": post_uid,
                           "video_duration": rng.integers(5, 180, n_posts),
                           "video_ratio": rng.choice(["9:16", "16:9", "1:1"], n_posts)})
    followers = users.set_index("uid").loc[post_uid, "user_follower_count"].values
    pop = 0.6 * np.log2(followers + 1) - 0.01 * videos["video_duration"] + rng.normal(0, 1, n_posts)
    labels = pd.DataFrame({"pid": pids, "uid": post_uid, "popularity": pop})
    return {"posts": posts, "users": users, "videos": videos, "labels": labels}
