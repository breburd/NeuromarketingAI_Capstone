"""Load SMP-Video tables from Hugging Face and merge them into one row per post.

The dataset card names four configs (posts, users, videos, labels) but not
their columns, so join keys and the label column are detected automatically
unless set in configs/default.yaml. Run scripts/01_inspect_schema.py first
and check what was picked.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ID_HINTS = ("id", "pid", "uid", "vid")
POST_ID_GUESSES = ("pid", "post_id", "postid", "video_id", "vid")
USER_ID_GUESSES = ("uid", "user_id", "userid", "author_id")
LABEL_GUESSES = ("popularity", "label", "score", "popularity_score")


def is_id_like(col: str) -> bool:
    c = col.lower()
    return c in ID_HINTS or c.endswith("_id") or c.endswith("id")


def load_tables(repo_id: str, configs: list[str], split: str,
                cache_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """Return {config_name: DataFrame}. Cached as parquet after the first download."""
    tables = {}
    for name in configs:
        cached = cache_dir / f"{name}_{split}.parquet" if cache_dir else None
        if cached is not None and cached.exists():
            tables[name] = pd.read_parquet(cached)
            continue
        from datasets import load_dataset  # imported lazily so tests run offline

        df = load_dataset(repo_id, name)[split].to_pandas()
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(cached, index=False)
        tables[name] = df
    return tables


def describe_tables(tables: dict[str, pd.DataFrame]) -> str:
    lines = []
    for name, df in tables.items():
        lines.append(f"\n=== {name}: {len(df):,} rows x {df.shape[1]} columns ===")
        for col in df.columns:
            s = df[col]
            example = s.dropna().iloc[0] if s.notna().any() else None
            ex = repr(example)
            ex = ex if len(ex) <= 60 else ex[:57] + "..."
            try:
                nu = s.nunique(dropna=True)
            except TypeError:  # list-valued column such as tags
                nu = s.dropna().astype(str).nunique()
            lines.append(f"  {col:<32} {str(s.dtype):<10} nunique={nu:<7} e.g. {ex}")
    return "\n".join(lines)


def _pick(cols, configured, guesses, what):
    if configured and configured != "auto":
        if configured not in cols:
            raise KeyError(f"{what} column '{configured}' not found. Columns: {list(cols)}")
        return configured
    lower = {c.lower(): c for c in cols}
    for g in guesses:
        if g in lower:
            return lower[g]
    return None


def detect_keys(tables: dict[str, pd.DataFrame], cfg: dict) -> dict[str, str]:
    """Work out post id, user id, label and video path columns."""
    posts = tables["posts"]
    post_id = _pick(posts.columns, cfg.get("post_id_col"), POST_ID_GUESSES, "post id")
    user_id = _pick(posts.columns, cfg.get("user_id_col"), USER_ID_GUESSES, "user id")
    video_path = _pick(posts.columns, cfg.get("video_path_col"), ("video_path", "path"), "video path")

    label_col = None
    if "labels" in tables:
        labels = tables["labels"]
        label_col = _pick(labels.columns, cfg.get("label_col"), LABEL_GUESSES, "label")
        if label_col is None:
            numeric = [c for c in labels.select_dtypes("number").columns if not is_id_like(c)]
            if len(numeric) == 1:
                label_col = numeric[0]
    missing = [k for k, v in {"post id": post_id, "user id": user_id}.items() if v is None]
    if missing:
        raise ValueError(f"Could not detect {missing}; set them in configs/default.yaml. "
                         f"posts columns: {list(posts.columns)}")
    return {"post_id": post_id, "user_id": user_id, "label": label_col, "video_path": video_path}


def merge_tables(tables: dict[str, pd.DataFrame], keys: dict[str, str]) -> pd.DataFrame:
    """One row per post: posts + users + videos (+ labels), joined on shared id columns."""
    df = tables["posts"].copy()
    for name in ("users", "videos", "labels"):
        if name not in tables:
            continue
        other = tables[name]
        on = [c for c in other.columns if c in df.columns and is_id_like(c)]
        if not on:
            raise ValueError(f"No shared id column between posts and {name}.")
        # Drop duplicated non-key columns so the merge doesn't create _x/_y pairs.
        extra = [c for c in other.columns if c not in on and c not in df.columns]
        other = other[on + extra].drop_duplicates(subset=on)
        df = df.merge(other, on=on, how="left", validate="many_to_one")
    df = df.drop_duplicates(subset=[keys["post_id"]]).reset_index(drop=True)
    if keys["label"]:
        df = df[df[keys["label"]].notna()].reset_index(drop=True)
    return df


def video_repo_path(video_path: str) -> str:
    """Path of a post's mp4 inside the HF repo."""
    return "video_file/" + str(video_path).lstrip("/")
