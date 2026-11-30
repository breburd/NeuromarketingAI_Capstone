"""Per-video caching so long feature runs can stop and resume."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def safe_name(pid) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(pid))


def video_paths_from_manifest(manifest_csv: Path, post_id: str, limit: int | None = None) -> dict:
    """{post_id: local mp4 path} for videos that downloaded successfully."""
    m = pd.read_csv(manifest_csv)
    m = m[m["ok"].astype(bool)]
    if limit:
        m = m.head(limit)
    return dict(zip(m[post_id], m["local_path"]))


def write_feature_table(cache_dir: Path, post_id: str, out_path: Path) -> pd.DataFrame:
    """Collect cached per-video JSON rows into data/features/<name>.parquet."""
    rows = [json.loads(p.read_text()) for p in sorted(cache_dir.glob("*.json"))]
    if not rows:
        raise SystemExit(f"No cached rows in {cache_dir}")
    df = pd.DataFrame(rows)
    df = df[[post_id] + [c for c in df.columns if c != post_id]]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return df
