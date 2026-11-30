"""Download sampled SMP-Video mp4s from Hugging Face."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from viralads.data.smp_video import video_repo_path


def download_sample_videos(sample: pd.DataFrame, keys: dict, repo_id: str, local_dir: Path) -> pd.DataFrame:
    """Download each post's mp4 into local_dir, keeping the repo layout. Skips files already there."""
    from huggingface_hub import hf_hub_download

    if not keys.get("video_path"):
        raise ValueError("No video path column detected. Set dataset.video_path_col in the config.")
    local_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, r in enumerate(sample.itertuples(index=False), 1):
        rec = r._asdict()
        repo_file = video_repo_path(rec[keys["video_path"]])
        target = local_dir / repo_file
        try:
            if not target.exists():
                hf_hub_download(repo_id, repo_file, repo_type="dataset", local_dir=local_dir)
            rows.append({keys["post_id"]: rec[keys["post_id"]], "local_path": str(target), "ok": True})
        except Exception as e:  # keep going; report failures in the manifest
            rows.append({keys["post_id"]: rec[keys["post_id"]], "local_path": "", "ok": False, "error": str(e)[:200]})
        if i % 25 == 0:
            print(f"  {i}/{len(sample)}")
    return pd.DataFrame(rows)
