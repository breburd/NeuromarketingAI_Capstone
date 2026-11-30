import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from viralads.features.cache import safe_name, write_feature_table  # noqa: E402
from viralads.features.emotion import (BASIC_EMOTIONS, scores_from_similarities,  # noqa: E402
                                       summarize_frame_scores)
from viralads.features.tribe import N_PER_HEMI, summarize_tribe  # noqa: E402


def test_tribe_summary_shapes_and_opening_window():
    n_t, n_v = 20, 2 * N_PER_HEMI
    preds = np.zeros((n_t, n_v), np.float32)
    roi = np.zeros(n_v, bool)
    roi[:100] = True
    preds[:5, roi] = 2.0                      # strong response in the first 5 s only
    feats = summarize_tribe(preds, {"acc": roi}, seconds_per_timestep=1.0, opening_seconds=5)
    assert feats["acc_opening"] == pytest.approx(2.0)
    assert feats["acc_mean"] == pytest.approx(0.5)
    assert feats["acc_peak"] == pytest.approx(2.0)
    assert feats["acc_slope"] < 0
    assert feats["acc_rel_mean"] > 0
    assert set(feats) >= {"cortex_mean", "n_timesteps"}


def test_tribe_mask_size_mismatch_raises():
    with pytest.raises(ValueError):
        summarize_tribe(np.zeros((3, 10)), {"x": np.ones(11, bool)})


def test_emotion_scores_and_summary():
    slices = {"valence_pos": slice(0, 2), "valence_neg": slice(2, 4),
              "arousal_pos": slice(4, 6), "arousal_neg": slice(6, 8)}
    n_frames = 6
    sims = np.zeros((n_frames, 8 + len(BASIC_EMOTIONS)))
    sims[:, 0:2] = 30          # strongly positive valence
    sims[:, 6:8] = 30          # strongly calm
    scores = scores_from_similarities(sims, slices, emotion_start=8)
    assert (scores["valence"] > 0.9).all() and (scores["arousal"] < -0.9).all()
    emo_cols = [c for c in scores if c.startswith("emo_")]
    assert np.allclose(scores[emo_cols].sum(axis=1), 1)
    feats = summarize_frame_scores(scores, times=list(range(n_frames)), opening_seconds=3)
    assert feats["n_frames"] == 6 and "valence_opening" in feats and "arousal_slope" in feats


def test_sample_frames_reads_mp4(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from viralads.features.frames import sample_frames
    path = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(50):                         # 5 seconds at 10 fps
        w.write(np.full((48, 64, 3), i * 5, np.uint8))
    w.release()
    frames, times = sample_frames(path, fps=1.0)
    assert len(frames) == 5 and frames[0].shape == (48, 64, 3)
    assert times == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_feature_table_written_from_cache(tmp_path):
    import json
    for k in ("VIDEO1", "VIDEO/2"):
        (tmp_path / f"{safe_name(k)}.json").write_text(json.dumps({"pid": k, "valence_mean": 0.1}))
    out = tmp_path / "features" / "emotion.parquet"
    df = write_feature_table(tmp_path, "pid", out)
    assert list(df.columns) == ["pid", "valence_mean"] and len(pd.read_parquet(out)) == 2
