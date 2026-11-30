"""Read evenly spaced frames from an mp4 with OpenCV."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def sample_frames(path: str | Path, fps: float = 1.0, max_seconds: float = 60.0):
    """Return (list of RGB uint8 arrays, list of timestamps in seconds)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open {path}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    duration = n_total / native_fps if n_total else max_seconds
    times = np.arange(0, min(duration, max_seconds), 1.0 / fps)
    frames, stamps = [], []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        stamps.append(float(t))
    cap.release()
    return frames, stamps
