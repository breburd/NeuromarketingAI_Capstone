"""Model 2 inputs: evoked emotion (valence and arousal) per video.

Stand-in until LIRIS-ACCEDE access arrives: zero-shot CLIP. Each sampled
frame is compared with sets of text prompts describing pleasant vs.
unpleasant and calm vs. exciting scenes, plus six basic emotions. The
per-frame scores become per-video features: mean, std, min, max, the
opening "hook" window, and the trend over the clip.

When LIRIS-ACCEDE arrives, train a small ridge readout from the same CLIP
frame embeddings to LIRIS valence/arousal ratings and swap it in for
`ClipEmotionScorer.score` (the feature summary stays the same). That keeps
models 2 and 4 comparable between the stand-in and the real readout.

Caveat for the report: zero-shot CLIP scores describe what a frame looks
like, not a validated measure of what a viewer feels. Say so.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

VALENCE_PROMPTS = {
    "pos": ["a happy, pleasant scene", "people smiling and enjoying themselves",
            "a beautiful, uplifting moment", "something delightful and positive"],
    "neg": ["a sad, unpleasant scene", "people looking upset or angry",
            "a disturbing, ugly moment", "something depressing and negative"],
}
AROUSAL_PROMPTS = {
    "pos": ["an exciting, intense, high-energy scene", "fast action and strong emotion",
            "a shocking or thrilling moment", "loud, energetic and dramatic"],
    "neg": ["a calm, relaxing, quiet scene", "a slow, peaceful moment",
            "a boring, still image", "soft, gentle and low-energy"],
}
BASIC_EMOTIONS = {
    "joy": "a photo that feels joyful", "anger": "a photo that feels angry",
    "sadness": "a photo that feels sad", "fear": "a photo that feels scary",
    "disgust": "a photo that feels disgusting", "surprise": "a photo that feels surprising",
}


def _as_tensor(out):
    """transformers>=5 returns a model output object; older versions return the tensor."""
    return out if hasattr(out, "norm") else out.pooler_output


class ClipEmotionScorer:
    """Scores RGB frames for valence, arousal and basic emotions with CLIP."""

    def __init__(self, model_id: str = "openai/clip-vit-base-patch32", device: str | None = None):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_id).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(model_id)
        self.prompts, self.slices = [], {}
        for name, group in (("valence", VALENCE_PROMPTS), ("arousal", AROUSAL_PROMPTS)):
            for side in ("pos", "neg"):
                start = len(self.prompts)
                self.prompts += group[side]
                self.slices[f"{name}_{side}"] = slice(start, len(self.prompts))
        self.emotion_start = len(self.prompts)
        self.prompts += list(BASIC_EMOTIONS.values())
        with torch.no_grad():
            t = self.proc(text=self.prompts, return_tensors="pt", padding=True).to(self.device)
            emb = _as_tensor(self.model.get_text_features(**t))
            self.text_emb = emb / emb.norm(dim=-1, keepdim=True)

    def score(self, frames: list[np.ndarray], batch_size: int = 32) -> pd.DataFrame:
        """One row per frame: valence and arousal in [-1, 1], basic emotion probabilities."""
        torch = self.torch
        sims = []
        with torch.no_grad():
            for i in range(0, len(frames), batch_size):
                px = self.proc(images=frames[i:i + batch_size], return_tensors="pt").to(self.device)
                e = _as_tensor(self.model.get_image_features(**px))
                e = e / e.norm(dim=-1, keepdim=True)
                sims.append((100.0 * e @ self.text_emb.T).cpu().numpy())
        return scores_from_similarities(np.concatenate(sims), self.slices, self.emotion_start)


def _softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def scores_from_similarities(sims: np.ndarray, slices: dict, emotion_start: int) -> pd.DataFrame:
    """Turn frame x prompt similarity logits into per-frame scores."""
    out = {}
    for dim in ("valence", "arousal"):
        pos, neg = slices[f"{dim}_pos"], slices[f"{dim}_neg"]
        block = np.concatenate([sims[:, pos], sims[:, neg]], axis=1)
        p = _softmax(block)
        n_pos = pos.stop - pos.start
        out[dim] = p[:, :n_pos].sum(1) - p[:, n_pos:].sum(1)   # -1 (neg/calm) .. +1 (pos/exciting)
    emo = _softmax(sims[:, emotion_start:emotion_start + len(BASIC_EMOTIONS)])
    for j, name in enumerate(BASIC_EMOTIONS):
        out[f"emo_{name}"] = emo[:, j]
    return pd.DataFrame(out)


def summarize_frame_scores(scores: pd.DataFrame, times: list[float], opening_seconds: float = 3.0) -> dict:
    """Per-video features from per-frame scores."""
    t = np.asarray(times, float)
    opening = t < opening_seconds
    feats = {"n_frames": float(len(t))}
    for col in scores.columns:
        x = scores[col].to_numpy(float)
        feats[f"{col}_mean"] = float(x.mean())
        if col in ("valence", "arousal"):
            feats[f"{col}_std"] = float(x.std())
            feats[f"{col}_min"] = float(x.min())
            feats[f"{col}_max"] = float(x.max())
            feats[f"{col}_opening"] = float(x[opening].mean()) if opening.any() else float(x[0])
            # Slope over the clip: does the ad build up or fade out?
            feats[f"{col}_slope"] = float(np.polyfit(t, x, 1)[0]) if len(t) > 1 else 0.0
    return feats


def emotion_features_for_video(path, scorer, fps=1.0, max_seconds=60.0, opening_seconds=3.0) -> dict:
    """Feature dict for one mp4."""
    from viralads.features.frames import sample_frames

    frames, times = sample_frames(path, fps, max_seconds)
    if not frames:
        raise IOError(f"No frames read from {path}")
    return summarize_frame_scores(scorer.score(frames), times, opening_seconds)
