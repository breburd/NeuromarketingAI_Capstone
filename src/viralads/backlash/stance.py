"""Label each comment's stance toward the creator or brand.

Negative sentiment is not backlash ("this made me cry" is negative but loyal),
so comments are labelled by stance and target:

  attack_creator  criticises or attacks the creator (shill, sellout, fake, unfollow)
  attack_brand    criticises the brand, product or sponsorship
  defend          defends the creator
  positive        praises the video, creator or product
  neutral         neutral, off-topic or a question

Default labeller: a local zero-shot NLI model (no API key, runs on CPU).
Validate it: hand-label ~100 comments in the sheet the script writes and
report Cohen's kappa (see agreement()).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STANCES = {
    "attack_creator": "criticizes, mocks or attacks the creator",
    "attack_brand": "criticizes the brand, the product or the sponsorship",
    "defend": "defends the creator against criticism",
    "positive": "praises the video, the creator or the product",
    "neutral": "is neutral, off-topic or asks a question",
}
ATTACK = ("attack_creator", "attack_brand")


class ZeroShotStance:
    def __init__(self, model_id: str = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0", device: int | None = None):
        import torch
        from transformers import pipeline

        if device is None:
            device = 0 if torch.cuda.is_available() else -1
        self.pipe = pipeline("zero-shot-classification", model=model_id, device=device)
        self.labels = list(STANCES)
        self.hypotheses = [STANCES[k] for k in self.labels]

    def predict(self, texts: list[str], batch_size: int = 16) -> pd.DataFrame:
        texts = [t if isinstance(t, str) and t.strip() else "(empty)" for t in texts]
        res = self.pipe(texts, candidate_labels=self.hypotheses, multi_label=False,
                        hypothesis_template="This comment {}.", batch_size=batch_size)
        if isinstance(res, dict):
            res = [res]
        back = dict(zip(self.hypotheses, self.labels))
        rows = []
        for r in res:
            probs = {f"p_{back[h]}": s for h, s in zip(r["labels"], r["scores"])}
            rows.append({"stance": back[r["labels"][0]], **probs})
        return pd.DataFrame(rows)


def hand_check_sheet(comments: pd.DataFrame, n: int = 100, seed: int = 42) -> pd.DataFrame:
    """Random comments with the model label hidden, plus an empty column to fill in."""
    s = comments.sample(n=min(n, len(comments)), random_state=seed)
    out = s[["comment_id", "video_id", "text"]].copy()
    out["human_stance"] = ""
    return out


def agreement(sheet: pd.DataFrame, comments: pd.DataFrame) -> dict:
    """Cohen's kappa between hand labels and model labels (all 5 classes, and attack vs not)."""
    from sklearn.metrics import cohen_kappa_score

    m = sheet[sheet["human_stance"].astype(str).str.strip() != ""].merge(
        comments[["comment_id", "stance"]], on="comment_id")
    if m.empty:
        return {"n": 0}
    h, a = m["human_stance"].str.strip(), m["stance"]
    bad = sorted(set(h) - set(STANCES))
    if bad:
        raise ValueError(f"Unknown hand labels {bad}; use one of {list(STANCES)}")
    return {"n": int(len(m)),
            "kappa_5class": float(cohen_kappa_score(h, a)),
            "kappa_attack": float(cohen_kappa_score(h.isin(ATTACK), a.isin(ATTACK))),
            "accuracy": float(np.mean(h == a))}
