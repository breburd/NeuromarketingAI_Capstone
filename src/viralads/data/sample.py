"""Draw a reproducible sample and assign creator-grouped CV folds."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def stratified_sample(df: pd.DataFrame, label_col: str, n: int, n_strata: int = 5,
                      seed: int = 42) -> pd.DataFrame:
    """Sample n posts, equal share from each label quantile, so the label spread is kept."""
    if n >= len(df):
        return df.copy().reset_index(drop=True)
    strata = pd.qcut(df[label_col].rank(method="first"), q=n_strata, labels=False)
    rng = np.random.default_rng(seed)
    per = np.full(n_strata, n // n_strata)
    per[: n % n_strata] += 1
    parts = []
    for s, k in zip(range(n_strata), per):
        idx = df.index[strata == s]
        parts.append(df.loc[rng.choice(idx, size=min(k, len(idx)), replace=False)])
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def assign_folds(df: pd.DataFrame, post_id: str, user_id: str, n_folds: int = 5) -> pd.DataFrame:
    """Return a post_id -> fold table. Every model reuses this file, so comparisons are paired."""
    n_groups = df[user_id].nunique()
    k = min(n_folds, n_groups)
    folds = np.full(len(df), -1)
    for f, (_, test) in enumerate(GroupKFold(n_splits=k).split(df, groups=df[user_id])):
        folds[test] = f
    return pd.DataFrame({post_id: df[post_id].values, user_id: df[user_id].values, "fold": folds})
