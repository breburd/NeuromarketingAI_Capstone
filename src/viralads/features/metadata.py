"""Model 1 inputs: features from post, video and creator metadata.

Built from whatever columns SMP-Video provides, without hard-coding names:
numbers are kept (heavy-tailed counts get log1p), time columns become hour,
weekday and month, short categoricals are one-hot encoded, free text and
tag lists become length counts. Anything that looks like an outcome is
dropped (see features.exclude_patterns in the config).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TIME_HINTS = ("time", "date", "created", "publish")


def _is_listlike(s: pd.Series) -> bool:
    v = s.dropna()
    return len(v) > 0 and isinstance(v.iloc[0], (list, tuple, np.ndarray))


def build_metadata_features(df: pd.DataFrame, id_cols: list[str], exclude_patterns: list[str],
                            max_onehot_levels: int = 30) -> tuple[pd.DataFrame, list[str]]:
    """Return (feature frame indexed like df, list of dropped leakage columns)."""
    out = {}
    dropped = []
    for col in df.columns:
        if col in id_cols:
            continue
        lc = col.lower()
        if any(p in lc for p in exclude_patterns):
            dropped.append(col)
            continue
        s = df[col]

        if _is_listlike(s):  # e.g. tags
            out[f"{col}__n"] = s.apply(lambda v: len(v) if isinstance(v, (list, tuple, np.ndarray)) else 0)
            continue

        if any(h in lc for h in TIME_HINTS):
            t = (pd.to_datetime(s, unit="s", errors="coerce") if pd.api.types.is_numeric_dtype(s)
                 else pd.to_datetime(s, errors="coerce", utc=True))
            if t.notna().mean() > 0.5:
                out[f"{col}__hour"] = t.dt.hour
                out[f"{col}__weekday"] = t.dt.dayofweek
                out[f"{col}__month"] = t.dt.month
                continue

        if pd.api.types.is_bool_dtype(s):
            out[col] = s.astype(float)
        elif pd.api.types.is_numeric_dtype(s):
            x = s.astype(float)
            if x.min(skipna=True) >= 0 and x.max(skipna=True) > 1000:
                out[f"log1p_{col}"] = np.log1p(x)
            else:
                out[col] = x
        else:
            s = s.astype("string")
            n_levels = s.nunique(dropna=True)
            if n_levels <= 1:
                continue
            if n_levels <= max_onehot_levels:
                dummies = pd.get_dummies(s, prefix=col, dummy_na=False, dtype=float)
                out.update({c: dummies[c] for c in dummies.columns})
            else:  # free text: caption, keywords, music title...
                filled = s.fillna("")
                out[f"{col}__chars"] = filled.str.len()
                out[f"{col}__words"] = filled.str.split().str.len()
                out[f"{col}__hashtags"] = filled.str.count("#")
                out[f"{col}__missing"] = s.isna().astype(float)

    feats = pd.DataFrame(out, index=df.index).astype(float)
    feats = feats.loc[:, feats.std(skipna=True).fillna(0) > 0]  # drop constant columns
    return feats, dropped
