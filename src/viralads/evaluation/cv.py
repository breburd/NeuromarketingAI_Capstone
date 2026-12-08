"""Cross-validated training on the shared creator-grouped folds."""
from __future__ import annotations

import numpy as np
import pandas as pd

from viralads.evaluation.metrics import regression_metrics
from viralads.models.regressors import make_model


def cross_validate(X: pd.DataFrame, y: pd.Series, folds: pd.Series, model_name: str,
                   seed: int = 42) -> tuple[pd.Series, pd.DataFrame]:
    """Return out-of-fold predictions and per-fold metrics."""
    oof = pd.Series(np.nan, index=X.index, name="pred")
    rows = []
    for f in sorted(folds.unique()):
        test = folds == f
        model = make_model(model_name, seed)
        model.fit(X[~test], y[~test])
        oof[test] = model.predict(X[test])
        rows.append({"fold": int(f), "n_test": int(test.sum()), **regression_metrics(y[test], oof[test])})
    return oof, pd.DataFrame(rows)


def restrict_to_common_features(base: pd.DataFrame, paths: dict, pid: str) -> pd.DataFrame:
    """Use the same labeled, folded videos with all three feature sets."""
    for fs in ("metadata", "emotion", "tribe"):
        ids = pd.read_parquet(paths["features"] / f"{fs}.parquet", columns=[pid])[pid]
        if ids.isna().any() or ids.duplicated().any():
            raise ValueError(f"Invalid or duplicate post IDs in {fs}.parquet")
        base = base[base[pid].isin(ids)]
    if base.empty or base[pid].duplicated().any() or base["fold"].nunique() < 2:
        raise ValueError("Controlled cohort must have unique posts and at least two folds")
    return base.sort_values(pid).reset_index(drop=True)
