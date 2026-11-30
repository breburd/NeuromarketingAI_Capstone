"""Metrics and the paired bootstrap used to compare models."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    nz = np.abs(y_true) > 1e-9
    return {
        "spearman": float(spearmanr(y_true, y_pred).statistic),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        # MAPE is the SMP Challenge metric; it blows up near zero labels.
        "mape": float(np.mean(np.abs(err[nz] / y_true[nz]))),
        "r2": float(1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2)),
    }


def paired_bootstrap(y_true, pred_a, pred_b, metric: str = "mae", n_boot: int = 5000,
                     seed: int = 42) -> dict[str, float]:
    """Is model B better than model A on the same test videos?

    Returns the observed difference (B minus A, sign flipped for error metrics so
    positive always means B is better), a 95% CI, and a one-sided p-value.
    """
    y, a, b = (np.asarray(v, float) for v in (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    higher_better = metric in ("spearman", "r2")

    def score(idx, p):
        return regression_metrics(y[idx], p[idx])[metric]

    def diff(idx):
        d = score(idx, b) - score(idx, a)
        return d if higher_better else -d

    full = np.arange(len(y))
    obs = diff(full)
    boots = np.array([diff(rng.integers(0, len(y), len(y))) for _ in range(n_boot)])
    return {"metric": metric, "b_better_by": float(obs),
            "ci_low": float(np.percentile(boots, 2.5)), "ci_high": float(np.percentile(boots, 97.5)),
            "p_value": float((np.sum(boots <= 0) + 1) / (n_boot + 1))}
