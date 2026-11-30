"""Paired bootstrap: does run B beat run A on the same videos?

    python scripts/05_compare.py m3_tribe m4_tribe_emotion --metric mae
"""
import argparse

import pandas as pd

import _bootstrap  # noqa: F401
from viralads.config import load_config
from viralads.evaluation.metrics import paired_bootstrap

p = argparse.ArgumentParser()
p.add_argument("run_a")
p.add_argument("run_b")
p.add_argument("--metric", default="mae", choices=["mae", "rmse", "spearman", "r2", "mape"])
p.add_argument("--n-boot", type=int, default=5000)
p.add_argument("--config", default=None)
args = p.parse_args()

runs = load_config(args.config)["paths"]["runs"]
a = pd.read_csv(runs / args.run_a / "oof.csv")
b = pd.read_csv(runs / args.run_b / "oof.csv")
m = a.merge(b, on=a.columns[0], suffixes=("_a", "_b"))
if (m["fold_a"] != m["fold_b"]).any():
    raise SystemExit("Runs used different folds; rerun both with the same folds.csv.")
res = paired_bootstrap(m["y_a"], m["pred_a"], m["pred_b"], args.metric, args.n_boot)
print(f"{args.run_b} vs {args.run_a} on {len(m)} videos ({args.metric}):")
print(f"  B better by {res['b_better_by']:.4f}  95% CI [{res['ci_low']:.4f}, {res['ci_high']:.4f}]  "
      f"one-sided p = {res['p_value']:.4f}")
