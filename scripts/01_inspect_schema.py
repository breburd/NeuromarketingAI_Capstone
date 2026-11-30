"""Download the SMP-Video metadata tables (not the videos) and print their columns.

Run this first. Check that the detected keys are right; if not, set them in
configs/default.yaml.

    python scripts/01_inspect_schema.py
"""
import argparse

import _bootstrap  # noqa: F401
from viralads.config import load_config, load_env
from viralads.data.smp_video import describe_tables, detect_keys, load_tables

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
args = p.parse_args()

cfg = load_config(args.config)
load_env()
ds = cfg["dataset"]
tables = load_tables(ds["repo_id"], ds["configs"], ds["split"], cfg["paths"]["raw_tables"])
print(describe_tables(tables))
print("\nDetected keys:", detect_keys(tables, ds))
print(f"Tables cached in {cfg['paths']['raw_tables']}")
