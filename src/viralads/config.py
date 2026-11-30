"""Load the YAML config and resolve paths against the repository root."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict:
    with open(path or DEFAULT_CONFIG) as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: REPO_ROOT / v for k, v in cfg["paths"].items()}
    return cfg


def load_env() -> None:
    """Read secrets from .env (never committed) into the environment."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(REPO_ROOT / ".env")
    # huggingface_hub reads HF_TOKEN itself; nothing else to do.
    if not os.environ.get("HF_TOKEN"):
        print("Note: HF_TOKEN is not set. Run `hf auth login` or put it in .env.")
