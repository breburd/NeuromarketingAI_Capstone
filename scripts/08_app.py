"""Train the app's models and/or launch the web app.

    pip install -e ".[emotion,app]"
    python scripts/08_app.py --fit            # train final models into models/, then launch
    python scripts/08_app.py                  # launch with the models already in models/
    python scripts/08_app.py --share          # also print a public link (Colab, cluster)

On a GPU machine with tribev2 installed, the app also runs TRIBE v2.
notebooks/viral_ads_app.ipynb does the same steps cell by cell.
"""
import argparse
import json

import _bootstrap  # noqa: F401
from viralads.app.predictor import fit_bundles
from viralads.app.web import launch
from viralads.config import load_config, load_env

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--fit", action="store_true", help="(re)train the final models before launching")
p.add_argument("--fit-only", action="store_true", help="train the models and exit")
p.add_argument("--model", choices=["ridge", "gbm"], default="gbm")
p.add_argument("--share", action="store_true", help="create a public *.gradio.live link")
p.add_argument("--port", type=int, default=7860)
args = p.parse_args()

load_env()
if args.fit or args.fit_only:
    cfg = load_config(args.config)
    keys = json.loads((cfg["paths"]["sample"].parent / "keys.json").read_text())
    fit_bundles(cfg, keys, args.model)
if not args.fit_only:
    launch(args.config, share=args.share or None, server_port=args.port)
