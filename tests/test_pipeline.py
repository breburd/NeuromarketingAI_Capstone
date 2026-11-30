import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from synthetic import make_tables  # noqa: E402
from viralads.config import DEFAULT_CONFIG  # noqa: E402
from viralads.data.sample import assign_folds, stratified_sample  # noqa: E402
from viralads.data.smp_video import detect_keys, merge_tables  # noqa: E402
from viralads.evaluation.metrics import paired_bootstrap  # noqa: E402
from viralads.features.metadata import build_metadata_features  # noqa: E402

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_merge_and_keys():
    t = make_tables()
    keys = detect_keys(t, {"post_id_col": "auto", "user_id_col": "auto", "label_col": "auto"})
    assert keys == {"post_id": "pid", "user_id": "uid", "label": "popularity", "video_path": "video_path"}
    m = merge_tables(t, keys)
    assert len(m) == 300 and "user_follower_count" in m and "popularity" in m


def test_folds_never_share_a_creator():
    t = make_tables()
    keys = detect_keys(t, {})
    m = merge_tables(t, keys)
    s = stratified_sample(m, "popularity", 200)
    f = assign_folds(s, "pid", "uid", 5)
    assert len(s) == 200
    assert (f.groupby("uid")["fold"].nunique() == 1).all()


def test_leakage_columns_dropped():
    df = pd.DataFrame({"pid": range(5), "popularity": range(5), "post_view_count": range(5),
                       "user_follower_count": [1, 5000, 3, 9, 2000]})
    feats, dropped = build_metadata_features(df, ["pid"], ["popularity", "view"])
    assert set(dropped) == {"popularity", "post_view_count"}
    assert list(feats.columns) == ["log1p_user_follower_count"]


def test_bootstrap_detects_better_model():
    import numpy as np
    rng = np.random.default_rng(1)
    y = rng.normal(size=300)
    res = paired_bootstrap(y, y + rng.normal(0, 1, 300), y + rng.normal(0, 0.3, 300), n_boot=500)
    assert res["b_better_by"] > 0 and res["p_value"] < 0.05


def test_end_to_end_scripts(tmp_path):
    raw = tmp_path / "raw_tables"
    raw.mkdir()
    for name, df in make_tables().items():
        df.to_parquet(raw / f"{name}_train.parquet", index=False)
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
    cfg["paths"] = {k: str(tmp_path / Path(v).name) for k, v in cfg["paths"].items()}
    cfg["paths"]["raw_tables"] = str(raw)
    cfg["sample"]["n_videos"] = 200
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    def run(*args):
        r = subprocess.run([sys.executable, *args, "--config", str(cfg_path)], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout

    run(str(SCRIPTS / "02_build_sample.py"))
    run(str(SCRIPTS / "04_train.py"), "--features", "metadata", "--model", "ridge", "--name", "a")
    run(str(SCRIPTS / "04_train.py"), "--features", "metadata", "--model", "gbm", "--name", "b")
    out = run(str(SCRIPTS / "05_compare.py"), "a", "b", "--n-boot", "200")
    assert "B better by" in out
    summary = json.loads((tmp_path / "runs" / "a" / "summary.json").read_text())
    assert summary["overall"]["spearman"] > summary["mean_predictor"]["spearman"] or summary["overall"]["mae"] < summary["mean_predictor"]["mae"]


def test_describe_handles_list_columns():
    from viralads.data.smp_video import describe_tables
    out = describe_tables(make_tables())
    assert "post_tags" in out
