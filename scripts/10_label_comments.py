"""Label each pilot comment's stance (attack creator / attack brand / defend / positive / neutral).

    pip install -e ".[emotion]"                 # torch + transformers
    python scripts/10_label_comments.py         # label new comments, write the hand-check sheet
    python scripts/10_label_comments.py --agreement   # after filling in hand_check.csv

Runs a local zero-shot model (no API key). About 1-3 comments/s on CPU, much
faster on a GPU. Validate it before trusting B: fill in the human_stance column
of data/raw/youtube/hand_check.csv for ~100 comments and run --agreement to get
Cohen's kappa for your report (above 0.6 is usually called substantial).
"""
import argparse

import pandas as pd

import _bootstrap  # noqa: F401
from viralads.backlash.stance import STANCES, ZeroShotStance, agreement, hand_check_sheet
from viralads.config import REPO_ROOT, load_config

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--agreement", action="store_true", help="only compute kappa from hand_check.csv")
p.add_argument("--n-check", type=int, default=100)
args = p.parse_args()

cfg = load_config(args.config)
bc = cfg["backlash"]
out = REPO_ROOT / bc["out_dir"]
labeled_path = out / "comments_labeled.parquet"
check_path = out / "hand_check.csv"

if args.agreement:
    res = agreement(pd.read_csv(check_path), pd.read_parquet(labeled_path))
    if res["n"] == 0:
        raise SystemExit(f"No hand labels yet. Fill in human_stance in {check_path} with one of {list(STANCES)}")
    print(f"{res['n']} hand-labelled comments")
    print(f"  Cohen's kappa, 5 classes:           {res['kappa_5class']:.2f}")
    print(f"  Cohen's kappa, attack vs. not:      {res['kappa_attack']:.2f}   <- the one B depends on")
    print(f"  Raw agreement:                      {res['accuracy']:.0%}")
    raise SystemExit(0)

comments = pd.read_parquet(out / "comments.parquet").drop_duplicates("comment_id")
done = pd.read_parquet(labeled_path) if labeled_path.exists() else pd.DataFrame(columns=["comment_id"])
todo = comments[~comments["comment_id"].isin(done["comment_id"])].reset_index(drop=True)
print(f"{len(comments)} comments, {len(done)} already labelled, {len(todo)} to label")

if len(todo):
    model = ZeroShotStance(bc["stance_model"])
    parts = []
    for i in range(0, len(todo), 256):  # save as we go so a stop loses little
        chunk = todo.iloc[i:i + 256]
        parts.append(pd.concat([chunk.reset_index(drop=True),
                                model.predict(chunk["text"].tolist())], axis=1))
        done = pd.concat([done, parts[-1]], ignore_index=True)
        done.to_parquet(labeled_path, index=False)
        print(f"  {min(i + 256, len(todo))}/{len(todo)}")

print("\nStance counts:")
print(done["stance"].value_counts().to_string())
if not check_path.exists():
    hand_check_sheet(done, args.n_check).to_csv(check_path, index=False)
    print(f"\nWrote {check_path}. Fill in human_stance ({', '.join(STANCES)}) and run with --agreement.")
print("Next: python scripts/11_train_backlash.py")
