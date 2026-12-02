# viral-ads: predicting virality and backlash risk of influencer video ads

Neuromarketing capstone. Given a short social video, predict

- **V, virality**: SMP-Video popularity, `s = log2(views / days since posting) + 1`
- **B, backlash risk**: reach percentile × negativity share of comments (pilot set, later)

and compare four models on the same creator-grouped folds:

| # | Model | Feature set(s) | Status |
|---|-------|----------------|--------|
| 1 | Traditional baseline | `metadata` (post, video, creator features) | **working** |
| 2 | Evoked emotion | `emotion` (zero-shot CLIP stand-in until LIRIS-ACCEDE arrives) | `scripts/06_emotion_features.py` |
| 3 | Brain response | `tribe` (TRIBE v2 region summaries) | `scripts/07_tribe_features.py` |
| 4 | Brain + emotion | `tribe emotion` | runs once 2 and 3 exist |

## Setup

```bash
git clone git@github.com:breburd/NeuromarketingAI_Capstone.git
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env                                   # then paste your tokens into .env
```

1. Accept the license on the [SMP-Video dataset page](https://huggingface.co/datasets/smpchallenge/SMP-Video) while signed in to Hugging Face.
2. Create a read token at huggingface.co → Settings → Access Tokens, and put it in `.env` as `HF_TOKEN=...`.
   `.env` is git-ignored. Never commit it or paste keys into code.

## Run

```bash
python scripts/01_inspect_schema.py     # downloads the metadata tables (small), prints every column
python scripts/02_build_sample.py       # 500-video sample, folds, model 1 features
python scripts/03_download_videos.py    # mp4s for the sample only (~3.5 GB); try --limit 10 first
python scripts/04_train.py --features metadata --name m1_baseline
# models 2 to 4: see below (scripts 06 and 07)
pytest                                   # offline tests on synthetic data
```

**Check step 1's output.** The dataset card doesn't list column names, so the code detects
the post id, creator id, label and video path columns. If a guess is wrong, set it in
`configs/default.yaml`. Step 2 also prints the columns it dropped as possible leakage
(anything with `view`, `popularity`, `comment_count`...). Read that list: post-level
counts measured after posting must never be model inputs.

### Models 2 to 4: making the feature files

A feature file is a table saved as `data/features/<name>.parquet`: one row per video, the
post id column, then numeric columns. The scripts below write them for you. (Parquet is a
compact table format; a VS Code Parquet extension or `pd.read_parquet(path)` opens it.)
Both scripts need the videos from step 3, save progress per video, and pick up where they
left off if stopped. Try `--limit 3` first to check timing.

**Model 2, emotion** (CPU works, a GPU is faster):

```bash
pip install -e ".[emotion]"
python scripts/06_emotion_features.py --limit 5
python scripts/06_emotion_features.py
```

Samples 1 frame per second and scores each one with CLIP against prompts for pleasant vs.
unpleasant (valence), calm vs. exciting (arousal), and six basic emotions. Per video it
writes the mean, spread, min, max, opening 3 s ("hook") and trend over the clip. This is a
stand-in: it describes what frames look like, not a validated measure of what viewers
feel. When LIRIS-ACCEDE arrives, fit a ridge readout from CLIP frame embeddings to the
LIRIS ratings and swap it in (see the docstring in `src/viralads/features/emotion.py`).

**Model 3, TRIBE v2** (needs a large GPU, about 30 to 40 GB, such as a Colab A100):

```bash
pip install -e ".[tribe]"
pip install "tribev2 @ git+https://github.com/facebookresearch/tribev2.git"
python scripts/07_tribe_features.py --limit 3
python scripts/07_tribe_features.py
```

TRIBE predicts activity at ~20k cortical points for each time step. The script saves that
raw output per video (`data/interim/tribe/*.npy`), then reduces it to 4 numbers for each of
8 regions (Destrieux atlas) plus the whole cortex: mean, peak, opening 5 s, and trend,
plus each region relative to the whole cortex. Regions: ventromedial prefrontal/orbitofrontal
(value), anterior cingulate, anterior insula (salience, aversion), dorsolateral prefrontal,
early visual, fusiform and superior temporal sulcus (faces, social cues), auditory, and
temporoparietal junction (inferring intent). To change regions, edit `ROIS` in
`src/viralads/features/tribe.py` and rerun with `--summarize-only` (no GPU needed).
On the first video, compare the number of time steps with the clip length and set
`tribe.seconds_per_timestep` in the config to match. If the text part asks for a
Hugging Face login, accept the Llama 3.2 license on Hugging Face with the same account.
TRIBE predicts cortex only, so the nucleus accumbens and amygdala are not available.

**Then train and compare:**

```bash
python scripts/04_train.py --features emotion --name m2_emotion
python scripts/04_train.py --features tribe --name m3_tribe
python scripts/04_train.py --features tribe emotion --name m4_tribe_emotion
python scripts/05_compare.py m3_tribe m4_tribe_emotion --metric mae   # paired bootstrap
```

Each run saves `summary.json`, per-fold metrics and out-of-fold predictions in
`reports/runs/<name>/`. Metrics: Spearman, MAE, RMSE, R², and MAPE (the SMP Challenge metric).
Every run also reports a mean-predictor reference that a useful model must beat.

## Web app: score a new ad

`notebooks/viral_ads_app.ipynb` runs the steps above cell by cell, trains the app's final models
into `models/`, and launches a Gradio web app. Upload an ad video (and optionally the creator's
follower count, caption and so on) to get:

* **Virality:** predicted SMP popularity score and its percentile among the 500 sample videos, from
  every model that can run, each shown with its cross-validated Spearman so you can see how far to
  trust it.
* **Backlash:** warning signals only (anger, disgust, negative valence compared with the sample),
  because there are no backlash labels yet. A future `models/backlash.joblib` is picked up
  automatically.
* An emotion timeline chart and, on a GPU, TRIBE v2 region responses.

```bash
pip install -e ".[emotion,app]"
python scripts/08_app.py --fit       # train the app models, then open http://127.0.0.1:7860
python scripts/08_app.py --share     # public link, e.g. on Colab or a cluster
```

To use TRIBE v2 in the app, run the notebook on Colab with an A100 (or on a cluster GPU): it
installs `tribev2`, runs step 07, retrains the app models with the brain features and prints a
`gradio.live` link you open in your browser. On a machine without a big GPU, the app runs the video
and creator models only.

## Layout

```
configs/default.yaml        dataset ids, paths, sample size, folds, leakage patterns
scripts/                    numbered pipeline steps (thin wrappers)
src/viralads/
  data/smp_video.py         load + cache HF tables, detect keys, merge to one row per post
  data/sample.py            stratified sample, GroupKFold by creator
  data/videos.py            download sampled mp4s
  features/metadata.py      model 1 features (schema-agnostic)
  features/frames.py        frame sampling with OpenCV
  features/emotion.py       model 2: CLIP valence/arousal stand-in
  features/tribe.py         model 3: TRIBE v2 runner and region summaries
  features/cache.py         per-video caching, writes the feature parquet
  app/predictor.py          trains the app's final models, scores one new video
  app/web.py                Gradio web app
  backlash/                 YouTube pilot and B labels (TODO)
  models/regressors.py      ridge and gradient boosting
  evaluation/               CV loop, metrics, paired bootstrap
tests/                      synthetic SMP-shaped data, end-to-end test
data/                       git-ignored: raw/, interim/, processed/, features/
notebooks/, reports/        analysis and figures
```

## Design notes

- **Folds are grouped by creator** (`data/processed/folds.csv`), and every model reuses that
  file, so no creator is in both train and test and model comparisons are paired.
- **The sample is stratified by label quintile**, so 500 videos keep the full label spread.
- **Creator features dominate the baseline.** Follower count largely sets reach. That is fine
  for model 1, but it means models 2 to 4 (video only) answer a different question: how much
  the content itself adds. Consider also running models 2 to 4 with `metadata` added, or
  predicting V relative to the creator's typical popularity.
- **Creator totals are measured at crawl time**, so they partly include the target video's
  own success. Mention this in limitations.

## Data license

SMP-Video is under the SMP Challenge Community License: free for non-commercial research,
no redistribution. Videos and tables stay in git-ignored `data/`. If you share results, cite
the SMP Challenge and display "Powered by SMP Challenge". TRIBE v2 is CC-BY-NC-4.0.
