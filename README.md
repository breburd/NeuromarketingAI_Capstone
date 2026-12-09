# viral-ads: predicting virality and backlash risk of influencer video ads

Neuromarketing capstone. Given a short social video, predict

- **V, virality**: SMP-Video popularity, `s = log2(views / days since posting) + 1`
- **B, backlash risk**: reach percentile × share of comments attacking the creator or brand (YouTube Shorts pilot)

and compare four models on the same creator-grouped folds:

| # | Model | Feature set(s) | Status |
|---|-------|----------------|--------|
| 1 | Traditional baseline | `metadata` (post, video, creator features) | **working** |
| 2 | Evoked emotion | `emotion` (zero-shot CLIP valence/arousal) | `scripts/06_emotion_features.py` |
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
zero-shot measure: it describes what frames look like, not a validated measure of what
viewers feel (LIRIS-ACCEDE ratings were planned for calibration but were not used).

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
* **Backlash:** risk score (0 to 1) = the virality model's reach percentile × predicted share of
  hostile comments, plus what pushed hostility up or down. Needs `models/backlash.joblib` from the
  backlash pilot below; until then the app shows warning signals only.
* An emotion timeline chart and, on a GPU, TRIBE v2 region responses.

**Creator lookup.** Pick the platform, type the creator's name, @handle or profile URL, and click
*Look up creator* (or just press Predict): the app fills in follower count and the other creator
fields through each platform's official API. Fields it can't get stay blank for you to type in.

| Platform | What it fills in | What you need in `.env` |
|---|---|---|
| YouTube | subscribers, videos | `YOUTUBE_API_KEY` (the same key as the backlash pilot) |
| TikTok | followers, following, likes, videos | `TIKTOK_CLIENT_KEY`, `TIKTOK_CLIENT_SECRET` from an approved [TikTok Research API](https://developers.tiktok.com/products/research-api/) application |
| Instagram | followers, following, posts | `IG_ACCESS_TOKEN`, `IG_USER_ID` (Graph API Business Discovery; only finds business or creator accounts) |

The creator model was trained on TikTok accounts (SMP-Video), so YouTube and Instagram counts are
an approximation.

```bash
pip install -e ".[emotion,app]"
python scripts/08_app.py --fit       # train the app models, then open http://127.0.0.1:7860
python scripts/08_app.py --share     # public link, e.g. on Colab or a cluster
```

To use TRIBE v2 in the app, run the notebook on Colab with an A100 (or on a cluster GPU): it
installs `tribev2`, runs step 07, retrains the app models with the brain features and prints a
`gradio.live` link you open in your browser. On a machine without a big GPU, the app runs the video
and creator models only.

## Backlash model (YouTube Shorts pilot)

**Label.** For each sponsored Short, every sampled comment is labelled by stance: attacks the creator,
attacks the brand or product, defends, positive, or neutral. Negative sentiment alone is not
backlash ("this made me cry" is negative but loyal), so only attacks count.

* `neg_share` = like-weighted share of attacking comments, shrunk toward the pooled average
  (prior strength 20 comments) so a video with 3 comments, 2 hostile, doesn't look like a scandal.
* `reach_pct` = percentile of over-performance: log views minus the creator's median log views over
  their recent uploads (falls back to views per day).
* **B = reach_pct × neg_share**: high only when a video is both widely seen and broadly attacked.

**Model.** `B_hat = reach_hat × neg_hat`. A ridge model predicts hostility (logit of `neg_share`)
from things known before posting: thumbnail emotion (CLIP valence, arousal, anger, disgust...),
caption flags (ad disclosure, hard-sell phrases such as codes and links, ALL CAPS, exclamation
marks) and creator size. In the app, `reach_hat` is the virality model's percentile for the
uploaded video and the image features come from its opening seconds, so both halves of the
capstone's definition (high engagement × strongly negative response) come from the trained models.
Evaluation is creator-grouped CV; the script also prints Spearman correlations of evoked valence,
anger, disclosure and hard-sell with hostility, which test the Persuasion Knowledge Model and
negativity-bias hypotheses directly.

```bash
pip install -e ".[emotion]"
python scripts/09_collect_youtube.py           # needs YOUTUBE_API_KEY in .env; ~1,200 quota units
#   then open data/raw/youtube/candidates.csv and set keep=FALSE for non-ads
python scripts/10_label_comments.py            # zero-shot stance labels + hand_check.csv
python scripts/10_label_comments.py --agreement   # after hand-labelling ~100 comments: Cohen's kappa
python scripts/11_train_backlash.py            # CV metrics + models/backlash.joblib for the app
```

`09` accepts `--video-ids seeds.txt` (ids or URLs, one per line) to add known brand-deal
controversies on purpose, since real backlash is rare in a random sample. It stores no video
files, only metadata, thumbnails and comments, and records videos with comments turned off (a
possible backlash signal in itself; mention them in limitations).

Limits to state in the report: a small pilot (aim for 50 to 150 videos), YouTube rather than
TikTok/Instagram, thumbnails standing in for the video during training, comments sampled by
relevance, and zero-shot stance labels validated on about 100 hand labels.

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
  app/creators.py           creator lookup (YouTube, TikTok, Instagram official APIs)
  backlash/                 YouTube pilot: collection, stance, B labels, model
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

## Datasets & models

This repo contains only my code. It does not include any SMP-Video data or TRIBE v2
weights: each user downloads them from the official source and accepts the license there.
`data/` and model caches are git-ignored.

### SMP-Video (Social Media Prediction Challenge)

- **Source:** [huggingface.co/datasets/smpchallenge/SMP-Video](https://huggingface.co/datasets/smpchallenge/SMP-Video) (gated: accept the terms while signed in)
- **License:** SMP Challenge Community License Agreement (shown on the dataset page)
- **Allowed:** free use for research and non-commercial purposes. Commercial use requires
  registering with the organizers.
- **Not allowed:** using the data, derivatives or outputs to develop or enhance a
  foundational generative AI model.
- **If you share data or derived work with others**, include a copy of the agreement and its
  notice ("This SMP Challenge dataset is licensed under the SMP Challenge Community License,
  Copyright © SMP Challenge. All Rights Reserved.") and display **"Powered by SMP Challenge"**
  in the related website, app or documentation. This repo shares neither.
- **Cite:** the dataset page lists four BibTeX entries to cite. The main one:

  ```bibtex
  @inproceedings{SMPanalysis2023,
    title     = {SMP Challenge: An Overview and Analysis of Social Media Prediction Challenge},
    author    = {Wu, Bo and Liu, Peiye and Cheng, Wen-Huang and Liu, Bei and Zeng, Zhaoyang
                 and Wang, Jia and Huang, Qiushi and Luo, Jiebo},
    booktitle = {Proceedings of the 31st ACM International Conference on Multimedia},
    year      = {2023}
  }
  ```

  Copy the other three (`SMPdataset2019`, `Wu2017TemporalContext`, `Wu2016Prediction`)
  from the dataset page.

Powered by SMP Challenge.

### TRIBE v2 (Meta FAIR)

- **Source:** code at [github.com/facebookresearch/tribev2](https://github.com/facebookresearch/tribev2),
  weights at [huggingface.co/facebook/tribev2](https://huggingface.co/facebook/tribev2)
- **License:** [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): use and adapt
  with attribution, **non-commercial only**. The app in this repo is a research demo, not a
  commercial product.
- TRIBE's text encoder loads Llama 3.2 from Hugging Face, which has its own license
  (Llama 3.2 Community License) that you accept on the model page.
- **Cite:**

  ```bibtex
  @article{dascoli2026foundation,
    title   = {A foundation model of vision, audition, and language for in-silico neuroscience},
    author  = {d'Ascoli, St{\'e}phane and Rapin, J{\'e}r{\'e}my and Benchetrit, Yohann and Brooks, Teon
               and Begany, Katelyn and Raugel, Jos{\'e}phine and Banville, Hubert and King, Jean-R{\'e}mi},
    journal = {arXiv preprint arXiv:2605.04326},
    year    = {2026}
  }
  ```

### This repository's code

Licensed under the MIT License (see [LICENSE](LICENSE)). That covers only the code here, not
the datasets or models above, which keep their own licenses.
