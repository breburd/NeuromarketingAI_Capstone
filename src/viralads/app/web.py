"""Gradio web app: upload an influencer ad, get virality predictions and backlash signals.

    from viralads.app.web import launch
    launch()                 # local: opens http://127.0.0.1:7860
    launch(share=True)       # Colab / cluster: also prints a public *.gradio.live link

Run it on the GPU machine if you want TRIBE v2 (brain-response) predictions;
anywhere else it runs the video-only and creator models.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from viralads.app.creators import PLATFORMS, CreatorLookupError, configured, lookup_creator
from viralads.app.predictor import Predictor, tribe_available
from viralads.config import load_config

# Validated categorical slots 1-2 (dataviz reference palette), light surface.
BLUE, ORANGE = "#2a78d6", "#eb6834"
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#1f1f1e", "#898781", "#e1e0d9"
LANGUAGES = ["en", "es", "pt", "id", "de", "fr", "ja", "ko", "ru", "th", "tl", "ar", "un"]


def _tier(pct: float) -> str:
    if pct >= 75:
        return "High"
    if pct >= 50:
        return "Above average"
    if pct >= 25:
        return "Below average"
    return "Low"


def timeline_figure(timeline: pd.DataFrame, opening_seconds: float):
    """Valence and arousal per sampled frame. One shared [-1, 1] scale, so one axis."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=110)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    t = timeline["t"].to_numpy()
    ax.axvspan(0, min(opening_seconds, t.max() if len(t) else opening_seconds),
               color=GRID, alpha=0.6, lw=0)
    ax.text(0.1, 0.93, f"opening {opening_seconds:g}s", color=MUTED, fontsize=8,
            transform=ax.get_xaxis_transform())
    ax.axhline(0, color=GRID, lw=1)
    ends = {c: float(timeline[c].iloc[-1]) for c in ("valence", "arousal")} if len(t) else {}
    gap = ends["valence"] - ends["arousal"] if ends else 0.0
    # Push the two end labels apart (in points) when the lines finish close together.
    nudge = {"valence": 0.0, "arousal": 0.0}
    if ends and abs(gap) < 0.15:
        sign = 1 if gap >= 0 else -1
        nudge = {"valence": 6.0 * sign, "arousal": -6.0 * sign}
    for col, color, name in (("valence", BLUE, "Valence (+ pleasant)"),
                             ("arousal", ORANGE, "Arousal (+ exciting)")):
        y = timeline[col].to_numpy()
        ax.plot(t, y, color=color, lw=2, label=name, solid_capstyle="round")
        if len(t):
            ax.annotate(col.capitalize(), (t[-1], y[-1]), xytext=(6, nudge[col]),
                        textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("seconds", color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False,
              fontsize=9, labelcolor=INK)
    ax.set_title("Evoked emotion over the clip (zero-shot CLIP)", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    plt.close(fig)
    return fig


def _num(v):
    return None if v in (None, "") or (isinstance(v, float) and np.isnan(v)) else v


def build_app(cfg_path=None, predictor: Predictor | None = None):
    import gradio as gr

    cfg = load_config(cfg_path)
    keys = json.loads((cfg["paths"]["sample"].parent / "keys.json").read_text())
    pred = predictor or Predictor(cfg, keys)
    can_tribe, tribe_note = tribe_available()
    trained = ", ".join(b["title"] for b in pred.bundles.values()) or "none yet: run the training cells first"
    status = {p: configured(p) for p in PLATFORMS}
    available = ", ".join(p for p, (ok, _) in status.items() if ok) or "none (add API keys to .env)"
    if any(not ok for ok, _ in status.values()):
        available += " · not set up: " + "; ".join(f"{p} ({why})" for p, (ok, why) in status.items() if not ok)

    def lookup(platform, name):
        """Fill the creator fields from the platform's API. Fields it can't get keep what was typed."""
        try:
            c = lookup_creator(platform, name)
        except CreatorLookupError as e:
            return (gr.update(), gr.update(), gr.update(), gr.update(), f"⚠️ {e}", gr.update(open=True))
        vals = [c["followers"], c["following"], c["likes"], c["videos"]]
        msg = (f"✅ **{c['display_name']}** on {platform}: "
               + ", ".join(f"{k} {v:,}" for k, v in zip(("followers", "following", "likes", "videos"), vals)
                           if v is not None))
        notes = [c["note"]] if c.get("note") else []
        if platform != "TikTok":
            notes.append("The creator model was trained on TikTok accounts (SMP-Video), so other platforms' "
                         "counts are an approximation.")
        if notes:
            msg += "  \n<small>" + " ".join(notes) + "</small>"
        return (*[gr.update(value=v) if v is not None else gr.update() for v in vals], msg, gr.update(open=True))

    def run(video, platform, creator_name, followers, following, likes, n_videos, caption, language,
            post_time, music, use_tribe, progress=gr.Progress()):
        if not video:
            raise gr.Error("Upload a video first.")
        if _num(followers) is None and (creator_name or "").strip():
            try:  # look the creator up if they typed a name but skipped the button
                c = lookup_creator(platform, creator_name)
                followers, following, likes, n_videos = (
                    c["followers"], following if c["following"] is None else c["following"],
                    likes if c["likes"] is None else c["likes"], n_videos if c["videos"] is None else c["videos"])
            except CreatorLookupError as e:
                gr.Warning(str(e))
        if not pred.bundles:
            raise gr.Error("No trained models found in models/. Run the training section of the notebook.")
        creator = {"user_follower_count": _num(followers), "user_following_count": _num(following),
                   "user_heart_count": _num(likes), "user_video_count": _num(n_videos),
                   "post_content": caption or None, "post_text_language": language or None,
                   "post_time": post_time or None, "music_title": music or None}
        progress(0.1, desc="Scoring frames with CLIP" + (" and running TRIBE v2" if use_tribe else ""))
        try:
            r = pred.predict(video, creator, use_tribe=bool(use_tribe and can_tribe))
        except Exception as e:  # surface a readable message in the UI
            raise gr.Error(f"Prediction failed: {e}")
        progress(0.9, desc="Formatting results")

        v = r["virality"]
        ok = v[v["status"] == "ok"]
        if len(ok):
            best = ok.iloc[0]
            headline = (f"## Virality: **{_tier(best['percentile'])}**\n"
                        f"Predicted SMP popularity score **{best['score']:.2f}**, higher than "
                        f"**{best['percentile']:.0f}%** of the {int(best['n_train'])} training videos. "
                        f"Model: {best['model']} (cross-validated Spearman {best['cv_spearman']:.2f}).")
            if best["cv_spearman"] < 0.2:
                headline += ("\n\n> This model barely beats guessing in cross-validation, "
                             "so treat the score as weak evidence.")
        else:
            headline = "## Virality: no model could run\nSee the table for what each model needs."
        table = v.assign(
            score=v.get("score", pd.Series(dtype=float)).round(2),
            percentile=v.get("percentile", pd.Series(dtype=float)).round(0),
            cv_spearman=v["cv_spearman"].round(2), cv_mae=v["cv_mae"].round(2),
        )[[c for c in ("model", "status", "score", "percentile", "cv_spearman", "cv_mae", "n_train")
           if c in v.columns]]

        b = r["backlash"]
        if b["kind"] == "model" and "negativity" in b:
            reach_note = (f"from the virality model ({b['reach_model']})" if b["reach_source"] == "virality model"
                          else "from the pilot's own reach model, because no virality model could run")
            back_md = (f"## Backlash risk: **{_tier(b['percentile'])}**\n"
                       f"Risk score **{b['score']:.2f}** (0 to 1), higher than **{b['percentile']:.0f}%** of the "
                       f"{b['n_train']} sponsored YouTube Shorts in the pilot.\n\n"
                       f"* Expected reach: higher than **{b['reach_percentile']:.0f}%** of videos, {reach_note}\n"
                       f"* Predicted share of comments attacking the creator or brand: "
                       f"**{b['negativity']:.0%}**\n\n"
                       f"Risk = reach x predicted hostility, so it is high only when a video is both widely seen "
                       f"and broadly attacked. Pilot model, creator-grouped CV Spearman "
                       f"{b['cv_spearman']:.2f} (hostility alone {b['cv_spearman_neg']:.2f}); treat it as a proof "
                       f"of concept. The table lists what pushed predicted hostility up or down.")
            if b["cv_spearman"] < 0.2:
                back_md += "\n\n> This model barely beats guessing in cross-validation, so treat it as weak evidence."
            back_df = b["drivers"]
        elif b["kind"] == "model":
            back_md = (f"## Backlash risk: **{_tier(b['percentile'])}**\n"
                       f"Score {b['score']:.2f}, higher than {b['percentile']:.0f}% of training videos "
                       f"({b['title']}, CV Spearman {b['cv_spearman']:.2f}).")
            back_df = pd.DataFrame()
        else:
            back_md = ("## Backlash: no trained model yet\n"
                       "There are no backlash labels yet (the YouTube comment pilot is still to do), so this is "
                       "**not a prediction**. These are warning signals from the video's emotional tone. "
                       "*Risk percentile* compares this video with the "
                       f"{b['n_reference']} sample videos; higher means more negative than most.")
            back_df = b["signals"].assign(value=lambda d: d["value"].round(3),
                                          risk_percentile=lambda d: d["risk_percentile"].round(0))
        fig = timeline_figure(r["timeline"], cfg["emotion"]["opening_seconds"])
        brain = pd.DataFrame()
        if r["used_tribe"]:
            f = {k.split(":", 1)[1]: x for k, x in r["features"].items() if k.startswith("tribe:")}
            rois = sorted({k.rsplit("_", 1)[0] for k in f if k.endswith("_mean") and "_rel_" not in k})
            brain = pd.DataFrame([{"region": roi,
                                   **{s: round(f.get(f"{roi}_{s}", np.nan), 4)
                                      for s in ("mean", "peak", "opening", "slope", "rel_mean")}}
                                  for roi in rois])
        return headline, table, fig, back_md, back_df, brain

    with gr.Blocks(title="Viral Ads Predictor") as app:
        gr.Markdown(
            "# Viral Ads Predictor\n"
            "Upload an influencer ad. The app scores the video's evoked emotion"
            + (", runs TRIBE v2 to predict brain response," if can_tribe else "")
            + " and predicts how popular it would be compared with the SMP-Video sample.\n\n"
            f"**Trained models:** {trained}  \n**TRIBE v2:** {'available: ' if can_tribe else 'off, '}{tribe_note}")
        with gr.Row():
            with gr.Column(scale=1):
                video = gr.Video(label="Ad video (mp4)", sources=["upload"])
                with gr.Group():
                    with gr.Row():
                        platform = gr.Dropdown(PLATFORMS, value="YouTube", label="Platform", scale=1)
                        creator_name = gr.Textbox(label="Creator name or @handle",
                                                  placeholder="@creator or profile URL", scale=2)
                    find = gr.Button("Look up creator", size="sm")
                    lookup_md = gr.Markdown(f"<small>Lookup available for: {available}</small>")
                with gr.Accordion("Creator and post details (optional, turns on the creator models)",
                                  open=False) as details:
                    followers = gr.Number(label="Followers", precision=0)
                    following = gr.Number(label="Following", precision=0)
                    likes = gr.Number(label="Total likes received", precision=0)
                    n_videos = gr.Number(label="Videos posted", precision=0)
                    caption = gr.Textbox(label="Caption and hashtags", lines=2)
                    language = gr.Dropdown(LANGUAGES, value="en", label="Caption language")
                    post_time = gr.Textbox(label="Planned post time", placeholder="2026-12-01 18:00 (blank = now)")
                    music = gr.Textbox(label="Music title")
                use_tribe = gr.Checkbox(label="Run TRIBE v2 brain-response model (GPU, slow)",
                                        value=can_tribe, interactive=can_tribe)
                go = gr.Button("Predict", variant="primary")
            with gr.Column(scale=2):
                headline = gr.Markdown()
                table = gr.Dataframe(label="All models", interactive=False, wrap=True)
                plot = gr.Plot(label="Emotion timeline")
                back_md = gr.Markdown()
                back_df = gr.Dataframe(label="Backlash signals", interactive=False)
                with gr.Accordion("Brain response by region (TRIBE v2)", open=False):
                    brain = gr.Dataframe(interactive=False)
        gr.Markdown(
            "<small>Popularity is the SMP Challenge label (log scale of views per day). Emotion scores "
            "come from zero-shot CLIP: they describe what frames look like, not a validated measure "
            "of what viewers feel. TRIBE v2 predicts an average viewer's cortical response "
            "(CC-BY-NC-4.0, research use only).</small>")
        find.click(lookup, [platform, creator_name], [followers, following, likes, n_videos, lookup_md, details])
        creator_name.submit(lookup, [platform, creator_name],
                            [followers, following, likes, n_videos, lookup_md, details])
        go.click(run, [video, platform, creator_name, followers, following, likes, n_videos, caption, language,
                       post_time, music, use_tribe], [headline, table, plot, back_md, back_df, brain])
    return app


def launch(cfg_path=None, share: bool | None = None, **kwargs):
    """Start the web app. share=None turns on a public link automatically in Colab."""
    if share is None:
        try:
            import google.colab  # noqa: F401
            share = True
        except ImportError:
            share = False
    app = build_app(cfg_path)
    return app.launch(share=share, **kwargs)
