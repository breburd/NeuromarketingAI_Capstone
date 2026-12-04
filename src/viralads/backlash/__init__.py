"""Backlash-risk pilot built from YouTube Shorts (no video download).

  youtube.py   collect sponsored Shorts: metadata, thumbnails, comments (YouTube Data API)
  stance.py    label each comment's stance toward the creator or brand
  labels.py    B = reach percentile x shrunk negativity share
  features.py  pre-posting features: thumbnail emotion, caption text, creator size
  model.py     B_hat = reach_hat x neg_hat, creator-grouped CV, app scoring

Scripts: 09_collect_youtube.py -> 10_label_comments.py -> 11_train_backlash.py
"""
