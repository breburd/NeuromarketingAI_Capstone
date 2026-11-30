"""Backlash pilot (YouTube Data API).  [TODO]

Planned modules:
  youtube.py   search sponsored Shorts, pull metadata + commentThreads
               (key from YOUTUBE_API_KEY in .env, never hard-coded)
  stance.py    label each comment: attacks creator / attacks brand / defends /
               positive / neutral
  labels.py    B = reach percentile x shrunk negativity share
Output: data/processed/backlash_pilot.parquet keyed by video id.
"""
