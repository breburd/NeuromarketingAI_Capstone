"""Model 3 inputs: TRIBE v2 predicted brain response, summarised per region.

TRIBE v2 (facebook/tribev2, CC-BY-NC-4.0) predicts an average subject's fMRI
response on the fsaverage5 cortical mesh: preds has shape
(n_timesteps, n_vertices), about 20k vertices (10,242 per hemisphere, left
first). It does not output valence or engagement, so we reduce it to a few
numbers per region of interest (ROI) and let model 3 map those to V.

ROIs come from the Destrieux atlas on fsaverage5 (nilearn), chosen for
neuromarketing relevance. TRIBE predicts cortex only, so the nucleus
accumbens and amygdala are not available; say so in limitations.

Per ROI (averaged over both hemispheres):
  <roi>_mean      mean response over the clip
  <roi>_peak      highest time point
  <roi>_opening   mean over the first few seconds (Tong et al. 2020 window)
  <roi>_slope     linear trend over the clip
"""
from __future__ import annotations

import numpy as np

N_PER_HEMI = 10242

# Destrieux label names (nilearn) grouped into neuromarketing-relevant regions.
ROIS = {
    "vmpfc_ofc": ["G_rectus", "G_orbital", "S_suborbital", "G_subcallosal", "S_orbital_med-olfact"],
    "acc": ["G_and_S_cingul-Ant"],
    "ant_insula": ["G_insular_short", "S_circular_insula_ant"],
    "dlpfc": ["G_front_middle", "S_front_sup"],
    "visual_early": ["Pole_occipital", "S_calcarine", "G_cuneus"],
    "face_body": ["G_oc-temp_lat-fusifor", "S_temporal_sup"],   # fusiform, STS (faces, social cues)
    "auditory": ["G_temp_sup-G_T_transv", "S_temporal_transverse", "G_temp_sup-Plan_tempo"],
    "tpj": ["G_pariet_inf-Angular", "G_pariet_inf-Supramar"],  # mentalising: "what does this creator want?"
}


def load_destrieux_masks(rois: dict = ROIS) -> dict[str, np.ndarray]:
    """Boolean vertex masks over the full (left+right) fsaverage5 mesh."""
    from nilearn import datasets

    atlas = datasets.fetch_atlas_surf_destrieux()
    names = [n.decode() if isinstance(n, bytes) else str(n) for n in atlas["labels"]]
    per_vertex = np.concatenate([np.asarray(atlas["map_left"]), np.asarray(atlas["map_right"])])
    label_of = np.array(names, dtype=object)[per_vertex]
    masks = {}
    for roi, labels in rois.items():
        m = np.isin(label_of, labels)
        if not m.any():
            print(f"Warning: no vertices for ROI {roi} ({labels}); skipping it. "
                  f"Atlas labels are: {names}")
            continue
        masks[roi] = m
    if not masks:
        raise ValueError("No ROI matched the atlas labels.")
    return masks


def summarize_tribe(preds: np.ndarray, masks: dict[str, np.ndarray], seconds_per_timestep: float = 1.0,
                    opening_seconds: float = 5.0) -> dict[str, float]:
    """(n_timesteps, n_vertices) -> flat dict of ROI features."""
    preds = np.asarray(preds, dtype=np.float32)
    n_t, n_v = preds.shape
    t = np.arange(n_t) * seconds_per_timestep
    opening = t < opening_seconds
    if not opening.any():
        opening[0] = True
    feats = {"n_timesteps": float(n_t)}
    whole = preds.mean(axis=1)
    rois = {"cortex": whole}
    for roi, m in masks.items():
        if m.shape[0] != n_v:
            raise ValueError(f"Mask has {m.shape[0]} vertices but preds have {n_v}.")
        rois[roi] = preds[:, m].mean(axis=1)
    for roi, x in rois.items():
        feats[f"{roi}_mean"] = float(x.mean())
        feats[f"{roi}_peak"] = float(x.max())
        feats[f"{roi}_opening"] = float(x[opening].mean())
        feats[f"{roi}_slope"] = float(np.polyfit(t, x, 1)[0]) if n_t > 1 else 0.0
    # Relative to whole cortex, so a generally "loud" clip doesn't inflate every ROI.
    for roi in masks:
        feats[f"{roi}_rel_mean"] = feats[f"{roi}_mean"] - feats["cortex_mean"]
    return feats


class TribeRunner:
    """Thin wrapper around the TRIBE v2 package (install it from GitHub, see README)."""

    def __init__(self, model_id: str = "facebook/tribev2", cache_folder: str = "./cache"):
        from tribev2 import TribeModel

        self.model = TribeModel.from_pretrained(model_id, cache_folder=cache_folder)

    def predict(self, video_path: str) -> np.ndarray:
        events = self.model.get_events_dataframe(video_path=str(video_path))
        preds, _segments = self.model.predict(events=events)
        return np.asarray(preds)
