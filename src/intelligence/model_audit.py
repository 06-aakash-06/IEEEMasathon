"""
src/intelligence/model_audit.py - Dataset-level spurious-correlation heuristic (Screen 6).

Post-hoc analysis of Grad-CAM heatmaps over a bounded sample of scanned tiles: computes what
fraction of each heatmap's attention energy falls in the outer border ring of the image rather
than the central region. Real damage cues (collapsed roofs, flooding, debris) are typically
photographed centered in a tile; a model that's instead reliably keying off image borders,
vignetting, or edge artifacts (a common source of spurious correlation, e.g. cloud shadows or
tiling seams near tile edges) will show a high border-energy fraction across many tiles.

This is a heuristic proxy, not a proof of any specific confound -- it flags a pattern worth a
human dataset review, exactly as the spec intends ("post-hoc analysis...to identify biased or
noisy training examples").
"""
from typing import Any, Dict, List
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

from src.config.config import PROJECT_ROOT

AUDIT_CACHE_PATH = PROJECT_ROOT / "outputs" / "reports" / "model_audit.json"

_BORDER_RING_FRACTION = 0.20  # outer 20% of each edge counts as "border"
# NOTE: a 20%-wide ring covers 1-(1-2*0.20)^2 = 64% of a tile's *area*, so even a perfectly
# uniform (non-informative) heatmap would score 0.64 on raw border-energy-fraction alone.
# We therefore score each tile by its EXCESS over that uniform-baseline expectation, not the
# raw fraction -- only genuine over-concentration in the border counts as suspicious.
_UNIFORM_BASELINE_FRACTION = 1.0 - (1.0 - 2 * _BORDER_RING_FRACTION) ** 2
_TILE_FLAG_EXCESS_THRESHOLD = 0.12   # a tile is "border-heavy" if it exceeds the uniform baseline by >0.12
_DATASET_FLAG_THRESHOLD = 0.25       # dataset-level flag fires if >25% of sampled tiles are border-heavy


def _border_energy_excess(heatmap: np.ndarray) -> float:
    """Returns (observed border-energy fraction - uniform-baseline fraction). Positive means
    the heatmap concentrates more attention in the border ring than pure chance/area would
    predict; negative/near-zero means attention is genuinely centered."""
    h, w = heatmap.shape
    bh, bw = int(h * _BORDER_RING_FRACTION), int(w * _BORDER_RING_FRACTION)
    total_energy = float(heatmap.sum()) + 1e-8

    mask = np.zeros_like(heatmap, dtype=bool)
    mask[:bh, :] = True
    mask[-bh:, :] = True
    mask[:, :bw] = True
    mask[:, -bw:] = True

    border_energy = float(heatmap[mask].sum())
    observed_fraction = border_energy / total_energy
    return observed_fraction - _UNIFORM_BASELINE_FRACTION


def run_model_audit(pipeline, batch_df: pd.DataFrame, sample_size: int = 40, seed: int = 42) -> Dict[str, Any]:
    """
    Runs the border-energy heuristic over a random sample of tiles the batch flagged as
    'damage' (the predictions we most want to trust), using whichever CNN Grad-CAM explainer
    the pipeline prefers. Bounded sample size keeps this a fast, on-demand endpoint rather
    than a full-corpus job.
    """
    if pipeline.explainer is None:
        return {
            "has_data": False,
            "reason": "No Grad-CAM-capable CNN member is active; cannot run the spurious-correlation audit.",
        }

    damage_tiles = batch_df[batch_df["prediction"] == "damage"]
    n = min(sample_size, len(damage_tiles))
    if n == 0:
        return {"has_data": False, "reason": "No damage-predicted tiles available to audit."}

    sample = damage_tiles.sample(n=n, random_state=seed)

    excesses: List[float] = []
    flagged_files: List[str] = []
    errors = 0
    for _, row in sample.iterrows():
        img_path = PROJECT_ROOT / row["filepath"]
        try:
            img = Image.open(img_path).convert("RGB")
            tensor = pipeline.transforms(img).to(pipeline.device)
            heatmap, _, _ = pipeline.explainer.generate_heatmap(tensor)
            excess = _border_energy_excess(heatmap)
            excesses.append(excess)
            if excess > _TILE_FLAG_EXCESS_THRESHOLD:
                flagged_files.append(row["filename"])
        except Exception:
            errors += 1
            continue

    if not excesses:
        return {"has_data": False, "reason": "Grad-CAM failed on every sampled tile."}

    excess_arr = np.array(excesses)
    pct_border_heavy = float((excess_arr > _TILE_FLAG_EXCESS_THRESHOLD).mean())
    flagged = pct_border_heavy > _DATASET_FLAG_THRESHOLD

    result = {
        "has_data": True,
        "source_model": pipeline.gradcam_model_name,
        "n_sampled": len(excesses),
        "n_errors": errors,
        "uniform_baseline_fraction": round(_UNIFORM_BASELINE_FRACTION, 4),
        "mean_border_energy_excess": round(float(excess_arr.mean()), 4),
        "pct_border_heavy_tiles": round(pct_border_heavy * 100, 1),
        "flagged": flagged,
        "flag_message": (
            "⚠ POTENTIAL SPURIOUS CORRELATION: "
            f"{pct_border_heavy * 100:.0f}% of sampled damage-predicted tiles show Grad-CAM "
            f"attention concentrated in the image border ring rather than the tile center "
            "(cloud shadows, tiling seams, or edge artifacts are common causes) -- recommend "
            "a human review of these examples before trusting them at face value."
            if flagged else
            "No dataset-level spurious-correlation pattern detected in this sample: Grad-CAM "
            "attention is predominantly centered on the tile, consistent with the model "
            "keying off real structural damage cues rather than edge artifacts."
        ),
        "flagged_tile_examples": flagged_files[:10],
        "border_ring_fraction": _BORDER_RING_FRACTION,
        "tile_flag_excess_threshold": _TILE_FLAG_EXCESS_THRESHOLD,
        "dataset_flag_threshold": _DATASET_FLAG_THRESHOLD,
    }
    return result


def load_or_run_model_audit(
    pipeline, batch_df: pd.DataFrame, refresh: bool = False, cache_path: Path = AUDIT_CACHE_PATH
) -> Dict[str, Any]:
    if not refresh and cache_path.exists():
        try:
            return json.loads(cache_path.read_text())
        except Exception:
            pass

    result = run_model_audit(pipeline, batch_df)
    if result.get("has_data"):
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(result, indent=2))
    return result
