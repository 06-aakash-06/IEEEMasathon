"""
frontend/api/assess.py - Live 5-model damage assessment, running as a Vercel Python Function
(Fluid Compute "large functions" beta, CPU-only torch). This is the one part of Strata's
model-inference stack that runs for real on Vercel, alongside the precomputed Hurricane
Harvey demo data the rest of the app reads from static JSON.

Ensemble: ConvNeXt, ResNet-50+RSP, EfficientNet (all fine-tuned). RemoteCLIP and the
Moondream2 VLM signal are disabled here -- RemoteCLIP's domain checkpoint alone is ~600MB of
extra runtime memory for a model that (per the shipped checkpoints) has no fitted
classification head anyway, and the VLM was already disabled upstream. Grad-CAM and the
reconstruction-diff autoencoder both run live, same as the original local app.

Checkpoints are NOT bundled into the deployment (Vercel's CLI rejects any single deployed
file over 100MB, and convnext/resnet alone are 270-320MB) and are NOT cached to /tmp either
(Vercel's ephemeral disk quota is smaller than the ~640MB combined checkpoint size). Instead
they're stored in Vercel Blob and streamed directly into memory via torch.load(BytesIO(...))
the first time each is needed -- see REMOTE_CHECKPOINT_BASE in src/training/checkpoints.py
and src/models/autoencoder.py's load_autoencoder(). Once loaded, the resulting nn.Module
stays resident in the cached `_pipeline` singleton for the life of the warm instance.

Known platform limits (Vercel Python Functions, 2026): request/response bodies are capped at
4.5MB, so batch uploads must stay small (a handful of tile-sized images); function memory is
2GB on Hobby, which is enough for these three CNNs but not the full original 5-member roster.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import io
import base64
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import pandas as pd

from src.config.config import get_default_config
from src.inference.pipeline import DamageAssessmentPipeline
from src.intelligence.zones import build_zones
import src.training.checkpoints as _checkpoints_module

app = FastAPI()
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=False,
    allow_methods=["*"], allow_headers=["*"],
)

# Public Vercel Blob store (strata-models) holding the fine-tuned checkpoints. Blob URLs are
# content-addressed and stable once uploaded, so hardcoding this base is safe.
MODEL_BLOB_BASE = "https://u1bzclznundwldhx.public.blob.vercel-storage.com/models"

_pipeline: Optional[DamageAssessmentPipeline] = None


def get_pipeline() -> DamageAssessmentPipeline:
    global _pipeline
    if _pipeline is None:
        # Nothing is bundled or on local disk here -- this tells load_checkpoint() and
        # load_autoencoder() to stream each checkpoint from Blob into memory on first use.
        _checkpoints_module.REMOTE_CHECKPOINT_BASE = MODEL_BLOB_BASE
        cfg = get_default_config()
        # Trimmed ensemble -- see module docstring for why remoteclip/vlm are off here.
        cfg.ensemble.enabled_models["remoteclip"] = False
        cfg.ensemble.enabled_models["vlm"] = False
        cfg.ensemble.enabled_models["baseline_cnn"] = False
        # log_predictions writes to a local audit_log.jsonl -- the Vercel filesystem is
        # read-only outside /tmp, so this is off; the Model Notes audit trail is browser-local.
        _pipeline = DamageAssessmentPipeline(config=cfg, log_predictions=False)
    return _pipeline


def _data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@app.get("/api/assess/status")
def status():
    p = get_pipeline()
    return {"active_members": p.get_active_members(), "model_version": p.model_version}


@app.post("/api/assess/tile")
async def assess_tile(file: UploadFile = File(...), threshold: float = Form(0.5)):
    p = get_pipeline()
    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image file")

    try:
        result = p.predict(
            image=image, filename=file.filename, threshold=threshold,
            include_gradcam=True, include_reconstruction=True,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Assessment failed: {e}")

    explainability = result.get("explainability")
    gradcam_overlay = _data_uri(explainability["overlay"]) if explainability else None
    gradcam_overlays = {
        name: _data_uri(exp["overlay"])
        for name, exp in (result.get("explainability_by_model") or {}).items()
    }

    recon = result.get("reconstruction")
    reconstruction = None
    if recon:
        reconstruction = {
            "original": _data_uri(recon["original"]),
            "reconstruction": _data_uri(recon["reconstruction"]),
            "error_heatmap": _data_uri(recon["error_heatmap"]),
            "error_overlay": _data_uri(recon["error_overlay"]),
            "mean_error": recon["mean_error"],
            "max_error": recon["max_error"],
            "damage_area_fraction": recon["damage_area_fraction"],
        }

    return {
        "filename": result["filename"],
        "prediction": result["prediction"],
        "damage_probability": result["damage_probability"],
        "confidence": result["confidence"],
        "model_predictions": result["model_predictions"],
        "disagreement": result["disagreement"],
        "priority": result["priority"],
        "priority_score": result["priority_score"],
        "survivor_priority_score": result["survivor_priority_score"],
        "escalation_bucket": result["escalation_bucket"],
        "requires_human_review": result["requires_human_review"],
        "triage_reasons": result["triage_reasons"],
        "coordinates": result["coordinates"],
        "storm_context": result["storm_context"],
        "reconstruction": reconstruction,
        "gradcam_overlay": gradcam_overlay,
        "gradcam_source_model": explainability["source_model"] if explainability else None,
        "gradcam_overlays": gradcam_overlays,
        "gradcam_stability": result.get("gradcam_stability"),
        "remoteclip_similarity": result.get("remoteclip_similarity"),
        "active_sensing": result.get("active_sensing"),
        "reliability": result.get("reliability"),
        "vlm_explanation": result.get("vlm_explanation"),
        "model_version": result["model_version"],
        "threshold_used": result["threshold_used"],
        "zone_id": result["zone_id"],
    }


MAX_BATCH_FILES = 40


@app.post("/api/assess/batch")
async def assess_batch(files: List[UploadFile] = File(...), threshold: float = Form(0.5)):
    p = get_pipeline()
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Keep batches to {MAX_BATCH_FILES} images or fewer on this hosted demo "
                   "(Vercel Functions cap request bodies at 4.5MB).",
        )

    rows = []
    for f in files:
        contents = await f.read()
        try:
            image = Image.open(io.BytesIO(contents)).convert("RGB")
        except Exception:
            continue
        try:
            res = p.predict(
                image=image, filename=f.filename, threshold=threshold,
                include_gradcam=False, include_reconstruction=False,
            )
        except Exception:
            continue
        coords = res["coordinates"]
        rows.append({
            "filename": res["filename"],
            "prediction": res["prediction"],
            "damage_probability": res["damage_probability"],
            "confidence": res["confidence"],
            "priority": res["priority"],
            "priority_score": res["priority_score"],
            "escalation_bucket": res["escalation_bucket"],
            "requires_human_review": res["requires_human_review"],
            "disagreement_level": res["disagreement"]["agreement_level"],
            "disagreement_std": res["disagreement"]["disagreement_std"],
            "survivor_priority_score": res["survivor_priority_score"],
            "reliability_score": res["reliability"]["reliability_score"],
            "reliability_label": res["reliability"]["reliability_label"],
            "active_sensing_action": res["active_sensing"]["recommended_action"],
            "longitude": coords[0] if coords else None,
            "latitude": coords[1] if coords else None,
            **{f"model_{k}": v for k, v in res["model_predictions"].items()},
        })

    if not rows:
        raise HTTPException(status_code=400, detail="No usable images in this upload")

    df = pd.DataFrame(rows)
    zones_payload = []
    df["zone_id"] = -1
    geolocated = df.dropna(subset=["longitude", "latitude"])
    if len(geolocated) >= 3:
        try:
            tiles_with_zone, zones_df = build_zones(geolocated)
            zone_map = dict(zip(tiles_with_zone["filename"], tiles_with_zone["cluster_id"]))
            df["zone_id"] = df["filename"].map(zone_map).fillna(-1).astype(int)
            zones_payload = zones_df.where(pd.notna(zones_df), None).to_dict(orient="records")
        except Exception:
            pass  # clustering is best-effort; tile-level results are unaffected

    tiles_payload = df.where(pd.notna(df), None).to_dict(orient="records")
    return {"tiles": tiles_payload, "zones": zones_payload}
