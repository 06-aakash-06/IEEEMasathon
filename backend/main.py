from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
from datetime import datetime
import math
import io
import os
import json
import base64
import shutil
import tempfile
from urllib.parse import quote
from PIL import Image

from src.config.config import PROJECT_ROOT, get_default_config
from src.inference.pipeline import DamageAssessmentPipeline
from src.intelligence.audit import (
    log_event, read_audit_log,
    HUMAN_CONFIRM, HUMAN_FLAG, HUMAN_CLEAR, HUMAN_VERIFY, HUMAN_DISMISS,
)
from src.intelligence.situation_report import (
    generate_situation_report, generate_sms_digest,
)
from src.intelligence.report_export import report_to_pdf_bytes
from src.intelligence.storm_context import get_storm_context, HARVEY_TRACK
from src.intelligence.shelters import get_nearest_shelter
from src.intelligence.model_audit import load_or_run_model_audit
from src.intelligence.llm_narrative import (
    generate_overall_narrative, generate_zone_narrative, is_configured as llm_is_configured,
    API_KEY_ENV, DEFAULT_MODEL, MODEL_ENV,
)
from src.intelligence.zone_report import build_zone_pdf, ZoneTileArtifacts
from src.intelligence.batch_export import build_batch_export
from src.inference.ingest import geographic_footprint, extract_zip_images
from src.intelligence import datasets as ds

app = FastAPI(title="Disaster Intelligence API")

# Enable CORS for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def _dataset_csvs(dataset_id: str):
    """Resolves a dataset_id (from the frontend's dataset switcher) to its two CSV paths."""
    try:
        return ds.dataset_csv_paths(dataset_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Unknown dataset '{dataset_id}'")


# Global pipeline instance (lazy loaded)
pipeline = None

def get_pipeline_instance():
    global pipeline
    if pipeline is None:
        try:
            pipeline = DamageAssessmentPipeline(config=get_default_config())
        except Exception as e:
            print(f"Failed to load pipeline: {e}")
    return pipeline

def clean_nan(val):
    if isinstance(val, float) and math.isnan(val):
        return None
    return val

def df_to_dict(df):
    if df is None or df.empty:
        return []
    records = df.to_dict(orient="records")
    for r in records:
        for k, v in r.items():
            r[k] = clean_nan(v)
    return records

def pil_to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"

def _build_report_data(batch_df: pd.DataFrame, zones_df: pd.DataFrame) -> dict:
    return {
        "total_images_assessed": len(batch_df),
        "predicted_damage_count": int((batch_df["prediction"] == "damage").sum()),
        "predicted_safe_count": int((batch_df["prediction"] == "no_damage").sum()),
        "high_priority_count": int((batch_df["priority"] == "HIGH").sum()),
        "medium_priority_count": int((batch_df["priority"] == "MEDIUM").sum()),
        "low_priority_count": int((batch_df["priority"] == "LOW").sum()),
        "num_spatial_clusters": int(zones_df["zone_id"].nunique()) if zones_df is not None and not zones_df.empty else 0,
        "clustered_damage_tiles": int((batch_df.get("zone_id", pd.Series(dtype=int)) != -1).sum()) if "zone_id" in batch_df.columns else 0,
        "avg_survivor_priority": (
            float(batch_df["survivor_priority_score"].mean())
            if "survivor_priority_score" in batch_df.columns and len(batch_df) else None
        ),
        # Descriptors derived from the data itself rather than assumed from a fixed dataset.
        "geographic_footprint": geographic_footprint(batch_df),
        "ungeolocated_count": (
            int((~batch_df["has_coordinates"]).sum()) if "has_coordinates" in batch_df.columns
            else int(batch_df["latitude"].isna().sum()) if "latitude" in batch_df.columns else 0
        ),
        "incident_name": os.environ.get("INCIDENT_NAME") or None,
        "storm_name": get_default_config().intelligence.storm_name,
    }

@app.get("/api/status")
def get_status():
    p = get_pipeline_instance()
    if p is None:
        return {"status": "error", "message": "Pipeline failed to initialize"}
    active = p.get_active_members()
    return {
        "status": "ok",
        "active_members": len(active),
        "model_status": p.model_status
    }

@app.get("/api/datasets")
def get_datasets():
    return ds.list_datasets()

@app.delete("/api/datasets/{dataset_id}")
def delete_dataset(dataset_id: str):
    try:
        ds.delete_dataset(dataset_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"deleted": dataset_id}

@app.get("/api/dashboard/metrics")
def get_metrics(dataset_id: str = ds.HARVEY_ID):
    batch_csv, _ = _dataset_csvs(dataset_id)
    if not batch_csv.exists():
        return {"error": "No batch data found"}
    df = pd.read_csv(batch_csv)
    n_scanned = len(df)
    n_flagged = int((df["prediction"] == "damage").sum())
    n_review = int((df["escalation_bucket"] == "needs_review").sum())
    avg_conf = float(df["confidence"].mean()) if n_scanned else 0.0
    avg_survivor_priority = (
        float(df["survivor_priority_score"].mean())
        if "survivor_priority_score" in df.columns and n_scanned else 0.0
    )
    return {
        "n_scanned": n_scanned,
        "n_flagged": n_flagged,
        "n_review": n_review,
        "avg_conf": avg_conf,
        "avg_survivor_priority": avg_survivor_priority,
    }

def _zones_with_survivor_priority(dataset_id: str) -> pd.DataFrame:
    """Zone aggregates enriched with per-zone survivor-priority / reliability means,
    computed live from the tile-level batch corpus (zones.csv itself only has DBSCAN
    aggregate columns from build_zones())."""
    batch_csv, zones_csv = _dataset_csvs(dataset_id)
    zones_df = pd.read_csv(zones_csv)
    if not batch_csv.exists():
        zones_df["avg_survivor_priority"] = None
        zones_df["avg_reliability_score"] = None
        return zones_df
    batch_df = pd.read_csv(batch_csv)
    if "survivor_priority_score" not in batch_df.columns:
        zones_df["avg_survivor_priority"] = None
        zones_df["avg_reliability_score"] = None
        return zones_df
    agg_cols = {"survivor_priority_score": "avg_survivor_priority"}
    if "reliability_score" in batch_df.columns:
        agg_cols["reliability_score"] = "avg_reliability_score"
    zone_agg = batch_df.groupby("zone_id").agg({k: "mean" for k in agg_cols}).rename(columns=agg_cols)
    zones_df = zones_df.merge(zone_agg, on="zone_id", how="left")
    return zones_df

@app.get("/api/zones")
def get_zones(dataset_id: str = ds.HARVEY_ID):
    _, zones_csv = _dataset_csvs(dataset_id)
    if not zones_csv.exists():
        return []
    return df_to_dict(_zones_with_survivor_priority(dataset_id))

@app.get("/api/zones/{zone_id}")
def get_zone(zone_id: int, dataset_id: str = ds.HARVEY_ID):
    _, zones_csv = _dataset_csvs(dataset_id)
    if not zones_csv.exists():
        raise HTTPException(status_code=404, detail="Zone data not found")
    df = _zones_with_survivor_priority(dataset_id)
    zone_df = df[df["zone_id"] == zone_id]
    if zone_df.empty:
        raise HTTPException(status_code=404, detail="Zone not found")
    return df_to_dict(zone_df)[0]

@app.get("/api/zones/{zone_id}/shelter")
def get_zone_shelter(zone_id: int, dataset_id: str = ds.HARVEY_ID):
    _, zones_csv = _dataset_csvs(dataset_id)
    if not zones_csv.exists():
        raise HTTPException(status_code=404, detail="Zone data not found")
    df = pd.read_csv(zones_csv)
    zone_df = df[df["zone_id"] == zone_id]
    if zone_df.empty:
        raise HTTPException(status_code=404, detail="Zone not found")
    row = zone_df.iloc[0]
    return get_nearest_shelter(float(row["centroid_lat"]), float(row["centroid_lon"]))

@app.get("/api/storm-track")
def get_storm_track():
    return HARVEY_TRACK

@app.get("/api/model-audit")
def get_model_audit(refresh: bool = False, dataset_id: str = ds.HARVEY_ID):
    p = get_pipeline_instance()
    if p is None:
        raise HTTPException(status_code=503, detail="Pipeline failed to initialize")
    batch_csv, _ = _dataset_csvs(dataset_id)
    if not batch_csv.exists():
        raise HTTPException(status_code=404, detail="No batch data found")
    batch_df = pd.read_csv(batch_csv)
    cache_path = ds.dataset_audit_cache_path(dataset_id)
    return load_or_run_model_audit(p, batch_df, refresh=refresh, cache_path=cache_path)

@app.get("/api/tiles")
def get_tiles(zone_id: int = None, escalation_bucket: str = None, dataset_id: str = ds.HARVEY_ID):
    batch_csv, _ = _dataset_csvs(dataset_id)
    if not batch_csv.exists():
        return []
    df = pd.read_csv(batch_csv)
    if zone_id is not None:
        df = df[df["zone_id"] == zone_id]
    if escalation_bucket is not None:
        df = df[df["escalation_bucket"] == escalation_bucket]
    return df_to_dict(df)

@app.get("/api/tiles/{filename}")
def get_tile(filename: str, dataset_id: str = ds.HARVEY_ID):
    batch_csv, _ = _dataset_csvs(dataset_id)
    if not batch_csv.exists():
        raise HTTPException(status_code=404, detail="Data not found")
    df = pd.read_csv(batch_csv)
    tile_df = df[df["filename"] == filename]
    if tile_df.empty:
        raise HTTPException(status_code=404, detail="Tile not found")
    return df_to_dict(tile_df)[0]

@app.get("/api/images/{filename}")
def get_image(filename: str, dataset_id: str = ds.HARVEY_ID):
    batch_csv, _ = _dataset_csvs(dataset_id)
    if batch_csv.exists():
        df = pd.read_csv(batch_csv)
        row_df = df[df["filename"] == filename]
        if not row_df.empty:
            image_path = PROJECT_ROOT / row_df.iloc[0]["filepath"]
            if image_path.exists():
                return FileResponse(image_path)
    image_path = PROJECT_ROOT / "data" / "raw" / "post_disaster" / filename
    if not image_path.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(image_path)


@app.get("/api/storm-context")
def api_storm_context(lon: float, lat: float):
    cfg = get_default_config()
    return get_storm_context((lon, lat), storm_name=cfg.intelligence.storm_name)


@app.post("/api/tiles/assess")
async def assess_tile(
    filename: Optional[str] = Form(None),
    threshold: float = Form(0.50),
    zone_id: Optional[int] = Form(None),
    file: Optional[UploadFile] = File(None),
    dataset_id: str = Form(ds.HARVEY_ID),
):
    p = get_pipeline_instance()
    if p is None:
        raise HTTPException(status_code=503, detail="Pipeline failed to initialize")

    coords = None
    fname = filename
    zid = zone_id

    if file is not None:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        fname = filename or file.filename
    elif filename is not None:
        batch_csv, _ = _dataset_csvs(dataset_id)
        if not batch_csv.exists():
            raise HTTPException(status_code=404, detail="No batch data found")
        df = pd.read_csv(batch_csv)
        row_df = df[df["filename"] == filename]
        if row_df.empty:
            raise HTTPException(status_code=404, detail="Tile not found in batch")
        row = row_df.iloc[0]
        img_path = PROJECT_ROOT / row["filepath"]
        if not img_path.exists():
            raise HTTPException(status_code=404, detail="Image file missing on disk")
        image = Image.open(img_path).convert("RGB")
        lon, lat = row.get("longitude"), row.get("latitude")
        if pd.notna(lon) and pd.notna(lat):
            coords = (float(lon), float(lat))
        if zid is None and "zone_id" in row and pd.notna(row["zone_id"]):
            zid = int(row["zone_id"])
    else:
        raise HTTPException(status_code=400, detail="Provide either 'filename' or upload a 'file'")

    try:
        result = p.predict(
            image=image, coordinates=coords, filename=fname, zone_id=zid,
            threshold=threshold, include_gradcam=True,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Assessment failed: {e}")

    explainability = result.get("explainability")
    gradcam_overlay = pil_to_data_uri(explainability["overlay"]) if explainability else None
    gradcam_overlays = {
        name: pil_to_data_uri(exp["overlay"])
        for name, exp in (result.get("explainability_by_model") or {}).items()
    }

    # Counterfactual reconstruction panels. Explanation only -- these never influence the
    # probability reported above.
    recon = result.get("reconstruction")
    reconstruction = None
    if recon:
        reconstruction = {
            "original": pil_to_data_uri(recon["original"]),
            "reconstruction": pil_to_data_uri(recon["reconstruction"]),
            "error_heatmap": pil_to_data_uri(recon["error_heatmap"]),
            "error_overlay": pil_to_data_uri(recon["error_overlay"]),
            "mean_error": recon["mean_error"],
            "max_error": recon["max_error"],
            "damage_area_fraction": recon["damage_area_fraction"],
        }

    return {
        "reconstruction": reconstruction,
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
        "gradcam_overlay": gradcam_overlay,
        "gradcam_source_model": explainability["source_model"] if explainability else None,
        "gradcam_overlays": gradcam_overlays,
        "gradcam_stability": result.get("gradcam_stability"),
        "remoteclip_similarity": result.get("remoteclip_similarity"),
        "active_sensing": result.get("active_sensing"),
        "reliability": result.get("reliability"),
        "vlm_explanation": result["vlm_explanation"],
        "model_version": result["model_version"],
        "threshold_used": result["threshold_used"],
        "zone_id": result["zone_id"],
    }


class AuditActionRequest(BaseModel):
    event_type: str
    human_decision: str
    filename: Optional[str] = None
    zone_id: Optional[int] = None
    damage_probability: Optional[float] = None
    threshold: Optional[float] = None
    model_version: Optional[str] = None
    priority: Optional[str] = None
    notes: Optional[str] = None


_VALID_HUMAN_EVENTS = {HUMAN_CONFIRM, HUMAN_FLAG, HUMAN_CLEAR, HUMAN_VERIFY, HUMAN_DISMISS}


@app.post("/api/audit")
def post_audit_event(req: AuditActionRequest):
    if req.event_type not in _VALID_HUMAN_EVENTS:
        raise HTTPException(status_code=400, detail=f"Invalid event_type. Must be one of {sorted(_VALID_HUMAN_EVENTS)}")
    record = log_event(
        event_type=req.event_type, filename=req.filename, tile_id=req.filename, zone_id=req.zone_id,
        damage_probability=req.damage_probability, threshold=req.threshold, model_version=req.model_version,
        priority=req.priority, human_decision=req.human_decision, notes=req.notes,
    )
    return record


@app.get("/api/audit")
def get_audit(event_type: Optional[str] = None):
    df = read_audit_log()
    if df.empty:
        return []
    if event_type and event_type != "All":
        df = df[df["event_type"] == event_type]
    df = df.sort_values("timestamp", ascending=False)
    return df_to_dict(df)


@app.get("/api/audit/csv")
def get_audit_csv():
    df = read_audit_log()
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    return Response(
        content=csv_bytes, media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=audit_log.csv"},
    )


@app.get("/api/model-status")
def get_model_status():
    p = get_pipeline_instance()
    if p is None:
        raise HTTPException(status_code=503, detail="Pipeline failed to initialize")
    cfg = p.config
    members = []
    for name, s in p.model_status.items():
        metrics = s.get("val_metrics", {}) or {}
        members.append({
            "name": name,
            "state": s["state"],
            "detail": s["detail"],
            "val_f1": metrics.get("f1"),
            "val_recall": metrics.get("recall"),
        })
    calibration_enabled = bool(
        p.stacker.enable_calibration and getattr(p.stacker.calibrator, "is_fitted", False)
    )
    return {
        "model_version": p.model_version,
        "members": members,
        "classification_threshold": cfg.inference.classification_threshold,
        "high_priority_threshold": cfg.intelligence.high_priority_threshold,
        "medium_priority_threshold": cfg.intelligence.medium_priority_threshold,
        "stacker_type": f"{type(p.stacker).__name__} ({p.stacker.stacker_type})",
        "calibration_enabled": calibration_enabled,
        "gradcam_models": list(p.explainers.keys()),
        "remoteclip_similarity_available": p.remoteclip_extractor is not None and p.remoteclip_centroids is not None,
    }


@app.get("/api/report")
def get_report(low_bandwidth: bool = False, dataset_id: str = ds.HARVEY_ID):
    batch_csv, zones_csv = _dataset_csvs(dataset_id)
    if not batch_csv.exists():
        raise HTTPException(status_code=404, detail="No batch data found")
    batch_df = pd.read_csv(batch_csv)
    zones_df = pd.read_csv(zones_csv) if zones_csv.exists() else pd.DataFrame()

    if low_bandwidth:
        digests = generate_sms_digest(zones_df) if not zones_df.empty else []
        return {"low_bandwidth": True, "digests": digests}

    report_data = _build_report_data(batch_df, zones_df)
    report_text = generate_situation_report(report_data)

    # Narrative is strictly additive: any failure leaves the deterministic report intact and
    # surfaces a reason for the UI to show an "unavailable" state.
    narrative, narrative_reason = None, None
    if llm_is_configured():
        result = generate_overall_narrative(report_data)
        narrative, narrative_reason = result.text, result.reason
    else:
        narrative_reason = f"No {API_KEY_ENV} configured in this environment."

    return {
        "low_bandwidth": False,
        "report_text": report_text,
        "narrative": narrative,
        "narrative_unavailable_reason": None if narrative else narrative_reason,
        "report_data": report_data,
        "llm_configured": llm_is_configured(),
        "llm_model": os.environ.get(MODEL_ENV) or DEFAULT_MODEL,
    }


@app.get("/api/report/pdf")
def get_report_pdf(dataset_id: str = ds.HARVEY_ID):
    batch_csv, zones_csv = _dataset_csvs(dataset_id)
    if not batch_csv.exists():
        raise HTTPException(status_code=404, detail="No batch data found")
    batch_df = pd.read_csv(batch_csv)
    zones_df = pd.read_csv(zones_csv) if zones_csv.exists() else pd.DataFrame()
    report_text = generate_situation_report(_build_report_data(batch_df, zones_df))
    try:
        pdf_bytes = report_to_pdf_bytes(report_text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF export failed: {e}")
    return Response(
        content=pdf_bytes, media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=situation_report.pdf"},
    )


@app.get("/api/report/csv")
def get_report_csv(dataset_id: str = ds.HARVEY_ID):
    batch_csv, _ = _dataset_csvs(dataset_id)
    if not batch_csv.exists():
        raise HTTPException(status_code=404, detail="No batch data found")
    return Response(
        content=batch_csv.read_bytes(), media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=damage_assessment_export.csv"},
    )


# ---------------------------------------------------------------------------
# Per-zone PDF export (Screen 2) and batch upload -> zip export (Screen: Batch)
# ---------------------------------------------------------------------------

MAX_ARTIFACT_TILES_PER_ZONE = 4


def _zone_row_and_tiles(zone_id: int, dataset_id: str = ds.HARVEY_ID):
    """Loads one zone's aggregate row plus its tile rows from the precomputed corpus."""
    batch_csv, zones_csv = _dataset_csvs(dataset_id)
    if not zones_csv.exists():
        raise HTTPException(status_code=404, detail="Zone data not found")
    zones_df = _zones_with_survivor_priority(dataset_id)
    match = zones_df[zones_df["zone_id"] == zone_id]
    if match.empty:
        raise HTTPException(status_code=404, detail="Zone not found")
    zone = {k: (None if (isinstance(v, float) and math.isnan(v)) else v) for k, v in match.iloc[0].items()}

    tiles = pd.DataFrame()
    if batch_csv.exists():
        batch_df = pd.read_csv(batch_csv)
        tiles = batch_df[batch_df["zone_id"] == zone_id]
    return zone, tiles


def _zone_tile_artifacts(pipeline, tiles: pd.DataFrame, limit: int = MAX_ARTIFACT_TILES_PER_ZONE):
    """
    Runs Grad-CAM + reconstruction diff on the highest-probability tiles of a zone so the
    PDF can show both explanations side by side. Any per-tile failure is skipped, never fatal.
    """
    artifacts = []
    if pipeline is None or tiles.empty:
        return artifacts
    top = tiles.sort_values("damage_probability", ascending=False).head(limit)
    for _, row in top.iterrows():
        img_path = PROJECT_ROOT / row["filepath"]
        if not img_path.exists():
            continue
        try:
            image = Image.open(img_path).convert("RGB")
            res = pipeline.predict(
                image=image, filename=row["filename"], threshold=0.5,
                include_gradcam=True, include_reconstruction=True,
            )
            recon = res.get("reconstruction")
            artifacts.append(ZoneTileArtifacts(
                filename=str(row["filename"]),
                original=image,
                gradcam=(res.get("explainability") or {}).get("overlay"),
                reconstruction_diff=recon["error_overlay"] if recon else None,
                damage_probability=float(row["damage_probability"]),
                escalation_bucket=str(row.get("escalation_bucket", "")),
            ))
        except Exception as e:
            print(f"Zone PDF artifact skipped for {row['filename']}: {e}")
    return artifacts


@app.get("/api/zones/{zone_id}/report.pdf")
def get_zone_report_pdf(zone_id: int, include_imagery: bool = True, dataset_id: str = ds.HARVEY_ID):
    """Standalone per-zone PDF. Same builder the batch zip uses."""
    zone, tiles = _zone_row_and_tiles(zone_id, dataset_id)

    narrative, reason = None, None
    if llm_is_configured():
        stats = {k: zone.get(k) for k in (
            "zone_id", "tile_count", "damage_count", "avg_damage_probability", "avg_confidence",
            "escalation_auto_confirm", "escalation_needs_review", "escalation_clear",
            "centroid_lat", "centroid_lon",
        ) if zone.get(k) is not None}
        result = generate_zone_narrative(stats)
        narrative, reason = result.text, result.reason
    else:
        reason = f"No {API_KEY_ENV} configured in this environment."

    artifacts = _zone_tile_artifacts(get_pipeline_instance(), tiles) if include_imagery else []

    try:
        pdf_bytes = build_zone_pdf(
            zone=zone, tiles_df=tiles, tile_artifacts=artifacts,
            narrative=narrative, narrative_unavailable_reason=reason,
            incident_name=os.environ.get("INCIDENT_NAME") or None,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Zone PDF generation failed: {e}")

    return Response(
        content=pdf_bytes, media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename=zone_{zone_id}_report.pdf"},
    )


@app.get("/api/llm-status")
def get_llm_status():
    """Whether narrative generation is wired up, for the UI to render an honest state."""
    return {
        "configured": llm_is_configured(),
        "provider": "google-gemini",
        "api_key_env": API_KEY_ENV,
        "model_env": MODEL_ENV,
        "model": os.environ.get(MODEL_ENV) or DEFAULT_MODEL,
    }


@app.post("/api/batch/assess")
async def batch_assess(
    files: List[UploadFile] = File(...),
    threshold: float = Form(0.50),
    incident_name: Optional[str] = Form(None),
    dataset_name: Optional[str] = Form(None),
    save_as_dataset: bool = Form(True),
):
    """
    Accepts multiple images and/or zip archives from ANY dataset, runs the full pipeline
    over all of them, clusters into zones, and returns a single zip export. When
    save_as_dataset is true (the default), the results are also persisted under
    outputs/datasets/<id>/ and registered so the rest of the site (Dashboard, Zones, Tile
    Analysis, Review Queue) can browse this batch exactly like the built-in Harvey corpus.
    """
    p = get_pipeline_instance()
    if p is None:
        raise HTTPException(status_code=503, detail="Pipeline failed to initialize")
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")

    with tempfile.TemporaryDirectory(prefix="batch_assess_") as tmp:
        tmp_path = Path(tmp)
        inbox = tmp_path / "inbox"
        inbox.mkdir()

        saved = 0
        for uploaded in files:
            name = Path(uploaded.filename or "upload").name
            if not name:
                continue
            target = inbox / name
            n = 1
            while target.exists():
                target = inbox / f"{target.stem}_{n}{target.suffix}"
                n += 1
            target.write_bytes(await uploaded.read())
            saved += 1

        if saved == 0:
            raise HTTPException(status_code=400, detail="No usable files uploaded")

        # Expand any uploaded zips in place so a mixed upload (loose images + archives) works.
        for archive in list(inbox.glob("*.zip")):
            try:
                extract_zip_images(archive, inbox / f"_unzipped_{archive.stem}")
            except Exception as e:
                print(f"Could not read uploaded archive {archive.name}: {e}")
            archive.unlink(missing_ok=True)

        try:
            result = build_batch_export(
                pipeline=p, source=inbox, workdir=tmp_path / "work",
                threshold=threshold, incident_name=incident_name,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Batch assessment failed: {e}")

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        extra_headers = {}
        if save_as_dataset:
            # Persist a browsable copy of this batch before the temp workspace below is
            # deleted, so /api/zones, /api/tiles, /api/images etc. can serve it by dataset_id.
            label = dataset_name or incident_name or f"Batch {stamp}"
            dataset_id = ds.new_dataset_id(dataset_name or incident_name)
            images_dir = ds.dataset_dir(dataset_id) / "images"
            images_dir.mkdir(parents=True, exist_ok=True)

            tiles_df = result.tiles_df.copy()
            persisted_paths = []
            for _, row in tiles_df.iterrows():
                src = Path(row["filepath"])
                rel_path = row["filepath"]
                try:
                    if src.exists():
                        dest = images_dir / row["filename"]
                        shutil.copy2(src, dest)
                        rel_path = str((Path("outputs") / "datasets" / dataset_id / "images" / row["filename"]))
                except Exception as e:
                    print(f"Could not persist image '{row['filename']}' for dataset '{dataset_id}': {e}")
                persisted_paths.append(rel_path)
            tiles_df["filepath"] = persisted_paths

            batch_csv_rel = f"outputs/datasets/{dataset_id}/tiles.csv"
            zones_csv_rel = f"outputs/datasets/{dataset_id}/zones.csv"
            tiles_df.to_csv(PROJECT_ROOT / batch_csv_rel, index=False)
            result.zones_df.to_csv(PROJECT_ROOT / zones_csv_rel, index=False)
            ds.register_dataset(dataset_id, label, batch_csv_rel, zones_csv_rel)

            extra_headers = {
                "X-Dataset-Id": dataset_id,
                "X-Dataset-Name": quote(label),
            }

        return Response(
            content=result.zip_bytes,
            media_type="application/zip",
            headers={
                "Content-Disposition": f"attachment; filename=damage_assessment_batch_{stamp}.zip",
                "X-Manifest-Summary": json.dumps(result.manifest["totals"]),
                "Access-Control-Expose-Headers": (
                    "X-Manifest-Summary, Content-Disposition, X-Dataset-Id, X-Dataset-Name"
                ),
                **extra_headers,
            },
        )
