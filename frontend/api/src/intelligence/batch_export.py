"""
src/intelligence/batch_export.py - Batch assessment over an arbitrary image set, packaged
as a single downloadable zip.

Dataset-agnostic by construction: input is any folder or zip of images from any source.
Tiles that carry coordinates are clustered into zones; tiles that do not are assessed
identically and collected under an "ungeolocated" group instead of being dropped.

Zip layout:
    manifest.json                      index of everything in the archive
    summary/zone_summary.csv           per-zone aggregates
    summary/tile_assessments.csv       per-tile results
    summary/situation_report.md|.pdf   overall report
    zones/zone_<id>/report.pdf         per-zone PDF (build_zone_pdf, shared with Screen 2)
    zones/zone_<id>/tiles/<name>_{original,gradcam,reconstruction}.png
    zones/ungeolocated/...             tiles with no usable coordinates
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union
import io
import json
import logging
import zipfile

import numpy as np
import pandas as pd
from PIL import Image

from src.inference.ingest import geographic_footprint, ingest_source
from src.intelligence.llm_narrative import generate_overall_narrative, generate_zone_narrative, is_configured
from src.intelligence.report_export import report_to_pdf_bytes
from src.intelligence.situation_report import generate_situation_report
from src.intelligence.zone_report import ZoneTileArtifacts, build_zone_pdf
from src.intelligence.zones import build_zones

logger = logging.getLogger(__name__)

UNGEOLOCATED_GROUP = "ungeolocated"
MAX_ARTIFACT_TILES_PER_ZONE = 6


@dataclass
class BatchExportResult:
    """Everything the caller needs to serve the archive and summarize the run."""
    zip_bytes: bytes
    manifest: Dict[str, Any]
    tiles_df: pd.DataFrame
    zones_df: pd.DataFrame


def _safe_name(name: str) -> str:
    """Filesystem-safe stem for zip entries built from arbitrary uploaded filenames."""
    stem = Path(str(name)).stem
    cleaned = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in stem)
    return cleaned[:80] or "tile"


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _zone_stats_for_narrative(zone: Dict[str, Any]) -> Dict[str, Any]:
    keys = [
        "zone_id", "tile_count", "damage_count", "avg_damage_probability",
        "avg_confidence", "escalation_auto_confirm", "escalation_needs_review",
        "escalation_clear", "centroid_lat", "centroid_lon",
    ]
    return {k: zone[k] for k in keys if k in zone and zone[k] is not None}


def assess_image_set(
    pipeline,
    source: Union[str, Path],
    workdir: Union[str, Path],
    threshold: Optional[float] = None,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> pd.DataFrame:
    """
    Ingests any folder/zip of images and runs the full pipeline (ensemble + stacker +
    reconstruction diff) over each one. Returns the per-tile assessment DataFrame.
    """
    df = ingest_source(source, workdir=workdir)
    if df.empty:
        return df

    total = len(df)
    rows: List[Dict[str, Any]] = []
    for i, row in enumerate(df.itertuples(index=False), start=1):
        if progress:
            progress(i, total, row.filename)
        try:
            coords = None
            if pd.notna(row.longitude) and pd.notna(row.latitude):
                coords = (float(row.longitude), float(row.latitude))
            res = pipeline.predict(
                image=row.filepath, coordinates=coords, filename=row.filename,
                threshold=threshold, include_gradcam=True, include_reconstruction=True,
            )
        except Exception as e:
            # One unreadable or pathological image must not abort a whole batch.
            logger.warning(f"Assessment failed for '{row.filename}': {e}")
            continue

        recon = res.get("reconstruction")
        rows.append({
            "filename": res["filename"],
            "filepath": row.filepath,
            "prediction": res["prediction"],
            "damage_probability": res["damage_probability"],
            "confidence": res["confidence"],
            "priority": res["priority"],
            "priority_score": res["priority_score"],
            "survivor_priority_score": res["survivor_priority_score"],
            "escalation_bucket": res["escalation_bucket"],
            "requires_human_review": res["requires_human_review"],
            "disagreement_level": res["disagreement"]["agreement_level"],
            "disagreement_std": res["disagreement"]["disagreement_std"],
            "reliability_score": res["reliability"]["reliability_score"],
            "reliability_label": res["reliability"]["reliability_label"],
            "reconstruction_mean_error": recon["mean_error"] if recon else np.nan,
            "reconstruction_damage_area": recon["damage_area_fraction"] if recon else np.nan,
            "has_coordinates": res["coordinates"] is not None,
            "longitude": res["coordinates"][0] if res["coordinates"] else np.nan,
            "latitude": res["coordinates"][1] if res["coordinates"] else np.nan,
            "_gradcam": (res.get("explainability") or {}).get("overlay"),
            "_reconstruction_overlay": recon["error_overlay"] if recon else None,
        })

    return pd.DataFrame(rows)


def build_batch_export(
    pipeline,
    source: Union[str, Path],
    workdir: Union[str, Path],
    threshold: Optional[float] = None,
    incident_name: Optional[str] = None,
    include_narratives: bool = True,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> BatchExportResult:
    """
    Full batch flow: ingest -> assess -> cluster into zones -> per-zone PDFs -> zip.
    Raises ValueError only when the input contains no readable images at all.
    """
    tiles_df = assess_image_set(pipeline, source, workdir, threshold=threshold, progress=progress)
    if tiles_df.empty:
        raise ValueError("No readable images were found in the provided input.")

    # Reuse the existing DBSCAN zone logic rather than reimplementing clustering.
    tiles_with_zone, zones_df = build_zones(tiles_df)
    tiles_with_zone = tiles_with_zone.rename(columns={"cluster_id": "zone_id"})

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    n_ungeolocated = int((~tiles_with_zone["has_coordinates"]).sum()) if "has_coordinates" in tiles_with_zone else 0

    report_data = {
        "total_images_assessed": len(tiles_with_zone),
        "predicted_damage_count": int((tiles_with_zone["prediction"] == "damage").sum()),
        "predicted_safe_count": int((tiles_with_zone["prediction"] == "no_damage").sum()),
        "high_priority_count": int((tiles_with_zone["priority"] == "HIGH").sum()),
        "medium_priority_count": int((tiles_with_zone["priority"] == "MEDIUM").sum()),
        "low_priority_count": int((tiles_with_zone["priority"] == "LOW").sum()),
        "num_spatial_clusters": int(zones_df["zone_id"].nunique()) if not zones_df.empty else 0,
        "clustered_damage_tiles": int((tiles_with_zone["zone_id"] != -1).sum()),
        "avg_survivor_priority": float(tiles_with_zone["survivor_priority_score"].mean()),
        "ungeolocated_count": n_ungeolocated,
        "geographic_footprint": geographic_footprint(tiles_with_zone),
        "incident_name": incident_name,
        "storm_name": None,
    }

    overall_narrative, narrative_reason = None, None
    if include_narratives and is_configured():
        result = generate_overall_narrative(report_data)
        overall_narrative, narrative_reason = result.text, result.reason
    elif include_narratives:
        narrative_reason = "No SITUATION_REPORT_API_KEY configured in this environment."

    report_md = generate_situation_report(report_data)
    if overall_narrative:
        report_md = f"{report_md}\n\n---\n\n## Executive Narrative\n\n{overall_narrative}\n"

    manifest: Dict[str, Any] = {
        "generated_at": generated_at,
        "incident_name": incident_name,
        "model_version": getattr(pipeline, "model_version", None),
        "totals": {k: report_data[k] for k in (
            "total_images_assessed", "predicted_damage_count", "predicted_safe_count",
            "num_spatial_clusters", "clustered_damage_tiles", "ungeolocated_count",
        )},
        "narrative_available": bool(overall_narrative),
        "narrative_unavailable_reason": None if overall_narrative else narrative_reason,
        "contents": {"summary": [], "zones": []},
    }

    export_cols = [c for c in tiles_with_zone.columns if not c.startswith("_")]
    buf = io.BytesIO()

    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # --- summary ---
        zf.writestr("summary/tile_assessments.csv", tiles_with_zone[export_cols].to_csv(index=False))
        zf.writestr("summary/zone_summary.csv", zones_df.to_csv(index=False))
        zf.writestr("summary/situation_report.md", report_md)
        manifest["contents"]["summary"] = [
            "summary/tile_assessments.csv", "summary/zone_summary.csv", "summary/situation_report.md",
        ]
        try:
            zf.writestr("summary/situation_report.pdf", report_to_pdf_bytes(report_md))
            manifest["contents"]["summary"].append("summary/situation_report.pdf")
        except Exception as e:
            logger.warning(f"Overall situation-report PDF skipped: {e}")

        # --- per-zone ---
        groups: List[tuple] = [(int(z["zone_id"]), z) for _, z in zones_df.iterrows()] if not zones_df.empty else []

        for zone_id, zone_row in groups:
            zone = {k: (None if pd.isna(v) else v) for k, v in zone_row.items()}
            zone_tiles = tiles_with_zone[tiles_with_zone["zone_id"] == zone_id]
            folder = f"zones/zone_{zone_id}"
            entry: Dict[str, Any] = {"zone_id": zone_id, "tile_count": int(len(zone_tiles)), "files": []}

            narrative, reason = None, None
            if include_narratives and is_configured():
                r = generate_zone_narrative(_zone_stats_for_narrative(zone))
                narrative, reason = r.text, r.reason
            elif include_narratives:
                reason = "No SITUATION_REPORT_API_KEY configured in this environment."

            artifacts: List[ZoneTileArtifacts] = []
            top = zone_tiles.sort_values("damage_probability", ascending=False).head(MAX_ARTIFACT_TILES_PER_ZONE)
            for _, t in zone_tiles.iterrows():
                stem = _safe_name(t["filename"])
                try:
                    original = Image.open(t["filepath"]).convert("RGB")
                    zf.writestr(f"{folder}/tiles/{stem}_original.png", _png_bytes(original))
                    entry["files"].append(f"{folder}/tiles/{stem}_original.png")
                except Exception as e:
                    logger.info(f"Original image skipped for '{t['filename']}': {e}")
                    original = None
                if t.get("_gradcam") is not None:
                    zf.writestr(f"{folder}/tiles/{stem}_gradcam.png", _png_bytes(t["_gradcam"]))
                    entry["files"].append(f"{folder}/tiles/{stem}_gradcam.png")
                if t.get("_reconstruction_overlay") is not None:
                    zf.writestr(f"{folder}/tiles/{stem}_reconstruction.png", _png_bytes(t["_reconstruction_overlay"]))
                    entry["files"].append(f"{folder}/tiles/{stem}_reconstruction.png")

                if t["filename"] in set(top["filename"]):
                    artifacts.append(ZoneTileArtifacts(
                        filename=str(t["filename"]),
                        original=original,
                        gradcam=t.get("_gradcam"),
                        reconstruction_diff=t.get("_reconstruction_overlay"),
                        damage_probability=float(t["damage_probability"]),
                        escalation_bucket=str(t["escalation_bucket"]),
                    ))

            try:
                pdf_bytes = build_zone_pdf(
                    zone=zone, tiles_df=zone_tiles, tile_artifacts=artifacts,
                    narrative=narrative, narrative_unavailable_reason=reason,
                    incident_name=incident_name,
                )
                zf.writestr(f"{folder}/report.pdf", pdf_bytes)
                entry["files"].append(f"{folder}/report.pdf")
                entry["report"] = f"{folder}/report.pdf"
            except Exception as e:
                logger.warning(f"Zone {zone_id} PDF skipped: {e}")
                entry["report"] = None

            entry["narrative_available"] = bool(narrative)
            zf.writestr(f"{folder}/zone_summary.json", json.dumps(zone, indent=2, default=str))
            entry["files"].append(f"{folder}/zone_summary.json")
            manifest["contents"]["zones"].append(entry)

        # --- tiles that could not be clustered (no coordinates, or isolated) ---
        unzoned = tiles_with_zone[tiles_with_zone["zone_id"] == -1]
        if not unzoned.empty:
            folder = f"zones/{UNGEOLOCATED_GROUP}"
            entry = {
                "zone_id": None,
                "group": UNGEOLOCATED_GROUP,
                "tile_count": int(len(unzoned)),
                "note": "Assessed for damage; excluded from spatial clustering "
                        "(no usable coordinates, or not part of a dense cluster).",
                "files": [f"{folder}/tile_assessments.csv"],
            }
            zf.writestr(f"{folder}/tile_assessments.csv", unzoned[export_cols].to_csv(index=False))
            for _, t in unzoned.iterrows():
                stem = _safe_name(t["filename"])
                try:
                    zf.writestr(f"{folder}/tiles/{stem}_original.png", _png_bytes(Image.open(t["filepath"]).convert("RGB")))
                    entry["files"].append(f"{folder}/tiles/{stem}_original.png")
                except Exception as e:
                    logger.info(f"Original image skipped for '{t['filename']}': {e}")
                if t.get("_gradcam") is not None:
                    zf.writestr(f"{folder}/tiles/{stem}_gradcam.png", _png_bytes(t["_gradcam"]))
                    entry["files"].append(f"{folder}/tiles/{stem}_gradcam.png")
                if t.get("_reconstruction_overlay") is not None:
                    zf.writestr(f"{folder}/tiles/{stem}_reconstruction.png", _png_bytes(t["_reconstruction_overlay"]))
                    entry["files"].append(f"{folder}/tiles/{stem}_reconstruction.png")
            manifest["contents"]["zones"].append(entry)

        zf.writestr("manifest.json", json.dumps(manifest, indent=2, default=str))

    return BatchExportResult(
        zip_bytes=buf.getvalue(),
        manifest=manifest,
        tiles_df=tiles_with_zone[export_cols],
        zones_df=zones_df,
    )
