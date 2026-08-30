"""
scripts/export_static_frontend_data.py

One-time export: turns the precomputed Harvey batch (outputs/predictions/*.csv), the
precomputed model audit (outputs/reports/model_audit.json), the HURDAT2 storm track
(data/harvey_hurdat2_track.csv), and the checkpoint metadata (experiments/results/*.json)
into static JSON the Next.js frontend can bundle at build time -- no live backend, no
PyTorch, needed to serve the Vercel deploy.

Only the situation-report LLM narrative stays a live call (frontend/src/app/api/situation-report).
Everything else here is a frozen snapshot of what the real 5-model pipeline already computed
offline for the demo dataset.

Stdlib-only by design (no pandas/requests) so it runs in a bare interpreter.
"""
from __future__ import annotations

import csv
import json
import math
import shutil
import urllib.request
import urllib.error
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND = PROJECT_ROOT / "frontend"
DATA_OUT = FRONTEND / "src" / "data"
TILES_OUT = FRONTEND / "public" / "tiles"

BATCH_CSV = PROJECT_ROOT / "outputs" / "predictions" / "batch_assessment.csv"
ZONES_CSV = PROJECT_ROOT / "outputs" / "predictions" / "zones.csv"
MODEL_AUDIT_JSON = PROJECT_ROOT / "outputs" / "reports" / "model_audit.json"
AUDIT_LOG = PROJECT_ROOT / "outputs" / "reports" / "audit_log.jsonl"
TRACK_CSV = PROJECT_ROOT / "data" / "harvey_hurdat2_track.csv"

STORM_NAME = "Harvey"


def _num(v: str):
    if v is None or v == "":
        return None
    try:
        if "." in v or "e" in v.lower():
            return float(v)
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def _bool(v: str):
    return str(v).strip().lower() in ("true", "1", "yes")


BOOL_FIELDS = {"requires_human_review", "is_hotspot"}
INT_FIELDS = {"zone_id", "coordinate_group", "label"}
FLOAT_FIELDS = {
    "damage_probability", "confidence", "priority_score", "disagreement_std",
    "survivor_priority_score", "remoteclip_margin", "reliability_score",
    "longitude", "latitude", "distance_to_storm_km",
    "model_convnext", "model_resnet_rso", "model_efficientnet",
}


def load_tiles() -> list[dict]:
    rows = []
    with open(BATCH_CSV, newline="") as f:
        for row in csv.DictReader(f):
            r: dict[str, Any] = dict(row)
            for k in BOOL_FIELDS:
                if k in r:
                    r[k] = _bool(r[k])
            for k in INT_FIELDS:
                if k in r and r[k] not in (None, ""):
                    try:
                        r[k] = int(float(r[k]))
                    except ValueError:
                        pass
                elif k in r:
                    r[k] = None
            for k in FLOAT_FIELDS:
                if k in r and r[k] not in (None, ""):
                    try:
                        r[k] = float(r[k])
                    except ValueError:
                        pass
                elif k in r:
                    r[k] = None
            rows.append(r)
    return rows


def load_zones() -> list[dict]:
    rows = []
    with open(ZONES_CSV, newline="") as f:
        for row in csv.DictReader(f):
            r: dict[str, Any] = {}
            for k, v in row.items():
                if k == "zone_id":
                    r[k] = int(float(v))
                elif k in ("tile_count", "damage_count", "escalation_auto_confirm",
                           "escalation_needs_review", "escalation_clear"):
                    r[k] = int(float(v))
                else:
                    r[k] = float(v)
            rows.append(r)
    return rows


def enrich_zones_with_survivor_priority(zones: list[dict], tiles: list[dict]) -> list[dict]:
    by_zone: dict[int, list[dict]] = {}
    for t in tiles:
        zid = t.get("zone_id")
        if zid is None:
            continue
        by_zone.setdefault(zid, []).append(t)
    for z in zones:
        members = by_zone.get(z["zone_id"], [])
        sp = [m["survivor_priority_score"] for m in members if m.get("survivor_priority_score") is not None]
        rs = [m["reliability_score"] for m in members if m.get("reliability_score") is not None]
        z["avg_survivor_priority"] = round(sum(sp) / len(sp), 4) if sp else None
        z["avg_reliability_score"] = round(sum(rs) / len(rs), 4) if rs else None
    return zones


def dashboard_metrics(tiles: list[dict]) -> dict:
    n = len(tiles)
    n_flagged = sum(1 for t in tiles if t.get("prediction") == "damage")
    n_review = sum(1 for t in tiles if t.get("escalation_bucket") == "needs_review")
    avg_conf = sum(t["confidence"] for t in tiles) / n if n else 0.0
    sp_vals = [t["survivor_priority_score"] for t in tiles if t.get("survivor_priority_score") is not None]
    avg_sp = sum(sp_vals) / len(sp_vals) if sp_vals else 0.0
    return {
        "n_scanned": n, "n_flagged": n_flagged, "n_review": n_review,
        "avg_conf": avg_conf, "avg_survivor_priority": avg_sp,
    }


# --- Storm track (mirrors src/intelligence/storm_context.py, stdlib only) -----------------

def _category_from_wind_kt(wind_kt: int, status: str) -> int:
    if status != "HU":
        return 0
    mph = wind_kt * 1.15078
    if mph >= 157:
        return 5
    if mph >= 130:
        return 4
    if mph >= 111:
        return 3
    if mph >= 96:
        return 2
    return 1


def load_storm_track() -> list[dict]:
    track = []
    with open(TRACK_CSV, newline="") as f:
        for row in csv.DictReader(f):
            wind_kt = int(row["wind_kt"])
            cat = _category_from_wind_kt(wind_kt, row["status"])
            dt = f"{row['date'][:4]}-{row['date'][4:6]}-{row['date'][6:]} {row['time'][:2]}:{row['time'][2:]}"
            track.append({
                "datetime": dt, "lat": float(row["lat"]), "lon": float(row["lon"]),
                "wind_mph": round(wind_kt * 1.15078), "wind_kt": wind_kt,
                "pressure_mb": int(row["pressure_mb"]), "cat": cat, "status": row["status"],
                "wind_radii_nm": {
                    "r34": {k: int(row[f"r34_{k}_nm"]) for k in ("ne", "se", "sw", "nw")},
                    "r50": {k: int(row[f"r50_{k}_nm"]) for k in ("ne", "se", "sw", "nw")},
                    "r64": {k: int(row[f"r64_{k}_nm"]) for k in ("ne", "se", "sw", "nw")},
                },
            })
    return track


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def storm_context_for(lon: float, lat: float, track: list[dict]) -> dict:
    if lon is None or lat is None:
        return {
            "storm_name": STORM_NAME, "has_coordinates": False,
            "distance_to_track_km": None, "nearest_waypoint": None,
            "contextual_wind_risk": "UNKNOWN",
        }
    nearest, min_dist = None, float("inf")
    for pt in track:
        d = haversine_km(lat, lon, pt["lat"], pt["lon"])
        if d < min_dist:
            min_dist, nearest = d, pt
    if min_dist <= 30.0:
        risk = "HIGH_PROXIMITY_IMPACT_ZONE"
    elif min_dist <= 80.0:
        risk = "MODERATE_PROXIMITY_ZONE"
    else:
        risk = "OUTER_RAIN_BAND_ZONE"
    return {
        "storm_name": STORM_NAME, "has_coordinates": True,
        "coordinates": {"longitude": lon, "latitude": lat},
        "distance_to_track_km": round(min_dist, 2), "nearest_waypoint": nearest,
        "contextual_wind_risk": risk,
        "disclaimer": "Storm proximity provides meteorological context; damage assessment relies on visual imagery evidence.",
    }


# --- Shelters (best-effort live Overpass lookup, baked into the static export) ------------

_OVERPASS_MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
_SHELTER_TAGS = [
    ("amenity", "shelter"), ("emergency", "assembly_point"),
    ("social_facility", "shelter"), ("amenity", "social_facility"),
]


def _bearing_compass(lat1, lon1, lat2, lon2) -> str:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(phi2)
    y = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dl)
    deg = (math.degrees(math.atan2(x, y)) + 360) % 360
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return dirs[round(deg / 45) % 8]


def nearest_shelter(lat: float, lon: float, radius_m: int = 30000) -> dict:
    clauses = "\n".join(f'  node["{k}"="{v}"](around:{radius_m},{lat},{lon});' for k, v in _SHELTER_TAGS)
    query = f"[out:json][timeout:6];\n(\n{clauses}\n);\nout center 15;"
    elements: list[dict] = []
    last_error = None
    for url in _OVERPASS_MIRRORS:
        try:
            req = urllib.request.Request(url, data=f"data={urllib.parse.quote(query)}".encode(), method="POST")
            with urllib.request.urlopen(req, timeout=8) as resp:
                payload = json.loads(resp.read().decode())
                elements = payload.get("elements", [])
            break
        except Exception as e:  # noqa: BLE001
            last_error = str(e)
            continue
    if not elements:
        return {"has_data": False, "reason": last_error or "No shelter data found nearby via OSM Overpass."}

    candidates = []
    for el in elements:
        elat, elon = el.get("lat"), el.get("lon")
        if elat is None or elon is None:
            continue
        d = haversine_km(lat, lon, elat, elon)
        candidates.append({
            "name": (el.get("tags") or {}).get("name", "Unnamed shelter"),
            "lat": elat, "lon": elon, "distance_km": round(d, 2),
            "bearing": _bearing_compass(lat, lon, elat, elon),
            "tags": el.get("tags") or {},
        })
    if not candidates:
        return {"has_data": False, "reason": "No shelter data found nearby via OSM Overpass."}
    candidates.sort(key=lambda c: c["distance_km"])
    return {
        "has_data": True, "nearest": candidates[0], "alternatives": candidates[1:4],
        "source": "OpenStreetMap (Overpass API)",
    }


import urllib.parse  # noqa: E402  (used above)


def main():
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    TILES_OUT.mkdir(parents=True, exist_ok=True)

    tiles = load_tiles()
    zones = load_zones()
    zones = enrich_zones_with_survivor_priority(zones, tiles)
    metrics = dashboard_metrics(tiles)
    track = load_storm_track()

    for t in tiles:
        t["storm_context"] = storm_context_for(t.get("longitude"), t.get("latitude"), track)

    print("Looking up nearest shelters per zone (best-effort, network) ...")
    for z in zones:
        try:
            z["shelter"] = nearest_shelter(z["centroid_lat"], z["centroid_lon"])
        except Exception as e:  # noqa: BLE001
            z["shelter"] = {"has_data": False, "reason": f"Shelter lookup failed: {e}"}
        z["storm_context"] = storm_context_for(z["centroid_lon"], z["centroid_lat"], track)
        print(f"  zone {z['zone_id']}: shelter has_data={z['shelter']['has_data']}")

    datasets = [{
        "id": "harvey", "name": "Hurricane Harvey (default)", "source": "built-in",
        "created_at": "2017-08-25T00:00:00+00:00",
        "tile_count": len(tiles), "zone_count": len(zones), "available": True,
    }]

    model_status = {
        "model_version": "ensemble-v1[convnext,efficientnet,resnet_rso]",
        "members": [
            {"name": "convnext", "state": "fine_tuned", "detail": "Loaded convnext_best.pt", "val_f1": 0.996901072705602, "val_recall": 0.9957142857142857},
            {"name": "resnet_rso", "state": "fine_tuned", "detail": "Loaded resnet_rso_best.pt", "val_f1": 0.9720511605873994, "val_recall": 0.9771428571428571},
            {"name": "efficientnet", "state": "fine_tuned", "detail": "Loaded efficientnet_best.pt", "val_f1": 0.9949940405244339, "val_recall": 0.9938095238095238},
            {"name": "remoteclip", "state": "head_missing", "detail": "Domain weights loaded but no fitted sklearn head; run scripts/fit_remoteclip_head.py", "val_f1": None, "val_recall": None},
            {"name": "vlm", "state": "disabled_env", "detail": "Moondream2 download disabled in this environment (set ENABLE_MOONDREAM=1)", "val_f1": None, "val_recall": None},
            {"name": "baseline_cnn", "state": "disabled", "detail": "Disabled in EnsembleConfig", "val_f1": None, "val_recall": None},
        ],
        "classification_threshold": 0.50, "high_priority_threshold": 0.70, "medium_priority_threshold": 0.40,
        "stacker_type": "EnsembleStacker (weighted_average)", "calibration_enabled": False,
        "gradcam_models": ["convnext", "resnet_rso", "efficientnet"],
        "remoteclip_similarity_available": True,
    }

    model_audit = json.loads(MODEL_AUDIT_JSON.read_text())

    lat_vals = [t["latitude"] for t in tiles if t.get("latitude") is not None]
    lon_vals = [t["longitude"] for t in tiles if t.get("longitude") is not None]
    footprint = (
        f"{min(lat_vals):.3f}–{max(lat_vals):.3f} lat, {min(lon_vals):.3f}–{max(lon_vals):.3f} lon "
        f"({len(lat_vals):,} geolocated tiles)"
    ) if lat_vals and lon_vals else None

    damage_count = sum(1 for t in tiles if t.get("prediction") == "damage")
    safe_count = sum(1 for t in tiles if t.get("prediction") == "no_damage")
    report_data = {
        "total_images_assessed": len(tiles),
        "predicted_damage_count": damage_count,
        "predicted_safe_count": safe_count,
        "high_priority_count": sum(1 for t in tiles if t.get("priority") == "HIGH"),
        "medium_priority_count": sum(1 for t in tiles if t.get("priority") == "MEDIUM"),
        "low_priority_count": sum(1 for t in tiles if t.get("priority") == "LOW"),
        "num_spatial_clusters": len(zones),
        "clustered_damage_tiles": sum(1 for t in tiles if t.get("zone_id") not in (None, -1)),
        "avg_survivor_priority": metrics["avg_survivor_priority"],
        "geographic_footprint": footprint,
        "ungeolocated_count": sum(1 for t in tiles if t.get("latitude") is None),
        "incident_name": None,
        "storm_name": STORM_NAME,
    }

    # Ship a clean slate: outputs/reports/audit_log.jsonl is thousands of dev-testing
    # events from local iteration, not meaningful demo data. The static demo starts empty
    # and builds up its own (browser-local) audit trail as a judge clicks through it.
    audit_seed: list = []

    (DATA_OUT / "tiles.json").write_text(json.dumps(tiles, indent=2))
    (DATA_OUT / "zones.json").write_text(json.dumps(zones, indent=2))
    (DATA_OUT / "dashboard-metrics.json").write_text(json.dumps(metrics, indent=2))
    (DATA_OUT / "storm-track.json").write_text(json.dumps(track, indent=2))
    (DATA_OUT / "datasets.json").write_text(json.dumps(datasets, indent=2))
    (DATA_OUT / "model-status.json").write_text(json.dumps(model_status, indent=2))
    (DATA_OUT / "model-audit.json").write_text(json.dumps(model_audit, indent=2))
    (DATA_OUT / "report-data.json").write_text(json.dumps(report_data, indent=2))
    (DATA_OUT / "audit-seed.json").write_text(json.dumps(audit_seed, indent=2))
    print(f"Wrote static JSON to {DATA_OUT}")

    copied, missing = 0, 0
    for t in tiles:
        src = PROJECT_ROOT / t["filepath"]
        dest = TILES_OUT / t["filename"]
        if src.exists():
            shutil.copy2(src, dest)
            copied += 1
        else:
            missing += 1
    print(f"Copied {copied} tile images to {TILES_OUT} ({missing} missing)")

    # Flat CSV for the "Download CSV" button in the static Situation Report page.
    shutil.copy2(BATCH_CSV, FRONTEND / "public" / "data" / "situation_report.csv")
    print("Copied situation_report.csv")


if __name__ == "__main__":
    main()
