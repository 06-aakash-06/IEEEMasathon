"""
src/intelligence/datasets.py - Registry of "datasets" the frontend can visualize.

A dataset is a name plus a pointer to a tile-level CSV and a zone-level CSV, readable by the
exact same code paths that already serve the built-in Harvey corpus. Uploading an archive via
Batch Assessment persists its images and CSVs under outputs/datasets/<id>/ and registers a new
entry here, so the Dashboard / Zones / Tile Analysis / Review Queue pages can show it exactly
like Harvey, and a dropdown can switch between them.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json
import re
import shutil
import threading

import pandas as pd

from src.config.config import PROJECT_ROOT

DATASETS_ROOT = PROJECT_ROOT / "outputs" / "datasets"
REGISTRY_PATH = DATASETS_ROOT / "registry.json"
HARVEY_ID = "harvey"

_lock = threading.Lock()


def _default_registry() -> Dict[str, Any]:
    return {
        "datasets": [
            {
                "id": HARVEY_ID,
                "name": "Hurricane Harvey (default)",
                "source": "built-in",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "batch_csv": "outputs/predictions/batch_assessment.csv",
                "zones_csv": "outputs/predictions/zones.csv",
            }
        ]
    }


def _read_registry() -> Dict[str, Any]:
    if not REGISTRY_PATH.exists():
        return _default_registry()
    try:
        data = json.loads(REGISTRY_PATH.read_text())
        if not data.get("datasets"):
            return _default_registry()
        return data
    except (json.JSONDecodeError, OSError):
        return _default_registry()


def _write_registry(reg: Dict[str, Any]) -> None:
    DATASETS_ROOT.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(reg, indent=2))


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return slug or "batch"


def _tile_zone_counts(batch_csv: Path, zones_csv: Path) -> Tuple[int, int]:
    tile_count, zone_count = 0, 0
    try:
        if batch_csv.exists():
            tile_count = int(pd.read_csv(batch_csv, usecols=[0]).shape[0])
    except Exception:
        pass
    try:
        if zones_csv.exists():
            zdf = pd.read_csv(zones_csv)
            zone_count = int(zdf["zone_id"].nunique()) if "zone_id" in zdf.columns else int(len(zdf))
    except Exception:
        pass
    return tile_count, zone_count


def list_datasets() -> List[Dict[str, Any]]:
    with _lock:
        reg = _read_registry()
    out = []
    for entry in reg["datasets"]:
        batch_csv = PROJECT_ROOT / entry["batch_csv"]
        zones_csv = PROJECT_ROOT / entry["zones_csv"]
        tile_count, zone_count = _tile_zone_counts(batch_csv, zones_csv)
        out.append({
            **entry,
            "tile_count": tile_count,
            "zone_count": zone_count,
            "available": batch_csv.exists(),
        })
    # Most-recently-created first, but Harvey always leads since it's the familiar default.
    out.sort(key=lambda e: (e["id"] != HARVEY_ID, e["created_at"]), reverse=False)
    return out


def get_dataset(dataset_id: str) -> Dict[str, Any]:
    with _lock:
        reg = _read_registry()
    for entry in reg["datasets"]:
        if entry["id"] == dataset_id:
            return entry
    raise KeyError(dataset_id)


def dataset_csv_paths(dataset_id: str) -> Tuple[Path, Path]:
    entry = get_dataset(dataset_id)
    return PROJECT_ROOT / entry["batch_csv"], PROJECT_ROOT / entry["zones_csv"]


def dataset_audit_cache_path(dataset_id: str) -> Path:
    if dataset_id == HARVEY_ID:
        from src.intelligence.model_audit import AUDIT_CACHE_PATH
        return AUDIT_CACHE_PATH
    return DATASETS_ROOT / dataset_id / "model_audit.json"


def new_dataset_id(name_hint: Optional[str]) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    base = _slugify(name_hint) if name_hint else "batch"
    return f"{base}-{stamp}"


def dataset_dir(dataset_id: str) -> Path:
    return DATASETS_ROOT / dataset_id


def register_dataset(dataset_id: str, name: str, batch_csv_rel: str, zones_csv_rel: str) -> Dict[str, Any]:
    with _lock:
        reg = _read_registry()
        reg["datasets"] = [e for e in reg["datasets"] if e["id"] != dataset_id]
        entry = {
            "id": dataset_id,
            "name": name,
            "source": "upload",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "batch_csv": batch_csv_rel,
            "zones_csv": zones_csv_rel,
        }
        reg["datasets"].append(entry)
        _write_registry(reg)
    return entry


def delete_dataset(dataset_id: str) -> None:
    if dataset_id == HARVEY_ID:
        raise ValueError("Cannot delete the built-in Harvey dataset.")
    with _lock:
        reg = _read_registry()
        reg["datasets"] = [e for e in reg["datasets"] if e["id"] != dataset_id]
        _write_registry(reg)
    shutil.rmtree(DATASETS_ROOT / dataset_id, ignore_errors=True)
