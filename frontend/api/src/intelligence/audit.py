"""
src/intelligence/audit.py - Append-only audit trail for predictions and human actions.

Every model prediction and every human action (confirm / flag / dismiss / clear / verify)
is written as one JSON line to outputs/reports/audit_log.jsonl, with model version, the
threshold in effect, and a timestamp. JSONL (append-only) is used instead of read-modify-write
JSON so concurrent/batch writes never risk corrupting the whole log.
"""
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional
import json
import pandas as pd

from src.config.config import PROJECT_ROOT

AUDIT_LOG_PATH = PROJECT_ROOT / "outputs" / "reports" / "audit_log.jsonl"

# Event types
PREDICTION = "prediction"
HUMAN_CONFIRM = "human_confirm"
HUMAN_FLAG = "human_flag"
HUMAN_CLEAR = "human_clear"
HUMAN_DISMISS = "human_dismiss"
HUMAN_VERIFY = "human_verify"


def log_event(
    event_type: str,
    filename: Optional[str] = None,
    tile_id: Optional[str] = None,
    zone_id: Optional[Any] = None,
    damage_probability: Optional[float] = None,
    threshold: Optional[float] = None,
    model_version: Optional[str] = None,
    priority: Optional[str] = None,
    human_decision: Optional[str] = None,
    notes: Optional[str] = None,
    log_path: Optional[Path] = None
) -> Dict[str, Any]:
    """Appends one audit record. Returns the record written."""
    path = Path(log_path) if log_path else AUDIT_LOG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
        "filename": filename,
        "tile_id": tile_id,
        "zone_id": zone_id,
        "damage_probability": round(float(damage_probability), 4) if damage_probability is not None else None,
        "threshold": threshold,
        "model_version": model_version,
        "priority": priority,
        "human_decision": human_decision,
        "notes": notes,
    }

    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")

    return record


def read_audit_log(log_path: Optional[Path] = None) -> pd.DataFrame:
    """Reads the full audit trail as a DataFrame (empty if none logged yet)."""
    path = Path(log_path) if log_path else AUDIT_LOG_PATH
    if not path.exists():
        return pd.DataFrame(columns=[
            "timestamp", "event_type", "filename", "tile_id", "zone_id",
            "damage_probability", "threshold", "model_version", "priority",
            "human_decision", "notes"
        ])

    records = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records)
