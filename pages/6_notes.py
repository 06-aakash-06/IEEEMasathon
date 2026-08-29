"""
pages/6_notes.py - Screen 6: Model & Audit Notes.
Ensemble member status (fine-tuned / pretrained-only / disabled, with validation metrics),
current thresholds, and the full audit trail (predictions + every human confirm/flag/dismiss).
"""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd

from src.app_support import inject_css, render_sidebar_status, get_pipeline
from src.intelligence.audit import read_audit_log

st.set_page_config(page_title="Model & Audit Notes", page_icon="🧾", layout="wide")
inject_css()
st.title("🧾 Model & Audit Notes")
st.caption("Screen 6 — Model & Audit Notes")

pipeline = None
try:
    pipeline = get_pipeline()
except Exception as e:
    st.error(f"⚠️ Ensemble pipeline failed to load: {e}")

render_sidebar_status(pipeline)

st.subheader("1. Ensemble Member Status")
if pipeline:
    rows = []
    for name, s in pipeline.model_status.items():
        metrics = s.get("val_metrics", {})
        rows.append({
            "Member": name,
            "State": s["state"],
            "Detail": s["detail"],
            "Val F1": round(metrics.get("f1", float("nan")), 4) if metrics else None,
            "Val Recall": round(metrics.get("recall", float("nan")), 4) if metrics else None,
        })
    st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)
    st.caption(f"Model version tag: `{pipeline.model_version}`")
else:
    st.info("Pipeline not loaded.")

st.markdown("---")
st.subheader("2. Active Thresholds & Configuration")
if pipeline:
    cfg = pipeline.config
    c1, c2, c3 = st.columns(3)
    c1.metric("Classification Threshold", cfg.inference.classification_threshold)
    c2.metric("HIGH Priority ≥", cfg.intelligence.high_priority_threshold)
    c3.metric("MEDIUM Priority ≥", cfg.intelligence.medium_priority_threshold)
    st.caption(
        f"Stacker: `{type(pipeline.stacker).__name__}` (`{pipeline.stacker.stacker_type}`) · "
        f"Calibration: {'enabled' if pipeline.stacker.enable_calibration else 'disabled (no fitted stacker artifact found)'}"
    )

st.markdown("---")
st.subheader("3. Audit Trail")
audit_df = read_audit_log()
if audit_df.empty:
    st.info("No audit events logged yet. Run an assessment or a human review action to populate this trail.")
else:
    event_types = ["All"] + sorted(audit_df["event_type"].dropna().unique().tolist())
    choice = st.selectbox("Filter by event type", options=event_types)
    view_df = audit_df if choice == "All" else audit_df[audit_df["event_type"] == choice]
    st.dataframe(view_df.sort_values("timestamp", ascending=False), width='stretch', hide_index=True)

    st.markdown("#### Human Corrections Log")
    human_df = audit_df[audit_df["event_type"].astype(str).str.startswith("human_")]
    if human_df.empty:
        st.caption("No human actions logged yet.")
    else:
        st.dataframe(
            human_df[["timestamp", "event_type", "filename", "zone_id", "human_decision", "notes"]]
            .sort_values("timestamp", ascending=False),
            width='stretch', hide_index=True
        )

    st.download_button(
        "⬇️ Download Full Audit Log (CSV)",
        data=audit_df.to_csv(index=False).encode("utf-8"),
        file_name="audit_log.csv",
        mime="text/csv"
    )
