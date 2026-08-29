"""
pages/5_report.py - Screen 5: Situation Report.
Auto-generated narrative (an LLM, if configured, writes ONLY the prose -- the damage decision
itself stays numeric/stacker-driven and is never re-decided by the LLM). Full PDF/CSV export,
plus a low-bandwidth SMS-style digest toggle.
"""
from pathlib import Path
import sys
import os

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd

from src.app_support import load_batch_df, load_zones_df, missing_batch_data_notice, inject_css, render_sidebar_status, get_pipeline
from src.intelligence.situation_report import generate_situation_report, generate_narrative_llm, generate_sms_digest
from src.intelligence.report_export import report_to_pdf_bytes

st.set_page_config(page_title="Situation Report", page_icon="📋", layout="wide")
inject_css()
st.title("📋 Disaster Situation Report")
st.caption("Screen 5 — Situation Report")

pipeline = None
try:
    pipeline = get_pipeline()
except Exception:
    pass
render_sidebar_status(pipeline)

batch_df = load_batch_df()
zones_df = load_zones_df()
if batch_df is None:
    missing_batch_data_notice()
    st.stop()

report_data = {
    "total_images_assessed": len(batch_df),
    "predicted_damage_count": int((batch_df["prediction"] == "damage").sum()),
    "predicted_safe_count": int((batch_df["prediction"] == "no_damage").sum()),
    "high_priority_count": int((batch_df["priority"] == "HIGH").sum()),
    "medium_priority_count": int((batch_df["priority"] == "MEDIUM").sum()),
    "low_priority_count": int((batch_df["priority"] == "LOW").sum()),
    "num_spatial_clusters": int(zones_df["zone_id"].nunique()) if zones_df is not None and not zones_df.empty else 0,
    "clustered_damage_tiles": int((batch_df.get("zone_id", pd.Series(dtype=int)) != -1).sum()) if "zone_id" in batch_df.columns else 0,
    "storm_name": "Harvey",
}

low_bandwidth = st.toggle("📶 Low-bandwidth mode (SMS-style digest)", value=False)

if low_bandwidth:
    st.subheader("SMS-Style Zone Digests (≤300 chars each)")
    if zones_df is None or zones_df.empty:
        st.info("No zones available for a digest.")
    else:
        for d in generate_sms_digest(zones_df):
            st.code(d["text"], language=None)
            st.caption(f"{len(d['text'])} characters")
else:
    llm_narrative = None
    if os.environ.get("ANTHROPIC_API_KEY"):
        with st.spinner("Generating narrative..."):
            llm_narrative = generate_narrative_llm(report_data)
    else:
        st.caption(
            "ℹ️ No `ANTHROPIC_API_KEY` configured in this environment — showing the "
            "deterministic template narrative below. The classification numbers are identical "
            "either way; only the prose phrasing would change with an LLM key."
        )

    report_text = generate_situation_report(report_data)
    if llm_narrative:
        st.markdown("### Executive Narrative (LLM-authored, numbers unchanged)")
        st.info(llm_narrative)
        st.markdown("---")

    st.markdown(report_text)

    st.markdown("---")
    st.subheader("Export")
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "⬇️ Download Full Report (CSV of scanned tiles)",
            data=batch_df.to_csv(index=False).encode("utf-8"),
            file_name="damage_assessment_export.csv",
            mime="text/csv"
        )
    with col2:
        try:
            pdf_bytes = report_to_pdf_bytes(report_text)
            st.download_button(
                "⬇️ Download Situation Report (PDF)",
                data=pdf_bytes,
                file_name="situation_report.pdf",
                mime="application/pdf"
            )
        except Exception as e:
            st.error(f"PDF export failed: {e}")
