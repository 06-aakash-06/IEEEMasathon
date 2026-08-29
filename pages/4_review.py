"""
pages/4_review.py - Screen 4: Human Review Queue.
Only mid-confidence tiles (escalation_bucket == 'needs_review') are queued here -- not the
full scanned corpus. Verify/dismiss actions write to the same audit log as Screen 3.
"""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
from PIL import Image

from src.app_support import load_batch_df, load_zones_df, missing_batch_data_notice, inject_css, goto_tile, render_sidebar_status, get_pipeline
from src.intelligence.audit import log_event, HUMAN_VERIFY, HUMAN_DISMISS

st.set_page_config(page_title="Review Queue", page_icon="🛡️", layout="wide")
inject_css()
st.title("🛡️ Human Review Queue")
st.caption("Screen 4 — Review Queue (mid-confidence escalation bucket only)")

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

queue_df = batch_df[batch_df["escalation_bucket"] == "needs_review"].reset_index(drop=True)

st.metric("Tiles Awaiting Review", f"{len(queue_df):,}")

if zones_df is not None and not zones_df.empty and "escalation_needs_review" in zones_df.columns:
    zones_in_review = zones_df[zones_df["escalation_needs_review"] > 0]
    if not zones_in_review.empty:
        st.markdown("#### Zones with tiles in review")
        st.dataframe(
            zones_in_review[["zone_id", "tile_count", "escalation_needs_review", "avg_damage_probability"]]
            .rename(columns={"zone_id": "Zone", "tile_count": "Tiles", "escalation_needs_review": "In Review", "avg_damage_probability": "Avg P(damage)"}),
            width='stretch', hide_index=True
        )

st.markdown("---")

if queue_df.empty:
    st.success("No tiles currently need human review. 🎉")
    st.stop()

st.markdown(f"#### Pending Cases ({len(queue_df)})")
idx = st.selectbox(
    "Select a case",
    options=queue_df.index,
    format_func=lambda i: f"Case #{i}: {queue_df.loc[i,'filename']} — P(damage)={queue_df.loc[i,'damage_probability']*100:.0f}%"
)
row = queue_df.loc[idx]

col_img, col_info = st.columns([1, 1.3])
with col_img:
    img_path = PROJECT_ROOT / row["filepath"]
    if img_path.exists():
        st.image(Image.open(img_path), caption=row["filename"], width='stretch')
    if st.button("Open full tile detail →"):
        goto_tile(row["filename"], zone_id=int(row["zone_id"]) if pd.notna(row.get("zone_id")) else None)

with col_info:
    st.markdown(f"**Damage probability**: {row['damage_probability']*100:.1f}%")
    st.markdown(f"**Confidence**: {row['confidence']*100:.1f}%")
    st.markdown(f"**Disagreement**: `{row.get('disagreement_level','-')}` (std={row.get('disagreement_std', 0):.3f})")
    st.markdown(f"**Zone**: {int(row['zone_id']) if pd.notna(row.get('zone_id')) and row['zone_id'] != -1 else 'Unclustered'}")
    st.markdown(f"**Coordinates**: ({row['longitude']:.4f}, {row['latitude']:.4f})")

    notes = st.text_area("Reviewer notes", key=f"notes_{idx}")
    audit_kwargs = dict(
        filename=row["filename"], tile_id=row["filename"],
        zone_id=int(row["zone_id"]) if pd.notna(row.get("zone_id")) else None,
        damage_probability=row["damage_probability"], threshold=0.50,
        model_version=pipeline.model_version if pipeline else "unknown",
        priority=row["priority"], notes=notes
    )
    v1, v2 = st.columns(2)
    if v1.button("✅ Verify", type="primary", key=f"verify_{idx}"):
        log_event(event_type=HUMAN_VERIFY, human_decision="verified", **audit_kwargs)
        st.success("Verification logged.")
    if v2.button("🚫 Dismiss", key=f"dismiss_{idx}"):
        log_event(event_type=HUMAN_DISMISS, human_decision="dismissed", **audit_kwargs)
        st.success("Dismissal logged.")
