"""
pages/3_tile.py - Screen 3: Tile Detail.
Runs the live 5-model ensemble on a single tile: Grad-CAM overlay (CNN members), Moondream2's
verbatim zero-shot explanation, the full per-model probability breakdown, and human
confirm/flag/clear actions that write to the audit log. This is the live demo centerpiece.
"""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
from PIL import Image

from src.app_support import (
    get_pipeline, load_batch_df, inject_css, priority_badge_html,
    escalation_label, render_sidebar_status
)
from src.intelligence.audit import log_event, HUMAN_CONFIRM, HUMAN_FLAG, HUMAN_CLEAR
from ui.components.charts import create_model_agreement_bar

st.set_page_config(page_title="Tile Detail", page_icon="🔍", layout="wide")
inject_css()
st.title("🔍 Tile Detail & Explainability")
st.caption("Screen 3 — Tile Detail")

pipeline = None
try:
    pipeline = get_pipeline()
except Exception as e:
    st.error(f"⚠️ Ensemble pipeline failed to load: {e}")
    st.stop()

render_sidebar_status(pipeline)

batch_df = load_batch_df()
selected_tile = st.session_state.get("selected_tile_id")
selected_zone = st.session_state.get("selected_zone_id")

image_to_assess = None
coords = None
filename = None

st.subheader("1. Select a Tile")
mode = st.radio("Source", ["From scanned batch", "Upload custom image"], horizontal=True,
                 index=0 if selected_tile else 0)

if mode == "From scanned batch":
    if batch_df is None or batch_df.empty:
        st.warning("No scanned batch available. Run `python3 scripts/run_batch_assessment.py`, or upload a custom image instead.")
    else:
        options = batch_df["filename"].tolist()
        default_idx = options.index(selected_tile) if selected_tile in options else 0
        filename = st.selectbox("Tile", options=options, index=default_idx,
                                 format_func=lambda f: f"{f} ({batch_df.loc[batch_df.filename==f,'prediction'].iloc[0]})")
        row = batch_df[batch_df["filename"] == filename].iloc[0]
        img_path = PROJECT_ROOT / row["filepath"]
        if img_path.exists():
            image_to_assess = Image.open(img_path)
            coords = (float(row["longitude"]), float(row["latitude"]))
            selected_zone = int(row["zone_id"]) if "zone_id" in row and pd.notna(row["zone_id"]) else None
            st.image(image_to_assess, caption=filename, width=240)
        else:
            st.error(f"Image file not found on disk: {img_path}")
else:
    uploaded = st.file_uploader("Upload a satellite tile (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        try:
            image_to_assess = Image.open(uploaded)
            filename = uploaded.name
            st.image(image_to_assess, caption=filename, width=240)
        except Exception as e:
            st.error(f"Could not read uploaded image: {e}")

threshold = st.slider("Decision threshold", 0.10, 0.90, 0.50, 0.05)
run = st.button("🚀 Run Full 5-Model Assessment", type="primary", disabled=image_to_assess is None)

if image_to_assess is None:
    st.info("Select a scanned tile or upload an image, then run the assessment.")
    st.stop()

if run:
    with st.spinner("Running ConvNeXt, ResNet-50, EfficientNet, RemoteCLIP, and Moondream2..."):
        try:
            result = pipeline.predict(
                image=image_to_assess, coordinates=coords, filename=filename,
                zone_id=selected_zone, threshold=threshold, include_gradcam=True
            )
            st.session_state["last_tile_result"] = result
        except Exception as e:
            st.error(f"Assessment failed: {e}")
            st.stop()

result = st.session_state.get("last_tile_result")
if not result or result.get("filename") != filename:
    st.info("Click **Run Full 5-Model Assessment** to analyze this tile.")
    st.stop()

st.markdown("---")
st.subheader("2. Assessment Result")

prob = result["damage_probability"]
pred = result["prediction"]
col_verdict, col_badge = st.columns([2, 1])
with col_verdict:
    if pred == "damage":
        st.error(f"### 🚨 DAMAGE ({prob*100:.1f}%)")
    else:
        st.success(f"### ✅ NO DAMAGE ({(1-prob)*100:.1f}%)")
with col_badge:
    st.markdown(priority_badge_html(result["priority"]), unsafe_allow_html=True)
    st.caption(f"Escalation: {escalation_label(result['escalation_bucket'])}")

st.caption(
    f"Consensus: `{result['disagreement']['agreement_level']}` "
    f"(std={result['disagreement']['disagreement_std']:.3f}) · "
    f"Model version: `{result['model_version']}`"
)

col_gradcam, col_vlm = st.columns(2)
with col_gradcam:
    st.markdown("#### 🔬 Grad-CAM (CNN members)")
    if result.get("explainability"):
        exp = result["explainability"]
        st.image(exp["overlay"], caption=f"Attention overlay (source: {exp.get('source_model','-')})", width='stretch')
    else:
        st.info("Grad-CAM unavailable for this tile (no CNN member active).")

with col_vlm:
    st.markdown("#### 🗣️ Moondream2 Zero-Shot Explanation")
    vlm = result.get("vlm_explanation")
    if vlm:
        st.text_area("Verbatim VLM answer", vlm.get("raw_answer", ""), height=150, disabled=True)
        if not vlm.get("is_active"):
            st.caption("⚠️ VLM signal inactive for this prediction (see reason above).")
    else:
        st.info("Moondream2 is not an active ensemble member in this environment.")

st.markdown("#### 📊 Per-Model Probability Breakdown")
try:
    fig = create_model_agreement_bar(result["model_predictions"])
    st.pyplot(fig)
except Exception:
    for m, p in result["model_predictions"].items():
        st.progress(float(p), text=f"{m}: {p*100:.1f}%")

st.markdown("---")
st.subheader("3. Human-in-the-Loop Action")
notes = st.text_input("Observations (optional)", key="tile_notes")
b1, b2, b3 = st.columns(3)
audit_kwargs = dict(
    filename=filename, tile_id=filename, zone_id=selected_zone,
    damage_probability=prob, threshold=threshold,
    model_version=result["model_version"], priority=result["priority"], notes=notes
)
if b1.button("✅ Confirm Damage"):
    log_event(event_type=HUMAN_CONFIRM, human_decision="confirmed_damage", **audit_kwargs)
    st.success("Logged: confirmed damage.")
if b2.button("🟡 Flag for Review"):
    log_event(event_type=HUMAN_FLAG, human_decision="flagged_for_review", **audit_kwargs)
    st.success("Logged: flagged for review.")
if b3.button("⬜ Clear"):
    log_event(event_type=HUMAN_CLEAR, human_decision="cleared", **audit_kwargs)
    st.success("Logged: cleared.")
