"""
app/pages/assessment.py - Interactive Image Damage Assessment & Explainability Page.
"""
from pathlib import Path
from PIL import Image
import pandas as pd
import numpy as np

from src.config.config import PROJECT_ROOT
from src.inference.pipeline import DamageAssessmentPipeline
from src.app.components.charts import create_model_agreement_bar if False else None


def render_assessment_page(pipeline: DamageAssessmentPipeline):
    """Renders the single-image assessment & explainability dashboard."""
    try:
        import streamlit as st
    except ImportError:
        print("Streamlit not installed.")
        return

    st.title("🔍 Tile Damage Assessment & Triage")
    st.markdown("Upload a post-disaster satellite tile to run multi-model damage prediction and Grad-CAM interpretability.")

    col_input, col_output = st.columns([1, 1.2])

    image_to_assess = None
    coords = None
    filename = "custom_upload.jpeg"

    with col_input:
        st.subheader("1. Input Satellite Image")
        upload_mode = st.radio("Image Source", ["Select from Clean Test Set", "Upload Custom Image"])

        if upload_mode == "Select from Clean Test Set":
            clean_csv = PROJECT_ROOT / "data" / "clean_dataset.csv"
            if clean_csv.exists():
                df = pd.read_csv(clean_csv)
                test_df = df[df['final_split'] == 'test'].head(50)
                selected_idx = st.selectbox(
                    "Choose Test Sample",
                    options=test_df.index,
                    format_func=lambda idx: f"{test_df.loc[idx, 'filename']} ({test_df.loc[idx, 'class_name']})"
                )
                sample_row = test_df.loc[selected_idx]
                img_path = PROJECT_ROOT / sample_row['filepath']
                if img_path.exists():
                    image_to_assess = Image.open(img_path)
                    filename = sample_row['filename']
                    coords = (sample_row['longitude'], sample_row['latitude'])
                    st.image(image_to_assess, caption=f"Selected: {filename}", use_container_width=True)
            else:
                st.warning("Clean dataset CSV not found.")
        else:
            uploaded_file = st.file_uploader("Upload Image (JPG/PNG)", type=['jpg', 'jpeg', 'png'])
            if uploaded_file is not None:
                image_to_assess = Image.open(uploaded_file)
                filename = uploaded_file.name
                st.image(image_to_assess, caption=f"Uploaded: {filename}", use_container_width=True)

        thresh = st.slider("Operational Decision Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)
        run_btn = st.button("🚀 Run Damage Assessment Pipeline", type="primary")

    with col_output:
        st.subheader("2. Disaster Intelligence Output")
        
        if run_btn and image_to_assess is not None:
            with st.spinner("Executing Multi-Model Vision Ensemble & Grad-CAM..."):
                result = pipeline.predict(
                    image=image_to_assess,
                    coordinates=coords,
                    filename=filename,
                    threshold=thresh,
                    include_gradcam=True
                )

            # 1. Prediction & Calibrated Probability
            prob = result['damage_probability']
            pred = result['prediction']
            priority = result['priority']
            conf = result['confidence']

            if pred == 'damage':
                st.error(f"### 🚨 PREDICTED: DAMAGE ({prob*100:.1f}%)")
            else:
                st.success(f"### ✅ PREDICTED: NO DAMAGE ({(1-prob)*100:.1f}%)")

            # 2. Priority & Disagreement Badges
            badge_color = "red" if priority == "HIGH" else ("orange" if priority == "MEDIUM" else "green")
            st.markdown(f"**AI Triage Priority**: `:{badge_color}[{priority} PRIORITY]` (Score: {result['priority_score']:.2f})")
            
            disagree_level = result['disagreement']['agreement_level']
            st.markdown(f"**Consensus Status**: `{disagree_level}` (Std: {result['disagreement']['disagreement_std']:.3f})")

            # 3. Model Breakdown
            st.markdown("#### Model Probability Breakdown")
            for m_name, m_prob in result['model_predictions'].items():
                st.progress(float(m_prob), text=f"{m_name}: {m_prob*100:.1f}%")

            # 4. Grad-CAM Explainability
            if result.get('explainability'):
                st.markdown("#### 🔬 Grad-CAM Structural Heatmap")
                exp = result['explainability']
                col_heat, col_over = st.columns(2)
                with col_heat:
                    st.image(exp['heatmap'], caption="Activation Heatmap", use_container_width=True, clamp=True)
                with col_over:
                    st.image(exp['overlay'], caption="Attention Overlay", use_container_width=True)

            # 5. Storm Context
            if result.get('storm_context') and result['storm_context'].get('has_coordinates'):
                s_ctx = result['storm_context']
                st.markdown("#### 🌪️ Storm Track Proximity")
                st.info(f"**Distance to Track**: {s_ctx['distance_to_track_km']:.1f} km | **Zone**: `{s_ctx['contextual_wind_risk']}`")
        elif image_to_assess is None:
            st.info("Select or upload an image on the left and click 'Run Damage Assessment Pipeline'.")
