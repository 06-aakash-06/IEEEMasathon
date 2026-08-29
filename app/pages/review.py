"""
app/pages/review.py - Human-in-the-Loop Quality Assurance & Verification Queue.
Enables emergency specialists to verify uncertain, borderline, or high-disagreement model predictions.
"""
from datetime import datetime
from pathlib import Path
import json
import pandas as pd
from PIL import Image

from src.config.config import PROJECT_ROOT


def render_review_page():
    """Renders the human verification queue and audit trail."""
    try:
        import streamlit as st
    except ImportError:
        print("Streamlit not installed.")
        return

    st.title("🛡️ Human-in-the-Loop Verification Queue")
    st.markdown("""
    **Active Learning & Quality Assurance Loop**:  
    Review high-disagreement or borderline predictions to ensure ground truth fidelity 
    and create high-confidence verified datasets for future model fine-tuning.
    """)

    reviews_file = PROJECT_ROOT / "outputs" / "reports" / "human_reviews.json"
    reviews_file.parent.mkdir(parents=True, exist_ok=True)

    # Load existing reviews
    existing_reviews = []
    if reviews_file.exists():
        try:
            with open(reviews_file, 'r') as f:
                existing_reviews = json.load(f)
        except Exception:
            existing_reviews = []

    st.sidebar.markdown(f"**Verified Records**: `{len(existing_reviews)}`")

    clean_csv = PROJECT_ROOT / "data" / "clean_dataset.csv"
    if not clean_csv.exists():
        st.warning("Clean dataset CSV not found.")
        return

    df = pd.read_csv(clean_csv)
    test_df = df[df['final_split'] == 'test'].head(20)

    st.subheader("1. Pending Verification Item")
    item_idx = st.selectbox(
        "Select Verification Case",
        options=test_df.index,
        format_func=lambda i: f"Case #{i}: {test_df.loc[i, 'filename']}"
    )

    row = test_df.loc[item_idx]
    img_path = PROJECT_ROOT / row['filepath']

    col_img, col_form = st.columns([1, 1.2])

    with col_img:
        if img_path.exists():
            img = Image.open(img_path)
            st.image(img, caption=f"File: {row['filename']}", use_container_width=True)

    with col_form:
        st.markdown(f"**Dataset Label**: `{row['class_name']}`")
        st.markdown(f"**Coordinates**: `({row['longitude']:.4f}, {row['latitude']:.4f})`")
        st.markdown(f"**Coordinate Group**: `{row['coordinate_group']}`")

        human_decision = st.radio(
            "Specialist Assessment",
            ["Confirm: Damaged Structure", "Confirm: No Damage / Intact", "Uncertain / Flag for Re-survey"]
        )
        specialist_notes = st.text_area("Observations / Cues", placeholder="e.g. Missing blue tarp on north roof ridge...")

        if st.button("💾 Submit Verification Decision", type="primary"):
            record = {
                'timestamp': datetime.now().isoformat(),
                'index': int(item_idx),
                'filename': str(row['filename']),
                'filepath': str(row['filepath']),
                'original_label': str(row['class_name']),
                'human_decision': human_decision,
                'notes': specialist_notes
            }
            existing_reviews.append(record)
            with open(reviews_file, 'w') as f:
                json.dump(existing_reviews, f, indent=2)
            st.success("Verification decision successfully recorded in audit log!")

    st.markdown("---")
    st.subheader("2. Human Verification Audit Trail")
    if existing_reviews:
        rev_df = pd.DataFrame(existing_reviews)
        st.dataframe(rev_df[['timestamp', 'filename', 'original_label', 'human_decision', 'notes']], use_container_width=True)
    else:
        st.info("No human verifications logged yet.")
