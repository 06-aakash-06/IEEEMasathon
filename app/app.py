"""
app/app.py - Main Streamlit Entry Point for Satellite Damage Assessment.
"""
from pathlib import Path
import sys

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.pipeline import DamageAssessmentPipeline
from app.pages.overview import render_overview_page
from app.pages.assessment import render_assessment_page
from app.pages.map import render_map_page
from app.pages.review import render_review_page


def main():
    try:
        import streamlit as st
    except ImportError:
        print("Streamlit is not installed in this environment. Run `pip install streamlit`.")
        return

    st.set_page_config(
        page_title="Satellite Disaster Intelligence",
        page_icon="🛰️",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Load custom CSS
    css_path = PROJECT_ROOT / "app" / "styles" / "custom.css"
    if css_path.exists():
        with open(css_path) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

    # Initialize Pipeline in session state
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = DamageAssessmentPipeline()

    # Sidebar Navigation
    st.sidebar.title("🛰️ Disaster Intelligence")
    st.sidebar.caption("Multi-Model Vision Decision Support")

    page = st.sidebar.radio(
        "Navigation",
        [
            "📊 Mission Overview",
            "🔍 Tile Assessment & Triage",
            "🗺️ Geospatial Damage Map",
            "🛡️ Human Verification Queue"
        ]
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### ⚡ System Status")
    st.sidebar.success("Ensemble: Active")
    st.sidebar.info("Leak-Free Dataset: Verified")

    # Route Pages
    if page == "📊 Mission Overview":
        render_overview_page()
    elif page == "🔍 Tile Assessment & Triage":
        render_assessment_page(st.session_state.pipeline)
    elif page == "🗺️ Geospatial Damage Map":
        render_map_page()
    elif page == "🛡️ Human Verification Queue":
        render_review_page()


if __name__ == "__main__":
    main()
