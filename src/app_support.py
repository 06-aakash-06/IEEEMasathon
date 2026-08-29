"""
src/app_support.py - Shared Streamlit helpers: cached pipeline/data loading, navigation
plumbing (zone_id/tile_id carried via st.session_state), and small UI utilities used across
all six screens (app.py + pages/2_zone.py .. pages/6_notes.py).
"""
from pathlib import Path
from typing import Optional
import streamlit as st
import pandas as pd

from src.config.config import PROJECT_ROOT, get_default_config
from src.inference.pipeline import DamageAssessmentPipeline

BATCH_CSV = PROJECT_ROOT / "outputs" / "predictions" / "batch_assessment.csv"
ZONES_CSV = PROJECT_ROOT / "outputs" / "predictions" / "zones.csv"


@st.cache_resource(show_spinner="Loading multi-model ensemble (first load can take a minute)...")
def get_pipeline() -> DamageAssessmentPipeline:
    return DamageAssessmentPipeline(config=get_default_config())


def load_batch_df() -> Optional[pd.DataFrame]:
    """Loads the precomputed dashboard corpus. Returns None (not an exception) if missing,
    so pages can render a clear empty-state instead of crashing on a fresh checkout."""
    if not BATCH_CSV.exists():
        return None
    try:
        return pd.read_csv(BATCH_CSV)
    except Exception:
        return None


def load_zones_df() -> Optional[pd.DataFrame]:
    if not ZONES_CSV.exists():
        return None
    try:
        return pd.read_csv(ZONES_CSV)
    except Exception:
        return None


def missing_batch_data_notice():
    st.warning(
        "No precomputed assessment data found yet.\n\n"
        "Run the following once to populate the dashboard:\n"
        "```\npython3 scripts/run_batch_assessment.py\n```"
    )


def inject_css():
    css_path = PROJECT_ROOT / "ui" / "styles" / "custom.css"
    if css_path.exists():
        with open(css_path) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def priority_badge_html(priority: str) -> str:
    cls = {"HIGH": "badge-high", "MEDIUM": "badge-med", "LOW": "badge-low"}.get(priority, "badge-med")
    return f'<span class="{cls}">{priority} PRIORITY</span>'


def escalation_label(bucket: str) -> str:
    return {
        "auto_confirm": "🔴 Auto-Confirm",
        "needs_review": "🟡 Needs Review",
        "clear": "🟢 Clear",
    }.get(bucket, bucket)


def set_selected_zone(zone_id) -> None:
    st.session_state["selected_zone_id"] = zone_id


def set_selected_tile(tile_filename: str, zone_id=None) -> None:
    st.session_state["selected_tile_id"] = tile_filename
    if zone_id is not None:
        st.session_state["selected_zone_id"] = zone_id


def goto_zone(zone_id) -> None:
    set_selected_zone(zone_id)
    st.switch_page("pages/2_zone.py")


def goto_tile(tile_filename: str, zone_id=None) -> None:
    set_selected_tile(tile_filename, zone_id)
    st.switch_page("pages/3_tile.py")


def render_sidebar_status(pipeline: Optional[DamageAssessmentPipeline]):
    st.sidebar.markdown("---")
    st.sidebar.markdown("### ⚡ Ensemble Status")
    if pipeline is None:
        st.sidebar.error("Pipeline failed to initialize")
        return
    active = pipeline.get_active_members()
    st.sidebar.success(f"{len(active)}/5 members active")
    for name, s in pipeline.model_status.items():
        icon = {
            "fine_tuned": "✅", "frozen_head_fitted": "✅", "zero_shot": "✅",
            "pretrained_only": "🟡", "disabled": "⬜", "disabled_env": "⬜",
            "weights_missing": "⬜", "head_missing": "🟡", "random_init": "🟠",
            "error": "❌", "fallback": "❌", "unavailable": "⬜",
        }.get(s["state"], "•")
        st.sidebar.caption(f"{icon} **{name}**: {s['state']}")
