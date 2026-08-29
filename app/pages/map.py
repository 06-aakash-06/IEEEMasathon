"""
app/pages/map.py - Geospatial Damage Clustering & Hurricane Harvey Track Map.
"""
from pathlib import Path
import pandas as pd
import numpy as np

from src.config.config import PROJECT_ROOT
from src.intelligence.storm_context import HARVEY_TRACK
from src.intelligence.spatial import find_spatial_clusters, compute_damage_density_by_region


def render_map_page():
    """Renders the interactive Geospatial Map and damage cluster analysis."""
    try:
        import streamlit as st
    except ImportError:
        print("Streamlit not installed.")
        return

    st.title("🗺️ Geospatial Damage Hotspots & Storm Track")
    st.markdown("Visualizing geographic concentration of hurricane damage along the Texas Gulf Coast.")

    clean_csv = PROJECT_ROOT / "data" / "clean_dataset.csv"
    if not clean_csv.exists():
        st.warning("Dataset CSV not found.")
        return

    df = pd.read_csv(clean_csv)
    df_geo = df.dropna(subset=['longitude', 'latitude']).copy()

    st.sidebar.markdown("### Map Filters")
    split_filter = st.sidebar.selectbox("Filter Split", ["All", "train", "validation", "test"])
    if split_filter != "All":
        df_geo = df_geo[df_geo['final_split'] == split_filter]

    sample_size = min(len(df_geo), 1500)
    df_sample = df_geo.sample(n=sample_size, random_state=42)

    # 1. High Level Spatial Metrics
    col1, col2, col3 = st.columns(3)
    col1.metric("Geocoded Image Tiles", f"{len(df_geo):,}")
    col2.metric("Mean Longitude", f"{df_geo['longitude'].mean():.2f}°")
    col3.metric("Mean Latitude", f"{df_geo['latitude'].mean():.2f}°")

    st.markdown("---")
    st.subheader("📍 Satellite Tile Geographic Locations")

    # Native Streamlit Map (latitude, longitude)
    map_df = df_sample[['latitude', 'longitude']].rename(columns={'latitude': 'lat', 'longitude': 'lon'})
    st.map(map_df, zoom=9)

    st.markdown("---")
    st.subheader("🌀 Hurricane Harvey Landfall & Track Reference")
    track_df = pd.DataFrame(HARVEY_TRACK)
    st.dataframe(track_df[['datetime', 'cat', 'wind_mph', 'lat', 'lon', 'stage']], use_container_width=True)
