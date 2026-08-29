"""
pages/2_zone.py - Screen 2: Zone Detail.
Aggregate stats for one DBSCAN-clustered damage zone, its distance/wind-band relative to the
Harvey storm track, and a clickable grid of tile thumbnails leading into Screen 3.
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
    load_batch_df, load_zones_df, missing_batch_data_notice, inject_css,
    goto_tile, escalation_label, render_sidebar_status, get_pipeline
)
from src.intelligence.storm_context import get_storm_context

st.set_page_config(page_title="Zone Detail", page_icon="🗺️", layout="wide")
inject_css()
st.title("🗺️ Zone Detail")
st.caption("Screen 2 — Zone Detail")

pipeline = None
try:
    pipeline = get_pipeline()
except Exception:
    pass
render_sidebar_status(pipeline)

batch_df = load_batch_df()
zones_df = load_zones_df()

if batch_df is None or zones_df is None or zones_df.empty:
    missing_batch_data_notice()
    st.stop()

zone_id = st.session_state.get("selected_zone_id")
if zone_id is None or zone_id not in zones_df["zone_id"].values:
    st.info("No zone selected yet — pick one below (or click a zone on the Dashboard map).")
    zone_id = st.selectbox("Select a zone", options=zones_df["zone_id"].tolist())
    st.session_state["selected_zone_id"] = zone_id

zone_row = zones_df[zones_df["zone_id"] == zone_id].iloc[0]
zone_tiles = batch_df[batch_df["zone_id"] == zone_id].reset_index(drop=True)

st.subheader(f"Zone {int(zone_id)}")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Buildings Flagged", f"{int(zone_row['damage_count']):,}")
c2.metric("Avg. Confidence", f"{float(zone_row['avg_damage_probability']) * 100:.1f}%")
c3.metric("Tiles in Zone", f"{int(zone_row['tile_count']):,}")
c4.metric("Needs Review", f"{int(zone_row['escalation_needs_review']):,}")

st.markdown("#### Escalation Breakdown")
esc_cols = st.columns(3)
esc_cols[0].metric(escalation_label("auto_confirm"), int(zone_row.get("escalation_auto_confirm", 0)))
esc_cols[1].metric(escalation_label("needs_review"), int(zone_row.get("escalation_needs_review", 0)))
esc_cols[2].metric(escalation_label("clear"), int(zone_row.get("escalation_clear", 0)))

st.markdown("---")
st.markdown("#### 🌪️ Storm Track Proximity")
storm_ctx = get_storm_context((float(zone_row["centroid_lon"]), float(zone_row["centroid_lat"])), storm_name="Harvey")
if storm_ctx.get("has_coordinates"):
    band = storm_ctx["contextual_wind_risk"].replace("_", " ").title()
    st.info(
        f"Zone centroid is **{storm_ctx['distance_to_track_km']:.1f} km** from the NOAA HURDAT2 "
        f"Harvey track — **{band}**."
    )
    if "distance_to_storm_km" in zone_tiles.columns and zone_tiles["distance_to_storm_km"].notna().any():
        avg_tile_dist = zone_tiles["distance_to_storm_km"].mean()
        st.caption(f"Average individual-tile distance to track: {avg_tile_dist:.1f} km")
else:
    st.caption("Storm proximity unavailable (no coordinates).")

st.markdown("---")
st.markdown(f"#### 🧱 Tile Grid ({len(zone_tiles)} tiles)")

if zone_tiles.empty:
    st.warning("No tiles found for this zone in the current batch.")
else:
    n_cols = 5
    max_thumbs = 30
    show_df = zone_tiles.head(max_thumbs)
    if len(zone_tiles) > max_thumbs:
        st.caption(f"Showing first {max_thumbs} of {len(zone_tiles)} tiles.")

    rows = [show_df.iloc[i:i + n_cols] for i in range(0, len(show_df), n_cols)]
    for row_chunk in rows:
        cols = st.columns(n_cols)
        for col, (_, tile) in zip(cols, row_chunk.iterrows()):
            with col:
                img_path = PROJECT_ROOT / tile["filepath"]
                try:
                    img = Image.open(img_path)
                    col.image(img, width='stretch')
                except Exception:
                    col.warning("Image unavailable")
                pred_icon = "🔴" if tile["prediction"] == "damage" else "🟢"
                col.caption(f"{pred_icon} {tile['damage_probability']*100:.0f}%")
                if col.button("View →", key=f"tile_{tile['filename']}"):
                    goto_tile(tile["filename"], zone_id=int(zone_id))
