"""
app.py - Screen 1: Mission Dashboard.
Metric cards, DBSCAN-clustered priority map (zones, not raw tiles), and the NOAA HURDAT2
storm track overlay. Click a zone to open Screen 2 (pages/2_zone.py).
"""
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import folium
from streamlit_folium import st_folium

from src.app_support import (
    get_pipeline, load_batch_df, load_zones_df, missing_batch_data_notice,
    inject_css, goto_zone, render_sidebar_status,
)
from src.intelligence.storm_context import HARVEY_TRACK

st.set_page_config(page_title="Strata — Disaster Intelligence Dashboard", page_icon="🛰️", layout="wide")
inject_css()

st.title("🛰️ Post-Disaster Satellite Damage Assessment")
st.caption("Screen 1 — Mission Dashboard")

# Pipeline load failures shouldn't take down the whole dashboard -- most of this page only
# needs the precomputed batch CSV, not a live model.
pipeline = None
try:
    pipeline = get_pipeline()
except Exception as e:
    st.sidebar.error(f"⚠️ Ensemble pipeline failed to load: {e}")

render_sidebar_status(pipeline)

batch_df = load_batch_df()
zones_df = load_zones_df()

if batch_df is None:
    missing_batch_data_notice()
    st.stop()

# --- Metric cards ---------------------------------------------------------
n_scanned = len(batch_df)
n_flagged = int((batch_df["prediction"] == "damage").sum())
n_review = int((batch_df["escalation_bucket"] == "needs_review").sum())
avg_conf = float(batch_df["confidence"].mean()) if n_scanned else 0.0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Tiles Scanned", f"{n_scanned:,}")
c2.metric("Flagged (Damage)", f"{n_flagged:,}", f"{(n_flagged / max(n_scanned,1)) * 100:.1f}%")
c3.metric("In Review Queue", f"{n_review:,}")
c4.metric("Avg. Confidence", f"{avg_conf * 100:.1f}%")

st.markdown("---")

# --- Priority map: zones (clustered), not raw tiles ------------------------
st.subheader("📍 Priority Map — Damage Zones & NOAA HURDAT2 Storm Track")

if zones_df is None or zones_df.empty:
    st.info("No damage zones formed yet from the current batch (not enough flagged tiles clustered together).")
else:
    center_lat = float(zones_df["centroid_lat"].mean())
    center_lon = float(zones_df["centroid_lon"].mean())
    fmap = folium.Map(location=[center_lat, center_lon], zoom_start=9, tiles="CartoDB positron")

    def severity_color(p: float) -> str:
        if p >= 0.70:
            return "#E53935"  # red
        if p >= 0.40:
            return "#FB8C00"  # amber
        return "#43A047"      # green

    zone_layer = folium.FeatureGroup(name="Damage Zones")
    for _, z in zones_df.iterrows():
        color = severity_color(z["avg_damage_probability"])
        radius = 6 + min(float(z["tile_count"]), 100) * 0.35
        popup_html = (
            f"<b>Zone {int(z['zone_id'])}</b><br>"
            f"Tiles: {int(z['tile_count'])}<br>"
            f"Flagged damage: {int(z['damage_count'])}<br>"
            f"Avg damage probability: {z['avg_damage_probability']*100:.1f}%<br>"
            f"Needs review: {int(z['escalation_needs_review'])}"
        )
        folium.CircleMarker(
            location=[z["centroid_lat"], z["centroid_lon"]],
            radius=radius,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.65,
            tooltip=f"Zone {int(z['zone_id'])}",
            popup=folium.Popup(popup_html, max_width=250),
        ).add_to(zone_layer)
    zone_layer.add_to(fmap)

    # NOAA HURDAT2 storm track overlay -- explicitly labeled per spec
    track_layer = folium.FeatureGroup(name="NOAA HURDAT2 — Hurricane Harvey Best Track")
    track_coords = [[pt["lat"], pt["lon"]] for pt in HARVEY_TRACK]
    folium.PolyLine(
        track_coords, color="#7E57C2", weight=3, opacity=0.85,
        tooltip="NOAA HURDAT2 — Hurricane Harvey (2017) Best Track"
    ).add_to(track_layer)
    for pt in HARVEY_TRACK:
        folium.CircleMarker(
            location=[pt["lat"], pt["lon"]],
            radius=3,
            color="#7E57C2",
            fill=True,
            fill_opacity=0.9,
            popup=folium.Popup(
                f"<b>NOAA HURDAT2</b><br>{pt['datetime']} UTC<br>"
                f"Wind: {pt['wind_mph']} mph (Cat {pt['cat']})<br>Status: {pt.get('status','-')}",
                max_width=220
            ),
        ).add_to(track_layer)
    track_layer.add_to(fmap)
    folium.LayerControl(collapsed=False).add_to(fmap)

    map_state = st_folium(fmap, height=480, use_container_width=True, key="priority_map")

    clicked_zone_id = None
    tooltip = map_state.get("last_object_clicked_tooltip") if map_state else None
    if tooltip:
        m = re.search(r"Zone (\d+)", tooltip)
        if m:
            clicked_zone_id = int(m.group(1))

    if clicked_zone_id is not None:
        st.success(f"Selected **Zone {clicked_zone_id}** on the map.")
        if st.button(f"Open Zone {clicked_zone_id} → Screen 2", type="primary"):
            goto_zone(clicked_zone_id)

    st.caption(
        "🔴 High avg. damage probability · 🟠 Moderate · 🟢 Low — circle size ∝ tile count. "
        "Purple track = NOAA HURDAT2 best-track record for Hurricane Harvey (2017), NHC."
    )

    st.markdown("#### Zone Summary")
    display_cols = ["zone_id", "tile_count", "damage_count", "avg_damage_probability",
                     "escalation_needs_review", "centroid_lat", "centroid_lon"]
    st.dataframe(
        zones_df[display_cols].rename(columns={
            "zone_id": "Zone", "tile_count": "Tiles", "damage_count": "Damage Tiles",
            "avg_damage_probability": "Avg P(damage)", "escalation_needs_review": "Needs Review",
            "centroid_lat": "Lat", "centroid_lon": "Lon"
        }),
        width='stretch', hide_index=True
    )

    zone_pick = st.selectbox(
        "Or jump directly to a zone:",
        options=zones_df["zone_id"].tolist(),
        format_func=lambda z: f"Zone {z} — {int(zones_df.loc[zones_df.zone_id == z, 'damage_count'].iloc[0])} damage tiles"
    )
    if st.button("View Zone Details →"):
        goto_zone(int(zone_pick))
