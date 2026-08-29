"""
src/intelligence/zones.py - Zone-level aggregation on top of DBSCAN spatial clustering.
Turns a tile-level assessment DataFrame into zone-level rows (zone_id, building/tile counts,
average confidence, escalation breakdown, bounds) for the priority map and zone detail screen.
"""
from typing import Dict, Any, Tuple
import pandas as pd
import numpy as np

from src.intelligence.spatial import find_spatial_clusters


def build_zones(
    df: pd.DataFrame,
    lon_col: str = "longitude",
    lat_col: str = "latitude",
    prob_col: str = "damage_probability",
    eps_km: float = 2.0,
    min_samples: int = 3,
    damage_threshold: float = 0.50
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Clusters flagged (damage_probability >= threshold) tiles via DBSCAN, then aggregates
    every tile whose cluster_id was assigned into per-zone stats. Unclustered tiles
    (cluster_id == -1, i.e. isolated flags or below-threshold tiles) are excluded from
    zones but remain visible at the tile level.

    Returns:
        tiles_with_zone: input df + 'cluster_id' / 'is_hotspot' columns
        zones_df: one row per zone_id with aggregate stats + bounding box
    """
    tiles_with_zone, cluster_stats = find_spatial_clusters(
        df, lon_col=lon_col, lat_col=lat_col, prob_col=prob_col,
        eps_km=eps_km, min_samples=min_samples, damage_threshold=damage_threshold
    )

    zoned = tiles_with_zone[tiles_with_zone["cluster_id"] != -1].copy()
    if zoned.empty:
        return tiles_with_zone, pd.DataFrame(columns=[
            "zone_id", "tile_count", "damage_count", "avg_confidence", "avg_damage_probability",
            "escalation_auto_confirm", "escalation_needs_review", "escalation_clear",
            "min_lat", "max_lat", "min_lon", "max_lon", "centroid_lat", "centroid_lon"
        ])

    escalation_col = "escalation_bucket" if "escalation_bucket" in zoned.columns else None
    conf_col = "confidence" if "confidence" in zoned.columns else prob_col
    is_damage = (zoned[prob_col] >= damage_threshold) if prob_col in zoned.columns else pd.Series(False, index=zoned.index)
    zoned["_is_damage"] = is_damage.astype(int)

    agg_kwargs = dict(
        tile_count=("cluster_id", "count"),
        damage_count=("_is_damage", "sum"),
        avg_confidence=(conf_col, "mean"),
        avg_damage_probability=(prob_col, "mean") if prob_col in zoned.columns else (conf_col, "mean"),
        min_lat=(lat_col, "min"),
        max_lat=(lat_col, "max"),
        min_lon=(lon_col, "min"),
        max_lon=(lon_col, "max"),
        centroid_lat=(lat_col, "mean"),
        centroid_lon=(lon_col, "mean"),
    )
    zones_df = zoned.groupby("cluster_id").agg(**agg_kwargs).reset_index().rename(columns={"cluster_id": "zone_id"})

    if escalation_col:
        esc_counts = zoned.groupby(["cluster_id", escalation_col]).size().unstack(fill_value=0)
        for bucket in ["auto_confirm", "needs_review", "clear"]:
            if bucket in esc_counts.columns:
                zones_df[f"escalation_{bucket}"] = zones_df["zone_id"].map(esc_counts[bucket]).fillna(0).astype(int)
            else:
                zones_df[f"escalation_{bucket}"] = 0
    else:
        zones_df["escalation_auto_confirm"] = 0
        zones_df["escalation_needs_review"] = 0
        zones_df["escalation_clear"] = 0

    zones_df = zones_df.sort_values(by="damage_count", ascending=False).reset_index(drop=True)
    return tiles_with_zone, zones_df
