"""
src/intelligence/spatial.py - Geospatial Damage Clustering and Coordinate Aggregation.
"""
from typing import Dict, List, Tuple, Any, Optional
from pathlib import Path
import math
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN


def extract_coordinates_from_filename(filename: str) -> Tuple[Optional[float], Optional[float]]:
    """
    Best-effort (longitude, latitude) from a filename formatted as '{lon}_{lat}.ext'.

    This is an optional convenience path, not a requirement: any filename that does not
    carry parseable, in-range geographic coordinates yields (None, None) so the caller can
    run in "location unknown" mode. Never raises.
    """
    if not filename:
        return None, None
    try:
        stem = Path(str(filename)).stem
        parts = stem.split('_')
        if len(parts) < 2:
            return None, None
        lon = float(parts[0])
        lat = float(parts[1])
    except (ValueError, TypeError):
        return None, None

    # Reject out-of-range values: a name like "img_001" parses numerically but is not
    # a coordinate pair, and silently treating it as one would place tiles at (1, 0).
    if not (math.isfinite(lon) and math.isfinite(lat)):
        return None, None
    if not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
        return None, None
    return lon, lat


def find_spatial_clusters(
    df: pd.DataFrame,
    lon_col: str = 'longitude',
    lat_col: str = 'latitude',
    prob_col: str = 'damage_probability',
    eps_km: float = 2.0,
    min_samples: int = 4,
    damage_threshold: float = 0.50
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Clusters high-damage satellite tiles using spatial coordinates.
    Converts km to approximate degree epsilon (1 deg ~ 111 km).
    """
    # Every row of the input is returned regardless of whether it could be clustered:
    # ungeolocated tiles (arbitrary datasets, filenames without coordinates) simply keep
    # cluster_id == -1 rather than being dropped from the assessment.
    df_res = df.copy()
    df_res['cluster_id'] = -1
    df_res['is_hotspot'] = False

    if lon_col not in df.columns or lat_col not in df.columns:
        return df_res, {'num_clusters': 0, 'clustered_damage_tiles': 0}

    df_valid = df_res.dropna(subset=[lon_col, lat_col])
    if len(df_valid) == 0:
        return df_res, {'num_clusters': 0, 'clustered_damage_tiles': 0}

    # Filter to damage candidates
    damage_mask = df_valid[prob_col] >= damage_threshold if prob_col in df_valid.columns else pd.Series(True, index=df_valid.index)
    damage_pts = df_valid[damage_mask]

    if len(damage_pts) < min_samples:
        return df_res, {'num_clusters': 0, 'clustered_damage_tiles': 0}

    # Approx eps in degrees (1 deg ~ 111 km)
    eps_deg = eps_km / 111.0
    coords = damage_pts[[lat_col, lon_col]].values

    db = DBSCAN(eps=eps_deg, min_samples=min_samples, metric='euclidean')
    cluster_labels = db.fit_predict(coords)

    df_res.loc[damage_pts.index, 'cluster_id'] = cluster_labels
    df_res.loc[damage_pts.index, 'is_hotspot'] = cluster_labels != -1

    unique_clusters = set(cluster_labels) - {-1}
    cluster_stats = {
        'num_clusters': len(unique_clusters),
        'clustered_damage_tiles': int((cluster_labels != -1).sum()),
        'unclustered_damage_tiles': int((cluster_labels == -1).sum())
    }

    return df_res, cluster_stats


def compute_damage_density_by_region(
    df: pd.DataFrame,
    grid_size_deg: float = 0.05,
    lon_col: str = 'longitude',
    lat_col: str = 'latitude',
    prob_col: str = 'damage_probability'
) -> pd.DataFrame:
    """
    Aggregates image tiles into regular geographic grid bins and calculates local damage density.
    """
    if lon_col not in df.columns or lat_col not in df.columns:
        return pd.DataFrame()

    df_clean = df.dropna(subset=[lon_col, lat_col]).copy()
    if len(df_clean) == 0:
        return pd.DataFrame()

    df_clean['grid_lon'] = (df_clean[lon_col] // grid_size_deg) * grid_size_deg
    df_clean['grid_lat'] = (df_clean[lat_col] // grid_size_deg) * grid_size_deg

    prob_series = df_clean[prob_col] if prob_col in df_clean.columns else (df_clean['label'] == 1).astype(float)
    df_clean['is_damage'] = (prob_series >= 0.50).astype(int)

    agg = df_clean.groupby(['grid_lat', 'grid_lon']).agg(
        total_tiles=('filename', 'count'),
        damage_tiles=('is_damage', 'sum'),
        avg_damage_prob=(prob_col if prob_col in df_clean.columns else 'is_damage', 'mean')
    ).reset_index()

    agg['damage_density_pct'] = (agg['damage_tiles'] / agg['total_tiles']) * 100.0
    return agg.sort_values(by='damage_tiles', ascending=False)
