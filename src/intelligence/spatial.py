"""
src/intelligence/spatial.py - Geospatial Damage Clustering and Coordinate Aggregation.
"""
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN


def extract_coordinates_from_filename(filename: str) -> Tuple[Optional[float], Optional[float]]:
    """
    Extracts (longitude, latitude) from filename formatted as '{lon}_{lat}.jpeg'.
    """
    try:
        clean_fn = filename.replace('.jpeg', '').replace('.jpg', '').replace('.png', '')
        parts = clean_fn.split('_')
        if len(parts) >= 2:
            lon = float(parts[0])
            lat = float(parts[1])
            return lon, lat
    except Exception:
        pass
    return None, None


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
    if lon_col not in df.columns or lat_col not in df.columns:
        df_res = df.copy()
        df_res['cluster_id'] = -1
        df_res['is_hotspot'] = False
        return df_res, {'num_clusters': 0, 'clustered_damage_tiles': 0}

    df_valid = df.dropna(subset=[lon_col, lat_col]).copy()
    if len(df_valid) == 0:
        df_res = df.copy()
        df_res['cluster_id'] = -1
        df_res['is_hotspot'] = False
        return df_res, {'num_clusters': 0, 'clustered_damage_tiles': 0}

    # Filter to damage candidates
    damage_mask = df_valid[prob_col] >= damage_threshold if prob_col in df_valid.columns else pd.Series(True, index=df_valid.index)
    damage_pts = df_valid[damage_mask]

    if len(damage_pts) < min_samples:
        df_valid['cluster_id'] = -1
        df_valid['is_hotspot'] = False
        return df_valid, {'num_clusters': 0, 'clustered_damage_tiles': 0}

    # Approx eps in degrees (1 deg ~ 111 km)
    eps_deg = eps_km / 111.0
    coords = damage_pts[[lat_col, lon_col]].values

    db = DBSCAN(eps=eps_deg, min_samples=min_samples, metric='euclidean')
    cluster_labels = db.fit_predict(coords)

    damage_pts = damage_pts.copy()
    damage_pts['cluster_id'] = cluster_labels
    damage_pts['is_hotspot'] = cluster_labels != -1

    # Merge back
    df_valid['cluster_id'] = -1
    df_valid['is_hotspot'] = False
    df_valid.loc[damage_pts.index, 'cluster_id'] = damage_pts['cluster_id']
    df_valid.loc[damage_pts.index, 'is_hotspot'] = damage_pts['is_hotspot']

    unique_clusters = set(cluster_labels) - {-1}
    cluster_stats = {
        'num_clusters': len(unique_clusters),
        'clustered_damage_tiles': int((cluster_labels != -1).sum()),
        'unclustered_damage_tiles': int((cluster_labels == -1).sum())
    }

    return df_valid, cluster_stats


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
