"""
src/intelligence/storm_context.py - Hurricane Storm-Track Contextual Overlay.
Calculates geographic distance and meteorological context relative to authoritative storm tracks.
Note: Provides contextual correlation; does not claim direct localized micro-causality.
"""
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import math
import csv

_TRACK_CSV = Path(__file__).resolve().parent.parent.parent / "data" / "harvey_hurdat2_track.csv"

_STATUS_TO_CAT = {
    "HU": None,  # resolved below from wind speed
    "TS": 0, "TD": 0, "LO": 0, "WV": 0, "EX": 0, "SD": 0, "SS": 0,
}


def _category_from_wind_kt(wind_kt: int, status: str) -> int:
    if status != "HU":
        return 0
    mph = wind_kt * 1.15078
    if mph >= 157:
        return 5
    if mph >= 130:
        return 4
    if mph >= 111:
        return 3
    if mph >= 96:
        return 2
    return 1


def _load_hurdat2_track() -> List[Dict[str, Any]]:
    """
    Loads Hurricane Harvey's real NOAA HURDAT2 best-track record
    (source: https://www.nhc.noaa.gov/data/hurdat/, storm id AL092017), parsed once into
    data/harvey_hurdat2_track.csv by scripts/parse_hurdat2.py. Falls back to a small
    hand-transcribed set of NHC waypoints if that file isn't present.
    """
    if _TRACK_CSV.exists():
        track = []
        with open(_TRACK_CSV, newline='') as f:
            for row in csv.DictReader(f):
                wind_kt = int(row['wind_kt'])
                cat = _category_from_wind_kt(wind_kt, row['status'])
                dt = f"{row['date'][:4]}-{row['date'][4:6]}-{row['date'][6:]} {row['time'][:2]}:{row['time'][2:]}"
                track.append({
                    "datetime": dt,
                    "lat": float(row['lat']),
                    "lon": float(row['lon']),
                    "wind_mph": round(wind_kt * 1.15078),
                    "wind_kt": wind_kt,
                    "pressure_mb": int(row['pressure_mb']),
                    "cat": cat,
                    "status": row['status'],
                    "wind_radii_nm": {
                        "r34": {k: int(row[f"r34_{k}_nm"]) for k in ("ne", "se", "sw", "nw")},
                        "r50": {k: int(row[f"r50_{k}_nm"]) for k in ("ne", "se", "sw", "nw")},
                        "r64": {k: int(row[f"r64_{k}_nm"]) for k in ("ne", "se", "sw", "nw")},
                    },
                })
        return track

    # Fallback: hand-transcribed NHC waypoints (used only if the parsed CSV is missing)
    return [
        {"datetime": "2017-08-25 18:00", "lat": 27.5, "lon": -96.5, "wind_mph": 125, "cat": 3, "stage": "Approaching Texas Coast"},
        {"datetime": "2017-08-26 03:00", "lat": 28.02, "lon": -97.05, "wind_mph": 130, "cat": 4, "stage": "Landfall at Rockport/San Jose Island, TX"},
        {"datetime": "2017-08-26 12:00", "lat": 28.7, "lon": -97.2, "wind_mph": 80, "cat": 1, "stage": "Inland over Victoria, TX"},
        {"datetime": "2017-08-27 12:00", "lat": 29.2, "lon": -97.1, "wind_mph": 45, "cat": 0, "stage": "Stalling Tropical Storm"},
        {"datetime": "2017-08-28 12:00", "lat": 28.5, "lon": -96.0, "wind_mph": 45, "cat": 0, "stage": "Drifting back offshore Matagorda Bay"},
        {"datetime": "2017-08-29 12:00", "lat": 29.5, "lon": -94.8, "wind_mph": 50, "cat": 0, "stage": "Catastrophic Rain / Houston & Baytown Flooding"},
        {"datetime": "2017-08-30 09:00", "lat": 29.9, "lon": -93.8, "wind_mph": 45, "cat": 0, "stage": "Second Landfall near Port Arthur/Cameron, LA"}
    ]


# Real NOAA HURDAT2 best-track record for Hurricane Harvey (2017), source: NHC.
HARVEY_TRACK = _load_hurdat2_track()


def haversine_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculates great-circle distance between two geographic points in kilometers."""
    R = 6371.0  # Earth radius in km
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = math.sin(delta_phi / 2.0)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0)**2
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return R * c


def get_storm_context(
    coordinates: Optional[Tuple[float, float]] = None,
    storm_name: str = "Harvey",
    storm_track: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, Any]:
    """
    Computes distance to storm track and contextual meteorological parameters.
    coordinates: (longitude, latitude)
    """
    if coordinates is None or any(math.isnan(c) for c in coordinates if c is not None):
        return {
            'storm_name': storm_name,
            'has_coordinates': False,
            'distance_to_track_km': None,
            'nearest_waypoint': None,
            'contextual_wind_risk': 'UNKNOWN'
        }

    lon, lat = coordinates
    track = storm_track or HARVEY_TRACK

    nearest_pt = None
    min_dist = float('inf')

    for pt in track:
        d = haversine_distance_km(lat, lon, pt['lat'], pt['lon'])
        if d < min_dist:
            min_dist = d
            nearest_pt = pt

    # Categorize contextual proximity risk
    if min_dist <= 30.0:
        wind_risk = "HIGH_PROXIMITY_IMPACT_ZONE"
    elif min_dist <= 80.0:
        wind_risk = "MODERATE_PROXIMITY_ZONE"
    else:
        wind_risk = "OUTER_RAIN_BAND_ZONE"

    return {
        'storm_name': storm_name,
        'has_coordinates': True,
        'coordinates': {'longitude': lon, 'latitude': lat},
        'distance_to_track_km': round(min_dist, 2),
        'nearest_waypoint': nearest_pt,
        'contextual_wind_risk': wind_risk,
        'disclaimer': "Storm proximity provides meteorological context; damage assessment relies on visual imagery evidence."
    }
