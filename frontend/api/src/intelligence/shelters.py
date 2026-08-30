"""
src/intelligence/shelters.py - Nearest-shelter lookup via the OSM Overpass API.

Queries public OpenStreetMap data for emergency shelters / evacuation centers / assembly
points near a zone centroid, and reports distance + compass bearing to the nearest one.
This hits a free, third-party, rate-limited public API at request time -- it is wrapped in
short timeouts and a fallback mirror so a slow/unavailable Overpass instance degrades to a
clear "unavailable" response instead of hanging the request.
"""
from typing import Any, Dict, List, Optional
import math
import requests

from src.intelligence.storm_context import haversine_distance_km

_OVERPASS_MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

_SHELTER_QUERY_TAGS = [
    ('amenity', 'shelter'),
    ('emergency', 'assembly_point'),
    ('social_facility', 'shelter'),
    ('amenity', 'social_facility'),
]

_REQUEST_TIMEOUT_SEC = 8


def _build_query(lat: float, lon: float, radius_m: int) -> str:
    clauses = "\n".join(
        f'  node["{k}"="{v}"](around:{radius_m},{lat},{lon});'
        for k, v in _SHELTER_QUERY_TAGS
    )
    return f"[out:json][timeout:{_REQUEST_TIMEOUT_SEC - 2}];\n(\n{clauses}\n);\nout center 15;"


def _bearing_compass(lat1: float, lon1: float, lat2: float, lon2: float) -> str:
    """8-point compass bearing from point 1 to point 2."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlambda = math.radians(lon2 - lon1)
    x = math.sin(dlambda) * math.cos(phi2)
    y = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlambda)
    bearing_deg = (math.degrees(math.atan2(x, y)) + 360) % 360
    directions = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return directions[round(bearing_deg / 45) % 8]


def get_nearest_shelter(lat: float, lon: float, radius_m: int = 30000) -> Dict[str, Any]:
    """
    Looks up the nearest known emergency shelter / assembly point to (lat, lon) within
    radius_m meters via the Overpass API. Returns has_data=False (never raises) if the
    lookup fails or no shelter is found nearby, so callers can render a clean empty state.
    """
    query = _build_query(lat, lon, radius_m)
    elements: List[Dict[str, Any]] = []
    last_error: Optional[str] = None

    for url in _OVERPASS_MIRRORS:
        try:
            resp = requests.post(url, data={"data": query}, timeout=_REQUEST_TIMEOUT_SEC)
            if resp.status_code != 200:
                last_error = f"{url} returned HTTP {resp.status_code}"
                continue
            elements = resp.json().get("elements", [])
            last_error = None
            break
        except Exception as e:
            last_error = f"{url} failed: {e}"
            continue

    if last_error is not None:
        return {
            "has_data": False,
            "reason": f"Shelter lookup unavailable (Overpass API unreachable): {last_error}",
        }

    if not elements:
        return {
            "has_data": False,
            "reason": f"No known shelters/assembly points found within {radius_m / 1000:.0f} km in OpenStreetMap data.",
        }

    candidates = []
    for el in elements:
        el_lat = el.get("lat") or (el.get("center") or {}).get("lat")
        el_lon = el.get("lon") or (el.get("center") or {}).get("lon")
        if el_lat is None or el_lon is None:
            continue
        dist_km = haversine_distance_km(lat, lon, el_lat, el_lon)
        candidates.append({
            "name": el.get("tags", {}).get("name", "Unnamed shelter/assembly point"),
            "lat": el_lat,
            "lon": el_lon,
            "distance_km": round(dist_km, 2),
            "bearing": _bearing_compass(lat, lon, el_lat, el_lon),
            "tags": el.get("tags", {}),
        })

    if not candidates:
        return {"has_data": False, "reason": "Shelter records found but none had usable coordinates."}

    candidates.sort(key=lambda c: c["distance_km"])
    return {
        "has_data": True,
        "nearest": candidates[0],
        "alternatives": candidates[1:5],
        "source": "OpenStreetMap (Overpass API)",
    }
