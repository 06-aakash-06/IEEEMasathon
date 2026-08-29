"use client";

import { useMemo, useState } from "react";
import { MapContainer, TileLayer, CircleMarker, Circle, Polyline, Popup } from "react-leaflet";
import "leaflet/dist/leaflet.css";

import L from "leaflet";
L.Icon.Default.imagePath = "https://unpkg.com/leaflet@1.9.4/dist/images/";

export interface Zone {
  zone_id: number;
  centroid_lat: number;
  centroid_lon: number;
  tile_count: number;
  damage_count: number;
  avg_damage_probability: number;
  escalation_needs_review: number;
  avg_survivor_priority?: number | null;
}

export interface StormWaypoint {
  datetime: string;
  lat: number;
  lon: number;
  wind_mph: number;
  cat: number;
  wind_radii_nm?: {
    r34: { ne: number; se: number; sw: number; nw: number };
    r50: { ne: number; se: number; sw: number; nw: number };
    r64: { ne: number; se: number; sw: number; nw: number };
  };
}

const NM_TO_M = 1852;
const ACCENT = "#c8102e";

function catColor(cat: number) {
  if (cat >= 3) return ACCENT;
  if (cat >= 1) return "#e8e8e8";
  return "#bdbdbd";
}

function severityColor(p: number) {
  if (p >= 0.7) return ACCENT;
  if (p >= 0.4) return "#f2f2f2";
  return "#d4d4d4";
}

export default function MapComponent({
  zones, onZoneClick, stormTrack,
}: {
  zones: Zone[];
  onZoneClick: (id: number) => void;
  stormTrack?: StormWaypoint[];
}) {
  const centerLat = zones.length ? zones.reduce((sum, z) => sum + z.centroid_lat, 0) / zones.length : 29.7604;
  const centerLon = zones.length ? zones.reduce((sum, z) => sum + z.centroid_lon, 0) / zones.length : -95.3698;

  const [trackIdx, setTrackIdx] = useState(() => (stormTrack && stormTrack.length ? stormTrack.length - 1 : 0));
  const track = useMemo(() => stormTrack || [], [stormTrack]);
  const selected = track[trackIdx];

  const polylinePositions = useMemo<[number, number][]>(
    () => track.map((p) => [p.lat, p.lon]),
    [track]
  );

  const windRadiiCircles = useMemo(() => {
    if (!selected?.wind_radii_nm) return [];
    const bands: { key: "r34" | "r50" | "r64"; opacity: number }[] = [
      { key: "r34", opacity: 0.06 },
      { key: "r50", opacity: 0.1 },
      { key: "r64", opacity: 0.16 },
    ];
    return bands.map(({ key, opacity }) => {
      const radii = selected.wind_radii_nm![key];
      const maxNm = Math.max(radii.ne, radii.se, radii.sw, radii.nw);
      if (maxNm <= 0) return null;
      return (
        <Circle
          key={key}
          center={[selected.lat, selected.lon]}
          radius={maxNm * NM_TO_M}
          pathOptions={{ color: ACCENT, fillColor: ACCENT, fillOpacity: opacity, weight: 1 }}
        />
      );
    }).filter(Boolean);
  }, [selected]);

  return (
    <div>
      <div style={{ height: 480, width: "100%", overflow: "hidden", border: "1px solid var(--border)" }}>
        <MapContainer
          center={[centerLat, centerLon]}
          zoom={7}
          style={{ height: "100%", width: "100%" }}
          attributionControl={false}
        >
          <TileLayer url="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}" />

          {polylinePositions.length > 1 && (
            <Polyline positions={polylinePositions} pathOptions={{ color: "#ffffff", weight: 1.5, dashArray: "4 6", opacity: 0.8 }} />
          )}

          {track.map((p, i) => (
            <CircleMarker
              key={`${p.datetime}-${i}`}
              center={[p.lat, p.lon]}
              radius={i === trackIdx ? 7 : 3 + p.cat}
              pathOptions={{
                color: "#ffffff",
                fillColor: catColor(p.cat),
                fillOpacity: i === trackIdx ? 0.95 : 0.6,
                weight: 1,
              }}
            >
              <Popup>
                <b>{p.datetime}</b><br />
                Category {p.cat} · {p.wind_mph} mph
              </Popup>
            </CircleMarker>
          ))}

          {windRadiiCircles}

          {zones.map((z) => (
            <CircleMarker
              key={z.zone_id}
              center={[z.centroid_lat, z.centroid_lon]}
              radius={6 + Math.min(z.tile_count, 100) * 0.35}
              pathOptions={{
                color: "#ffffff",
                weight: 1.5,
                fillColor: severityColor(z.avg_damage_probability),
                fillOpacity: 0.8,
              }}
              eventHandlers={{ click: () => onZoneClick(z.zone_id) }}
            >
              <Popup>
                <b>Zone {z.zone_id}</b><br />
                Tiles: {z.tile_count}<br />
                Flagged damage: {z.damage_count}<br />
                Avg damage prob: {(z.avg_damage_probability * 100).toFixed(1)}%<br />
                {z.avg_survivor_priority != null && (
                  <>Survivor priority: {(z.avg_survivor_priority * 100).toFixed(1)}%<br /></>
                )}
                Needs review: {z.escalation_needs_review}
              </Popup>
            </CircleMarker>
          ))}
        </MapContainer>
      </div>

      {track.length > 1 && (
        <div className="mt-2">
          <div className="text-sm text-muted mb-1">
            Storm position {selected?.datetime} · Category {selected?.cat} · {selected?.wind_mph} mph
          </div>
          <input
            type="range" min={0} max={track.length - 1} value={trackIdx}
            onChange={(e) => setTrackIdx(Number(e.target.value))}
            style={{ display: "block", width: "100%" }}
          />
        </div>
      )}
    </div>
  );
}
