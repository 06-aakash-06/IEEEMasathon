"use client";

import { useEffect, useState, Suspense } from "react";
import { useSearchParams, useRouter } from "next/navigation";
import {
  getZones, getZone, getTiles, getStormContext, getZoneShelter,
  imageUrl, tileKey, zoneReportUrl, ZoneSummary, Tile, StormContext, ShelterResponse,
} from "@/lib/api";
import { useDataset } from "@/lib/dataset-context";
import Select from "@/components/Select";

function escalationDotClass(bucket?: string) {
  if (bucket === "auto_confirm") return "dot dot-high";
  if (bucket === "needs_review") return "dot dot-mid";
  return "dot dot-low";
}

function escalationLabel(bucket?: string) {
  if (bucket === "auto_confirm") return "Auto-confirm";
  if (bucket === "needs_review") return "Needs review";
  if (bucket === "clear") return "Clear";
  return bucket || "—";
}

function ZoneContent() {
  const searchParams = useSearchParams();
  const router = useRouter();
  const idParam = searchParams.get("id");
  const { datasetId } = useDataset();

  const [allZones, setAllZones] = useState<ZoneSummary[]>([]);
  const [fetched, setFetched] = useState<{ id: string; zone: ZoneSummary | null; tiles: Tile[]; error: string | null } | null>(null);
  const [storm, setStorm] = useState<StormContext | null>(null);
  const [shelterState, setShelterState] = useState<{ id: string; res: ShelterResponse } | null>(null);
  const [showState, setShowState] = useState<{ id: string; n: number }>({ id: "", n: 30 });

  useEffect(() => {
    getZones().then(setAllZones).catch(() => setAllZones([]));
  }, [datasetId]);

  useEffect(() => {
    if (!idParam) return;
    let active = true;
    const zoneId = Number(idParam);
    Promise.all([getZone(zoneId), getTiles({ zone_id: zoneId })])
      .then(async ([z, t]) => {
        if (!active) return;
        setFetched({ id: idParam, zone: z, tiles: t, error: null });
        try {
          const ctx = await getStormContext(z.centroid_lon, z.centroid_lat);
          if (active) setStorm(ctx);
        } catch {
          if (active) setStorm(null);
        }
        getZoneShelter(zoneId)
          .then((s) => { if (active) setShelterState({ id: idParam, res: s }); })
          .catch(() => { if (active) setShelterState({ id: idParam, res: { has_data: false, reason: "Shelter lookup failed." } }); });
      })
      .catch((e) => { if (active) setFetched({ id: idParam, zone: null, tiles: [], error: e.message || "Failed to load zone" }); });
    return () => { active = false; };
  }, [idParam, datasetId]);

  const loading = !!idParam && fetched?.id !== idParam;
  const zone = !loading && fetched ? fetched.zone : null;
  const tiles = !loading && fetched ? fetched.tiles : [];
  const error = !loading && fetched ? fetched.error : null;
  const shelter = shelterState?.id === idParam ? shelterState.res : null;
  const shelterLoading = !loading && !!zone && !shelter;
  const showCount = showState.id === idParam ? showState.n : 30;
  const setShowCount = (n: number) => setShowState({ id: idParam ?? "", n });

  const handleViewTile = (tile: Tile, zoneId: number) => {
    router.push(`/tile?filename=${encodeURIComponent(tile.filename)}&zone=${zoneId}`);
  };

  if (!idParam) {
    return (
      <div>
        <header className="page-header">
          <h1>Zones</h1>
          <p className="text-muted mt-1">Pick a damage cluster to inspect, or click one on the dashboard map.</p>
        </header>
        {allZones.length === 0 ? (
          <p className="text-muted">No zones available.</p>
        ) : (
          <Select
            ariaLabel="Select a zone"
            placeholder="Select a zone"
            style={{ maxWidth: 420 }}
            value=""
            onChange={(v) => v && router.push(`/zone?id=${Number(v)}`)}
            options={allZones.map((z) => ({
              value: String(z.zone_id),
              label: `Zone ${z.zone_id}`,
              hint: `${z.tile_count} tiles · ${z.damage_count} damaged`,
            }))}
          />
        )}
      </div>
    );
  }

  if (loading) return <div className="text-muted">Loading zone…</div>;
  if (error) return <div className="text-accent">{error}</div>;
  if (!zone) return <div className="text-muted">Zone not found.</div>;

  const visibleTiles = tiles.slice(0, showCount);

  return (
    <div>
      <header className="page-header flex justify-between items-baseline gap-3">
        <div>
          <h1>Zone {zone.zone_id}</h1>
          <p className="text-muted mt-1">
            {zone.tile_count.toLocaleString()} tiles clustered at ({zone.centroid_lat.toFixed(3)}, {zone.centroid_lon.toFixed(3)})
          </p>
        </div>
        <a className="btn btn-ghost" href={zoneReportUrl(zone.zone_id)} style={{ flexShrink: 0 }}>
          Export zone report
        </a>
      </header>

      <section className="section">
        <div className="grid grid-4">
          <div>
            <div className="stat-label">Buildings flagged</div>
            <div className="stat-value text-accent">{zone.damage_count.toLocaleString()}</div>
          </div>
          <div>
            <div className="stat-label">Avg damage probability</div>
            <div className="stat-value">{(zone.avg_damage_probability * 100).toFixed(1)}%</div>
          </div>
          <div>
            <div className="stat-label">Needs review</div>
            <div className="stat-value">{zone.escalation_needs_review.toLocaleString()}</div>
          </div>
          <div>
            <div className="stat-label">Survivor priority</div>
            <div className="stat-value">
              {zone.avg_survivor_priority != null ? `${(zone.avg_survivor_priority * 100).toFixed(1)}%` : "—"}
            </div>
            {zone.avg_reliability_score != null && (
              <div className="text-sm text-muted mt-1">
                Reliability {(zone.avg_reliability_score * 100).toFixed(1)}%
              </div>
            )}
          </div>
        </div>
      </section>

      <section className="section">
        <div className="eyebrow mb-2">Escalation</div>
        <div className="grid grid-3" style={{ maxWidth: 640 }}>
          <div className="mark mark-high">
            <div className="text-sm text-muted">Auto-confirm</div>
            <div className="stat-value-sm">{zone.escalation_auto_confirm}</div>
          </div>
          <div className="mark mark-mid">
            <div className="text-sm text-muted">Needs review</div>
            <div className="stat-value-sm">{zone.escalation_needs_review}</div>
          </div>
          <div className="mark">
            <div className="text-sm text-muted">Clear</div>
            <div className="stat-value-sm">{zone.escalation_clear}</div>
          </div>
        </div>
      </section>

      <section className="section">
        <div className="eyebrow mb-2">Context</div>
        <div className="grid grid-2" style={{ maxWidth: 880 }}>
          <div>
            <h3 className="mb-1">Storm proximity</h3>
            {storm?.has_coordinates ? (
              <>
                <p>
                  Zone centroid is <span className="font-medium">{storm.distance_to_track_km?.toFixed(1)} km</span> from
                  the NOAA HURDAT2 Harvey track — {storm.contextual_wind_risk.replace(/_/g, " ").toLowerCase()}.
                </p>
                {storm.disclaimer && <p className="text-sm text-muted mt-1">{storm.disclaimer}</p>}
              </>
            ) : (
              <p className="text-muted">Storm proximity unavailable (no coordinates).</p>
            )}
          </div>
          <div>
            <h3 className="mb-1">Nearest shelter</h3>
            {shelterLoading ? (
              <p className="text-muted">Looking up nearby shelters…</p>
            ) : shelter?.has_data && shelter.nearest ? (
              <>
                <p>
                  <span className="font-medium">{shelter.nearest.name}</span> — {shelter.nearest.distance_km.toFixed(1)} km{" "}
                  {shelter.nearest.bearing} of zone centroid.
                </p>
                {shelter.alternatives && shelter.alternatives.length > 0 && (
                  <p className="text-sm text-muted mt-1">
                    Also: {shelter.alternatives.map((a) => `${a.name} (${a.distance_km.toFixed(1)} km ${a.bearing})`).join(", ")}
                  </p>
                )}
                {shelter.source && <p className="text-sm text-faint mt-1">Source: {shelter.source}</p>}
              </>
            ) : (
              <p className="text-muted">{shelter?.reason || "Shelter data unavailable."}</p>
            )}
          </div>
        </div>
      </section>

      <section className="section">
        <div className="eyebrow mb-2">Tiles · {tiles.length}</div>
        {tiles.length === 0 ? (
          <p className="text-muted">No tiles found for this zone in the current batch.</p>
        ) : (
          <>
            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fill, minmax(160px, 1fr))",
                gap: 24,
              }}
            >
              {visibleTiles.map((tile) => (
                <button
                  key={tileKey(tile)}
                  onClick={() => handleViewTile(tile, zone.zone_id)}
                  style={{ background: "none", border: "none", padding: 0, cursor: "pointer", textAlign: "left", font: "inherit", color: "inherit" }}
                >
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={imageUrl(tile.filename)}
                    alt={tile.filename}
                    style={{ width: "100%", aspectRatio: "1", objectFit: "cover", display: "block", border: "1px solid var(--border)" }}
                  />
                  <div className="mt-1 text-sm">
                    <span className={escalationDotClass(tile.escalation_bucket)} />
                    <span className="font-medium">{(tile.damage_probability * 100).toFixed(0)}%</span>
                    <span className="text-muted"> {escalationLabel(tile.escalation_bucket)}</span>
                  </div>
                  {typeof tile.survivor_priority_score === "number" && (
                    <div className="text-sm text-faint">Priority {(tile.survivor_priority_score * 100).toFixed(0)}%</div>
                  )}
                </button>
              ))}
            </div>
            {tiles.length > showCount && (
              <button className="btn btn-ghost mt-3" onClick={() => setShowCount(showCount + 30)}>
                Show more ({tiles.length - showCount} remaining)
              </button>
            )}
          </>
        )}
      </section>
    </div>
  );
}

export default function ZonePage() {
  return (
    <Suspense fallback={<div className="text-muted">Loading zone…</div>}>
      <ZoneContent />
    </Suspense>
  );
}
