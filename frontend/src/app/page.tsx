"use client";

import { useEffect, useState } from "react";
import dynamic from "next/dynamic";
import { useRouter } from "next/navigation";
import type { Zone, StormWaypoint } from "@/components/MapComponent";
import { getStormTrack, getDashboardMetrics, getZones, DashboardMetrics } from "@/lib/api";
import { useDataset } from "@/lib/dataset-context";

const MapComponent = dynamic(() => import("@/components/MapComponent"), { ssr: false });

export default function Dashboard() {
  const router = useRouter();
  const { datasetId, activeDataset } = useDataset();
  const [metrics, setMetrics] = useState<DashboardMetrics | null>(null);
  const [zones, setZones] = useState<Zone[]>([]);
  const [stormTrack, setStormTrack] = useState<StormWaypoint[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    async function fetchData() {
      setLoading(true);
      try {
        const [metricsRes, zonesRes, track] = await Promise.all([
          getDashboardMetrics().catch(() => null),
          getZones().catch(() => []),
          getStormTrack().catch(() => []),
        ]);
        if (!active) return;
        setMetrics(metricsRes);
        setZones(zonesRes);
        setStormTrack(track);
      } catch (e) {
        console.error("Failed to fetch dashboard data", e);
      } finally {
        if (active) setLoading(false);
      }
    }
    fetchData();
    return () => { active = false; };
  }, [datasetId]);

  if (loading) {
    return <div className="text-muted">Loading dashboard…</div>;
  }

  return (
    <div>
      <header className="page-header">
        <h1>Damage Assessment</h1>
        <p className="text-muted mt-1">
          Satellite triage of {metrics?.n_scanned?.toLocaleString() || 0} tiles
          {activeDataset ? ` in ${activeDataset.name}` : ""}.
        </p>
      </header>

      {metrics?.error && (
        <div className="panel text-muted mb-3">
          No batch data found for this dataset yet.
        </div>
      )}

      <section className="section">
        <div className="grid grid-4">
          <div>
            <div className="stat-label">Tiles scanned</div>
            <div className="stat-value">{metrics?.n_scanned?.toLocaleString() || 0}</div>
          </div>
          <div>
            <div className="stat-label">Flagged damage</div>
            <div className="stat-value text-accent">{metrics?.n_flagged?.toLocaleString() || 0}</div>
            <div className="text-sm text-muted mt-1">
              {metrics?.n_scanned ? ((metrics.n_flagged / metrics.n_scanned) * 100).toFixed(1) : 0}% of scanned
            </div>
          </div>
          <div>
            <div className="stat-label">In review queue</div>
            <div className="stat-value">{metrics?.n_review?.toLocaleString() || 0}</div>
          </div>
          <div>
            <div className="stat-label">Avg confidence</div>
            <div className="stat-value">{metrics?.avg_conf ? (metrics.avg_conf * 100).toFixed(1) : 0}%</div>
            {metrics?.avg_survivor_priority != null && (
              <div className="text-sm text-muted mt-1">
                Avg survivor priority {(metrics.avg_survivor_priority * 100).toFixed(1)}%
              </div>
            )}
          </div>
        </div>
      </section>

      <section className="section">
        <div className="eyebrow mb-2">Priority zones</div>
        {zones.length > 0 ? (
          <MapComponent
            zones={zones}
            onZoneClick={(zoneId) => router.push(`/zone?id=${zoneId}`)}
            stormTrack={stormTrack}
          />
        ) : (
          <div className="panel text-muted">No damage zones formed from the current batch.</div>
        )}
        <div className="mt-2 text-sm text-muted flex gap-3">
          <span><span className="dot dot-high" />High damage probability</span>
          <span><span className="dot dot-mid" />Moderate</span>
          <span><span className="dot dot-low" />Low</span>
          <span>Circle size scales with tile count. Drag the slider to move along the storm track.</span>
        </div>
      </section>
    </div>
  );
}
