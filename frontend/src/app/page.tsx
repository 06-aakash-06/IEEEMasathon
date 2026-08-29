"use client";

import { useEffect, useState } from "react";
import dynamic from "next/dynamic";
import { useRouter } from "next/navigation";
import type { Zone, StormWaypoint } from "@/components/MapComponent";
import { getStormTrack } from "@/lib/api";

const MapComponent = dynamic(() => import("@/components/MapComponent"), { ssr: false });

interface DashboardMetrics {
  n_scanned: number;
  n_flagged: number;
  n_review: number;
  avg_conf: number;
  avg_survivor_priority: number;
}

export default function Dashboard() {
  const router = useRouter();
  const [metrics, setMetrics] = useState<DashboardMetrics | null>(null);
  const [zones, setZones] = useState<Zone[]>([]);
  const [stormTrack, setStormTrack] = useState<StormWaypoint[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    async function fetchData() {
      try {
        const [metricsRes, zonesRes, track] = await Promise.all([
          fetch("http://localhost:8000/api/dashboard/metrics"),
          fetch("http://localhost:8000/api/zones"),
          getStormTrack().catch(() => []),
        ]);
        if (metricsRes.ok) setMetrics(await metricsRes.json());
        if (zonesRes.ok) setZones(await zonesRes.json());
        setStormTrack(track);
      } catch (e) {
        console.error("Failed to fetch dashboard data", e);
      } finally {
        setLoading(false);
      }
    }
    fetchData();
  }, []);

  if (loading) {
    return <div className="text-muted">Loading dashboard…</div>;
  }

  return (
    <div>
      <header className="page-header">
        <h1>Damage Assessment</h1>
        <p className="text-muted mt-1">
          Satellite triage of {metrics?.n_scanned?.toLocaleString() || 0} tiles across the Texas Gulf Coast.
        </p>
      </header>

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
