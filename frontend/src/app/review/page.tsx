"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { getTiles, getZones, postAuditEvent, imageUrl, Tile, ZoneSummary } from "@/lib/api";
import { useDataset } from "@/lib/dataset-context";
import Select from "@/components/Select";

export default function ReviewPage() {
  const router = useRouter();
  const { datasetId } = useDataset();
  const [queue, setQueue] = useState<Tile[]>([]);
  const [zones, setZones] = useState<ZoneSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);
  const [notes, setNotes] = useState("");
  const [msg, setMsg] = useState<string | null>(null);

  useEffect(() => {
    async function fetchQueue() {
      setLoading(true);
      setSelectedIdx(null);
      try {
        const [tiles, zs] = await Promise.all([getTiles({ escalation_bucket: "needs_review" }), getZones()]);
        const sorted = [...tiles].sort(
          (a, b) => (Number(b.survivor_priority_score) || 0) - (Number(a.survivor_priority_score) || 0)
        );
        setQueue(sorted);
        setZones(zs);
        if (sorted.length > 0) setSelectedIdx(0);
      } finally {
        setLoading(false);
      }
    }
    fetchQueue();
  }, [datasetId]);

  const zonesInReview = zones.filter((z) => z.escalation_needs_review > 0);
  const row = selectedIdx !== null ? queue[selectedIdx] : null;

  const logAction = async (eventType: string, decision: string) => {
    if (!row) return;
    setMsg(null);
    try {
      await postAuditEvent({
        event_type: eventType,
        human_decision: decision,
        filename: row.filename,
        zone_id: row.zone_id,
        damage_probability: row.damage_probability,
        threshold: 0.5,
        model_version: undefined,
        priority: row.priority,
        notes,
      });
      setMsg(decision === "verified" ? "Verification logged." : "Dismissal logged.");
    } catch (e) {
      setMsg(e instanceof Error ? `Failed: ${e.message}` : "Failed to log action");
    }
  };

  if (loading) return <div className="text-muted">Loading review queue…</div>;

  return (
    <div>
      <header className="page-header">
        <h1>Review Queue</h1>
        <p className="text-muted mt-1">Mid-confidence tiles escalated for human verification, highest survivor priority first.</p>
      </header>

      <section className="section">
        <div className="stat-label">Awaiting review</div>
        <div className="stat-value">{queue.length.toLocaleString()}</div>
      </section>

      {zonesInReview.length > 0 && (
        <section className="section">
          <div className="eyebrow mb-2">Zones with pending tiles</div>
          <div className="table-scroll" style={{ maxWidth: 640 }}>
            <table className="table">
              <thead>
                <tr>
                  <th>Zone</th>
                  <th>Tiles</th>
                  <th>In review</th>
                  <th>Avg P(damage)</th>
                </tr>
              </thead>
              <tbody>
                {zonesInReview.map((z) => (
                  <tr key={z.zone_id}>
                    <td>{z.zone_id}</td>
                    <td>{z.tile_count}</td>
                    <td>{z.escalation_needs_review}</td>
                    <td>{(z.avg_damage_probability * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {queue.length === 0 ? (
        <p className="text-muted">No tiles currently need human review.</p>
      ) : (
        <section className="section">
          <div className="eyebrow mb-2">Pending cases</div>
          <Select
            ariaLabel="Pending review case"
            style={{ maxWidth: 640, marginBottom: 24 }}
            value={String(selectedIdx ?? 0)}
            onChange={(v) => { setSelectedIdx(Number(v)); setMsg(null); setNotes(""); }}
            options={queue.map((t, i) => ({
              value: String(i),
              label: `Case ${i + 1}: ${t.filename}`,
              hint: `P(damage) ${(t.damage_probability * 100).toFixed(0)}%`
                + (typeof t.survivor_priority_score === "number"
                  ? ` · priority ${(t.survivor_priority_score * 100).toFixed(0)}%` : ""),
            }))}
          />

          {row && (
            <div className="grid grid-2" style={{ maxWidth: 880 }}>
              <div>
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={imageUrl(row.filename)} alt={row.filename} style={{ width: "100%", border: "1px solid var(--border)", display: "block" }} />
                <button
                  className="btn btn-ghost mt-2"
                  onClick={() => router.push(`/tile?filename=${encodeURIComponent(row.filename)}&zone=${row.zone_id ?? ""}`)}
                >
                  Open full tile analysis
                </button>
              </div>
              <div>
                <table className="table mb-2">
                  <tbody>
                    <tr><td className="text-muted">Damage probability</td><td className="font-medium">{(row.damage_probability * 100).toFixed(1)}%</td></tr>
                    <tr><td className="text-muted">Confidence</td><td className="font-medium">{(row.confidence * 100).toFixed(1)}%</td></tr>
                    {typeof row.survivor_priority_score === "number" && (
                      <tr><td className="text-muted">Survivor priority</td><td className="font-medium">{(row.survivor_priority_score * 100).toFixed(1)}%</td></tr>
                    )}
                    <tr><td className="text-muted">Disagreement</td><td>{(row.disagreement_level || "—").replace(/_/g, " ").toLowerCase()} (std {(row.disagreement_std ?? 0).toFixed(3)})</td></tr>
                    <tr><td className="text-muted">Zone</td><td>{row.zone_id !== null && row.zone_id !== -1 ? row.zone_id : "Unclustered"}</td></tr>
                    <tr><td className="text-muted">Coordinates</td><td className="mono">{row.longitude.toFixed(4)}, {row.latitude.toFixed(4)}</td></tr>
                  </tbody>
                </table>

                <textarea
                  placeholder="Reviewer notes" value={notes} onChange={(e) => setNotes(e.target.value)}
                  style={{ width: "100%", minHeight: 80, marginBottom: 16, display: "block" }}
                />
                <div className="flex gap-1">
                  <button className="btn btn-primary" onClick={() => logAction("human_verify", "verified")}>Verify damage</button>
                  <button className="btn btn-ghost" onClick={() => logAction("human_dismiss", "dismissed")}>Dismiss</button>
                </div>
                {msg && <p className="text-muted mt-2">{msg}</p>}
              </div>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
