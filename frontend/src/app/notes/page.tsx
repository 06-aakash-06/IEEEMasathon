"use client";

import { useEffect, useMemo, useState } from "react";
import { getModelStatus, getAudit, getModelAudit, ModelStatus, AuditRecord, ModelAuditResponse } from "@/lib/api";
import { useDataset } from "@/lib/dataset-context";
import Select from "@/components/Select";

const ACTIVE_STATES = new Set(["fine_tuned", "frozen_head_fitted", "zero_shot"]);
const DEGRADED_STATES = new Set(["pretrained_only", "head_missing", "random_init"]);

function stateDotClass(state: string) {
  if (ACTIVE_STATES.has(state)) return "dot dot-low";
  if (DEGRADED_STATES.has(state)) return "dot dot-mid";
  if (state === "error" || state === "fallback") return "dot dot-high";
  return "dot dot-low";
}

export default function NotesPage() {
  const { datasetId } = useDataset();
  const [status, setStatus] = useState<ModelStatus | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [audit, setAudit] = useState<AuditRecord[]>([]);
  const [filter, setFilter] = useState("All");
  const [loading, setLoading] = useState(true);
  const [modelAudit, setModelAudit] = useState<ModelAuditResponse | null>(null);

  useEffect(() => {
    Promise.all([
      getModelStatus().catch((e) => { setStatusError(e.message); return null; }),
      getAudit(),
      getModelAudit().catch((e) => ({ has_data: false, reason: e instanceof Error ? e.message : "Model audit unavailable" } as ModelAuditResponse)),
    ]).then(([s, a, ma]) => {
      setStatus(s);
      setAudit(a);
      setModelAudit(ma);
      setLoading(false);
    });
  }, [datasetId]);

  const downloadAuditCsv = () => {
    const header = ["timestamp", "event_type", "filename", "zone_id", "damage_probability", "threshold", "model_version", "priority", "human_decision", "notes"];
    const rows = audit.map((a) => header.map((h) => String((a as unknown as Record<string, unknown>)[h] ?? "")));
    const csv = [header, ...rows].map((r) => r.map((c) => `"${c.replace(/"/g, '""')}"`).join(",")).join("\n");
    const blob = new Blob([csv], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "audit_log.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  const eventTypes = useMemo(() => ["All", ...Array.from(new Set(audit.map((a) => a.event_type))).sort()], [audit]);
  const filtered = filter === "All" ? audit : audit.filter((a) => a.event_type === filter);
  const humanEvents = filtered.filter((a) => a.event_type.startsWith("human_"));

  if (loading) return <div className="text-muted">Loading model notes…</div>;

  return (
    <div>
      <header className="page-header">
        <h1>Model Notes</h1>
        <p className="text-muted mt-1">Ensemble configuration, model self-audit, and the full decision audit trail.</p>
      </header>

      <section className="section">
        <div className="eyebrow mb-2">Ensemble members</div>
        {statusError ? (
          <p className="text-accent">{statusError}</p>
        ) : status ? (
          <>
            <div className="table-scroll">
              <table className="table">
                <thead>
                  <tr>
                    <th>Member</th>
                    <th>State</th>
                    <th>Detail</th>
                    <th>Val F1</th>
                    <th>Val recall</th>
                  </tr>
                </thead>
                <tbody>
                  {status.members.map((m) => (
                    <tr key={m.name}>
                      <td><span className={stateDotClass(m.state)} />{m.name}</td>
                      <td>{m.state.replace(/_/g, " ")}</td>
                      <td className="text-muted">{m.detail}</td>
                      <td>{m.val_f1 != null ? m.val_f1.toFixed(4) : "—"}</td>
                      <td>{m.val_recall != null ? m.val_recall.toFixed(4) : "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="text-sm text-muted mt-2">Model version <span className="mono">{status.model_version}</span></p>
          </>
        ) : (
          <p className="text-muted">Pipeline not loaded.</p>
        )}
      </section>

      {status && (
        <section className="section">
          <div className="eyebrow mb-2">Thresholds</div>
          <div className="grid grid-3" style={{ maxWidth: 640 }}>
            <div>
              <div className="stat-label">Classification</div>
              <div className="stat-value-sm">{status.classification_threshold}</div>
            </div>
            <div>
              <div className="stat-label">High priority at</div>
              <div className="stat-value-sm">{status.high_priority_threshold}</div>
            </div>
            <div>
              <div className="stat-label">Medium priority at</div>
              <div className="stat-value-sm">{status.medium_priority_threshold}</div>
            </div>
          </div>
          <p className="text-sm text-muted mt-2">
            Stacker <span className="mono">{status.stacker_type}</span> · calibration{" "}
            {status.calibration_enabled ? "enabled" : "disabled (no fitted stacker artifact found)"} · Grad-CAM{" "}
            {status.gradcam_models.join(", ") || "none"} · RemoteCLIP similarity{" "}
            {status.remoteclip_similarity_available ? "available" : "unavailable"}
          </p>
        </section>
      )}

      <section className="section">
        <div className="eyebrow mb-2">Spurious-correlation audit</div>
        {modelAudit?.has_data ? (
          <>
            <div className={modelAudit.flagged ? "mark mark-mid" : "mark"} style={{ maxWidth: 720 }}>
              <p>{modelAudit.flag_message?.replace(/^[^\w]+\s*/, "")}</p>
            </div>
            <p className="text-sm text-muted mt-2">
              Sampled {modelAudit.n_sampled} damage-predicted tiles via {modelAudit.source_model} Grad-CAM ·{" "}
              {modelAudit.pct_border_heavy_tiles}% border-heavy (uniform baseline{" "}
              {((modelAudit.uniform_baseline_fraction || 0) * 100).toFixed(0)}%)
            </p>
            {modelAudit.flagged_tile_examples && modelAudit.flagged_tile_examples.length > 0 && (
              <p className="text-sm text-faint mt-1">Examples: {modelAudit.flagged_tile_examples.slice(0, 5).join(", ")}</p>
            )}
            <p className="text-sm text-faint mt-2">Precomputed offline for this demo bundle; re-running requires the local model service.</p>
          </>
        ) : (
          <p className="text-muted">{modelAudit?.reason || "Model audit unavailable."}</p>
        )}
      </section>

      <section className="section">
        <div className="eyebrow mb-2">Audit trail</div>
        {audit.length === 0 ? (
          <p className="text-muted">No audit events logged yet. Run an assessment or a review action to populate this trail.</p>
        ) : (
          <>
            <Select
              ariaLabel="Filter audit events by type"
              style={{ maxWidth: 280, marginBottom: 16 }}
              value={filter}
              onChange={setFilter}
              options={eventTypes.map((t) => ({ value: t, label: t }))}
            />

            <div className="table-scroll" style={{ maxHeight: 400, overflowY: "auto" }}>
              <table className="table text-sm">
                <thead>
                  <tr>
                    <th>Timestamp</th>
                    <th>Event</th>
                    <th>Filename</th>
                    <th>Zone</th>
                    <th>P(damage)</th>
                    <th>Priority</th>
                    <th>Decision</th>
                  </tr>
                </thead>
                <tbody>
                  {filtered.map((a, i) => (
                    <tr key={i}>
                      <td className="mono">{a.timestamp}</td>
                      <td>{a.event_type}</td>
                      <td>{a.filename || "—"}</td>
                      <td>{a.zone_id ?? "—"}</td>
                      <td>{a.damage_probability != null ? `${(a.damage_probability * 100).toFixed(1)}%` : "—"}</td>
                      <td>{a.priority || "—"}</td>
                      <td>{a.human_decision || "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <h3 className="mt-3 mb-2">Human corrections</h3>
            {humanEvents.length === 0 ? (
              <p className="text-muted text-sm">No human actions logged yet.</p>
            ) : (
              <div className="table-scroll">
                <table className="table text-sm">
                  <thead>
                    <tr>
                      <th>Timestamp</th>
                      <th>Event</th>
                      <th>Filename</th>
                      <th>Zone</th>
                      <th>Decision</th>
                      <th>Notes</th>
                    </tr>
                  </thead>
                  <tbody>
                    {humanEvents.map((a, i) => (
                      <tr key={i}>
                        <td className="mono">{a.timestamp}</td>
                        <td>{a.event_type}</td>
                        <td>{a.filename || "—"}</td>
                        <td>{a.zone_id ?? "—"}</td>
                        <td>{a.human_decision || "—"}</td>
                        <td>{a.notes || "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            <button className="btn btn-ghost mt-3" onClick={downloadAuditCsv}>Download audit log</button>
          </>
        )}
      </section>
    </div>
  );
}
