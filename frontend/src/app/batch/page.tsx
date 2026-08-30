"use client";

import { useRef, useState } from "react";
import { liveAssessBatch, LiveBatchResponse } from "@/lib/api";

const ACCEPTED = ".jpg,.jpeg,.png";
const MAX_FILES = 40;

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function escalationLabel(bucket?: string) {
  if (bucket === "auto_confirm") return "Auto-confirm";
  if (bucket === "needs_review") return "Needs review";
  if (bucket === "clear") return "Clear";
  return bucket || "—";
}

export default function BatchPage() {
  const [files, setFiles] = useState<File[]>([]);
  const [threshold, setThreshold] = useState(0.5);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<LiveBatchResponse | null>(null);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const addFiles = (incoming: FileList | null) => {
    if (!incoming?.length) return;
    setFiles((prev) => {
      const seen = new Set(prev.map((f) => `${f.name}:${f.size}`));
      const next = [...prev];
      Array.from(incoming).forEach((f) => {
        if (!seen.has(`${f.name}:${f.size}`) && next.length < MAX_FILES) next.push(f);
      });
      return next;
    });
    setError(null);
  };

  const reset = () => {
    setFiles([]);
    setResult(null);
    setError(null);
    if (inputRef.current) inputRef.current.value = "";
  };

  const run = async () => {
    setRunning(true);
    setError(null);
    setResult(null);
    try {
      const res = await liveAssessBatch(files, threshold);
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Batch assessment failed");
    } finally {
      setRunning(false);
    }
  };

  const totalBytes = files.reduce((sum, f) => sum + f.size, 0);
  const damageCount = result?.tiles.filter((t) => t.prediction === "damage").length ?? 0;

  return (
    <div>
      <header className="page-header">
        <h1>Batch Assessment</h1>
        <p className="text-muted mt-1">
          Runs the live three-model ensemble (ConvNeXt, ResNet-50+RSP, EfficientNet) on every
          uploaded image and clusters flagged tiles into zones.
        </p>
      </header>

      <section className="section">
        <div className="mark mb-2" style={{ maxWidth: 720 }}>
          <p className="text-sm text-muted">
            This runs live on Vercel, so keep it small: {MAX_FILES} images max, and the whole
            upload has to fit in ~4MB (Vercel Functions cap request bodies there). Grad-CAM and
            the reconstruction diff aren&apos;t computed per-tile here — open a result in Tile
            Analysis for those.
          </p>
        </div>

        <div className="eyebrow mb-2">Input</div>
        <div
          className={`dropzone${dragging ? " dragging" : ""}`}
          onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => { e.preventDefault(); setDragging(false); addFiles(e.dataTransfer.files); }}
          onClick={() => inputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); inputRef.current?.click(); } }}
        >
          <div className="font-medium">Drop images here</div>
          <div className="text-sm text-muted mt-1">
            JPEG/PNG. Filenames like <span className="mono">lon_lat.jpeg</span> get geolocated
            and clustered into zones; others are still assessed, just shown as location unknown.
          </div>
          <input
            ref={inputRef}
            type="file"
            multiple
            accept={ACCEPTED}
            onChange={(e) => addFiles(e.target.files)}
            style={{ display: "none" }}
          />
        </div>

        {files.length > 0 && (
          <div className="mt-2">
            <div className="flex justify-between items-baseline mb-1" style={{ maxWidth: 640 }}>
              <span className="text-sm text-muted">
                {files.length} file{files.length === 1 ? "" : "s"} · {formatBytes(totalBytes)}
              </span>
              <button className="btn btn-ghost text-sm" onClick={reset} disabled={running}>Clear</button>
            </div>
            <div className="table-scroll" style={{ maxWidth: 640, maxHeight: 200, overflowY: "auto" }}>
              <table className="table text-sm">
                <tbody>
                  {files.map((f) => (
                    <tr key={`${f.name}:${f.size}`}>
                      <td>{f.name}</td>
                      <td className="text-muted" style={{ textAlign: "right" }}>{formatBytes(f.size)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        <div className="mt-3" style={{ maxWidth: 400 }}>
          <div className="text-sm text-muted mb-1">Decision threshold {threshold.toFixed(2)}</div>
          <input
            type="range" min={0.1} max={0.9} step={0.05} value={threshold}
            onChange={(e) => setThreshold(Number(e.target.value))}
            style={{ display: "block", width: "100%" }}
          />
        </div>

        <button className="btn btn-primary mt-3" disabled={files.length === 0 || running} onClick={run}>
          {running ? "Assessing — running the ensemble on every image…" : "Run batch assessment"}
        </button>
        {error && <p className="text-accent mt-2">{error}</p>}
      </section>

      {result && (
        <section className="section">
          <hr className="section-rule" />
          <div className="eyebrow mb-2">Result</div>
          <div className="grid grid-4 mb-3">
            <div>
              <div className="stat-label">Images assessed</div>
              <div className="stat-value-sm">{result.tiles.length}</div>
            </div>
            <div>
              <div className="stat-label">Flagged damage</div>
              <div className="stat-value-sm text-accent">{damageCount}</div>
            </div>
            <div>
              <div className="stat-label">Zones formed</div>
              <div className="stat-value-sm">{result.zones.length}</div>
            </div>
            <div>
              <div className="stat-label">Location unknown</div>
              <div className="stat-value-sm">{result.tiles.filter((t) => t.longitude == null).length}</div>
            </div>
          </div>

          {result.zones.length > 0 && (
            <div className="mb-3">
              <div className="eyebrow mb-2">Zones</div>
              <div className="table-scroll" style={{ maxWidth: 720 }}>
                <table className="table text-sm">
                  <thead>
                    <tr>
                      <th>Zone</th>
                      <th>Tiles</th>
                      <th>Damaged</th>
                      <th>Avg P(damage)</th>
                      <th>Centroid</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.zones.map((z) => (
                      <tr key={z.zone_id}>
                        <td>{z.zone_id}</td>
                        <td>{z.tile_count}</td>
                        <td>{z.damage_count}</td>
                        <td>{(z.avg_damage_probability * 100).toFixed(1)}%</td>
                        <td className="mono">{z.centroid_lat.toFixed(3)}, {z.centroid_lon.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          <div className="eyebrow mb-2">Tiles</div>
          <div className="table-scroll" style={{ maxWidth: 880 }}>
            <table className="table text-sm">
              <thead>
                <tr>
                  <th>Filename</th>
                  <th>P(damage)</th>
                  <th>Priority</th>
                  <th>Escalation</th>
                  <th>Zone</th>
                </tr>
              </thead>
              <tbody>
                {result.tiles.map((t) => (
                  <tr key={t.filename}>
                    <td className="mono">{t.filename}</td>
                    <td>{(t.damage_probability * 100).toFixed(1)}%</td>
                    <td>
                      <span className={t.priority === "HIGH" ? "dot dot-high" : t.priority === "MEDIUM" ? "dot dot-mid" : "dot dot-low"} />
                      {t.priority}
                    </td>
                    <td>{escalationLabel(t.escalation_bucket)}</td>
                    <td>{t.zone_id >= 0 ? t.zone_id : "Unclustered"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
