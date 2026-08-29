"use client";

import { useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { runBatchAssessment, BatchManifestTotals } from "@/lib/api";
import { useDataset } from "@/lib/dataset-context";

const ACCEPTED = ".jpg,.jpeg,.png,.bmp,.tif,.tiff,.webp,.zip";

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export default function BatchPage() {
  const router = useRouter();
  const { setDatasetId, refreshDatasets } = useDataset();
  const [files, setFiles] = useState<File[]>([]);
  const [incidentName, setIncidentName] = useState("");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<{
    totals: BatchManifestTotals | null;
    filename: string;
    url: string;
    datasetId: string | null;
    datasetName: string | null;
  } | null>(null);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const addFiles = (incoming: FileList | null) => {
    if (!incoming?.length) return;
    setFiles((prev) => {
      const seen = new Set(prev.map((f) => `${f.name}:${f.size}`));
      const next = [...prev];
      Array.from(incoming).forEach((f) => {
        if (!seen.has(`${f.name}:${f.size}`)) next.push(f);
      });
      return next;
    });
    setError(null);
  };

  const reset = () => {
    if (result) URL.revokeObjectURL(result.url);
    setFiles([]);
    setResult(null);
    setError(null);
    if (inputRef.current) inputRef.current.value = "";
  };

  const run = async () => {
    setRunning(true);
    setError(null);
    if (result) URL.revokeObjectURL(result.url);
    setResult(null);
    try {
      const res = await runBatchAssessment({
        files,
        incidentName: incidentName.trim() || undefined,
        datasetName: incidentName.trim() || undefined,
      });
      setResult({
        totals: res.totals,
        filename: res.filename,
        url: URL.createObjectURL(res.blob),
        datasetId: res.datasetId,
        datasetName: res.datasetName,
      });
      if (res.datasetId) await refreshDatasets();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Batch assessment failed");
    } finally {
      setRunning(false);
    }
  };

  const viewInDashboard = () => {
    if (!result?.datasetId) return;
    setDatasetId(result.datasetId);
    router.push("/");
  };

  const totalBytes = files.reduce((sum, f) => sum + f.size, 0);

  return (
    <div>
      <header className="page-header">
        <h1>Batch Assessment</h1>
        <p className="text-muted mt-1">
          Assess any set of images — from this dataset or any other. Upload individual files or a zip;
          results come back as one archive of per-zone reports and explainability artifacts, and are also
          saved as a browsable dataset you can switch to from the sidebar.
        </p>
      </header>

      <section className="section">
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
          <div className="font-medium">Drop images or a zip archive here</div>
          <div className="text-sm text-muted mt-1">
            Any dataset. Images without coordinates in their filename are still assessed and reported as location unknown.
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

        <div className="mt-3" style={{ maxWidth: 420 }}>
          <label className="text-sm text-muted" htmlFor="incident-name">Incident name (optional)</label>
          <input
            id="incident-name"
            type="text"
            value={incidentName}
            onChange={(e) => setIncidentName(e.target.value)}
            placeholder="e.g. Cyclone Remal 2024"
            style={{ width: "100%", marginTop: 8, display: "block" }}
          />
        </div>

        <button className="btn btn-primary mt-3" disabled={files.length === 0 || running} onClick={run}>
          {running ? "Assessing — this runs the full ensemble on every image…" : "Run batch assessment"}
        </button>
        {running && (
          <p className="text-sm text-muted mt-2">
            Each image goes through five models, Grad-CAM, and the reconstruction diff. Large batches take a while.
          </p>
        )}
        {error && <p className="text-accent mt-2">{error}</p>}
      </section>

      {result && (
        <section className="section">
          <hr className="section-rule" />
          <div className="eyebrow mb-2">Result</div>
          {result.totals && (
            <div className="grid grid-4 mb-3">
              <div>
                <div className="stat-label">Images assessed</div>
                <div className="stat-value-sm">{result.totals.total_images_assessed.toLocaleString()}</div>
              </div>
              <div>
                <div className="stat-label">Flagged damage</div>
                <div className="stat-value-sm text-accent">{result.totals.predicted_damage_count.toLocaleString()}</div>
              </div>
              <div>
                <div className="stat-label">Zones formed</div>
                <div className="stat-value-sm">{result.totals.num_spatial_clusters.toLocaleString()}</div>
              </div>
              <div>
                <div className="stat-label">Location unknown</div>
                <div className="stat-value-sm">{result.totals.ungeolocated_count.toLocaleString()}</div>
              </div>
            </div>
          )}
          <p className="text-muted mb-2" style={{ maxWidth: 720 }}>
            The archive contains a per-zone PDF report, per-tile original / Grad-CAM / reconstruction-diff
            images grouped by zone, zone and tile summary tables, and a top-level manifest.
          </p>
          {result.datasetId && (
            <p className="text-muted mb-2" style={{ maxWidth: 720 }}>
              Also saved as dataset <span className="font-medium">{result.datasetName || result.datasetId}</span> —
              browse it in the Dashboard, Zones, Tile Analysis, and Review Queue exactly like Harvey, via the
              dataset picker in the sidebar.
            </p>
          )}
          <div className="flex gap-1">
            <a className="btn btn-primary" href={result.url} download={result.filename}>Download archive</a>
            {result.datasetId && (
              <button className="btn btn-primary" onClick={viewInDashboard}>View in Dashboard</button>
            )}
            <button className="btn btn-ghost" onClick={reset}>Start another batch</button>
          </div>
        </section>
      )}
    </div>
  );
}
