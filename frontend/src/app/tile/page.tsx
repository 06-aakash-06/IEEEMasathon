"use client";

import { useEffect, useRef, useState, Suspense } from "react";
import { useSearchParams } from "next/navigation";
import {
  getTiles, getPrecomputedAssessment, liveAssessTile, postAuditEvent, imageUrl,
  Tile, PrecomputedAssessment, LiveAssessmentResult,
} from "@/lib/api";
import { useDataset } from "@/lib/dataset-context";
import Select from "@/components/Select";

type AnyAssessment = PrecomputedAssessment | LiveAssessmentResult;

function priorityDotClass(priority?: string) {
  if (priority === "HIGH") return "dot dot-high";
  if (priority === "MEDIUM") return "dot dot-mid";
  return "dot dot-low";
}

function levelDotClass(level?: string) {
  if (level === "HIGH" || level === "STABLE" || level === "HIGH_AGREEMENT") return "dot dot-low";
  if (level === "MEDIUM" || level === "MODERATE") return "dot dot-mid";
  return "dot dot-high";
}

const ACTION_LABELS: Record<string, string> = {
  NONE: "No action needed",
  REQUEST_HIGHER_RES_PASS: "Request higher-resolution satellite pass",
  DISPATCH_DRONE: "Dispatch drone for ground-truth confirmation",
};

function TileContent() {
  const searchParams = useSearchParams();
  const initialFilename = searchParams.get("filename");
  const { datasetId } = useDataset();

  const [batchTiles, setBatchTiles] = useState<Tile[]>([]);
  const [mode, setMode] = useState<"batch" | "upload">("batch");
  const [filename, setFilename] = useState<string>(initialFilename || "");
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadPreview, setUploadPreview] = useState<string | null>(null);
  const [threshold, setThreshold] = useState(0.5);
  const [running, setRunning] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnyAssessment | null>(null);
  const [notes, setNotes] = useState("");
  const [actionMsg, setActionMsg] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    getTiles().then(setBatchTiles).catch(() => setBatchTiles([]));
  }, [datasetId]);

  // Batch mode: load the precomputed result as soon as a tile is picked.
  useEffect(() => {
    if (mode !== "batch" || !filename) return;
    let active = true;
    setLoading(true);
    setError(null);
    setActionMsg(null);
    getPrecomputedAssessment(filename)
      .then((r) => { if (active) setResult(r); })
      .catch((e) => { if (active) setError(e instanceof Error ? e.message : "Failed to load precomputed result"); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [mode, filename]);

  const previewImage = mode === "batch" ? (filename ? imageUrl(filename) : null) : uploadPreview;

  const handleUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setUploadFile(f);
    setUploadPreview(URL.createObjectURL(f));
    setResult(null);
    setError(null);
  };

  const runLiveAssessment = async () => {
    if (!uploadFile) return;
    setRunning(true);
    setError(null);
    setResult(null);
    setActionMsg(null);
    try {
      const res = await liveAssessTile(uploadFile, threshold);
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Live assessment failed");
    } finally {
      setRunning(false);
    }
  };

  const logAction = async (eventType: string, decision: string) => {
    if (!result) return;
    try {
      await postAuditEvent({
        event_type: eventType,
        human_decision: decision,
        filename: result.filename,
        zone_id: result.zone_id,
        damage_probability: result.damage_probability,
        threshold: result.threshold_used,
        model_version: result.model_version,
        priority: result.priority,
        notes,
      });
      setActionMsg(`Logged: ${decision.replace(/_/g, " ")} (saved in this browser).`);
    } catch (e) {
      setActionMsg(e instanceof Error ? `Failed to log: ${e.message}` : "Failed to log action");
    }
  };

  const gradcamCount = result ? Object.keys(result.gradcam_overlays).length : 0;

  return (
    <div>
      <header className="page-header">
        <h1>Tile Analysis</h1>
        <p className="text-muted mt-1">
          Browse a precomputed result from the demo batch, or upload an image to run the live
          three-model ensemble with explainability.
        </p>
      </header>

      <section className="section">
        <div className="eyebrow mb-2">Input</div>
        <div className="flex gap-1 mb-2">
          <button
            className={`btn ${mode === "batch" ? "btn-primary" : "btn-ghost"}`}
            onClick={() => { setMode("batch"); setResult(null); setError(null); }}
          >
            From scanned batch
          </button>
          <button
            className={`btn ${mode === "upload" ? "btn-primary" : "btn-ghost"}`}
            onClick={() => { setMode("upload"); setResult(null); setError(null); }}
          >
            Upload image (live)
          </button>
        </div>

        {mode === "batch" ? (
          <>
            <p className="text-sm text-faint mb-2">Precomputed by the offline pipeline for this demo dataset.</p>
            {batchTiles.length === 0 ? (
              <p className="text-muted">No scanned batch available.</p>
            ) : (
              <Select
                ariaLabel="Select a tile from the scanned batch"
                placeholder="Select a tile"
                style={{ maxWidth: 560 }}
                value={filename}
                onChange={setFilename}
                options={batchTiles.map((t) => ({
                  value: t.filename,
                  label: t.filename,
                  hint: t.prediction.replace(/_/g, " "),
                }))}
              />
            )}
          </>
        ) : (
          <>
            <p className="text-sm text-faint mb-2">
              Runs live on Vercel: ConvNeXt + ResNet-50+RSP + EfficientNet, Grad-CAM, and the
              reconstruction-diff autoencoder. Takes a few seconds.
            </p>
            <input ref={fileInputRef} type="file" accept="image/jpeg,image/png" onChange={handleUpload} />
          </>
        )}

        {previewImage && (
          // eslint-disable-next-line @next/next/no-img-element
          <img src={previewImage} alt="Selected tile" style={{ width: 240, marginTop: 16, border: "1px solid var(--border)", display: "block" }} />
        )}

        {mode === "upload" && (
          <>
            <div className="mt-2" style={{ maxWidth: 400 }}>
              <div className="text-sm text-muted mb-1">Decision threshold {threshold.toFixed(2)}</div>
              <input
                type="range" min={0.1} max={0.9} step={0.05} value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                style={{ display: "block", width: "100%" }}
              />
            </div>
            <button className="btn btn-primary mt-2" disabled={!uploadFile || running} onClick={runLiveAssessment}>
              {running ? "Running live five-model assessment…" : "Run live assessment"}
            </button>
          </>
        )}

        {loading && <p className="text-muted mt-2">Loading precomputed result…</p>}
        {error && <p className="text-accent mt-2">{error}</p>}
      </section>

      {result && (
        <>
          <section className="section">
            <hr className="section-rule" />
            <div className="flex justify-between items-baseline mb-2">
              <div>
                {result.prediction === "damage" ? (
                  <div className="stat-value text-accent">Damage · {(result.damage_probability * 100).toFixed(1)}%</div>
                ) : (
                  <div className="stat-value">No damage · {((1 - result.damage_probability) * 100).toFixed(1)}%</div>
                )}
              </div>
              <div style={{ textAlign: "right" }}>
                <div>
                  <span className={priorityDotClass(result.priority)} />
                  <span className="font-medium">{result.priority} priority</span>
                </div>
                <div className="text-sm text-muted mt-1">{result.escalation_bucket.replace(/_/g, " ")}</div>
              </div>
            </div>
            <p className="text-sm text-muted mb-2">
              Consensus {result.disagreement.agreement_level.replace(/_/g, " ").toLowerCase()} (std{" "}
              {result.disagreement.disagreement_std.toFixed(3)}) · model version{" "}
              <span className="mono">{result.model_version}</span>
            </p>
            <div className="grid grid-2" style={{ maxWidth: 560 }}>
              <div>
                <div className="stat-label">Survivor priority</div>
                <div className="stat-value-sm">{(result.survivor_priority_score * 100).toFixed(1)}%</div>
              </div>
              <div>
                <div className="stat-label">Reliability</div>
                <div className="stat-value-sm">
                  {(result.reliability.reliability_score * 100).toFixed(0)}%
                  <span className="text-sm text-muted"> {result.reliability.reliability_label.toLowerCase()}</span>
                </div>
              </div>
            </div>
          </section>

          <section className="section">
            <div className="eyebrow mb-2">Model breakdown</div>
            <div style={{ maxWidth: 560 }}>
              {Object.entries(result.model_predictions).map(([model, prob]) => (
                <div key={model} className="mb-2">
                  <div className="flex justify-between text-sm mb-1">
                    <span>{model}</span>
                    <span className="font-medium">{(prob * 100).toFixed(1)}%</span>
                  </div>
                  <div className="bar-track">
                    <div className={`bar-fill ${prob >= 0.5 ? "high" : ""}`} style={{ width: `${prob * 100}%` }} />
                  </div>
                </div>
              ))}
            </div>
          </section>

          <section className="section">
            <div className="eyebrow mb-2">Grad-CAM · decision attribution</div>
            <p className="text-muted mb-2" style={{ maxWidth: 720 }}>
              Which pixels drove each model&apos;s classification.
            </p>
            {gradcamCount === 0 ? (
              <p className="text-muted">
                Grad-CAM is only generated for live assessments — switch to &quot;Upload image (live)&quot; to see it.
              </p>
            ) : (
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(200px, 240px))", gap: 24 }}>
                {Object.entries(result.gradcam_overlays).map(([model, overlay]) => (
                  <div key={model}>
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img src={overlay} alt={`Grad-CAM ${model}`} style={{ width: "100%", border: "1px solid var(--border)", display: "block" }} />
                    <div className="text-sm text-muted mt-1">
                      {model}{model === result.gradcam_source_model ? " · primary" : ""}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>

          <section className="section">
            <div className="eyebrow mb-2">Reconstruction diff · counterfactual</div>
            {result.reconstruction ? (
              <>
                <p className="text-muted mb-2" style={{ maxWidth: 720 }}>
                  An autoencoder trained only on undamaged tiles rebuilds this scene as it would
                  expect an intact one to look. The residual is what it could not account for — not a
                  second prediction, and it does not affect the probability above.
                </p>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(180px, 220px))", gap: 24 }}>
                  {([
                    ["Observed tile", result.reconstruction.original],
                    ["Expected undamaged", result.reconstruction.reconstruction],
                    ["Structural residual", result.reconstruction.error_overlay],
                  ] as const).map(([caption, src]) => (
                    <div key={caption}>
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img src={src} alt={caption} style={{ width: "100%", border: "1px solid var(--border)", display: "block" }} />
                      <div className="text-sm text-muted mt-1">{caption}</div>
                    </div>
                  ))}
                </div>
                <div className="grid grid-3 mt-3" style={{ maxWidth: 560 }}>
                  <div>
                    <div className="stat-label">Mean residual</div>
                    <div className="text-lg font-medium">{(result.reconstruction.mean_error * 100).toFixed(1)}%</div>
                  </div>
                  <div>
                    <div className="stat-label">Peak residual</div>
                    <div className="text-lg font-medium">{(result.reconstruction.max_error * 100).toFixed(1)}%</div>
                  </div>
                  <div>
                    <div className="stat-label">Area unexplained</div>
                    <div className="text-lg font-medium">{(result.reconstruction.damage_area_fraction * 100).toFixed(1)}%</div>
                  </div>
                </div>
              </>
            ) : (
              <p className="text-muted">
                Only generated for live assessments — switch to &quot;Upload image (live)&quot; to see it.
              </p>
            )}
          </section>

          <section className="section">
            <div className="eyebrow mb-2">Uncertainty</div>
            <div className="grid grid-3">
              <div>
                <h3 className="mb-1">RemoteCLIP similarity</h3>
                {result.remoteclip_similarity ? (
                  <>
                    <div>
                      <span className={levelDotClass(result.remoteclip_similarity.similarity_level)} />
                      <span className="font-medium">{result.remoteclip_similarity.similarity_level.toLowerCase()}</span>
                    </div>
                    <p className="text-sm text-muted mt-1">
                      Margin {result.remoteclip_similarity.margin.toFixed(3)}
                    </p>
                  </>
                ) : (
                  <p className="text-sm text-muted">Unavailable (weights or centroids not loaded).</p>
                )}
              </div>
              <div>
                <h3 className="mb-1">Prediction variance</h3>
                <div>
                  <span className={levelDotClass(result.disagreement.agreement_level)} />
                  <span className="font-medium">{result.disagreement.agreement_level.replace(/_/g, " ").toLowerCase()}</span>
                </div>
                <p className="text-sm text-muted mt-1">Ensemble std dev {result.disagreement.disagreement_std.toFixed(3)}</p>
              </div>
              <div>
                <h3 className="mb-1">Grad-CAM stability</h3>
                {result.gradcam_stability ? (
                  <>
                    <div>
                      <span className={levelDotClass(result.gradcam_stability.agreement_level)} />
                      <span className="font-medium">{result.gradcam_stability.agreement_level.toLowerCase()}</span>
                    </div>
                    <p className="text-sm text-muted mt-1">
                      Similarity under perturbation {(result.gradcam_stability.stability * 100).toFixed(0)}%
                    </p>
                  </>
                ) : (
                  <p className="text-sm text-muted">
                    Only computed for live assessments — switch to &quot;Upload image (live)&quot; to see it.
                  </p>
                )}
              </div>
            </div>
          </section>

          <section className="section">
            <div className="eyebrow mb-2">Active sensing</div>
            <div className="mb-1">
              <span className={priorityDotClass(result.active_sensing.urgency)} />
              <span className="font-medium">
                {ACTION_LABELS[result.active_sensing.recommended_action] || result.active_sensing.recommended_action}
              </span>
              <span className="text-muted"> · {result.active_sensing.urgency.toLowerCase()} urgency</span>
            </div>
            <ul style={{ paddingLeft: 20 }}>
              {result.active_sensing.reasons.map((r, i) => (
                <li key={i} className="text-sm text-muted">{r}</li>
              ))}
            </ul>
          </section>

          <section className="section">
            <div className="eyebrow mb-2">Reviewer action</div>
            <input
              type="text" placeholder="Observations (optional)" value={notes}
              onChange={(e) => setNotes(e.target.value)}
              style={{ width: "100%", maxWidth: 560, marginBottom: 16, display: "block" }}
            />
            <div className="flex gap-1">
              <button className="btn btn-primary" onClick={() => logAction("human_confirm", "confirmed_damage")}>Confirm damage</button>
              <button className="btn btn-ghost" onClick={() => logAction("human_flag", "flagged_for_review")}>Flag for review</button>
              <button className="btn btn-ghost" onClick={() => logAction("human_clear", "cleared")}>Clear</button>
            </div>
            {actionMsg && <p className="text-muted mt-2">{actionMsg}</p>}
          </section>
        </>
      )}
    </div>
  );
}

export default function TilePage() {
  return (
    <Suspense fallback={<div className="text-muted">Loading…</div>}>
      <TileContent />
    </Suspense>
  );
}
