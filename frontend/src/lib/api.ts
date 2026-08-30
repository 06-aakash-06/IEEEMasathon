// Strata reads Hurricane Harvey (the built-in demo corpus) from a static snapshot bundled at
// build time (frontend/src/data/*.json, exported by scripts/export_static_frontend_data.py
// from the real 5-model ensemble's precomputed output) -- no backend needed to browse it.
// Two things run live, as real Vercel Python Functions (frontend/api/*.py):
//   - the situation-report narrative, via the Next.js route at /api/situation-report
//   - single-tile and small-batch assessment, via frontend/api/assess.py, which runs the
//     actual ConvNeXt/ResNet/EfficientNet ensemble + Grad-CAM + reconstruction-diff on
//     whatever image(s) you upload (see liveAssessTile / liveAssessBatch below)
import tilesData from "@/data/tiles.json";
import zonesData from "@/data/zones.json";
import dashboardMetricsData from "@/data/dashboard-metrics.json";
import stormTrackData from "@/data/storm-track.json";
import datasetsData from "@/data/datasets.json";
import modelStatusData from "@/data/model-status.json";
import modelAuditData from "@/data/model-audit.json";

// --- Active dataset -----------------------------------------------------
// This deployment ships one precomputed dataset (Harvey). The switcher plumbing is kept so
// the sidebar still works exactly like the live app, but nothing can add a second dataset
// here since that requires the live 5-model pipeline (see Batch Assessment page).
const DATASET_STORAGE_KEY = "activeDatasetId";
export const HARVEY_DATASET_ID = "harvey";

let activeDatasetId: string =
  typeof window !== "undefined"
    ? window.localStorage.getItem(DATASET_STORAGE_KEY) || HARVEY_DATASET_ID
    : HARVEY_DATASET_ID;

export function getActiveDatasetId(): string {
  return activeDatasetId;
}

export function setActiveDatasetId(id: string): void {
  activeDatasetId = id;
  if (typeof window !== "undefined") {
    window.localStorage.setItem(DATASET_STORAGE_KEY, id);
  }
}

export interface DatasetInfo {
  id: string;
  name: string;
  source: string;
  created_at: string;
  tile_count: number;
  zone_count: number;
  available: boolean;
}

export interface ModelPredictions {
  [model: string]: number;
}

export interface Disagreement {
  agreement_level: string;
  disagreement_std: number;
  [key: string]: unknown;
}

export interface StormWaypoint {
  datetime: string;
  lat: number;
  lon: number;
  wind_mph: number;
  cat: number;
  [key: string]: unknown;
}

export interface StormContext {
  storm_name: string;
  has_coordinates: boolean;
  distance_to_track_km: number | null;
  nearest_waypoint: StormWaypoint | null;
  contextual_wind_risk: string;
  disclaimer?: string;
}

export interface GradcamStability {
  stability: number;
  agreement_level: "STABLE" | "MODERATE" | "UNSTABLE";
  n_perturbations: number;
}

// Slimmer than the live pipeline's RemoteclipSimilarity: the precomputed batch CSV only
// carries the similarity level and margin, not the raw centroid distances.
export interface PrecomputedRemoteclipSimilarity {
  similarity_level: "HIGH" | "LOW";
  margin: number;
}

export interface ActiveSensing {
  recommended_action: "NONE" | "REQUEST_HIGHER_RES_PASS" | "DISPATCH_DRONE";
  urgency: "LOW" | "MEDIUM" | "HIGH";
  reasons: string[];
}

// Slimmer than the live pipeline's ReliabilityScore: no tier0/tier1 component breakdown in
// the precomputed batch CSV, just the final score + label.
export interface PrecomputedReliability {
  reliability_score: number;
  reliability_label: "LOW" | "MEDIUM" | "HIGH";
}

export interface ShelterCandidate {
  name: string;
  lat: number;
  lon: number;
  distance_km: number;
  bearing: string;
  tags: Record<string, string>;
}

export interface ShelterResponse {
  has_data: boolean;
  reason?: string;
  nearest?: ShelterCandidate;
  alternatives?: ShelterCandidate[];
  source?: string;
}

// A per-tile snapshot of what the live pipeline's /api/tiles/assess would have returned,
// built from the precomputed batch CSV. Grad-CAM overlays, the reconstruction diff, and the
// VLM explanation are only ever generated at live-inference time, so those come back empty —
// the tile page already renders an honest "unavailable" state for each when empty/null.
export interface PrecomputedAssessment {
  filename: string;
  prediction: string;
  damage_probability: number;
  confidence: number;
  model_predictions: ModelPredictions;
  disagreement: Disagreement;
  priority: string;
  priority_score: number;
  survivor_priority_score: number;
  escalation_bucket: string;
  requires_human_review: boolean;
  coordinates: [number, number] | null;
  storm_context: StormContext;
  gradcam_overlays: Record<string, string>;
  gradcam_source_model: string | null;
  gradcam_stability: GradcamStability | null;
  remoteclip_similarity: PrecomputedRemoteclipSimilarity | null;
  active_sensing: ActiveSensing;
  reliability: PrecomputedReliability;
  reconstruction: null;
  vlm_explanation: null;
  model_version: string;
  threshold_used: number;
  zone_id: number | null;
}

export interface Tile {
  filename: string;
  filepath: string;
  prediction: string;
  damage_probability: number;
  confidence: number;
  priority: string;
  priority_score: number;
  escalation_bucket: string;
  zone_id: number | null;
  longitude: number;
  latitude: number;
  disagreement_level?: string;
  disagreement_std?: number;
  storm_context?: StormContext;
  [key: string]: unknown;
}

export interface ZoneSummary {
  zone_id: number;
  tile_count: number;
  damage_count: number;
  avg_confidence: number;
  avg_damage_probability: number;
  centroid_lat: number;
  centroid_lon: number;
  escalation_auto_confirm: number;
  escalation_needs_review: number;
  escalation_clear: number;
  avg_survivor_priority: number | null;
  avg_reliability_score: number | null;
  shelter?: ShelterResponse;
  storm_context?: StormContext;
}

export interface ModelAuditResponse {
  has_data: boolean;
  reason?: string;
  source_model?: string;
  n_sampled?: number;
  uniform_baseline_fraction?: number;
  mean_border_energy_excess?: number;
  pct_border_heavy_tiles?: number;
  flagged?: boolean;
  flag_message?: string;
  flagged_tile_examples?: string[];
}

export interface AuditRecord {
  timestamp: string;
  event_type: string;
  filename: string | null;
  tile_id: string | null;
  zone_id: number | null;
  damage_probability: number | null;
  threshold: number | null;
  model_version: string | null;
  priority: string | null;
  human_decision: string | null;
  notes: string | null;
}

export interface ModelStatusMember {
  name: string;
  state: string;
  detail: string;
  val_f1: number | null;
  val_recall: number | null;
}

export interface ModelStatus {
  model_version: string;
  members: ModelStatusMember[];
  classification_threshold: number;
  high_priority_threshold: number;
  medium_priority_threshold: number;
  stacker_type: string;
  calibration_enabled: boolean;
  gradcam_models: string[];
  remoteclip_similarity_available: boolean;
}

export interface ReportResponse {
  low_bandwidth: boolean;
  report_text?: string;
  narrative?: string | null;
  narrative_unavailable_reason?: string | null;
  report_data?: Record<string, unknown>;
  llm_configured?: boolean;
  llm_model?: string;
  digests?: { zone_id: number; text: string }[];
}

const tiles = tilesData as unknown as Tile[];
const zones = zonesData as unknown as ZoneSummary[];

export function imageUrl(filename: string): string {
  return `/tiles/${encodeURIComponent(filename)}`;
}

export async function getDatasets(): Promise<DatasetInfo[]> {
  return datasetsData as unknown as DatasetInfo[];
}

export interface DashboardMetrics {
  error?: string;
  n_scanned: number;
  n_flagged: number;
  n_review: number;
  avg_conf: number;
  avg_survivor_priority: number;
}

export async function getDashboardMetrics(): Promise<DashboardMetrics> {
  return dashboardMetricsData as DashboardMetrics;
}

export async function getZones(): Promise<ZoneSummary[]> {
  return zones;
}

export async function getZone(zoneId: number): Promise<ZoneSummary> {
  const z = zones.find((zz) => zz.zone_id === zoneId);
  if (!z) throw new Error("Zone not found");
  return z;
}

export async function getZoneShelter(zoneId: number): Promise<ShelterResponse> {
  const z = zones.find((zz) => zz.zone_id === zoneId);
  return z?.shelter || { has_data: false, reason: "Shelter data unavailable." };
}

export async function getStormTrack(): Promise<StormWaypoint[]> {
  return stormTrackData as unknown as StormWaypoint[];
}

export async function getModelAudit(): Promise<ModelAuditResponse> {
  return modelAuditData as ModelAuditResponse;
}

// Stable unique identity for a tile. Filenames collide across class directories
// (the same coordinate exists under both damage/ and no_damage/), so filepath is
// the only safe React key / dedupe key.
export function tileKey(t: Pick<Tile, "filename" | "filepath">): string {
  return t.filepath || t.filename;
}

export async function getTiles(params?: { zone_id?: number; escalation_bucket?: string }): Promise<Tile[]> {
  let result = tiles;
  if (params?.zone_id !== undefined) result = result.filter((t) => t.zone_id === params.zone_id);
  if (params?.escalation_bucket) result = result.filter((t) => t.escalation_bucket === params.escalation_bucket);
  return result;
}

export async function getTile(filename: string): Promise<Tile> {
  const t = tiles.find((tt) => tt.filename === filename);
  if (!t) throw new Error("Tile not found");
  return t;
}

/** Builds the same shape /api/tiles/assess would have, from the precomputed batch row. */
export async function getPrecomputedAssessment(filename: string): Promise<PrecomputedAssessment> {
  const t = await getTile(filename);
  const urgency: ActiveSensing["urgency"] =
    t.priority === "HIGH" ? "HIGH" : t.priority === "MEDIUM" ? "MEDIUM" : "LOW";
  return {
    filename: t.filename,
    prediction: t.prediction,
    damage_probability: t.damage_probability,
    confidence: t.confidence,
    model_predictions: {
      convnext: t.model_convnext as number,
      resnet_rso: t.model_resnet_rso as number,
      efficientnet: t.model_efficientnet as number,
    },
    disagreement: {
      agreement_level: (t.disagreement_level as string) || "UNKNOWN",
      disagreement_std: (t.disagreement_std as number) ?? 0,
    },
    priority: t.priority,
    priority_score: t.priority_score,
    survivor_priority_score: t.survivor_priority_score as number,
    escalation_bucket: t.escalation_bucket,
    requires_human_review: !!t.requires_human_review,
    coordinates: t.longitude != null && t.latitude != null ? [t.longitude, t.latitude] : null,
    storm_context: t.storm_context || {
      storm_name: "Harvey", has_coordinates: false, distance_to_track_km: null,
      nearest_waypoint: null, contextual_wind_risk: "UNKNOWN",
    },
    gradcam_overlays: {},
    gradcam_source_model: null,
    gradcam_stability: null,
    remoteclip_similarity: t.remoteclip_similarity_level
      ? { similarity_level: t.remoteclip_similarity_level as "HIGH" | "LOW", margin: (t.remoteclip_margin as number) ?? 0 }
      : null,
    active_sensing: {
      recommended_action: (t.active_sensing_action as ActiveSensing["recommended_action"]) || "NONE",
      urgency,
      reasons: ["Recommendation precomputed offline by the 5-model ensemble for this demo dataset."],
    },
    reliability: {
      reliability_score: (t.reliability_score as number) ?? 0,
      reliability_label: (t.reliability_label as PrecomputedReliability["reliability_label"]) || "LOW",
    },
    reconstruction: null,
    vlm_explanation: null,
    model_version: modelStatusData.model_version,
    threshold_used: 0.5,
    zone_id: t.zone_id,
  };
}

// --- Local (browser-only) audit trail -------------------------------------------------
// There is no backend to persist reviewer actions on this deployment, so Confirm / Flag /
// Verify / Dismiss actions are logged to this browser's localStorage instead of a server
// audit log. It is fully interactive (Model Notes still renders a live, filterable table),
// it just doesn't survive a cleared browser or follow you to another device.
const AUDIT_STORAGE_KEY = "strata_audit_log";

function readLocalAudit(): AuditRecord[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(AUDIT_STORAGE_KEY);
    return raw ? (JSON.parse(raw) as AuditRecord[]) : [];
  } catch {
    return [];
  }
}

function writeLocalAudit(records: AuditRecord[]): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(AUDIT_STORAGE_KEY, JSON.stringify(records));
  } catch {
    // storage unavailable (private mode, quota) -- the action still succeeded in-session
  }
}

export async function postAuditEvent(payload: {
  event_type: string;
  human_decision: string;
  filename?: string | null;
  zone_id?: number | null;
  damage_probability?: number | null;
  threshold?: number | null;
  model_version?: string | null;
  priority?: string | null;
  notes?: string | null;
}): Promise<AuditRecord> {
  const record: AuditRecord = {
    timestamp: new Date().toISOString(),
    event_type: payload.event_type,
    filename: payload.filename ?? null,
    tile_id: payload.filename ?? null,
    zone_id: payload.zone_id ?? null,
    damage_probability: payload.damage_probability ?? null,
    threshold: payload.threshold ?? null,
    model_version: payload.model_version ?? null,
    priority: payload.priority ?? null,
    human_decision: payload.human_decision,
    notes: payload.notes ?? null,
  };
  const records = readLocalAudit();
  records.unshift(record);
  writeLocalAudit(records);
  return record;
}

export async function getAudit(eventType?: string): Promise<AuditRecord[]> {
  const records = readLocalAudit();
  if (eventType && eventType !== "All") return records.filter((r) => r.event_type === eventType);
  return records;
}

export async function getModelStatus(): Promise<ModelStatus> {
  return modelStatusData as ModelStatus;
}

export async function getReport(lowBandwidth = false): Promise<ReportResponse> {
  const res = await fetch(`/api/situation-report${lowBandwidth ? "?low_bandwidth=true" : ""}`);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail || detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return res.json();
}

export function reportCsvUrl(): string {
  return "/data/situation_report.csv";
}

// --- Live assessment (frontend/api/assess.py, a real Vercel Python Function) --------------
// Runs the actual ConvNeXt/ResNet-50+RSP/EfficientNet ensemble on an uploaded image, live, on
// Vercel. Response shape is a superset of PrecomputedAssessment -- reconstruction/gradcam
// overlays/gradcam_stability are real data here instead of null/empty, and the same JSX that
// renders a browsed Harvey tile renders a live result unchanged.

export interface LiveDisagreement extends Disagreement {
  disagreement_range: number;
  valid_models_count: number;
}

export interface LiveReliability {
  reliability_score: number;
  reliability_label: "LOW" | "MEDIUM" | "HIGH";
  tier0_score: number;
  tier0_components: Record<string, number>;
  tier1_score: number | null;
  tier1_components: Record<string, number> | null;
}

export interface ReconstructionDiff {
  original: string;
  reconstruction: string;
  error_heatmap: string;
  error_overlay: string;
  mean_error: number;
  max_error: number;
  damage_area_fraction: number;
}

export interface LiveAssessmentResult {
  filename: string;
  prediction: string;
  damage_probability: number;
  confidence: number;
  model_predictions: ModelPredictions;
  disagreement: LiveDisagreement;
  priority: string;
  priority_score: number;
  survivor_priority_score: number;
  escalation_bucket: string;
  requires_human_review: boolean;
  triage_reasons: string[];
  coordinates: [number, number] | null;
  storm_context: StormContext;
  reconstruction: ReconstructionDiff | null;
  gradcam_overlay: string | null;
  gradcam_source_model: string | null;
  gradcam_overlays: Record<string, string>;
  gradcam_stability: GradcamStability | null;
  remoteclip_similarity: null; // disabled on this deployment -- see frontend/api/assess.py
  active_sensing: ActiveSensing;
  reliability: LiveReliability;
  vlm_explanation: null;
  model_version: string;
  threshold_used: number;
  zone_id: number | null;
}

async function assessApiFetch<T>(path: string, form: FormData): Promise<T> {
  const res = await fetch(`/api/assess${path}`, { method: "POST", body: form });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail || detail;
    } catch {
      // response body wasn't JSON
    }
    throw new Error(detail);
  }
  return res.json();
}

export async function liveAssessTile(file: File, threshold = 0.5): Promise<LiveAssessmentResult> {
  const form = new FormData();
  form.set("file", file);
  form.set("threshold", String(threshold));
  return assessApiFetch<LiveAssessmentResult>("/tile", form);
}

export interface LiveBatchTile {
  filename: string;
  prediction: string;
  damage_probability: number;
  confidence: number;
  priority: string;
  priority_score: number;
  escalation_bucket: string;
  requires_human_review: boolean;
  disagreement_level: string;
  disagreement_std: number;
  survivor_priority_score: number;
  reliability_score: number;
  reliability_label: string;
  active_sensing_action: string;
  longitude: number | null;
  latitude: number | null;
  zone_id: number;
  [key: string]: unknown; // model_<name> probability columns
}

export interface LiveBatchZone {
  zone_id: number;
  tile_count: number;
  damage_count: number;
  avg_confidence: number;
  avg_damage_probability: number;
  min_lat: number;
  max_lat: number;
  min_lon: number;
  max_lon: number;
  centroid_lat: number;
  centroid_lon: number;
  escalation_auto_confirm: number;
  escalation_needs_review: number;
  escalation_clear: number;
}

export interface LiveBatchResponse {
  tiles: LiveBatchTile[];
  zones: LiveBatchZone[];
}

const MAX_LIVE_BATCH_FILES = 40;

export async function liveAssessBatch(files: File[], threshold = 0.5): Promise<LiveBatchResponse> {
  if (files.length > MAX_LIVE_BATCH_FILES) {
    throw new Error(
      `Keep batches to ${MAX_LIVE_BATCH_FILES} images or fewer on this hosted demo (Vercel Functions cap request bodies at 4.5MB).`
    );
  }
  const form = new FormData();
  files.forEach((f) => form.append("files", f));
  form.set("threshold", String(threshold));
  return assessApiFetch<LiveBatchResponse>("/batch", form);
}
