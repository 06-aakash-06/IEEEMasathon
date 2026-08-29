export const API_BASE = "http://localhost:8000";

// --- Active dataset -----------------------------------------------------
// Every read endpoint (zones, tiles, images, report, ...) accepts a dataset_id query
// param and defaults to "harvey" server-side. The frontend keeps track of whichever
// dataset the user has selected (persisted so it survives a page reload) and stamps it
// onto every request automatically.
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

export interface VlmExplanation {
  raw_answer?: string;
  is_active?: boolean;
  damage_score?: number;
  [key: string]: unknown;
}

export interface GradcamStability {
  stability: number;
  agreement_level: "STABLE" | "MODERATE" | "UNSTABLE";
  n_perturbations: number;
}

export interface RemoteclipSimilarity {
  similarity_level: "HIGH" | "LOW";
  nearest_centroid: "damage" | "no_damage";
  sim_damage: number;
  sim_no_damage: number;
  max_similarity: number;
  margin: number;
  margin_normalized: number;
  is_out_of_distribution: boolean;
}

export interface ActiveSensing {
  recommended_action: "NONE" | "REQUEST_HIGHER_RES_PASS" | "DISPATCH_DRONE";
  urgency: "LOW" | "MEDIUM" | "HIGH";
  reasons: string[];
}

export interface ReliabilityScore {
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

export interface AssessmentResult {
  reconstruction: ReconstructionDiff | null;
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
  triage_reasons: string[];
  coordinates: [number, number] | null;
  storm_context: StormContext;
  gradcam_overlay: string | null;
  gradcam_source_model: string | null;
  gradcam_overlays: Record<string, string>;
  gradcam_stability: GradcamStability | null;
  remoteclip_similarity: RemoteclipSimilarity | null;
  active_sensing: ActiveSensing;
  reliability: ReliabilityScore;
  vlm_explanation: VlmExplanation | null;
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

export interface BatchManifestTotals {
  total_images_assessed: number;
  predicted_damage_count: number;
  predicted_safe_count: number;
  num_spatial_clusters: number;
  clustered_damage_tiles: number;
  ungeolocated_count: number;
}

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const url = new URL(path, API_BASE);
  if (!url.searchParams.has("dataset_id")) {
    url.searchParams.set("dataset_id", activeDatasetId);
  }
  const res = await fetch(url.toString(), init);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail || detail;
    } catch {
      // ignore body parse failure
    }
    throw new Error(detail);
  }
  return res.json();
}

export function imageUrl(filename: string): string {
  return `${API_BASE}/api/images/${encodeURIComponent(filename)}?dataset_id=${encodeURIComponent(activeDatasetId)}`;
}

export function getDatasets(): Promise<DatasetInfo[]> {
  return apiFetch("/api/datasets");
}

export function deleteDataset(datasetId: string): Promise<{ deleted: string }> {
  return apiFetch(`/api/datasets/${encodeURIComponent(datasetId)}`, { method: "DELETE" });
}

export interface DashboardMetrics {
  error?: string;
  n_scanned: number;
  n_flagged: number;
  n_review: number;
  avg_conf: number;
  avg_survivor_priority: number;
}

export function getDashboardMetrics(): Promise<DashboardMetrics> {
  return apiFetch("/api/dashboard/metrics");
}

export function getZones(): Promise<ZoneSummary[]> {
  return apiFetch("/api/zones");
}

export function getZone(zoneId: number): Promise<ZoneSummary> {
  return apiFetch(`/api/zones/${zoneId}`);
}

// Stable unique identity for a tile. Filenames collide across class directories
// (the same coordinate exists under both damage/ and no_damage/), so filepath is
// the only safe React key / dedupe key.
export function tileKey(t: Pick<Tile, "filename" | "filepath">): string {
  return t.filepath || t.filename;
}

function dedupeTiles(tiles: Tile[]): Tile[] {
  const seen = new Set<string>();
  return tiles.filter((t) => {
    const k = tileKey(t);
    if (seen.has(k)) return false;
    seen.add(k);
    return true;
  });
}

export async function getTiles(params?: { zone_id?: number; escalation_bucket?: string }): Promise<Tile[]> {
  const qs = new URLSearchParams();
  if (params?.zone_id !== undefined) qs.set("zone_id", String(params.zone_id));
  if (params?.escalation_bucket) qs.set("escalation_bucket", params.escalation_bucket);
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  const tiles = await apiFetch<Tile[]>(`/api/tiles${suffix}`);
  return dedupeTiles(tiles);
}

export function getStormContext(lon: number, lat: number): Promise<StormContext> {
  return apiFetch(`/api/storm-context?lon=${lon}&lat=${lat}`);
}

export async function assessTile(opts: {
  filename?: string;
  threshold?: number;
  zoneId?: number | null;
  file?: File;
}): Promise<AssessmentResult> {
  const form = new FormData();
  if (opts.filename) form.set("filename", opts.filename);
  form.set("threshold", String(opts.threshold ?? 0.5));
  if (opts.zoneId !== undefined && opts.zoneId !== null) form.set("zone_id", String(opts.zoneId));
  if (opts.file) form.set("file", opts.file);
  // /api/tiles/assess takes dataset_id as a form field (it's a POST with multipart body),
  // not a query param, so it needs to be set explicitly here.
  form.set("dataset_id", activeDatasetId);
  return apiFetch("/api/tiles/assess", { method: "POST", body: form });
}

export function postAuditEvent(payload: {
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
  return apiFetch("/api/audit", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function getAudit(eventType?: string): Promise<AuditRecord[]> {
  const suffix = eventType && eventType !== "All" ? `?event_type=${encodeURIComponent(eventType)}` : "";
  return apiFetch(`/api/audit${suffix}`);
}

export function getModelStatus(): Promise<ModelStatus> {
  return apiFetch("/api/model-status");
}

export function getReport(lowBandwidth = false): Promise<ReportResponse> {
  return apiFetch(`/api/report${lowBandwidth ? "?low_bandwidth=true" : ""}`);
}

export function getStormTrack(): Promise<StormWaypoint[]> {
  return apiFetch("/api/storm-track");
}

export function getZoneShelter(zoneId: number): Promise<ShelterResponse> {
  return apiFetch(`/api/zones/${zoneId}/shelter`);
}

export function getModelAudit(refresh = false): Promise<ModelAuditResponse> {
  return apiFetch(`/api/model-audit${refresh ? "?refresh=true" : ""}`);
}

export function zoneReportUrl(zoneId: number): string {
  return `${API_BASE}/api/zones/${zoneId}/report.pdf?dataset_id=${encodeURIComponent(activeDatasetId)}`;
}

export function reportCsvUrl(): string {
  return `${API_BASE}/api/report/csv?dataset_id=${encodeURIComponent(activeDatasetId)}`;
}

export function reportPdfUrl(): string {
  return `${API_BASE}/api/report/pdf?dataset_id=${encodeURIComponent(activeDatasetId)}`;
}

/**
 * Uploads images and/or zip archives for full batch assessment. Resolves to the finished
 * zip as a Blob plus whatever summary the server reported in its manifest header. Unless
 * `saveAsDataset` is explicitly false, the server also persists the results as a new
 * dataset (id/name returned here) that the rest of the site can browse via the dataset
 * switcher — the same Dashboard/Zones/Tile/Review pages Harvey uses.
 */
export async function runBatchAssessment(opts: {
  files: File[];
  threshold?: number;
  incidentName?: string;
  datasetName?: string;
  saveAsDataset?: boolean;
}): Promise<{
  blob: Blob;
  filename: string;
  totals: BatchManifestTotals | null;
  datasetId: string | null;
  datasetName: string | null;
}> {
  const form = new FormData();
  opts.files.forEach((f) => form.append("files", f));
  form.set("threshold", String(opts.threshold ?? 0.5));
  if (opts.incidentName) form.set("incident_name", opts.incidentName);
  if (opts.datasetName) form.set("dataset_name", opts.datasetName);
  form.set("save_as_dataset", String(opts.saveAsDataset ?? true));

  const res = await fetch(`${API_BASE}/api/batch/assess`, { method: "POST", body: form });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail || detail;
    } catch {
      // response body was not JSON
    }
    throw new Error(detail);
  }

  const disposition = res.headers.get("Content-Disposition") || "";
  const match = disposition.match(/filename=([^;]+)/);
  let totals: BatchManifestTotals | null = null;
  try {
    const raw = res.headers.get("X-Manifest-Summary");
    if (raw) totals = JSON.parse(raw);
  } catch {
    // header absent or malformed; the zip itself is still valid
  }

  const datasetId = res.headers.get("X-Dataset-Id");
  const rawDatasetName = res.headers.get("X-Dataset-Name");
  let datasetName: string | null = null;
  if (rawDatasetName) {
    try {
      datasetName = decodeURIComponent(rawDatasetName);
    } catch {
      datasetName = rawDatasetName;
    }
  }

  return {
    blob: await res.blob(),
    filename: match ? match[1].trim() : "damage_assessment_batch.zip",
    totals,
    datasetId,
    datasetName,
  };
}
