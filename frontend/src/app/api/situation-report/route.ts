// The one live call in this deployment: everything else is precomputed/static (see
// src/lib/api.ts). This route generates the deterministic situation-report text from the
// bundled report-data snapshot (pure formatting, no model call) and, only if
// SITUATION_REPORT_API_KEY is configured, asks Gemini to phrase an executive narrative from
// those already-final numbers -- the LLM never re-classifies or invents a figure. The key is
// read from process.env at request time on the server and is never bundled into client code.
// Fails gracefully (a clear "unavailable" narrative reason, never a 500) if the key is
// missing or the call errors.
import { NextRequest, NextResponse } from "next/server";
import reportData from "@/data/report-data.json";
import zonesData from "@/data/zones.json";

export const runtime = "nodejs";

const API_KEY_ENV = "SITUATION_REPORT_API_KEY";
const MODEL_ENV = "SITUATION_REPORT_MODEL";
const DEFAULT_MODEL = "gemini-flash-lite-latest";
const API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models";

interface ReportData {
  total_images_assessed: number;
  predicted_damage_count: number;
  predicted_safe_count: number;
  high_priority_count: number;
  medium_priority_count: number;
  low_priority_count: number;
  num_spatial_clusters: number;
  clustered_damage_tiles: number;
  avg_survivor_priority: number | null;
  geographic_footprint: string | null;
  ungeolocated_count: number;
  incident_name: string | null;
  storm_name: string;
}

function generateSituationReport(data: ReportData): string {
  const now = new Date().toISOString().replace("T", " ").slice(0, 19) + " UTC";
  const total = data.total_images_assessed || 0;
  const damage = data.predicted_damage_count || 0;
  const safe = data.predicted_safe_count || 0;
  const damagePct = (damage / Math.max(total, 1)) * 100;
  const high = data.high_priority_count || 0;
  const med = data.medium_priority_count || 0;
  const low = data.low_priority_count || 0;
  const clusters = data.num_spatial_clusters || 0;
  const clustered = data.clustered_damage_tiles || 0;
  const stormName = data.storm_name || "Harvey";

  const survivorLine = data.avg_survivor_priority != null
    ? `- **Average Survivor-Priority Score**: **${data.avg_survivor_priority.toFixed(2)}** / 1.00\n`
    : "";
  const incidentName = data.incident_name || (stormName ? `Hurricane ${stormName}` : "Unnamed Incident");
  const footprintLine = data.geographic_footprint ? `- **Geographic Footprint**: ${data.geographic_footprint}\n` : "";
  const ungeolocatedLine = data.ungeolocated_count
    ? `- **Tiles Without Geolocation**: **${data.ungeolocated_count.toLocaleString()}** (assessed for damage; excluded from spatial clustering)\n`
    : "";

  return `# Strata Situation Report: ${incidentName}

**Generated At**: ${now}
**Report Type**: Post-Disaster Satellite Damage Triage & Multi-Model Vision Synthesis
**Mission Status**: ACTIVE INCIDENT RESPONSE

---

## 1. Executive Damage Assessment Summary

| Metric | Assessment Value | Operational Significance |
| :--- | :---: | :--- |
| **Total Satellite Tiles Assessed** | **${total.toLocaleString()}** | Total area coverage analyzed |
| **Identified Structural Damage** | **${damage.toLocaleString()} (${damagePct.toFixed(1)}%)** | Buildings/infrastructure showing severe structural impact |
| **Undamaged / Intact Structures** | **${safe.toLocaleString()} (${(100 - damagePct).toFixed(1)}%)** | Confirmed functional structures |
| **AI High-Priority Triage Queue** | **${high.toLocaleString()}** | Urgent verification and SAR resource dispatch |

---

## 2. AI Triage Priority Breakdown

Emergency response priority is ranked via multi-model vision consensus, confidence calibration, and spatial density:

- **HIGH PRIORITY**: **${high.toLocaleString()}** locations (${((high / Math.max(total, 1)) * 100).toFixed(1)}%)
  *Severe structural damage probability with high multi-model consensus in dense impact zones.*
- **MEDIUM PRIORITY**: **${med.toLocaleString()}** locations (${((med / Math.max(total, 1)) * 100).toFixed(1)}%)
  *Moderate damage signals or high model disagreement requiring human specialist verification.*
- **LOW PRIORITY**: **${low.toLocaleString()}** locations (${((low / Math.max(total, 1)) * 100).toFixed(1)}%)
  *Confirmed safe or negligible visible damage.*

---

## 3. Spatial Hotspot & Geographic Clustering

- **Identified Damage Clusters**: **${clusters}** localized damage hotspots
- **Tiles in High-Density Clusters**: **${clustered.toLocaleString()}**
${survivorLine}${footprintLine}${ungeolocatedLine}
> [!IMPORTANT]
> Concentrated damage clusters indicate widespread structural impact zones. Ground teams should prioritize clustered sectors over isolated damage points.

---

## 4. Human-in-the-Loop Quality Assurance

- **Human-Verified Predictions**: **0**
- **AI-Human Agreement Rate**: **N/A**
- **Feedback Loop**: Verified cases are automatically logged into the verification registry to refine future foundation model iterations.

---

## 5. Recommended Action Items

1. **Dispatch Priority 1 Teams**: Target the **${high.toLocaleString()}** High-Priority coordinates immediately for rapid search-and-rescue verification.
2. **Clear Verification Queue**: Route **${med.toLocaleString()}** uncertain/divergent predictions to the human verification dashboard.
3. **Continuous Drone/Satellite Ingestion**: Ingest additional high-resolution post-event orthoimagery as cloud cover clears.

*Confidential - For Emergency Response and Decision Support Personnel Only.*`;
}

interface ZoneRow {
  zone_id: number;
  tile_count: number;
  damage_count: number;
  avg_damage_probability: number;
  escalation_needs_review: number;
  centroid_lat: number;
  centroid_lon: number;
}

function generateSmsDigests(zones: ZoneRow[], maxZones = 5) {
  const top = [...zones].sort((a, b) => b.damage_count - a.damage_count).slice(0, maxZones);
  return top.map((z) => {
    let text = `ZONE ${z.zone_id}: ${z.damage_count}/${z.tile_count} tiles damaged ` +
      `(${(z.avg_damage_probability * 100).toFixed(0)}% avg). ` +
      `${z.escalation_needs_review || 0} need review. ` +
      `Loc: ${z.centroid_lat.toFixed(3)},${z.centroid_lon.toFixed(3)}`;
    if (text.length > 300) text = text.slice(0, 300);
    return { zone_id: z.zone_id, text };
  });
}

async function callGemini(prompt: string, maxOutputTokens = 512): Promise<{ ok: boolean; text?: string; reason?: string; model: string }> {
  const apiKey = process.env[API_KEY_ENV]?.trim();
  const model = process.env[MODEL_ENV]?.trim() || DEFAULT_MODEL;
  if (!apiKey) {
    return { ok: false, reason: `No ${API_KEY_ENV} configured in this environment.`, model };
  }
  try {
    const res = await fetch(`${API_ROOT}/${model}:generateContent`, {
      method: "POST",
      headers: { "x-goog-api-key": apiKey, "Content-Type": "application/json" },
      body: JSON.stringify({
        contents: [{ parts: [{ text: prompt }] }],
        generationConfig: { temperature: 0.3, maxOutputTokens },
      }),
      signal: AbortSignal.timeout(30_000),
    });
    if (!res.ok) {
      const detail = (await res.text()).slice(0, 200).trim();
      return { ok: false, reason: `Language model returned HTTP ${res.status}. ${detail}`, model };
    }
    const payload = await res.json();
    const parts = payload?.candidates?.[0]?.content?.parts;
    const text = Array.isArray(parts) ? parts.map((p: { text?: string }) => p.text || "").join("").trim() : "";
    if (!text) return { ok: false, reason: "Language model returned an empty narrative.", model };
    return { ok: true, text, model };
  } catch (e) {
    return { ok: false, reason: `Request to the language model failed: ${e instanceof Error ? e.message : String(e)}`, model };
  }
}

const BASE_RULES =
  "You are writing prose for an emergency-response situation report.\n" +
  "Rules you must follow exactly:\n" +
  "- Use ONLY the statistics provided below. Never invent, estimate, or extrapolate a number.\n" +
  "- Never re-interpret or dispute the damage classification; it is already final.\n" +
  "- Write plain professional prose. No headings, no bullet points, no emoji, no markdown.\n";

export async function GET(req: NextRequest) {
  const lowBandwidth = req.nextUrl.searchParams.get("low_bandwidth") === "true";
  const data = reportData as ReportData;

  if (lowBandwidth) {
    const digests = generateSmsDigests(zonesData as unknown as ZoneRow[]);
    return NextResponse.json({ low_bandwidth: true, digests });
  }

  const reportText = generateSituationReport(data);
  const prompt = `${BASE_RULES}\nWrite a 4-6 sentence executive narrative summarizing this assessment for an emergency-response audience.\n\nStatistics:\n${JSON.stringify(data, null, 2)}`;
  const narrativeResult = await callGemini(prompt);

  return NextResponse.json({
    low_bandwidth: false,
    report_text: reportText,
    narrative: narrativeResult.ok ? narrativeResult.text : null,
    narrative_unavailable_reason: narrativeResult.ok ? null : narrativeResult.reason,
    report_data: data,
    llm_configured: !!process.env[API_KEY_ENV]?.trim(),
    llm_model: narrativeResult.model,
  });
}
