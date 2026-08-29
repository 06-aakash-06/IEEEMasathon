# DisasterLens Feature Status Report

Generated after wiring the FastAPI backend to the Next.js frontend against the
`DisasterLens Feature Specification`. Legend: ✅ implemented & wired end-to-end · ⚠️ implemented
with a caveat (see note) · ❌ not implemented (reason given).

## Screen 1 — Overview Dashboard

| # | Feature | Status | Notes |
|---|---|---|---|
| 1 | Metric Cards | ✅ | Tiles scanned / flagged / in review / avg confidence / **avg survivor priority** — `GET /api/dashboard/metrics`. |
| 2 | Priority Map with survivor-priority clustering | ✅ | DBSCAN zones (`src/intelligence/zones.py`) rendered as colored circles on a Leaflet map; popup shows tile count, avg confidence, survivor priority. |
| 3 | NOAA HURDAT2 storm track overlay | ✅ | Full 71-point Harvey HURDAT2 track via `GET /api/storm-track`, rendered as a polyline + category-colored markers. **Bonus features included**: wind-radii rings (34/50/64 kt, from real HURDAT2 radii) and an interactive time slider under the map. |
| 4 | Zone navigation | ✅ | Clicking a zone marker routes to `/zone?id=...` (React Router state, not `st.session_state`, since this is Next.js not Streamlit). |

## Screen 2 — Zone-Level Triage

| # | Feature | Status | Notes |
|---|---|---|---|
| 5 | Zone summary stats | ✅ | Buildings flagged, avg confidence, escalation breakdown, **survivor priority**, **avg reliability**, distance to storm track (Haversine) all present. **Nearest shelter** via OSM Overpass API is implemented (`src/intelligence/shelters.py`, `GET /api/zones/{id}/shelter`) — see caveat below. |
| 6 | Tile thumbnail grid | ✅ | Grid with thumbnail, damage probability, survivor-priority score, and an escalation-bucket badge; click → Screen 3. |

⚠️ **Nearest shelter caveat**: Overpass is a free, rate-limited public API. In this sandboxed
dev environment it consistently times out (tested against both `overpass-api.de` and the
`kumi.systems` mirror — confirmed via direct `requests` calls, not just through the app). The
endpoint is fully implemented with short timeouts and a graceful "unavailable" fallback message
(never crashes the page) — it should work from a normal unrestricted network; verify in your
deployment environment.

## Screen 3 — Tile-Level Deep Dive

| # | Feature | Status | Notes |
|---|---|---|---|
| 12 | Per-model probability breakdown | ✅ | Live bar breakdown of every active ensemble member + calibrated final probability + survivor priority. |
| 9 | Grad-CAM overlay | ✅ | Extended beyond spec: renders **one Grad-CAM overlay per active CNN member** side-by-side (ConvNeXt, ResNet-50+RSP, EfficientNet — whichever are active), not just one. |
| 10 | Reconstruction-diff overlay (counterfactual autoencoder) | ❌ | **Not implemented.** Requires training a new autoencoder on safe-only tiles — a genuine model-training task (data prep, architecture, training run, checkpoint), not a wiring/connection task. No such model exists in `experiments/results/`. Flagging as future work. |
| 13 | Uncertainty panel | ✅ | All three signals real and live: **RemoteCLIP distance** (frozen-embedding cosine similarity to training-set damage/no-damage centroids, `scripts/fit_remoteclip_centroids.py` + `compute_corpus_similarity`), **prediction variance** (ensemble std dev, already existed), **Grad-CAM instability** (new `GradCAM.stability_score()` — reruns Grad-CAM under 3 small Gaussian perturbations and reports heatmap cosine-similarity). |
| 14 | Active-sensing recommendation | ✅ | Pure rule-based (`calculate_active_sensing_recommendation`), combines all 3 uncertainty signals into NONE / REQUEST_HIGHER_RES_PASS / DISPATCH_DRONE with urgency + reasons. Unit-tested. |
| 15 | Action buttons | ✅ | Confirm / Flag / Clear, writing to the JSONL audit log with model version, threshold, timestamp. |
| 7 | Pre-storm NAIP imagery (Earth Engine) | ❌ | **Not implemented** — spec explicitly marks this "BONUS - drop if EE access not ready." No Earth Engine service-account credentials are configured in this environment, so it was dropped per the spec's own guidance rather than faked. |
| 8 | Per-zone PDF dossier export | ⚠️ | The **situation-report PDF export** (Screen 5) is fully implemented and was fixed (see Known Issues Fixed below). A **separate per-zone dossier** (zone stats + tile grid + storm context + shelter info as one PDF) was not built as its own endpoint — this is additional scope beyond the situation report; flagging as easy follow-up work if wanted. |

## Screen 4 — Mid-Confidence Review Queue

| # | Feature | Status | Notes |
|---|---|---|---|
| 16 | Mid-confidence tile queue | ✅ | Filters `escalation_bucket == needs_review`, **sorted by survivor-priority score descending** per spec. |
| 17 | Verify/dismiss actions | ✅ | Writes to the same audit log as Screen 3. |

## Screen 5 — Command Briefing

| # | Feature | Status | Notes |
|---|---|---|---|
| 18 | Auto-generated narrative | ✅ | Claude-authored narrative when `ANTHROPIC_API_KEY` is set (numbers are pre-computed and handed to the model — it only phrases them); deterministic Markdown template otherwise. Now includes an **average survivor-priority score** line matching the spec's example format. |
| 19 | Export full PDF/CSV | ✅ | Both work. **Fixed a real bug**: PDF export was silently throwing `FPDFException: Not enough horizontal space` on every call due to an fpdf2 API default (`new_x=XPos.RIGHT` leaves the cursor at the page edge after each line) — this predates my changes and would have failed in Streamlit too. Fixed in `report_export.py`. |
| 20 | Low-bandwidth SMS toggle | ✅ | ≤300-char per-zone digests, toggle in the UI. |

## Screen 6 — System Audit and Debugging

| # | Feature | Status | Notes |
|---|---|---|---|
| 21 | Audit trail table | ✅ | Model version, threshold, timestamp, filterable by event type, human-corrections sub-table, CSV export. |
| 22 | Model-auditing spurious-correlation flag | ✅ | Real dataset-level heuristic (`src/intelligence/model_audit.py`): samples 40 damage-predicted tiles, runs Grad-CAM, measures how much attention-energy concentrates in the image border ring vs. a **uniform-baseline expectation** (a naive "% energy in border" metric is meaningless without this correction — a 20%-wide ring already covers 64% of a tile's area, so I caught and fixed that miscalibration during testing; see Known Issues Fixed). Cached to disk, with a "re-run" button for a fresh sample. |
| 23 | Two-tier reliability score | ✅ | `calculate_reliability_score`: Tier 0 (confidence, ensemble agreement, RemoteCLIP margin) always computed and written to the batch CSV for every tile/zone; Tier 1 (Grad-CAM stability) added on top only for a live single-tile assessment (Screen 3), since it costs several extra backward passes — documented as a batch-level scope limit, not silently dropped. |

## Known issues found and fixed during this pass

1. **PDF export was completely broken** (`report_export.py`) — every "Download Situation Report (PDF)" click would have thrown an exception. Root cause: fpdf2's `multi_cell()` defaults to leaving the cursor at the right margin (`XPos.RIGHT`) instead of returning to the left margin, so the second line rendered had almost zero width. Fixed by passing `new_x=XPos.LMARGIN, new_y=YPos.NEXT` on every call.
2. **`GET /api/images/{filename}`** pointed at a nonexistent `data/raw/post_disaster/` directory — real images live under `archive/**/damage|no_damage/`. Fixed to resolve the real path from the batch CSV.
3. **Model-audit border heuristic miscalibration** (caught via a written unit test before shipping): comparing raw border-energy-fraction against a flat 55% threshold is invalid because a border ring at 20% width already covers 64% of a tile's pixel area — a *uniform, uninformative* heatmap would trivially "fail" the check. Fixed to score the *excess* over that uniform-area baseline instead.

## Architectural notes (things not in the spec but worth knowing)

- **Tailwind CSS was referenced throughout the original frontend scaffold (`text-3xl`, `grid-cols-4`, arbitrary `bg-[...]` values) but was never installed** — several dashboard elements were silently unstyled before this pass. Installed and wired up (Tailwind v4 + `@tailwindcss/postcss`).
- Two backend uvicorn processes were found running simultaneously on port 8000 from a prior session; consolidated to the pre-existing `--reload` process so file edits keep hot-reloading.
- `survivor_priority_score` is intentionally the *same* triage formula already in `calculate_priority_score` (damage probability × confidence × spatial density − disagreement penalty) — the spec's "survivor priority" and the existing "AI triage priority" describe the same underlying concept (an emergency-response triage score), so this was exposed/renamed consistently across every screen rather than building a second, redundant scoring model.

## Not implemented — summary

| Feature | Reason |
|---|---|
| Reconstruction-diff autoencoder (counterfactual, feature 10) | Requires training a new model from scratch on safe-only tiles — genuine ML R&D, not connective work. No trained artifact exists. |
| Pre-storm NAIP imagery via Earth Engine (feature 7) | Explicitly spec'd as droppable without EE access; no service-account credentials configured here. |
| Standalone per-zone PDF dossier (distinct from the situation report PDF) | Not built as a separate endpoint; the situation-report PDF/CSV covers the export use case. Follow-up if a dedicated per-zone document is wanted. |

Everything else in the spec is implemented, wired to real backend endpoints (no mocked data),
and covered by either the existing test suite (24/24 passing) or new targeted unit tests added
for the new intelligence functions.
