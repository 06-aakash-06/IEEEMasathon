"""
src/intelligence/situation_report.py - Deterministic Disaster Situation Report Generator.
Converts structured vision and geospatial assessment data into comprehensive, human-readable reports.
Zero hallucination: all numerical statistics derive strictly from model outputs.
"""
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, Union
import json
import os


def generate_narrative_llm(data: Dict[str, Any]) -> Optional[str]:
    """
    Optional: asks an LLM to write ONLY the prose narrative summary from already-computed
    statistics. The LLM never re-decides damage classification or touches any number here --
    it is handed the final stats and asked to phrase them for a human reader.

    Returns None (never raises) if no API key is configured or the SDK isn't installed, so
    callers can transparently fall back to the deterministic template report.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        prompt = (
            "Write a concise (4-6 sentence) executive narrative for a disaster response "
            "situation report, using ONLY these pre-computed statistics -- do not invent "
            "numbers, do not reinterpret the classification, just narrate them clearly for "
            "an emergency-response audience:\n\n" + json.dumps(data, indent=2)
        )
        msg = client.messages.create(
            model="claude-sonnet-5",
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}]
        )
        return msg.content[0].text.strip()
    except Exception:
        return None


def generate_situation_report(data: Dict[str, Any]) -> str:
    """
    Generates a professional disaster situation assessment report in Markdown.
    """
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
    
    total_images = data.get('total_images_assessed', 0)
    damage_count = data.get('predicted_damage_count', 0)
    safe_count = data.get('predicted_safe_count', 0)
    damage_pct = (damage_count / max(total_images, 1)) * 100.0
    
    high_priority = data.get('high_priority_count', 0)
    med_priority = data.get('medium_priority_count', 0)
    low_priority = data.get('low_priority_count', 0)
    
    num_clusters = data.get('num_spatial_clusters', 0)
    clustered_tiles = data.get('clustered_damage_tiles', 0)
    storm_name = data.get('storm_name', 'Harvey')
    
    human_verified = data.get('human_verified_count', 0)
    verified_accuracy = data.get('human_agreement_pct', 'N/A')
    avg_survivor_priority = data.get('avg_survivor_priority')
    survivor_priority_line = (
        f"- **Average Survivor-Priority Score**: **{avg_survivor_priority:.2f}** / 1.00\n"
        if avg_survivor_priority is not None else ""
    )

    # Dataset-agnostic descriptors: supplied by the caller when known, omitted otherwise.
    # Nothing here assumes a particular storm, region, or source dataset.
    incident_name = data.get('incident_name') or (f"Hurricane {storm_name}" if storm_name else "Unnamed Incident")
    footprint = data.get('geographic_footprint')
    footprint_line = f"- **Geographic Footprint**: {footprint}\n" if footprint else ""
    ungeolocated = data.get('ungeolocated_count', 0)
    ungeolocated_line = (
        f"- **Tiles Without Geolocation**: **{ungeolocated:,}** "
        "(assessed for damage; excluded from spatial clustering)\n"
        if ungeolocated else ""
    )

    report = f"""# Disaster Intelligence Situation Report: {incident_name}

**Generated At**: {now_str}
**Report Type**: Post-Disaster Satellite Damage Triage & Multi-Model Vision Synthesis
**Mission Status**: ACTIVE INCIDENT RESPONSE

---

## 1. Executive Damage Assessment Summary

| Metric | Assessment Value | Operational Significance |
| :--- | :---: | :--- |
| **Total Satellite Tiles Assessed** | **{total_images:,}** | Total area coverage analyzed |
| **Identified Structural Damage** | **{damage_count:,} ({damage_pct:.1f}%)** | Buildings/infrastructure showing severe structural impact |
| **Undamaged / Intact Structures** | **{safe_count:,} ({100.0 - damage_pct:.1f}%)** | Confirmed functional structures |
| **AI High-Priority Triage Queue** | **{high_priority:,}** | Urgent verification and SAR resource dispatch |

---

## 2. AI Triage Priority Breakdown

Emergency response priority is ranked via multi-model vision consensus, confidence calibration, and spatial density:

- **HIGH PRIORITY**: **{high_priority:,}** locations ({ (high_priority/max(total_images,1))*100:.1f}%)
  *Severe structural damage probability with high multi-model consensus in dense impact zones.*
- **MEDIUM PRIORITY**: **{med_priority:,}** locations ({ (med_priority/max(total_images,1))*100:.1f}%)
  *Moderate damage signals or high model disagreement requiring human specialist verification.*
- **LOW PRIORITY**: **{low_priority:,}** locations ({ (low_priority/max(total_images,1))*100:.1f}%)
  *Confirmed safe or negligible visible damage.*

---

## 3. Spatial Hotspot & Geographic Clustering

- **Identified Damage Clusters**: **{num_clusters}** localized damage hotspots
- **Tiles in High-Density Clusters**: **{clustered_tiles:,}**
{survivor_priority_line}{footprint_line}{ungeolocated_line}
> [!IMPORTANT]
> Concentrated damage clusters indicate widespread structural impact zones. Ground teams should prioritize clustered sectors over isolated damage points.

---

## 4. Human-in-the-Loop Quality Assurance

- **Human-Verified Predictions**: **{human_verified:,}**
- **AI-Human Agreement Rate**: **{verified_accuracy}**
- **Feedback Loop**: Verified cases are automatically logged into the verification registry to refine future foundation model iterations.

---

## 5. Recommended Action Items

1. **Dispatch Priority 1 Teams**: Target the **{high_priority:,}** High-Priority coordinates immediately for rapid search-and-rescue verification.
2. **Clear Verification Queue**: Route **{med_priority:,}** uncertain/divergent predictions to the human verification dashboard.
3. **Continuous Drone/Satellite Ingestion**: Ingest additional high-resolution post-event orthoimagery as cloud cover clears.

*Confidential - For Emergency Response and Decision Support Personnel Only.*
"""
    return report.strip()


def generate_sms_digest(zones_df, max_zones: int = 5) -> list:
    """
    Collapses the top N damage zones into <=300 char SMS-style digests for low-bandwidth
    field use. Returns a list of {zone_id, text} dicts.
    """
    digests = []
    top_zones = zones_df.sort_values(by="damage_count", ascending=False).head(max_zones)
    for _, z in top_zones.iterrows():
        text = (
            f"ZONE {int(z['zone_id'])}: {int(z['damage_count'])}/{int(z['tile_count'])} tiles damaged "
            f"({z['avg_damage_probability']*100:.0f}% avg). "
            f"{int(z.get('escalation_needs_review', 0))} need review. "
            f"Loc: {z['centroid_lat']:.3f},{z['centroid_lon']:.3f}"
        )
        text = text[:300]
        digests.append({"zone_id": int(z["zone_id"]), "text": text})
    return digests


def save_situation_report(report_text: str, output_path: Union[str, Path]) -> Path:
    """Saves generated situation report to disk."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'w') as f:
        f.write(report_text)
    return p
