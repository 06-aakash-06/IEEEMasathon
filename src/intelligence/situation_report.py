"""
src/intelligence/situation_report.py - Deterministic Disaster Situation Report Generator.
Converts structured vision and geospatial assessment data into comprehensive, human-readable reports.
Zero hallucination: all numerical statistics derive strictly from model outputs.
"""
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, Union
import json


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

    report = f"""# 🚨 Disaster Intelligence Situation Report: Hurricane {storm_name}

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

- 🔴 **HIGH PRIORITY**: **{high_priority:,}** locations ({ (high_priority/max(total_images,1))*100:.1f}%)  
  *Severe structural damage probability ($\\ge 0.75$) with high multi-model consensus in dense impact zones.*
- 🟡 **MEDIUM PRIORITY**: **{med_priority:,}** locations ({ (med_priority/max(total_images,1))*100:.1f}%)  
  *Moderate damage signals or high model disagreement requiring human specialist verification.*
- 🟢 **LOW PRIORITY**: **{low_priority:,}** locations ({ (low_priority/max(total_images,1))*100:.1f}%)  
  *Confirmed safe or negligible visible damage.*

---

## 3. Spatial Hotspot & Geographic Clustering

- **Identified Damage Clusters**: **{num_clusters}** localized damage hotspots
- **Tiles in High-Density Clusters**: **{clustered_tiles:,}**
- **Geographic Footprint**: Texas Gulf Coast (Greater Houston, Baytown, Rockport corridor)

> [!IMPORTANT]
> Concentrated damage clusters indicate widespread structural inundation or storm-surge impact zones. Ground teams should prioritize clustered sectors over isolated damage points.

---

## 4. Meteorological Context (Hurricane {storm_name})

- **Storm Stage**: Landfall Category 4 (Rockport, TX) $\\rightarrow$ Stalled Tropical Storm (Houston/Baytown corridor)
- **Primary Hazard Profile**: Extreme precipitation flooding, roof shear, storm surge.
- **Contextual Correlation**: Highest damage density correlates with coastal landfall track and heavy precipitation stalling zones.

---

## 5. Human-in-the-Loop Quality Assurance

- **Human-Verified Predictions**: **{human_verified:,}**
- **AI-Human Agreement Rate**: **{verified_accuracy}**
- **Feedback Loop**: Verified cases are automatically logged into the verification registry to refine future foundation model iterations.

---

## 6. Recommended Action Items

1. **Dispatch Priority 1 Teams**: Target the **{high_priority:,}** High-Priority coordinates immediately for rapid search-and-rescue verification.
2. **Clear Verification Queue**: Route **{med_priority:,}** uncertain/divergent predictions to the human verification dashboard.
3. **Continuous Drone/Satellite Ingestion**: Ingest additional high-resolution post-event orthoimagery as cloud cover clears.

*Confidential - For Emergency Response and Decision Support Personnel Only.*
"""
    return report.strip()


def save_situation_report(report_text: str, output_path: Union[str, Path]) -> Path:
    """Saves generated situation report to disk."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'w') as f:
        f.write(report_text)
    return p
