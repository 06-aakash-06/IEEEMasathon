"""
src/intelligence/priority.py - AI Triage Priority Scoring and Decision Support.
Generates configurable priority ranks (HIGH, MEDIUM, LOW) to assist human emergency response teams.
"""
from typing import Dict, Any, Optional
import numpy as np


def calculate_priority_score(
    damage_probability: float,
    confidence: float = 1.0,
    disagreement_score: float = 0.0,
    spatial_density: float = 0.0,
    weights: Optional[Dict[str, float]] = None
) -> Dict[str, Any]:
    """
    Computes an AI Triage Priority Score combining:
    - P(damage): Probability of structural damage
    - Model Confidence: Certainty of the primary prediction
    - Disagreement: Multi-model disagreement penalty / review trigger
    - Spatial Concentration: Local density of surrounding damage tiles
    
    Returns:
        - priority: "HIGH" | "MEDIUM" | "LOW"
        - priority_score: float in [0.0, 1.0]
        - requires_human_review: bool
        - triage_reasons: List[str]
    """
    w = weights or {
        'damage_prob': 0.50,
        'confidence': 0.20,
        'disagreement': 0.15,
        'spatial_density': 0.15
    }

    damage_p = max(0.0, min(1.0, float(damage_probability)))
    conf = max(0.0, min(1.0, float(confidence)))
    disagree = max(0.0, min(1.0, float(disagreement_score)))
    density = max(0.0, min(1.0, float(spatial_density)))

    # Base priority calculation
    score = (
        w['damage_prob'] * damage_p +
        w['confidence'] * (conf if damage_p >= 0.5 else (1.0 - conf) * 0.2) +
        w['spatial_density'] * density -
        w['disagreement'] * disagree
    )
    score = max(0.0, min(1.0, score))

    # Priority Classification & Rationale
    reasons = []
    requires_review = False

    if disagree >= 0.25:
        reasons.append("High multi-model divergence requires human verification.")
        requires_review = True

    if damage_p >= 0.75:
        reasons.append("Severe structural damage probability detected.")
    elif damage_p >= 0.45 and damage_p < 0.75:
        reasons.append("Moderate/borderline damage probability.")
        requires_review = True

    if density >= 0.60:
        reasons.append("Located within dense spatial damage cluster.")

    if score >= 0.65 or damage_p >= 0.80:
        priority_rank = "HIGH"
    elif score >= 0.35 or damage_p >= 0.45 or requires_review:
        priority_rank = "MEDIUM"
    else:
        priority_rank = "LOW"

    return {
        'priority': priority_rank,
        'priority_score': round(score, 4),
        'damage_probability': round(damage_p, 4),
        'requires_human_review': requires_review,
        'triage_reasons': reasons,
        'disclaimer': "AI Triage Priority is an advisory decision-support metric and not an official emergency decree."
    }
