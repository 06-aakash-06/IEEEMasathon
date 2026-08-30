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
        'escalation_bucket': escalation_bucket(priority_rank),
        'disclaimer': "AI Triage Priority is an advisory decision-support metric and not an official emergency decree."
    }


# Maps the HIGH/MEDIUM/LOW triage priority onto an operational escalation bucket.
# HIGH  -> auto_confirm : high-confidence damage, dispatch directly
# MEDIUM -> needs_review : borderline / disagreement, route to the human Review Queue (Screen 4)
# LOW   -> clear         : confirmed low damage probability, no action needed
_ESCALATION_MAP = {
    "HIGH": "auto_confirm",
    "MEDIUM": "needs_review",
    "LOW": "clear",
}


def escalation_bucket(priority_rank: str) -> str:
    """Maps a HIGH/MEDIUM/LOW priority rank to an escalation bucket name."""
    return _ESCALATION_MAP.get(priority_rank, "needs_review")


def calculate_active_sensing_recommendation(
    remoteclip_similarity_level: Optional[str],
    ensemble_disagreement_level: str,
    gradcam_stability_level: Optional[str]
) -> Dict[str, Any]:
    """
    Rule-based "what sensor would resolve this uncertainty" recommendation. Never re-decides
    damage classification -- purely maps the three uncertainty signals onto a next-action
    suggestion for a human operator.

    remoteclip_similarity_level: 'LOW' | 'HIGH' | None (None if RemoteCLIP signal unavailable)
    ensemble_disagreement_level: 'HIGH_AGREEMENT' | 'MODERATE_DISAGREEMENT' | 'HIGH_DISAGREEMENT'
    gradcam_stability_level: 'STABLE' | 'MODERATE' | 'UNSTABLE' | None
    """
    high_variance = ensemble_disagreement_level == "HIGH_DISAGREEMENT"
    moderate_variance = ensemble_disagreement_level == "MODERATE_DISAGREEMENT"
    ood_signal = remoteclip_similarity_level == "LOW"
    unstable_explanation = gradcam_stability_level == "UNSTABLE"

    uncertainty_votes = sum([high_variance, ood_signal, unstable_explanation])

    if uncertainty_votes >= 2:
        return {
            "recommended_action": "DISPATCH_DRONE",
            "urgency": "HIGH",
            "reasons": [
                r for r, flag in [
                    ("High multi-model disagreement.", high_variance),
                    ("Tile embedding is an outlier relative to known damage/no-damage examples.", ood_signal),
                    ("Grad-CAM attention is unstable under small perturbations.", unstable_explanation),
                ] if flag
            ],
        }
    if uncertainty_votes == 1 or moderate_variance:
        return {
            "recommended_action": "REQUEST_HIGHER_RES_PASS",
            "urgency": "MEDIUM",
            "reasons": [
                r for r, flag in [
                    ("Moderate multi-model disagreement.", moderate_variance),
                    ("High multi-model disagreement.", high_variance),
                    ("Tile embedding is an outlier relative to known damage/no-damage examples.", ood_signal),
                    ("Grad-CAM attention is unstable under small perturbations.", unstable_explanation),
                ] if flag
            ] or ["Isolated uncertainty signal; a fresher satellite pass would help confirm."],
        }
    return {
        "recommended_action": "NONE",
        "urgency": "LOW",
        "reasons": ["All uncertainty signals nominal; current imagery is sufficient."],
    }


def calculate_reliability_score(
    confidence: float,
    disagreement_std: float,
    remoteclip_similarity_margin: Optional[float] = None,
    gradcam_stability: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Two-tier reliability score (0-1): Tier 0 signals (calibrated confidence, ensemble
    variance, RemoteCLIP embedding-distance margin) are always available from the live
    ensemble; Tier 1 (Grad-CAM stability) is added only when it was computed for this tile
    (it's a heavier on-demand check, see GradCAM.stability_score).

    Returns a component breakdown so the UI can show which tier(s) contributed.
    """
    conf = max(0.0, min(1.0, float(confidence)))
    variance_term = 1.0 - max(0.0, min(1.0, float(disagreement_std) / 0.35))

    tier0_components = {"confidence": conf, "ensemble_agreement": variance_term}
    if remoteclip_similarity_margin is not None:
        tier0_components["remoteclip_margin"] = max(0.0, min(1.0, float(remoteclip_similarity_margin)))
    tier0_score = float(np.mean(list(tier0_components.values())))

    tier1_components = {}
    if gradcam_stability is not None:
        tier1_components["gradcam_stability"] = max(0.0, min(1.0, float(gradcam_stability)))

    if tier1_components:
        tier1_score = float(np.mean(list(tier1_components.values())))
        combined = 0.6 * tier0_score + 0.4 * tier1_score
    else:
        tier1_score = None
        combined = tier0_score

    if combined >= 0.75:
        label = "HIGH"
    elif combined >= 0.50:
        label = "MEDIUM"
    else:
        label = "LOW"

    return {
        "reliability_score": round(combined, 4),
        "reliability_label": label,
        "tier0_score": round(tier0_score, 4),
        "tier0_components": {k: round(v, 4) for k, v in tier0_components.items()},
        "tier1_score": round(tier1_score, 4) if tier1_score is not None else None,
        "tier1_components": {k: round(v, 4) for k, v in tier1_components.items()} if tier1_components else None,
    }
