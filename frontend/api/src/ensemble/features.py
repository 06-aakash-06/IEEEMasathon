"""
src/ensemble/features.py - Feature extraction and Model Disagreement Metric computation.
"""
from typing import Dict, List, Tuple, Any, Optional
import numpy as np


def compute_model_disagreement(model_probs: Dict[str, float]) -> Dict[str, Any]:
    """
    Calculates consensus and disagreement metrics across ensemble members.
    High disagreement indicates epistemic uncertainty and triggers human verification.
    """
    valid_probs = [float(p) for p in model_probs.values() if p is not None and not np.isnan(p)]
    
    if len(valid_probs) <= 1:
        return {
            'disagreement_std': 0.0,
            'disagreement_range': 0.0,
            'agreement_level': 'HIGH_AGREEMENT',
            'requires_human_review': False,
            'valid_models_count': len(valid_probs)
        }

    probs_arr = np.array(valid_probs)
    std_dev = float(np.std(probs_arr))
    prob_range = float(np.max(probs_arr) - np.min(probs_arr))

    # Determine agreement level
    if prob_range >= 0.35 or std_dev >= 0.18:
        agreement_level = 'HIGH_DISAGREEMENT'
        requires_review = True
    elif prob_range >= 0.20 or std_dev >= 0.10:
        agreement_level = 'MODERATE_DISAGREEMENT'
        requires_review = False
    else:
        agreement_level = 'HIGH_AGREEMENT'
        requires_review = False

    return {
        'disagreement_std': round(std_dev, 4),
        'disagreement_range': round(prob_range, 4),
        'agreement_level': agreement_level,
        'requires_human_review': requires_review,
        'valid_models_count': len(valid_probs)
    }


def create_feature_matrix(
    predictions_dict: Dict[str, np.ndarray],
    model_order: Optional[List[str]] = None
) -> Tuple[np.ndarray, List[str]]:
    """
    Constructs a 2D numpy feature matrix (N x M) from a dictionary of model probabilities.
    """
    models = model_order if model_order is not None else sorted(list(predictions_dict.keys()))
    feature_cols = []
    
    for m in models:
        if m in predictions_dict:
            feature_cols.append(np.asarray(predictions_dict[m]).reshape(-1, 1))
            
    if not feature_cols:
        raise ValueError("No model predictions available to construct feature matrix.")
        
    X = np.hstack(feature_cols)
    return X, models
