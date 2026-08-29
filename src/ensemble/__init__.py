"""
Ensemble and model stacking module.
"""
from src.ensemble.features import compute_model_disagreement, create_feature_matrix
from src.ensemble.calibration import PlattScaler, TemperatureScaler
from src.ensemble.stacker import EnsembleStacker

__all__ = [
    "compute_model_disagreement",
    "create_feature_matrix",
    "PlattScaler",
    "TemperatureScaler",
    "EnsembleStacker"
]
