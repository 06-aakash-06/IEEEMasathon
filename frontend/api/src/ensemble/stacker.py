"""
src/ensemble/stacker.py - Multi-Model Vision Ensemble Stacking Engine.
Supports Simple Average, Weighted Average, Logistic Regression, and LightGBM Stacking.
"""
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
import numpy as np
from sklearn.linear_model import LogisticRegression

from src.ensemble.features import compute_model_disagreement, create_feature_matrix
from src.ensemble.calibration import PlattScaler, TemperatureScaler

logger = logging.getLogger(__name__)


class EnsembleStacker:
    """
    Modular Multi-Model Ensemble Stacker.
    Combines predictions from ConvNeXt, ResNet-50, EfficientNet, RemoteCLIP, and optional VLM.
    """
    def __init__(
        self,
        stacker_type: str = "weighted_average",
        weights: Optional[Dict[str, float]] = None,
        enable_calibration: bool = True
    ):
        self.stacker_type = stacker_type.lower()
        self.weights = weights or {
            "convnext": 0.35,
            "resnet_rso": 0.25,
            "efficientnet": 0.25,
            "remoteclip": 0.15,
            "baseline_cnn": 0.0,
            "vlm": 0.0
        }
        self.enable_calibration = enable_calibration
        self.calibrator = PlattScaler() if enable_calibration else None
        
        self.meta_model = None
        self.feature_names: List[str] = []
        self.is_fitted = False

        if self.stacker_type == "logistic_regression":
            self.meta_model = LogisticRegression(C=1.0, solver='lbfgs', max_iter=200)
        elif self.stacker_type == "lightgbm":
            try:
                import lightgbm as lgb
                self.meta_model = lgb.LGBMClassifier(n_estimators=50, max_depth=3, learning_rate=0.05, random_state=42)
            except Exception:
                print("Notice: lightgbm not available, falling back to Logistic Regression stacker.")
                self.meta_model = LogisticRegression(C=1.0, solver='lbfgs', max_iter=200)

    def fit(self, val_predictions: Dict[str, np.ndarray], y_val: np.ndarray):
        """
        Trains the meta-model strictly on validation partition predictions.
        (Never fit on the blind test set).
        """
        X, self.feature_names = create_feature_matrix(val_predictions)
        y = np.asarray(y_val).astype(int)

        if self.meta_model is not None:
            self.meta_model.fit(X, y)
            self.is_fitted = True

        if self.enable_calibration:
            # Fit calibrator on ensemble base predictions
            base_probs = self._compute_raw_ensemble_probs(val_predictions)
            self.calibrator.fit(base_probs, y)

        return self

    def _compute_raw_ensemble_probs(self, predictions_dict: Dict[str, Union[float, np.ndarray]]) -> np.ndarray:
        """Computes rule-based or stacked ensemble probabilities."""
        if self.is_fitted and self.meta_model is not None and all(m in predictions_dict for m in self.feature_names):
            X, _ = create_feature_matrix(predictions_dict, model_order=self.feature_names)
            return self.meta_model.predict_proba(X)[:, 1]
        elif self.is_fitted and self.meta_model is not None:
            # Active ensemble members no longer match what the stacker was fit on
            # (e.g. a member came online/offline since fitting) -- fall back to weighted
            # average rather than feeding a shape-mismatched or misaligned row to the meta-model.
            logger.warning(
                f"Stacker expects members {self.feature_names} but got {list(predictions_dict.keys())}; "
                "falling back to weighted average for this prediction."
            )

        # Rule-based Weighted Average or Simple Average
        active_models = [m for m in predictions_dict.keys() if m in self.weights or self.stacker_type == 'average']
        if not active_models:
            raise ValueError(f"No matching models in predictions: {list(predictions_dict.keys())}")

        if self.stacker_type == "average":
            prob_arrays = [np.asarray(predictions_dict[m]) for m in active_models]
            return np.mean(prob_arrays, axis=0)

        # Weighted Average
        total_w = sum(self.weights.get(m, 0.0) for m in active_models)
        if total_w <= 0:
            total_w = 1.0
            
        weighted_sum = sum(
            np.asarray(predictions_dict[m]) * (self.weights.get(m, 0.0) / total_w)
            for m in active_models
        )
        return weighted_sum

    def predict_single(
        self,
        model_probs: Dict[str, float],
        threshold: float = 0.50
    ) -> Dict[str, Any]:
        """
        Processes a single tile's multi-model predictions into a calibrated assessment.
        """
        # 1. Compute Model Disagreement
        disagreement = compute_model_disagreement(model_probs)

        # 2. Compute Ensemble Probability
        raw_prob_arr = self._compute_raw_ensemble_probs({k: np.array([v]) for k, v in model_probs.items()})
        raw_prob = float(raw_prob_arr[0])

        # 3. Apply Calibration if enabled
        if self.enable_calibration and self.calibrator is not None and self.calibrator.is_fitted:
            calibrated_prob = float(self.calibrator.transform(np.array([raw_prob]))[0])
        else:
            calibrated_prob = raw_prob

        # Clip for safety
        calibrated_prob = max(0.0, min(1.0, calibrated_prob))

        # 4. Binary Decision & Confidence
        predicted_class = "damage" if calibrated_prob >= threshold else "no_damage"
        class_idx = 1 if predicted_class == "damage" else 0
        confidence = float(calibrated_prob if predicted_class == "damage" else (1.0 - calibrated_prob))

        return {
            'damage_probability': round(calibrated_prob, 4),
            'raw_probability': round(raw_prob, 4),
            'prediction': predicted_class,
            'prediction_idx': class_idx,
            'confidence': round(confidence, 4),
            'threshold_used': threshold,
            'model_predictions': {k: round(float(v), 4) for k, v in model_probs.items()},
            'disagreement': disagreement
        }
