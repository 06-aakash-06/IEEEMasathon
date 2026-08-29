"""
src/ensemble/calibration.py - Probability and confidence calibration (Platt Scaling & Temperature Scaling).
"""
from typing import Optional, Union
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression


class TemperatureScaler:
    """
    Temperature Scaling for post-hoc probability calibration:
    P_calibrated = softmax(logits / T)
    """
    def __init__(self, temperature: float = 1.0):
        self.temperature = max(float(temperature), 1e-4)

    def fit(self, logits: np.ndarray, y_true: np.ndarray):
        """Finds optimal temperature T via cross-entropy minimization on validation set."""
        # Simple line search for T in range [0.5, 3.0]
        best_t = 1.0
        best_nll = float('inf')
        
        for t in np.linspace(0.5, 3.0, 50):
            scaled_logits = logits / t
            # Clip for numerical stability
            scaled_logits = np.clip(scaled_logits, -30, 30)
            p = 1.0 / (1.0 + np.exp(-scaled_logits))
            p = np.clip(p, 1e-7, 1.0 - 1e-7)
            nll = -np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p))
            if nll < best_nll:
                best_nll = nll
                best_t = float(t)

        self.temperature = best_t
        return self

    def transform(self, logits_or_probs: np.ndarray) -> np.ndarray:
        """Applies temperature scaling to probabilities/logits."""
        if np.all((logits_or_probs >= 0.0) & (logits_or_probs <= 1.0)):
            # Invert sigmoid to logits
            p = np.clip(logits_or_probs, 1e-7, 1.0 - 1e-7)
            logits = np.log(p / (1.0 - p))
        else:
            logits = logits_or_probs
            
        scaled_logits = logits / self.temperature
        return 1.0 / (1.0 + np.exp(-scaled_logits))


class PlattScaler:
    """
    Platt Scaling via logistic regression mapping uncalibrated P(damage) -> calibrated P(damage).
    """
    def __init__(self):
        self.lr = LogisticRegression(C=1.0, solver='lbfgs', max_iter=200)
        self.is_fitted = False

    def fit(self, probs: np.ndarray, y_true: np.ndarray):
        """Fits Platt scaler strictly on validation partition predictions."""
        X = np.asarray(probs).reshape(-1, 1)
        self.lr.fit(X, y_true)
        self.is_fitted = True
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            return np.asarray(probs)
        X = np.asarray(probs).reshape(-1, 1)
        calibrated_probs = self.lr.predict_proba(X)[:, 1]
        return calibrated_probs
