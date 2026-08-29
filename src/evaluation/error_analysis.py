"""
src/evaluation/error_analysis.py - Threshold Optimization and Error Case Categorization.
"""
from typing import Dict, List, Any, Optional, Union
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, fbeta_score, recall_score, precision_score


class ThresholdOptimizer:
    """
    Optimizes the operational classification threshold strictly on validation predictions.
    (Blind test set is never used for threshold selection).
    """
    def __init__(self, thresholds_sweep: Optional[np.ndarray] = None):
        self.thresholds = thresholds_sweep if thresholds_sweep is not None else np.linspace(0.05, 0.95, 91)
        self.optimal_thresholds: Dict[str, float] = {}

    def fit(self, y_true: Union[np.ndarray, list], y_prob: Union[np.ndarray, list]) -> Dict[str, float]:
        """
        Determines multiple operational threshold candidates from validation data:
        1. f1_optimal: Maximizes balanced F1
        2. f2_optimal: Weights recall twice as much as precision (critical in disaster triage)
        3. high_recall_95: Lowest threshold yielding >= 95% damage recall
        4. default_50: Standard 0.50 threshold
        """
        y_true = np.asarray(y_true, dtype=int)
        y_prob = np.asarray(y_prob, dtype=float)

        f1_list = []
        f2_list = []
        recall_list = []
        precision_list = []

        for t in self.thresholds:
            preds = (y_prob >= t).astype(int)
            f1_list.append(f1_score(y_true, preds, pos_label=1, zero_division=0))
            f2_list.append(fbeta_score(y_true, preds, beta=2.0, pos_label=1, zero_division=0))
            recall_list.append(recall_score(y_true, preds, pos_label=1, zero_division=0))
            precision_list.append(precision_score(y_true, preds, pos_label=1, zero_division=0))

        # 1. Best F1
        best_f1_idx = int(np.argmax(f1_list))
        f1_optimal = float(self.thresholds[best_f1_idx])

        # 2. Best F2
        best_f2_idx = int(np.argmax(f2_list))
        f2_optimal = float(self.thresholds[best_f2_idx])

        # 3. High Recall (>= 0.95)
        high_rec_candidates = [self.thresholds[i] for i, r in enumerate(recall_list) if r >= 0.95]
        high_recall_95 = float(max(high_rec_candidates)) if high_rec_candidates else float(self.thresholds[0])

        self.optimal_thresholds = {
            'f1_optimal': round(f1_optimal, 4),
            'f2_optimal': round(f2_optimal, 4),
            'high_recall_95': round(high_recall_95, 4),
            'default_50': 0.50,
            'max_f1_val': round(float(f1_list[best_f1_idx]), 4),
            'max_f2_val': round(float(f2_list[best_f2_idx]), 4)
        }
        return self.optimal_thresholds


def categorize_error_cases(
    df: pd.DataFrame,
    prob_col: str = 'damage_probability',
    target_col: str = 'label',
    threshold: float = 0.50
) -> Dict[str, pd.DataFrame]:
    """
    Splits predictions into analytical buckets:
    - true_positives
    - true_negatives
    - false_positives (Over-triaged)
    - false_negatives (Missed damage - high operational risk)
    - borderline_uncertain (Probabilities between 0.40 and 0.60)
    """
    df_eval = df.copy()
    y_true = df_eval[target_col].astype(int)
    y_prob = df_eval[prob_col].astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    tp_df = df_eval[(y_true == 1) & (y_pred == 1)]
    tn_df = df_eval[(y_true == 0) & (y_pred == 0)]
    fp_df = df_eval[(y_true == 0) & (y_pred == 1)]
    fn_df = df_eval[(y_true == 1) & (y_pred == 0)]
    borderline_df = df_eval[(y_prob >= 0.40) & (y_prob <= 0.60)]

    return {
        'true_positives': tp_df,
        'true_negatives': tn_df,
        'false_positives': fp_df,
        'false_negatives': fn_df,
        'borderline_uncertain': borderline_df
    }
