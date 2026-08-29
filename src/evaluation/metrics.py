"""
src/evaluation/metrics.py - Reusable evaluation metrics for post-disaster damage assessment.
The positive class is explicitly defined as `damage` (index 1).
Primary operational metrics: Damage Recall, Damage F1, and PR-AUC.
"""
from typing import Dict, Any, Union, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


def compute_all_metrics(
    y_true: Union[np.ndarray, list],
    y_prob: Union[np.ndarray, list],
    threshold: float = 0.50
) -> Dict[str, Any]:
    """
    Computes a comprehensive dictionary of evaluation metrics.
    
    Parameters:
        y_true: Ground truth binary labels (0 = no_damage, 1 = damage)
        y_prob: Predicted probability for class 1 (damage)
        threshold: Decision threshold for converting probabilities to binary predictions
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    # Core Metrics (Positive Class = damage / 1)
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    dmg_prec = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    dmg_rec = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    dmg_f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average='macro', zero_division=0))

    # Area Under Curves
    try:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        pr_auc = float(average_precision_score(y_true, y_prob))
    except Exception:
        roc_auc = 0.5
        pr_auc = 0.5

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_norm = confusion_matrix(y_true, y_pred, labels=[0, 1], normalize='true')

    tn, fp, fn, tp = cm.ravel()

    return {
        'threshold': round(threshold, 4),
        'accuracy': round(acc, 4),
        'balanced_accuracy': round(bal_acc, 4),
        'damage_precision': round(dmg_prec, 4),
        'damage_recall': round(dmg_rec, 4),
        'damage_f1': round(dmg_f1, 4),
        'macro_f1': round(macro_f1, 4),
        'roc_auc': round(roc_auc, 4),
        'pr_auc': round(pr_auc, 4),
        'tp': int(tp),
        'fp': int(fp),
        'fn': int(fn),
        'tn': int(tn),
        'confusion_matrix': cm.tolist(),
        'confusion_matrix_normalized': cm_norm.round(4).tolist()
    }
