"""
src/evaluation/curves.py - Generation of ROC, PR, and Threshold Optimization Curves.
"""
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, Union
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, auc, f1_score, recall_score, precision_score


def compute_curve_data(
    y_true: Union[np.ndarray, list],
    y_prob: Union[np.ndarray, list]
) -> Dict[str, Any]:
    """
    Computes all curve arrays for ROC, PR, and Threshold vs Metric plots.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    # 1. ROC Curve
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_prob)
    roc_auc_val = float(auc(fpr, tpr))

    # 2. PR Curve
    precisions, recalls, pr_thresholds = precision_recall_curve(y_true, y_prob)
    pr_auc_val = float(auc(recalls, precisions))

    # 3. Threshold Sweep for F1 & Recall
    sweep_thresholds = np.linspace(0.01, 0.99, 99)
    f1_scores = []
    recall_scores = []
    precision_scores = []

    for t in sweep_thresholds:
        preds = (y_prob >= t).astype(int)
        f1_scores.append(float(f1_score(y_true, preds, pos_label=1, zero_division=0)))
        recall_scores.append(float(recall_score(y_true, preds, pos_label=1, zero_division=0)))
        precision_scores.append(float(precision_score(y_true, preds, pos_label=1, zero_division=0)))

    return {
        'fpr': fpr.tolist(),
        'tpr': tpr.tolist(),
        'roc_thresholds': roc_thresholds.tolist(),
        'roc_auc': roc_auc_val,
        'precisions': precisions.tolist(),
        'recalls': recalls.tolist(),
        'pr_thresholds': pr_thresholds.tolist(),
        'pr_auc': pr_auc_val,
        'sweep_thresholds': sweep_thresholds.tolist(),
        'sweep_f1': f1_scores,
        'sweep_recall': recall_scores,
        'sweep_precision': precision_scores
    }


def plot_evaluation_curves(
    curve_data: Dict[str, Any],
    save_path: Optional[Union[str, Path]] = None,
    title_prefix: str = "Model"
) -> plt.Figure:
    """
    Creates a clean 4-panel diagnostic evaluation plot:
    1. ROC Curve
    2. Precision-Recall Curve
    3. Threshold vs F1 / Precision / Recall
    4. Operational Decision Trade-offs
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

    # Panel 1: ROC Curve
    ax = axes[0]
    ax.plot(curve_data['fpr'], curve_data['tpr'], color='#1f77b4', lw=2.5, label=f"ROC (AUC = {curve_data['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], color='grey', linestyle='--', lw=1.5)
    ax.set_title(f"{title_prefix}: ROC Curve", fontsize=13, fontweight='bold')
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate (Damage Recall)", fontsize=11)
    ax.legend(loc="lower right")

    # Panel 2: PR Curve
    ax = axes[1]
    ax.plot(curve_data['recalls'], curve_data['precisions'], color='#d62728', lw=2.5, label=f"PR (AUC = {curve_data['pr_auc']:.3f})")
    ax.set_title(f"{title_prefix}: Precision-Recall Curve", fontsize=13, fontweight='bold')
    ax.set_xlabel("Damage Recall", fontsize=11)
    ax.set_ylabel("Damage Precision", fontsize=11)
    ax.legend(loc="lower left")

    # Panel 3: Threshold vs Metrics
    ax = axes[2]
    thresholds = curve_data['sweep_thresholds']
    ax.plot(thresholds, curve_data['sweep_f1'], color='#2ca02c', lw=2.2, label="Damage F1")
    ax.plot(thresholds, curve_data['sweep_recall'], color='#ff7f0e', lw=2.2, label="Damage Recall")
    ax.plot(thresholds, curve_data['sweep_precision'], color='#9467bd', lw=1.8, linestyle='--', label="Damage Precision")
    
    # Mark optimal F1 threshold
    best_idx = np.argmax(curve_data['sweep_f1'])
    best_t = thresholds[best_idx]
    best_f1 = curve_data['sweep_f1'][best_idx]
    ax.axvline(best_t, color='black', linestyle=':', label=f"Optimal F1 ({best_t:.2f})")
    
    ax.set_title(f"{title_prefix}: Threshold Optimization", fontsize=13, fontweight='bold')
    ax.set_xlabel("Decision Threshold", fontsize=11)
    ax.set_ylabel("Metric Score", fontsize=11)
    ax.legend(loc="lower center")

    plt.tight_layout()

    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(path), dpi=200, bbox_inches='tight')

    return fig
