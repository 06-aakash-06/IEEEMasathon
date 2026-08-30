"""
Evaluation metrics, curves, and threshold optimization module.
"""
from src.evaluation.metrics import compute_all_metrics
from src.evaluation.curves import compute_curve_data, plot_evaluation_curves
from src.evaluation.error_analysis import ThresholdOptimizer, categorize_error_cases

__all__ = [
    "compute_all_metrics",
    "compute_curve_data",
    "plot_evaluation_curves",
    "ThresholdOptimizer",
    "categorize_error_cases"
]
