"""
app/components/charts.py - Reusable distribution and gauge charts using Matplotlib/Plotly.
"""
from typing import Dict
import matplotlib.pyplot as plt
import numpy as np


def create_model_agreement_bar(model_predictions: Dict[str, float]) -> plt.Figure:
    """Creates a horizontal bar chart displaying individual ensemble model probabilities."""
    fig, ax = plt.subplots(figsize=(8, 3.2))
    models = list(model_predictions.keys())
    probs = [model_predictions[m] * 100.0 for m in models]
    
    colors = ['#E53935' if p >= 50.0 else '#43A047' for p in probs]
    y_pos = np.arange(len(models))

    ax.barh(y_pos, probs, color=colors, height=0.55)
    ax.axvline(50, color='grey', linestyle='--', alpha=0.7, label='50% Threshold')
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(models, fontsize=10, fontweight='bold')
    ax.set_xlim(0, 100)
    ax.set_xlabel("Damage Probability (%)", fontsize=10)
    ax.set_title("Multi-Model Vision Ensemble Breakdown", fontsize=11, fontweight='bold')

    for i, v in enumerate(probs):
        ax.text(v + 1.5, i, f"{v:.1f}%", va='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    return fig
