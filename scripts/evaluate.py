"""
scripts/evaluate.py - Comprehensive Model and Ensemble Evaluation CLI Script.
"""
import argparse
import sys
from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import torch

from src.config.config import get_device
from src.data.dataset import create_dataloaders
from src.models.registry import create_model
from src.training.checkpoints import load_checkpoint
from src.evaluation.metrics import compute_all_metrics
from src.evaluation.curves import compute_curve_data, plot_evaluation_curves
from src.evaluation.error_analysis import ThresholdOptimizer


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a model checkpoint or pipeline on validation/test sets.")
    parser.add_argument("--model", type=str, default="baseline_cnn", help="Model name")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint .pt file")
    parser.add_argument("--split", type=str, default="validation", choices=["validation", "test"], help="Evaluation partition")
    parser.add_argument("--threshold", type=float, default=0.50, help="Classification threshold")
    parser.add_argument("--output_dir", type=str, default="outputs/reports", help="Output directory for reports")
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 70)
    print(f"📊 EVALUATING MODEL: {args.model.upper()} ON {args.split.upper()} SET")
    print("=" * 70)

    device = get_device()
    loaders = create_dataloaders(image_size=128, batch_size=32)
    loader = loaders['val'] if args.split == 'validation' else loaders['test']

    # Load Model
    model = create_model(args.model, num_classes=2)
    if args.checkpoint and Path(args.checkpoint).exists():
        print(f"Loading checkpoint from: {args.checkpoint}")
        load_checkpoint(args.checkpoint, model=model, device=device)
    model.to(device)
    model.eval()

    all_targets = []
    all_probs = []

    print("Running forward evaluation passes...")
    with torch.no_grad():
        for images, targets, _ in loader:
            images = images.to(device)
            if hasattr(model, 'get_damage_probability'):
                probs = model.get_damage_probability(images).cpu().numpy()
            else:
                logits = model(images)
                probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()

            all_probs.extend(probs.tolist())
            all_targets.extend(targets.numpy().tolist())

    y_true = np.array(all_targets)
    y_prob = np.array(all_probs)

    # 1. Compute Metrics
    metrics = compute_all_metrics(y_true, y_prob, threshold=args.threshold)
    print("\n" + "-" * 40)
    print(f"Damage Recall:    {metrics['damage_recall'] * 100:.2f}%")
    print(f"Damage F1:        {metrics['damage_f1'] * 100:.2f}%")
    print(f"Damage Precision: {metrics['damage_precision'] * 100:.2f}%")
    print(f"PR-AUC:           {metrics['pr_auc']:.4f}")
    print(f"ROC-AUC:          {metrics['roc_auc']:.4f}")
    print(f"Accuracy:         {metrics['accuracy'] * 100:.2f}%")
    print("-" * 40)

    # 2. Optimize Threshold if validation set
    if args.split == 'validation':
        optimizer = ThresholdOptimizer()
        opt_thresh = optimizer.fit(y_true, y_prob)
        print(f"\nOptimal Thresholds (Validation):")
        print(f"  • F1-Optimal:   {opt_thresh['f1_optimal']:.2f} (Max F1: {opt_thresh['max_f1_val']:.4f})")
        print(f"  • F2-Optimal:   {opt_thresh['f2_optimal']:.2f} (Max F2: {opt_thresh['max_f2_val']:.4f})")
        print(f"  • 95% Recall:   {opt_thresh['high_recall_95']:.2f}")

    # 3. Generate Evaluation Curves Plot
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    curve_data = compute_curve_data(y_true, y_prob)
    plot_path = out_dir / f"{args.model}_{args.split}_curves.png"
    plot_evaluation_curves(curve_data, save_path=plot_path, title_prefix=f"{args.model.upper()} ({args.split})")
    print(f"\nDiagnostic curve plots saved to: {plot_path}")

    # 4. Save JSON Report
    json_path = out_dir / f"{args.model}_{args.split}_metrics.json"
    with open(json_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics JSON report saved to: {json_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
