"""
scripts/fit_ensemble.py - Fits the ensemble stacker (LogisticRegression and LightGBM) on a
validation-split sample, keeps whichever generalizes better, and saves the fitted
EnsembleStacker (meta-model + Platt calibrator) to disk for the live pipeline to load.

Never touches the blind test split -- strictly validation-only, per spec.

VLM (Moondream2) inference is comparatively expensive, so the sample size is capped by
default; raise --n_samples if you have time/bandwidth to spare.
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score

from src.config.config import get_default_config, get_device
from src.inference.model_loader import load_ensemble_models
from src.ensemble.stacker import EnsembleStacker
from src.data.splits import load_clean_splits


def parse_args():
    parser = argparse.ArgumentParser(description="Fit and select the ensemble stacker on the validation split.")
    parser.add_argument("--n_samples", type=int, default=500, help="Stratified validation sample size")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    config = get_default_config()
    device = get_device()
    print(f"Device: {device}")

    print("Loading ensemble members...")
    models, status, _extras = load_ensemble_models(config, device)
    print("Active members:", sorted(models.keys()))
    for name, s in status.items():
        print(f"  - {name}: {s['state']} ({s['detail']})")

    if len(models) < 2:
        print("❌ Need at least 2 active ensemble members to fit a stacker. Aborting.")
        sys.exit(1)

    _, val_df, _ = load_clean_splits()
    n = min(args.n_samples, len(val_df))
    sample_df, _ = train_test_split(
        val_df, train_size=n, stratify=val_df['label'] if 'label' in val_df.columns else None,
        random_state=args.seed
    )
    print(f"Sampled {len(sample_df)} validation tiles for stacker fitting.")

    from PIL import Image
    from src.data.transforms import get_val_transforms
    transform = get_val_transforms(image_size=config.data.target_image_size)

    per_model_probs = {name: [] for name in models.keys()}
    labels = []

    print("Running ensemble members over the validation sample...")
    for i, (_, row) in enumerate(sample_df.iterrows()):
        img_path = PROJECT_ROOT / row['filepath']
        try:
            pil_img = Image.open(img_path).convert('RGB')
        except Exception:
            continue
        tensor = transform(pil_img).unsqueeze(0).to(device)

        for name, model in models.items():
            try:
                if name == "vlm" and hasattr(model, "assess_image"):
                    result = model.assess_image(pil_img)
                    prob = float(result["damage_score"])
                else:
                    import torch
                    with torch.no_grad():
                        prob = float(model.get_damage_probability(tensor)[0].item())
            except Exception:
                prob = 0.5
            per_model_probs[name].append(prob)

        labels.append(int(row['label']))
        if (i + 1) % 50 == 0:
            print(f"  ...{i + 1}/{len(sample_df)}")

    y = np.array(labels)
    val_predictions = {name: np.array(probs) for name, probs in per_model_probs.items()}

    # Internal split of the sample: fit on 80%, compare candidates on the held-out 20%.
    idx = np.arange(len(y))
    idx_fit, idx_holdout = train_test_split(idx, test_size=0.2, stratify=y, random_state=args.seed)

    def subset(preds, indices):
        return {k: v[indices] for k, v in preds.items()}

    candidates = {}
    for stacker_type in ["logistic_regression", "lightgbm"]:
        stacker = EnsembleStacker(stacker_type=stacker_type, enable_calibration=False)
        stacker.fit(subset(val_predictions, idx_fit), y[idx_fit])
        holdout_probs = stacker._compute_raw_ensemble_probs(subset(val_predictions, idx_holdout))
        holdout_preds = (holdout_probs >= 0.5).astype(int)
        f1 = f1_score(y[idx_holdout], holdout_preds)
        try:
            auc = roc_auc_score(y[idx_holdout], holdout_probs)
        except Exception:
            auc = float('nan')
        candidates[stacker_type] = {"f1": f1, "auc": auc}
        print(f"[{stacker_type}] holdout F1={f1:.4f} ROC-AUC={auc:.4f}")

    best_type = max(candidates, key=lambda k: candidates[k]["f1"])
    print(f"\n✅ Selected stacker: {best_type} (holdout F1={candidates[best_type]['f1']:.4f})")

    # Refit the winner on the FULL validation sample, with calibration.
    final_stacker = EnsembleStacker(stacker_type=best_type, enable_calibration=True)
    final_stacker.fit(val_predictions, y)

    out_path = Path(config.ensemble.stacker_artifact_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_stacker, str(out_path))
    print(f"Saved fitted stacker to {out_path}")


if __name__ == "__main__":
    main()
