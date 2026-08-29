"""
scripts/fit_remoteclip_head.py - Fits a sklearn LogisticRegression head on frozen RemoteCLIP
embeddings (train split), per spec: "frozen embeddings + a sklearn LogisticRegression head
(no fine-tuning of the backbone)".

Only meaningful once experiments/results/remoteclip/RemoteCLIP-ViT-B-32.pt has been downloaded
(see scripts/download_remoteclip_weights.py) -- fitting against a randomly-initialized backbone
produces a head that is discarded/refit once real weights are available.
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from src.config.config import get_device
from src.data.dataset import create_dataloaders
from src.models.remoteclip import RemoteCLIPClassifier, DEFAULT_CHECKPOINT_PATH, DEFAULT_HEAD_PATH


def extract_embeddings(model, loader, device, max_samples=None):
    feats, labels = [], []
    n_seen = 0
    with torch.no_grad():
        for images, targets, _ in loader:
            images = images.to(device)
            f = model.extract_features(images).cpu().numpy()
            feats.append(f)
            labels.append(targets.numpy())
            n_seen += len(targets)
            if max_samples and n_seen >= max_samples:
                break
    return np.concatenate(feats, axis=0), np.concatenate(labels, axis=0)


def main():
    parser = argparse.ArgumentParser(description="Fit sklearn LogisticRegression head on frozen RemoteCLIP embeddings.")
    parser.add_argument("--max_train_samples", type=int, default=6000, help="Cap on training embeddings extracted (speed)")
    args = parser.parse_args()

    if not DEFAULT_CHECKPOINT_PATH.exists():
        print(f"⚠️  RemoteCLIP domain checkpoint not found at {DEFAULT_CHECKPOINT_PATH}.")
        print("   Fitting the head against a RANDOM backbone anyway would produce a useless model.")
        print("   Run scripts/download_remoteclip_weights.py first, or wait for the background download.")
        sys.exit(1)

    device = get_device()
    print(f"Using device: {device}")

    print("Loading RemoteCLIP backbone with domain weights...")
    model = RemoteCLIPClassifier(num_classes=2)
    if not model.has_domain_weights:
        print("❌ Checkpoint exists but failed to load into the backbone. Aborting.")
        sys.exit(1)
    model.to(device)
    model.eval()

    loaders = create_dataloaders(image_size=128, batch_size=64, num_workers=0)

    print(f"Extracting frozen embeddings on train split (cap={args.max_train_samples})...")
    X_train, y_train = extract_embeddings(model, loaders['train'], device, max_samples=args.max_train_samples)
    print(f"Train embeddings: {X_train.shape}")

    print("Extracting frozen embeddings on validation split...")
    X_val, y_val = extract_embeddings(model, loaders['val'], device)
    print(f"Val embeddings: {X_val.shape}")

    print("Fitting LogisticRegression head...")
    head = LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced')
    head.fit(X_train, y_train)

    val_probs = head.predict_proba(X_val)[:, 1]
    val_preds = (val_probs >= 0.5).astype(int)
    f1 = f1_score(y_val, val_preds)
    auc = roc_auc_score(y_val, val_probs)
    print(f"Validation F1: {f1:.4f} | ROC-AUC: {auc:.4f}")

    DEFAULT_HEAD_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(head, str(DEFAULT_HEAD_PATH))
    print(f"✅ Saved sklearn head to {DEFAULT_HEAD_PATH}")


if __name__ == "__main__":
    main()
