"""
scripts/fit_remoteclip_centroids.py - Precomputes RemoteCLIP frozen-embedding class centroids
(mean damage / no_damage embedding vectors) from the TRAINING split only.

This is NOT a classifier (see scripts/fit_remoteclip_head.py for that). It powers a single
diagnostic signal on Screen 3's uncertainty panel: how close a new tile's frozen RemoteCLIP
embedding sits to the "typical damage" vs. "typical no-damage" embedding neighborhood observed
in training -- a rough corpus-similarity / out-of-distribution gauge, independent of whatever
sklearn head is (or isn't) fitted on top of the same backbone.
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import joblib
from PIL import Image

from src.config.config import get_default_config, get_device
from src.data.splits import load_clean_splits
from src.data.transforms import get_val_transforms
from src.models.remoteclip import RemoteCLIPClassifier

OUTPUT_PATH = PROJECT_ROOT / "experiments" / "results" / "remoteclip" / "remoteclip_centroids.joblib"


def parse_args():
    parser = argparse.ArgumentParser(description="Fit RemoteCLIP embedding class centroids on the training split.")
    parser.add_argument("--n_per_class", type=int, default=250)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    config = get_default_config()
    device = get_device()
    print(f"Device: {device}")

    model = RemoteCLIPClassifier(num_classes=2)
    model.to(device)
    model.eval()
    if not model.has_domain_weights:
        print("RemoteCLIP domain weights not found -- centroids would be meaningless on a random backbone. Aborting.")
        sys.exit(1)

    train_df, _, _ = load_clean_splits()
    # Match the pipeline's runtime preprocessing size exactly (RemoteCLIP upsamples to 224
    # internally either way, but keeping the input pipeline identical avoids any drift).
    transform = get_val_transforms(image_size=config.data.target_image_size)

    centroids = {}
    for label_val, label_name in [(1, "damage"), (0, "no_damage")]:
        subset = train_df[train_df["label"] == label_val]
        n = min(args.n_per_class, len(subset))
        sample = subset.sample(n=n, random_state=args.seed)
        print(f"Embedding {n} '{label_name}' training tiles...")

        embeddings = []
        batch = []
        for _, row in sample.iterrows():
            img_path = PROJECT_ROOT / row["filepath"]
            try:
                img = Image.open(img_path).convert("RGB")
                batch.append(transform(img))
            except Exception as e:
                print(f"  skip {img_path}: {e}")
                continue
            if len(batch) == args.batch_size:
                x = torch.stack(batch).to(device)
                with torch.no_grad():
                    feat = model.extract_features(x)
                embeddings.append(feat.cpu().numpy())
                batch = []
        if batch:
            x = torch.stack(batch).to(device)
            with torch.no_grad():
                feat = model.extract_features(x)
            embeddings.append(feat.cpu().numpy())

        all_embeddings = np.concatenate(embeddings, axis=0)
        centroid = all_embeddings.mean(axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
        centroids[label_name] = centroid
        print(f"  centroid shape: {centroid.shape}, from {len(all_embeddings)} embeddings")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(centroids, OUTPUT_PATH)
    print(f"Saved centroids to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
