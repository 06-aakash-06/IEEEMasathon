"""
scripts/train_autoencoder.py - Trains the reconstruction autoencoder used by the
counterfactual explainer (Screen 3, "expected undamaged" panel).

CRITICAL: trains on undamaged tiles from the TRAINING split only. The model must never see
a damaged tile -- its usefulness depends entirely on having no representation of damage, so
that reconstructing a damaged input produces a large structural residual.

Validation uses undamaged VALIDATION-split tiles (reconstruction quality on held-out intact
scenes). Damaged tiles are reported separately as a sanity check: mean residual on damaged
tiles should be clearly higher than on undamaged ones.

Usage:
    python3 scripts/train_autoencoder.py --epochs 30 --batch_size 64 --num_workers 6
"""
import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.config.config import get_default_config, get_device
from src.data.splits import load_clean_splits
from src.models.autoencoder import ReconstructionAutoencoder
from src.training.ssim import SSIMMSELoss, ssim_dissimilarity_map


class TileReconstructionDataset(Dataset):
    """Returns each tile as a [0, 1] RGB tensor; the target is the input itself."""

    def __init__(self, filepaths, image_size: int = 128, augment: bool = False):
        self.filepaths = list(filepaths)
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        path = self.filepaths[idx]
        img = Image.open(path).convert("RGB")
        if img.size != (self.image_size, self.image_size):
            img = img.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)

        if self.augment:
            # D4 dihedral only: flips/rotations preserve the reconstruction target exactly,
            # unlike color jitter which would teach the model to undo lighting changes.
            k = np.random.randint(0, 4)
            if k:
                img = img.rotate(90 * k, expand=False)
            if np.random.rand() < 0.5:
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        arr = np.asarray(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1)


def _resolve_paths(df, project_root: Path):
    paths = []
    for fp in df["filepath"]:
        p = Path(fp)
        if not p.is_absolute():
            p = project_root / p
        if p.exists():
            paths.append(str(p))
    return paths


def parse_args():
    ap = argparse.ArgumentParser(description="Train the undamaged-only reconstruction autoencoder.")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.85, help="SSIM weight in the combined loss")
    ap.add_argument("--base_channels", type=int, default=32)
    ap.add_argument("--latent_channels", type=int, default=256)
    ap.add_argument("--max_train", type=int, default=None, help="Cap training tiles (smoke tests)")
    ap.add_argument("--output", type=str, default="experiments/results/autoencoder_best.pt")
    return ap.parse_args()


def main():
    args = parse_args()
    config = get_default_config()
    device = get_device()
    image_size = config.data.target_image_size
    print(f"Device: {device} | image size: {image_size}")

    train_df, val_df, _ = load_clean_splits()

    # The entire premise: undamaged tiles only, from the training partition only.
    safe_train = train_df[train_df["label"] == 0]
    safe_val = val_df[val_df["label"] == 0]
    damaged_val = val_df[val_df["label"] == 1]

    train_paths = _resolve_paths(safe_train, PROJECT_ROOT)
    val_paths = _resolve_paths(safe_val, PROJECT_ROOT)
    damaged_paths = _resolve_paths(damaged_val, PROJECT_ROOT)

    if args.max_train:
        train_paths = train_paths[: args.max_train]
        val_paths = val_paths[: max(1, args.max_train // 4)]
        damaged_paths = damaged_paths[: max(1, args.max_train // 4)]

    if not train_paths:
        raise SystemExit("No undamaged training tiles found on disk. Run scripts/prepare_data.py first.")

    print(f"Undamaged train tiles: {len(train_paths):,} | undamaged val: {len(val_paths):,} "
          f"| damaged val (sanity check only): {len(damaged_paths):,}")

    loader_kwargs = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=False)
    train_loader = DataLoader(TileReconstructionDataset(train_paths, image_size, augment=True),
                              shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(TileReconstructionDataset(val_paths, image_size), shuffle=False, **loader_kwargs)
    damaged_loader = DataLoader(TileReconstructionDataset(damaged_paths, image_size), shuffle=False, **loader_kwargs)

    model = ReconstructionAutoencoder(
        base_channels=args.base_channels, latent_channels=args.latent_channels
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Autoencoder parameters: {n_params:,}")

    criterion = SSIMMSELoss(alpha=args.alpha)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    out_path = PROJECT_ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, _ = criterion(model(batch), batch)
            loss.backward()
            optimizer.step()
            running += float(loss.detach())
        train_loss = running / max(len(train_loader), 1)

        model.eval()
        val_running, val_ssim = 0.0, 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                loss, parts = criterion(model(batch), batch)
                val_running += float(loss)
                val_ssim += parts["ssim"]
        val_loss = val_running / max(len(val_loader), 1)
        val_ssim = val_ssim / max(len(val_loader), 1)
        scheduler.step()

        marker = ""
        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_config": {"base_channels": args.base_channels, "latent_channels": args.latent_channels},
                "image_size": image_size,
                "epoch": epoch,
                "val_loss": val_loss,
                "val_ssim": val_ssim,
                "trained_on": "undamaged_train_split_only",
            }, out_path)
            marker = "  <- saved"

        print(f"epoch {epoch:3d}/{args.epochs}  train {train_loss:.4f}  val {val_loss:.4f}  "
              f"val_ssim {val_ssim:.4f}  {time.time() - t0:.1f}s{marker}")

    # Separation check: the residual must be larger on damaged tiles than on undamaged ones.
    # This is a diagnostic, not a threshold the app depends on.
    def mean_residual(loader) -> float:
        if len(loader) == 0:
            return float("nan")
        model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                d = ssim_dissimilarity_map(model(batch), batch)
                total += float(d.mean()) * batch.size(0)
                n += batch.size(0)
        return total / max(n, 1)

    safe_residual = mean_residual(val_loader)
    damaged_residual = mean_residual(damaged_loader)
    print(f"\nMean structural residual — undamaged val: {safe_residual:.4f} | damaged val: {damaged_residual:.4f}")
    if damaged_residual > safe_residual:
        print(f"Separation OK: damaged residual is {damaged_residual / max(safe_residual, 1e-8):.2f}x the undamaged residual.")
    else:
        print("Separation weak: damaged residual is not above undamaged. Consider more epochs.")
    print(f"Saved best checkpoint to {out_path}")


if __name__ == "__main__":
    main()
