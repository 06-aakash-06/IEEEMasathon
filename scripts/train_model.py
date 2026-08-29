"""
scripts/train_model.py - Command-Line Interface for Training Vision Damage Models.
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from src.config.config import get_device, AppConfig, get_default_config
from src.data.dataset import create_dataloaders, compute_class_weights
from src.data.splits import load_clean_splits
from src.models.registry import create_model, list_models
from src.training.losses import get_loss_fn
from src.training.trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train a vision model on post-disaster satellite imagery.")
    parser.add_argument("--model", type=str, default="baseline_cnn", choices=list_models(), help="Model architecture")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--image_size", type=int, default=128, help="Input tile size (128 for native, 224 for transfer)")
    parser.add_argument("--loss", type=str, default="weighted_bce", choices=["weighted_bce", "focal", "ce"])
    parser.add_argument("--patience", type=int, default=4, help="Early stopping patience")
    parser.add_argument("--output_dir", type=str, default="experiments/results", help="Checkpoint output directory")
    parser.add_argument("--pretrained", dest="pretrained", action="store_true", default=True,
                         help="Initialize backbone from ImageNet pretrained weights (default: on)")
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false",
                         help="Train backbone from random initialization")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume weights from")
    parser.add_argument("--num_workers", type=int, default=6, help="DataLoader worker processes (0 = main process only)")
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 70)
    print(f"🚀 TRAINING MODEL: {args.model.upper()}")
    print("=" * 70)

    device = get_device()
    print(f"Using Compute Device: {device}")

    # 1. Load Data
    print("Loading data partitions...")
    train_df, _, _ = load_clean_splits()
    class_weights = compute_class_weights(train_df).to(device)
    print(f"Calculated class weights: {class_weights.cpu().numpy()}")

    loaders = create_dataloaders(
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )

    # 2. Instantiate Model
    print(f"Instantiating model '{args.model}' (pretrained={args.pretrained})...")
    model = create_model(args.model, num_classes=2, pretrained=args.pretrained)
    if args.resume:
        from src.training.checkpoints import load_checkpoint
        print(f"Resuming weights from checkpoint: {args.resume}")
        load_checkpoint(args.resume, model=model, device=device)
    model.to(device)

    # 3. Setup Optimizer & Loss
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    loss_fn = get_loss_fn(args.loss, class_weights=class_weights)

    # 4. Train
    trainer = Trainer(
        model=model,
        train_loader=loaders['train'],
        val_loader=loaders['val'],
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        experiment_name=args.model,
        output_dir=args.output_dir,
        early_stopping_patience=args.patience,
        target_metric="f1"
    )

    result = trainer.fit(epochs=args.epochs)
    print("\n" + "=" * 70)
    print(f"✅ Training completed! Best checkpoint saved to: {result['best_checkpoint']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
