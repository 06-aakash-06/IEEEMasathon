"""
src/training/trainer.py - PyTorch Training and Validation Engine.
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.training.checkpoints import save_checkpoint


class Trainer:
    """
    Modular Trainer for training and validating vision damage assessment models.
    """
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        loss_fn: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        device: Optional[torch.device] = None,
        experiment_name: str = "model",
        output_dir: Optional[Union[str, Path]] = None,
        early_stopping_patience: int = 4,
        target_metric: str = "f1"  # 'f1', 'recall', 'loss'
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device or torch.device("cpu")
        self.experiment_name = experiment_name
        self.output_dir = Path(output_dir) if output_dir else Path("experiments/results")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.patience = early_stopping_patience
        self.target_metric = target_metric
        self.model.to(self.device)
        self.history: List[Dict[str, Any]] = []

    def train_epoch(self) -> float:
        """Runs one full training epoch."""
        self.model.train()
        total_loss = 0.0
        n_batches = len(self.train_loader)

        for batch_idx, (images, targets, _) in enumerate(self.train_loader):
            images = images.to(self.device)
            targets = targets.to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(images)
            loss = self.loss_fn(logits, targets)
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def evaluate(self, loader: Optional[DataLoader] = None) -> Dict[str, float]:
        """
        Evaluates model on given DataLoader (defaults to val_loader).
        Computes Damage Precision, Recall, F1, Accuracy, and PR-AUC.
        """
        eval_loader = loader or self.val_loader
        self.model.eval()
        total_loss = 0.0
        
        all_preds = []
        all_probs = []
        all_targets = []

        for images, targets, _ in eval_loader:
            images = images.to(self.device)
            targets = targets.to(self.device)

            logits = self.model(images)
            loss = self.loss_fn(logits, targets)
            total_loss += loss.item()

            if hasattr(self.model, 'get_damage_probability'):
                probs = self.model.get_damage_probability(images).cpu().numpy()
            else:
                probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()

            preds = (probs >= 0.5).astype(int)
            
            all_probs.extend(probs.tolist())
            all_preds.extend(preds.tolist())
            all_targets.extend(targets.cpu().numpy().tolist())

        y_true = np.array(all_targets)
        y_pred = np.array(all_preds)
        y_prob = np.array(all_probs)

        # Compute core metrics (Positive class = 1 / damage)
        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))
        tn = int(np.sum((y_true == 0) & (y_pred == 0)))

        accuracy = (tp + tn) / max(len(y_true), 1)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = (2 * precision * recall) / max(precision + recall, 1e-8)

        # Scikit-learn ROC-AUC & PR-AUC if available
        try:
            from sklearn.metrics import roc_auc_score, average_precision_score
            roc_auc = float(roc_auc_score(y_true, y_prob))
            pr_auc = float(average_precision_score(y_true, y_prob))
        except Exception:
            roc_auc = 0.5
            pr_auc = 0.5

        val_loss = total_loss / max(len(eval_loader), 1)

        return {
            'loss': val_loss,
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'roc_auc': float(roc_auc),
            'pr_auc': float(pr_auc),
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'tn': tn
        }

    def fit(self, epochs: int = 10) -> Dict[str, Any]:
        """Runs the complete training loop with validation and early stopping."""
        best_val_score = -1.0 if self.target_metric != 'loss' else float('inf')
        patience_counter = 0
        best_checkpoint_path = self.output_dir / f"{self.experiment_name}_best.pt"

        print(f"Starting training '{self.experiment_name}' on {self.device} for {epochs} epochs...")

        for epoch in range(1, epochs + 1):
            start_time = time.time()
            train_loss = self.train_epoch()
            val_metrics = self.evaluate(self.val_loader)
            elapsed = time.time() - start_time

            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['loss'])
                else:
                    self.scheduler.step()

            # Metric for early stopping
            if self.target_metric == 'loss':
                current_score = -val_metrics['loss']
            elif self.target_metric == 'recall':
                current_score = val_metrics['recall']
            else:
                current_score = val_metrics['f1']

            is_best = current_score > best_val_score
            if is_best:
                best_val_score = current_score
                patience_counter = 0
                save_checkpoint(
                    model=self.model,
                    filepath=best_checkpoint_path,
                    optimizer=self.optimizer,
                    epoch=epoch,
                    val_metrics=val_metrics,
                    config={'experiment_name': self.experiment_name}
                )
            else:
                patience_counter += 1

            epoch_log = {
                'epoch': epoch,
                'train_loss': train_loss,
                'val_loss': val_metrics['loss'],
                'val_accuracy': val_metrics['accuracy'],
                'val_precision': val_metrics['precision'],
                'val_recall': val_metrics['recall'],
                'val_f1': val_metrics['f1'],
                'val_pr_auc': val_metrics['pr_auc'],
                'is_best': is_best,
                'time_sec': elapsed
            }
            self.history.append(epoch_log)

            print(f"Epoch {epoch:02d}/{epochs:02d} [{elapsed:.1f}s] - "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_metrics['loss']:.4f} | "
                  f"Val F1: {val_metrics['f1']:.4f} | "
                  f"Val Recall: {val_metrics['recall']:.4f} "
                  f"{'(*Best)' if is_best else ''}")

            if patience_counter >= self.patience:
                print(f"Early stopping triggered after {epoch} epochs (patience={self.patience}).")
                break

        return {
            'best_checkpoint': str(best_checkpoint_path),
            'history': self.history,
            'best_score': best_val_score
        }
