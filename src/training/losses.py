"""
src/training/losses.py - Loss functions tailored for imbalanced post-disaster satellite imagery.
"""
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedBCEWithLogitsLoss(nn.Module):
    """
    Binary Cross Entropy with class weight balancing and logits input.
    """
    def __init__(self, pos_weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # If logits is [B, 2], extract positive class logits [B] or use cross entropy
        if logits.ndim == 2 and logits.shape[1] == 2:
            return F.cross_entropy(logits, targets, weight=self.pos_weight)
        
        # Binary [B] or [B, 1]
        targets_f = targets.float().view(-1)
        logits_f = logits.view(-1)
        return F.binary_cross_entropy_with_logits(
            logits_f, targets_f, pos_weight=self.pos_weight
        )


class FocalLoss(nn.Module):
    """
    Focal Loss for focusing training on hard satellite classification examples.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """
    def __init__(self, alpha: Optional[float] = 0.67, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss
        
        if self.alpha is not None:
            alpha_t = torch.where(targets == 1, self.alpha, 1.0 - self.alpha)
            focal_loss = alpha_t * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Cross Entropy with label smoothing to prevent overconfident damage predictions.
    """
    def __init__(self, smoothing: float = 0.05):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, targets, label_smoothing=self.smoothing)


def get_loss_fn(
    name: str = "weighted_bce",
    class_weights: Optional[torch.Tensor] = None,
    focal_gamma: float = 2.0,
    label_smoothing: float = 0.05
) -> nn.Module:
    """Factory to create loss function."""
    clean_name = name.lower()
    if clean_name in ("weighted_bce", "bce", "ce"):
        return WeightedBCEWithLogitsLoss(pos_weight=class_weights)
    elif clean_name == "focal":
        return FocalLoss(gamma=focal_gamma)
    elif clean_name == "label_smoothing":
        return LabelSmoothingCrossEntropy(smoothing=label_smoothing)
    else:
        return nn.CrossEntropyLoss(weight=class_weights)
