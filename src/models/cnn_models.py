"""
src/models/cnn_models.py - Convolutional Vision Models for Post-Disaster Satellite Damage Assessment.
Includes robust fallbacks for offline / standalone execution.
"""
from typing import Optional, Tuple, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.registry import register_model


# ---------------------------------------------------------------------------
# 1. Native Baseline Residual CNN (100% Dependency-Free PyTorch Implementation)
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.act(out + res)
        return out


@register_model("baseline_cnn")
@register_model("custom_cnn")
class NativeBaselineCNN(nn.Module):
    """
    4-Stage Residual CNN tailored for 128x128 satellite image tiles.
    Fast, reliable, and guaranteed to work with zero external library dependencies.
    """
    def __init__(self, num_classes: int = 2, in_channels: int = 3, dropout_rate: float = 0.2, **kwargs):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU()
        )

        # 4 Residual Stages
        self.stage1 = nn.Sequential(ConvBlock(32, 64, stride=2))    # 64x64
        self.stage2 = nn.Sequential(ConvBlock(64, 128, stride=2))   # 32x32
        self.stage3 = nn.Sequential(ConvBlock(128, 256, stride=2))  # 16x16
        self.stage4 = nn.Sequential(ConvBlock(256, 512, stride=2))  # 8x8

        # Head
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(512, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.forward_features(x)
        pooled = self.pool(feat).flatten(1)
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        return logits

    def get_damage_probability(self, x: torch.Tensor) -> torch.Tensor:
        """Returns P(damage) in [0, 1]."""
        logits = self.forward(x)
        probs = F.softmax(logits, dim=-1)
        return probs[:, 1]

    def get_gradcam_target_layer(self) -> nn.Module:
        """Returns the final convolutional layer for Grad-CAM."""
        return self.stage4[-1].conv2


# ---------------------------------------------------------------------------
# 2. ConvNeXt Classifier (ConvNeXt-Tiny with Timm / Torchvision / Native fallback)
# ---------------------------------------------------------------------------

@register_model("convnext")
@register_model("convnext_tiny")
class ConvNeXtClassifier(nn.Module):
    """
    ConvNeXt-Tiny architecture wrapper for modern hierarchical feature extraction.
    """
    def __init__(self, num_classes: int = 2, pretrained: bool = False, dropout_rate: float = 0.2, **kwargs):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = None
        self._target_layer = None

        # Attempt timm loading
        try:
            import timm
            self.backbone = timm.create_model(
                'convnext_tiny',
                pretrained=pretrained,
                num_classes=num_classes,
                drop_rate=dropout_rate
            )
            # Find last stage for Grad-CAM
            if hasattr(self.backbone, 'stages'):
                self._target_layer = self.backbone.stages[-1]
        except Exception:
            pass

        # Attempt torchvision loading if timm unavailable
        if self.backbone is None:
            try:
                import torchvision.models as models
                weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
                model = models.convnext_tiny(weights=weights)
                in_feat = model.classifier[2].in_features
                model.classifier[2] = nn.Linear(in_feat, num_classes)
                self.backbone = model
                self._target_layer = model.features[-1]
            except Exception:
                pass

        # Fallback to NativeBaselineCNN if timm and torchvision unavailable
        if self.backbone is None:
            self.backbone = NativeBaselineCNN(num_classes=num_classes, dropout_rate=dropout_rate)
            self._target_layer = self.backbone.get_gradcam_target_layer()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def get_damage_probability(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x)
        probs = F.softmax(logits, dim=-1)
        return probs[:, 1]

    def get_gradcam_target_layer(self) -> nn.Module:
        if self._target_layer is not None:
            return self._target_layer
        if hasattr(self.backbone, 'get_gradcam_target_layer'):
            return self.backbone.get_gradcam_target_layer()
        return list(self.backbone.children())[-2]


# ---------------------------------------------------------------------------
# 3. ResNet-50 Classifier (ImageNet or Remote-Sensing Weights)
# ---------------------------------------------------------------------------

@register_model("resnet50")
@register_model("resnet_rso")
class ResNet50Classifier(nn.Module):
    """
    ResNet-50 classifier wrapper with support for remote-sensing domain weights.
    """
    def __init__(self, num_classes: int = 2, pretrained: bool = False, weights_path: Optional[str] = None, **kwargs):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = None
        self._target_layer = None

        try:
            import torchvision.models as models
            weights = models.ResNet50_Weights.DEFAULT if pretrained and weights_path is None else None
            model = models.resnet50(weights=weights)
            in_feat = model.fc.in_features
            model.fc = nn.Linear(in_feat, num_classes)
            
            if weights_path is not None:
                try:
                    ckpt = torch.load(weights_path, map_location='cpu')
                    state_dict = ckpt.get('state_dict', ckpt)
                    model.load_state_dict(state_dict, strict=False)
                except Exception as e:
                    print(f"Notice: Could not load domain weights from {weights_path}: {e}")
                    
            self.backbone = model
            self._target_layer = model.layer4[-1]
        except Exception:
            pass

        # Fallback to NativeBaselineCNN if torchvision unavailable
        if self.backbone is None:
            self.backbone = NativeBaselineCNN(num_classes=num_classes)
            self._target_layer = self.backbone.get_gradcam_target_layer()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def get_damage_probability(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x)
        probs = F.softmax(logits, dim=-1)
        return probs[:, 1]

    def get_gradcam_target_layer(self) -> nn.Module:
        if self._target_layer is not None:
            return self._target_layer
        if hasattr(self.backbone, 'get_gradcam_target_layer'):
            return self.backbone.get_gradcam_target_layer()
        return list(self.backbone.children())[-2]


# ---------------------------------------------------------------------------
# 4. EfficientNet Classifier (EfficientNet-B0)
# ---------------------------------------------------------------------------

@register_model("efficientnet")
@register_model("efficientnet_b0")
class EfficientNetClassifier(nn.Module):
    """
    EfficientNet-B0 classifier wrapper for resource-efficient high-recall vision.
    """
    def __init__(self, num_classes: int = 2, pretrained: bool = False, dropout_rate: float = 0.2, **kwargs):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = None
        self._target_layer = None

        # Try timm
        try:
            import timm
            self.backbone = timm.create_model('efficientnet_b0', pretrained=pretrained, num_classes=num_classes, drop_rate=dropout_rate)
            if hasattr(self.backbone, 'conv_head'):
                self._target_layer = self.backbone.conv_head
        except Exception:
            pass

        # Try torchvision
        if self.backbone is None:
            try:
                import torchvision.models as models
                weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
                model = models.efficientnet_b0(weights=weights)
                in_feat = model.classifier[1].in_features
                model.classifier[1] = nn.Linear(in_feat, num_classes)
                self.backbone = model
                self._target_layer = model.features[-1]
            except Exception:
                pass

        # Fallback
        if self.backbone is None:
            self.backbone = NativeBaselineCNN(num_classes=num_classes, dropout_rate=dropout_rate)
            self._target_layer = self.backbone.get_gradcam_target_layer()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def get_damage_probability(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x)
        probs = F.softmax(logits, dim=-1)
        return probs[:, 1]

    def get_gradcam_target_layer(self) -> nn.Module:
        if self._target_layer is not None:
            return self._target_layer
        if hasattr(self.backbone, 'get_gradcam_target_layer'):
            return self.backbone.get_gradcam_target_layer()
        return list(self.backbone.children())[-2]
