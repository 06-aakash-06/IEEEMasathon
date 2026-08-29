"""
src/models/remoteclip.py - RemoteCLIP Satellite Foundation Vision-Language Model Wrapper.

Design (per spec): the visual backbone is ALWAYS frozen. Damage classification is done by a
sklearn LogisticRegression head fit on frozen embeddings (see scripts/fit_remoteclip_head.py),
never by backpropagating into the backbone. This module never trains the backbone.

Weight sourcing:
- True RemoteCLIP domain weights (chendelong/RemoteCLIP, ViT-B-32) are downloaded to
  experiments/results/remoteclip/RemoteCLIP-ViT-B-32.pt (see scripts/download_remoteclip_weights.py).
- If that file isn't present (e.g. slow/offline network), the backbone falls back to an
  architecturally-identical but randomly-initialized open_clip ViT-B-32, and `has_domain_weights`
  is set to False. Callers (the ensemble pipeline) should treat this member as unreliable/disabled
  until domain weights + a fitted head are both available -- see DamageAssessmentPipeline.
"""
from pathlib import Path
from typing import Optional, Dict, Any
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.registry import register_model

logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT_PATH = Path(__file__).resolve().parent.parent.parent / "experiments" / "results" / "remoteclip" / "RemoteCLIP-ViT-B-32.pt"
DEFAULT_HEAD_PATH = Path(__file__).resolve().parent.parent.parent / "experiments" / "results" / "remoteclip" / "remoteclip_head.joblib"


@register_model("remoteclip")
class RemoteCLIPClassifier(nn.Module):
    """
    RemoteCLIP foundation model wrapper for satellite imagery.
    Frozen vision backbone extracts rich spatial/semantic 512-d features; a separately-fit
    sklearn LogisticRegression head (loaded from disk) produces P(damage). The backbone is
    never fine-tuned.
    """
    def __init__(
        self,
        num_classes: int = 2,
        checkpoint_path: Optional[str] = None,
        head_path: Optional[str] = None,
        **kwargs
    ):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = 512
        self.is_open_clip_loaded = False
        self.has_domain_weights = False
        self.sk_head = None

        ckpt_path = Path(checkpoint_path) if checkpoint_path else DEFAULT_CHECKPOINT_PATH
        head_path = Path(head_path) if head_path else DEFAULT_HEAD_PATH

        try:
            import open_clip
            model, _, _ = open_clip.create_model_and_transforms('ViT-B-32', pretrained=None)
            self.visual_encoder = model.visual
            self.embed_dim = getattr(model.visual, 'output_dim', 512)
            self.is_open_clip_loaded = True

            if ckpt_path.exists():
                try:
                    state_dict = torch.load(str(ckpt_path), map_location='cpu')
                    # RemoteCLIP checkpoints are full CLIP state dicts; extract visual.* keys.
                    visual_sd = {
                        k[len('visual.'):]: v for k, v in state_dict.items() if k.startswith('visual.')
                    } if any(k.startswith('visual.') for k in state_dict.keys()) else state_dict
                    missing, unexpected = self.visual_encoder.load_state_dict(visual_sd, strict=False)
                    self.has_domain_weights = True
                    logger.info(f"Loaded RemoteCLIP domain weights from {ckpt_path}")
                except Exception as e:
                    logger.warning(f"Found RemoteCLIP checkpoint but failed to load it ({e}); using random ViT-B-32 init.")
            else:
                logger.info(f"No RemoteCLIP domain checkpoint at {ckpt_path}; backbone is randomly initialized.")
        except Exception as e:
            logger.warning(f"open_clip unavailable ({e}); using a small conv fallback feature extractor.")
            self.visual_encoder = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
                nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(128), nn.ReLU(inplace=True),
                nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(256), nn.ReLU(inplace=True),
                nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(512), nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten()
            )

        # Backbone is ALWAYS frozen -- this member is never fine-tuned end-to-end.
        for param in self.visual_encoder.parameters():
            param.requires_grad = False

        # Fallback (untrained) linear head, used only if no fitted sklearn head is available.
        # Predictions from this fallback head are near chance and should not be trusted.
        self.classifier = nn.Sequential(
            nn.Linear(self.embed_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes)
        )

        self.load_sklearn_head(head_path)

    def load_sklearn_head(self, path: Optional[Path] = None) -> bool:
        """Loads a sklearn LogisticRegression head fit on frozen embeddings. Returns success."""
        path = Path(path) if path else DEFAULT_HEAD_PATH
        if not path.exists():
            return False
        try:
            import joblib
            self.sk_head = joblib.load(str(path))
            logger.info(f"Loaded RemoteCLIP sklearn LogisticRegression head from {path}")
            return True
        except Exception as e:
            logger.warning(f"Failed to load RemoteCLIP sklearn head from {path}: {e}")
            self.sk_head = None
            return False

    @property
    def is_usable(self) -> bool:
        """True only when both domain backbone weights AND a fitted head are present."""
        return self.has_domain_weights and self.sk_head is not None

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts L2-normalized frozen visual embeddings. No gradients ever flow here."""
        with torch.no_grad():
            if self.is_open_clip_loaded:
                if x.shape[-2] != 224 or x.shape[-1] != 224:
                    x_in = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
                else:
                    x_in = x
                feat = self.visual_encoder(x_in)
            else:
                feat = self.visual_encoder(x)
            feat = feat / (feat.norm(dim=-1, keepdim=True) + 1e-6)
        return feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.extract_features(x)
        logits = self.classifier(feat)
        return logits

    def get_damage_probability(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.extract_features(x)
        if self.sk_head is not None:
            feat_np = feat.detach().cpu().numpy()
            probs = self.sk_head.predict_proba(feat_np)[:, 1]
            return torch.tensor(probs, dtype=torch.float32, device=x.device)
        logits = self.classifier(feat)
        return F.softmax(logits, dim=-1)[:, 1]


# Thresholds calibrated empirically against a 40-tile validation sample (see
# scripts/fit_remoteclip_centroids.py docstring): nearest-centroid classification hits ~92.5%
# accuracy on that sample, with max-similarity ranging ~0.75-0.96 (median ~0.92) and
# damage/no_damage margin ranging ~0.004-0.13 (median ~0.074, p25 ~0.048).
_MAX_SIMILARITY_OOD_THRESHOLD = 0.80
_MARGIN_AMBIGUOUS_THRESHOLD = 0.03
_MARGIN_NORMALIZATION = 0.10


def compute_corpus_similarity(embedding: torch.Tensor, centroids: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """
    Compares a single L2-normalized RemoteCLIP embedding against the precomputed damage /
    no_damage training-corpus centroids (scripts/fit_remoteclip_centroids.py). This is a
    diagnostic "does this tile even look like our training distribution?" signal for the
    Screen 3 uncertainty panel -- it never participates in the ensemble's damage vote.

    Returns similarity_level 'HIGH' (typical corpus tile, clearly nearer one centroid) or
    'LOW' (either far from both centroids, or ambiguously between them).
    """
    device = embedding.device
    c_damage = torch.tensor(centroids["damage"], dtype=torch.float32, device=device)
    c_no_damage = torch.tensor(centroids["no_damage"], dtype=torch.float32, device=device)

    sim_damage = float(torch.dot(embedding, c_damage).item())
    sim_no_damage = float(torch.dot(embedding, c_no_damage).item())
    max_sim = max(sim_damage, sim_no_damage)
    margin = abs(sim_damage - sim_no_damage)
    nearest = "damage" if sim_damage >= sim_no_damage else "no_damage"

    is_ood = max_sim < _MAX_SIMILARITY_OOD_THRESHOLD
    is_ambiguous = margin < _MARGIN_AMBIGUOUS_THRESHOLD
    similarity_level = "LOW" if (is_ood or is_ambiguous) else "HIGH"

    return {
        "similarity_level": similarity_level,
        "nearest_centroid": nearest,
        "sim_damage": round(sim_damage, 4),
        "sim_no_damage": round(sim_no_damage, 4),
        "max_similarity": round(max_sim, 4),
        "margin": round(margin, 4),
        "margin_normalized": round(max(0.0, min(1.0, margin / _MARGIN_NORMALIZATION)), 4),
        "is_out_of_distribution": is_ood,
    }
