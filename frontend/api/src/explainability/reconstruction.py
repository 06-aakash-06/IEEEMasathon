"""
src/explainability/reconstruction.py - Reconstruction-diff counterfactual explainer.

Answers a different question from Grad-CAM. Grad-CAM says "which pixels drove the
classifier's decision"; this says "what should have been there instead" -- the autoencoder,
having only ever seen undamaged tiles, reconstructs its best guess at an intact version of
the scene, and the structural residual localizes what is missing or wrong.

The residual is an explanation, never a second prediction: nothing here feeds back into the
damage probability or the ensemble.
"""
from typing import Any, Dict, Optional, Union
from pathlib import Path
import logging

import numpy as np
import torch
from PIL import Image

from src.models.autoencoder import ReconstructionAutoencoder, load_autoencoder
from src.training.ssim import ssim_dissimilarity_map

logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parent.parent.parent / "experiments" / "results" / "autoencoder_best.pt"
)


def _to_tensor(image: Image.Image, image_size: int) -> torch.Tensor:
    """Resize + to [0, 1] CHW tensor. Matches the classification pipeline's geometry."""
    img = image.convert("RGB")
    if img.size != (image_size, image_size):
        img = img.resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def _tensor_to_pil(t: torch.Tensor) -> Image.Image:
    arr = (t.detach().clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr)


def _colorize(error: np.ndarray) -> Image.Image:
    """
    Maps a [0, 1] error map to an RGB heatmap without pulling in matplotlib: a
    black -> red -> yellow -> white ramp, so intensity reads monotonically.
    """
    e = np.clip(error, 0.0, 1.0)
    r = np.clip(e * 3.0, 0, 1)
    g = np.clip(e * 3.0 - 1.0, 0, 1)
    b = np.clip(e * 3.0 - 2.0, 0, 1)
    rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
    return Image.fromarray(rgb)


def _overlay(base: Image.Image, heat: Image.Image, alpha: float = 0.55) -> Image.Image:
    return Image.blend(base.convert("RGB"), heat.convert("RGB").resize(base.size), alpha)


class ReconstructionExplainer:
    """
    Wraps a trained autoencoder and turns one tile into the three-panel counterfactual:
    original, expected-undamaged reconstruction, and the structural residual heatmap.
    """

    def __init__(
        self,
        model: Optional[ReconstructionAutoencoder] = None,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[torch.device] = None,
        image_size: int = 128,
    ):
        self.device = device or torch.device("cpu")
        self.image_size = image_size
        if model is not None:
            self.model, self.status = model.to(self.device).eval(), "trained"
        else:
            self.model, self.status = load_autoencoder(checkpoint_path or DEFAULT_CHECKPOINT, self.device)

    @property
    def is_available(self) -> bool:
        return self.model is not None

    @torch.no_grad()
    def explain(self, image: Union[Image.Image, str, Path], overlay_alpha: float = 0.55) -> Dict[str, Any]:
        """
        Returns the three panels plus scalar residual statistics.

        Keys: original, reconstruction, error_heatmap, error_overlay (all PIL RGB),
        mean_error / max_error / damage_area_fraction (floats), status (str).
        """
        if not self.is_available:
            raise RuntimeError(f"Reconstruction autoencoder unavailable (status: {self.status})")

        pil = Image.open(str(image)).convert("RGB") if isinstance(image, (str, Path)) else image.convert("RGB")
        x = _to_tensor(pil, self.image_size).to(self.device)
        recon = self.model(x)

        # Structural residual (SSIM-based) rather than raw pixel difference: raw MSE mostly
        # tracks lighting and sensor noise, while local structural dissimilarity picks out
        # collapsed roofs, debris and disrupted texture.
        dissim = ssim_dissimilarity_map(recon, x)[0, 0].cpu().numpy()

        lo, hi = float(dissim.min()), float(dissim.max())
        normalized = (dissim - lo) / (hi - lo) if hi - lo > 1e-8 else np.zeros_like(dissim)

        original_panel = _tensor_to_pil(x)
        recon_panel = _tensor_to_pil(recon)
        heat_panel = _colorize(normalized)

        return {
            "original": original_panel,
            "reconstruction": recon_panel,
            "error_heatmap": heat_panel,
            "error_overlay": _overlay(original_panel, heat_panel, alpha=overlay_alpha),
            "mean_error": float(dissim.mean()),
            "max_error": float(hi),
            # Share of the tile whose structure the "undamaged" model could not reproduce.
            "damage_area_fraction": float((normalized > 0.5).mean()),
            "status": self.status,
        }
