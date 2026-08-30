"""
src/models/autoencoder.py - Convolutional reconstruction autoencoder (counterfactual explainer).

Trained ONLY on undamaged tiles, so it has no representation of what damage looks like and
reconstructs any input as the nearest plausible *undamaged* scene. The residual between an
input and its reconstruction is therefore a counterfactual: "what should have been there".

This model is deliberately outside the classification ensemble. It never votes on the
damage decision and its output is presented as explanation, not prediction.
"""
from typing import Optional, Tuple
import torch
import torch.nn as nn


def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    """Stride-2 downsampling block."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.LeakyReLU(0.2, inplace=True),
    )


def _deconv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    """Stride-2 upsampling block."""
    return nn.Sequential(
        nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class ReconstructionAutoencoder(nn.Module):
    """
    Four down / four up convolutional blocks. At the pipeline's 128px input this gives an
    8x8 spatial bottleneck -- tight enough that the decoder must rely on learned structure
    (regular roof lines, intact vegetation) rather than copying the input through.

    Input and output are RGB in [0, 1], matching the pipeline's resize/crop geometry.
    """

    def __init__(self, in_channels: int = 3, base_channels: int = 32, latent_channels: int = 256):
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4

        self.encoder = nn.Sequential(
            _conv_block(in_channels, c1),      # 128 -> 64
            _conv_block(c1, c2),               # 64  -> 32
            _conv_block(c2, c3),               # 32  -> 16
            _conv_block(c3, latent_channels),  # 16  -> 8
        )

        self.decoder = nn.Sequential(
            _deconv_block(latent_channels, c3),  # 8  -> 16
            _deconv_block(c3, c2),               # 16 -> 32
            _deconv_block(c2, c1),               # 32 -> 64
            nn.ConvTranspose2d(c1, c1, kernel_size=4, stride=2, padding=1, bias=False),  # 64 -> 128
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, in_channels, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),  # outputs in [0, 1], same space as the input
        )

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(m.weight, a=0.2, nonlinearity="leaky_relu")
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def load_autoencoder(
    checkpoint_path,
    device: Optional[torch.device] = None,
    **model_kwargs,
) -> Tuple[Optional[ReconstructionAutoencoder], str]:
    """
    Loads a trained autoencoder. Returns (model, status) and never raises -- a missing or
    unreadable checkpoint simply disables the reconstruction panel elsewhere in the app.
    """
    from pathlib import Path

    path = Path(checkpoint_path)
    dev = device or torch.device("cpu")
    try:
        if path.exists():
            state = torch.load(str(path), map_location=dev, weights_only=False)
        else:
            # Deployment-local patch: fetch from Vercel Blob into memory when not on disk --
            # see REMOTE_CHECKPOINT_BASE in src/training/checkpoints.py for the same pattern.
            from src.training.checkpoints import REMOTE_CHECKPOINT_BASE
            if not REMOTE_CHECKPOINT_BASE:
                return None, "weights_missing"
            import io
            import urllib.request
            url = f"{REMOTE_CHECKPOINT_BASE}/{path.name}"
            with urllib.request.urlopen(url, timeout=120) as resp:
                data = resp.read()
            state = torch.load(io.BytesIO(data), map_location=dev, weights_only=False)
            del data
        if isinstance(state, dict) and "model_state_dict" in state:
            model_kwargs = {**state.get("model_config", {}), **model_kwargs}
            state = state["model_state_dict"]
        model = ReconstructionAutoencoder(**model_kwargs)
        model.load_state_dict(state)
        model.to(dev).eval()
        return model, "trained"
    except Exception as e:  # noqa: BLE001 - explainer must degrade, not crash the pipeline
        return None, f"error: {e}"
