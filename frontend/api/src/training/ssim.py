"""
src/training/ssim.py - Structural Similarity (SSIM) in pure PyTorch.

Implemented here rather than pulled in as a dependency because the reconstruction-diff
explainer needs the per-pixel SSIM *map*, not just the scalar mean that most packages
expose. Follows Wang et al. (2004): local statistics under a Gaussian window.
"""
from typing import Tuple
import torch
import torch.nn.functional as F


def _gaussian_window(window_size: int, sigma: float, channels: int, device, dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_2d = g[:, None] @ g[None, :]
    return window_2d.expand(channels, 1, window_size, window_size).contiguous()


def ssim_map(
    x: torch.Tensor,
    y: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
) -> torch.Tensor:
    """
    Per-pixel SSIM between two [B, C, H, W] tensors in [0, data_range].
    Returns [B, C, H, W] in [-1, 1]; 1 means locally identical structure.
    """
    if x.shape != y.shape:
        raise ValueError(f"SSIM inputs must match in shape, got {tuple(x.shape)} and {tuple(y.shape)}")

    channels = x.shape[1]
    window = _gaussian_window(window_size, sigma, channels, x.device, x.dtype)
    pad = window_size // 2

    def filt(t: torch.Tensor) -> torch.Tensor:
        return F.conv2d(F.pad(t, (pad, pad, pad, pad), mode="reflect"), window, groups=channels)

    mu_x, mu_y = filt(x), filt(y)
    mu_x_sq, mu_y_sq, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y

    sigma_x_sq = filt(x * x) - mu_x_sq
    sigma_y_sq = filt(y * y) - mu_y_sq
    sigma_xy = filt(x * y) - mu_xy

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    numerator = (2 * mu_xy + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    return numerator / (denominator + 1e-12)


def ssim(x: torch.Tensor, y: torch.Tensor, **kwargs) -> torch.Tensor:
    """Mean SSIM over the batch (scalar tensor)."""
    return ssim_map(x, y, **kwargs).mean()


def ssim_dissimilarity_map(x: torch.Tensor, y: torch.Tensor, **kwargs) -> torch.Tensor:
    """
    Per-pixel structural dissimilarity in [0, 1], averaged across channels: (1 - SSIM) / 2.
    High values mark regions whose local structure the reconstruction failed to reproduce.
    """
    return ((1.0 - ssim_map(x, y, **kwargs)) / 2.0).clamp(0.0, 1.0).mean(dim=1, keepdim=True)


class SSIMMSELoss(torch.nn.Module):
    """
    Reconstruction objective: alpha * (1 - SSIM) + (1 - alpha) * MSE.

    Pure MSE tends to chase lighting and sensor noise; the SSIM term makes the error
    respond to local structure instead, which is what actually distinguishes a collapsed
    roof or a debris field from an intact one.
    """

    def __init__(self, alpha: float = 0.85, window_size: int = 11, data_range: float = 1.0):
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.alpha = alpha
        self.window_size = window_size
        self.data_range = data_range

    def forward(self, reconstruction: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        mse = F.mse_loss(reconstruction, target)
        ssim_val = ssim(reconstruction, target, window_size=self.window_size, data_range=self.data_range)
        loss = self.alpha * (1.0 - ssim_val) + (1.0 - self.alpha) * mse
        return loss, {"mse": float(mse.detach()), "ssim": float(ssim_val.detach()), "loss": float(loss.detach())}
