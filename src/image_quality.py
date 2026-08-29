"""
image_quality.py - Image Quality and Statistical Blur/Contrast Analyzer
"""
import numpy as np
from PIL import Image
from scipy import ndimage
from typing import Dict, Any


LAPLACE_KERNEL = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=float)


def compute_image_metrics(img: Image.Image) -> Dict[str, float]:
    """
    Computes statistical and quality metrics for an input PIL Image:
    - RGB channel means & stds
    - Luminance mean & std (brightness & contrast)
    - Saturation mean
    - Variance of Laplacian (blur/edge metric)
    """
    arr = np.array(img, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # Luminance (ITU-R BT.601)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    
    # Saturation
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    delta = max_c - min_c
    sat = np.where(max_c == 0, 0, delta / (max_c + 1e-6))

    # Variance of Laplacian
    lap = ndimage.convolve(lum, LAPLACE_KERNEL, mode='reflect')
    lap_var = float(lap.var())

    return {
        'r_mean': float(r.mean()), 'r_std': float(r.std()),
        'g_mean': float(g.mean()), 'g_std': float(g.std()),
        'b_mean': float(b.mean()), 'b_std': float(b.std()),
        'lum_mean': float(lum.mean()), 'lum_std': float(lum.std()),
        'sat_mean': float(sat.mean()),
        'lap_var': lap_var,
        'is_black': bool(arr.max() == 0),
        'is_white': bool(arr.min() == 255),
        'is_ext_dark': bool(lum.mean() < 15.0),
        'is_ext_bright': bool(lum.mean() > 240.0),
        'is_low_contrast': bool(lum.std() < 10.0)
    }
