"""
app/components/image_viewer.py - Image comparison viewer.
"""
from typing import Optional
from PIL import Image

def resize_for_display(image: Image.Image, max_dim: int = 400) -> Image.Image:
    """Scales image proportionally for responsive UI rendering."""
    w, h = image.size
    scale = max_dim / max(w, h)
    if scale >= 1.0:
        return image
    new_size = (int(w * scale), int(h * scale))
    return image.resize(new_size, Image.Resampling.BILINEAR)
