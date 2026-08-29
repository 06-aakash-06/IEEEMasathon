"""
src/inference/predictor.py - Model Predictor utilities for single and multi-model inference.
"""
from typing import Dict, List, Optional, Union, Tuple, Any
from pathlib import Path
from PIL import Image
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.transforms import get_val_transforms
from src.config.config import get_device


class SingleModelPredictor:
    """Runs inference with a single PyTorch vision model."""
    def __init__(self, model: nn.Module, device: Optional[torch.device] = None, image_size: int = 128):
        self.device = device or get_device()
        self.model = model.to(self.device)
        self.model.eval()
        self.transform = get_val_transforms(image_size=image_size)

    @torch.no_grad()
    def predict(self, image: Union[Image.Image, str, Path]) -> float:
        """Returns P(damage) in [0.0, 1.0]."""
        if isinstance(image, (str, Path)):
            image = Image.open(str(image)).convert('RGB')
        elif isinstance(image, Image.Image):
            image = image.convert('RGB')

        tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        if hasattr(self.model, 'get_damage_probability'):
            prob = float(self.model.get_damage_probability(tensor)[0].item())
        else:
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=-1)
            prob = float(probs[0, 1].item())

        return prob
