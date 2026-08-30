"""
src/explainability/gradcam.py - Model-Agnostic Grad-CAM Visual Explainability Engine.
Generates localized visual heatmaps pinpointing structural roof/flood anomalies in satellite tiles.
Pure PyTorch implementation with zero mandatory C++ OpenCV dependencies.
"""
from typing import Optional, Tuple, Dict, Any, Union
import numpy as np
from PIL import Image
import matplotlib.cm as cm
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM).
    Hooks forward activations and backward gradients of the final convolutional layer.
    """
    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None):
        self.model = model
        self.model.eval()
        
        # Resolve target layer
        if target_layer is not None:
            self.target_layer = target_layer
        elif hasattr(model, 'get_gradcam_target_layer'):
            self.target_layer = model.get_gradcam_target_layer()
        else:
            # Fallback: search backwards for the last Conv2d
            last_conv = None
            for m in model.modules():
                if isinstance(m, nn.Conv2d):
                    last_conv = m
            if last_conv is None:
                raise ValueError("Could not find a convolutional target layer for Grad-CAM.")
            self.target_layer = last_conv

        self.gradients = None
        self.activations = None
        self._hooks = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self._hooks.append(self.target_layer.register_forward_hook(forward_hook))
        self._hooks.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def generate_heatmap(
        self,
        input_tensor: torch.Tensor,
        target_class: int = 1
    ) -> Tuple[np.ndarray, float, int]:
        """
        Generates 2D Grad-CAM heatmap array in [0.0, 1.0].
        input_tensor: [1, C, H, W]
        """
        device = next(self.model.parameters()).device
        self.model.zero_grad()
        if input_tensor.ndim == 3:
            input_tensor = input_tensor.unsqueeze(0)
        input_tensor = input_tensor.to(device)

        # Forward pass
        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=-1)
        damage_prob = float(probs[0, 1].item())
        pred_class_idx = int(torch.argmax(logits, dim=-1)[0].item())

        # Backward pass on target class score
        score = logits[0, target_class]
        score.backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            # Fallback heatmap if hooks failed
            h, w = input_tensor.shape[2], input_tensor.shape[3]
            return np.zeros((h, w), dtype=np.float32), damage_prob, pred_class_idx

        # Global average pooling of gradients
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)  # [1, C, 1, 1]
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)  # [1, 1, H', W']
        cam = F.relu(cam)

        # Upsample to input resolution
        cam = F.interpolate(cam, size=(input_tensor.shape[2], input_tensor.shape[3]), mode='bilinear', align_corners=False)
        cam = cam.squeeze().detach().cpu().numpy()

        # Normalize to [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            heatmap = (cam - cam_min) / (cam_max - cam_min)
        else:
            heatmap = np.zeros_like(cam)

        return heatmap, damage_prob, pred_class_idx

    def explain(
        self,
        image_pil_or_tensor: Union[Image.Image, torch.Tensor],
        transform=None,
        target_class: int = 1,
        alpha: float = 0.55,
        colormap: str = 'jet'
    ) -> Dict[str, Any]:
        """
        Complete explanation API returning:
        - original_image: PIL Image
        - heatmap: 2D float array [0, 1]
        - overlay: PIL Image with colored heatmap blended
        - damage_probability: float
        - predicted_class: str
        """
        device = next(self.model.parameters()).device
        # Format input image
        if isinstance(image_pil_or_tensor, Image.Image):
            pil_img = image_pil_or_tensor.convert('RGB')
            if transform is not None:
                tensor = transform(pil_img).to(device)
            else:
                arr = np.array(pil_img, dtype=np.float32).transpose((2, 0, 1)) / 255.0
                tensor = torch.from_numpy(arr).float().to(device)
        else:
            tensor = image_pil_or_tensor.to(device)
            # Convert tensor to PIL for overlay
            unnorm_arr = tensor.clone().detach().cpu().squeeze().numpy()
            if unnorm_arr.shape[0] == 3:
                unnorm_arr = np.transpose(unnorm_arr, (1, 2, 0))
            unnorm_arr = np.clip(unnorm_arr * 255.0, 0, 255).astype(np.uint8)
            pil_img = Image.fromarray(unnorm_arr)

        heatmap, damage_prob, pred_idx = self.generate_heatmap(tensor, target_class=target_class)

        # Apply Matplotlib colormap to heatmap
        import matplotlib.pyplot as plt
        cmap = plt.get_cmap(colormap)
        colored_heatmap = cmap(heatmap)[:, :, :3]  # [H, W, 3] in [0, 1]
        colored_heatmap_uint8 = (colored_heatmap * 255).astype(np.uint8)
        heatmap_pil = Image.fromarray(colored_heatmap_uint8).resize(pil_img.size, Image.Resampling.BILINEAR)

        # Blend with original image
        overlay = Image.blend(pil_img.resize(heatmap_pil.size), heatmap_pil, alpha=alpha)

        pred_name = "damage" if damage_prob >= 0.50 else "no_damage"

        return {
            'original_image': pil_img,
            'heatmap': heatmap,
            'overlay': overlay,
            'damage_probability': round(damage_prob, 4),
            'predicted_class': pred_name,
            'predicted_idx': pred_idx
        }

    def stability_score(
        self,
        image_pil: Image.Image,
        transform,
        target_class: int = 1,
        n_perturbations: int = 3,
        noise_std: float = 0.03
    ) -> Dict[str, Any]:
        """
        Explanation-stability check: re-derives the Grad-CAM heatmap under several small
        Gaussian-noise perturbations of the input and reports how consistent the attention
        map stays. A heatmap that jumps around under imperceptible noise indicates the model
        is not attending to a robust, real damage cue -- useful signal for the Screen 3
        uncertainty panel and the active-sensing recommendation.

        Returns:
            stability: mean pairwise cosine similarity between the base heatmap and each
                       perturbed heatmap, in [0, 1] (1.0 = perfectly stable)
            agreement_level: 'STABLE' | 'MODERATE' | 'UNSTABLE'
        """
        device = next(self.model.parameters()).device
        base_tensor = transform(image_pil.convert('RGB')).to(device)
        base_heatmap, _, _ = self.generate_heatmap(base_tensor, target_class=target_class)
        base_flat = base_heatmap.flatten()
        base_norm = np.linalg.norm(base_flat) + 1e-8

        sims = []
        for _ in range(n_perturbations):
            noisy_tensor = base_tensor.clone() + torch.randn_like(base_tensor) * noise_std
            noisy_heatmap, _, _ = self.generate_heatmap(noisy_tensor, target_class=target_class)
            noisy_flat = noisy_heatmap.flatten()
            noisy_norm = np.linalg.norm(noisy_flat) + 1e-8
            cos_sim = float(np.dot(base_flat, noisy_flat) / (base_norm * noisy_norm))
            sims.append(max(0.0, min(1.0, cos_sim)))

        stability = float(np.mean(sims)) if sims else 1.0
        if stability >= 0.85:
            level = "STABLE"
        elif stability >= 0.60:
            level = "MODERATE"
        else:
            level = "UNSTABLE"

        return {
            'stability': round(stability, 4),
            'agreement_level': level,
            'n_perturbations': n_perturbations,
        }
