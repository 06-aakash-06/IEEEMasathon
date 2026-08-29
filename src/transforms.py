"""
src/transforms.py - Configurable, Leak-Free PyTorch Preprocessing & Augmentation Pipelines

CRITICAL LEAKAGE RULE:
=============================================================================
TRAIN -> Dynamic random augmentation on-the-fly during training.
VAL   -> Deterministic preprocessing only (Resize + Tensor + Normalize).
TEST  -> Deterministic preprocessing only (Resize + Tensor + Normalize).
=============================================================================
Never apply random augmentations to validation or test datasets.
Never save augmented copies to disk.
"""

from typing import Tuple, List, Optional, Union, Dict, Any
import random
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch


# Standard Normalization Constants
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Computed strictly on training partition (zero validation/test leakage)
TRAIN_SET_MEAN = [0.352, 0.384, 0.286]
TRAIN_SET_STD = [0.115, 0.100, 0.101]


# ---------------------------------------------------------------------------
# Individual Transform Operations (PIL / Tensor)
# ---------------------------------------------------------------------------

class Resize:
    """Deterministic Bilinear / Bicubic Resize for PIL Images."""
    def __init__(self, size: Union[int, Tuple[int, int]], resample=Image.Resampling.BILINEAR):
        if isinstance(size, int):
            self.size = (size, size)
        else:
            self.size = (size[0], size[1])
        self.resample = resample

    def __call__(self, img: Image.Image) -> Image.Image:
        if img.size == self.size:
            return img
        return img.resize(self.size, self.resample)


class ToTensor:
    """Converts a PIL Image (RGB uint8 [0, 255]) to a PyTorch FloatTensor [C, H, W] in range [0.0, 1.0]."""
    def __call__(self, img: Image.Image) -> torch.Tensor:
        arr = np.array(img, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.expand_dims(arr, 2)
        # HWC to CHW
        arr = np.transpose(arr, (2, 0, 1))
        # Scale to [0, 1]
        tensor = torch.from_numpy(arr).float() / 255.0
        return tensor


class Normalize:
    """Normalizes a [C, H, W] FloatTensor with mean and standard deviation."""
    def __init__(self, mean: List[float], std: List[float]):
        self.mean = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return (tensor - self.mean) / self.std


class RandomHorizontalFlip:
    """Randomly flips the PIL image horizontally with probability p."""
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            return img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return img


class RandomVerticalFlip:
    """Randomly flips the PIL image vertically with probability p."""
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            return img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        return img


class RandomD4Rotation:
    """
    Randomly applies one of the 4 cardinal rotations (0°, 90°, 180°, 270°)
    from the Dihedral D4 symmetry group. Ideal for nadir satellite imagery.
    """
    def __call__(self, img: Image.Image) -> Image.Image:
        choice = random.choice([0, 90, 180, 270])
        if choice == 90:
            return img.transpose(Image.Transpose.ROTATE_90)
        elif choice == 180:
            return img.transpose(Image.Transpose.ROTATE_180)
        elif choice == 270:
            return img.transpose(Image.Transpose.ROTATE_270)
        return img


class ColorJitter:
    """
    Mild color jittering (brightness, contrast, saturation) suitable for satellite imagery.
    Avoids destroying subtle roof/floodwater color contrasts.
    """
    def __init__(self, brightness: float = 0.08, contrast: float = 0.08, saturation: float = 0.08):
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.brightness > 0:
            factor = 1.0 + random.uniform(-self.brightness, self.brightness)
            img = ImageEnhance.Brightness(img).enhance(factor)
        if self.contrast > 0:
            factor = 1.0 + random.uniform(-self.contrast, self.contrast)
            img = ImageEnhance.Contrast(img).enhance(factor)
        if self.saturation > 0:
            factor = 1.0 + random.uniform(-self.saturation, self.saturation)
            img = ImageEnhance.Color(img).enhance(factor)
        return img


class RandomResizedCrop:
    """
    Mild random resized crop with scale approximately 0.85 - 1.0.
    Preserves property footprints while introducing slight scale invariance.
    """
    def __init__(self, size: Tuple[int, int], scale: Tuple[float, float] = (0.85, 1.0)):
        self.size = size
        self.scale = scale

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        scale_factor = random.uniform(self.scale[0], self.scale[1])
        crop_w = int(w * scale_factor)
        crop_h = int(h * scale_factor)
        
        left = random.randint(0, w - crop_w)
        top = random.randint(0, h - crop_h)
        
        cropped = img.crop((left, top, left + crop_w, top + crop_h))
        return cropped.resize(self.size, Image.Resampling.BILINEAR)


# ---------------------------------------------------------------------------
# Composite Pipeline Wrapper
# ---------------------------------------------------------------------------

class Compose:
    """Sequentially applies a list of transforms to an input."""
    def __init__(self, transforms: List[Any]):
        self.transforms = transforms

    def __call__(self, img: Any) -> Any:
        for t in self.transforms:
            img = t(img)
        return img

    def __repr__(self) -> str:
        format_string = self.__class__.__name__ + '('
        for t in self.transforms:
            format_string += '\n    ' + t.__class__.__name__
        format_string += '\n)'
        return format_string


# ---------------------------------------------------------------------------
# Pipeline Factory Functions
# ---------------------------------------------------------------------------

def get_train_transforms(
    image_size: Union[int, Tuple[int, int]] = 128,
    enable_augmentation: bool = True,
    enable_hflip: bool = True,
    enable_vflip: bool = True,
    enable_rot90: bool = True,
    enable_color_jitter: bool = True,
    enable_resized_crop: bool = False,
    color_jitter_params: Tuple[float, float, float] = (0.08, 0.08, 0.08),
    crop_scale: Tuple[float, float] = (0.85, 1.0),
    normalization: str = 'imagenet',
    random_seed: Optional[int] = None
) -> Compose:
    """
    Constructs the dynamic training transformation pipeline.
    
    Parameters:
    -----------
    image_size : int or tuple
        Target resolution: 128 for native custom CNNs, 224 for ImageNet transfer learning.
    enable_augmentation : bool
        Master toggle for data augmentations.
    enable_hflip : bool
        Random horizontal flip (p=0.5).
    enable_vflip : bool
        Random vertical flip (p=0.5).
    enable_rot90 : bool
        D4 Dihedral 0°, 90°, 180°, 270° orientation augmentation.
    enable_color_jitter : bool
        Mild brightness/contrast/saturation adjustment.
    enable_resized_crop : bool
        Mild scale jitter (0.85 - 1.0).
    normalization : str
        'imagenet' -> ImageNet mean/std
        'train_stats' -> Dataset train-set mean/std
        'none' -> Rescaled to [0, 1] without mean subtraction
    random_seed : int, optional
        Optional seed for reproducibility during validation testing.
    """
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)

    target_size = (image_size, image_size) if isinstance(image_size, int) else image_size
    pipeline = []

    # 1. Spatial Pre-processing & Sizing
    if enable_augmentation and enable_resized_crop:
        pipeline.append(RandomResizedCrop(size=target_size, scale=crop_scale))
    else:
        pipeline.append(Resize(size=target_size))

    # 2. Dynamic Augmentations (Train-Only)
    if enable_augmentation:
        if enable_hflip:
            pipeline.append(RandomHorizontalFlip(p=0.5))
        if enable_vflip:
            pipeline.append(RandomVerticalFlip(p=0.5))
        if enable_rot90:
            pipeline.append(RandomD4Rotation())
        if enable_color_jitter:
            pipeline.append(ColorJitter(*color_jitter_params))

    # 3. Conversion to Tensor
    pipeline.append(ToTensor())

    # 4. Normalization
    if normalization == 'imagenet':
        pipeline.append(Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    elif normalization == 'train_stats':
        pipeline.append(Normalize(mean=TRAIN_SET_MEAN, std=TRAIN_SET_STD))
    elif normalization in ('none', 'rescale'):
        pass
    else:
        raise ValueError(f"Unknown normalization strategy: {normalization}")

    return Compose(pipeline)


def get_val_transforms(
    image_size: Union[int, Tuple[int, int]] = 128,
    normalization: str = 'imagenet'
) -> Compose:
    """
    Constructs the deterministic validation transformation pipeline.
    Zero random augmentations are applied.
    """
    target_size = (image_size, image_size) if isinstance(image_size, int) else image_size
    pipeline = [
        Resize(size=target_size),
        ToTensor()
    ]

    if normalization == 'imagenet':
        pipeline.append(Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    elif normalization == 'train_stats':
        pipeline.append(Normalize(mean=TRAIN_SET_MEAN, std=TRAIN_SET_STD))
    elif normalization in ('none', 'rescale'):
        pass
    else:
        raise ValueError(f"Unknown normalization strategy: {normalization}")

    return Compose(pipeline)


def get_test_transforms(
    image_size: Union[int, Tuple[int, int]] = 128,
    normalization: str = 'imagenet'
) -> Compose:
    """
    Constructs the deterministic test transformation pipeline.
    Identical to validation transforms for consistent, uncorrupted evaluation.
    """
    return get_val_transforms(image_size=image_size, normalization=normalization)
