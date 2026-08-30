"""
src/data/dataset.py - PyTorch Dataset & DataLoader utilities for Satellite Damage Assessment.
"""
from pathlib import Path
from typing import Dict, Tuple, List, Optional, Union, Any
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

from src.config.config import PROJECT_ROOT, DataConfig, ModelConfig, TrainingConfig
from src.data.transforms import get_train_transforms, get_val_transforms, get_test_transforms


class DamageDataset(Dataset):
    """
    Leakage-safe PyTorch Dataset for single-tile post-disaster damage assessment.
    Returns:
        - image (torch.FloatTensor): [C, H, W]
        - label (torch.LongTensor or int): 0 for no_damage, 1 for damage
        - metadata (dict): filename, lon, lat, coordinate_group, sha256, original_split, final_split, filepath
    """
    def __init__(
        self,
        df_or_csv: Union[pd.DataFrame, str, Path],
        split: Optional[str] = None,
        transform=None,
        root_dir: Optional[Union[str, Path]] = None
    ):
        if isinstance(df_or_csv, (str, Path)):
            self.df = pd.read_csv(df_or_csv)
        else:
            self.df = df_or_csv.copy()

        # Filter by split if specified
        if split is not None:
            if 'final_split' in self.df.columns:
                self.df = self.df[self.df['final_split'] == split].reset_index(drop=True)
            elif 'split' in self.df.columns:
                self.df = self.df[self.df['split'] == split].reset_index(drop=True)

        self.df = self.df.reset_index(drop=True)
        self.transform = transform
        self.root_dir = Path(root_dir) if root_dir else PROJECT_ROOT
        
        self.classes = ['no_damage', 'damage']
        self.class_to_idx = {'no_damage': 0, 'damage': 1}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, Dict[str, Any]]:
        row = self.df.iloc[idx]
        raw_path = Path(row['filepath'])
        
        # Resolve absolute path
        if not raw_path.is_absolute():
            img_path = self.root_dir / raw_path
        else:
            img_path = raw_path

        # If file not found at relative path, fallback to project root resolution
        if not img_path.exists():
            img_path = PROJECT_ROOT / row['filepath']

        # Load image via PIL
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            # Provide an empty 128x128 image if file missing/corrupted
            image = Image.new('RGB', (128, 128), color=(0, 0, 0))

        # Resolve Label: column may be named 'label' (int) or 'class_name'/'class' (str)
        if 'label' in row and pd.notna(row['label']):
            label = int(row['label'])
        elif 'class_name' in row:
            label = self.class_to_idx.get(str(row['class_name']), 0)
        elif 'class' in row:
            label = self.class_to_idx.get(str(row['class']), 0)
        else:
            label = 0

        # Apply transforms
        if self.transform is not None:
            image_tensor = self.transform(image)
        else:
            arr = np.array(image, dtype=np.float32).transpose((2, 0, 1)) / 255.0
            image_tensor = torch.from_numpy(arr).float()

        metadata = {
            'filename': str(row.get('filename', img_path.name)),
            'longitude': float(row.get('longitude', row.get('lon', np.nan))),
            'latitude': float(row.get('latitude', row.get('lat', np.nan))),
            'coordinate_group': str(row.get('coordinate_group', row.get('filename', 'unknown'))),
            'original_split': str(row.get('original_split', 'unknown')),
            'final_split': str(row.get('final_split', row.get('split', 'unknown'))),
            'sha256': str(row.get('sha256', '')),
            'filepath': str(img_path)
        }

        return image_tensor, label, metadata


# Backward compatibility alias
HurricaneDamageDataset = DamageDataset


def compute_class_weights(df: pd.DataFrame) -> torch.Tensor:
    """
    Calculates balanced class weights for training:
    Weight_c = Total / (2 * Count_c)
    """
    if 'label' in df.columns:
        counts = df['label'].value_counts()
        n_nodmg = counts.get(0, 1)
        n_dmg = counts.get(1, 1)
    elif 'class_name' in df.columns:
        counts = df['class_name'].value_counts()
        n_nodmg = counts.get('no_damage', 1)
        n_dmg = counts.get('damage', 1)
    else:
        counts = df['class'].value_counts()
        n_nodmg = counts.get('no_damage', 1)
        n_dmg = counts.get('damage', 1)
        
    n_total = n_nodmg + n_dmg
    w_nodmg = n_total / (2.0 * n_nodmg)
    w_dmg = n_total / (2.0 * n_dmg)
    
    return torch.tensor([w_nodmg, w_dmg], dtype=torch.float32)


def create_dataloaders(
    clean_csv_path: Optional[Union[str, Path]] = None,
    image_size: int = 128,
    batch_size: int = 32,
    num_workers: int = 0,
    normalization: str = 'imagenet',
    enable_augmentation: bool = True
) -> Dict[str, DataLoader]:
    """
    Creates train, validation, and test PyTorch DataLoaders from clean_dataset.csv.
    """
    csv_path = clean_csv_path or (PROJECT_ROOT / "data" / "clean_dataset.csv")
    df = pd.read_csv(csv_path)

    train_tf = get_train_transforms(image_size=image_size, enable_augmentation=enable_augmentation, normalization=normalization)
    val_tf = get_val_transforms(image_size=image_size, normalization=normalization)
    test_tf = get_test_transforms(image_size=image_size, normalization=normalization)

    train_ds = DamageDataset(df, split='train', transform=train_tf)
    val_ds = DamageDataset(df, split='validation', transform=val_tf)
    test_ds = DamageDataset(df, split='test', transform=test_tf)

    loaders = {
        'train': DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=False),
        'val': DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False),
        'test': DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)
    }

    return loaders
