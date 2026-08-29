"""
preprocessing_pipeline.py - Recommended Preprocessing, Group-Aware Splitting & Augmentation Design
"""
import os
from typing import Dict, Tuple, List, Optional
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class HurricaneDamageDataset(Dataset):
    """
    Standard PyTorch Dataset for single-image hurricane damage classification.
    Supports on-the-fly PIL transformations and leak-free evaluation.
    """
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.classes = ['no_damage', 'damage']
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        
    def __len__(self) -> int:
        return len(self.df)
        
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, Dict[str, Any]]:
        row = self.df.iloc[idx]
        img_path = row['filepath']
        
        # Load image via PIL
        from PIL import Image
        img = Image.open(img_path).convert('RGB')
        label = self.class_to_idx[row['class']]
        
        if self.transform:
            img = self.transform(img)
            
        metadata = {
            'filename': row['filename'],
            'lon': row['lon'],
            'lat': row['lat'],
            'split': row['split']
        }
        return img, label, metadata


def create_group_aware_split(df: pd.DataFrame, 
                             train_size: float = 0.70, 
                             val_size: float = 0.15, 
                             test_size: float = 0.15, 
                             random_state: int = 42) -> pd.DataFrame:
    """
    Creates a coordinate group-aware split to ensure that images from the
    exact same geographic location (same coordinate/filename) NEVER cross
    between training, validation, and testing sets.
    """
    assert np.isclose(train_size + val_size + test_size, 1.0), "Splits must sum to 1.0"
    
    unique_coords = df['filename'].drop_duplicates().sample(frac=1.0, random_state=random_state).values
    n_total = len(unique_coords)
    
    n_train = int(n_total * train_size)
    n_val = int(n_total * val_size)
    
    train_coords = set(unique_coords[:n_train])
    val_coords = set(unique_coords[n_train:n_train + n_val])
    test_coords = set(unique_coords[n_train + n_val:])
    
    df_split = df.copy()
    
    def assign_split(fn):
        if fn in train_coords:
            return 'train'
        elif fn in val_coords:
            return 'val'
        elif fn in test_coords:
            return 'test'
        return 'unassigned'
        
    df_split['leak_free_split'] = df_split['filename'].apply(assign_split)
    return df_split


def compute_train_normalization_stats(train_df: pd.DataFrame) -> Dict[str, List[float]]:
    """
    Computes per-channel mean and std strictly on the training partition.
    Prevents validation/test statistical leakage.
    """
    r_means = train_df['r_mean'] / 255.0
    g_means = train_df['g_mean'] / 255.0
    b_means = train_df['b_mean'] / 255.0
    
    mean = [float(r_means.mean()), float(g_means.mean()), float(b_means.mean())]
    
    # Approximation of std from individual stds & means
    r_stds = train_df['r_std'] / 255.0
    g_stds = train_df['g_std'] / 255.0
    b_stds = train_df['b_std'] / 255.0
    std = [float(r_stds.mean()), float(g_stds.mean()), float(b_stds.mean())]
    
    return {'mean': mean, 'std': std}


def compute_class_weights(train_df: pd.DataFrame) -> torch.Tensor:
    """
    Calculates balanced class weights for CrossEntropyLoss / BCEWithLogitsLoss.
    Weight_c = Total / (N_classes * Count_c)
    """
    counts = train_df['class'].value_counts()
    n_total = len(train_df)
    n_nodmg = counts.get('no_damage', 1)
    n_dmg = counts.get('damage', 1)
    
    w_nodmg = n_total / (2.0 * n_nodmg)
    w_dmg = n_total / (2.0 * n_dmg)
    
    return torch.tensor([w_nodmg, w_dmg], dtype=torch.float32)
