"""
duplicate_analyzer.py - Duplicate & Cross-Split Data Leakage Investigation
"""
import os
import hashlib
from typing import Dict, List, Tuple, Any
from PIL import Image
import numpy as np
import pandas as pd


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Computes difference hash (dHash) for an image."""
    img_gray = image.convert('L').resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.array(img_gray)
    diff = arr[:, 1:] > arr[:, :-1]
    return hex(int(''.join(['1' if x else '0' for x in diff.flatten()]), 2))[2:].zfill(hash_size * hash_size // 4)


def analyze_duplicates_and_leakage(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Analyzes exact SHA256 duplicates, coordinate overlaps, and split cross-contamination.
    """
    splits = sorted(df['split'].unique().tolist())
    
    # Hash overlap matrix
    hash_overlap = pd.DataFrame(0, index=splits, columns=splits, dtype=int)
    coord_overlap = pd.DataFrame(0, index=splits, columns=splits, dtype=int)
    
    for s1 in splits:
        h1 = set(df[df['split'] == s1]['sha256'])
        c1 = set(df[df['split'] == s1]['filename'])
        for s2 in splits:
            h2 = set(df[df['split'] == s2]['sha256'])
            c2 = set(df[df['split'] == s2]['filename'])
            hash_overlap.loc[s1, s2] = len(h1.intersection(h2))
            coord_overlap.loc[s1, s2] = len(c1.intersection(c2))
            
    # Check conflicting class labels for same sha256 or coordinate
    hash_class_conflicts = df.groupby('sha256')['class'].nunique()
    cross_class_hashes = int((hash_class_conflicts > 1).sum())
    
    coord_class_counts = df.groupby('filename')['class'].nunique()
    paired_coordinates = int((coord_class_counts > 1).sum())
    
    # Total duplicates
    total_images = len(df)
    unique_hashes = df['sha256'].nunique()
    exact_duplicates = total_images - unique_hashes
    
    return {
        'total_images': total_images,
        'unique_sha256_hashes': unique_hashes,
        'exact_duplicates_count': exact_duplicates,
        'cross_class_hash_conflicts': cross_class_hashes,
        'paired_coordinates_count': paired_coordinates,
        'hash_overlap_matrix': hash_overlap.to_dict(),
        'coord_overlap_matrix': coord_overlap.to_dict()
    }


if __name__ == '__main__':
    df = pd.read_csv('eda_outputs/dataset_analysis.csv')
    res = analyze_duplicates_and_leakage(df)
    print("Duplicate & Leakage Report:")
    for k, v in res.items():
        print(f"  {k}: {v}")
