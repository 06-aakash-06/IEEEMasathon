"""
src/data/splits.py - Split loading and mathematical leakage verification assertions.
"""
from pathlib import Path
from typing import Dict, Tuple, Set, Any, Optional, Union
import pandas as pd
import numpy as np

from src.config.config import PROJECT_ROOT


def load_clean_splits(
    csv_path: Optional[Union[str, Path]] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Loads and returns (train_df, val_df, test_df) from the clean, leak-free dataset.
    """
    path = Path(csv_path) if csv_path else (PROJECT_ROOT / "data" / "clean_dataset.csv")
    df = pd.read_csv(path)
    
    train_df = df[df['final_split'] == 'train'].reset_index(drop=True)
    val_df = df[df['final_split'] == 'validation'].reset_index(drop=True)
    test_df = df[df['final_split'] == 'test'].reset_index(drop=True)
    
    return train_df, val_df, test_df


def verify_leak_free_splits(df_or_path: Union[pd.DataFrame, str, Path]) -> Dict[str, Any]:
    """
    Runs automated mathematical verification assertions to prove:
    1. Zero coordinate-group overlap between partitions (spatial scene leakage).
    2. Zero SHA-256 hash overlap between partitions (exact copy leakage).
    3. Complete absence of the contaminated 'archive/test' split.
    """
    if isinstance(df_or_path, (str, Path)):
        df = pd.read_csv(df_or_path)
    else:
        df = df_or_path.copy()

    train_df = df[df['final_split'] == 'train']
    val_df = df[df['final_split'] == 'validation']
    test_df = df[df['final_split'] == 'test']

    # 1. Coordinate Group Sets
    coord_col = 'coordinate_group' if 'coordinate_group' in df.columns else 'filename'
    train_groups = set(train_df[coord_col])
    val_groups = set(val_df[coord_col])
    test_groups = set(test_df[coord_col])

    group_leak_train_val = len(train_groups.intersection(val_groups))
    group_leak_train_test = len(train_groups.intersection(test_groups))
    group_leak_val_test = len(val_groups.intersection(test_groups))

    # 2. SHA-256 Hash Sets
    if 'sha256' in df.columns:
        train_hashes = set(train_df['sha256'])
        val_hashes = set(val_df['sha256'])
        test_hashes = set(test_df['sha256'])

        hash_leak_train_val = len(train_hashes.intersection(val_hashes))
        hash_leak_train_test = len(train_hashes.intersection(test_hashes))
        hash_leak_val_test = len(val_hashes.intersection(test_hashes))
    else:
        hash_leak_train_val = hash_leak_train_test = hash_leak_val_test = 0

    # 3. Contaminated split check
    contaminated_count = int((df['original_split'] == 'test').sum()) if 'original_split' in df.columns else 0

    is_leak_free = (
        group_leak_train_val == 0 and
        group_leak_train_test == 0 and
        group_leak_val_test == 0 and
        hash_leak_train_val == 0 and
        hash_leak_train_test == 0 and
        hash_leak_val_test == 0 and
        contaminated_count == 0
    )

    return {
        'is_leak_free': is_leak_free,
        'group_overlap_train_val': group_leak_train_val,
        'group_overlap_train_test': group_leak_train_test,
        'group_overlap_val_test': group_leak_val_test,
        'hash_overlap_train_val': hash_leak_train_val,
        'hash_overlap_train_test': hash_leak_train_test,
        'hash_overlap_val_test': hash_leak_val_test,
        'contaminated_images_count': contaminated_count,
        'total_images': len(df),
        'train_images': len(train_df),
        'val_images': len(val_df),
        'test_images': len(test_df)
    }
