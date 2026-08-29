"""
tests/test_data.py - Unit tests for Dataset, Transforms, and Zero-Leakage Split Integrity.
"""
import unittest
from pathlib import Path
import pandas as pd
import torch

from src.config.config import PROJECT_ROOT
from src.data.dataset import DamageDataset, create_dataloaders
from src.data.splits import verify_leak_free_splits, load_clean_splits
from src.data.transforms import get_train_transforms, get_val_transforms


class TestDataLayer(unittest.TestCase):
    def setUp(self):
        self.clean_csv = PROJECT_ROOT / "data" / "clean_dataset.csv"

    def test_clean_dataset_exists(self):
        self.assertTrue(self.clean_csv.exists(), "data/clean_dataset.csv must exist")

    def test_zero_leakage_audit(self):
        audit = verify_leak_free_splits(self.clean_csv)
        self.assertTrue(audit['is_leak_free'], "Splits must have zero coordinate and hash overlap")
        self.assertEqual(audit['group_overlap_train_val'], 0)
        self.assertEqual(audit['group_overlap_train_test'], 0)
        self.assertEqual(audit['group_overlap_val_test'], 0)
        self.assertEqual(audit['contaminated_images_count'], 0)

    def test_dataset_item_format(self):
        train_df, _, _ = load_clean_splits(self.clean_csv)
        tf = get_val_transforms(image_size=128)
        ds = DamageDataset(train_df.head(10), transform=tf)
        
        img, label, meta = ds[0]
        self.assertIsInstance(img, torch.Tensor)
        self.assertEqual(img.shape, (3, 128, 128))
        self.assertIn(label, [0, 1])
        self.assertIn('filename', meta)
        self.assertIn('longitude', meta)
        self.assertIn('latitude', meta)
        self.assertIn('coordinate_group', meta)


if __name__ == '__main__':
    unittest.main()
