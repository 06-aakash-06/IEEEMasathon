"""
scripts/prepare_data.py - Verification and preparation of the leak-free clean dataset partitions.
"""
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from src.data.splits import verify_leak_free_splits, load_clean_splits


def main():
    print("=" * 70)
    print("🛰️ SATELLITE DISASTER INTELLIGENCE - DATASET PREPARATION & AUDIT")
    print("=" * 70)

    clean_csv = PROJECT_ROOT / "data" / "clean_dataset.csv"
    if not clean_csv.exists():
        print(f"❌ Error: Clean dataset CSV not found at {clean_csv}")
        sys.exit(1)

    print(f"Loading dataset from: {clean_csv}")
    train_df, val_df, test_df = load_clean_splits(clean_csv)

    print(f"\nPartition Sizes:")
    print(f"  • Training:   {len(train_df):,} tiles ({len(train_df)/(len(train_df)+len(val_df)+len(test_df))*100:.1f}%)")
    print(f"  • Validation: {len(val_df):,} tiles ({len(val_df)/(len(train_df)+len(val_df)+len(test_df))*100:.1f}%)")
    print(f"  • Test:       {len(test_df):,} tiles ({len(test_df)/(len(train_df)+len(val_df)+len(test_df))*100:.1f}%)")

    print("\nRunning Zero-Leakage Verification Assertions...")
    audit = verify_leak_free_splits(clean_csv)

    print(f"  - Coordinate Group Overlap (Train/Val):   {audit['group_overlap_train_val']}")
    print(f"  - Coordinate Group Overlap (Train/Test):  {audit['group_overlap_train_test']}")
    print(f"  - Coordinate Group Overlap (Val/Test):    {audit['group_overlap_val_test']}")
    print(f"  - SHA-256 Hash Overlap (Train/Val):       {audit['hash_overlap_train_val']}")
    print(f"  - SHA-256 Hash Overlap (Train/Test):      {audit['hash_overlap_train_test']}")
    print(f"  - SHA-256 Hash Overlap (Val/Test):        {audit['hash_overlap_val_test']}")
    print(f"  - Contaminated 'archive/test' Images:     {audit['contaminated_images_count']}")

    if audit['is_leak_free']:
        print("\n✅ DATASET VERIFICATION PASSED: 100% Leak-Free & Group Disjoint!")
    else:
        print("\n❌ DATASET VERIFICATION FAILED: Overlap detected!")
        sys.exit(1)


if __name__ == "__main__":
    main()
