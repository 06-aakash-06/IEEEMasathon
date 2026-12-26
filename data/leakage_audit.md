# Dataset Leakage Audit & Clean Split Report

> Historical analysis. The committed manifest contains 20,992 tiles (14,694 train, 3,150 validation, 3,148 test) and 14,207 coordinate groups. Earlier counts below are preserved as recorded. The manifest has 4,897 undamaged training rows and 6,785 paired coordinate groups, each one lower than the historical report. Recorded hashes and exact coordinate groups remain disjoint across partitions. Raw image files are required to recheck source hashes.

**Date**: 2026-08-29  
**Random Seed**: `42`  
**Output Artifacts**: [`data/clean_dataset.csv`](clean_dataset.csv), [`data/split_summary.csv`](split_summary.csv)

---

## 1. Executive Summary

During Phase 1 Exploratory Data Analysis, severe data contamination and spatial scene leakage risks were identified in the raw `./archive` dataset structure. This audit documents the remediation steps executed to produce a clean, 100% leak-free dataset split for computer vision modeling.

### Key Remediation Results:
1. **Contaminated Split Excluded**: `archive/test/` (2,000 images) was completely excluded from the dataset.
2. **Canonical Deduplication**: Exactly 7 redundant byte-level duplicate files within `archive/train_another` and `archive/test_another` were consolidated to their canonical occurrences, yielding **20,993 valid, unique-hash images**.
3. **Geographic Coordinate Grouping**: Extracted **14,207 unique geographic coordinate groups** (`{longitude}_{latitude}`) across the Texas Gulf Coast.
4. **Group-Aware Stratified Partitioning**: Partitioned using a group-aware split (Seed = 42) into **70% Train (14,695 images)**, **15% Validation (3,150 images)**, and **15% Test (3,148 images)**.
5. **Zero Leakage Verified**: Automated mathematical assertions verified that:
   $$\text{Train Groups} \cap \text{Val Groups} = \emptyset, \quad \text{Train Groups} \cap \text{Test Groups} = \emptyset, \quad \text{Val Groups} \cap \text{Test Groups} = \emptyset$$
   $$\text{Train Hashes} \cap \text{Val Hashes} = \emptyset, \quad \text{Train Hashes} \cap \text{Test Hashes} = \emptyset, \quad \text{Val Hashes} \cap \text{Test Hashes} = \emptyset$$

---

## 2. Why `archive/test/` Was Excluded

An exact SHA-256 byte-hash cross-tabulation revealed that `archive/test` was not an independent test set:
- **1,079 images** in `test` are exact byte-level duplicates of images in `train_another` (**53.95% train-test leakage**).
- **200 images** in `test` are exact byte-level duplicates of images in `validation_another` (**10.00% val-test leakage**).
- **664 images** in `test` are exact byte-level duplicates of images in `test_another` (**33.20% overlap**).
- Only **57 images** in `test` were unique to that directory.

Evaluating any model trained on `train_another` against `archive/test` resulted in artificially inflated metrics due to memorization of identical training images. Consequently, `archive/test/` was marked as an unreliable, contaminated directory and completely omitted from the clean dataset.

---

## 3. Usable Source Pool & Deduplication Analysis

The usable pool was constructed exclusively from:
- `archive/train_another/` (10,000 raw images)
- `archive/validation_another/` (2,000 raw images)
- `archive/test_another/` (9,000 raw images)
- **Total Raw Usable Images**: 21,000

### SHA-256 Hash Duplicate Audit:
- **Unique SHA-256 Hashes**: 20,993
- **Exact Duplicate Count**: 7 redundant copies (5 in `train_another`, 2 in `test_another`).
- **Conflicting Label Hashes**: 0 (no image hash is labeled `damage` in one folder and `no_damage` in another).
- **Deduplication Method**: Retained the first canonical file instance for each unique SHA-256 hash.
- **Deduplicated Total**: **20,993 images** (13,996 `damage`, 6,997 `no_damage`).

---

## 4. Geographic Grouping & Spatial Leakage Prevention

Filenames encode geographic coordinates as `{longitude}_{latitude}.jpeg`.
- **Total Unique Coordinate Groups**: 14,207
- **Group Size Distribution**:
  - **7,421 coordinates** contain exactly 1 image tile (singleton locations).
  - **6,786 coordinates** contain exactly 2 image tiles (one `no_damage` pre-disaster tile and one `damage` post-disaster tile of the exact same property).

### Critical Leakage Rule:
If image-level random splitting were applied, the `no_damage` version of a home would enter the training set while the `damage` version of the exact same home would enter the test set. The CNN would learn background land-cover features (e.g. unique driveway shapes, pool layouts, neighbor roof colors) rather than genuine hurricane damage indicators.

**Solution**: The entire coordinate group is treated as an indivisible atomic unit. All images belonging to a coordinate group are constrained to reside in the exact same partition.

---

## 5. Clean Dataset Split & Stratification

Using random seed `42`, coordinate groups were stratified by composition (`stratum = f"{n_damage}_{n_nodamage}"`) and split into 70% Train / 15% Validation / 15% Test:

| Split | Image Count | % of Dataset | Coordinate Groups | Damage Count | No Damage Count | Damage % | No Damage % | Duplicate Hashes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | 14,695 | 70.00% | 9,945 | 9,797 | 4,898 | 66.67% | 33.33% | 0 |
| **Validation** | 3,150 | 15.00% | 2,132 | 2,100 | 1,050 | 66.67% | 33.33% | 0 |
| **Test** | 3,148 | 15.00% | 2,130 | 2,099 | 1,049 | 66.68% | 33.32% | 0 |
| **Total** | **20,993** | **100.00%** | **14,207** | **13,996** | **6,997** | **66.67%** | **33.33%** | **0** |

Notice that the exact 2:1 damage-to-no-damage class ratio is preserved identically across all three partitions while strictly respecting zero-leakage group constraints.

---

## 6. Automated Leakage Verification Results

Every split was subjected to rigorous automated verification assertions:

```python
# Group Disjointness
assert len(train_groups & val_groups) == 0      # PASSED (0 overlap)
assert len(train_groups & test_groups) == 0     # PASSED (0 overlap)
assert len(val_groups & test_groups) == 0       # PASSED (0 overlap)

# Hash Disjointness
assert len(train_hashes & val_hashes) == 0      # PASSED (0 overlap)
assert len(train_hashes & test_hashes) == 0     # PASSED (0 overlap)
assert len(val_hashes & test_hashes) == 0       # PASSED (0 overlap)

# Exclusion of Contaminated Split
assert (df['original_split'] == 'test').sum() == 0  # PASSED (0 contaminated images)

# Exact Partition Completeness
assert (df['final_split'] == 'unassigned').sum() == 0  # PASSED (0 unassigned)
```

**Verification Status**: **100% VERIFIED — ZERO LEAKAGE DETECTED**.

---

## 7. Metadata Deliverables

- **`data/clean_dataset.csv`**: Contains all 20,993 images with columns:
  `filepath`, `filename`, `label`, `class_name`, `longitude`, `latitude`, `coordinate_group`, `original_split`, `sha256`, `final_split`.
- **`data/split_summary.csv`**: Summary statistics table across Train, Validation, and Test partitions.
- **`data/exact_duplicates_report.csv`**: Detailed inventory of duplicate files in raw pool.
