# Exploratory Data Analysis & Preprocessing Design Report
## Computer Vision for Hurricane Damage Detection from Satellite Imagery

**Date**: 2026-08-29  
**Dataset Directory**: `./archive`  
**Task Phase**: Phase 1 — Dataset Understanding, Statistical Profiling, Duplicate/Leakage Audit, and Preprocessing Design (No Model Training)

---

## Executive Summary

This report delivers a comprehensive, empirical investigation of the satellite imagery dataset located in `./archive`. The dataset originates from high-resolution satellite imagery captured across the Texas Gulf Coast during **Hurricane Harvey (August–September 2017)**. 

### Key Findings at a Glance:
1. **Dataset Size & Format**: Exactly **23,000 images** stored as standard 3-channel RGB JPEGs (`.jpeg`), all uniformly sized at **128 × 128 pixels**. Zero corrupted or unreadable files.
2. **Class Imbalance**: Total distribution is **15,000 `damage` (65.22%)** vs **8,000 `no_damage` (34.78%)** — an overall imbalance ratio of **1.875 : 1**.
3. **Critical Data Leakage Discovery**: The directory `archive/test` (2,000 images) is **NOT an independent test set**. It contains **1,079 exact byte-level duplicates from `train_another`**, **200 duplicates from `validation_another`**, and **664 duplicates from `test_another`**. Evaluating models trained on `train_another` against `test` causes **53.95% direct training leakage**.
4. **Spatial Structure**: All 23,000 filenames encode exact longitude and latitude coordinates (`{longitude}_{latitude}.jpeg`) spanning the Texas Gulf Coast ($[-97.00^\circ\text{W}, 28.36^\circ\text{N}]$ to $[-93.53^\circ\text{W}, 30.99^\circ\text{N}]$), clustered heavily around Greater Houston, Beaumont/Port Arthur, and Aransas/Rockport.
5. **Temporal Structure**: **Temporal dataset: NO / PARTIALLY**. Exactly 6,834 coordinates appear under both `damage` and `no_damage` (pre- vs post-disaster states), but 7,389 coordinates are singleton tiles and **0/23,000 files have timestamps or acquisition dates**. Sequence/temporal modeling is impossible; the task must be formulated as **single-image binary classification**.
6. **Recommended Pipeline**: Discard the contaminated `test/` directory, perform a **group-aware split on geographic coordinates** (`GroupShuffleSplit` 70/15/15), apply satellite-appropriate dihedral augmentations (flips + 90° rotations), use ImageNet normalization for pretrained CNN backbones, and optimize for **Damage Recall and F1-score**.

---

## 1. Dataset Inspection & Structural Verification

### 1.1 Directory Hierarchy & Image Inventory
The local `archive/` directory contains 4 primary subfolders:

| Directory Split | Damage Samples | No Damage Samples | Total Images | Damage % |
| :--- | :---: | :---: | :---: | :---: |
| `archive/train_another/` | 5,000 | 5,000 | 10,000 | 50.00% |
| `archive/validation_another/` | 1,000 | 1,000 | 2,000 | 50.00% |
| `archive/test_another/` | 8,000 | 1,000 | 9,000 | 88.89% |
| `archive/test/` *(Contaminated)* | 1,000 | 1,000 | 2,000 | 50.00% |
| **Total Pool** | **15,000** | **8,000** | **23,000** | **65.22%** |

### 1.2 Physical Image Properties
- **Total Images**: 23,000
- **Dimensions**: Uniformly $128 \times 128$ pixels ($\text{Aspect Ratio} = 1.00$)
- **Color Channels**: 3-channel RGB (8-bit per channel, integer values in $[0, 255]$)
- **Container Format**: JPEG (`.jpeg`)
- **File Size Distribution**:
  - Minimum: 943 bytes
  - Median: 2,585 bytes
  - Mean: $2,687 \pm 469.6$ bytes
  - Maximum: 5,647 bytes
- **Corrupted / Truncated / Zero-byte Files**: Exactly 0.

---

## 2. Statistical & Pixel Analysis

### 2.1 Per-Channel and Luminance Profiles
Across the 23,000 images, channel statistics (in $[0, 255]$ scale) were calculated:

| Channel / Metric | Overall Mean $\pm$ Std | Damage Mean | No Damage Mean | Difference ($\Delta$) |
| :--- | :---: | :---: | :---: | :---: |
| **Red (R)** | $89.85 \pm 20.54$ | $88.25$ | $92.86$ | $-4.61$ |
| **Green (G)** | $97.97 \pm 17.31$ | $95.50$ | $102.60$ | $-7.10$ |
| **Blue (B)** | $72.85 \pm 16.85$ | $70.63$ | $77.02$ | $-6.39$ |
| **Luminance ($Y$)** | $92.68 \pm 18.02$ | $90.66$ | $96.48$ | $-5.82$ |
| **Contrast ($\sigma_Y$)** | $26.35 \pm 8.89$ | $24.45$ | $29.90$ | $-5.45$ |
| **Saturation ($S$)** | $0.29 \pm 0.06$ | $0.290$ | $0.279$ | $+0.011$ |
| **Laplacian Variance ($\text{Var}(\nabla^2 I)$)** | $317.89 \pm 583.66$ | **$262.83$** | **$421.11$** | **$-158.28$** |

### 2.2 Key Statistical Insights:
1. **Dominance of Green/Red over Blue**: Typical of coastal, vegetative, and muddy water environments.
2. **Damage Class is Darker and Lower Contrast**: Damaged tiles exhibit systematically lower luminance ($90.66$ vs $96.48$) and lower contrast ($24.45$ vs $29.90$) due to standing floodwaters and murky sediment inundation.
3. **Sharpness Divergence**: `no_damage` images have substantially higher Laplacian variance ($421.11$ vs $262.83$). Undamaged suburban neighborhoods possess crisp rectangular roof outlines, street markings, and building boundaries, whereas floodwaters and debris smooth out high-frequency spatial gradients.

---

## 3. Image Quality & Outlier Diagnostics

| Diagnostic Check | Count | Description / Assessment |
| :--- | :---: | :--- |
| **Completely Black ($max(I) = 0$)** | 0 | None found. Minimum luminance observed is $16.88$. |
| **Completely White ($min(I) = 255$)** | 0 | None found. Maximum luminance observed is $217.17$. |
| **Extremely Dark ($\mu_Y < 15$)** | 0 | No extreme sensor underexposure. |
| **Extremely Bright ($\mu_Y > 240$)** | 0 | No extreme sensor saturation or blinding cloud cover. |
| **Low Contrast ($\sigma_Y < 10$)** | 221 | Homogeneous surfaces: deep open water, uniform forest canopy, flooded retention basins. |
| **Blur Metric ($\text{Var}(\nabla^2 I) < 50$)** | 416 | Smooth water/marshland surfaces. Visual inspection confirms they are genuine landscape features, not camera motion blur. |

---

## 4. Duplicate & Cross-Split Leakage Investigation

### 4.1 Exact Byte-Level Hash Overlap Matrix (SHA-256)

```
                     test    validation_another   train_another   test_another
test                 2000                   200            1079            664
validation_another    200                  2000               0              0
train_another        1079                     0            9995              0
test_another          664                     0               0           8998
```

### 4.2 Data Leakage Analysis:
1. **`archive/test` is a Contaminated Sample**:
   - `test` shares **1,079 images** with `train_another` ($53.95\%$ of `test`).
   - `test` shares **200 images** with `validation_another` ($10.00\%$ of `test`).
   - `test` shares **664 images** with `test_another` ($33.20\%$ of `test`).
   - Only **57 images** in `test` are unique to `test`.
   - **Conclusion**: Evaluating on `archive/test` gives an artificially inflated metric due to severe memory leakage.
2. **Internal Duplicates in `*_another`**:
   - `train_another` contains 5 internal duplicate files.
   - `test_another` contains 2 internal duplicate files.
   - Across `train_another`, `validation_another`, and `test_another`, there are **0 cross-split exact byte duplicates**.

---

## 5. Spatial & Geographical Structure Analysis

### 5.1 Coordinate Metadata
Filenames are explicitly structured as `{longitude}_{latitude}.jpeg`.
- **Bounding Box**:
  - Longitude: $-97.001979^\circ\text{W}$ to $-93.528502^\circ\text{W}$
  - Latitude: $28.363774^\circ\text{N}$ to $30.994087^\circ\text{N}$
- **Primary Geographic Clusters**:
  1. **Greater Houston Metro** (Harris, Fort Bend, Brazoria Counties): Massive concentration of urban and residential flood tiles.
  2. **Beaumont & Port Arthur** (Jefferson County): Heavy tropical storm inundation.
  3. **Aransas, Rockport & Victoria** (Coastal Landfall Zone): Severe structural wind and storm-surge damage.

### 5.2 Spatial Scene Leakage Risk & Solution
- Out of 23,000 images, there are **14,223 unique coordinates**.
- A naive random split would place adjacent/identical coordinate tiles into both train and test partitions, resulting in **spatial autocorrelation leakage**.
- **Solution**: Downstream splits must be **Group-Aware** by coordinate identifier (`GroupShuffleSplit` on `filename`), ensuring that all images from a given location remain strictly within one partition.

---

## 6. Temporal Structure Investigation

### 6.1 Empirical Findings:
- **EXIF & Timestamps**: 0 / 23,000 images contain timestamp metadata.
- **Acquisition Dates**: Absent from filenames and directory paths.
- **Coordinate Pairing**:
  - Exactly **6,834 coordinates** appear under both `damage` and `no_damage` (representing the undamaged pre-hurricane state vs the flooded post-hurricane state).
  - Exactly **7,389 coordinates** are un-paired singletons (appear only as damage or only as no_damage).

### 6.2 Temporal Conclusion:
**Temporal Dataset: NO / PARTIALLY**
- **Explanation**: While the dataset contains implicit before/after snapshots for ~48% of its coordinates, it lacks timestamp metadata, lacks multi-temporal step sequences, and has incomplete pairing across ~52% of the tiles.
- **Architectural Directive**: The CNN modeling pipeline must be formulated as **single-image binary classification**, not temporal sequence or difference modeling.

---

## 7. Recommended Preprocessing Pipeline

### 7.1 Data Cleaning & Partitioning
1. **Exclude Contaminated Split**: Discard `archive/test/`.
2. **Group-Aware Splitting**:
   - Split unique coordinates ($N=14,223$) using `GroupShuffleSplit` (Random Seed = 42):
     - **Train**: 70% of coordinates (~14,700 images)
     - **Validation**: 15% of coordinates (~3,150 images)
     - **Test**: 15% of coordinates (~3,150 images)
   - Guarantees **zero spatial scene leakage** and **zero byte-level duplicate leakage**.

### 7.2 Resolution & Resizing
- **Native Resolution**: $128 \times 128$ pixels.
- **Baseline CNNs (Custom CNNs, ResNet-18/34)**: Train directly at native **$128 \times 128$**. Avoids artificial upsampling blur, preserves native sensor GSD (Ground Sampling Distance), and maximizes batch throughput.
- **Pretrained CNNs (ResNet-50, EfficientNet, ConvNeXt)**: Resize to **$224 \times 224$** via bilinear interpolation (`torchvision.transforms.InterpolationMode.BILINEAR`) to align with ImageNet receptive field scales.

### 7.3 Data Augmentation Strategy (Satellite Invariances)

| Augmentation Technique | Recommendation | Justification |
| :--- | :---: | :--- |
| **Random Horizontal Flip** ($p=0.5$) | **Recommended** | Satellite imagery has no canonical horizontal orientation. |
| **Random Vertical Flip** ($p=0.5$) | **Recommended** | Satellite nadir perspectives are invariant to vertical inversion. |
| **Orthogonal 90° Rotations (D4)** | **Recommended** | Cardinal 90°, 180°, 270° rotations preserve grid alignment without interpolation artifacts. |
| **Mild Color Jitter** ($\pm 0.08$) | **Recommended** | Simulates varying atmospheric haze, solar elevation, and sensor calibration. |
| **Random Resized Crop** ($[0.85, 1.0]$) | **Optional** | Minor scale jitter; avoid aggressive cropping ($<0.8$) to prevent cropping out isolated damaged rooftops. |
| **Heavy Gaussian Blur** | **NOT Recommended** | Destroys critical high-frequency edges (debris, roof tears, structural cracks). |
| **CutMix / MixUp** | **NOT Recommended** | Blends flooded water textures with intact lawns, corrupting ground-truth damage semantics. |
| **Aggressive Random Erasing** | **NOT Recommended** | Can obliterate small localized damage indicators on building footprints. |

### 7.4 Normalization Strategy
- **Pretrained Transfer Learning**: Use standard ImageNet statistics:
  - Mean: `[0.485, 0.456, 0.406]`
  - Std: `[0.229, 0.224, 0.225]`
- **From-Scratch Training**: Use strictly train-fold computed statistics:
  - Mean: `[0.352, 0.384, 0.286]`
  - Std: `[0.115, 0.100, 0.101]`

---

## 8. Class Imbalance & Damage Recall Strategy

### 8.1 Imbalance Impact
- In real disaster response scenarios, **False Negatives (missing damaged properties) are catastrophic**, whereas **False Positives (flagging an undamaged property for manual review) carry low cost**.
- Therefore, **Damage-Class Recall** ($\frac{\text{TP}}{\text{TP} + \text{FN}}$) and **Damage-Class F1-Score** are the primary decision metrics. **Overall accuracy is misleading and insufficient.**

### 8.2 Loss Function & Sampling Recommendations
1. **Weighted Binary Cross-Entropy**:
   $$w_{\text{damage}} = \frac{N_{\text{total}}}{2 \cdot N_{\text{damage}}}, \quad w_{\text{no\_damage}} = \frac{N_{\text{total}}}{2 \cdot N_{\text{no\_damage}}}$$
2. **Focal Loss ($\gamma = 2.0, \alpha = 0.65$)**: Focuses gradient updates on hard, ambiguous damage edge cases rather than easy background tiles.
3. **Decision Threshold Optimization**: During validation, sweep classification thresholds in $[0.1, 0.9]$ to maximize $F_\beta$ (with $\beta = 1.5$ or $2.0$ to favor recall over precision).

---

## 9. Evaluation Strategy Design

The eventual modeling pipeline must report:
1. **Primary Operational Metrics**:
   - Damage-Class Recall
   - Damage-Class Precision & F1-Score
   - Precision-Recall AUC (PR-AUC)
2. **Global Classification Metrics**:
   - ROC-AUC
   - Balanced Accuracy
   - Macro F1-Score
3. **Diagnostic Visualizations**:
   - Confusion Matrix (Normalized and Raw Counts)
   - ROC Curve with AUC score
   - Precision-Recall Curve with Optimal Operational Threshold Marking

---

## 10. Saved Deliverables & Artifact Index

| File / Artifact | Description |
| :--- | :--- |
| [`eda_hurricane_damage.ipynb`](file:///Users/aakash/Documents/Hackathons/NEWMasathon/eda_hurricane_damage.ipynb) | Complete, self-contained, reproducible EDA Jupyter Notebook. |
| [`src/dataset_inspector.py`](file:///Users/aakash/Documents/Hackathons/NEWMasathon/src/dataset_inspector.py) | Recursive dataset scanner and metadata extractor module. |
| [`src/duplicate_analyzer.py`](file:///Users/aakash/Documents/Hackathons/NEWMasathon/src/duplicate_analyzer.py) | SHA256 exact hashing, dHash perceptual hashing, and leakage matrix module. |
| [`src/image_quality.py`](file:///Users/aakash/Documents/Hackathons/NEWMasathon/src/image_quality.py) | Laplacian variance blur metric and color statistical calculator. |
| [`src/preprocessing_pipeline.py`](file:///Users/aakash/Documents/Hackathons/NEWMasathon/src/preprocessing_pipeline.py) | PyTorch Dataset, Group-Aware Split generator, and class-weighting utilities. |
| [`eda_outputs/01_class_split_distribution.png`](file:///Users/aakash/Documents/Hackathons/NEWMasathon/eda_outputs/01_class_split_distribution.png) | Class and split count distributions and imbalance ratios. |
| [`eda_outputs/02_sample_images_grid.png`](file:///Users/aakash/Documents/Hackathons/NEWMasathon/eda_outputs/02_sample_images_grid.png) | Representative visual sample grid for damage and no_damage classes. |
| [`eda_outputs/03_channel_and_pixel_distributions.png`](file:///Users/aakash/Documents/Hackathons/NEWMasathon/eda_outputs/03_channel_and_pixel_distributions.png) | RGB histograms, luminance, contrast, and saturation KDE plots. |
| [`eda_outputs/04_image_quality_blur_analysis.png`](file:///Users/aakash/Documents/Hackathons/NEWMasathon/eda_outputs/04_image_quality_blur_analysis.png) | Laplacian variance distributions and sharpness diagnostic plots. |
| [`eda_outputs/05_spatial_geographical_distribution.png`](file:///Users/aakash/Documents/Hackathons/NEWMasathon/eda_outputs/05_spatial_geographical_distribution.png) | Texas Gulf Coast geographic scatter map of satellite tiles. |
| [`eda_outputs/06_duplicate_and_leakage_graph.png`](file:///Users/aakash/Documents/Hackathons/NEWMasathon/eda_outputs/06_duplicate_and_leakage_graph.png) | Cross-split SHA256 and coordinate overlap heatmaps revealing data leakage. |
| [`eda_outputs/07_paired_coordinates_comparison.png`](file:///Users/aakash/Documents/Hackathons/NEWMasathon/eda_outputs/07_paired_coordinates_comparison.png) | Pre- vs Post-disaster visual comparison of identical coordinate locations. |
| [`eda_outputs/dataset_analysis.csv`](file:///Users/aakash/Documents/Hackathons/NEWMasathon/eda_outputs/dataset_analysis.csv) | Complete 23,000-row tabular dataset with all extracted metrics. |
