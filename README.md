# Strata

**First place at IEEE MASATHON, a national AI hackathon.**

After a hurricane, response teams need to decide which areas to inspect first while imagery and field reports are still incomplete. Strata turns aerial imagery into a map of predicted damage, groups nearby flagged tiles into inspection zones, and gives reviewers model scores and visual explanations for individual tiles.

- **Data integrity.** Rebuilt a Hurricane Harvey dataset split around 14,207 coordinate groups after the original test folder was found to overlap substantially with training data. The committed manifest contains 20,992 tiles with zero cross-split overlap in recorded hashes or coordinate groups.
- **Model evaluation.** The strongest individual model, ConvNeXt-Tiny, recorded **99.69% damage F1 on 3,150 validation tiles**. The three-model ensemble recorded **98.64% accuracy on a 440-tile validation demo subset**.
- **Decision support.** Reviewers can inspect model disagreement, compare Grad-CAM overlays, and see when the system recommends collecting better imagery.

## Explore the application

Run the Next.js app locally to browse a precomputed Hurricane Harvey case study. The overview links to mapped zones, tile assessments, a review queue, and a situation report. The repository includes the [saved demo predictions](frontend/public/data/situation_report.csv), [report summary](frontend/src/data/report-data.json), and [10-image upload sample](demo_batch_10_images.zip). A verified public deployment URL is currently unavailable.

The figure below is an existing dataset analysis visualization.

![Hurricane Harvey tile locations across the Texas Gulf Coast](eda_outputs/05_spatial_geographical_distribution.png)

## Architecture

```mermaid
flowchart LR
    A[Image tile] --> B[Resize and normalize]
    B --> C[ConvNeXt, ResNet-50, EfficientNet]
    C --> D[Weighted damage score]
    C --> E[Disagreement and Grad-CAM]
    B --> F[Optional RemoteCLIP similarity]
    A --> G[Optional reconstruction and SSIM residual]
    D --> H[Triage and review]
    E --> H
    F --> H
    I[Coordinates and Harvey storm track] --> J[DBSCAN zones and storm context]
    H --> J
    H --> K[Next.js tile inspection]
    G --> K
    J --> L[Map and situation report]
```

The inference layer renormalizes the weights of available voting models. The tracked demo uses ConvNeXt-Tiny, ResNet-50 and EfficientNet-B0, with relative weights of 0.35, 0.25 and 0.25. The ResNet wrapper accepts external remote-sensing weights. The training CLI defaults to ImageNet initialization, and the saved metrics do not establish remote-sensing pretraining. Logistic regression and LightGBM stacking and post-hoc calibration are implemented as optional paths. The saved demo uses weighted averaging with calibration disabled. See the [model snapshot](frontend/src/data/model-status.json) and [capability status](FEATURE_STATUS.md).

### Counterfactual reconstruction

A convolutional autoencoder with an 8 × 8 spatial bottleneck reconstructs 128 × 128 RGB tiles. The training script selects undamaged training tiles, optimizes a weighted SSIM and MSE loss, selects a checkpoint using undamaged validation tiles, and can print a damaged-versus-undamaged residual comparison. With compatible weights, the tile interface shows the original image, an expected-intact reconstruction, and a local SSIM dissimilarity overlay. The overlay highlights reconstruction errors for inspection and has no effect on the classifier vote or escalation rules.

GitHub contains the [training script](scripts/train_autoencoder.py) and [residual explainer](src/explainability/reconstruction.py). Training completion, residual separation and localization quality remain unverified. The per-tile normalized overlay and its area statistic are relative reconstruction-error summaries. Reliable damage segmentation or recovery of the actual pre-storm scene would require separate validation.

### Dataset integrity

The historical audit reports that 1,079 of 2,000 tiles in the original test folder matched files in the original training folder byte for byte. The remediation excluded that test folder, deduplicated the remaining pool by SHA-256 and assigned exact coordinate groups together, stratifying by group label composition with seed 42.

| Partition | Tiles |
| --- | ---: |
| Train | 14,694 |
| Validation | 3,150 |
| Test | 3,148 |
| Total | 20,992 |

The [committed manifest](data/clean_dataset.csv) contains 20,992 distinct recorded hashes and 14,207 coordinate groups. Both identifiers are disjoint across partitions. The [historical audit](data/leakage_audit.md) explains the one-row discrepancy with the original report. The raw archive is absent, so the published metadata checks cannot independently establish the original duplicate rate or rule out near-duplicates, overlapping footprints and regional correlations.

### Evaluation

| Individual CNN | Validation accuracy | Damage F1 | Damage recall |
| --- | ---: | ---: | ---: |
| [ConvNeXt-Tiny](experiments/results/convnext_best.json) | 99.59% | 99.69% | 99.57% |
| [ResNet-50](experiments/results/resnet_rso_best.json) | 96.25% | 97.21% | 97.71% |
| [EfficientNet-B0](experiments/results/efficientnet_best.json) | 99.33% | 99.50% | 99.38% |

These are saved best-epoch results on the same 3,150-tile validation split. The separately exported [ensemble demo](frontend/public/data/situation_report.csv) contains 276 true positives, six false positives, 158 true negatives and zero false negatives across 440 validation tiles. That gives 98.64% accuracy, 98.92% damage F1 and 100% recall on the subset. ConvNeXt alone had 99.46% F1 at a 0.5 threshold on the same export. The demo does not show an ensemble improvement over the strongest member. A 3,148-tile test split and [evaluation CLI](scripts/evaluate.py) exist. No blind-test result is published.

### Uncertainty and geographic triage

- The pipeline uses the standard deviation and range of member scores to flag disagreement. Grad-CAM shows per-CNN attribution for individual assessments. The primary CNN's attribution stability is estimated using three Gaussian perturbations.
- A local optional path compares frozen RemoteCLIP embeddings to damage and no-damage centroids. The [centroid artifact](experiments/results/remoteclip/remoteclip_centroids.joblib) is tracked. The classifier head and backbone weights are absent from GitHub, and the hosted configuration disables RemoteCLIP and the optional Moondream2 VLM.
- Rules combine available uncertainty signals to suggest another satellite pass or drone inspection. These recommendations are advisory. Triage categories and reviewer actions support human verification. The deployed UI design stores its audit trail in the browser.
- DBSCAN clusters flagged coordinates into inspection zones. The map displays the [NOAA HURDAT2 Harvey track](data/harvey_hurdat2_track.csv), and the pipeline computes proximity to that track. Triage scores prioritize candidate inspection areas. They have no validated interpretation as estimates of survivor likelihood.

## Run locally

Use Node.js 22 or later with npm. From a fresh checkout:

```sh
git clone https://github.com/06-aakash-06/IEEEMasathon.git
cd IEEEMasathon/frontend
npm ci
npm run dev
```

Open [localhost:3000](http://localhost:3000) to browse the bundled case study. The Next.js dev server serves the demo data and reporting route. Live uploads use a separate Python function under `frontend/api/`; ordinary Next.js development does not serve that function. The hosted configuration resolves its CNN and optional autoencoder weights from external storage. A working live setup depends on compatible checkpoint access and a Python function runtime.

To verify the committed data partition metadata from the repository root, use Python 3.11 and a virtual environment:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/prepare_data.py
python -m unittest discover -s tests -p 'test_*.py' -v
```

`prepare_data.py` checks the existing manifest. Reproducing model evaluation requires the original authorized imagery at the manifest paths and matching checkpoints. See the [frontend guide](frontend/README.md) for the app layout and live inference entry points.

## Repository guide

| Path | Purpose |
| --- | --- |
| [frontend/](frontend/) | Next.js, React, TypeScript and Leaflet UI, static demo exports and FastAPI function |
| [src/](src/) | PyTorch models, preprocessing, inference, scikit-learn ensemble and geospatial logic |
| [scripts/](scripts/) | Training, evaluation, dataset checks and demo export |
| [backend/](backend/) | Standalone FastAPI backend from earlier development |
| [data/](data/) and [notebooks/](notebooks/) | Split metadata, historical leakage audit and exploratory analysis |
| [docs/](docs/) | Documentation index and historical records |

The original Streamlit entry point remains in the tree for historical reference.

## Limitations and next experiments

Evaluate on the reserved test split with spatial buffer or region holdouts, then test transfer to other storms and sensors. Validate score calibration and review coverage against observed errors. Compare reconstruction residuals against simpler baselines and annotated damage regions. Measure whether recommended reacquisition improves decisions before treating the sensing rules as an operational policy.
