# 🛰️ Strata — Post-Disaster Satellite Damage Assessment & Disaster Intelligence System

An end-to-end, decision-support machine learning system for rapid post-disaster damage triage from satellite and aerial imagery.

---

## 🌪️ 1. Problem & Operational Context

Following catastrophic events such as hurricanes, tornadoes, and floods, emergency response agencies (such as FEMA, civil defense, and Search-and-Rescue units) require rapid, reliable damage assessment across thousands of square kilometers. 

Existing approaches often treat computer vision as a simple binary classification problem (`image → CNN → damage/no_damage`), which fails in production because:
1. **Uncalibrated confidence** leads to over-triaging or missed catastrophic failures.
2. **Lack of interpretability** prevents human specialists from trusting automated outputs.
3. **Isolated tile predictions** ignore geographic damage clustering and meteorological storm context.
4. **Data leakage and spatial contamination** in naive training splits create false confidence in laboratory metrics.

This system replaces the standard black-box classifier with a complete **Disaster Intelligence & Decision-Support System**.

---

## 🏛️ 2. System Architecture

```
                                 SATELLITE IMAGE TILE
                                          │
                                          ▼
                         ┌─────────────────────────────────┐
                         │   LEAK-FREE PREPROCESSING       │
                         │   • Dihedral D4 Augmentations   │
                         │   • Train-Partition Normalization│
                         └────────────────┬────────────────┘
                                          │
                                          ▼
                         ┌─────────────────────────────────┐
                         │   MULTI-MODEL VISION ENSEMBLE   │
                         │   • ConvNeXt-Tiny (ImageNet)    │
                         │   • ResNet-50 (Remote Sensing)  │
                         │   • EfficientNet-B0 (Fast)      │
                         │   • RemoteCLIP (Foundation)     │
                         │   • VLM (Visual Reasoning Cues) │
                         └────────────────┬────────────────┘
                                          │
                                          ▼
                         ┌─────────────────────────────────┐
                         │   CALIBRATION & DISAGREEMENT    │
                         │   • Platt / Temperature Scaling │
                         │   • Multi-Model Disagreement Std│
                         └────────────────┬────────────────┘
                                          │
                                          ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                              DISASTER INTELLIGENCE LAYER                                │
│                                                                                        │
│  • Calibrated Damage Probability [0.0 - 1.0]                                           │
│  • AI Triage Priority Scoring (🔴 HIGH / 🟡 MEDIUM / 🟢 LOW)                          │
│  • Epistemic Model Disagreement (Triggers Human Review)                                │
│  • Geographic Coordinate Aggregation & Spatial Damage Clustering (DBSCAN)              │
│  • Meteorological Storm Track Proximity (Hurricane Harvey Best Track Overlay)          │
│  • Grad-CAM Visual Roof & Flood Anomaly Heatmaps                                       │
│  • Deterministic Disaster Situation Reports                                            │
└─────────────────────────────────────────┬──────────────────────────────────────────────┘
                                          │
                                          ▼
                         ┌─────────────────────────────────┐
                         │   STREAMLIT DECISION DASHBOARD  │
                         │   & HUMAN-IN-THE-LOOP QUEUE     │
                         └─────────────────────────────────┘
```

---

## 📦 3. Dataset & Zero-Leakage Split Methodology

The dataset comprises **20,993 verified satellite tiles** across the Texas Gulf Coast during **Hurricane Harvey (2017)**.

### Remediation of Spatial & Duplicate Leakage:
- **Exclusion of Contaminated Split**: `archive/test/` was discovered to contain 53.95% duplicate overlap with training pools and was permanently excluded.
- **Coordinate Group Integrity**: 14,207 geographic locations were partitioned as indivisible atomic units. Images of the exact same property (pre- and post-disaster) NEVER cross partitions.
- **Leak-Free Partitions (Seed 42)**:
  - **Training**: 14,695 tiles (70.0%) — 9,945 coordinate groups
  - **Validation**: 3,150 tiles (15.0%) — 2,132 coordinate groups
  - **Test**: 3,148 tiles (15.0%) — 2,130 coordinate groups
  - **Mathematical Proof**: $\text{Train} \cap \text{Val} = \emptyset, \quad \text{Train} \cap \text{Test} = \emptyset, \quad \text{Val} \cap \text{Test} = \emptyset$.

> [!NOTE]
> **Dataset Availability**: The raw imagery dataset (`archive/`) is not tracked in this Git repository due to size constraints. Users should supply their local dataset archive and run `scripts/prepare_data.py` to verify partitions.

---

## 🧠 4. Multi-Model Vision Strategy

Rather than relying on a single architecture, the ensemble synthesizes complementary model families:

1. **ConvNeXt-Tiny**: Modern hierarchical ConvNet capturing fine-grained structural roof damage.
2. **ResNet-50 (Remote Sensing)**: Proven residual architecture with aerial domain representation.
3. **EfficientNet-B0**: High-recall, low-latency mobile backbone.
4. **RemoteCLIP**: Satellite vision-language foundation model generating dense 512-dim visual embeddings.
5. **VLM Expert Signal**: Auxiliary visual reasoning cues for structural anomalies.

---

## 🔬 5. Explainability & Disaster Intelligence

### Grad-CAM Visual Heatmaps
Highlights specific pixel regions driving the damage classification (e.g. missing shingles, blue tarps, standing floodwater, debris fields) for verification by human specialists.

### Epistemic Model Disagreement
When models disagree significantly (e.g., ConvNeXt predicts 0.94 damage while RemoteCLIP predicts 0.40), the system automatically flags the tile with `HIGH_DISAGREEMENT` and routes it to the **Human Verification Queue**.

### AI Triage Priority
Combines calibrated damage probability, model certainty, spatial cluster concentration, and disagreement penalty into an actionable operational triage rank:
- 🔴 **HIGH PRIORITY**: Severe damage in concentrated impact zones.
- 🟡 **MEDIUM PRIORITY**: Borderline predictions or high model disagreement requiring specialist review.
- 🟢 **LOW PRIORITY**: Confirmed intact structures.

---

## 🛡️ 6. Human-in-the-Loop Feedback Loop

```
CURRENT SATELLITE DATA ──► AI TRIAGE ──► HUMAN VERIFICATION ──► NEW VERIFIED LABELS ──► IMPROVED FUTURE MODELS
```
The decision dashboard includes a built-in verification queue saving verified assessments to an audit log (`outputs/reports/human_reviews.json`).

---

## 🚀 7. Quickstart & Usage

### 1. Verify Dataset & Splits
```bash
python3 scripts/prepare_data.py
```

### 2. Run Test Suite
```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 3. Train the CNN Ensemble Members
Each of ConvNeXt-Tiny, ResNet-50 (`resnet_rso`), and EfficientNet-B0 is fine-tuned from
ImageNet-pretrained weights independently (`--pretrained` is on by default). Checkpoint
filenames must match these registry names so `DamageAssessmentPipeline` can find them:
```bash
python3 scripts/train_model.py --model convnext      --epochs 8 --lr 5e-4 --num_workers 6
python3 scripts/train_model.py --model resnet_rso     --epochs 8 --lr 1e-3 --num_workers 6
python3 scripts/train_model.py --model efficientnet   --epochs 8 --lr 1e-3 --num_workers 6
```
> Use `--num_workers` matched to your CPU core count (see `sysctl -n hw.ncpu` on macOS) --
> with `num_workers=0` the PIL-based D4 augmentation pipeline is CPU-bound and epochs can take
> 10x longer.

### 4. RemoteCLIP (frozen backbone + sklearn head)
```bash
python3 scripts/download_remoteclip_weights.py   # ~600MB, resumable
python3 scripts/fit_remoteclip_head.py           # frozen embeddings -> LogisticRegression head
```
Only becomes an active ensemble member once BOTH steps succeed; otherwise the pipeline runs
on the remaining 4 members and says so explicitly (Screen 6).

### 5. Moondream2 (zero-shot VLM member)
Weights are ~3.7GB and downloaded lazily on first use -- disabled by default on slow
connections. Enable with:
```bash
export ENABLE_MOONDREAM=1
```

### 6. Fit the Ensemble Stacker
Fits both LogisticRegression and LightGBM on a validation-split sample, keeps whichever
generalizes better on a held-out slice, and saves the calibrated stacker for the live pipeline:
```bash
python3 scripts/fit_ensemble.py --n_samples 500
```

### 7. Precompute the Dashboard Corpus
Screens 1/2/4/5 read a precomputed batch (not live inference on every page load):
```bash
python3 scripts/run_batch_assessment.py --n_tiles 400
```

### 8. Evaluate on the Blind Test Split (touch once)
```bash
python3 scripts/evaluate.py --model convnext --checkpoint experiments/results/convnext_best.pt --split test
```

### 9. Run Single Image Inference (CLI)
```bash
python3 scripts/run_inference.py --image archive/train_another/damage/-95.061275_29.831535.jpeg --explain
```

### 10. Launch the Streamlit App
```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
streamlit run app.py
```
Six screens, Streamlit's native multipage convention (`app.py` + `pages/2_zone.py` ..
`pages/6_notes.py`), `st.session_state` carries `selected_zone_id` / `selected_tile_id`
between them:

| Screen | File | Purpose |
|---|---|---|
| 1 | `app.py` | Dashboard: metric cards, DBSCAN priority map, NOAA HURDAT2 track |
| 2 | `pages/2_zone.py` | Zone detail: aggregate stats, storm proximity, tile grid |
| 3 | `pages/3_tile.py` | Tile detail: live 5-model run, Grad-CAM, Moondream2 trace, confirm/flag/clear |
| 4 | `pages/4_review.py` | Human review queue (mid-confidence tiles only) |
| 5 | `pages/5_report.py` | Situation report, PDF/CSV export, low-bandwidth SMS digest |
| 6 | `pages/6_notes.py` | Ensemble member status, thresholds, full audit trail |
