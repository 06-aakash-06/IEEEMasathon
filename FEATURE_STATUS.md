# Strata capability status

This page describes the code and artifacts in the public repository. The saved demo is a precomputed validation subset. Hosted configuration describes the checked-in deployment target. Current public endpoint availability is unverified.

| Capability | Implementation and evidence |
| --- | --- |
| Three CNNs | Saved best-epoch validation summaries for ConvNeXt-Tiny, ResNet-50 and EfficientNet-B0. The demo export contains scores from all three. Weights are external. |
| Ensemble and calibration | Demo uses an uncalibrated weighted average. Logistic regression, LightGBM, Platt scaling and temperature-scaling utilities exist. No fitted stacker or calibration evaluation is published. |
| Reconstruction | Autoencoder, undamaged-only training procedure, SSIM residual overlay and optional tile API/UI paths are implemented. Trained weights, run logs and detection or localization metrics are unavailable in GitHub. |
| RemoteCLIP | Frozen-embedding similarity is implemented and class centroids are tracked. No voting head is published. The saved local demo export includes similarity values. Hosted inference disables RemoteCLIP. |
| VLM | Optional zero-shot Moondream2 path. Disabled in the saved demo and hosted configuration. |
| Uncertainty | Probability disagreement and optional similarity and Grad-CAM stability are heuristic signals. Hosted single-tile inference can use disagreement and Grad-CAM stability. The batch path skips Grad-CAM and reconstruction. |
| Active sensing and review | Rules generate advisory recommendations and reasons. Review and correction controls exist. The Next.js audit trail is browser-local. Actual reacquisition and field outcomes are unverified. |
| Map and reporting | Next.js serves precomputed Harvey zones, tiles, storm track and report data. Separate upload endpoints are implemented for tile and small-batch assessment. |
| Geographic independence | Recorded hash and coordinate groups are disjoint across the 20,992-row dataset. Near-duplicate and buffered geographic holdouts remain open. |
| Blind test | Test partition and evaluator exist. No test metrics are tracked. |

See the [deployment entry point](frontend/api/assess.py), [validation summaries](experiments/results/), [demo model snapshot](frontend/src/data/model-status.json), and [historical feature report](docs/history/disasterlens-feature-status.md).
