"""
src/inference/pipeline.py - Unified Post-Disaster Satellite Damage Assessment Pipeline.
Orchestrates preprocessing, multi-model ensemble inference, disagreement estimation,
triage prioritization, geospatial storm context, explainability, and audit logging.
"""
from typing import Dict, List, Optional, Union, Tuple, Any
from pathlib import Path
from PIL import Image
import logging
import numpy as np
import pandas as pd
import torch

from src.config.config import AppConfig, get_default_config, get_device
from src.inference.model_loader import load_ensemble_models
from src.ensemble.stacker import EnsembleStacker
from src.explainability.gradcam import GradCAM
from src.intelligence.priority import (
    calculate_priority_score, calculate_active_sensing_recommendation, calculate_reliability_score,
)
from src.intelligence.spatial import extract_coordinates_from_filename
from src.intelligence.storm_context import get_storm_context
from src.intelligence.audit import log_event, PREDICTION
from src.data.transforms import get_val_transforms
from src.models.remoteclip import compute_corpus_similarity
from src.explainability.reconstruction import ReconstructionExplainer

logger = logging.getLogger(__name__)

# Ensemble members with a GradCAM-compatible CNN target layer. Screen 3 shows Grad-CAM
# side-by-side for every one of these that's an active ensemble member (spec calls out
# ConvNeXt + ResNet50 specifically; efficientnet/baseline_cnn are shown too when active).
_GRADCAM_CAPABLE = ("convnext", "resnet_rso", "efficientnet", "baseline_cnn")

_REMOTECLIP_CENTROIDS_PATH = (
    Path(__file__).resolve().parent.parent.parent / "experiments" / "results" / "remoteclip" / "remoteclip_centroids.joblib"
)


class DamageAssessmentPipeline:
    """
    Unified decision-support inference pipeline for post-disaster satellite imagery.
    """
    def __init__(self, config: Optional[AppConfig] = None, device: Optional[torch.device] = None, log_predictions: bool = True):
        self.config = config or get_default_config()
        self.device = device or get_device()
        self.transforms = get_val_transforms(image_size=self.config.data.target_image_size)
        self.log_predictions = log_predictions

        self.models, self.model_status, extras = load_ensemble_models(self.config, self.device)
        self.model_version = self._build_model_version_tag()

        self.stacker = self._load_or_build_stacker()

        # Grad-CAM explainers -- one per active CNN-capable member (spec: ConvNeXt + ResNet50
        # side-by-side), not just a single "primary" model.
        self.explainers: Dict[str, GradCAM] = {}
        for candidate in _GRADCAM_CAPABLE:
            if candidate in self.models:
                try:
                    self.explainers[candidate] = GradCAM(self.models[candidate])
                except Exception as e:
                    logger.warning(f"Grad-CAM setup failed for '{candidate}': {e}")

        # Kept for any external code that still expects a single "primary" explainer.
        self.gradcam_model_name = "convnext" if "convnext" in self.explainers else (
            next(iter(self.explainers), None)
        )
        self.explainer = self.explainers.get(self.gradcam_model_name) if self.gradcam_model_name else None

        # RemoteCLIP frozen-embedding corpus-similarity signal (uncertainty panel). Available
        # whenever domain weights loaded, independent of whether a classification head is
        # fitted -- see src/inference/model_loader.py and scripts/fit_remoteclip_centroids.py.
        self.remoteclip_extractor = extras.get("remoteclip_extractor")
        self.remoteclip_centroids = None
        if self.remoteclip_extractor is not None and _REMOTECLIP_CENTROIDS_PATH.exists():
            try:
                import joblib
                self.remoteclip_centroids = joblib.load(str(_REMOTECLIP_CENTROIDS_PATH))
                logger.info(f"Loaded RemoteCLIP corpus-similarity centroids from {_REMOTECLIP_CENTROIDS_PATH}")
            except Exception as e:
                logger.warning(f"Failed to load RemoteCLIP centroids: {e}")

        # Counterfactual reconstruction explainer. Deliberately NOT an ensemble member: it
        # never contributes to the damage probability, only to the "what should have been
        # there" panel. Absent weights simply disable that panel.
        self.reconstruction_explainer = ReconstructionExplainer(
            device=self.device, image_size=self.config.data.target_image_size
        )
        if self.reconstruction_explainer.is_available:
            logger.info("Reconstruction-diff explainer loaded.")
        else:
            logger.info(f"Reconstruction-diff explainer unavailable ({self.reconstruction_explainer.status}).")

    def _build_model_version_tag(self) -> str:
        active = sorted(self.models.keys())
        return f"ensemble-v1[{','.join(active)}]"

    def _load_or_build_stacker(self) -> EnsembleStacker:
        artifact_path = Path(self.config.ensemble.stacker_artifact_path)
        if artifact_path.exists():
            try:
                import joblib
                stacker = joblib.load(str(artifact_path))
                logger.info(f"Loaded fitted ensemble stacker from {artifact_path}")
                return stacker
            except Exception as e:
                logger.warning(f"Failed to load stacker artifact ({e}); falling back to weighted average.")

        return EnsembleStacker(
            stacker_type="weighted_average",
            weights=self.config.ensemble.model_weights,
            enable_calibration=False  # uncalibrated: no fitted Platt scaler available yet
        )

    def get_active_members(self) -> List[str]:
        return sorted(self.models.keys())

    def predict(
        self,
        image: Union[Image.Image, str, Path, np.ndarray],
        coordinates: Optional[Tuple[float, float]] = None,
        filename: Optional[str] = None,
        tile_id: Optional[str] = None,
        zone_id: Optional[Any] = None,
        threshold: Optional[float] = None,
        include_gradcam: bool = True,
        include_reconstruction: bool = True
    ) -> Dict[str, Any]:
        """
        End-to-end inference on a single satellite image tile.
        """
        thresh = threshold if threshold is not None else self.config.inference.classification_threshold

        # 1. Load and format image
        if isinstance(image, (str, Path)):
            p = Path(image)
            filename = filename or p.name
            pil_image = Image.open(str(p)).convert('RGB')
        elif isinstance(image, np.ndarray):
            pil_image = Image.fromarray(image).convert('RGB')
        elif isinstance(image, Image.Image):
            pil_image = image.convert('RGB')
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")

        # 2. Extract coordinates if missing
        if coordinates is None and filename is not None:
            extracted_lon, extracted_lat = extract_coordinates_from_filename(filename)
            if extracted_lon is not None and extracted_lat is not None:
                coordinates = (extracted_lon, extracted_lat)

        # 3. Preprocess Tensor
        tensor = self.transforms(pil_image).unsqueeze(0).to(self.device)

        # 4. Multi-Model Inference
        model_predictions: Dict[str, float] = {}
        vlm_trace: Optional[Dict[str, Any]] = None
        for name, model in self.models.items():
            try:
                if name == "vlm" and hasattr(model, "assess_image"):
                    vlm_trace = model.assess_image(pil_image)
                    prob = float(vlm_trace["damage_score"])
                elif hasattr(model, 'get_damage_probability'):
                    with torch.no_grad():
                        prob = float(model.get_damage_probability(tensor)[0].item())
                else:
                    with torch.no_grad():
                        logits = model(tensor)
                        probs = torch.softmax(logits, dim=-1)
                        prob = float(probs[0, 1].item())
                model_predictions[name] = prob
            except Exception as e:
                logger.warning(f"Ensemble member '{name}' failed on this tile, using neutral fallback: {e}")
                model_predictions[name] = 0.5

        # 5. Ensemble Stacking & Calibrated Probability
        ensemble_result = self.stacker.predict_single(model_predictions, threshold=thresh)
        damage_prob = ensemble_result['damage_probability']
        confidence = ensemble_result['confidence']
        disagreement = ensemble_result['disagreement']

        # 6. Disaster Intelligence: AI Triage Priority
        priority_result = calculate_priority_score(
            damage_probability=damage_prob,
            confidence=confidence,
            disagreement_score=disagreement['disagreement_std']
        )

        # 7. Geospatial & Storm Track Context
        storm_ctx = get_storm_context(
            coordinates=coordinates,
            storm_name=self.config.intelligence.storm_name
        )

        # 8. Explainability: Grad-CAM (every active CNN member) + Moondream verbatim trace
        explainability_by_model: Dict[str, Any] = {}
        gradcam_stability = None
        if include_gradcam:
            for name, explainer in self.explainers.items():
                try:
                    explain_res = explainer.explain(pil_image, transform=self.transforms)
                    explainability_by_model[name] = {
                        'heatmap': explain_res['heatmap'],
                        'overlay': explain_res['overlay'],
                        'target_class': 'damage',
                        'source_model': name,
                    }
                except Exception as e:
                    logger.info(f"Grad-CAM skipped for '{name}': {e}")

            # Tier 1 uncertainty signal: explanation stability under small perturbations,
            # computed once against the primary (ConvNeXt-preferred) explainer only -- this is
            # a heavier on-demand check (several extra forward+backward passes), so it only
            # runs when Grad-CAM itself was requested (single-tile live assessment).
            if self.explainer is not None:
                try:
                    gradcam_stability = self.explainer.stability_score(pil_image, transform=self.transforms)
                except Exception as e:
                    logger.info(f"Grad-CAM stability check skipped: {e}")

        # Backward-compatible single "primary" explainability block (ConvNeXt-preferred).
        explainability = explainability_by_model.get(self.gradcam_model_name) if self.gradcam_model_name else None

        # 8b. Counterfactual reconstruction diff. Runs alongside Grad-CAM (not instead of
        # it) and answers a different question; its residual never feeds the classification.
        reconstruction = None
        if include_reconstruction and self.reconstruction_explainer.is_available:
            try:
                reconstruction = self.reconstruction_explainer.explain(pil_image)
            except Exception as e:
                logger.info(f"Reconstruction diff skipped: {e}")

        # 9. Uncertainty Panel signal: RemoteCLIP frozen-embedding corpus similarity. Cheap
        # (single forward pass, no gradients) so it's always computed when the extractor +
        # centroids are available, even during fast batch scans with include_gradcam=False.
        remoteclip_similarity = None
        if self.remoteclip_extractor is not None and self.remoteclip_centroids is not None:
            try:
                with torch.no_grad():
                    embedding = self.remoteclip_extractor.extract_features(tensor)[0]
                remoteclip_similarity = compute_corpus_similarity(embedding, self.remoteclip_centroids)
            except Exception as e:
                logger.info(f"RemoteCLIP similarity signal skipped: {e}")

        # 10. Active-sensing recommendation + two-tier reliability score: pure rule-based /
        # weighted combination of signals above -- never re-decides the damage classification.
        active_sensing = calculate_active_sensing_recommendation(
            remoteclip_similarity_level=remoteclip_similarity['similarity_level'] if remoteclip_similarity else None,
            ensemble_disagreement_level=disagreement['agreement_level'],
            gradcam_stability_level=gradcam_stability['agreement_level'] if gradcam_stability else None,
        )
        reliability = calculate_reliability_score(
            confidence=confidence,
            disagreement_std=disagreement['disagreement_std'],
            remoteclip_similarity_margin=remoteclip_similarity['margin_normalized'] if remoteclip_similarity else None,
            gradcam_stability=gradcam_stability['stability'] if gradcam_stability else None,
        )

        result = {
            'prediction': ensemble_result['prediction'],
            'damage_probability': damage_prob,
            'confidence': confidence,
            'model_predictions': ensemble_result['model_predictions'],
            'model_status': self.model_status,
            'disagreement': disagreement,
            'priority': priority_result['priority'],
            'priority_score': priority_result['priority_score'],
            'survivor_priority_score': priority_result['priority_score'],
            'escalation_bucket': priority_result['escalation_bucket'],
            'requires_human_review': priority_result['requires_human_review'] or disagreement['requires_human_review'],
            'triage_reasons': priority_result['triage_reasons'],
            'coordinates': coordinates,
            'storm_context': storm_ctx,
            'explainability_available': explainability is not None,
            'explainability': explainability,
            'explainability_by_model': explainability_by_model,
            'reconstruction': reconstruction,
            'gradcam_stability': gradcam_stability,
            'remoteclip_similarity': remoteclip_similarity,
            'active_sensing': active_sensing,
            'reliability': reliability,
            'vlm_explanation': vlm_trace,
            'filename': filename,
            'tile_id': tile_id or filename,
            'zone_id': zone_id,
            'threshold_used': thresh,
            'model_version': self.model_version,
        }

        if self.log_predictions:
            try:
                log_event(
                    event_type=PREDICTION,
                    filename=filename,
                    tile_id=result['tile_id'],
                    zone_id=zone_id,
                    damage_probability=damage_prob,
                    threshold=thresh,
                    model_version=self.model_version,
                    priority=priority_result['priority'],
                )
            except Exception as e:
                logger.warning(f"Audit log write failed: {e}")

        return result

    def predict_batch(
        self,
        df_or_images: Union[pd.DataFrame, List[Union[str, Path, Image.Image]]],
        threshold: Optional[float] = None,
        include_gradcam: bool = False,
        include_reconstruction: bool = False
    ) -> pd.DataFrame:
        """
        Runs batch assessment across multiple satellite tiles.

        Tiles whose coordinates are unknown are assessed normally; their longitude/latitude
        columns are NaN and downstream clustering leaves them unzoned.
        """
        results = []
        if isinstance(df_or_images, pd.DataFrame):
            for _, row in df_or_images.iterrows():
                filepath = row['filepath']
                lon = row.get('longitude', row.get('lon', None))
                lat = row.get('latitude', row.get('lat', None))
                coords = (lon, lat) if pd.notna(lon) and pd.notna(lat) else None
                fn = row.get('filename', Path(filepath).name)

                res = self.predict(
                    image=filepath,
                    coordinates=coords,
                    filename=fn,
                    threshold=threshold,
                    include_gradcam=include_gradcam,
                    include_reconstruction=include_reconstruction
                )
                recon = res.get('reconstruction')

                results.append({
                    'has_coordinates': res['coordinates'] is not None,
                    'reconstruction_mean_error': recon['mean_error'] if recon else np.nan,
                    'reconstruction_damage_area': recon['damage_area_fraction'] if recon else np.nan,
                    'filename': fn,
                    'filepath': filepath,
                    'prediction': res['prediction'],
                    'damage_probability': res['damage_probability'],
                    'confidence': res['confidence'],
                    'priority': res['priority'],
                    'priority_score': res['priority_score'],
                    'escalation_bucket': res['escalation_bucket'],
                    'requires_human_review': res['requires_human_review'],
                    'disagreement_level': res['disagreement']['agreement_level'],
                    'disagreement_std': res['disagreement']['disagreement_std'],
                    'survivor_priority_score': res['survivor_priority_score'],
                    'remoteclip_similarity_level': res['remoteclip_similarity']['similarity_level'] if res['remoteclip_similarity'] else np.nan,
                    'remoteclip_margin': res['remoteclip_similarity']['margin'] if res['remoteclip_similarity'] else np.nan,
                    'reliability_score': res['reliability']['reliability_score'],
                    'reliability_label': res['reliability']['reliability_label'],
                    'active_sensing_action': res['active_sensing']['recommended_action'],
                    'longitude': coords[0] if coords else np.nan,
                    'latitude': coords[1] if coords else np.nan,
                    'distance_to_storm_km': res['storm_context'].get('distance_to_track_km', np.nan),
                    **{f"model_{k}": v for k, v in res['model_predictions'].items()}
                })
        else:
            for item in df_or_images:
                res = self.predict(item, threshold=threshold, include_gradcam=include_gradcam)
                results.append({
                    'filename': res.get('filename', 'unnamed'),
                    'prediction': res['prediction'],
                    'damage_probability': res['damage_probability'],
                    'confidence': res['confidence'],
                    'priority': res['priority'],
                    'priority_score': res['priority_score'],
                    'escalation_bucket': res['escalation_bucket'],
                    'requires_human_review': res['requires_human_review'],
                    'disagreement_std': res['disagreement']['disagreement_std']
                })

        return pd.DataFrame(results)
