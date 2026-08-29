"""
src/inference/pipeline.py - Unified Post-Disaster Satellite Damage Assessment Pipeline.
Orchestrates preprocessing, multi-model ensemble inference, disagreement estimation,
triage prioritization, geospatial storm context, and Grad-CAM explainability.
"""
from typing import Dict, List, Optional, Union, Tuple, Any
from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd
import torch

from src.config.config import AppConfig, get_default_config, get_device
from src.models.registry import create_model, is_model_registered
from src.ensemble.stacker import EnsembleStacker
from src.explainability.gradcam import GradCAM
from src.intelligence.priority import calculate_priority_score
from src.intelligence.spatial import extract_coordinates_from_filename
from src.intelligence.storm_context import get_storm_context
from src.data.transforms import get_val_transforms


class DamageAssessmentPipeline:
    """
    Unified decision-support inference pipeline for post-disaster satellite imagery.
    """
    def __init__(self, config: Optional[AppConfig] = None, device: Optional[torch.device] = None):
        self.config = config or get_default_config()
        self.device = device or get_device()
        self.models: Dict[str, Any] = {}
        self.transforms = get_val_transforms(image_size=self.config.data.target_image_size)

        self._initialize_models()
        self.stacker = EnsembleStacker(
            stacker_type=self.config.ensemble.stacker_type,
            weights=self.config.ensemble.model_weights,
            enable_calibration=True
        )

        # Grad-CAM explainer on primary model
        self.primary_model_name = "convnext" if "convnext" in self.models else list(self.models.keys())[0]
        self.explainer = GradCAM(self.models[self.primary_model_name])

    def _initialize_models(self):
        """Instantiates all enabled models in the ensemble configuration."""
        enabled = self.config.ensemble.enabled_models
        
        for name, is_enabled in enabled.items():
            if not is_enabled:
                continue
            try:
                if is_model_registered(name):
                    model = create_model(name, num_classes=self.config.data.num_classes)
                    model.to(self.device)
                    model.eval()
                    self.models[name] = model
                else:
                    # Fallback to baseline
                    model = create_model("baseline_cnn", num_classes=self.config.data.num_classes)
                    model.to(self.device)
                    model.eval()
                    self.models[name] = model
            except Exception as e:
                print(f"Notice: Gracefully initializing baseline fallback for model '{name}': {e}")
                model = create_model("baseline_cnn", num_classes=self.config.data.num_classes)
                model.to(self.device)
                model.eval()
                self.models[name] = model

        # Ensure at least one model exists
        if not self.models:
            self.models["baseline_cnn"] = create_model("baseline_cnn").to(self.device)

    def predict(
        self,
        image: Union[Image.Image, str, Path, np.ndarray],
        coordinates: Optional[Tuple[float, float]] = None,
        filename: Optional[str] = None,
        threshold: Optional[float] = None,
        include_gradcam: bool = True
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
        for name, model in self.models.items():
            try:
                with torch.no_grad():
                    if hasattr(model, 'get_damage_probability'):
                        prob = float(model.get_damage_probability(tensor)[0].item())
                    else:
                        logits = model(tensor)
                        probs = torch.softmax(logits, dim=-1)
                        prob = float(probs[0, 1].item())
                    model_predictions[name] = prob
            except Exception as e:
                # Neutral fallback if a specific model member fails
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

        # 8. Explainability: Grad-CAM
        explainability = None
        if include_gradcam:
            try:
                explain_res = self.explainer.explain(pil_image, transform=self.transforms)
                explainability = {
                    'heatmap': explain_res['heatmap'],
                    'overlay': explain_res['overlay'],
                    'target_class': 'damage'
                }
            except Exception as e:
                print(f"Notice: Grad-CAM skipped: {e}")

        # Construct final structured response
        return {
            'prediction': ensemble_result['prediction'],
            'damage_probability': damage_prob,
            'confidence': confidence,
            'model_predictions': ensemble_result['model_predictions'],
            'disagreement': disagreement,
            'priority': priority_result['priority'],
            'priority_score': priority_result['priority_score'],
            'requires_human_review': priority_result['requires_human_review'] or disagreement['requires_human_review'],
            'triage_reasons': priority_result['triage_reasons'],
            'coordinates': coordinates,
            'storm_context': storm_ctx,
            'explainability_available': explainability is not None,
            'explainability': explainability,
            'filename': filename
        }

    def predict_batch(
        self,
        df_or_images: Union[pd.DataFrame, List[Union[str, Path, Image.Image]]],
        threshold: Optional[float] = None
    ) -> pd.DataFrame:
        """
        Runs batch assessment across multiple satellite tiles.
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
                    include_gradcam=False
                )
                
                results.append({
                    'filename': fn,
                    'filepath': filepath,
                    'prediction': res['prediction'],
                    'damage_probability': res['damage_probability'],
                    'confidence': res['confidence'],
                    'priority': res['priority'],
                    'priority_score': res['priority_score'],
                    'requires_human_review': res['requires_human_review'],
                    'disagreement_level': res['disagreement']['agreement_level'],
                    'disagreement_std': res['disagreement']['disagreement_std'],
                    'longitude': coords[0] if coords else np.nan,
                    'latitude': coords[1] if coords else np.nan,
                    'distance_to_storm_km': res['storm_context'].get('distance_to_track_km', np.nan)
                })
        else:
            for item in df_or_images:
                res = self.predict(item, threshold=threshold, include_gradcam=False)
                results.append({
                    'filename': res.get('filename', 'unnamed'),
                    'prediction': res['prediction'],
                    'damage_probability': res['damage_probability'],
                    'confidence': res['confidence'],
                    'priority': res['priority'],
                    'priority_score': res['priority_score'],
                    'requires_human_review': res['requires_human_review'],
                    'disagreement_std': res['disagreement']['disagreement_std']
                })

        return pd.DataFrame(results)
