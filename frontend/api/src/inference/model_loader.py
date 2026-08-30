"""
src/inference/model_loader.py - Shared ensemble member construction + checkpoint resolution.
Used by both DamageAssessmentPipeline (live inference) and scripts/fit_ensemble.py (offline
stacker fitting), so the two never disagree about which weights are actually loaded.
"""
from pathlib import Path
from typing import Dict, Any, Tuple
import logging
import torch
import torch.nn as nn

from src.config.config import AppConfig
from src.models.registry import create_model, is_model_registered
from src.training.checkpoints import load_checkpoint

logger = logging.getLogger(__name__)

# Registry keys that are fine-tuned via scripts/train_model.py and have a
# `{name}_best.pt` checkpoint under ModelConfig.checkpoint_dir when trained.
FINE_TUNED_MEMBERS = {"convnext", "resnet_rso", "efficientnet", "baseline_cnn"}


def load_ensemble_models(
    config: AppConfig, device: torch.device
) -> Tuple[Dict[str, nn.Module], Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """
    Instantiates every enabled ensemble member and resolves its usable state.

    Returns:
        models: {name: nn.Module} -- only members that are actually usable for inference
        status: {name: {"state": str, "detail": str, "val_metrics": dict}} for EVERY
                configured member (including ones excluded from `models`), so the UI can
                show an honest "4/5 active" style summary rather than silently dropping one.
        extras: side-channel objects that are useful even when not usable as a voting
                ensemble member -- currently just {"remoteclip_extractor": <model or None>},
                the RemoteCLIP backbone with domain weights loaded (used for the frozen-
                embedding uncertainty signal on Screen 3 even when no sklearn head is fitted).
    """
    enabled = config.ensemble.enabled_models
    checkpoint_dir = Path(config.model.checkpoint_dir)

    models: Dict[str, nn.Module] = {}
    status: Dict[str, Dict[str, Any]] = {}
    extras: Dict[str, Any] = {"remoteclip_extractor": None}

    for name, is_enabled in enabled.items():
        if not is_enabled:
            status[name] = {"state": "disabled", "detail": "Disabled in EnsembleConfig", "val_metrics": {}}
            continue

        if not is_model_registered(name):
            status[name] = {"state": "unavailable", "detail": f"'{name}' not in model registry", "val_metrics": {}}
            continue

        try:
            if name == "remoteclip":
                model = create_model(name, num_classes=config.data.num_classes)
                model.to(device)
                model.eval()
                if model.is_usable:
                    models[name] = model
                    status[name] = {"state": "frozen_head_fitted", "detail": "Domain-pretrained backbone + fitted sklearn head", "val_metrics": {}}
                elif model.has_domain_weights:
                    status[name] = {"state": "head_missing", "detail": "Domain weights loaded but no fitted sklearn head; run scripts/fit_remoteclip_head.py", "val_metrics": {}}
                else:
                    status[name] = {"state": "weights_missing", "detail": "RemoteCLIP domain checkpoint not downloaded; run scripts/download_remoteclip_weights.py", "val_metrics": {}}
                # Even without a fitted classification head, the frozen domain-pretrained
                # backbone is still useful as a feature extractor for the Screen 3 uncertainty
                # panel (embedding-distance-to-corpus-centroids signal) -- stash it regardless
                # of ensemble voting eligibility.
                if model.has_domain_weights:
                    extras["remoteclip_extractor"] = model
                continue

            if name == "vlm":
                model = create_model(name, num_classes=config.data.num_classes)
                if model.enabled:
                    models[name] = model
                    status[name] = {"state": "zero_shot", "detail": "Moondream2 zero-shot (lazy-loaded on first use)", "val_metrics": {}}
                else:
                    status[name] = {"state": "disabled_env", "detail": "Moondream2 download disabled in this environment (set ENABLE_MOONDREAM=1)", "val_metrics": {}}
                continue

            # Fine-tunable CNN members. pretrained=False here (deployment-local patch, not
            # upstream behavior): this deployment always overwrites the backbone with its own
            # bundled fine-tuned checkpoint immediately below, so downloading ImageNet
            # pretrained weights first would only add a discarded network dependency to every
            # cold start.
            pretrained = False
            model = create_model(name, num_classes=config.data.num_classes, pretrained=pretrained)
            model.to(device)
            model.eval()

            ckpt_path = checkpoint_dir / f"{name}_best.pt"
            # No local-existence gate here (deployment-local patch): this deployment's
            # load_checkpoint() can fetch a missing file from Vercel Blob directly into
            # memory, so we always attempt the load and let it raise if truly unavailable.
            if name in FINE_TUNED_MEMBERS:
                try:
                    meta = load_checkpoint(ckpt_path, model=model, device=device)
                    models[name] = model
                    status[name] = {"state": "fine_tuned", "detail": f"Loaded {ckpt_path.name}", "val_metrics": meta.get("val_metrics", {})}
                except Exception as e:
                    models[name] = model
                    status[name] = {"state": "pretrained_only", "detail": f"Checkpoint load failed ({e}); using ImageNet-pretrained weights only", "val_metrics": {}}
            elif name in FINE_TUNED_MEMBERS:
                models[name] = model
                status[name] = {"state": "pretrained_only", "detail": f"No checkpoint at {ckpt_path.name} yet; training in progress or not yet run", "val_metrics": {}}
            else:
                models[name] = model
                status[name] = {"state": "random_init", "detail": "No pretrained weights configured for this architecture", "val_metrics": {}}

        except Exception as e:
            logger.warning(f"Failed to initialize ensemble member '{name}': {e}")
            status[name] = {"state": "error", "detail": str(e), "val_metrics": {}}

    if not models:
        fallback = create_model("baseline_cnn", num_classes=config.data.num_classes).to(device)
        fallback.eval()
        models["baseline_cnn"] = fallback
        status["baseline_cnn"] = {"state": "fallback", "detail": "All configured members unavailable; using untrained baseline as a last resort", "val_metrics": {}}

    return models, status, extras
