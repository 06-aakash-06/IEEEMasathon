"""
config.py - Centralized configuration system for Post-Disaster Satellite Damage Assessment.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import torch

# Base project root (dynamically resolved)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def get_device(preferred: Optional[str] = None) -> torch.device:
    """
    Automatically detects and returns the most performant available PyTorch device.
    Supports Apple Silicon (MPS), NVIDIA CUDA, and CPU fallback.
    """
    if preferred is not None:
        return torch.device(preferred)
        
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        # Allow fallback to CPU for unsupported MPS ops
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class DataConfig:
    """Dataset paths and split settings."""
    project_root: Path = PROJECT_ROOT
    raw_dir: Path = PROJECT_ROOT / "archive"
    data_dir: Path = PROJECT_ROOT / "data"
    clean_csv: Path = PROJECT_ROOT / "data" / "clean_dataset.csv"
    split_summary_csv: Path = PROJECT_ROOT / "data" / "split_summary.csv"
    leakage_audit_md: Path = PROJECT_ROOT / "data" / "leakage_audit.md"
    
    # Preprocessing & Partitioning
    random_seed: int = 42
    target_image_size: int = 128
    transfer_image_size: int = 224
    num_classes: int = 2
    class_names: Tuple[str, str] = ("no_damage", "damage")
    positive_class: str = "damage"
    positive_class_idx: int = 1
    
    # Dataset statistics (from training partition)
    train_mean: Tuple[float, float, float] = (0.352, 0.384, 0.286)
    train_std: Tuple[float, float, float] = (0.115, 0.100, 0.101)
    imagenet_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass
class ModelConfig:
    """Model architecture and weight parameters."""
    architecture: str = "convnext_tiny"
    pretrained: bool = True
    num_classes: int = 2
    in_channels: int = 3
    dropout_rate: float = 0.2
    freeze_backbone: bool = False
    image_size: int = 128
    
    # Checkpoints
    checkpoint_dir: Path = PROJECT_ROOT / "experiments" / "results"
    weights_path: Optional[Path] = None


@dataclass
class TrainingConfig:
    """Training hyperparameters and optimization settings."""
    batch_size: int = 32
    num_workers: int = 2
    learning_rate: float = 1e-3
    min_lr: float = 1e-6
    weight_decay: float = 1e-4
    epochs: int = 10
    early_stopping_patience: int = 4
    scheduler_type: str = "cosine"  # 'cosine', 'plateau', 'step'
    loss_fn: str = "weighted_bce"   # 'weighted_bce', 'focal', 'ce'
    focal_gamma: float = 2.0
    label_smoothing: float = 0.05
    mixed_precision: bool = False
    device: str = field(default_factory=lambda: str(get_device()))


@dataclass
class EnsembleConfig:
    """Ensemble components and stacking configurations."""
    enabled_models: Dict[str, bool] = field(default_factory=lambda: {
        "convnext": True,
        "resnet_rso": True,
        "efficientnet": True,
        "remoteclip": True,
        "vlm": True,
        "baseline_cnn": False
    })
    
    stacker_type: str = "weighted_average"  # 'average', 'weighted_average', 'logistic_regression', 'lightgbm'
    model_weights: Dict[str, float] = field(default_factory=lambda: {
        "convnext": 0.35,
        "resnet_rso": 0.25,
        "efficientnet": 0.25,
        "remoteclip": 0.15,
        "baseline_cnn": 0.0,
        "vlm": 0.0
    })
    
    # Calibration
    calibration_method: str = "platt"  # 'temperature', 'platt', 'none'
    temperature: float = 1.0

    # Fitted stacker artifact (see scripts/fit_ensemble.py); falls back to weighted_average if absent
    stacker_artifact_path: Path = PROJECT_ROOT / "experiments" / "results" / "ensemble_stacker.joblib"


@dataclass
class InferenceConfig:
    """Inference and deployment parameters."""
    classification_threshold: float = 0.50
    tuned_threshold: float = 0.45  # Optimized on validation set for high Damage Recall
    enable_tta: bool = False       # Test-time augmentation (e.g. 4-rotations)
    gradcam_target_layer: Optional[str] = None
    batch_size: int = 16


@dataclass
class IntelligenceConfig:
    """Disaster intelligence and triage scoring parameters."""
    # Weights for triage priority score: P(Damage), confidence, disagreement penalty, spatial density
    damage_prob_weight: float = 0.50
    confidence_weight: float = 0.20
    disagreement_weight: float = 0.15
    spatial_density_weight: float = 0.15
    
    # Priority thresholds
    high_priority_threshold: float = 0.70
    medium_priority_threshold: float = 0.40
    
    # Spatial clustering
    spatial_cluster_eps_deg: float = 0.02  # ~2.2 km radius
    min_samples_cluster: int = 3
    
    # Storm track context
    storm_name: str = "Harvey"
    storm_year: int = 2017


@dataclass
class AppConfig:
    """Main global container configuration."""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    intelligence: IntelligenceConfig = field(default_factory=IntelligenceConfig)
    
    output_dir: Path = PROJECT_ROOT / "outputs"
    experiments_dir: Path = PROJECT_ROOT / "experiments"


def get_default_config() -> AppConfig:
    """Returns a default populated AppConfig instance."""
    return AppConfig()
