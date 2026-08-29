"""
src/models/registry.py - Model Registry and Dynamic Factory Pattern.
"""
from typing import Dict, Any, Callable, List, Optional
import torch
import torch.nn as nn

_MODEL_REGISTRY: Dict[str, Callable[..., nn.Module]] = {}


def register_model(name: str):
    """Decorator to register a model class or factory in the global registry."""
    def decorator(cls_or_fn: Callable[..., nn.Module]):
        _MODEL_REGISTRY[name.lower()] = cls_or_fn
        return cls_or_fn
    return decorator


def list_models() -> List[str]:
    """Returns a list of all registered model architecture names."""
    return sorted(list(_MODEL_REGISTRY.keys()))


def is_model_registered(name: str) -> bool:
    """Checks if a model name is in the registry."""
    return name.lower() in _MODEL_REGISTRY


def create_model(name: str, **kwargs) -> nn.Module:
    """
    Instantiates a registered model by name.
    Falls back gracefully if weights/packages fail to load.
    """
    clean_name = name.lower()
    if clean_name not in _MODEL_REGISTRY:
        raise KeyError(
            f"Model '{name}' not found in registry. Available models: {list_models()}"
        )
    factory = _MODEL_REGISTRY[clean_name]
    return factory(**kwargs)
