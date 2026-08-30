"""
src/training/checkpoints.py - Model Checkpoint Management and Experiment Serialization.
"""
from pathlib import Path
from typing import Dict, Any, Optional, Union
import json
import torch
import torch.nn as nn

from src.config.config import PROJECT_ROOT


def save_checkpoint(
    model: nn.Module,
    filepath: Union[str, Path],
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: int = 0,
    val_metrics: Optional[Dict[str, float]] = None,
    config: Optional[Dict[str, Any]] = None
) -> Path:
    """
    Saves a model checkpoint along with experiment metadata.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    state = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'val_metrics': val_metrics or {},
        'config': config or {},
    }
    if optimizer is not None:
        state['optimizer_state_dict'] = optimizer.state_dict()

    torch.save(state, str(path))
    
    # Save a lightweight companion JSON summary
    json_path = path.with_suffix('.json')
    with open(json_path, 'w') as f:
        json.dump({
            'checkpoint_file': path.name,
            'epoch': epoch,
            'val_metrics': val_metrics or {},
            'config': {k: str(v) for k, v in (config or {}).items()}
        }, f, indent=2)

    return path


# Deployment-local patch: when set, a checkpoint missing on the local filesystem is fetched
# from this Vercel Blob base URL directly into memory (no disk write) instead of raising.
# Vercel Functions ship these checkpoints via Blob rather than bundled -- see
# frontend/api/assess.py -- because they're each over the CLI's 100MB per-file upload limit.
REMOTE_CHECKPOINT_BASE: Optional[str] = None


def load_checkpoint(
    filepath: Union[str, Path],
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: Optional[torch.device] = None
) -> Dict[str, Any]:
    """
    Loads model and optimizer states from a saved checkpoint file, or -- if it's not on disk
    and REMOTE_CHECKPOINT_BASE is set -- straight from Vercel Blob into memory.
    """
    path = Path(filepath)
    map_loc = device if device is not None else torch.device('cpu')

    if path.exists():
        state = torch.load(str(path), map_location=map_loc)
    elif REMOTE_CHECKPOINT_BASE:
        import io
        import urllib.request
        url = f"{REMOTE_CHECKPOINT_BASE}/{path.name}"
        with urllib.request.urlopen(url, timeout=120) as resp:
            data = resp.read()
        state = torch.load(io.BytesIO(data), map_location=map_loc)
        del data
    else:
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    if 'model_state_dict' in state:
        model.load_state_dict(state['model_state_dict'], strict=False)
    else:
        model.load_state_dict(state, strict=False)

    if optimizer is not None and 'optimizer_state_dict' in state:
        try:
            optimizer.load_state_dict(state['optimizer_state_dict'])
        except Exception as e:
            print(f"Warning: Could not restore optimizer state: {e}")

    return {
        'epoch': state.get('epoch', 0),
        'val_metrics': state.get('val_metrics', {}),
        'config': state.get('config', {})
    }
