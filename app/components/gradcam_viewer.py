"""
app/components/gradcam_viewer.py - Side-by-side Grad-CAM visualizer.
"""
from typing import Optional, Dict, Any
from PIL import Image

def format_gradcam_display(explainability_dict: Dict[str, Any]):
    """Formats explainability outputs for Streamlit display."""
    if not explainability_dict:
        return None, None
    heatmap = explainability_dict.get('heatmap')
    overlay = explainability_dict.get('overlay')
    return heatmap, overlay
