"""
app/components/metrics.py - Reusable UI metric cards.
"""
from typing import Optional

def render_metric_card(title: str, value: str, delta: Optional[str] = None, border_color: Optional[str] = None):
    """Generates HTML for a modern styled metric card."""
    style_border = f"border-left: 4px solid {border_color};" if border_color else ""
    delta_html = f"<div style='font-size: 0.8rem; color: #4CAF50; margin-top: 4px;'>{delta}</div>" if delta else ""
    
    html = f"""
    <div class="metric-card" style="{style_border}">
        <div class="metric-title">{title}</div>
        <div class="metric-value">{value}</div>
        {delta_html}
    </div>
    """
    return html
