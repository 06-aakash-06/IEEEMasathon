"""
src/intelligence/zone_report.py - Per-zone PDF situation report.

Single source of truth for zone PDF generation: `build_zone_pdf()` is called both by the
standalone "export this zone" action on the zone detail screen and by the bulk batch export,
so the two can never drift apart.

Everything degrades rather than fails. No tile imagery, no map, no LLM narrative, or no
coordinates at all each drop their section; the PDF is still produced.
"""
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import logging

import matplotlib
matplotlib.use("Agg")  # headless: this runs inside a web request, never a GUI session
import matplotlib.pyplot as plt
import pandas as pd
from fpdf import FPDF
from fpdf.enums import XPos, YPos
from PIL import Image

logger = logging.getLogger(__name__)

# Matches the app's design system: near-black text, single red accent for severity.
_ACCENT = "#c8102e"
_INK = (17, 17, 17)
_MUTED = (111, 111, 111)
_RULE = (229, 229, 229)


@dataclass
class ZoneTileArtifacts:
    """Imagery for one representative tile in the zone report."""
    filename: str
    original: Optional[Image.Image] = None
    gradcam: Optional[Image.Image] = None
    reconstruction_diff: Optional[Image.Image] = None
    damage_probability: Optional[float] = None
    escalation_bucket: Optional[str] = None


def _clean(text: Any) -> str:
    """fpdf's core fonts are latin-1; drop anything outside it rather than crashing."""
    return str(text).encode("latin-1", "ignore").decode("latin-1").strip()


def render_zone_map(
    tiles_df: pd.DataFrame,
    lon_col: str = "longitude",
    lat_col: str = "latitude",
    prob_col: str = "damage_probability",
) -> Optional[bytes]:
    """
    Scatter of the zone's tiles, colored by damage probability. Returns PNG bytes, or None
    when the zone has no geolocated tiles (arbitrary datasets without coordinates).
    """
    if lon_col not in tiles_df.columns or lat_col not in tiles_df.columns:
        return None
    pts = tiles_df.dropna(subset=[lon_col, lat_col])
    if pts.empty:
        return None

    fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=150)
    colors = pts[prob_col] if prob_col in pts.columns else None
    ax.scatter(
        pts[lon_col], pts[lat_col],
        c=colors, cmap="Reds", vmin=0, vmax=1,
        s=42, edgecolors="white", linewidths=0.6,
    )
    ax.set_xlabel("Longitude", fontsize=8, color="#6f6f6f")
    ax.set_ylabel("Latitude", fontsize=8, color="#6f6f6f")
    ax.tick_params(labelsize=7, colors="#6f6f6f")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#e5e5e5")
    ax.grid(True, linewidth=0.4, color="#e5e5e5")
    ax.set_axisbelow(True)
    fig.tight_layout()

    buf = BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


class _ZonePDF(FPDF):
    def __init__(self, zone_label: str):
        super().__init__()
        self.zone_label = zone_label
        self.set_auto_page_break(auto=True, margin=18)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", size=7)
        self.set_text_color(*_MUTED)
        self.cell(0, 8, _clean(f"{self.zone_label}  ·  page {self.page_no()}"), align="C")


def _eyebrow(pdf: FPDF, text: str) -> None:
    pdf.ln(3)
    pdf.set_font("Helvetica", size=7)
    pdf.set_text_color(*_MUTED)
    pdf.cell(0, 5, _clean(text.upper()), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_draw_color(*_RULE)
    pdf.set_line_width(0.2)
    y = pdf.get_y()
    pdf.line(pdf.l_margin, y, pdf.w - pdf.r_margin, y)
    pdf.ln(2)


def _stat_row(pdf: FPDF, stats: List[tuple], col_count: int = 4) -> None:
    """Label-over-value row, mirroring the dashboard's stat blocks."""
    usable = pdf.w - pdf.l_margin - pdf.r_margin
    col_w = usable / col_count
    for i in range(0, len(stats), col_count):
        chunk = stats[i:i + col_count]
        y0 = pdf.get_y()
        for j, (label, value, accent) in enumerate(chunk):
            x = pdf.l_margin + j * col_w
            pdf.set_xy(x, y0)
            pdf.set_font("Helvetica", size=7)
            pdf.set_text_color(*_MUTED)
            pdf.cell(col_w, 4, _clean(label), new_x=XPos.LEFT, new_y=YPos.NEXT)
            pdf.set_xy(x, y0 + 4)
            pdf.set_font("Helvetica", "B", 15)
            if accent:
                pdf.set_text_color(200, 16, 46)
            else:
                pdf.set_text_color(*_INK)
            pdf.cell(col_w, 8, _clean(value), new_x=XPos.LEFT, new_y=YPos.NEXT)
        pdf.set_y(y0 + 14)


def _image_strip(pdf: FPDF, images: List[tuple], width: float = 42.0) -> None:
    """Row of captioned images (PIL) laid out left to right."""
    images = [(cap, im) for cap, im in images if im is not None]
    if not images:
        return
    if pdf.get_y() + width + 12 > pdf.h - pdf.b_margin:
        pdf.add_page()
    y0 = pdf.get_y()
    for i, (caption, img) in enumerate(images):
        x = pdf.l_margin + i * (width + 4)
        try:
            pdf.image(img.convert("RGB"), x=x, y=y0, w=width, h=width)
        except Exception as e:
            logger.info(f"Skipping unrenderable PDF image '{caption}': {e}")
            continue
        pdf.set_xy(x, y0 + width + 0.5)
        pdf.set_font("Helvetica", size=6)
        pdf.set_text_color(*_MUTED)
        pdf.cell(width, 3.5, _clean(caption), align="C")
    pdf.set_y(y0 + width + 6)


def build_zone_pdf(
    zone: Dict[str, Any],
    tiles_df: Optional[pd.DataFrame] = None,
    tile_artifacts: Optional[List[ZoneTileArtifacts]] = None,
    narrative: Optional[str] = None,
    narrative_unavailable_reason: Optional[str] = None,
    incident_name: Optional[str] = None,
) -> bytes:
    """
    Renders one zone's report to PDF bytes.

    Args:
        zone: zone aggregate row (zone_id, tile_count, damage_count, escalation_* ...).
        tiles_df: that zone's tile rows, used for the map thumbnail and the tile table.
        tile_artifacts: representative tiles with original / Grad-CAM / reconstruction-diff.
        narrative: LLM-authored paragraph; omitted cleanly when None.
        narrative_unavailable_reason: shown in place of the narrative when generation failed.
        incident_name: optional dataset/incident label for the header.
    """
    zone_id = zone.get("zone_id", "?")
    zone_label = f"Zone {zone_id}"
    pdf = _ZonePDF(zone_label)
    pdf.add_page()

    # Header
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(*_INK)
    pdf.cell(0, 10, _clean(f"{zone_label} Damage Assessment"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", size=8)
    pdf.set_text_color(*_MUTED)
    subtitle = incident_name or "Post-disaster satellite damage triage"
    centroid = ""
    if zone.get("centroid_lat") is not None and zone.get("centroid_lon") is not None:
        try:
            centroid = f"  ·  centroid {float(zone['centroid_lat']):.4f}, {float(zone['centroid_lon']):.4f}"
        except (TypeError, ValueError):
            centroid = ""
    pdf.cell(0, 5, _clean(subtitle + centroid), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(2)

    # Stats
    def _num(key, default=0):
        try:
            return int(zone.get(key, default) or 0)
        except (TypeError, ValueError):
            return default

    def _pct(key):
        try:
            v = zone.get(key)
            return f"{float(v) * 100:.1f}%" if v is not None else "n/a"
        except (TypeError, ValueError):
            return "n/a"

    _eyebrow(pdf, "Zone summary")
    _stat_row(pdf, [
        ("Buildings flagged", f"{_num('damage_count'):,}", True),
        ("Tiles in zone", f"{_num('tile_count'):,}", False),
        ("Avg damage probability", _pct("avg_damage_probability"), False),
        ("Needs review", f"{_num('escalation_needs_review'):,}", False),
    ])
    _stat_row(pdf, [
        ("Auto-confirm", f"{_num('escalation_auto_confirm'):,}", False),
        ("Clear", f"{_num('escalation_clear'):,}", False),
        ("Avg confidence", _pct("avg_confidence"), False),
        ("Survivor priority", _pct("avg_survivor_priority"), False),
    ])

    # Narrative
    _eyebrow(pdf, "Assessment narrative")
    pdf.set_font("Helvetica", size=9)
    if narrative:
        pdf.set_text_color(*_INK)
        pdf.multi_cell(0, 5, _clean(narrative), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    else:
        pdf.set_text_color(*_MUTED)
        pdf.multi_cell(
            0, 5,
            _clean(narrative_unavailable_reason or "Narrative generation unavailable; statistics above are unaffected."),
            new_x=XPos.LMARGIN, new_y=YPos.NEXT,
        )

    # Map
    if tiles_df is not None and not tiles_df.empty:
        map_png = render_zone_map(tiles_df)
        if map_png:
            _eyebrow(pdf, "Tile distribution")
            if pdf.get_y() + 62 > pdf.h - pdf.b_margin:
                pdf.add_page()
            try:
                pdf.image(BytesIO(map_png), x=pdf.l_margin, w=110)
                pdf.ln(2)
            except Exception as e:
                logger.info(f"Zone map thumbnail skipped: {e}")

    # Representative tiles
    if tile_artifacts:
        _eyebrow(pdf, "Representative tiles")
        for art in tile_artifacts:
            if pdf.get_y() + 60 > pdf.h - pdf.b_margin:
                pdf.add_page()
            pdf.set_font("Helvetica", "B", 8)
            pdf.set_text_color(*_INK)
            prob = f"  ·  P(damage) {art.damage_probability * 100:.0f}%" if art.damage_probability is not None else ""
            bucket = f"  ·  {art.escalation_bucket.replace('_', ' ')}" if art.escalation_bucket else ""
            pdf.cell(0, 5, _clean(f"{art.filename}{prob}{bucket}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            _image_strip(pdf, [
                ("Original", art.original),
                ("Grad-CAM (decision)", art.gradcam),
                ("Reconstruction diff (counterfactual)", art.reconstruction_diff),
            ])

    # Tile table
    if tiles_df is not None and not tiles_df.empty:
        if pdf.get_y() + 40 > pdf.h - pdf.b_margin:
            pdf.add_page()
        _eyebrow(pdf, f"All tiles in zone ({len(tiles_df)})")
        cols = [("filename", 84), ("damage_probability", 26), ("confidence", 24), ("escalation_bucket", 36)]
        pdf.set_font("Helvetica", size=6.5)
        pdf.set_text_color(*_MUTED)
        for name, w in cols:
            pdf.cell(w, 5, _clean(name.replace("_", " ").title()), border="B")
        pdf.ln(5)
        pdf.set_text_color(*_INK)
        for _, row in tiles_df.iterrows():
            if pdf.get_y() > pdf.h - pdf.b_margin - 8:
                pdf.add_page()
            for name, w in cols:
                val = row.get(name, "")
                if name in ("damage_probability", "confidence"):
                    try:
                        val = f"{float(val) * 100:.1f}%"
                    except (TypeError, ValueError):
                        val = "n/a"
                elif name == "escalation_bucket":
                    val = str(val).replace("_", " ")
                elif name == "filename":
                    val = str(val)[:46]
                pdf.cell(w, 4.5, _clean(val))
            pdf.ln(4.5)

    return bytes(pdf.output())
