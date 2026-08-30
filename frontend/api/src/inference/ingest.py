"""
src/inference/ingest.py - Dataset-agnostic image ingestion for the assessment pipeline.

Accepts an arbitrary folder or zip of images from ANY source dataset. Nothing here assumes
a particular naming convention, class-directory layout, storm, or region:

  * Geolocation is opportunistic. A '{lon}_{lat}.ext' filename yields coordinates; anything
    else yields None and the tile runs in "location unknown" mode -- classification and
    explainability still run, only spatial clustering and map placement are skipped.
  * Class labels are never inferred from directory names. Ground truth is not required
    and not expected for arbitrary input.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union
import logging
import zipfile

import pandas as pd
from PIL import Image

from src.intelligence.spatial import extract_coordinates_from_filename

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Junk entries that zip archives from macOS / Windows routinely carry.
_SKIP_PREFIXES = ("__MACOSX/", "._")


@dataclass
class IngestedImage:
    """One image accepted for assessment, with optional geolocation."""
    path: Path
    filename: str
    longitude: Optional[float]
    latitude: Optional[float]

    @property
    def has_coordinates(self) -> bool:
        return self.longitude is not None and self.latitude is not None


def is_image_file(path: Union[str, Path]) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def _is_junk(name: str) -> bool:
    base = Path(name).name
    return name.startswith(_SKIP_PREFIXES[0]) or base.startswith("._") or base.startswith(".")


def extract_zip_images(zip_path: Union[str, Path], dest_dir: Union[str, Path]) -> List[Path]:
    """
    Extracts every image entry of a zip into dest_dir (flattened, de-collided).

    Directory structure inside the archive is not interpreted as labels or zones -- it is
    only used to disambiguate filenames that would otherwise collide.
    """
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir() or _is_junk(info.filename) or not is_image_file(info.filename):
                continue
            src_name = Path(info.filename)
            target = dest / src_name.name
            if target.exists():
                # Collision: qualify with the archive-internal parent directory.
                parent = src_name.parent.name or "root"
                target = dest / f"{parent}__{src_name.name}"
                n = 1
                while target.exists():
                    target = dest / f"{parent}__{n}__{src_name.name}"
                    n += 1
            try:
                with zf.open(info) as src, open(target, "wb") as out:
                    out.write(src.read())
                written.append(target)
            except Exception as e:
                logger.warning(f"Skipping unreadable zip entry '{info.filename}': {e}")

    return written


def collect_images(source: Union[str, Path], recursive: bool = True) -> List[Path]:
    """Lists image files under a folder (or returns [source] if it is itself an image)."""
    p = Path(source)
    if p.is_file():
        return [p] if is_image_file(p) else []
    pattern = "**/*" if recursive else "*"
    return sorted(f for f in p.glob(pattern) if f.is_file() and is_image_file(f) and not _is_junk(f.name))


def ingest_images(paths: Iterable[Union[str, Path]], verify: bool = True) -> List[IngestedImage]:
    """
    Turns arbitrary image paths into IngestedImage records, attaching coordinates only when
    the filename actually carries a valid pair. Unreadable files are skipped with a warning
    rather than aborting the batch.
    """
    out: List[IngestedImage] = []
    for raw in paths:
        path = Path(raw)
        if verify:
            try:
                with Image.open(path) as im:
                    im.verify()
            except Exception as e:
                logger.warning(f"Skipping unreadable image '{path}': {e}")
                continue
        lon, lat = extract_coordinates_from_filename(path.name)
        out.append(IngestedImage(path=path, filename=path.name, longitude=lon, latitude=lat))
    return out


def ingest_to_dataframe(images: List[IngestedImage]) -> pd.DataFrame:
    """
    Builds the DataFrame shape DamageAssessmentPipeline.predict_batch expects.
    Ungeolocated rows carry NaN longitude/latitude, which the clustering step tolerates.
    """
    if not images:
        return pd.DataFrame(columns=["filename", "filepath", "longitude", "latitude", "has_coordinates"])
    return pd.DataFrame([
        {
            "filename": img.filename,
            "filepath": str(img.path),
            "longitude": img.longitude if img.longitude is not None else float("nan"),
            "latitude": img.latitude if img.latitude is not None else float("nan"),
            "has_coordinates": img.has_coordinates,
        }
        for img in images
    ])


def ingest_source(source: Union[str, Path], workdir: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """
    One entry point for any input shape: a zip, a folder, or a single image file.
    Returns the assessment-ready DataFrame.
    """
    src = Path(source)
    if src.is_file() and src.suffix.lower() == ".zip":
        if workdir is None:
            raise ValueError("workdir is required when ingesting a zip archive")
        paths = extract_zip_images(src, workdir)
    else:
        paths = collect_images(src)
    return ingest_to_dataframe(ingest_images(paths))


def geographic_footprint(df: pd.DataFrame, lon_col: str = "longitude", lat_col: str = "latitude") -> Optional[str]:
    """
    Describes the assessed area as a plain bounding box, derived from the data itself.
    Returns None when nothing in the batch is geolocated.
    """
    if lon_col not in df.columns or lat_col not in df.columns:
        return None
    valid = df.dropna(subset=[lon_col, lat_col])
    if valid.empty:
        return None
    return (
        f"{valid[lat_col].min():.3f}–{valid[lat_col].max():.3f} lat, "
        f"{valid[lon_col].min():.3f}–{valid[lon_col].max():.3f} lon "
        f"({len(valid):,} geolocated tiles)"
    )
