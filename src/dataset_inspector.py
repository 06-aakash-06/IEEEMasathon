"""
dataset_inspector.py - Comprehensive Dataset Scanner and Metadata Extractor
"""
import os
import re
import hashlib
from typing import Dict, List, Any, Optional
from PIL import Image
import numpy as np
import pandas as pd


def scan_dataset(root_dir: str = 'archive') -> pd.DataFrame:
    """
    Recursively scans the hurricane dataset directory and extracts all metadata,
    file attributes, geographic coordinates, and file hashes.
    """
    records = []
    coord_pattern = re.compile(r'^(-?\d+\.\d+)_(-?\d+\.\d+)\.jpeg$', re.IGNORECASE)

    for root, dirs, files in os.walk(root_dir):
        for f in sorted(files):
            if f.startswith('.'):
                continue
            filepath = os.path.join(root, f)
            relpath = os.path.relpath(filepath, root_dir)
            parts = relpath.split(os.sep)
            split = parts[0] if len(parts) > 1 else 'root'
            cls = parts[1] if len(parts) > 2 else 'unknown'

            m = coord_pattern.match(f)
            lon = float(m.group(1)) if m else np.nan
            lat = float(m.group(2)) if m else np.nan

            file_size = os.path.getsize(filepath)
            with open(filepath, 'rb') as fp:
                data = fp.read()
                md5 = hashlib.md5(data).hexdigest()
                sha256 = hashlib.sha256(data).hexdigest()

            try:
                with Image.open(filepath) as img:
                    w, h = img.size
                    mode = img.mode
                    fmt = img.format
                    exif = img.getexif()
                    has_exif = bool(exif and len(exif) > 0)
            except Exception as e:
                w, h, mode, fmt, has_exif = 0, 0, 'corrupted', 'none', False

            records.append({
                'filepath': filepath,
                'relpath': relpath,
                'split': split,
                'class': cls,
                'filename': f,
                'lon': lon,
                'lat': lat,
                'width': w,
                'height': h,
                'mode': mode,
                'format': fmt,
                'file_size': file_size,
                'md5': md5,
                'sha256': sha256,
                'has_exif': has_exif
            })

    return pd.DataFrame(records)


def get_dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Computes high-level summary statistics of the dataset."""
    return {
        'total_images': len(df),
        'unique_sha256': df['sha256'].nunique(),
        'unique_coordinates': df['filename'].nunique(),
        'classes': df['class'].value_counts().to_dict(),
        'class_percentages': (df['class'].value_counts(normalize=True) * 100).to_dict(),
        'splits': df['split'].value_counts().to_dict(),
        'split_x_class': pd.crosstab(df['split'], df['class']).to_dict(),
        'dimensions': df[['width', 'height', 'mode', 'format']].drop_duplicates().to_dict(orient='records'),
        'corrupted_files': int((df['mode'] == 'corrupted').sum())
    }


if __name__ == '__main__':
    df = scan_dataset('archive')
    summary = get_dataset_summary(df)
    print("Dataset Summary:")
    print(summary)
