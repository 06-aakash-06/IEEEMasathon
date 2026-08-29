"""
scripts/run_batch_assessment.py - Precomputes a demo-scale batch of tile assessments for the
Streamlit dashboard (Screens 1/2/4/5), so the app loads instantly instead of re-running the
full ensemble (incl. Grad-CAM / Moondream2) over hundreds of tiles on every page view.

Samples from the VALIDATION split (never the blind test split -- that is reserved for the
one-time scripts/evaluate.py report). Screen 3 (tile detail) still runs the live pipeline
on-demand for whichever single tile a user clicks into.

Outputs:
    outputs/predictions/batch_assessment.csv  -- one row per scanned tile
    outputs/predictions/zones.csv             -- DBSCAN-clustered zone aggregates
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.config.config import get_default_config, get_device
from src.data.splits import load_clean_splits
from src.inference.pipeline import DamageAssessmentPipeline
from src.intelligence.zones import build_zones


def parse_args():
    parser = argparse.ArgumentParser(description="Precompute a demo batch of tile assessments.")
    parser.add_argument("--n_tiles", type=int, default=400, help="Number of validation tiles to scan")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="outputs/predictions")
    return parser.parse_args()


def main():
    args = parse_args()
    config = get_default_config()
    print(f"Device: {get_device()}")

    _, val_df, _ = load_clean_splits()
    n = min(args.n_tiles, len(val_df))
    sample_df = val_df.sample(n=n, random_state=args.seed).reset_index(drop=True)
    print(f"Scanning {len(sample_df)} validation tiles (demo dashboard corpus)...")

    pipeline = DamageAssessmentPipeline(config=config, log_predictions=True)
    print("Active ensemble members:", pipeline.get_active_members())

    result_df = pipeline.predict_batch(sample_df, include_gradcam=False)
    # carry through ground-truth label + coordinate_group for optional demo narrative use.
    # Merge on filepath, NOT filename: the same coordinate filename exists under both
    # damage/ and no_damage/ dirs, so a filename merge fans out into duplicate rows.
    result_df = result_df.merge(
        sample_df[['filepath', 'label', 'coordinate_group']], on='filepath', how='left'
    )
    result_df = result_df.drop_duplicates(subset=['filepath']).reset_index(drop=True)

    print("Building DBSCAN zones from flagged tiles...")
    tiles_with_zone, zones_df = build_zones(result_df)
    tiles_with_zone = tiles_with_zone.rename(columns={"cluster_id": "zone_id"})

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    batch_path = out_dir / "batch_assessment.csv"
    tiles_with_zone.to_csv(batch_path, index=False)
    print(f"Saved {len(tiles_with_zone)} tile assessments (with zone_id) to {batch_path}")

    zones_path = out_dir / "zones.csv"
    zones_df.to_csv(zones_path, index=False)
    print(f"Saved {len(zones_df)} zones to {zones_path}")
    result_df = tiles_with_zone

    print("\nSummary:")
    print(f"  Tiles scanned:  {len(result_df)}")
    print(f"  Flagged (damage): {(result_df['prediction'] == 'damage').sum()}")
    print(f"  Needs review:   {(result_df['escalation_bucket'] == 'needs_review').sum()}")
    print(f"  Zones formed:   {len(zones_df)}")


if __name__ == "__main__":
    main()
