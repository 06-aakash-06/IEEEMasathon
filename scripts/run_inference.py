"""
scripts/run_inference.py - Command-Line Interface for Single Image or Batch Damage Assessment.
"""
import argparse
import sys
from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.pipeline import DamageAssessmentPipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Run Post-Disaster Damage Assessment inference on satellite images.")
    parser.add_argument("--image", type=str, required=True, help="Path to input satellite image file")
    parser.add_argument("--threshold", type=float, default=0.50, help="Classification threshold")
    parser.add_argument("--output_dir", type=str, default="outputs/predictions", help="Output directory for predictions")
    parser.add_argument("--explain", action="store_true", help="Generate and save Grad-CAM explainability heatmap")
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 70)
    print("🛰️ RUNNING POST-DISASTER SATELLITE DAMAGE ASSESSMENT")
    print("=" * 70)

    img_path = Path(args.image)
    if not img_path.exists():
        print(f"❌ Error: Image file not found at {img_path}")
        sys.exit(1)

    pipeline = DamageAssessmentPipeline()
    print(f"Assessing image: {img_path.name}")

    result = pipeline.predict(
        image=img_path,
        threshold=args.threshold,
        include_gradcam=args.explain
    )

    print("\n--- Assessment Results ---")
    print(f"Prediction:         {result['prediction'].upper()}")
    print(f"Damage Probability: {result['damage_probability'] * 100:.2f}%")
    print(f"Confidence:         {result['confidence'] * 100:.2f}%")
    print(f"AI Triage Priority: {result['priority']} (Score: {result['priority_score']:.2f})")
    print(f"Model Agreement:    {result['disagreement']['agreement_level']} (Std: {result['disagreement']['disagreement_std']:.3f})")
    print(f"Requires Review:    {result['requires_human_review']}")

    if result.get('storm_context') and result['storm_context'].get('has_coordinates'):
        s_ctx = result['storm_context']
        print(f"Storm Proximity:    {s_ctx['distance_to_track_km']:.1f} km from Harvey track ({s_ctx['contextual_wind_risk']})")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save explainability overlay if generated
    if args.explain and result.get('explainability'):
        overlay_path = out_dir / f"{img_path.stem}_gradcam_overlay.png"
        result['explainability']['overlay'].save(overlay_path)
        print(f"Grad-CAM overlay saved to: {overlay_path}")

    # Remove non-serializable objects for JSON dump
    serializable_res = {k: v for k, v in result.items() if k != 'explainability'}
    json_path = out_dir / f"{img_path.stem}_prediction.json"
    with open(json_path, 'w') as f:
        json.dump(serializable_res, f, indent=2)

    print(f"Prediction JSON saved to: {json_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
