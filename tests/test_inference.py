"""
tests/test_inference.py - Unit test for End-to-End DamageAssessmentPipeline.
"""
import unittest
from pathlib import Path
from PIL import Image
import pandas as pd

from src.config.config import PROJECT_ROOT
from src.inference.pipeline import DamageAssessmentPipeline


class TestInferencePipeline(unittest.TestCase):
    def setUp(self):
        self.pipeline = DamageAssessmentPipeline()
        self.clean_csv = PROJECT_ROOT / "data" / "clean_dataset.csv"

    def test_pipeline_prediction_on_real_image(self):
        if not self.clean_csv.exists():
            self.skipTest("clean_dataset.csv not found")

        df = pd.read_csv(self.clean_csv)
        row = df.iloc[0]
        img_path = PROJECT_ROOT / row['filepath']

        if not img_path.exists():
            # Fallback to dummy PIL Image if image file path differs
            img = Image.new('RGB', (128, 128), color=(100, 150, 200))
        else:
            img = Image.open(img_path)

        result = self.pipeline.predict(
            image=img,
            coordinates=(row['longitude'], row['latitude']),
            filename=row['filename'],
            include_gradcam=True
        )

        self.assertIn('prediction', result)
        self.assertIn(result['prediction'], ['damage', 'no_damage'])
        self.assertIn('damage_probability', result)
        self.assertTrue(0.0 <= result['damage_probability'] <= 1.0)
        self.assertIn('priority', result)
        self.assertIn(result['priority'], ['HIGH', 'MEDIUM', 'LOW'])
        self.assertIn('disagreement', result)
        self.assertIn('model_predictions', result)
        self.assertTrue(result['explainability_available'])


if __name__ == '__main__':
    unittest.main()
