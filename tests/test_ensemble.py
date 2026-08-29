"""
tests/test_ensemble.py - Unit tests for Ensemble Stacking and Disagreement Metrics.
"""
import unittest
import numpy as np

from src.ensemble.features import compute_model_disagreement, create_feature_matrix
from src.ensemble.stacker import EnsembleStacker


class TestEnsemble(unittest.TestCase):
    def test_model_disagreement_consensus(self):
        # High agreement case
        model_probs = {
            'convnext': 0.92,
            'resnet_rso': 0.90,
            'efficientnet': 0.89,
            'remoteclip': 0.94
        }
        res = compute_model_disagreement(model_probs)
        self.assertEqual(res['agreement_level'], 'HIGH_AGREEMENT')
        self.assertFalse(res['requires_human_review'])

    def test_model_disagreement_divergence(self):
        # High disagreement case (e.g. one model says damage, another says safe)
        model_probs = {
            'convnext': 0.95,
            'resnet_rso': 0.88,
            'efficientnet': 0.20,
            'remoteclip': 0.15
        }
        res = compute_model_disagreement(model_probs)
        self.assertEqual(res['agreement_level'], 'HIGH_DISAGREEMENT')
        self.assertTrue(res['requires_human_review'])

    def test_ensemble_stacker_prediction(self):
        stacker = EnsembleStacker(stacker_type="weighted_average")
        model_probs = {
            'convnext': 0.85,
            'resnet_rso': 0.80,
            'efficientnet': 0.75,
            'remoteclip': 0.70
        }
        result = stacker.predict_single(model_probs, threshold=0.50)
        self.assertEqual(result['prediction'], 'damage')
        self.assertGreaterEqual(result['damage_probability'], 0.70)
        self.assertIn('disagreement', result)


if __name__ == '__main__':
    unittest.main()
