"""
tests/test_intelligence.py - Unit tests for Priority Scoring, Spatial Clustering, Storm Track & Reporting.
"""
import unittest
import numpy as np
import pandas as pd

from src.intelligence.priority import (
    calculate_priority_score, calculate_active_sensing_recommendation, calculate_reliability_score,
)
from src.intelligence.spatial import find_spatial_clusters, extract_coordinates_from_filename
from src.intelligence.storm_context import get_storm_context
from src.intelligence.situation_report import generate_situation_report
from src.intelligence.model_audit import _border_energy_excess, _UNIFORM_BASELINE_FRACTION


class TestIntelligence(unittest.TestCase):
    def test_priority_scoring_high(self):
        res = calculate_priority_score(damage_probability=0.92, confidence=0.90)
        self.assertEqual(res['priority'], 'HIGH')
        self.assertGreater(res['priority_score'], 0.60)

    def test_priority_scoring_low(self):
        res = calculate_priority_score(damage_probability=0.10, confidence=0.90)
        self.assertEqual(res['priority'], 'LOW')

    def test_coordinate_extraction(self):
        lon, lat = extract_coordinates_from_filename("-95.061275_29.831535.jpeg")
        self.assertAlmostEqual(lon, -95.061275, places=5)
        self.assertAlmostEqual(lat, 29.831535, places=5)

    def test_storm_context(self):
        # Texas coast coordinate
        ctx = get_storm_context((-95.06, 29.83), storm_name="Harvey")
        self.assertTrue(ctx['has_coordinates'])
        self.assertIsNotNone(ctx['distance_to_track_km'])
        self.assertGreater(ctx['distance_to_track_km'], 0.0)

    def test_situation_report_generation(self):
        data = {
            'total_images_assessed': 1000,
            'predicted_damage_count': 650,
            'predicted_safe_count': 350,
            'high_priority_count': 400,
            'medium_priority_count': 250,
            'low_priority_count': 350,
            'num_spatial_clusters': 5,
            'clustered_damage_tiles': 520,
            'storm_name': 'Harvey'
        }
        report = generate_situation_report(data)
        self.assertIn("Hurricane Harvey", report)
        self.assertIn("650 (65.0%)", report)

    def test_active_sensing_dispatches_drone_on_multiple_uncertainty_signals(self):
        res = calculate_active_sensing_recommendation(
            remoteclip_similarity_level="LOW",
            ensemble_disagreement_level="HIGH_DISAGREEMENT",
            gradcam_stability_level="UNSTABLE",
        )
        self.assertEqual(res['recommended_action'], "DISPATCH_DRONE")
        self.assertEqual(res['urgency'], "HIGH")
        self.assertEqual(len(res['reasons']), 3)

    def test_active_sensing_none_when_all_signals_nominal(self):
        res = calculate_active_sensing_recommendation(
            remoteclip_similarity_level="HIGH",
            ensemble_disagreement_level="HIGH_AGREEMENT",
            gradcam_stability_level="STABLE",
        )
        self.assertEqual(res['recommended_action'], "NONE")
        self.assertEqual(res['urgency'], "LOW")

    def test_active_sensing_single_signal_requests_higher_res(self):
        res = calculate_active_sensing_recommendation(
            remoteclip_similarity_level="HIGH",
            ensemble_disagreement_level="MODERATE_DISAGREEMENT",
            gradcam_stability_level="STABLE",
        )
        self.assertEqual(res['recommended_action'], "REQUEST_HIGHER_RES_PASS")

    def test_reliability_score_tier0_only(self):
        res = calculate_reliability_score(confidence=0.95, disagreement_std=0.02, remoteclip_similarity_margin=0.9)
        self.assertEqual(res['reliability_label'], "HIGH")
        self.assertIsNone(res['tier1_score'])

    def test_reliability_score_with_tier1(self):
        res = calculate_reliability_score(
            confidence=0.95, disagreement_std=0.02, remoteclip_similarity_margin=0.9, gradcam_stability=0.9
        )
        self.assertIsNotNone(res['tier1_score'])
        self.assertEqual(res['reliability_label'], "HIGH")

    def test_reliability_score_low_confidence_high_disagreement(self):
        res = calculate_reliability_score(confidence=0.5, disagreement_std=0.35, remoteclip_similarity_margin=0.0)
        self.assertEqual(res['reliability_label'], "LOW")

    def test_border_energy_excess_zero_on_uniform_heatmap(self):
        """A perfectly uniform heatmap carries no real spatial signal -- it must score ~0
        excess (not the raw ~0.64 border-area fraction), or the audit would flag every model."""
        uniform = np.ones((128, 128), dtype=np.float32)  # matches real Grad-CAM resolution
        excess = _border_energy_excess(uniform)
        # Residual is pure integer-pixel ring-width rounding noise, not a logic error.
        self.assertAlmostEqual(excess, 0.0, places=1)

    def test_border_energy_excess_positive_when_truly_border_concentrated(self):
        heatmap = np.zeros((32, 32), dtype=np.float32)
        heatmap[0:3, :] = 1.0  # energy only in the top border strip
        excess = _border_energy_excess(heatmap)
        self.assertGreater(excess, 0.0)

    def test_border_energy_excess_negative_when_centered(self):
        heatmap = np.zeros((32, 32), dtype=np.float32)
        heatmap[14:18, 14:18] = 1.0  # energy only in the dead center
        excess = _border_energy_excess(heatmap)
        self.assertLess(excess, 0.0)
        self.assertAlmostEqual(excess, 0.0 - _UNIFORM_BASELINE_FRACTION, places=2)


if __name__ == '__main__':
    unittest.main()
