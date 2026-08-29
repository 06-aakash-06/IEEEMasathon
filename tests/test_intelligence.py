"""
tests/test_intelligence.py - Unit tests for Priority Scoring, Spatial Clustering, Storm Track & Reporting.
"""
import unittest
import pandas as pd

from src.intelligence.priority import calculate_priority_score
from src.intelligence.spatial import find_spatial_clusters, extract_coordinates_from_filename
from src.intelligence.storm_context import get_storm_context
from src.intelligence.situation_report import generate_situation_report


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


if __name__ == '__main__':
    unittest.main()
