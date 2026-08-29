"""
tests/test_models.py - Unit tests for Model Registry, Instantiation, and Forward Passes.
"""
import unittest
import torch

from src.models.registry import create_model, list_models, is_model_registered


class TestModels(unittest.TestCase):
    def setUp(self):
        self.dummy_input = torch.randn(2, 3, 128, 128)

    def test_registered_models(self):
        models = list_models()
        self.assertIn("baseline_cnn", models)
        self.assertIn("convnext", models)
        self.assertIn("resnet50", models)
        self.assertIn("efficientnet", models)
        self.assertIn("remoteclip", models)
        self.assertIn("vlm", models)

    def test_baseline_cnn_forward(self):
        model = create_model("baseline_cnn", num_classes=2)
        model.eval()
        with torch.no_grad():
            out = model(self.dummy_input)
            probs = model.get_damage_probability(self.dummy_input)

        self.assertEqual(out.shape, (2, 2))
        self.assertEqual(probs.shape, (2,))
        self.assertTrue(torch.all(probs >= 0.0) and torch.all(probs <= 1.0))

    def test_all_models_instantiation(self):
        for name in ["baseline_cnn", "convnext", "resnet50", "efficientnet", "remoteclip"]:
            model = create_model(name, num_classes=2)
            model.eval()
            with torch.no_grad():
                out = model(self.dummy_input)
            self.assertEqual(out.shape[0], 2)


if __name__ == '__main__':
    unittest.main()
