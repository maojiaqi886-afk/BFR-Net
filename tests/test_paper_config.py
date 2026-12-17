"""Dependency-free checks for the settings that are explicit in the manuscript."""
import json
import unittest
from pathlib import Path
from bfrnet.schedule import far_weight

ROOT = Path(__file__).resolve().parents[1]


class PaperConfigurationTests(unittest.TestCase):
    def test_training_configuration(self):
        config = json.loads((ROOT / "configs/train.yaml").read_text(encoding="utf-8"))
        expected = dict(epochs=400, imgsz=640, batch=6, workers=8, patience=80,
                        dropout=0.15, lr0=0.01, lrf=0.05, warmup_epochs=5.0,
                        weight_decay=0.001, fr_weight=0.5, fr_l1_weight=1.0, fr_cosine_weight=0.3)
        for key, value in expected.items():
            with self.subTest(key=key):
                self.assertEqual(config[key], value)

    def test_schedule_boundaries_and_horizon(self):
        for epoch, expected in {0: .05, 10: .275, 20: .5, 199: .5,
                                200: .5, 300: .3, 399: .102, 400: .1}.items():
            self.assertAlmostEqual(far_weight(epoch), expected)
        self.assertAlmostEqual(far_weight(250, total_epochs=400), .4)
        self.assertGreaterEqual(min(far_weight(e) for e in range(400)), 0)


if __name__ == "__main__":
    unittest.main()
