import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from generate_data import generate
from train import FEATURES, evaluate, oversample_training, select_threshold, split_data
from predict import score_transaction


class FakeModel:
    def predict_proba(self, frame):
        assert list(frame.columns) == FEATURES
        return np.array([[0.2, 0.8]])


class PipelineTests(unittest.TestCase):
    def test_seeded_generation(self):
        pd.testing.assert_frame_equal(generate(1000), generate(1000))
        self.assertEqual(generate(1000)["is_fraud"].sum(), 20)

    def test_disjoint_splits_before_oversampling(self):
        train, validation, test = split_data(generate(1000))
        self.assertEqual(tuple(map(len, (train, validation, test))), (600, 200, 200))
        self.assertFalse(set(train.index) & set(validation.index))
        self.assertFalse(set(train.index) & set(test.index))
        self.assertFalse(set(validation.index) & set(test.index))
        balanced = oversample_training(train)
        self.assertGreater(balanced["is_fraud"].sum(), train["is_fraud"].sum())
        self.assertTrue(set(balanced.index) <= set(train.index))
        self.assertEqual(test["is_fraud"].mean(), 0.02)

    def test_validation_threshold_and_test_metrics(self):
        y = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        threshold = select_threshold(y, scores)
        metric = evaluate(y, scores, threshold)
        self.assertEqual(metric["f1"], 1.0)
        self.assertEqual(metric["false_positive"], 0)
        self.assertEqual(metric["false_negative"], 0)

    def test_inference_validates_input_and_uses_selected_threshold(self):
        artifact = {"model": FakeModel(), "features": FEATURES,
                    "model_name": "fixture", "threshold": 0.9}
        valid = {"amount": 10, "hour": 3, "distance_from_home_km": 1,
                 "transactions_last_24h": 2, "is_online": 1}
        self.assertFalse(score_transaction(artifact, valid)["flag_for_review"])
        artifact["threshold"] = 0.8
        self.assertTrue(score_transaction(artifact, valid)["flag_for_review"])
        for invalid in ({}, dict(valid, hour=24), dict(valid, amount=float("nan")),
                        dict(valid, is_online=0.5), dict(valid, amount=-1)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                score_transaction(artifact, invalid)


if __name__ == "__main__":
    unittest.main()
