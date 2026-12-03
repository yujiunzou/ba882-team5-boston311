import sys
import unittest
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "dags"))

from mlops.promotion import evaluate_promotion_gate


class PromotionTests(unittest.TestCase):

    def setUp(self):
        self.run = {
            "independent_evaluation_status": "success",
            "independent_evaluator": "independent-test-service",
            "promotion_approved": True,
            "test_metrics": {
                "f1": 0.40,
                "roc_auc": 0.84,
                "average_precision": 0.35,
            },
        }

        self.thresholds = {
            "f1": "0.35",
            "roc_auc": "0.75",
            "average_precision": "0.30",
        }

    def allowed(self, run=None, thresholds=None):
        return evaluate_promotion_gate(
            self.run if run is None else run,
            self.thresholds if thresholds is None else thresholds,
        )["allowed"]

    def test_valid_independent_evaluation(self):
        self.assertTrue(self.allowed())

    def test_missing_evaluation(self):
        self.assertFalse(self.allowed(run={}))

    def test_missing_thresholds(self):
        self.assertFalse(self.allowed(thresholds={}))

    def test_explicit_approval_required(self):
        for value in [False, None, 1, "true"]:
            with self.subTest(value=value):
                changed = deepcopy(self.run)
                changed["promotion_approved"] = value

                self.assertFalse(self.allowed(run=changed))

    def test_independent_evaluator_required(self):
        for value in [
            None, "", " ", True,
            "ml-train-model",
            " ML-TRAIN-MODEL ",
        ]:
            with self.subTest(value=value):
                changed = deepcopy(self.run)
                changed["independent_evaluator"] = value

                self.assertFalse(self.allowed(run=changed))

    def test_pending_evaluation(self):
        self.run["independent_evaluation_status"] = "pending"
        self.assertFalse(self.allowed())

    def test_missing_metrics(self):
        self.run["test_metrics"] = None
        self.assertFalse(self.allowed())

    def test_below_threshold(self):
        for metric in self.thresholds:
            with self.subTest(metric=metric):
                changed = deepcopy(self.run)
                changed["test_metrics"][metric] = 0.01

                self.assertFalse(self.allowed(run=changed))

    def test_invalid_metrics(self):
        for metric in self.thresholds:
            for value in [
                None, True, False, "0.9",
                float("nan"), float("inf"),
                float("-inf"), -0.1, 1.1,
            ]:
                with self.subTest(metric=metric, value=value):
                    changed = deepcopy(self.run)
                    changed["test_metrics"][metric] = value

                    self.assertFalse(self.allowed(run=changed))

    def test_invalid_thresholds(self):
        for value in [
            None, True, False, "",
            "invalid", "nan", "inf",
            "-0.1", "1.1",
        ]:
            with self.subTest(value=value):
                changed = self.thresholds.copy()
                changed["f1"] = value

                self.assertFalse(
                    self.allowed(thresholds=changed)
                )


if __name__ == "__main__":
    unittest.main()
