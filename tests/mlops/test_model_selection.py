import sys
import unittest
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "dags"))

from mlops.model_selection import (
    select_best_model,
    SELECTION_METRICS,
    SELECTION_POLICY_VERSION,
)


def make_result(run_id, model_type, f1, ap, auc):
    return {
        "status": "success",
        "metadata_registered": True,
        "run_id": run_id,
        "dataset_id": "test-dataset",
        "dataset_fingerprint": "test-fingerprint",
        "model_type": model_type,
        "artifact_uri": f"gs://test-bucket/models/{run_id}/model.joblib",
        "feature_set": "v1",
        "training_scope": "combined",
        "training_records": 1000,
        "validation_records": 100,
        "metrics": {
            "f1": f1,
            "average_precision": ap,
            "roc_auc": auc,
        },
    }


class ModelSelectionTests(unittest.TestCase):

    def setUp(self):
        self.results = [
            make_result("gb", "gradient_boosting", 0.40, 0.30, 0.70),
            make_result("cb", "catboost", 0.35, 0.40, 0.80),
        ]

    def test_policy_version(self):
        self.assertEqual(SELECTION_POLICY_VERSION, "v2")
        self.assertEqual(
            SELECTION_METRICS,
            ("average_precision", "roc_auc", "f1"),
        )

    def test_average_precision_priority(self):
        result = select_best_model(self.results)
        self.assertEqual(result["selected_run_id"], "cb")

    def test_model_agnostic_selection(self):
        self.results[0]["metrics"]["average_precision"] = 0.50
        result = select_best_model(self.results)
        self.assertEqual(result["selected_run_id"], "gb")

    def test_auc_tie_breaker(self):
        self.results[0]["metrics"]["average_precision"] = 0.40
        result = select_best_model(self.results)
        self.assertEqual(result["selected_run_id"], "cb")

    def test_f1_tie_breaker(self):
        self.results[0]["metrics"]["average_precision"] = 0.40
        self.results[0]["metrics"]["roc_auc"] = 0.80
        result = select_best_model(self.results)
        self.assertEqual(result["selected_run_id"], "gb")

    def test_deterministic_selection(self):
        self.results[0]["metrics"] = deepcopy(
            self.results[1]["metrics"]
        )
        self.assertEqual(
            select_best_model(self.results)["selected_run_id"],
            "cb",
        )
        self.assertEqual(
            select_best_model(
                list(reversed(self.results))
            )["selected_run_id"],
            "cb",
        )

    def test_dataset_consistency(self):
        for field, value in [
            ("dataset_id", "different"),
            ("dataset_fingerprint", "different"),
            ("feature_set", "v2_a"),
            ("training_scope", "new_only"),
            ("training_records", 10),
            ("validation_records", 10),
        ]:
            with self.subTest(field=field):
                changed = deepcopy(self.results)
                changed[0][field] = value

                with self.assertRaises(ValueError):
                    select_best_model(changed)

    def test_invalid_metrics(self):
        for metric in SELECTION_METRICS:
            for value in [
                None, True, "0.5",
                float("nan"), float("inf"),
                -0.1, 1.1,
            ]:
                with self.subTest(metric=metric, value=value):
                    changed = deepcopy(self.results)
                    changed[0]["metrics"][metric] = value

                    with self.assertRaises(ValueError):
                        select_best_model(changed)

    def test_failed_run_rejected(self):
        self.results[0]["status"] = "failed"

        with self.assertRaises(ValueError):
            select_best_model(self.results)

    def test_missing_metadata_rejected(self):
        self.results[0]["metadata_registered"] = False

        with self.assertRaises(ValueError):
            select_best_model(self.results)

    def test_duplicate_run_rejected(self):
        self.results[1]["run_id"] = self.results[0]["run_id"]

        with self.assertRaises(ValueError):
            select_best_model(self.results)

    def test_empty_results_rejected(self):
        with self.assertRaises(ValueError):
            select_best_model([])


if __name__ == "__main__":
    unittest.main()
