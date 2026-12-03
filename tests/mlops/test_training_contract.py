import sys
import json
import unittest

from copy import deepcopy
from datetime import date
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "dags"))
sys.path.insert(
    0,
    str(ROOT / "functions/ml-train-model"),
)

from mlops.monthly_config import (
    MODEL_CONFIGURATIONS,
    resolve_training_window,
    expected_split_definition,
    validate_response_window,
)

from training_window import (
    validate_training_window,
    get_split_definition,
)

from metadata import (
    SPLIT_DEFINITION,
    build_dataset_fingerprint,
    build_dataset_record,
)

import main as ml


def monthly_window():
    return {
        "training_strategy": "monthly_expanding",
        "training_cutoff": "2026-11-01",
        "recent_training_end": "2026-10-28",
        "validation_start": "2026-11-01",
        "validation_end": "2026-11-16",
        "validation_label_cutoff": "2026-12-01",
    }


def make_config():
    return {
        "project_id": "ba882-team5-project",
        "feature_dataset": "boston311_janice_dev",
        "feature_table": "service_request_features",
        "feature_set": "v1",
        "feature_columns": ml.FEATURE_SETS["v1"].copy(),
        "training_scope": "combined",
        "model_type": "catboost",
        "positive_class_weight": 3.0,
        "classification_threshold": 0.45,
        "hyperparameters": {
            "iterations": 300,
            "depth": 6,
            "learning_rate": 0.05,
        },
        "experiment_id": "unit-test",
        **monthly_window(),
    }


def make_dataframe():
    rows = []

    for i in range(8):
        row = {
            "service_request_key": f"case-{i}",
            "overdue_label": i % 2,
            "dataset_split": (
                "train" if i < 4 else "validation"
            ),
        }

        for feature in ml.FEATURE_SETS["v1"]:
            row[feature] = f"value-{i % 3}"

        rows.append(row)

    return pd.DataFrame(rows)


class MonthlyConfigurationTests(unittest.TestCase):

    def test_four_model_configurations(self):
        self.assertEqual(
            {c["model_type"] for c in MODEL_CONFIGURATIONS},
            {
                "logistic_regression",
                "random_forest",
                "gradient_boosting",
                "catboost",
            },
        )

    def test_default_monthly_window(self):
        result = resolve_training_window(
            date(2026, 12, 2)
        )

        self.assertEqual(
            result["training_cutoff"], "2026-11-01"
        )
        self.assertEqual(
            result["recent_training_end"], "2026-11-01"
        )
        self.assertEqual(
            result["validation_end"], "2026-11-16"
        )
        self.assertEqual(
            result["validation_label_cutoff"], "2026-12-01"
        )

    def test_year_boundary(self):
        result = resolve_training_window(
            date(2027, 1, 2)
        )

        self.assertEqual(
            result["training_cutoff"], "2026-12-01"
        )
        self.assertEqual(
            result["validation_label_cutoff"], "2027-01-01"
        )

    def test_explicit_historical_window(self):
        self.assertEqual(
            resolve_training_window(
                date(2026, 12, 2),
                monthly_window(),
            ),
            monthly_window(),
        )

    def test_future_label_cutoff_rejected(self):
        config = monthly_window()
        config["validation_label_cutoff"] = "2027-01-01"

        with self.assertRaises(ValueError):
            resolve_training_window(
                date(2026, 12, 2),
                config,
            )

    def test_incomplete_window_rejected(self):
        config = monthly_window()
        del config["validation_end"]

        with self.assertRaises(ValueError):
            resolve_training_window(
                date(2026, 12, 2),
                config,
            )

    def test_fixed_strategy(self):
        self.assertEqual(
            resolve_training_window(
                date(2026, 12, 2),
                {"training_strategy": "fixed"},
            ),
            {"training_strategy": "fixed"},
        )


class TrainingWindowTests(unittest.TestCase):

    def test_airflow_training_function_parity(self):
        config = make_config()

        self.assertEqual(
            expected_split_definition(config),
            get_split_definition(
                config,
                SPLIT_DEFINITION,
            ),
        )

    def test_fixed_backward_compatibility(self):
        self.assertEqual(
            get_split_definition(
                {"training_strategy": "fixed"},
                SPLIT_DEFINITION,
            ),
            SPLIT_DEFINITION,
        )

    def test_overlapping_windows_rejected(self):
        config = make_config()
        config["recent_training_end"] = "2026-11-10"

        with self.assertRaises(ValueError):
            validate_training_window(config)

    def test_unsupported_feature_set(self):
        config = make_config()
        config["feature_set"] = "v2_a"

        with self.assertRaises(ValueError):
            validate_training_window(config)

    def test_response_window_validation(self):
        config = make_config()

        result = {
            "training_strategy": "monthly_expanding",
            "split_definition": expected_split_definition(
                config
            ),
        }

        self.assertTrue(
            validate_response_window(result, config)
        )

        result["split_definition"]["validation"][
            "opened_date_before"
        ] = "2026-11-20"

        with self.assertRaises(ValueError):
            validate_response_window(result, config)


class TrainingWindowSafetyTests(unittest.TestCase):

    def test_future_label_cutoff_rejected(self):
        config = make_config()
        config["validation_label_cutoff"] = "2027-01-01"

        with self.assertRaises(ValueError):
            validate_training_window(
                config,
                as_of_date=date(2026, 12, 2),
            )

    def test_label_cutoff_equal_to_reference_date(self):
        config = make_config()

        result = validate_training_window(
            config,
            as_of_date=date(2026, 12, 1),
        )

        self.assertEqual(
            result["validation_label_cutoff"],
            "2026-12-01",
        )

    def test_historical_window_accepted(self):
        config = make_config()

        result = validate_training_window(
            config,
            as_of_date=date(2026, 12, 2),
        )

        self.assertEqual(
            result["training_strategy"],
            "monthly_expanding",
        )

    def test_fixed_strategy_unchanged(self):
        result = validate_training_window(
            {"training_strategy": "fixed"},
            as_of_date=date(2026, 12, 2),
        )

        self.assertEqual(
            result["training_strategy"],
            "fixed",
        )


class DatasetFingerprintTests(unittest.TestCase):

    def setUp(self):
        self.config = make_config()
        self.data = make_dataframe()

    def fingerprint(self, data=None, config=None):
        return build_dataset_fingerprint(
            self.data if data is None else data,
            self.config if config is None else config,
        )

    def test_deterministic_fingerprint(self):
        self.assertEqual(
            self.fingerprint(),
            self.fingerprint(),
        )

    def test_row_order_independence(self):
        shuffled = self.data.sample(
            frac=1,
            random_state=42,
        )

        self.assertEqual(
            self.fingerprint(),
            self.fingerprint(data=shuffled),
        )

    def test_feature_change(self):
        changed = self.data.copy()
        changed.loc[0, "service_type"] = "different"

        self.assertNotEqual(
            self.fingerprint(),
            self.fingerprint(data=changed),
        )

    def test_label_change(self):
        changed = self.data.copy()
        changed.loc[0, "overdue_label"] = 1

        self.assertNotEqual(
            self.fingerprint(),
            self.fingerprint(data=changed),
        )

    def test_window_change(self):
        changed = deepcopy(self.config)
        changed["recent_training_end"] = "2026-10-29"

        self.assertNotEqual(
            self.fingerprint(),
            self.fingerprint(config=changed),
        )

    def test_duplicate_keys_rejected(self):
        changed = pd.concat(
            [self.data, self.data.iloc[[0]]],
            ignore_index=True,
        )

        with self.assertRaises(ValueError):
            self.fingerprint(data=changed)

    def test_dataset_record(self):
        result = build_dataset_record(
            self.data,
            self.config,
        )

        self.assertEqual(result["training_records"], 4)
        self.assertEqual(result["validation_records"], 4)
        self.assertEqual(result["training_overdue_rate"], 0.5)
        self.assertEqual(result["validation_overdue_rate"], 0.5)
        self.assertIsNone(result["test_records"])
        self.assertEqual(
            result["dataset_fingerprint"],
            self.fingerprint(),
        )

        self.assertEqual(
            result["split_definition"],
            expected_split_definition(self.config),
        )


class IdempotencyTests(unittest.TestCase):

    def setUp(self):
        self.config = make_config()

        self.dataset = build_dataset_record(
            make_dataframe(),
            self.config,
        )

        self.run = {
            "run_id": "test-run",
            "model_type": "catboost",
            "positive_class_weight": 3.0,
            "classification_threshold": 0.45,
            "hyperparameters": self.config["hyperparameters"],
            "experiment_id": "unit-test",
            "validation_metrics": {"f1": 0.40},
            "artifact_uri": "gs://test-bucket/model.joblib",
        }

    def test_identical_configuration(self):
        ml.validate_existing_run(
            self.run,
            self.dataset,
            self.config,
        )

    def test_changed_configuration_rejected(self):
        for field, value in [
            ("recent_training_end", "2026-10-29"),
            ("validation_end", "2026-11-17"),
            ("classification_threshold", 0.55),
            ("positive_class_weight", 4.0),
            ("experiment_id", "different"),
            ("model_type", "gradient_boosting"),
        ]:
            with self.subTest(field=field):
                changed = deepcopy(self.config)
                changed[field] = value

                with self.assertRaises(ValueError):
                    ml.validate_existing_run(
                        self.run,
                        self.dataset,
                        changed,
                    )

    def test_json_metadata(self):
        dataset = deepcopy(self.dataset)

        dataset["split_definition"] = json.dumps(
            dataset["split_definition"]
        )

        ml.validate_existing_run(
            self.run,
            dataset,
            self.config,
        )

    def test_training_response(self):
        result = ml.build_training_response(
            self.run,
            self.dataset,
            self.config,
            reused=True,
        )

        self.assertEqual(
            result["training_strategy"],
            "monthly_expanding",
        )
        self.assertTrue(result["metadata_registered"])
        self.assertTrue(result["reused_existing_run"])

        self.assertEqual(
            result["split_definition"],
            expected_split_definition(self.config),
        )


class EvaluationIntegrationTests(unittest.TestCase):

    def test_topk_preserves_classification_metrics(self):
        pipeline = Mock()

        pipeline.predict_proba.return_value = np.array([
            [0.1, 0.9],
            [0.2, 0.8],
            [0.3, 0.7],
            [0.9, 0.1],
        ])

        X = pd.DataFrame({"feature": [1, 2, 3, 4]})
        y = np.array([1, 0, 1, 0])

        original = ml.evaluate_model(
            pipeline, X, y, 0.45
        )

        integrated = ml.evaluate_model(
            pipeline,
            X,
            y,
            0.45,
            service_request_keys=["a", "b", "c", "d"],
        )

        for key, value in original.items():
            self.assertEqual(integrated[key], value)

        self.assertEqual(
            integrated["top_5_true_positives"], 1
        )

        self.assertEqual(
            integrated["topk_total_cases"], 4
        )

        json.dumps(integrated, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
