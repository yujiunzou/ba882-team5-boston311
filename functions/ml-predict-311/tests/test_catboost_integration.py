import io
import os
import sys
import json
import subprocess
import tempfile
import unittest

from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from unittest.mock import patch, Mock

import numpy as np
import pandas as pd

from flask import Flask, request

import model_loader
from main import main


ROOT = Path(__file__).resolve().parents[3]
TRAIN_DIR = ROOT / "functions/ml-train-model"

FEATURES = [
    "source_system",
    "opened_month",
    "opened_day_of_week",
    "opened_hour",
    "is_weekend",
    "service_type",
    "service_category",
    "neighborhood_group",
    "report_source",
]


class CatBoostIntegrationTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)

        artifact = Path(cls.temp.name) / "model.joblib"
        reference = Path(cls.temp.name) / "reference.json"

        # Train in a separate Python process using
        # the actual training implementation.

        script = r'''
import sys
import json
import joblib
import pandas as pd

from main import build_pipeline

features = json.loads(sys.argv[1])
artifact = sys.argv[2]
reference = sys.argv[3]

rows = []

for i in range(80):
    rows.append({
        "source_system": "new" if i % 3 else "legacy",
        "opened_month": i % 12 + 1,
        "opened_day_of_week": i % 7,
        "opened_hour": i % 24,
        "is_weekend": bool(i % 2),
        "service_type": ["Trash", "Pothole", "Graffiti"][i % 3],
        "service_category": ["Public Works", "Other"][i % 2],
        "neighborhood_group": ["Downtown", "Allston"][i % 2],
        "report_source": ["Phone", "Mobile"][i % 2],
    })

X = pd.DataFrame(rows)[features]
y = [int(i % 3 == 0) for i in range(len(X))]

pipeline = build_pipeline(
    "catboost",
    features,
    hyperparameters={
        "iterations": 50,
        "depth": 4,
        "learning_rate": 0.05,
    },
    positive_class_weight=3,
)

pipeline.fit(X, y)

sample = X.iloc[[0]].copy()

sample["report_source"] = None
sample["neighborhood_group"] = None

score = float(
    pipeline.predict_proba(sample)[0, 1]
)

joblib.dump(pipeline, artifact)

with open(reference, "w") as f:
    json.dump({
        "row": sample.to_dict(orient="records")[0],
        "risk_score": score,
    }, f)

print("PASS: Real CatBoost model trained and serialized")
'''

        subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                json.dumps(FEATURES),
                str(artifact),
                str(reference),
            ],
            cwd=TRAIN_DIR,
            check=True,
        )

        cls.artifact_bytes = artifact.read_bytes()
        cls.reference = json.loads(reference.read_text())

    def setUp(self):

        model_loader._model_cache.clear()

        self.addCleanup(
            model_loader._model_cache.clear
        )

        self.env = {
            "MLOPS_PROJECT_ID": "test-project",
            "MLOPS_DATASET": "test_mlops",
            "MLOPS_LOCATION": "us-central1",
            "ML_FEATURE_DATASET": "test_features",
            "ML_ARTIFACT_BUCKET": "test-bucket",
            "PREDICTION_MODE": "development",
            "PREDICTION_MODEL_VERSION_ID": "catboost-test-v1",
        }

        env_patch = patch.dict(
            os.environ,
            self.env,
            clear=True,
        )

        env_patch.start()
        self.addCleanup(env_patch.stop)

        self.metadata = {
            "model_version_id": "catboost-test-v1",
            "run_id": "catboost-test-run",
            "status": "candidate",
            "model_type": "catboost",
            "artifact_path": "gs://test-bucket/models/test.joblib",
            "classification_threshold": 0.45,
            "feature_set": "v1",
            "feature_table": (
                "test-project.test_features."
                "service_request_features"
            ),
            "feature_columns": FEATURES.copy(),
        }

        now = datetime.now(
            ZoneInfo("America/New_York")
        ).replace(tzinfo=None)

        self.df = pd.DataFrame([{
            **self.reference["row"],
            "service_request_key": "new:catboost-test",
            "opened_at": now - timedelta(hours=1),
            "target_close_at": now + timedelta(days=2),
            "is_closed": False,
            "is_status_current": True,
            "source_loaded_at": now,
        }])

        # Mock GCS transport only.
        # Actual joblib deserialization remains active.

        storage_patch = patch(
            "model_loader.storage.Client"
        )

        self.storage = storage_patch.start()
        self.addCleanup(storage_patch.stop)

        self.blob = (
            self.storage.return_value
            .bucket.return_value
            .blob.return_value
        )

        self.blob.download_to_file.side_effect = (
            lambda stream: stream.write(
                self.artifact_bytes
            )
        )

        app = Flask(__name__)

        @app.route("/", methods=["POST"])
        def predict():
            return main(request)

        self.client = app.test_client()

    def test_real_catboost_model_loading(self):

        pipeline = model_loader.load_model(
            self.metadata
        )

        self.assertEqual(
            list(pipeline.feature_names_in_),
            FEATURES,
        )

        self.assertEqual(
            list(pipeline.classes_),
            [0, 1],
        )

        self.assertTrue(
            hasattr(pipeline, "predict_proba")
        )

    def test_prediction_probability_parity(self):

        pipeline = model_loader.load_model(
            self.metadata
        )

        score = float(
            pipeline.predict_proba(
                self.df[FEATURES]
            )[0, 1]
        )

        self.assertTrue(np.isfinite(score))

        self.assertAlmostEqual(
            score,
            self.reference["risk_score"],
            places=12,
        )

    def test_missing_value_preprocessing(self):

        pipeline = model_loader.load_model(
            self.metadata
        )

        sample = self.df[FEATURES].copy()

        sample["report_source"] = pd.NA
        sample["neighborhood_group"] = np.nan

        score = float(
            pipeline.predict_proba(sample)[0, 1]
        )

        self.assertAlmostEqual(
            score,
            self.reference["risk_score"],
            places=12,
        )

    def test_feature_order_mismatch_rejected(self):

        changed = {
            **self.metadata,
            "feature_columns": list(reversed(FEATURES)),
        }

        with self.assertRaisesRegex(
            ValueError,
            "Model feature contract mismatch",
        ):
            model_loader.load_model(changed)

    def test_missing_feature_rejected(self):

        changed = {
            **self.metadata,
            "feature_columns": FEATURES[:-1],
        }

        with self.assertRaisesRegex(
            ValueError,
            "Model feature contract mismatch",
        ):
            model_loader.load_model(changed)

    def test_real_catboost_cache(self):

        first = model_loader.load_cached_model(
            self.metadata
        )

        second = model_loader.load_cached_model(
            self.metadata
        )

        self.assertIs(first, second)

        self.blob.download_to_file.assert_called_once()

    def predict_api(self, threshold=0.45):

        metadata = {
            **self.metadata,
            "classification_threshold": threshold,
        }

        # Mock BigQuery transport only.
        # Actual registry and feature loaders remain active.

        with patch(
            "model_loader.bigquery.Client"
        ) as factory:

            client = factory.return_value

            registry_job = Mock()
            registry_job.result.return_value = [
                metadata
            ]

            feature_job = Mock()
            feature_job.to_dataframe.return_value = (
                self.df.copy()
            )

            client.query.side_effect = [
                registry_job,
                feature_job,
            ]

            response = self.client.post(
                "/",
                json={
                    "service_request_key":
                    "new:catboost-test"
                },
            )

            self.assertEqual(
                client.query.call_count,
                2,
            )

            return response

    def test_prediction_api_integration(self):

        response = self.predict_api()

        self.assertEqual(
            response.status_code,
            200,
            response.get_json(),
        )

        result = response.get_json()

        expected = self.reference["risk_score"]

        self.assertEqual(
            result["model_type"],
            "catboost",
        )

        self.assertEqual(
            result["model_status"],
            "candidate",
        )

        self.assertEqual(
            result["environment"],
            "development",
        )

        self.assertEqual(
            result["feature_set"],
            "v1",
        )

        self.assertEqual(
            result["model_version_id"],
            "catboost-test-v1",
        )

        self.assertAlmostEqual(
            result["risk_score"],
            expected,
            places=6,
        )

        self.assertEqual(
            result["classification_threshold"],
            0.45,
        )

        self.assertEqual(
            result["prediction"],
            int(expected >= 0.45),
        )

    def test_registry_threshold_is_applied(self):

        score = self.reference["risk_score"]

        self.assertGreater(score, 0)
        self.assertLess(score, 1)

        low_threshold = score / 2
        high_threshold = (score + 1) / 2

        high_risk = self.predict_api(
            low_threshold
        )

        low_risk = self.predict_api(
            high_threshold
        )

        self.assertEqual(
            high_risk.status_code,
            200,
        )

        self.assertEqual(
            low_risk.status_code,
            200,
        )

        self.assertEqual(
            high_risk.json["prediction"],
            1,
        )

        self.assertEqual(
            low_risk.json["prediction"],
            0,
        )

        self.assertEqual(
            high_risk.json["risk_level"],
            "High",
        )

        self.assertEqual(
            low_risk.json["risk_level"],
            "Low",
        )

        self.assertEqual(
            high_risk.json["risk_score"],
            low_risk.json["risk_score"],
        )

        self.blob.download_to_file.assert_called_once()


if __name__ == "__main__":
    unittest.main()
