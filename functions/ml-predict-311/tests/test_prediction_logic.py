import unittest
from unittest.mock import patch, Mock
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from flask import Flask, request

from main import main


class PredictionLogicTests(unittest.TestCase):

    def setUp(self):
        app = Flask(__name__)

        @app.route("/", methods=["POST"])
        def predict():
            return main(request)

        self.client = app.test_client()

        now = datetime.now(
            ZoneInfo("America/New_York")
        ).replace(tzinfo=None)

        self.metadata = {
            "model_version_id": "candidate-test",
            "model_type": "gradient_boosting",
            "feature_set": "v1",
            "status": "candidate",
            "classification_threshold": 0.45,
            "feature_columns": ["opened_hour"]
        }

        self.df = pd.DataFrame([{
            "opened_at": now - timedelta(days=1),
            "target_close_at": now + timedelta(days=2),
            "is_closed": False,
            "is_status_current": True,
            "source_loaded_at": now,
            "opened_hour": 10
        }])

    def predict(self, score):
        pipeline = Mock()
        pipeline.classes_ = np.array([0, 1])
        pipeline.predict_proba.return_value = np.array([
            [1 - score, score]
        ])

        with patch(
            "main.get_model_metadata",
            return_value=self.metadata
        ), patch(
            "main.load_features",
            return_value=self.df
        ), patch(
            "main.load_cached_model",
            return_value=pipeline
        ):
            return self.client.post(
                "/", json={"service_request_key": "new:test"}
            )

    def test_high_risk(self):
        response = self.predict(0.72)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["prediction"], 1)

    def test_low_risk(self):
        response = self.predict(0.20)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["prediction"], 0)

    def test_threshold_boundary(self):
        response = self.predict(0.45)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["prediction"], 1)

    def test_closed_case(self):
        self.df.loc[0, "is_closed"] = True
        self.assertEqual(self.predict(0.72).status_code, 422)

    def test_overdue_case(self):
        self.df.loc[0, "target_close_at"] = (
            self.df.loc[0, "opened_at"] + timedelta(hours=1)
        )
        self.assertEqual(self.predict(0.72).status_code, 422)

    def test_noncurrent_status(self):
        self.df.loc[0, "is_status_current"] = False
        self.assertEqual(self.predict(0.72).status_code, 422)

    def test_missing_target(self):
        self.df.loc[0, "target_close_at"] = pd.NaT
        self.assertEqual(self.predict(0.72).status_code, 422)

    def test_invalid_score(self):
        self.assertEqual(self.predict(float("nan")).status_code, 500)


if __name__ == "__main__":
    unittest.main()
