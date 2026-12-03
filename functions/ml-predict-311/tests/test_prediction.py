import unittest
from unittest.mock import patch
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from flask import Flask, request

from main import main


class PredictionTests(unittest.TestCase):

    def setUp(self):
        app = Flask(__name__)

        @app.route("/", methods=["GET", "POST"])
        def predict():
            return main(request)

        self.client = app.test_client()

    def test_get_not_allowed(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 405)

    def test_missing_request_key(self):
        response = self.client.post("/", json={})
        self.assertEqual(response.status_code, 400)

    def test_invalid_request_key(self):
        response = self.client.post(
            "/", json={"service_request_key": 123}
        )
        self.assertEqual(response.status_code, 400)

    def test_invalid_json(self):
        response = self.client.post(
            "/", data="invalid-json",
            content_type="application/json"
        )
        self.assertEqual(response.status_code, 400)

    @patch("main.get_model_metadata")
    @patch("main.load_features")
    def test_request_not_found(self, features, metadata):
        from feature_loader import ServiceRequestNotFoundError
        features.side_effect = ServiceRequestNotFoundError("Not found")

        response = self.client.post(
            "/", json={"service_request_key": "new:test"}
        )

        self.assertEqual(response.status_code, 404)



    @patch("main.get_model_metadata")
    def test_internal_key_error_returns_500(self, metadata):
        metadata.side_effect = KeyError("missing_metadata_field")

        response = self.client.post(
            "/", json={"service_request_key": "new:test"}
        )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(
            response.get_json()["error"],
            "Prediction failed"
        )


if __name__ == "__main__":
    unittest.main()
