import unittest
from unittest.mock import patch

from model_loader import get_model_metadata


class ModelMetadataTests(unittest.TestCase):

    def setUp(self):
        self.env = {
            "MLOPS_PROJECT_ID": "test-project",
            "MLOPS_DATASET": "test_mlops",
            "MLOPS_LOCATION": "us-central1",
            "PREDICTION_MODE": "production",
            "PREDICTION_MODEL_VERSION_ID": "candidate-v1"
        }

        self.metadata = {
            "model_version_id": "production-v1",
            "status": "production",
            "artifact_path": "gs://test/models/v1.joblib",
            "model_type": "gradient_boosting",
            "classification_threshold": 0.45,
            "feature_set": "v1",
            "feature_columns": ["opened_hour"]
        }

        env_patch = patch.dict("os.environ", self.env)
        env_patch.start()
        self.addCleanup(env_patch.stop)

        client_patch = patch("model_loader.bigquery.Client")
        self.mock_client = client_patch.start()
        self.addCleanup(client_patch.stop)

        self.client = self.mock_client.return_value

    def set_query_results(self, rows):
        self.client.query.return_value.result.return_value = rows

    def test_valid_production_model(self):
        self.set_query_results([self.metadata])

        result = get_model_metadata()

        self.assertEqual(
            result["model_version_id"],
            "production-v1"
        )
        self.assertEqual(result["status"], "production")
        self.assertEqual(
            result["classification_threshold"],
            0.45
        )

    def test_no_active_deployment(self):
        self.set_query_results([])

        with self.assertRaisesRegex(
            RuntimeError,
            "Expected exactly one model, found 0"
        ):
            get_model_metadata()

    def test_multiple_active_deployments(self):
        self.set_query_results([
            self.metadata,
            {
                **self.metadata,
                "model_version_id": "production-v2"
            }
        ])

        with self.assertRaisesRegex(
            RuntimeError,
            "Expected exactly one model, found 2"
        ):
            get_model_metadata()

    def test_production_query_filters(self):
        self.set_query_results([self.metadata])

        get_model_metadata()

        query = self.client.query.call_args.args[0]
        query = " ".join(query.lower().split())

        required_filters = [
            "mv.status = 'production'",
            "mv.promotion_approved = true",
            "tr.training_status = 'success'",
            "dep.status = 'active'",
            "dep.traffic_split = 1.0"
        ]

        for condition in required_filters:
            with self.subTest(condition=condition):
                self.assertIn(condition, query)

    def test_valid_development_candidate(self):
        candidate = {
            **self.metadata,
            "model_version_id": "candidate-v1",
            "status": "candidate"
        }

        self.set_query_results([candidate])

        with patch.dict(
            "os.environ",
            {"PREDICTION_MODE": "development"}
        ):
            result = get_model_metadata()

        self.assertEqual(
            result["model_version_id"],
            "candidate-v1"
        )
        self.assertEqual(result["status"], "candidate")

    def test_development_query_filters(self):
        self.set_query_results([{
            **self.metadata,
            "model_version_id": "candidate-v1",
            "status": "candidate"
        }])

        with patch.dict(
            "os.environ",
            {"PREDICTION_MODE": "development"}
        ):
            get_model_metadata()

        query = self.client.query.call_args.args[0]
        query = " ".join(query.lower().split())

        self.assertIn("mv.status = 'candidate'", query)
        self.assertIn("tr.training_status = 'success'", query)
        self.assertIn("mv.model_version_id = @version_id", query)

    def test_invalid_classification_threshold(self):
        for threshold in [
            -0.1, 0, 1, 1.1,
            float("nan"),
            float("inf")
        ]:
            with self.subTest(threshold=threshold):
                self.set_query_results([{
                    **self.metadata,
                    "classification_threshold": threshold
                }])

                with self.assertRaisesRegex(
                    ValueError,
                    "Invalid classification threshold"
                ):
                    get_model_metadata()

    def test_invalid_prediction_mode(self):
        with patch.dict(
            "os.environ",
            {"PREDICTION_MODE": "invalid"}
        ):
            with self.assertRaisesRegex(
                ValueError,
                "Unsupported prediction mode"
            ):
                get_model_metadata()


if __name__ == "__main__":
    unittest.main()
