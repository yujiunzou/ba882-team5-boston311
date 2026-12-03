import unittest
from unittest.mock import patch

from model_loader import load_cached_model, _model_cache


class ModelCacheTests(unittest.TestCase):

    def setUp(self):
        _model_cache.clear()

        self.metadata = {
            "model_version_id": "candidate-v1",
            "artifact_path": "gs://test/models/v1.joblib",
            "feature_columns": ["opened_hour"]
        }

    def tearDown(self):
        _model_cache.clear()

    @patch("model_loader.load_model")
    def test_cache_hit(self, loader):
        loader.return_value = object()

        first = load_cached_model(self.metadata)
        second = load_cached_model(self.metadata)

        self.assertIs(first, second)
        self.assertEqual(loader.call_count, 1)

    @patch("model_loader.load_model")
    def test_model_version_change(self, loader):
        loader.side_effect = [object(), object()]

        first = load_cached_model(self.metadata)

        updated = {
            **self.metadata,
            "model_version_id": "candidate-v2",
            "artifact_path": "gs://test/models/v2.joblib"
        }

        second = load_cached_model(updated)

        self.assertIsNot(first, second)
        self.assertEqual(loader.call_count, 2)
        self.assertEqual(len(_model_cache), 1)


if __name__ == "__main__":
    unittest.main()
