import ast
import os
import sys
import logging
import unittest

from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

from google.cloud import bigquery

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "dags"))

SOURCE = (ROOT / "dags/ml_training_dag.py").read_text()


class AirflowFailException(Exception):
    pass


def load_function(name):
    tree = ast.parse(SOURCE)

    function = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == name
    )

    function = deepcopy(function)
    function.decorator_list = []

    namespace = {
        "os": os,
        "logger": logging.getLogger("promotion-test"),
        "required_env": lambda name: os.environ[name],
        "AirflowFailException": AirflowFailException,
        "MODEL": {"model_id": "test-model"},
    }

    module = ast.Module(
        body=[function],
        type_ignores=[],
    )

    exec(
        compile(
            ast.fix_missing_locations(module),
            "<promotion-test>",
            "exec",
        ),
        namespace,
    )

    return namespace[name]


class PromotionBranchTests(unittest.TestCase):

    def setUp(self):
        self.branch = load_function("should_promote")

        self.decision = {
            "model_version_id": "test-version",
            "run_id": "test-run",
            "allowed": True,
            "decision": "approved",
            "reasons": [],
        }

    def test_approved_decision(self):
        self.assertEqual(
            self.branch(self.decision),
            "promote_model_version",
        )

    def test_blocked_decision(self):
        self.decision["allowed"] = False

        self.assertEqual(
            self.branch(self.decision),
            "skip_promotion",
        )

    def test_missing_decision(self):
        self.assertEqual(
            self.branch({}),
            "skip_promotion",
        )

    def test_inconsistent_decisions(self):
        for field, value in [
            ("allowed", 1),
            ("allowed", "true"),
            ("decision", "blocked"),
            ("decision", None),
            ("reasons", None),
            ("reasons", ["Evaluation failed"]),
        ]:
            with self.subTest(field=field, value=value):
                changed = deepcopy(self.decision)
                changed[field] = value

                self.assertEqual(
                    self.branch(changed),
                    "skip_promotion",
                )

    def test_deployment_dependencies(self):
        self.assertIn("schedule=None", SOURCE)

        self.assertIn(
            "decision = promotion_decision(version)",
            SOURCE,
        )

        self.assertIn(
            "branch = should_promote(decision)",
            SOURCE,
        )

        self.assertIn(
            "branch >> [promoted, skipped]",
            SOURCE,
        )

        self.assertIn("promoted >> trigger", SOURCE)


class PromotionTransactionTests(unittest.TestCase):

    def setUp(self):
        self.promote = load_function("promote_model_version")
        self.decide = load_function("promotion_decision")

        self.version = {
            "model_version_id": "test-version",
            "run_id": "test-run",
        }

        self.environment = {
            "MLOPS_PROJECT_ID": "test-project",
            "MLOPS_DATASET": "test_dataset",
            "MLOPS_LOCATION": "us-central1",
        }

    def capture_query(self):
        with patch.dict(os.environ, self.environment, clear=True):
            with patch.object(bigquery, "Client") as factory:
                client = Mock()
                factory.return_value = client

                result = self.promote(self.version)

                self.assertEqual(result, "test-version")
                client.query.assert_called_once()

                query = client.query.call_args.args[0]
                config = client.query.call_args.kwargs["job_config"]

                parameters = {
                    p.name: p.value
                    for p in config.query_parameters
                }

                return query, parameters

    def decision(self, candidate, production):
        with patch.dict(os.environ, self.environment, clear=True):
            with patch.object(bigquery, "Client") as factory:
                client = factory.return_value
                client.query.side_effect = [
                    Mock(result=Mock(return_value=candidate)),
                    Mock(result=Mock(return_value=production)),
                ]

                return self.decide(self.version)

    def test_first_model_promotion(self):
        result = self.decision(
            [Mock(dataset_id="d1", ap=0.44)], []
        )
        self.assertTrue(result["allowed"])

    def test_improved_model(self):
        result = self.decision(
            [Mock(dataset_id="d1", ap=0.44)],
            [Mock(dataset_id="d1", ap=0.40)],
        )
        self.assertTrue(result["allowed"])

    def test_no_improvement(self):
        for ap in [0.30, 0.44]:
            result = self.decision(
                [Mock(dataset_id="d1", ap=ap)],
                [Mock(dataset_id="d1", ap=0.44)],
            )
            self.assertFalse(result["allowed"])

    def test_different_dataset(self):
        result = self.decision(
            [Mock(dataset_id="d2", ap=0.60)],
            [Mock(dataset_id="d1", ap=0.40)],
        )
        self.assertFalse(result["allowed"])

    def test_invalid_ap(self):
        for ap in [None, -0.1, 1.1, float("nan"), float("inf")]:
            result = self.decision(
                [Mock(dataset_id="d1", ap=ap)], []
            )
            self.assertFalse(result["allowed"])

    def test_missing_candidate(self):
        self.assertFalse(self.decision([], [])["allowed"])

    def test_duplicate_candidate(self):
        rows = [
            Mock(dataset_id="d1", ap=0.44),
            Mock(dataset_id="d1", ap=0.44),
        ]
        self.assertFalse(self.decision(rows, [])["allowed"])

    def test_multiple_production_models(self):
        result = self.decision(
            [Mock(dataset_id="d1", ap=0.60)],
            [
                Mock(dataset_id="d1", ap=0.40),
                Mock(dataset_id="d1", ap=0.45),
            ],
        )
        self.assertFalse(result["allowed"])

    def test_parameterized_query(self):
        _, parameters = self.capture_query()

        self.assertEqual(parameters["run_id"], "test-run")
        self.assertEqual(parameters["version_id"], "test-version")
        self.assertEqual(parameters["model_id"], "test-model")

    def test_candidate_identity(self):
        query, _ = self.capture_query()

        for condition in [
            "mv.model_version_id = @version_id",
            "mv.model_id = @model_id",
            "mv.training_run_id = @run_id",
            "mv.status = 'candidate'",
            "tr.training_status = 'success'",
        ]:
            self.assertIn(condition, query)

    def test_comparable_ap_required(self):
        query, _ = self.capture_query()

        self.assertIn("old_run.dataset_id = new_run.dataset_id", query)
        self.assertIn("$.average_precision", query)
        self.assertIn("Promotion comparison failed", query)

    def test_transaction_boundaries(self):
        query, _ = self.capture_query()

        self.assertIn("BEGIN TRANSACTION;", query)
        self.assertIn("COMMIT TRANSACTION;", query)
        self.assertIn("ASSERT @@row_count = 1", query)
        self.assertIn("SET status = 'archived'", query)
        self.assertIn("SET status = 'production'", query)

    def test_independent_evaluation_not_fabricated(self):
        query, _ = self.capture_query()

        self.assertNotIn("independent_evaluation_status =", query)
        self.assertIn("Independent evaluation not performed", query)


class RegistryMetadataTests(unittest.TestCase):

    def test_selection_metadata_fields(self):
        source = (
            ROOT / "dags/mlops/model_registry.py"
        ).read_text()

        for field in [
            "selection_policy_version",
            "selection_reason",
            "primary_metric",
            "secondary_metrics",
            "candidate_count",
            "rankings",
        ]:
            with self.subTest(field=field):
                self.assertIn(f'"{field}"', source)


if __name__ == "__main__":
    unittest.main()
