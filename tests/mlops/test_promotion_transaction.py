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
        self.promote = load_function(
            "promote_model_version"
        )

        self.version = {
            "model_version_id": "test-version",
            "run_id": "test-run",
        }

        self.environment = {
            "MLOPS_PROJECT_ID": "test-project",
            "MLOPS_DATASET": "test_dataset",
            "MLOPS_LOCATION": "us-central1",
            "MLOPS_PROMOTION_MIN_TEST_F1": "0.35",
            "MLOPS_PROMOTION_MIN_TEST_ROC_AUC": "0.75",
            "MLOPS_PROMOTION_MIN_TEST_AP": "0.30",
        }

    def capture_query(self):
        with patch.dict(
            os.environ,
            self.environment,
            clear=True,
        ):
            with patch.object(bigquery, "Client") as factory:
                client = Mock()
                factory.return_value = client

                result = self.promote(self.version)

                self.assertEqual(result, "test-version")

                client.query.assert_called_once()

                query = client.query.call_args.args[0]

                config = (
                    client.query.call_args.kwargs["job_config"]
                )

                parameters = {
                    p.name: p.value
                    for p in config.query_parameters
                }

                return query, parameters

    def test_parameterized_query(self):
        _, parameters = self.capture_query()

        self.assertEqual(
            parameters["run_id"], "test-run"
        )

        self.assertEqual(
            parameters["version_id"], "test-version"
        )

        self.assertEqual(
            parameters["model_id"], "test-model"
        )

        self.assertEqual(parameters["min_f1"], 0.35)
        self.assertEqual(parameters["min_roc_auc"], 0.75)
        self.assertEqual(parameters["min_ap"], 0.30)

    def test_invalid_thresholds_block_query(self):
        for field in [
            "MLOPS_PROMOTION_MIN_TEST_F1",
            "MLOPS_PROMOTION_MIN_TEST_ROC_AUC",
            "MLOPS_PROMOTION_MIN_TEST_AP",
        ]:
            for value in [
                None, "", "invalid",
                "nan", "inf", "-inf",
                "-0.1", "1.1",
            ]:
                with self.subTest(field=field, value=value):
                    environment = self.environment.copy()

                    if value is None:
                        environment.pop(field)
                    else:
                        environment[field] = value

                    with patch.dict(
                        os.environ,
                        environment,
                        clear=True,
                    ):
                        with patch.object(
                            bigquery, "Client"
                        ) as factory:

                            client = Mock()
                            factory.return_value = client

                            with self.assertRaises(
                                AirflowFailException
                            ):
                                self.promote(self.version)

                            client.query.assert_not_called()

    def test_strict_metric_validation(self):
        query, _ = self.capture_query()

        for metric, parameter in [
            ("f1", "min_f1"),
            ("roc_auc", "min_roc_auc"),
            ("average_precision", "min_ap"),
        ]:
            with self.subTest(metric=metric):
                self.assertIn(
                    f"JSON_TYPE(JSON_QUERY(test_metrics, '$.{metric}')) = 'number'",
                    query,
                )

                self.assertIn(
                    f"SAFE_CAST(JSON_VALUE(test_metrics, '$.{metric}') "
                    f"AS FLOAT64) BETWEEN @{parameter} AND 1.0",
                    query,
                )

    def test_independent_evaluation_required(self):
        query, _ = self.capture_query()

        for condition in [
            "independent_evaluator IS NOT NULL",
            "TRIM(independent_evaluator) != ''",
            "LOWER(TRIM(independent_evaluator)) != 'ml-train-model'",
            "promotion_approved=TRUE",
            "independent_evaluation_status='success'",
        ]:
            self.assertIn(condition, query)

    def test_candidate_identity(self):
        query, _ = self.capture_query()

        self.assertIn(
            "Expected exactly one training run",
            query,
        )

        self.assertIn(
            "Candidate identity verification failed",
            query,
        )

        self.assertIn("AND model_id=@model_id", query)
        self.assertIn("AND training_run_id=@run_id", query)
        self.assertIn("AND training_run_id = @run_id", query)
        self.assertNotIn("AND run_id=@run_id", query)
        self.assertNotIn("AND run_id = @run_id", query)
        self.assertIn("WHERE run_id = @run_id", query)

        self.assertLess(
            query.index("Candidate identity verification failed"),
            query.index("SET status='archived'"),
        )

    def test_transaction_boundaries(self):
        query, _ = self.capture_query()

        self.assertIn("BEGIN TRANSACTION;", query)
        self.assertIn("COMMIT TRANSACTION;", query)
        self.assertIn("ASSERT @@row_count=1", query)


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
