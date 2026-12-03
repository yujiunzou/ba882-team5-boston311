import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dags"))

from mlops.promotion import evaluate_promotion_gate


class PromotionGateTests(unittest.TestCase):
    def setUp(self):
        self.thresholds = {"f1": 0.5, "roc_auc": 0.7, "average_precision": 0.3}
        self.approved_run = {
            "independent_evaluation_status": "success",
            "independent_evaluator": "reviewer@example.org",
            "promotion_approved": True,
            "test_metrics": {"f1": 0.6, "roc_auc": 0.8, "average_precision": 0.4},
        }

    def test_all_gates_allow_promotion(self):
        self.assertTrue(evaluate_promotion_gate(self.approved_run, self.thresholds)["allowed"])

    def test_default_incomplete_run_is_blocked(self):
        result = evaluate_promotion_gate({}, {})
        self.assertFalse(result["allowed"])
        self.assertGreaterEqual(len(result["reasons"]), 5)

    def test_training_service_cannot_be_independent_evaluator(self):
        run = {**self.approved_run, "independent_evaluator": "ml-train-model"}
        result = evaluate_promotion_gate(run, self.thresholds)
        self.assertFalse(result["allowed"])
        self.assertTrue(any("evaluator" in reason for reason in result["reasons"]))

    def test_threshold_failure_blocks(self):
        run = {**self.approved_run, "test_metrics": {**self.approved_run["test_metrics"], "f1": 0.49}}
        self.assertFalse(evaluate_promotion_gate(run, self.thresholds)["allowed"])

    def test_invalid_threshold_fails_closed(self):
        thresholds = {**self.thresholds, "roc_auc": -0.1}
        self.assertFalse(evaluate_promotion_gate(self.approved_run, thresholds)["allowed"])


class ArchitectureContractTests(unittest.TestCase):
    def test_schema_declares_five_tables_and_no_destructive_ddl(self):
        sql = (ROOT / "scripts/mlops/create_metadata_tables.sql").read_text().lower()
        for table in ("model", "dataset", "training_run", "model_version", "deployment"):
            self.assertIn(f".__mlops_dataset__.{table}", sql)
        self.assertNotIn("drop table", sql)
        self.assertNotIn("truncate table", sql)

    def test_airflow_pipeline_uses_dynamic_mapping_and_explicit_promotion_gate(self):
        dag = (ROOT / "dags/ml_training_dag.py").read_text()
        self.assertIn("train_model.partial().expand", dag)
        self.assertIn("dataset_receipt = create_dataset(results)", dag)
        self.assertIn("register_run.partial().expand", dag)
        self.assertIn("independent_evaluation_status", dag)
        self.assertIn("promotion_approved", dag)

    def test_setup_and_deployment_dags_exist(self):
        self.assertTrue((ROOT / "dags/mlops_setup_dag.py").exists())
        self.assertTrue((ROOT / "dags/ml_deployment_dag.py").exists())


if __name__ == "__main__":
    unittest.main()
