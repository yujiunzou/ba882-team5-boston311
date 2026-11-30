"""
Boston 311 ML Training Pipeline.

Orchestrates authenticated Cloud Function training
using Airflow dynamic task mapping.

Model metadata follows the five-table MLOps schema. Training runs are
registered idempotently after the authenticated training function returns.
Production promotion is gated on independent evaluation and explicit approval.
"""

import hashlib
import json
import logging
import os

from datetime import timedelta
from uuid import NAMESPACE_URL, uuid5

import pendulum
import requests

from airflow.sdk import dag, task, get_current_context
from airflow.exceptions import AirflowFailException
from airflow.operators.trigger_dagrun import TriggerDagRunOperator

from google.auth.transport.requests import Request
from google.oauth2 import id_token


logger = logging.getLogger(__name__)


MODEL_CONFIGURATIONS = [
    {
        "experiment_id": "airflow_logistic_regression",
        "model_type": "logistic_regression",
        "feature_set": "v1",
        "training_scope": "combined",
        "positive_class_weight": 1.0,
        "classification_threshold": 0.40,
    },
    {
        "experiment_id": "airflow_random_forest",
        "model_type": "random_forest",
        "feature_set": "v1",
        "training_scope": "combined",
        "positive_class_weight": 1.0,
        "classification_threshold": 0.25,
    },
    {
        "experiment_id": "airflow_gradient_boosting",
        "model_type": "gradient_boosting",
        "feature_set": "v1",
        "training_scope": "combined",
        "positive_class_weight": 3.0,
        "classification_threshold": 0.45,
    },
]

MODEL = {
    "model_id": "boston311_overdue_prediction",
    "name": "Boston 311 Overdue Service Request Classifier",
    "business_problem": "Prioritize service requests at risk of missing their target close date.",
    "ticket_number": "BA882-311",
    "owner": "BA882 Team 5",
}


def required_env(name):
    value = os.environ.get(name)

    if not value:
        raise AirflowFailException(
            f"Missing required environment variable: {name}"
        )

    return value


@dag(
    dag_id="boston311_ml_training",
    description="Train Boston 311 overdue prediction models",
    schedule=None,
    start_date=pendulum.datetime(
        2026, 11, 28,
        tz="America/New_York",
    ),
    catchup=False,
    max_active_runs=1,
    default_args={
        "retries": 1,
        "retry_delay": timedelta(minutes=2),
    },
    tags=["boston311", "ml", "training"],
)
def ml_training_pipeline():

    @task
    def register_model():
        """Idempotently register the Boston 311 business model definition."""
        from google.cloud import bigquery

        project = required_env("MLOPS_PROJECT_ID")
        dataset = required_env("MLOPS_DATASET")
        client = bigquery.Client(
            project=project,
            location=required_env("MLOPS_LOCATION"),
        )
        query = f"""
        MERGE `{project}.{dataset}.model` AS target
        USING (SELECT @model_id AS model_id) AS source
        ON target.model_id = source.model_id
        WHEN NOT MATCHED THEN INSERT
          (model_id, model_name, model_version, run_id, model_type,
           feature_set, feature_columns, artifact_uri,
           classification_threshold, model_status, deployment_environment,
           promotion_eligible, promotion_reason, traffic_weight,
           name, business_problem, ticket_number, owner, created_at, registered_at)
        VALUES
          (@model_id, @name, 'definition', 'unassigned', 'classifier',
           'v1', CAST([] AS ARRAY<STRING>), 'not_available', 0.5, 'definition', 'development',
           FALSE, 'Business model definition; no run is promoted.', 0.0,
           @name, @business_problem, @ticket_number, @owner,
           CURRENT_TIMESTAMP(), CURRENT_TIMESTAMP())
        """
        config = bigquery.QueryJobConfig(query_parameters=[
            bigquery.ScalarQueryParameter("model_id", "STRING", MODEL["model_id"]),
            bigquery.ScalarQueryParameter("name", "STRING", MODEL["name"]),
            bigquery.ScalarQueryParameter("business_problem", "STRING", MODEL["business_problem"]),
            bigquery.ScalarQueryParameter("ticket_number", "STRING", MODEL["ticket_number"]),
            bigquery.ScalarQueryParameter("owner", "STRING", MODEL["owner"]),
        ])
        client.query(query, job_config=config).result()
        return MODEL["model_id"]

    @task
    def generate_training_configs():

        context = get_current_context()

        dag_id = context["dag"].dag_id
        dag_run_id = context["run_id"]

        configs = []

        for model_config in MODEL_CONFIGURATIONS:

            config = {
                "project_id": required_env("ML_PROJECT_ID"),
                "feature_dataset": required_env(
                    "ML_FEATURE_DATASET"
                ),
                "model_bucket": required_env(
                    "ML_ARTIFACT_BUCKET"
                ),
                "location": required_env("MLOPS_LOCATION"),
                **model_config,
            }

            config_hash = hashlib.sha256(
                json.dumps(
                    config,
                    sort_keys=True,
                ).encode()
            ).hexdigest()

            config["run_id"] = str(
                uuid5(
                    NAMESPACE_URL,
                    f"{dag_id}:{dag_run_id}:{config_hash}",
                )
            )

            configs.append(config)

            logger.info(
                "Generated config: model=%s run_id=%s",
                config["model_type"],
                config["run_id"],
            )

        return configs

    @task(
        execution_timeout=timedelta(minutes=12),
    )
    def train_model(config):

        url = required_env("ML_TRAIN_FUNCTION_URL")

        token = id_token.fetch_id_token(
            Request(),
            url,
        )

        logger.info(
            "Calling training function: model=%s run_id=%s",
            config["model_type"],
            config["run_id"],
        )

        response = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
            json=config,
            timeout=(15, 660),
        )

        if 400 <= response.status_code < 500:
            if response.status_code not in (408, 429):
                raise AirflowFailException(
                    f"Training request rejected: "
                    f"HTTP {response.status_code}: "
                    f"{response.text[:1000]}"
                )

        response.raise_for_status()

        result = response.json()

        if result.get("status") != "success":
            raise AirflowFailException(
                "Training function did not report success"
            )

        if result.get("metadata_registered") is not True:
            raise AirflowFailException(
                "Training metadata was not registered"
            )

        for field in [
            "run_id",
            "model_type",
            "feature_set",
            "training_scope",
            "positive_class_weight",
            "classification_threshold",
        ]:
            if result.get(field) != config[field]:
                raise AirflowFailException(
                    f"Training response mismatch: {field}"
                )

        for field in [
            "dataset_id",
            "dataset_fingerprint",
            "artifact_uri",
        ]:
            if not result.get(field):
                raise AirflowFailException(
                    f"Missing response field: {field}"
                )

        logger.info(
            "Training completed: model=%s run_id=%s "
            "roc_auc=%s f1=%s reused=%s",
            result["model_type"],
            result["run_id"],
            result["metrics"]["roc_auc"],
            result["metrics"]["f1"],
            result.get("reused_existing_run"),
        )

        return result

    @task
    def create_dataset(training_results):
        """Register the returned immutable dataset snapshot idempotently."""
        from google.cloud import bigquery

        training_results = list(training_results)
        if not training_results:
            raise AirflowFailException("Cannot register an empty training dataset")
        training_result = training_results[0]
        for result in training_results[1:]:
            if (result["dataset_id"], result["dataset_fingerprint"]) != (training_result["dataset_id"], training_result["dataset_fingerprint"]):
                raise AirflowFailException("Parallel models used different dataset fingerprints")

        project = required_env("MLOPS_PROJECT_ID")
        dataset = required_env("MLOPS_DATASET")
        client = bigquery.Client(project=project, location=required_env("MLOPS_LOCATION"))
        record = {
            "dataset_id": training_result["dataset_id"],
            "dataset_name": f'boston311_{training_result["feature_set"]}_{training_result["training_scope"]}',
            "feature_table": training_result["feature_table"],
            "feature_set": training_result["feature_set"],
            "feature_columns": training_result["feature_columns"],
            "target_column": "overdue_label",
            "training_scope": training_result["training_scope"],
            "training_records": training_result["training_records"],
            "validation_records": training_result["validation_records"],
            "training_overdue_rate": training_result["training_overdue_rate"],
            "validation_overdue_rate": training_result["validation_overdue_rate"],
            "dataset_fingerprint": training_result["dataset_fingerprint"],
        }
        split_definition = json.dumps({
            "eligibility": {"is_training_eligible": True, "is_closed": True},
            "train": {
                "opened_date_before": "2026-06-01",
                "closed_at_before": "2026-07-01T00:00:00",
                "maturity_reference_date": "2026-07-01",
                "legacy_maturity_days": 60,
                "new_maturity_days": 30,
            },
            "validation": {
                "source_system": "new",
                "opened_date_from": "2026-07-01",
                "opened_date_before": "2026-09-01",
                "closed_at_before": "2026-10-01T00:00:00",
            },
            "training_scope": {"combined": ["legacy", "new"], "new_only": ["new"]},
        }, sort_keys=True)
        query = f"""
        MERGE `{project}.{dataset}.dataset` AS target
        USING (SELECT @dataset_id AS dataset_id) AS source
        ON target.dataset_id = source.dataset_id
        WHEN NOT MATCHED THEN INSERT
          (dataset_id, model_id, dataset_name, feature_table, feature_set, feature_columns,
           data_version, row_count, feature_count, target_column, training_scope,
           split_definition, training_records,
           validation_records, training_overdue_rate, validation_overdue_rate,
           dataset_fingerprint, created_at, notes)
        VALUES (@dataset_id, @model_id, @dataset_name, @feature_table, @feature_set,
          @feature_columns, @data_version, @row_count, @feature_count, @target_column,
          @training_scope, PARSE_JSON(@split_definition),
          @training_records, @validation_records, @training_overdue_rate,
          @validation_overdue_rate, @dataset_fingerprint, CURRENT_TIMESTAMP(),
          'Registered by Airflow from the authenticated training response.')
        """
        params = [
            bigquery.ScalarQueryParameter("dataset_id", "STRING", record["dataset_id"]),
            bigquery.ScalarQueryParameter("model_id", "STRING", MODEL["model_id"]),
            bigquery.ScalarQueryParameter("dataset_name", "STRING", record["dataset_name"]),
            bigquery.ScalarQueryParameter("feature_table", "STRING", record["feature_table"]),
            bigquery.ScalarQueryParameter("feature_set", "STRING", record["feature_set"]),
            bigquery.ArrayQueryParameter("feature_columns", "STRING", record["feature_columns"]),
            bigquery.ScalarQueryParameter("data_version", "STRING", record["dataset_fingerprint"]),
            bigquery.ScalarQueryParameter("row_count", "INT64", record["training_records"] + record["validation_records"]),
            bigquery.ScalarQueryParameter("feature_count", "INT64", len(record["feature_columns"])),
            bigquery.ScalarQueryParameter("target_column", "STRING", record["target_column"]),
            bigquery.ScalarQueryParameter("training_scope", "STRING", record["training_scope"]),
            bigquery.ScalarQueryParameter("split_definition", "STRING", split_definition),
            bigquery.ScalarQueryParameter("training_records", "INT64", record["training_records"]),
            bigquery.ScalarQueryParameter("validation_records", "INT64", record["validation_records"]),
            bigquery.ScalarQueryParameter("training_overdue_rate", "FLOAT64", record["training_overdue_rate"]),
            bigquery.ScalarQueryParameter("validation_overdue_rate", "FLOAT64", record["validation_overdue_rate"]),
            bigquery.ScalarQueryParameter("dataset_fingerprint", "STRING", record["dataset_fingerprint"]),
        ]
        client.query(query, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
        return {"dataset_id": record["dataset_id"], "dataset_fingerprint": record["dataset_fingerprint"]}

    @task
    def register_run(training_result):
        """Idempotently record successful model run details in the five-table schema."""
        from google.cloud import bigquery

        airflow_run_id = get_current_context()["run_id"]
        project = required_env("MLOPS_PROJECT_ID")
        dataset = required_env("MLOPS_DATASET")
        client = bigquery.Client(project=project, location=required_env("MLOPS_LOCATION"))
        query = f"""
        ASSERT (SELECT COUNT(*)=1 FROM `{project}.{dataset}.dataset`
          WHERE dataset_id=@dataset_id AND dataset_fingerprint=@fingerprint)
          AS 'Dataset snapshot is not registered or fingerprint differs';
        MERGE `{project}.{dataset}.training_run` AS target
        USING (SELECT @run_id AS run_id) AS source
        ON target.run_id = source.run_id
        WHEN MATCHED THEN UPDATE SET
          model_id=COALESCE(target.model_id,@model_id),
          airflow_run_id=COALESCE(target.airflow_run_id,@airflow_run_id),
          params=COALESCE(target.params,PARSE_JSON(@params)),
          metrics=COALESCE(target.metrics,PARSE_JSON(@metrics)),
          artifact=COALESCE(target.artifact,@artifact_uri),
          status=COALESCE(target.status,'success')
        WHEN NOT MATCHED THEN INSERT
          (run_id, model_id, dataset_id, airflow_run_id, experiment_id, model_type,
           params, metrics, artifact, status, hyperparameters,
           positive_class_weight, classification_threshold, validation_metrics,
           artifact_uri, training_status, selection_status, completed_at,
           registered_at, notes)
        VALUES (@run_id, @model_id, @dataset_id, @airflow_run_id, @experiment_id,
           @model_type, PARSE_JSON(@params), PARSE_JSON(@metrics), @artifact_uri,
           'success', PARSE_JSON(@hyperparameters), @positive_class_weight,
           @classification_threshold, PARSE_JSON(@validation_metrics),
           @artifact_uri, 'success', 'not_selected', CURRENT_TIMESTAMP(),
           CURRENT_TIMESTAMP(), 'Airflow registration; training function remains source of truth.')
        """
        params = [
            bigquery.ScalarQueryParameter("run_id", "STRING", training_result["run_id"]),
            bigquery.ScalarQueryParameter("model_id", "STRING", MODEL["model_id"]),
            bigquery.ScalarQueryParameter("dataset_id", "STRING", training_result["dataset_id"]),
            bigquery.ScalarQueryParameter("airflow_run_id", "STRING", airflow_run_id),
            bigquery.ScalarQueryParameter("fingerprint", "STRING", training_result["dataset_fingerprint"]),
            bigquery.ScalarQueryParameter("experiment_id", "STRING", training_result.get("experiment_id")),
            bigquery.ScalarQueryParameter("model_type", "STRING", training_result["model_type"]),
            bigquery.ScalarQueryParameter("hyperparameters", "STRING", json.dumps(training_result.get("hyperparameters", {}), sort_keys=True)),
            bigquery.ScalarQueryParameter("params", "STRING", json.dumps({"model_type": training_result["model_type"], "hyperparameters": training_result.get("hyperparameters", {}), "positive_class_weight": training_result["positive_class_weight"], "classification_threshold": training_result["classification_threshold"]}, sort_keys=True)),
            bigquery.ScalarQueryParameter("positive_class_weight", "FLOAT64", training_result["positive_class_weight"]),
            bigquery.ScalarQueryParameter("classification_threshold", "FLOAT64", training_result["classification_threshold"]),
            bigquery.ScalarQueryParameter("validation_metrics", "STRING", json.dumps(training_result["metrics"], sort_keys=True)),
            bigquery.ScalarQueryParameter("metrics", "STRING", json.dumps(training_result["metrics"], sort_keys=True)),
            bigquery.ScalarQueryParameter("artifact_uri", "STRING", training_result["artifact_uri"]),
        ]
        client.query(query, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
        return {"run_id": training_result["run_id"], "dataset_id": training_result["dataset_id"]}

    @task
    def collect_training_results(results):

        results = list(results)

        expected_count = len(MODEL_CONFIGURATIONS)

        if len(results) != expected_count:
            raise AirflowFailException(
                f"Expected {expected_count} results, "
                f"received {len(results)}"
            )

        run_ids = {
            result["run_id"]
            for result in results
        }

        if len(run_ids) != expected_count:
            raise AirflowFailException(
                "Duplicate training run IDs detected"
            )

        expected_models = {
            config["model_type"]
            for config in MODEL_CONFIGURATIONS
        }

        actual_models = {
            result["model_type"]
            for result in results
        }

        if actual_models != expected_models:
            raise AirflowFailException(
                "Unexpected model configurations"
            )

        for field in [
            "dataset_fingerprint",
            "dataset_id",
            "training_records",
            "validation_records",
        ]:
            values = {
                result[field]
                for result in results
            }

            if len(values) != 1:
                raise AirflowFailException(
                    f"Inconsistent training datasets: {field}"
                )

        for result in results:

            if not result.get("artifact_uri"):
                raise AirflowFailException(
                    "Missing model artifact URI"
                )

            if result.get("metadata_registered") is not True:
                raise AirflowFailException(
                    "Missing training metadata"
                )

            logger.info(
                "Model=%s AUC=%.6f AP=%.6f F1=%.6f",
                result["model_type"],
                result["metrics"]["roc_auc"],
                result["metrics"]["average_precision"],
                result["metrics"]["f1"],
            )

        logger.info(
            "All %s models trained successfully "
            "using the same dataset version",
            expected_count,
        )

        return results

    model_id = register_model()
    configs = generate_training_configs()
    results = train_model.partial().expand(config=configs)
    dataset_receipt = create_dataset(results)
    registrations = register_run.partial().expand(training_result=results)
    dataset_receipt >> registrations
    model_id >> results

    @task
    def select_best_model(results):

        from mlops.model_selection import (
            select_best_model as rank_models,
        )

        selection = rank_models(results)

        for row in selection["rankings"]:

            logger.info(
                "Rank=%s Model=%s F1=%.6f AP=%.6f AUC=%.6f",
                row["rank"],
                row["model_type"],
                row["f1"],
                row["average_precision"],
                row["roc_auc"],
            )

        logger.info(
            "Selected model=%s run_id=%s",
            selection["selected_model_type"],
            selection["selected_run_id"],
        )

        return selection

    @task
    def register_candidate_model(selection):

        from mlops.model_registry import ModelRegistry

        registry = ModelRegistry()

        candidate = registry.prepare_candidate(selection)

        result = registry.register_candidate(
            candidate,
            execute=True,
        )

        logger.info(
            "Registered candidate model=%s",
            result["model_id"],
        )

        return result

    @task
    def promotion_decision(registration):

        if registration.get("executed") is not True:
            raise AirflowFailException(
                "Candidate registration was not executed"
            )

        if registration.get("promotion_eligible") is not False:
            raise AirflowFailException(
                "Unexpected promotion eligibility"
            )

        decision = {
            "model_id": registration["model_id"],
            "run_id": registration["run_id"],
            "decision": "blocked",
            "deployment_triggered": False,
            "reason": registration["promotion_reason"],
        }

        logger.info(
            "Promotion decision: %s",
            decision,
        )

        return decision

    @task
    def register_model_version(selection, registration):
        """Persist the validation winner as a candidate version, never production."""
        from google.cloud import bigquery
        selected = selection["selected_model"]
        if registration.get("run_id") != selected["run_id"]:
            raise AirflowFailException("Candidate/run mismatch")
        project, dataset = required_env("MLOPS_PROJECT_ID"), required_env("MLOPS_DATASET")
        client = bigquery.Client(project=project, location=required_env("MLOPS_LOCATION"))
        version_id = f'candidate-{selected["run_id"]}'
        query = f"""
        MERGE `{project}.{dataset}.model_version` t
        USING (SELECT @version_id model_version_id) s ON t.model_version_id=s.model_version_id
        WHEN NOT MATCHED THEN INSERT
          (model_version_id,model_id,training_run_id,artifact_path,metrics,status,created_at,
           promotion_approved,independent_evaluation_status,notes)
        VALUES (@version_id,@model_id,@run_id,@artifact,PARSE_JSON(@metrics),'candidate',
          CURRENT_TIMESTAMP(),FALSE,'pending','Independent held-out evaluation required.')
        """
        params = [
            bigquery.ScalarQueryParameter("version_id", "STRING", version_id),
            bigquery.ScalarQueryParameter("model_id", "STRING", MODEL["model_id"]),
            bigquery.ScalarQueryParameter("run_id", "STRING", selected["run_id"]),
            bigquery.ScalarQueryParameter("artifact", "STRING", selected["artifact_uri"]),
            bigquery.ScalarQueryParameter("metrics", "STRING", json.dumps(selected["metrics"], sort_keys=True)),
        ]
        client.query(query, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
        return {"model_version_id": version_id, "run_id": selected["run_id"]}

    @task.branch
    def should_promote(version):
        """Gate promotion on independent test evidence, explicit approval, and configured thresholds."""
        from google.cloud import bigquery
        from mlops.promotion import evaluate_promotion_gate
        project, dataset = required_env("MLOPS_PROJECT_ID"), required_env("MLOPS_DATASET")
        client = bigquery.Client(project=project, location=required_env("MLOPS_LOCATION"))
        query = f"""
        SELECT test_metrics, independent_evaluation_status, independent_evaluator,
               promotion_approved
        FROM `{project}.{dataset}.training_run` WHERE run_id=@run_id
          AND training_status='success'
        """
        cfg = bigquery.QueryJobConfig(query_parameters=[bigquery.ScalarQueryParameter("run_id", "STRING", version["run_id"])])
        rows = list(client.query(query, job_config=cfg).result())
        if not rows:
            return "skip_promotion"
        row = rows[0]
        metrics = row.test_metrics
        if isinstance(metrics, str):
            metrics = json.loads(metrics)
        gate = evaluate_promotion_gate({
            "independent_evaluation_status": row.independent_evaluation_status,
            "independent_evaluator": row.independent_evaluator,
            "promotion_approved": row.promotion_approved,
            "test_metrics": metrics,
        }, {
            "f1": os.environ.get("MLOPS_PROMOTION_MIN_TEST_F1"),
            "roc_auc": os.environ.get("MLOPS_PROMOTION_MIN_TEST_ROC_AUC"),
            "average_precision": os.environ.get("MLOPS_PROMOTION_MIN_TEST_AP"),
        })
        if gate["allowed"]:
            return "promote_model_version"
        logger.warning("Promotion blocked: %s", gate["reasons"])
        return "skip_promotion"

    @task
    def promote_model_version(version):
        """Promote only an independently evaluated and explicitly approved candidate."""
        from google.cloud import bigquery
        project, dataset = required_env("MLOPS_PROJECT_ID"), required_env("MLOPS_DATASET")
        client = bigquery.Client(project=project, location=required_env("MLOPS_LOCATION"))
        minimums = {
            "min_f1": float(required_env("MLOPS_PROMOTION_MIN_TEST_F1")),
            "min_roc_auc": float(required_env("MLOPS_PROMOTION_MIN_TEST_ROC_AUC")),
            "min_ap": float(required_env("MLOPS_PROMOTION_MIN_TEST_AP")),
        }
        if any(value < 0.0 or value > 1.0 for value in minimums.values()):
            raise AirflowFailException("Promotion thresholds must be between 0 and 1")
        query = f"""
        BEGIN TRANSACTION;
        ASSERT (SELECT COUNT(*)=1 FROM `{project}.{dataset}.training_run`
          WHERE run_id=@run_id AND training_status='success'
            AND test_metrics IS NOT NULL AND independent_evaluation_status='success'
            AND independent_evaluator IS NOT NULL AND independent_evaluator!='ml-train-model'
            AND promotion_approved=TRUE
            AND SAFE_CAST(JSON_VALUE(test_metrics, '$.f1') AS FLOAT64) >= @min_f1
            AND SAFE_CAST(JSON_VALUE(test_metrics, '$.roc_auc') AS FLOAT64) >= @min_roc_auc
            AND SAFE_CAST(JSON_VALUE(test_metrics, '$.average_precision') AS FLOAT64) >= @min_ap)
          AS 'Evaluation, criteria, or approval gate failed';
        UPDATE `{project}.{dataset}.model_version`
          SET status='archived' WHERE model_id=@model_id AND status='production';
        UPDATE `{project}.{dataset}.model_version` v
          SET status='production', promotion_approved=TRUE,
            independent_evaluation_status='success',
            independent_evaluator=(SELECT independent_evaluator
              FROM `{project}.{dataset}.training_run` WHERE run_id=@run_id),
            promoted_at=CURRENT_TIMESTAMP()
          WHERE model_version_id=@version_id AND status='candidate';
        ASSERT @@row_count=1 AS 'Candidate version was not promoted';
        COMMIT TRANSACTION;
        """
        params = [
            bigquery.ScalarQueryParameter("run_id", "STRING", version["run_id"]),
            bigquery.ScalarQueryParameter("model_id", "STRING", MODEL["model_id"]),
            bigquery.ScalarQueryParameter("version_id", "STRING", version["model_version_id"]),
            bigquery.ScalarQueryParameter("min_f1", "FLOAT64", minimums["min_f1"]),
            bigquery.ScalarQueryParameter("min_roc_auc", "FLOAT64", minimums["min_roc_auc"]),
            bigquery.ScalarQueryParameter("min_ap", "FLOAT64", minimums["min_ap"]),
        ]
        client.query(query, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
        return version["model_version_id"]

    @task
    def skip_promotion(version):
        logger.info("Keeping %s as a development candidate pending evaluation, criteria, and approval", version["model_version_id"])

    collected = collect_training_results(results)

    selection = select_best_model(collected)

    registration = register_candidate_model(selection)

    promotion_decision(registration)
    version = register_model_version(selection, registration)
    branch = should_promote(version)
    promoted = promote_model_version(version)
    skipped = skip_promotion(version)
    branch >> [promoted, skipped]
    trigger = TriggerDagRunOperator(
        task_id="trigger_boston311_ml_deployment",
        trigger_dag_id="boston311_ml_deployment",
        conf={"model_version_id": "{{ ti.xcom_pull(task_ids='promote_model_version') }}"},
        wait_for_completion=False,
    )
    promoted >> trigger
    registrations >> selection


ml_training_pipeline()
