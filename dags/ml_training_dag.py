"""
Boston 311 ML Training Pipeline.

Orchestrates authenticated Cloud Function training
using Airflow dynamic task mapping.

Model selection and promotion are handled separately.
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
        max_active_tis_per_dag=1,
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

    configs = generate_training_configs()

    results = train_model.expand(
        config=configs,
    )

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

    collected = collect_training_results(results)

    selection = select_best_model(collected)

    registration = register_candidate_model(selection)

    promotion_decision(registration)


ml_training_pipeline()
