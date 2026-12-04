"""
Boston 311 MLOps metadata management.

Provides dataset versioning and training metadata utilities.
"""

import hashlib
import json

import pandas as pd

from training_window import get_split_definition


FINGERPRINT_VERSION = "v1"

SPLIT_DEFINITION = {
    "eligibility": {
        "is_training_eligible": True,
        "is_closed": True,
    },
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
    "training_scope": {
        "combined": ["legacy", "new"],
        "new_only": ["new"],
    },
}


def build_dataset_fingerprint(dataframe, config):
    """
    Generate a deterministic SHA-256 fingerprint from the
    actual training and validation dataset.

    Includes case identifiers, features, labels, split
    membership, and dataset configuration.

    Independent of the original DataFrame row order.
    """

    columns = [
        "service_request_key",
        *config["feature_columns"],
        "overdue_label",
        "dataset_split",
    ]

    missing = set(columns) - set(dataframe.columns)

    if missing:
        raise ValueError(
            f"Missing fingerprint columns: {sorted(missing)}"
        )

    if dataframe.empty:
        raise ValueError(
            "Cannot fingerprint an empty dataset"
        )

    if dataframe["service_request_key"].isna().any():
        raise ValueError(
            "Dataset contains NULL service_request_key"
        )

    if dataframe["service_request_key"].duplicated().any():
        raise ValueError(
            "Dataset contains duplicate service_request_key"
        )

    if set(dataframe["dataset_split"].unique()) != {
        "train",
        "validation",
    }:
        raise ValueError("Unexpected dataset split values")

    fingerprint_config = {
        "fingerprint_version": FINGERPRINT_VERSION,
        "project_id": config["project_id"],
        "feature_dataset": config["feature_dataset"],
        "feature_table": config["feature_table"],
        "feature_set": config["feature_set"],
        "feature_columns": config["feature_columns"],
        "training_scope": config["training_scope"],
        "target_column": "overdue_label",
        "split_definition": get_split_definition(
            config, SPLIT_DEFINITION
        ),
    }

    digest = hashlib.sha256()

    digest.update(
        json.dumps(
            fingerprint_config,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    )

    digest.update(b"\n")

    ordered = dataframe[columns].sort_values(
        "service_request_key",
        kind="stable",
    )

    # Serialize in batches to limit temporary memory usage.
    batch_size = 10000

    for start in range(0, len(ordered), batch_size):

        batch = ordered.iloc[start:start + batch_size]

        serialized = batch.to_json(
            orient="records",
            lines=True,
            force_ascii=True,
            double_precision=15,
        )

        digest.update(serialized.encode("utf-8"))

    return digest.hexdigest()


def build_dataset_id(config, fingerprint):
    """
    Generate a versioned dataset identifier.
    """

    if (
        len(fingerprint) != 64
        or any(c not in "0123456789abcdef" for c in fingerprint)
    ):
        raise ValueError("Invalid SHA-256 fingerprint")

    return (
        f'{config["feature_set"]}_'
        f'{config["training_scope"]}_'
        f'{fingerprint}'
    )


def build_dataset_record(dataframe, config):

    from datetime import datetime, timezone

    fingerprint = build_dataset_fingerprint(
        dataframe, config
    )

    dataset_id = build_dataset_id(
        config, fingerprint
    )

    train = dataframe[
        dataframe["dataset_split"] == "train"
    ]

    validation = dataframe[
        dataframe["dataset_split"] == "validation"
    ]

    for split_name, split_data in [
        ("train", train),
        ("validation", validation),
    ]:

        labels = split_data["overdue_label"]

        if labels.isna().any():
            raise ValueError(
                f"NULL labels found in {split_name}"
            )

        if set(labels.unique()) != {0, 1}:
            raise ValueError(
                f"{split_name} must contain both classes"
            )

    return {
        "dataset_id": dataset_id,
        "dataset_name": (
            f'boston311_{config["feature_set"]}_'
            f'{config["training_scope"]}'
        ),
        "feature_table": (
            f'{config["project_id"]}.'
            f'{config["feature_dataset"]}.'
            f'{config["feature_table"]}'
        ),
        "feature_set": config["feature_set"],
        "feature_columns": config["feature_columns"],
        "target_column": "overdue_label",
        "training_scope": config["training_scope"],
        "split_definition": get_split_definition(
            config, SPLIT_DEFINITION
        ),
        "training_records": int(len(train)),
        "validation_records": int(len(validation)),
        "test_records": None,
        "training_overdue_rate": float(
            train["overdue_label"].mean()
        ),
        "validation_overdue_rate": float(
            validation["overdue_label"].mean()
        ),
        "test_overdue_rate": None,
        "dataset_fingerprint": fingerprint,
        "test_dataset_fingerprint": None,
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "notes": (
            "Automatically generated from training "
            "and validation data. "
            f"Fingerprint version: {FINGERPRINT_VERSION}. "
            "Held-out test data is not included."
        ),
    }


class MetadataRegistry:

    def __init__(self):

        import os
        from google.cloud import bigquery

        self.project_id = os.environ["MLOPS_PROJECT_ID"]
        self.dataset = os.environ["MLOPS_DATASET"]
        self.location = os.environ["MLOPS_LOCATION"]

        # Allow only approved personal and shared registries.
        allowed_datasets = {
            "boston311_janice_mlops",
            "boston311_mlops",
        }

        if (
            self.project_id != "ba882-team5-project"
            or self.dataset not in allowed_datasets
            or self.location != "us-central1"
        ):
            raise ValueError(
                "Metadata registry is restricted to approved resources"
            )

        self.client = bigquery.Client(
            project=self.project_id,
            location=self.location,
        )

    def table_id(self, table_name):

        if table_name not in {
            "dataset",
            "training_run",
            "model",
        }:
            raise ValueError("Unsupported metadata table")

        return (
            f"{self.project_id}."
            f"{self.dataset}."
            f"{table_name}"
        )

    def get_training_run(self, run_id):

        from google.cloud import bigquery

        query = f"""
            SELECT *
            FROM `{self.table_id("training_run")}`
            WHERE run_id = @run_id
        """

        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter(
                    "run_id", "STRING", run_id
                )
            ]
        )

        rows = list(
            self.client.query(
                query,
                job_config=job_config,
                location=self.location,
            ).result()
        )

        if len(rows) > 1:
            raise RuntimeError(
                f"Duplicate training run ID: {run_id}"
            )

        return dict(rows[0]) if rows else None

    def get_dataset(self, dataset_id):

        from google.cloud import bigquery

        query = f"""
            SELECT *
            FROM `{self.table_id("dataset")}`
            WHERE dataset_id = @dataset_id
        """

        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter(
                    "dataset_id", "STRING", dataset_id
                )
            ]
        )

        rows = list(
            self.client.query(
                query,
                job_config=job_config,
                location=self.location,
            ).result()
        )

        if len(rows) > 1:
            raise RuntimeError(
                f"Duplicate dataset ID: {dataset_id}"
            )

        return dict(rows[0]) if rows else None





    def _execute(self, query, parameters):

        from google.cloud import bigquery

        job_config = bigquery.QueryJobConfig(
            query_parameters=parameters,
        )

        job = self.client.query(
            query,
            job_config=job_config,
            location=self.location,
        )

        job.result()

        return job

    def register_training_start(
        self,
        dataset_record,
        config,
        started_at,
    ):

        from datetime import datetime
        from google.cloud import bigquery

        dataset_table = self.table_id("dataset")
        run_table = self.table_id("training_run")

        query = f"""
        BEGIN TRANSACTION;

        ASSERT NOT EXISTS (
            SELECT 1
            FROM `{run_table}`
            WHERE run_id = @run_id
        ) AS 'Training run already exists';

        MERGE `{dataset_table}` AS target

        USING (
            SELECT @dataset_id AS dataset_id
        ) AS source

        ON target.dataset_id = source.dataset_id

        WHEN NOT MATCHED THEN

        INSERT (
            dataset_id,
            dataset_name,
            feature_table,
            feature_set,
            feature_columns,
            target_column,
            training_scope,
            split_definition,
            training_records,
            validation_records,
            training_overdue_rate,
            validation_overdue_rate,
            dataset_fingerprint,
            created_at,
            notes
        )

        VALUES (
            @dataset_id,
            @dataset_name,
            @feature_table,
            @feature_set,
            @feature_columns,
            @target_column,
            @training_scope,
            PARSE_JSON(@split_definition),
            @training_records,
            @validation_records,
            @training_overdue_rate,
            @validation_overdue_rate,
            @dataset_fingerprint,
            @created_at,
            @dataset_notes
        );

        INSERT INTO `{run_table}` (
            run_id,
            dataset_id,
            experiment_id,
            model_type,
            hyperparameters,
            positive_class_weight,
            classification_threshold,
            training_status,
            selection_status,
            started_at,
            registered_at,
            notes
        )

        VALUES (
            @run_id,
            @dataset_id,
            @experiment_id,
            @model_type,
            PARSE_JSON(@hyperparameters),
            @positive_class_weight,
            @classification_threshold,
            'running',
            'not_selected',
            @started_at,
            CURRENT_TIMESTAMP(),
            'Automatically registered training run'
        );

        COMMIT TRANSACTION;
        """

        values = {
            "dataset_id": (
                "STRING", dataset_record["dataset_id"]
            ),
            "dataset_name": (
                "STRING", dataset_record["dataset_name"]
            ),
            "feature_table": (
                "STRING", dataset_record["feature_table"]
            ),
            "feature_set": (
                "STRING", dataset_record["feature_set"]
            ),
            "target_column": (
                "STRING", dataset_record["target_column"]
            ),
            "training_scope": (
                "STRING", dataset_record["training_scope"]
            ),
            "split_definition": (
                "STRING",
                json.dumps(dataset_record["split_definition"]),
            ),
            "training_records": (
                "INT64", dataset_record["training_records"]
            ),
            "validation_records": (
                "INT64", dataset_record["validation_records"]
            ),
            "training_overdue_rate": (
                "FLOAT64",
                dataset_record["training_overdue_rate"],
            ),
            "validation_overdue_rate": (
                "FLOAT64",
                dataset_record["validation_overdue_rate"],
            ),
            "dataset_fingerprint": (
                "STRING",
                dataset_record["dataset_fingerprint"],
            ),
            "created_at": (
                "TIMESTAMP",
                datetime.fromisoformat(
                    dataset_record["created_at"]
                ),
            ),
            "dataset_notes": (
                "STRING", dataset_record["notes"]
            ),
            "run_id": (
                "STRING", config["run_id"]
            ),
            "experiment_id": (
                "STRING", config.get("experiment_id")
            ),
            "model_type": (
                "STRING", config["model_type"]
            ),
            "hyperparameters": (
                "STRING",
                json.dumps(
                    config["hyperparameters"],
                    allow_nan=False,
                ),
            ),
            "positive_class_weight": (
                "FLOAT64",
                config["positive_class_weight"],
            ),
            "classification_threshold": (
                "FLOAT64",
                config.get("classification_threshold", 0.5),
            ),
            "started_at": (
                "TIMESTAMP", started_at
            ),
        }

        parameters = [
            bigquery.ScalarQueryParameter(
                name, data_type, value
            )
            for name, (data_type, value)
            in values.items()
        ]

        parameters.append(
            bigquery.ArrayQueryParameter(
                "feature_columns",
                "STRING",
                dataset_record["feature_columns"],
            )
        )

        return self._execute(query, parameters)

    def register_training_success(
        self,
        run_id,
        metrics,
        artifact_uri,
    ):

        from google.cloud import bigquery

        query = f"""
        UPDATE `{self.table_id("training_run")}`

        SET
            training_status = 'success',
            validation_metrics = PARSE_JSON(@metrics),
            artifact_uri = @artifact_uri,
            completed_at = CURRENT_TIMESTAMP(),
            error_message = NULL

        WHERE run_id = @run_id
          AND training_status = 'running'
        """

        parameters = [
            bigquery.ScalarQueryParameter(
                "run_id", "STRING", run_id
            ),
            bigquery.ScalarQueryParameter(
                "metrics",
                "STRING",
                json.dumps(metrics, allow_nan=False),
            ),
            bigquery.ScalarQueryParameter(
                "artifact_uri", "STRING", artifact_uri
            ),
        ]

        job = self._execute(query, parameters)

        if job.num_dml_affected_rows != 1:
            raise RuntimeError(
                "Expected exactly one running training run"
            )

        return job

    def register_training_failure(
        self,
        run_id,
        error_message,
    ):

        from google.cloud import bigquery

        query = f"""
        UPDATE `{self.table_id("training_run")}`

        SET
            training_status = 'failed',
            completed_at = CURRENT_TIMESTAMP(),
            error_message = @error_message

        WHERE run_id = @run_id
          AND training_status = 'running'
        """

        parameters = [
            bigquery.ScalarQueryParameter(
                "run_id", "STRING", run_id
            ),
            bigquery.ScalarQueryParameter(
                "error_message",
                "STRING",
                str(error_message)[:2000],
            ),
        ]

        job = self._execute(query, parameters)

        if job.num_dml_affected_rows != 1:
            raise RuntimeError(
                "Expected exactly one running training run"
            )

        return job
