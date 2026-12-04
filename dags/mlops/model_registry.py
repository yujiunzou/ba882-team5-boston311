"""
Boston 311 candidate model registry.

Registers selected models without activating them.
Production promotion is blocked pending independent evaluation
and an approved deployment policy.
"""

import json
import os

from google.cloud import bigquery, storage


MODEL_NAME = "boston311_overdue_prediction"


def normalize_json(value):

    if isinstance(value, str):
        return json.loads(value)

    return value


class ModelRegistry:

    def __init__(self):

        self.project = os.environ["MLOPS_PROJECT_ID"]
        self.dataset = os.environ["MLOPS_DATASET"]
        self.location = os.environ["MLOPS_LOCATION"]
        self.bucket = os.environ["ML_ARTIFACT_BUCKET"]

        # Allow only approved dataset and bucket combinations.
        allowed_environments = {
            (
                "boston311_janice_mlops",
                "ba882-team5-janice-test-raw",
            ),
            (
                "boston311_mlops",
                "ba882-team5-boston311-ml-artifacts",
            ),
        }

        if (
            self.project != "ba882-team5-project"
            or self.location != "us-central1"
            or (self.dataset, self.bucket) not in allowed_environments
        ):
            raise ValueError(
                "Model registry is restricted to approved resources"
            )

        self.bq = bigquery.Client(
            project=self.project,
            location=self.location,
        )

        self.storage = storage.Client(
            project=self.project,
        )

    def table(self, name):

        if name not in {"dataset", "training_run", "model"}:
            raise ValueError("Unsupported metadata table")

        return f"`{self.project}.{self.dataset}.{name}`"

    def get_training_run(self, run_id):

        query = f"""
        SELECT
            r.*,
            d.feature_set,
            d.feature_columns,
            d.dataset_fingerprint
        FROM {self.table("training_run")} r
        JOIN {self.table("dataset")} d
        USING (dataset_id)
        WHERE r.run_id = @run_id
        """

        config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter(
                    "run_id", "STRING", run_id
                )
            ]
        )

        rows = list(
            self.bq.query(
                query,
                job_config=config,
            ).result()
        )

        if len(rows) != 1:
            raise ValueError(
                f"Expected one training run: {run_id}"
            )

        return dict(rows[0])

    def verify_artifact(self, artifact_uri):

        prefix = f"gs://{self.bucket}/models/"

        if not artifact_uri.startswith(prefix):
            raise ValueError("Artifact URI is not allowed")

        object_name = artifact_uri.split("/", 3)[3]

        blob = self.storage.bucket(
            self.bucket
        ).blob(object_name)

        blob.reload()

        if not blob.size or blob.size <= 0:
            raise ValueError("Model artifact is empty")

        return {
            "artifact_uri": artifact_uri,
            "size": blob.size,
            "generation": str(blob.generation),
        }

    def evaluate_promotion(self, run):

        test_metrics = normalize_json(
            run.get("test_metrics")
        )

        if not test_metrics:

            return {
                "promotion_eligible": False,
                "promotion_reason": (
                    "Independent held-out test evaluation "
                    "is missing for this training run. "
                    "Development candidate only."
                ),
            }

        return {
            "promotion_eligible": False,
            "promotion_reason": (
                "Held-out test metrics exist, but production "
                "performance criteria and deployment approval "
                "have not been established."
            ),
        }

    def prepare_candidate(self, selection):

        selected = selection["selected_model"]
        run_id = selection["selected_run_id"]

        if selected["run_id"] != run_id:
            raise ValueError("Selected run ID mismatch")

        run = self.get_training_run(run_id)

        if run["training_status"] != "success":
            raise ValueError("Training run was not successful")

        for field in (
            "dataset_id",
            "dataset_fingerprint",
            "model_type",
            "feature_set",
            "artifact_uri",
            "classification_threshold",
        ):
            if selected[field] != run[field]:
                raise ValueError(
                    f"Registry mismatch: {field}"
                )

        if list(selected["feature_columns"]) != list(
            run["feature_columns"]
        ):
            raise ValueError("Feature columns mismatch")

        if selected["metrics"] != normalize_json(
            run["validation_metrics"]
        ):
            raise ValueError("Validation metrics mismatch")

        artifact = self.verify_artifact(
            run["artifact_uri"]
        )

        promotion = self.evaluate_promotion(run)

        return {
            "model_id": f"{MODEL_NAME}_{run_id}",
            "model_name": MODEL_NAME,
            "model_version": f"run-{run_id}",
            "run_id": run_id,
            "model_type": run["model_type"],
            "feature_set": run["feature_set"],
            "feature_columns": list(run["feature_columns"]),
            "artifact_uri": run["artifact_uri"],
            "classification_threshold": run[
                "classification_threshold"
            ],
            "model_status": "candidate",
            "deployment_environment": "development",
            "promotion_eligible": promotion[
                "promotion_eligible"
            ],
            "promotion_reason": promotion[
                "promotion_reason"
            ],
            "traffic_weight": 0.0,
            "notes": json.dumps({
                "selection_policy_version": selection[
                    "selection_policy_version"
                ],
                "selection_reason": selection[
                    "selection_reason"
                ],
                "primary_metric": selection.get(
                    "primary_metric", "f1"
                ),
                "secondary_metrics": selection.get(
                    "secondary_metrics",
                    ["average_precision", "roc_auc"],
                ),
                "candidate_count": selection.get(
                    "candidate_count",
                    len(selection["rankings"]),
                ),
                "rankings": selection["rankings"],
                "artifact_generation": artifact["generation"],
                "artifact_size": artifact["size"],
            }),
        }

    def register_candidate(self, candidate, execute=False):

        if (
            candidate["model_status"] != "candidate"
            or candidate["promotion_eligible"] is not False
            or candidate["traffic_weight"] != 0.0
            or candidate["deployment_environment"] != "development"
        ):
            raise ValueError("Unsafe candidate configuration")

        parameters = []

        for name, value in candidate.items():

            if name == "feature_columns":
                parameters.append(
                    bigquery.ArrayQueryParameter(
                        name, "STRING", value
                    )
                )
                continue

            if type(value) is bool:
                field_type = "BOOL"
            elif type(value) is float:
                field_type = "FLOAT64"
            else:
                field_type = "STRING"

            parameters.append(
                bigquery.ScalarQueryParameter(
                    name, field_type, value
                )
            )

        columns = list(candidate.keys())

        insert_columns = ", ".join(
            columns + ["registered_at"]
        )

        insert_values = ", ".join(
            [f"@{name}" for name in columns]
            + ["CURRENT_TIMESTAMP()"]
        )

        query = f"""
        BEGIN TRANSACTION;

        ASSERT (
            SELECT COUNT(*) = 1
            FROM {self.table("training_run")}
            WHERE run_id = @run_id
              AND training_status = 'success'
              AND selection_status IN (
                  'not_selected',
                  'selected_candidate'
              )
              AND artifact_uri = @artifact_uri
              AND model_type = @model_type
              AND classification_threshold = @classification_threshold
        ) AS 'Invalid training run';

        ASSERT (
            SELECT COUNT(*) <= 1
            FROM {self.table("model")}
            WHERE model_id = @model_id
        ) AS 'Duplicate model ID';

        ASSERT NOT EXISTS (
            SELECT 1
            FROM {self.table("model")}
            WHERE model_id = @model_id
              AND (
                  run_id IS DISTINCT FROM @run_id
                  OR artifact_uri IS DISTINCT FROM @artifact_uri
                  OR model_type IS DISTINCT FROM @model_type
                  OR classification_threshold
                     IS DISTINCT FROM @classification_threshold
              )
        ) AS 'Existing model identity mismatch';

        MERGE {self.table("model")} AS target
        USING (
            SELECT @model_id AS model_id
        ) AS source
        ON target.model_id = source.model_id

        WHEN NOT MATCHED THEN
            INSERT ({insert_columns})
            VALUES ({insert_values});

        UPDATE {self.table("training_run")}
        SET selection_status = 'selected_candidate'
        WHERE run_id = @run_id
          AND selection_status = 'not_selected';

        COMMIT TRANSACTION;
        """

        config = bigquery.QueryJobConfig(
            query_parameters=parameters,
            dry_run=not execute,
            use_query_cache=False,
        )

        job = self.bq.query(
            query,
            job_config=config,
        )

        if execute:
            job.result()

        return {
            "model_id": candidate["model_id"],
            "run_id": candidate["run_id"],
            "executed": execute,
            "promotion_eligible": candidate[
                "promotion_eligible"
            ],
            "promotion_reason": candidate[
                "promotion_reason"
            ],
        }
