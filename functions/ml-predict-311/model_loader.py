import io
import math
import os
import re

import joblib
from google.cloud import bigquery, storage


MODEL_ID = "boston311_overdue_prediction"


def get_model_metadata():
    project = os.environ["MLOPS_PROJECT_ID"]
    dataset = os.environ["MLOPS_DATASET"]
    location = os.environ.get("MLOPS_LOCATION", "us-central1")
    mode = os.environ.get("PREDICTION_MODE", "development")

    if not re.fullmatch(r"[A-Za-z0-9-]+", project):
        raise ValueError("Invalid project ID")

    if not re.fullmatch(r"[A-Za-z0-9_]+", dataset):
        raise ValueError("Invalid dataset ID")

    client = bigquery.Client(
        project=project,
        location=location
    )

    prefix = f"{project}.{dataset}"

    query = f"""
        SELECT
            mv.model_version_id,
            mv.status,
            mv.artifact_path,
            tr.run_id,
            tr.model_type,
            tr.classification_threshold,
            ds.feature_set,
            ds.feature_table,
            ds.feature_columns
        FROM `{prefix}.model_version` mv
        JOIN `{prefix}.training_run` tr
            ON mv.training_run_id = tr.run_id
        JOIN `{prefix}.dataset` ds
            ON tr.dataset_id = ds.dataset_id
    """

    parameters = [
        bigquery.ScalarQueryParameter(
            "model_id", "STRING", MODEL_ID
        )
    ]

    if mode == "development":
        query += """
            WHERE mv.model_id = @model_id
              AND mv.model_version_id = @version_id
              AND mv.status = 'candidate'
              AND tr.training_status = 'success'
        """

        parameters.append(
            bigquery.ScalarQueryParameter(
                "version_id",
                "STRING",
                os.environ["PREDICTION_MODEL_VERSION_ID"]
            )
        )

    elif mode == "production":
        query += f"""
            JOIN `{prefix}.deployment` dep
                ON mv.model_version_id = dep.model_version_id
            WHERE mv.model_id = @model_id
              AND mv.status = 'production'
              AND mv.promotion_approved = TRUE
              AND tr.training_status = 'success'
              AND dep.status = 'active'
              AND dep.traffic_split = 1.0
        """

    else:
        raise ValueError("Unsupported prediction mode")

    job_config = bigquery.QueryJobConfig(
        query_parameters=parameters
    )

    rows = list(
        client.query(
            query,
            job_config=job_config
        ).result()
    )

    if len(rows) != 1:
        raise RuntimeError(
            f"Expected exactly one model, found {len(rows)}"
        )

    metadata = dict(rows[0])

    threshold = float(metadata["classification_threshold"])

    if not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("Invalid classification threshold")

    metadata["classification_threshold"] = threshold

    return metadata


def load_model(metadata):
    artifact_path = metadata["artifact_path"]
    allowed_bucket = os.environ["ML_ARTIFACT_BUCKET"]

    if not artifact_path.startswith("gs://"):
        raise ValueError("Invalid model artifact URI")

    bucket_name, blob_name = (
        artifact_path[5:].split("/", 1)
    )

    if bucket_name != allowed_bucket:
        raise ValueError("Artifact bucket is not allowed")

    if not blob_name.startswith("models/"):
        raise ValueError("Invalid model artifact path")

    client = storage.Client()

    blob = client.bucket(bucket_name).blob(blob_name)

    model_bytes = io.BytesIO()

    blob.download_to_file(model_bytes)

    model_bytes.seek(0)

    pipeline = joblib.load(model_bytes)

    expected_features = list(metadata["feature_columns"])
    actual_features = list(pipeline.feature_names_in_)

    if expected_features != actual_features:
        raise ValueError("Model feature contract mismatch")

    if not hasattr(pipeline, "predict_proba"):
        raise ValueError("Model does not support predict_proba")

    if list(pipeline.classes_) != [0, 1]:
        raise ValueError("Unexpected model classes")

    return pipeline


# In-memory cache for the currently loaded model.
from threading import Lock

_model_cache = {}
_model_cache_lock = Lock()


def load_cached_model(metadata):
    cache_key = (
        metadata["model_version_id"],
        metadata["artifact_path"],
        tuple(metadata["feature_columns"])
    )

    with _model_cache_lock:
        if cache_key in _model_cache:
            print("Model cache hit:", metadata["model_version_id"])
            return _model_cache[cache_key]

        print("Model cache miss:", metadata["model_version_id"])

        pipeline = load_model(metadata)

        _model_cache.clear()
        _model_cache[cache_key] = pipeline

        return pipeline
