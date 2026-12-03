"""
Compare Boston 311 Gradient Boosting feature sets.

Reuses trained model artifacts and the original
validation threshold evaluation logic.

Does not retrain models or access the held-out test set.
"""

import json
import tempfile
from pathlib import Path

import joblib
import pandas as pd
import numpy as np
import evaluate_thresholds as threshold_utils

from google.cloud import bigquery, bigquery_storage, storage

from evaluate_thresholds import (
    PROJECT_ID,
    DATASET,
    BUCKET,
    LOCATION,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    OUTPUT_DIR,
    EXPECTED_VALIDATION_ROWS,
    EXPECTED_POSITIVE_ROWS,
    evaluate_thresholds,
)


# ==================================================
# 1. Feature configuration
# ==================================================

FEATURE_SETS = {
    "v1": FEATURE_COLUMNS.copy(),

    "v2_a": FEATURE_COLUMNS + [
        "zip_code",
        "city_council_district",
        "weekday_hour",
    ],

    "v2_b": FEATURE_COLUMNS + [
        "zip_code",
        "city_council_district",
        "weekday_hour",
        "department",
    ],

    "v2_c": FEATURE_COLUMNS + [
        "zip_code",
        "city_council_district",
        "weekday_hour",
        "department",
        "sla_hours",
    ],
}

threshold_utils.THRESHOLDS = np.arange(1, 100) / 100

FEATURE_TABLE = "service_request_features_v2"

MODEL_TYPE = "gradient_boosting"
TRAINING_SCOPE = "combined"

BASELINE_RUN_ID = (
    "e2e5e42b-93ca-43da-8b50-dc02a42f9520"
)


# ==================================================
# 2. Load model metadata
# ==================================================

def load_model_registry():

    models = [{
        "feature_set": "v1",
        "run_id": BASELINE_RUN_ID,
        "feature_columns": FEATURE_SETS["v1"],
        "artifact_uri": (
            f"gs://{BUCKET}/models/"
            f"model_type={MODEL_TYPE}/"
            f"training_scope={TRAINING_SCOPE}/"
            f"run_id={BASELINE_RUN_ID}/"
            "model.joblib"
        ),
    }]

    for feature_set in ["v2_a", "v2_b", "v2_c"]:

        path = OUTPUT_DIR / f"{feature_set}_training.json"

        metadata = json.loads(path.read_text())

        assert metadata["status"] == "success"
        assert metadata["model_type"] == MODEL_TYPE
        assert metadata["training_scope"] == TRAINING_SCOPE
        assert metadata["feature_set"] == feature_set
        assert metadata["feature_table"] == FEATURE_TABLE
        assert metadata["training_records"] == 503652
        assert metadata["validation_records"] == 25549

        assert (
            metadata["feature_columns"]
            == FEATURE_SETS[feature_set]
        )

        models.append(metadata)

    return models


# ==================================================
# 3. Load shared validation dataset
# ==================================================

def load_validation_dataset():

    client = bigquery.Client(
        project=PROJECT_ID,
        location=LOCATION,
    )

    columns = ", ".join(
        FEATURE_SETS["v2_c"] + [TARGET_COLUMN]
    )

    query = f"""
        SELECT
            {columns}
        FROM
            `{PROJECT_ID}.{DATASET}.{FEATURE_TABLE}`
        WHERE
            is_training_eligible = TRUE
            AND is_closed = TRUE
            AND source_system = 'new'
            AND opened_date >= DATE '2026-07-01'
            AND opened_date < DATE '2026-09-01'
            AND closed_at <
                DATETIME '2026-10-01 00:00:00'
    """

    job = client.query(query)

    print("BigQuery job ID:", job.job_id)

    rows = job.result()

    with bigquery_storage.BigQueryReadClient() as read_client:

        dataframe = rows.to_dataframe(
            bqstorage_client=read_client
        )

    y = dataframe[TARGET_COLUMN].astype(int)

    if (
        len(y) != EXPECTED_VALIDATION_ROWS
        or y.sum() != EXPECTED_POSITIVE_ROWS
    ):
        raise ValueError(
            "Validation dataset differs from "
            "the original experiments."
        )

    print(f"Validation records: {len(y):,}")
    print(f"Positive records: {y.sum():,}")
    print(f"Positive rate: {y.mean():.4%}")

    return dataframe, y


# ==================================================
# 4. Download trained model artifact
# ==================================================

def load_model(artifact_uri):

    prefix = f"gs://{BUCKET}/"

    if not artifact_uri.startswith(prefix):
        raise ValueError("Model bucket not allowed")

    blob_path = artifact_uri[len(prefix):]

    if (
        not blob_path.startswith("models/")
        or not blob_path.endswith("/model.joblib")
    ):
        raise ValueError("Invalid model artifact path")

    client = storage.Client(project=PROJECT_ID)

    blob = client.bucket(BUCKET).blob(blob_path)

    with tempfile.TemporaryDirectory() as temp_dir:

        local_path = Path(temp_dir) / "model.joblib"

        blob.download_to_filename(str(local_path))

        pipeline = joblib.load(local_path)

    return pipeline


# ==================================================
# 5. Reuse existing threshold evaluation
# ==================================================

def main():

    models = load_model_registry()

    print("Loading shared validation dataset...")

    dataframe, y = load_validation_dataset()

    all_results = []

    for metadata in models:

        feature_set = metadata["feature_set"]
        feature_columns = metadata["feature_columns"]

        print(f"\nEvaluating: {feature_set}")
        print(f"Feature count: {len(feature_columns)}")
        print("Run ID:", metadata["run_id"])

        X = dataframe[feature_columns].copy()

        pipeline = load_model(metadata["artifact_uri"])

        assert list(pipeline.feature_names_in_) == feature_columns

        assert list(pipeline.classes_) == [0, 1]

        results = evaluate_thresholds(
            pipeline,
            X,
            y,
            MODEL_TYPE,
            TRAINING_SCOPE,
            metadata["run_id"],
        )

        for result in results:

            result["feature_set"] = feature_set
            result["feature_count"] = len(feature_columns)
            result["artifact_uri"] = metadata["artifact_uri"]

        all_results.extend(results)

        print(f"Completed {len(results)} thresholds.")

        del pipeline

    results_df = pd.DataFrame(all_results)

    assert len(results_df) == 396

    # Confirm baseline metrics reproduce the prior evaluation.

    baseline = results_df[
        (results_df["feature_set"] == "v1")
        & (results_df["threshold"] == 0.20)
    ].iloc[0]

    assert np.isclose(
        baseline["roc_auc"],
        0.766093,
        atol=0.0001,
    )

    assert np.isclose(
        baseline["f1"],
        0.5363,
        atol=0.0001,
    )

    print("\nPASS: Original V1 baseline reproduced.")

    # Confirm V2 model metrics reproduce training responses.

    for metadata in models[1:]:

        default = results_df[
            (results_df["feature_set"] == metadata["feature_set"])
            & (results_df["threshold"] == 0.50)
        ].iloc[0]

        for metric in [
            "roc_auc",
            "average_precision",
            "accuracy",
            "precision",
            "recall",
            "f1",
        ]:

            assert np.isclose(
                default[metric],
                metadata["metrics"][metric],
                atol=1e-6,
            ), f"Metric mismatch: {metadata['feature_set']} {metric}"

    print("PASS: V2 training metrics reproduced.")

    display_columns = [
        "feature_set",
        "feature_count",
        "threshold",
        "roc_auc",
        "average_precision",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "flagged_requests",
        "flagged_rate",
    ]

    print("\n===== DEFAULT THRESHOLD RESULTS =====")

    default_results = results_df[
        results_df["threshold"] == 0.50
    ]

    print(
        default_results[display_columns]
        .round(4)
        .to_string(index=False)
    )

    best_indices = results_df.groupby(
        "feature_set"
    )["f1"].idxmax()

    best_results = results_df.loc[
        best_indices
    ].sort_values(
        "f1",
        ascending=False,
    )

    print("\n===== BEST THRESHOLD PER FEATURE SET =====")

    print(
        best_results[display_columns]
        .round(4)
        .to_string(index=False)
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        OUTPUT_DIR / "feature_set_fine_threshold_evaluation.csv",
        index=False,
    )

    best_results.to_csv(
        OUTPUT_DIR / "best_feature_sets_fine.csv",
        index=False,
    )

    print("\n===== FEATURE SET EVALUATION COMPLETE =====")
    print("Total combinations:", len(results_df))
    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
