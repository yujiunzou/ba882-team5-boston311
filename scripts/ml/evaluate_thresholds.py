"""
Evaluate trained Boston 311 models using the validation dataset.

This script does not retrain models or access the held-out test set.
"""

import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from google.cloud import bigquery, bigquery_storage, storage

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ==================================================
# 1. Configuration
# ==================================================

PROJECT_ID = "ba882-team5-project"
DATASET = "boston311_janice_dev"
FEATURE_TABLE = "service_request_features"
BUCKET = "ba882-team5-janice-test-raw"
LOCATION = "us-central1"

FEATURE_COLUMNS = [
    "source_system",
    "opened_month",
    "opened_day_of_week",
    "opened_hour",
    "is_weekend",
    "service_type",
    "service_category",
    "neighborhood_group",
    "report_source",
]

TARGET_COLUMN = "overdue_label"

THRESHOLDS = np.arange(1, 20) / 20

EXPECTED_VALIDATION_ROWS = 25549
EXPECTED_POSITIVE_ROWS = 3887

OUTPUT_DIR = (
    Path.home() / "boston311-ml-results"
)


# ==================================================
# 2. Registered model artifacts
# ==================================================

MODELS = [
    (
        "logistic_regression",
        "new_only",
        "101918e3-71a0-4079-8dca-5cd1cdccf6b2",
    ),
    (
        "logistic_regression",
        "combined",
        "05d888eb-2413-4420-9947-3a063742374f",
    ),
    (
        "random_forest",
        "new_only",
        "ce6dbca5-d756-40ce-9e7f-a661097c1d9c",
    ),
    (
        "random_forest",
        "combined",
        "49559619-c971-46df-989c-c9f3f8f4b881",
    ),
    (
        "gradient_boosting",
        "new_only",
        "f63d5312-39b8-44ae-a2d4-bbfdc26ad9ad",
    ),
    (
        "gradient_boosting",
        "combined",
        "e2e5e42b-93ca-43da-8b50-dc02a42f9520",
    ),
]


# ==================================================
# 3. Load the validation dataset
# ==================================================

def load_validation_dataset():

    client = bigquery.Client(
        project=PROJECT_ID,
        location=LOCATION,
    )

    columns = ", ".join(
        FEATURE_COLUMNS + [TARGET_COLUMN]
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
        AND closed_at < DATETIME '2026-10-01 00:00:00'
    """

    job = client.query(query)

    print(f"BigQuery job ID: {job.job_id}")

    rows = job.result()

    with bigquery_storage.BigQueryReadClient() as read_client:

        dataframe = rows.to_dataframe(
            bqstorage_client=read_client
        )

    X = dataframe[FEATURE_COLUMNS].copy()
    y = dataframe[TARGET_COLUMN].astype(int)

    print(f"Validation records: {len(y):,}")
    print(f"Positive records: {y.sum():,}")
    print(f"Positive rate: {y.mean():.4%}")

    if (
        len(y) != EXPECTED_VALIDATION_ROWS
        or y.sum() != EXPECTED_POSITIVE_ROWS
    ):
        raise ValueError(
            "Validation dataset differs from "
            "the original training experiment."
        )

    return X, y


# ==================================================
# 4. Load a model from GCS
# ==================================================

def load_model(model_type, training_scope, run_id):

    blob_path = (
        f"models/model_type={model_type}/"
        f"training_scope={training_scope}/"
        f"run_id={run_id}/model.joblib"
    )

    client = storage.Client(project=PROJECT_ID)
    bucket = client.bucket(BUCKET)
    blob = bucket.blob(blob_path)

    with tempfile.TemporaryDirectory() as temp_dir:

        local_path = Path(temp_dir) / "model.joblib"

        blob.download_to_filename(str(local_path))

        pipeline = joblib.load(local_path)

    return pipeline


# ==================================================
# 5. Evaluate classification thresholds
# ==================================================

def evaluate_thresholds(
    pipeline,
    X,
    y,
    model_type,
    training_scope,
    run_id,
):

    probabilities = pipeline.predict_proba(X)[:, 1]

    auc = roc_auc_score(y, probabilities)

    avg_precision = average_precision_score(
        y,
        probabilities,
    )

    results = []

    for threshold in THRESHOLDS:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y,
            predictions,
            labels=[0, 1],
        ).ravel()

        results.append({
            "model_type": model_type,
            "training_scope": training_scope,
            "run_id": run_id,
            "threshold": round(float(threshold), 2),

            "validation_records": len(y),

            "roc_auc": auc,
            "average_precision": avg_precision,

            "accuracy": accuracy_score(
                y, predictions
            ),

            "precision": precision_score(
                y, predictions, zero_division=0
            ),

            "recall": recall_score(
                y, predictions, zero_division=0
            ),

            "f1": f1_score(
                y, predictions, zero_division=0
            ),

            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),

            "flagged_requests": int(tp + fp),

            "flagged_rate": float(
                predictions.mean()
            ),
        })

    return results


# ==================================================
# 6. Main evaluation workflow
# ==================================================

def main():

    print("Loading validation dataset...")

    X, y = load_validation_dataset()

    all_results = []

    for model_type, training_scope, run_id in MODELS:

        print(
            f"\nEvaluating: "
            f"{model_type} / {training_scope}"
        )

        pipeline = load_model(
            model_type,
            training_scope,
            run_id,
        )

        results = evaluate_thresholds(
            pipeline,
            X,
            y,
            model_type,
            training_scope,
            run_id,
        )

        all_results.extend(results)

        del pipeline

    dataframe = pd.DataFrame(all_results)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR / "threshold_evaluation.csv"
    )

    dataframe.to_csv(
        output_path,
        index=False,
    )

    display_columns = [
        "model_type",
        "training_scope",
        "threshold",
        "roc_auc",
        "average_precision",
        "precision",
        "recall",
        "f1",
        "flagged_requests",
        "flagged_rate",
    ]

    print("\n===== DEFAULT THRESHOLD RESULTS =====")

    default_results = dataframe[
        dataframe["threshold"] == 0.5
    ]

    print(
        default_results[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n===== BEST GRID F1 PER MODEL =====")

    best_indices = dataframe.groupby(
        ["model_type", "training_scope"]
    )["f1"].idxmax()

    best_models = dataframe.loc[
        best_indices
    ].sort_values(
        "f1",
        ascending=False,
    )

    print(
        best_models[display_columns]
        .round(4)
        .to_string(index=False)
    )

    best_models.to_csv(
        OUTPUT_DIR / "best_thresholds.csv",
        index=False,
    )

    print("\n===== EVALUATION COMPLETE =====")
    print(f"Total experiments: {len(dataframe)}")
    print(f"Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
