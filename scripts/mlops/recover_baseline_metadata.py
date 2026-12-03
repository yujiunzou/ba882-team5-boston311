"""
Recover metadata for historical baseline models.

This script reads existing GCS model artifacts and evaluation
results without retraining models or modifying BigQuery.
"""

import json
import tempfile
from pathlib import Path

import joblib
import pandas as pd

from google.cloud import storage


PROJECT_ID = "ba882-team5-project"

RESULTS_DIR = Path.home() / "boston311-ml-results"

OUTPUT_DIR = RESULTS_DIR / "reconstructed_metadata"

ALLOWED_BUCKET = "ba882-team5-janice-test-raw"

EXPECTED_FEATURES = [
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

EXPECTED_MODEL_CLASSES = {
    "logistic_regression": "LogisticRegression",
    "random_forest": "RandomForestClassifier",
    "gradient_boosting": "GradientBoostingClassifier",
}

METRIC_COLUMNS = [
    "roc_auc",
    "average_precision",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "flagged_rate",
    "true_negative",
    "false_positive",
    "false_negative",
    "true_positive",
]


def load_model(client, artifact_uri):

    prefix = f"gs://{ALLOWED_BUCKET}/"

    if not artifact_uri.startswith(prefix):
        raise ValueError(
            f"Unexpected artifact location: {artifact_uri}"
        )

    blob_name = artifact_uri[len(prefix):]

    if not (
        blob_name.startswith("models/")
        and blob_name.endswith("/model.joblib")
    ):
        raise ValueError("Invalid model artifact path")

    bucket = client.bucket(ALLOWED_BUCKET)
    blob = bucket.blob(blob_name)

    blob.reload()

    with tempfile.TemporaryDirectory() as temp_dir:

        local_path = Path(temp_dir) / "model.joblib"

        blob.download_to_filename(
            str(local_path),
            if_generation_match=int(blob.generation),
        )

        pipeline = joblib.load(local_path)

    artifact_metadata = {
        "generation": str(blob.generation),
        "size_bytes": int(blob.size),
        "artifact_created_at": (
            blob.time_created.isoformat()
            if blob.time_created
            else None
        ),
    }

    return pipeline, artifact_metadata


def extract_metrics(row):

    metrics = {}

    for key in METRIC_COLUMNS:

        if key not in row or pd.isna(row[key]):
            continue

        if key in [
            "true_negative",
            "false_positive",
            "false_negative",
            "true_positive",
        ]:
            metrics[key] = int(row[key])
        else:
            metrics[key] = float(row[key])

    return metrics


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    inventory = pd.read_csv(
        RESULTS_DIR / "historical_run_inventory.csv"
    )

    baseline = inventory[
        inventory["metadata_source"]
        == "reconstructed_from_evaluation"
    ]

    assert len(baseline) == 6
    assert baseline["run_id"].is_unique

    default_evaluations = pd.read_csv(
        RESULTS_DIR / "threshold_evaluation.csv"
    )

    client = storage.Client(
        project=PROJECT_ID
    )

    for record in baseline.to_dict("records"):

        run_id = record["run_id"]
        model_type = record["model_type"]

        print("\n" + "=" * 60)
        print("Recovering:", run_id)
        print("Model:", model_type)
        print("Scope:", record["training_scope"])

        pipeline, artifact_metadata = load_model(
            client,
            record["artifact_uri"],
        )

        model = pipeline.named_steps["model"]

        assert type(model).__name__ == (
            EXPECTED_MODEL_CLASSES[model_type]
        )

        feature_columns = list(
            pipeline.feature_names_in_
        )

        assert feature_columns == EXPECTED_FEATURES

        assert list(pipeline.classes_) == [0, 1]

        hyperparameters = model.get_params(
            deep=False
        )

        default_rows = default_evaluations[
            (default_evaluations["run_id"] == run_id)
            & (default_evaluations["threshold"] == 0.50)
        ]

        assert len(default_rows) == 1

        default_row = default_rows.iloc[0]

        optimized_evaluations = pd.read_csv(
            RESULTS_DIR / record["evaluation_file"]
        )

        optimized_rows = optimized_evaluations[
            optimized_evaluations["run_id"] == run_id
        ]

        assert len(optimized_rows) == 1

        optimized_row = optimized_rows.iloc[0]

        assert abs(
            float(optimized_row["threshold"])
            - float(record["optimized_threshold"])
        ) < 1e-8

        assert int(default_row["validation_records"]) == 25549
        assert int(optimized_row["validation_records"]) == 25549

        metadata = {
            "run_id": run_id,
            "status": "success",
            "metadata_source": "reconstructed",
            "model_type": model_type,
            "training_scope": record["training_scope"],
            "feature_set": "v1",
            "feature_columns": feature_columns,
            "feature_count": len(feature_columns),
            "hyperparameters": hyperparameters,
            "artifact_uri": record["artifact_uri"],
            "artifact_metadata": artifact_metadata,
            "validation_records": int(
                default_row["validation_records"]
            ),
            "default_threshold": 0.50,
            "metrics": extract_metrics(default_row),
            "optimized_threshold": float(
                optimized_row["threshold"]
            ),
            "optimized_metrics": extract_metrics(
                optimized_row
            ),
            "training_records": None,
            "training_overdue_rate": None,
            "positive_class_weight": None,
            "started_at": None,
            "completed_at": None,
            "notes": (
                "Recovered from existing model artifact "
                "and evaluation CSV files. Original training "
                "JSON is unavailable."
            ),
        }

        output_path = (
            OUTPUT_DIR / f"{run_id}.json"
        )

        output_path.write_text(
            json.dumps(
                metadata,
                indent=2,
                allow_nan=False,
            )
        )

        print("Features:", feature_columns)
        print("Hyperparameters:", hyperparameters)
        print("Default F1:", metadata["metrics"]["f1"])
        print(
            "Optimized F1:",
            metadata["optimized_metrics"]["f1"],
        )
        print("Saved:", output_path)
        print("PASS:", run_id)

    print("\nPASS: Six baseline metadata records recovered")


if __name__ == "__main__":
    main()
