"""
Consolidate historical training metadata and evaluation results.

This script prepares registration data without modifying BigQuery.
"""

import json
from pathlib import Path

import pandas as pd


RESULTS_DIR = Path.home() / "boston311-ml-results"

RECONSTRUCTED_DIR = RESULTS_DIR / "reconstructed_metadata"

OUTPUT_PATH = RESULTS_DIR / "consolidated_training_runs.json"

EXPECTED_RUNS = 22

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

INTEGER_METRICS = {
    "true_negative",
    "false_positive",
    "false_negative",
    "true_positive",
}


# ==================================================
# 1. Load JSON metadata
# ==================================================

def load_metadata():

    metadata = {}

    original_paths = sorted(
        RESULTS_DIR.glob("*_training.json")
    )

    reconstructed_paths = sorted(
        RECONSTRUCTED_DIR.glob("*.json")
    )

    assert len(original_paths) == 16
    assert len(reconstructed_paths) == 6

    sources = [
        (original_paths, "original"),
        (reconstructed_paths, "reconstructed"),
    ]

    for paths, source in sources:

        for path in paths:

            data = json.loads(path.read_text())

            run_id = data["run_id"]

            assert data["status"] == "success"

            if run_id in metadata:
                raise ValueError(
                    f"Duplicate run ID: {run_id}"
                )

            metadata[run_id] = {
                **data,
                "metadata_source": source,
                "metadata_filename": path.name,
            }

    assert len(metadata) == EXPECTED_RUNS

    return metadata


# ==================================================
# 2. Extract evaluation metrics
# ==================================================

def extract_metrics(row):

    metrics = {}

    for key in METRIC_COLUMNS:

        if key not in row or pd.isna(row[key]):
            continue

        if key in INTEGER_METRICS:
            metrics[key] = int(row[key])
        else:
            metrics[key] = float(row[key])

    return metrics


# ==================================================
# 3. Load optimized evaluation results
# ==================================================

def load_evaluation(record):

    path = (
        RESULTS_DIR / record["evaluation_file"]
    )

    df = pd.read_csv(path)

    rows = df[
        df["run_id"] == record["run_id"]
    ]

    assert len(rows) == 1

    row = rows.iloc[0]

    assert row["model_type"] == record["model_type"]

    assert (
        row["training_scope"]
        == record["training_scope"]
    )

    assert abs(
        float(row["threshold"])
        - float(record["optimized_threshold"])
    ) < 1e-8

    return {
        "classification_threshold": float(
            row["threshold"]
        ),
        "validation_metrics": extract_metrics(row),
    }


# ==================================================
# 4. Consolidate all historical runs
# ==================================================

def main():

    inventory = pd.read_csv(
        RESULTS_DIR / "historical_run_inventory.csv"
    )

    metadata = load_metadata()

    final_config = json.loads(
        (RESULTS_DIR / "final_model_config.json").read_text()
    )

    final_test = json.loads(
        (RESULTS_DIR / "final_test_evaluation.json").read_text()
    )

    selected_run_id = final_config["run_id"]

    assert final_config["selection_status"] == "frozen"

    assert final_test["run_id"] == selected_run_id

    assert (
        final_test["classification_threshold"]
        == final_config["classification_threshold"]
    )

    assert len(inventory) == EXPECTED_RUNS
    assert inventory["run_id"].is_unique

    assert set(inventory["run_id"]) == set(metadata)

    records = []

    for record in inventory.to_dict("records"):

        run_id = record["run_id"]

        training = metadata[run_id]

        evaluation = load_evaluation(record)

        assert (
            training["artifact_uri"]
            == record["artifact_uri"]
        )

        assert (
            training["model_type"]
            == record["model_type"]
        )

        assert (
            training["training_scope"]
            == record["training_scope"]
        )

        assert (
            training["feature_set"]
            == record["feature_set"]
        )

        selected = run_id == selected_run_id

        if selected:

            assert (
                evaluation["classification_threshold"]
                == final_config["classification_threshold"]
            )

            assert (
                training["positive_class_weight"]
                == final_config["positive_class_weight"]
            )

            assert (
                training["feature_columns"]
                == final_config["feature_columns"]
            )

            for key, value in final_config[
                "validation_metrics"
            ].items():

                assert abs(
                    evaluation["validation_metrics"][key]
                    - value
                ) < 1e-8

        experiment_id = (
            Path(training["metadata_filename"])
            .stem
            .removesuffix("_training")
        )

        if training["metadata_source"] == "reconstructed":

            experiment_id = (
                f"baseline_{record['training_scope']}_"
                f"{record['model_type']}"
            )

        records.append({

            "run_id": run_id,

            "experiment_id": experiment_id,

            "experiment_group": record["experiment_group"],

            "model_type": training["model_type"],

            "training_scope": training["training_scope"],

            "feature_set": training["feature_set"],

            "feature_columns": training["feature_columns"],

            "feature_table": training.get("feature_table"),

            "hyperparameters": training.get("hyperparameters"),

            "positive_class_weight": training.get(
                "positive_class_weight"
            ),

            "training_records": training.get(
                "training_records"
            ),

            "validation_records": training.get(
                "validation_records"
            ),

            "training_overdue_rate": training.get(
                "training_overdue_rate"
            ),

            "validation_overdue_rate": training.get(
                "validation_overdue_rate"
            ),

            "default_threshold_metrics": training.get(
                "metrics"
            ),

            "classification_threshold": evaluation[
                "classification_threshold"
            ],

            "validation_metrics": evaluation[
                "validation_metrics"
            ],

            "test_metrics": (
                final_test["test_metrics"]
                if selected else None
            ),

            "artifact_uri": training["artifact_uri"],

            "artifact_metadata": training.get(
                "artifact_metadata"
            ),

            "training_status": "success",

            "selection_status": (
                "selected_candidate"
                if selected else "not_selected"
            ),

            "metadata_source": training["metadata_source"],

            "metadata_filename": training["metadata_filename"],

            "evaluation_file": record["evaluation_file"],

            "started_at": training.get("started_at"),

            "completed_at": training.get("completed_at"),

        })

    assert len(records) == EXPECTED_RUNS

    selected_records = [
        row for row in records
        if row["selection_status"] == "selected_candidate"
    ]

    assert len(selected_records) == 1

    assert sum(
        row["test_metrics"] is not None
        for row in records
    ) == 1

    OUTPUT_PATH.write_text(
        json.dumps(
            records,
            indent=2,
            allow_nan=False,
        )
    )

    df = pd.DataFrame(records)

    print("\nMETADATA COVERAGE")

    print(
        df.groupby("metadata_source")
        .size()
        .to_string()
    )

    print("\nEXPERIMENT COVERAGE")

    print(
        df.groupby("experiment_group")
        .size()
        .to_string()
    )

    print("\nDATASET CONFIGURATIONS")

    print(
        df.groupby(
            ["feature_set", "training_scope"]
        ).size().to_string()
    )

    print("\nSELECTION STATUS")

    print(
        df.groupby("selection_status")
        .size()
        .to_string()
    )

    print("\nSELECTED CANDIDATE")

    print(
        json.dumps(
            selected_records[0],
            indent=2,
        )
    )

    print("\nPASS: 22 historical training runs consolidated")

    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
