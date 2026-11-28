"""
Prepare historical Boston 311 MLOps registration records.

Inputs:
    Completed historical training metadata
    Frozen model configuration
    Held-out test evaluation
    Post-test diagnostic results

Outputs:
    Dataset registration records
    Training run registration records
    Model registry records

This script does not write to BigQuery.
"""

import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


# ==================================================
# 1. Configuration
# ==================================================

PROJECT_ID = "ba882-team5-project"
FEATURE_DATASET = "boston311_janice_dev"

RESULTS_DIR = Path.home() / "boston311-ml-results"

OUTPUT_DIR = RESULTS_DIR / "registration"

MODEL_NAME = "boston311_overdue_prediction"
MODEL_VERSION = "v1.0.0"

REGISTERED_AT = datetime.now(timezone.utc).isoformat()


# ==================================================
# 2. Helper functions
# ==================================================

def load_json(filename):

    path = RESULTS_DIR / filename

    return json.loads(path.read_text())


def save_json(filename, records):

    path = OUTPUT_DIR / filename

    path.write_text(
        json.dumps(
            records,
            indent=2,
            allow_nan=False,
        )
    )

    print(f"Saved: {path}")
    print(f"Records: {len(records)}")


def get_dataset_id(record):

    return (
        f'{record["feature_set"]}_'
        f'{record["training_scope"]}'
    )


def load_diagnostic(filename):

    path = RESULTS_DIR / filename

    dataframe = pd.read_csv(path)

    return json.loads(
        dataframe.to_json(orient="records")
    )


# ==================================================
# 3. Load historical metadata
# ==================================================

def load_metadata():

    records = load_json(
        "completed_training_runs.json"
    )

    config = load_json(
        "final_model_config.json"
    )

    test = load_json(
        "final_test_evaluation.json"
    )

    assert len(records) == 22

    assert len({
        record["run_id"]
        for record in records
    }) == 22

    selected = [
        record
        for record in records
        if record["selection_status"]
        == "selected_candidate"
    ]

    assert len(selected) == 1

    selected = selected[0]

    assert config["selection_status"] == "frozen"

    assert test["evaluation_status"] == "success"

    assert (
        selected["run_id"]
        == config["run_id"]
        == test["run_id"]
    )

    assert (
        selected["artifact_uri"]
        == config["artifact_uri"]
        == test["artifact_uri"]
    )

    assert (
        selected["classification_threshold"]
        == config["classification_threshold"]
        == test["classification_threshold"]
    )

    config_hash = hashlib.sha256(
        (RESULTS_DIR / "final_model_config.json").read_bytes()
    ).hexdigest()

    assert config_hash == test["frozen_config_sha256"], (
        "Frozen configuration fingerprint mismatch"
    )

    print("PASS: Historical metadata verified")

    return records, config, test, selected


# ==================================================
# 4. Dataset split definition
# ==================================================

def build_split_definition(training_scope):

    return {
        "eligibility": {
            "is_training_eligible": True,
            "is_closed": True,
        },
        "train": {
            "opened_date_before": "2026-06-01",
            "closed_at_before": "2026-07-01 00:00:00",
            "maturity_reference_date": "2026-07-01",
            "legacy_maturity_days": 60,
            "new_maturity_days": 30,
            "training_scope": training_scope,
            "source_systems": (
                ["legacy", "new"]
                if training_scope == "combined"
                else ["new"]
            ),
        },
        "validation": {
            "source_system": "new",
            "opened_date_start": "2026-07-01",
            "opened_date_end_exclusive": "2026-09-01",
            "closed_at_before": "2026-10-01 00:00:00",
        },
    }


# ==================================================
# 5. Prepare dataset records
# ==================================================

def build_dataset_records(records, config, test):

    datasets = {}

    for record in records:

        dataset_id = get_dataset_id(record)

        dataset = {
            "dataset_id": dataset_id,
            "dataset_name": (
                f"boston311_{dataset_id}"
            ),
            "feature_table": (
                f'{PROJECT_ID}.{FEATURE_DATASET}.'
                f'{record["feature_table"]}'
            ),
            "feature_set": record["feature_set"],
            "feature_columns": record["feature_columns"],
            "target_column": "overdue_label",
            "training_scope": record["training_scope"],
            "split_definition": build_split_definition(
                record["training_scope"]
            ),
            "training_records": record["training_records"],
            "validation_records": record["validation_records"],
            "test_records": None,
            "training_overdue_rate": (
                record["training_overdue_rate"]
            ),
            "validation_overdue_rate": (
                record["validation_overdue_rate"]
            ),
            "test_overdue_rate": None,
            "dataset_fingerprint": None,
            "test_dataset_fingerprint": None,
            "created_at": REGISTERED_AT,
            "notes": (
                "Historical logical dataset configuration. "
                "Training and validation snapshot fingerprints "
                "were not captured during the original runs."
            ),
        }

        if dataset_id == "v1_combined":

            dataset["split_definition"]["test"] = (
                config["test_definition"]
            )

            dataset["test_records"] = test["test_records"]

            dataset["test_overdue_rate"] = (
                test["test_overdue_rate"]
            )

            dataset["test_dataset_fingerprint"] = (
                test["test_dataset_sha256"]
            )

        if dataset_id in datasets:

            assert datasets[dataset_id] == dataset, (
                f"Inconsistent dataset metadata: {dataset_id}"
            )

        else:

            datasets[dataset_id] = dataset

    assert len(datasets) == 5

    print("PASS: Five dataset configurations prepared")

    return list(datasets.values())


# ==================================================
# 6. Prepare training run records
# ==================================================

def build_training_run_records(records, test):

    training_runs = []

    for record in records:

        is_selected = (
            record["selection_status"]
            == "selected_candidate"
        )

        diagnostic_summary = {
            "experiment_group": record["experiment_group"],
            "metadata_source": record["metadata_source"],
            "metadata_provenance": record["metadata_provenance"],
            "metadata_filename": record["metadata_filename"],
            "evaluation_file": record["evaluation_file"],
            "default_threshold_metrics": (
                record["default_threshold_metrics"]
            ),
            "artifact_metadata": record["artifact_metadata"],
        }

        if is_selected:

            diagnostic_summary["held_out_test"] = {
                "test_dataset_sha256": (
                    test["test_dataset_sha256"]
                ),
                "frozen_config_sha256": (
                    test["frozen_config_sha256"]
                ),
                "bigquery_job_id": test["bigquery_job_id"],
                "baseline_metrics": test["baseline_metrics"],
                "score_distribution": load_diagnostic(
                    "diagnostic_score_distribution.csv"
                ),
                "validation_coverage": load_diagnostic(
                    "diagnostic_validation_coverage.csv"
                ),
                "test_coverage": load_diagnostic(
                    "diagnostic_test_coverage.csv"
                ),
                "test_category_performance": load_diagnostic(
                    "diagnostic_test_category.csv"
                ),
                "test_service_type_performance": load_diagnostic(
                    "diagnostic_test_service_type.csv"
                ),
            }

        training_runs.append({
            "run_id": record["run_id"],
            "dataset_id": get_dataset_id(record),
            "experiment_id": record["experiment_id"],
            "model_type": record["model_type"],
            "hyperparameters": record["hyperparameters"],
            "positive_class_weight": (
                record["positive_class_weight"]
            ),
            "classification_threshold": (
                record["classification_threshold"]
            ),
            "validation_metrics": record["validation_metrics"],
            "test_metrics": record["test_metrics"],
            "diagnostic_summary": diagnostic_summary,
            "artifact_uri": record["artifact_uri"],
            "training_status": record["training_status"],
            "selection_status": record["selection_status"],
            "started_at": record["started_at"],
            "completed_at": record["completed_at"],
            "registered_at": REGISTERED_AT,
            "error_message": None,
            "notes": (
                "Historical training run. "
                f'Metadata source: {record["metadata_source"]}. '
                "Unknown training timestamps preserved as NULL."
            ),
        })

    assert len(training_runs) == 22

    print("PASS: Twenty-two training run records prepared")

    return training_runs


# ==================================================
# 7. Prepare model registry record
# ==================================================

def build_model_records(selected):

    models = [{
        "model_id": (
            f'{MODEL_NAME}_{selected["run_id"]}'
        ),
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "run_id": selected["run_id"],
        "model_type": selected["model_type"],
        "feature_set": selected["feature_set"],
        "feature_columns": selected["feature_columns"],
        "artifact_uri": selected["artifact_uri"],
        "classification_threshold": (
            selected["classification_threshold"]
        ),
        "model_status": "candidate",
        "deployment_environment": "development",
        "promotion_eligible": False,
        "promotion_reason": (
            "Held-out test performance degraded under "
            "observed distribution shift. "
            "Validation F1: 0.5455; test F1: 0.3916. "
            "Validation precision: 0.4896; "
            "test precision: 0.2677. "
            "Development use only pending further evaluation."
        ),
        "traffic_weight": 0.0,
        "registered_at": REGISTERED_AT,
        "deployed_at": None,
        "archived_at": None,
        "notes": (
            "Selected using validation F1 before held-out testing. "
            "Gradient Boosting with V1 features, "
            "positive class weight 3.0, "
            "and classification threshold 0.45."
        ),
    }]

    print("PASS: One candidate model record prepared")

    return models


# ==================================================
# 8. Validate registration relationships
# ==================================================

def validate_relationships(datasets, runs, models):

    dataset_ids = {
        record["dataset_id"]
        for record in datasets
    }

    run_ids = {
        record["run_id"]
        for record in runs
    }

    model_ids = {
        record["model_id"]
        for record in models
    }

    assert len(dataset_ids) == len(datasets) == 5
    assert len(run_ids) == len(runs) == 22
    assert len(model_ids) == len(models) == 1

    assert all(
        record["dataset_id"] in dataset_ids
        for record in runs
    )

    assert all(
        record["run_id"] in run_ids
        for record in models
    )

    assert sum(
        record["test_metrics"] is not None
        for record in runs
    ) == 1

    assert all(
        record["promotion_eligible"] is False
        and record["traffic_weight"] == 0.0
        for record in models
    )

    print("PASS: Registration relationships verified")


# ==================================================
# 9. Main
# ==================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    records, config, test, selected = load_metadata()

    datasets = build_dataset_records(
        records,
        config,
        test,
    )

    runs = build_training_run_records(
        records,
        test,
    )

    models = build_model_records(selected)

    validate_relationships(
        datasets,
        runs,
        models,
    )

    print("\nREGISTRATION SUMMARY")

    print("Datasets:", len(datasets))
    print("Training runs:", len(runs))
    print("Models:", len(models))

    print()

    save_json(
        "registration_datasets.json",
        datasets,
    )

    save_json(
        "registration_training_runs.json",
        runs,
    )

    save_json(
        "registration_models.json",
        models,
    )

    print("\nPASS: Registration preparation complete")
    print("No BigQuery data was modified.")


if __name__ == "__main__":
    main()
