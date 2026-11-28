"""
Validate dataset fingerprinting against real BigQuery data.

Read-only validation. Does not train models or register metadata.
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT / "functions" / "ml-train-model"),
)

from main import (
    validate_config,
    load_dataset,
    prepare_splits,
)

from metadata import (
    build_dataset_fingerprint,
    build_dataset_id,
    SPLIT_DEFINITION,
    FINGERPRINT_VERSION,
)


def main():

    config = validate_config({
        "project_id": "ba882-team5-project",
        "feature_dataset": "boston311_janice_dev",
        "model_bucket": "ba882-team5-janice-test-raw",
        "model_type": "gradient_boosting",
        "training_scope": "combined",
        "feature_set": "v1",
    })

    print("\n=== Loading BigQuery Dataset ===")

    dataframe = load_dataset(config)

    print("\n=== Dataset Validation ===")

    print("Total records:", len(dataframe))

    print(
        "Unique service requests:",
        dataframe["service_request_key"].nunique(),
    )

    print(
        "Duplicate service requests:",
        dataframe["service_request_key"].duplicated().sum(),
    )

    print(
        "NULL service request keys:",
        dataframe["service_request_key"].isna().sum(),
    )

    (
        X_train,
        X_validation,
        y_train,
        y_validation,
    ) = prepare_splits(
        dataframe,
        config["feature_columns"],
    )

    assert "service_request_key" not in X_train.columns
    assert "service_request_key" not in X_validation.columns

    print("PASS: Case identifiers excluded from model features")

    print("\n=== Split Statistics ===")

    print("Training records:", len(X_train))
    print("Validation records:", len(X_validation))
    print("Training overdue rate:", float(y_train.mean()))
    print("Validation overdue rate:", float(y_validation.mean()))

    print("\n=== Dataset Fingerprinting ===")

    start = time.perf_counter()

    fingerprint = build_dataset_fingerprint(
        dataframe,
        config,
    )

    fingerprint_seconds = time.perf_counter() - start

    dataset_id = build_dataset_id(
        config,
        fingerprint,
    )

    print("Fingerprint:", fingerprint)
    print("Dataset ID:", dataset_id)

    print(
        "Fingerprint generation time:",
        round(fingerprint_seconds, 2),
        "seconds",
    )

    print("\n=== Determinism Test ===")

    shuffled = dataframe.sample(
        frac=1,
        random_state=42,
    )

    shuffled_fingerprint = build_dataset_fingerprint(
        shuffled,
        config,
    )

    assert fingerprint == shuffled_fingerprint

    print("PASS: Real dataset fingerprint is row-order independent")

    del shuffled

    print("\n=== Data Change Detection ===")

    changed = dataframe.copy()

    label_column = changed.columns.get_loc("overdue_label")

    changed.iloc[0, label_column] = (
        1 - int(changed.iloc[0, label_column])
    )

    changed_fingerprint = build_dataset_fingerprint(
        changed,
        config,
    )

    assert fingerprint != changed_fingerprint

    print("PASS: Single label change detected in real dataset")

    del changed

    result = {
        "dataset_id": dataset_id,
        "dataset_fingerprint": fingerprint,
        "fingerprint_version": FINGERPRINT_VERSION,
        "feature_table": (
            f'{config["project_id"]}.'
            f'{config["feature_dataset"]}.'
            f'{config["feature_table"]}'
        ),
        "feature_set": config["feature_set"],
        "feature_columns": config["feature_columns"],
        "training_scope": config["training_scope"],
        "split_definition": SPLIT_DEFINITION,
        "training_records": int(len(X_train)),
        "validation_records": int(len(X_validation)),
        "training_overdue_rate": float(y_train.mean()),
        "validation_overdue_rate": float(y_validation.mean()),
        "fingerprint_seconds": fingerprint_seconds,
        "row_order_independent": True,
        "label_change_detected": True,
    }

    output = (
        Path.home()
        / "boston311-ml-results"
        / "dataset_fingerprint_validation.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(result, indent=2)
    )

    print("\n=== Validation Result ===")
    print(json.dumps(result, indent=2))

    print("\nPASS: Real dataset fingerprint validation completed")
    print("Saved:", output)


if __name__ == "__main__":
    main()
