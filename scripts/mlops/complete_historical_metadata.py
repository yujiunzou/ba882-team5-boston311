"""
Complete recoverable historical training metadata.

Preserve original records and document field-level provenance.
No model retraining or BigQuery modification is performed.
"""

import json
from pathlib import Path
from collections import Counter


RESULTS_DIR = Path.home() / "boston311-ml-results"

HISTORICAL_TRAINING_STATS = {
    "combined": {
        "records": 503652,
        "positive_records": 80092,
    },
    "new_only": {
        "records": 11071,
        "positive_records": 3180,
    },
}

EXPECTED_RUNS = 22

SELECTED_RUN_ID = (
    "09459683-d3f3-47a2-810b-47e1fef0c820"
)


def main():

    records = json.loads(
        (
            RESULTS_DIR
            / "consolidated_training_runs.json"
        ).read_text()
    )

    recovered = json.loads(
        (
            RESULTS_DIR
            / "recovered_v2_hyperparameters.json"
        ).read_text()
    )

    recovered_by_id = {
        r["run_id"]: r
        for r in recovered
    }

    assert len(records) == EXPECTED_RUNS

    assert len({
        r["run_id"] for r in records
    }) == EXPECTED_RUNS

    assert len(recovered_by_id) == 3

    changes = Counter()

    for record in records:

        run_id = record["run_id"]

        provenance = {}

        # 1. Recover missing V2 hyperparameters

        if record["hyperparameters"] is None:

            recovered_record = recovered_by_id[run_id]

            assert (
                recovered_record["experiment_id"]
                == record["experiment_id"]
            )

            record["hyperparameters"] = (
                recovered_record["hyperparameters"]
            )

            record["artifact_metadata"] = (
                recovered_record["artifact_metadata"]
            )

            provenance["hyperparameters"] = (
                "recovered_from_gcs_artifact"
            )

            provenance["artifact_metadata"] = (
                "recovered_from_gcs_artifact"
            )

            changes["hyperparameters"] += 1

        # 2. Recover historical class weighting

        if record["positive_class_weight"] is None:

            assert record["experiment_group"] in {
                "baseline",
                "feature_engineering",
                "hyperparameter_tuning",
            }, record["experiment_group"]

            assert record["hyperparameters"].get(
                "class_weight"
            ) is None

            record["positive_class_weight"] = 1.0

            provenance["positive_class_weight"] = (
                "verified_historical_unweighted_training_code"
            )

            changes["positive_class_weight"] += 1

        # 3. Recover baseline dataset metadata

        if record["experiment_group"] == "baseline":

            stats = HISTORICAL_TRAINING_STATS[
                record["training_scope"]
            ]

            if record["training_records"] is None:

                record["training_records"] = (
                    stats["records"]
                )

                provenance["training_records"] = (
                    "reconstructed_from_historical_experiment_statistics"
                )

                changes["training_records"] += 1

            if record["training_overdue_rate"] is None:

                record["training_overdue_rate"] = (
                    stats["positive_records"]
                    / stats["records"]
                )

                provenance["training_overdue_rate"] = (
                    "reconstructed_from_historical_experiment_statistics"
                )

                changes["training_overdue_rate"] += 1

            if record["feature_table"] is None:

                record["feature_table"] = (
                    "service_request_features"
                )

                provenance["feature_table"] = (
                    "reconstructed_from_original_training_configuration"
                )

                changes["feature_table"] += 1

        # 4. Verify validation dataset statistics

        metrics = record["validation_metrics"]

        tn = int(metrics["true_negative"])
        fp = int(metrics["false_positive"])
        fn = int(metrics["false_negative"])
        tp = int(metrics["true_positive"])

        total = tn + fp + fn + tp
        positives = fn + tp

        assert total == 25549
        assert positives == 3887

        assert record["validation_records"] == total

        validation_rate = positives / total

        if record["validation_overdue_rate"] is None:

            record["validation_overdue_rate"] = (
                validation_rate
            )

            provenance["validation_overdue_rate"] = (
                "derived_from_validation_confusion_matrix"
            )

            changes["validation_overdue_rate"] += 1

        else:

            assert abs(
                record["validation_overdue_rate"]
                - validation_rate
            ) < 1e-9

        # 5. Preserve unverifiable timestamps

        assert record["started_at"] is None
        assert record["completed_at"] is None

        provenance["started_at"] = (
            "unavailable_in_historical_records"
        )

        provenance["completed_at"] = (
            "unavailable_in_historical_records"
        )

        record["metadata_provenance"] = provenance

    # 6. Verify expected recovery counts

    expected_changes = {
        "hyperparameters": 3,
        "positive_class_weight": 19,
        "training_records": 6,
        "training_overdue_rate": 6,
        "feature_table": 6,
        "validation_overdue_rate": 6,
    }

    assert dict(changes) == expected_changes, changes

    required_fields = [
        "run_id",
        "experiment_id",
        "model_type",
        "training_scope",
        "feature_set",
        "feature_columns",
        "feature_table",
        "hyperparameters",
        "positive_class_weight",
        "training_records",
        "training_overdue_rate",
        "validation_records",
        "validation_overdue_rate",
        "classification_threshold",
        "validation_metrics",
        "artifact_uri",
        "training_status",
        "selection_status",
    ]

    for record in records:

        for field in required_fields:

            assert record.get(field) is not None, (
                record["experiment_id"],
                field,
            )

        assert record["training_status"] == "success"

        assert 0 <= record["classification_threshold"] <= 1

        assert 1 <= record["positive_class_weight"] <= 10

    # 7. Verify selected candidate

    candidates = [
        r for r in records
        if r["selection_status"] == "selected_candidate"
    ]

    assert len(candidates) == 1

    selected = candidates[0]

    assert selected["run_id"] == SELECTED_RUN_ID

    assert selected["experiment_id"] == "v1_w2"

    assert selected["positive_class_weight"] == 3.0

    assert selected["classification_threshold"] == 0.45

    assert selected["test_metrics"] is not None

    assert sum(
        r["test_metrics"] is not None
        for r in records
    ) == 1

    # 8. Save completed metadata

    output_path = (
        RESULTS_DIR
        / "completed_training_runs.json"
    )

    output_path.write_text(
        json.dumps(
            records,
            indent=2,
            allow_nan=False,
        )
    )

    print("\nMETADATA RECOVERY SUMMARY")

    for field, count in changes.items():

        print(f"{field}: {count}")

    print("\nTotal records:", len(records))

    print(
        "Unique runs:",
        len({r["run_id"] for r in records})
    )

    print(
        "Selected candidate:",
        selected["experiment_id"]
    )

    print(
        "Classification threshold:",
        selected["classification_threshold"]
    )

    print(
        "Positive class weight:",
        selected["positive_class_weight"]
    )

    print("\nPASS: Required metadata fields complete")

    print("PASS: Historical timestamps preserved as NULL")

    print("PASS: Selected candidate verified")

    print("Saved:", output_path)


if __name__ == "__main__":
    main()
