"""
Recover missing V2 hyperparameters from existing GCS model artifacts.

No model retraining or BigQuery modification is performed.
"""

import json
from pathlib import Path

from google.cloud import storage

from recover_baseline_metadata import load_model


PROJECT_ID = "ba882-team5-project"

RESULTS_DIR = Path.home() / "boston311-ml-results"

EXPECTED_EXPERIMENTS = {
    "v2_a",
    "v2_b",
    "v2_c",
}


def main():

    path = (
        RESULTS_DIR
        / "consolidated_training_runs.json"
    )

    records = json.loads(path.read_text())

    missing = [
        record for record in records
        if record["hyperparameters"] is None
    ]

    assert len(missing) == 3

    assert {
        record["experiment_id"]
        for record in missing
    } == EXPECTED_EXPERIMENTS

    client = storage.Client(
        project=PROJECT_ID
    )

    recovered = []

    for record in missing:

        print("\n" + "=" * 60)

        print("Experiment:", record["experiment_id"])
        print("Run ID:", record["run_id"])

        pipeline, artifact_metadata = load_model(
            client,
            record["artifact_uri"],
        )

        model = pipeline.named_steps["model"]

        assert type(model).__name__ == (
            "GradientBoostingClassifier"
        )

        assert list(pipeline.feature_names_in_) == (
            record["feature_columns"]
        )

        assert list(pipeline.classes_) == [0, 1]

        parameters = model.get_params(
            deep=False
        )

        recovered.append({
            "run_id": record["run_id"],
            "experiment_id": record["experiment_id"],
            "hyperparameters": parameters,
            "artifact_metadata": artifact_metadata,
            "metadata_source": "recovered_from_gcs_artifact",
        })

        print(
            json.dumps(
                parameters,
                indent=2,
            )
        )

        print("PASS:", record["experiment_id"])

    assert len(recovered) == 3

    output_path = (
        RESULTS_DIR
        / "recovered_v2_hyperparameters.json"
    )

    output_path.write_text(
        json.dumps(
            recovered,
            indent=2,
            allow_nan=False,
        )
    )

    print(
        "\nPASS: Three missing hyperparameter records recovered"
    )

    print("Saved:", output_path)


if __name__ == "__main__":
    main()
