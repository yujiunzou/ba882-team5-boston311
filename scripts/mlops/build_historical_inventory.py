"""
Build and validate an inventory of historical ML experiments.

This script does not modify BigQuery or GCS.
"""

import json
import re
import subprocess
from pathlib import Path

import pandas as pd


RESULTS_DIR = Path.home() / "boston311-ml-results"

MODEL_ROOT = "gs://ba882-team5-janice-test-raw/models/"

EXPECTED_RUNS = 22


# ==================================================
# 1. Discover model artifacts in GCS
# ==================================================

def load_artifacts():

    output = subprocess.check_output(
        [
            "gcloud",
            "storage",
            "ls",
            "--recursive",
            MODEL_ROOT,
        ],
        text=True,
    )

    artifacts = {}

    for uri in output.splitlines():

        uri = uri.strip()

        match = re.search(
            r"/run_id=([^/]+)/model\.joblib$",
            uri,
        )

        if match:

            run_id = match.group(1)

            if run_id in artifacts:
                raise ValueError(
                    f"Duplicate artifact for {run_id}"
                )

            artifacts[run_id] = uri

    return artifacts


# ==================================================
# 2. Load original training metadata
# ==================================================

def load_training_metadata():

    metadata = {}

    for path in sorted(
        RESULTS_DIR.glob("*_training.json")
    ):

        data = json.loads(path.read_text())

        assert data["status"] == "success"

        run_id = data["run_id"]

        if run_id in metadata:
            raise ValueError(
                f"Duplicate training run: {run_id}"
            )

        metadata[run_id] = {
            **data,
            "metadata_file": path.name,
        }

    return metadata


# ==================================================
# 3. Load optimized evaluation results
# ==================================================

def load_evaluation_results():

    files = [
        (
            "best_thresholds.csv",
            "baseline",
        ),
        (
            "best_feature_sets_fine.csv",
            "feature_engineering",
        ),
        (
            "best_hyperparameter_experiments.csv",
            "hyperparameter_tuning",
        ),
        (
            "best_class_weight_experiments.csv",
            "class_weighting",
        ),
    ]

    evaluations = {}

    for filename, experiment_group in files:

        df = pd.read_csv(
            RESULTS_DIR / filename
        )

        assert df["run_id"].is_unique

        for row in df.to_dict("records"):

            run_id = row["run_id"]

            previous = evaluations.get(run_id)

            if previous is not None:

                assert previous["model_type"] == row["model_type"]

                assert previous["training_scope"] == row["training_scope"]

                # Preserve the original experiment group.
                group = previous["experiment_group"]

            else:

                group = experiment_group

            evaluations[run_id] = {
                **row,
                "experiment_group": group,
                "evaluation_file": filename,
            }

    return evaluations


# ==================================================
# 4. Build and validate historical inventory
# ==================================================

def main():

    artifacts = load_artifacts()

    training = load_training_metadata()

    evaluations = load_evaluation_results()

    print("GCS model artifacts:", len(artifacts))
    print("Training JSON records:", len(training))
    print("Unique evaluated runs:", len(evaluations))

    assert len(evaluations) == EXPECTED_RUNS

    assert set(training).issubset(evaluations)

    missing_artifacts = (
        set(evaluations) - set(artifacts)
    )

    if missing_artifacts:
        raise ValueError(
            f"Missing artifacts: {missing_artifacts}"
        )

    records = []

    for run_id, evaluation in evaluations.items():

        metadata = training.get(run_id, {})

        artifact_uri = artifacts[run_id]

        if metadata:

            assert metadata["artifact_uri"] == artifact_uri

            assert metadata["model_type"] == evaluation["model_type"]

            assert metadata["training_scope"] == evaluation["training_scope"]

        records.append({
            "run_id": run_id,
            "experiment_group": evaluation["experiment_group"],
            "model_type": evaluation["model_type"],
            "training_scope": evaluation["training_scope"],
            "feature_set": metadata.get(
                "feature_set", "v1"
            ),
            "metadata_source": (
                "training_json"
                if metadata
                else "reconstructed_from_evaluation"
            ),
            "metadata_file": metadata.get(
                "metadata_file"
            ),
            "evaluation_file": evaluation["evaluation_file"],
            "artifact_uri": artifact_uri,
            "artifact_exists": True,
            "optimized_threshold": evaluation["threshold"],
            "validation_roc_auc": evaluation["roc_auc"],
            "validation_f1": evaluation["f1"],
        })

    inventory = pd.DataFrame(records)

    assert len(inventory) == EXPECTED_RUNS
    assert inventory["run_id"].is_unique

    inventory = inventory.sort_values(
        ["experiment_group", "validation_f1"],
        ascending=[True, False],
    )

    output_path = (
        RESULTS_DIR / "historical_run_inventory.csv"
    )

    inventory.to_csv(
        output_path,
        index=False,
    )

    print("\nEXPERIMENT COVERAGE")

    print(
        inventory.groupby(
            "experiment_group"
        ).size().to_string()
    )

    print("\nMETADATA COVERAGE")

    print(
        inventory.groupby(
            "metadata_source"
        ).size().to_string()
    )

    print("\nHISTORICAL RUN INVENTORY")

    print(
        inventory[
            [
                "experiment_group",
                "model_type",
                "training_scope",
                "feature_set",
                "optimized_threshold",
                "validation_f1",
                "artifact_exists",
            ]
        ].to_string(index=False)
    )

    print("\nPASS: Historical run inventory verified")
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
