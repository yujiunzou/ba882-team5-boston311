"""
Run controlled Gradient Boosting hyperparameter experiments
against the local ML training function.

Existing successful experiment results are validated
and skipped to avoid unnecessary retraining.
"""

import json
import time

from pathlib import Path
from urllib.request import Request, urlopen


TRAINING_URL = "http://127.0.0.1:8081"

RESULT_DIR = Path.home() / "boston311-ml-results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)


BASE_CONFIG = {
    "project_id": "ba882-team5-project",
    "feature_dataset": "boston311_janice_dev",
    "model_bucket": "ba882-team5-janice-test-raw",
    "model_type": "gradient_boosting",
    "training_scope": "combined",
    "location": "us-central1",
}


DEFAULT_PARAMS = {
    "n_estimators": 100,
    "learning_rate": 0.1,
    "max_depth": 3,
    "min_samples_leaf": 1,
    "subsample": 1.0,
}


EXPERIMENTS = {
    "h1": {
        "n_estimators": 200,
    },
    "h2": {
        "n_estimators": 200,
        "learning_rate": 0.05,
    },
    "h3": {
        "max_depth": 5,
    },
    "h4": {
        "max_depth": 5,
        "min_samples_leaf": 20,
    },
    "h5": {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 5,
        "min_samples_leaf": 20,
        "subsample": 0.8,
    },
}


FEATURE_SETS = {
    "v1": 9,
    "v2_a": 12,
}


def validate_result(data, feature_set, params):

    assert data["status"] == "success"
    assert data["model_type"] == "gradient_boosting"
    assert data["training_scope"] == "combined"
    assert data["feature_set"] == feature_set
    assert data["feature_count"] == FEATURE_SETS[feature_set]

    assert data["training_records"] == 503652
    assert data["validation_records"] == 25549

    assert data["hyperparameters"] == params
    assert data["artifact_uri"].startswith("gs://")
    assert data["run_id"]
    assert "roc_auc" in data["metrics"]
    assert "f1" in data["metrics"]


def run_experiment(feature_set, experiment, overrides):

    experiment_id = f"{feature_set}_{experiment}"

    output_path = RESULT_DIR / (
        f"{experiment_id}_training.json"
    )

    params = {
        **DEFAULT_PARAMS,
        **overrides,
    }

    print(f"\n{'=' * 60}")
    print(f"Experiment: {experiment_id}")
    print(f"Hyperparameters: {params}")

    if output_path.exists():

        existing = json.loads(output_path.read_text())

        validate_result(
            existing,
            feature_set,
            params,
        )

        print("SKIP: Existing successful experiment")
        return existing

    payload = {
        **BASE_CONFIG,
        "feature_set": feature_set,
        "hyperparameters": params,
    }

    request = Request(
        TRAINING_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
        },
        method="POST",
    )

    start = time.perf_counter()

    with urlopen(request, timeout=1200) as response:

        result = json.loads(response.read())

    validate_result(
        result,
        feature_set,
        params,
    )

    temp_path = output_path.with_suffix(".tmp")

    temp_path.write_text(
        json.dumps(result, indent=2)
    )

    temp_path.replace(output_path)

    elapsed = time.perf_counter() - start

    print(f"PASS: {experiment_id}")
    print(f"Elapsed: {elapsed:.2f} seconds")
    print(f'Run ID: {result["run_id"]}')
    print(f'ROC-AUC: {result["metrics"]["roc_auc"]:.4f}')
    print(f'F1 (0.50): {result["metrics"]["f1"]:.4f}')
    print(f'Saved: {output_path}')

    return result


def main():

    results = []

    start = time.perf_counter()

    for feature_set in FEATURE_SETS:

        for experiment, overrides in EXPERIMENTS.items():

            result = run_experiment(
                feature_set,
                experiment,
                overrides,
            )

            results.append(result)

    assert len(results) == 10

    print("\n" + "=" * 60)
    print("ALL HYPERPARAMETER EXPERIMENTS COMPLETE")
    print(f"Successful experiments: {len(results)}")
    print(
        f"Total elapsed: "
        f"{(time.perf_counter() - start) / 60:.2f} minutes"
    )


if __name__ == "__main__":
    main()
