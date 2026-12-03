"""
Run controlled class weighting experiments using the
original V1 Gradient Boosting configuration.
"""

import json
import time

from pathlib import Path
from urllib.request import Request, urlopen

from train_hyperparameter_experiments import (
    BASE_CONFIG,
    DEFAULT_PARAMS,
    validate_result,
)


TRAINING_URL = "http://127.0.0.1:8081"

RESULT_DIR = Path.home() / "boston311-ml-results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)


EXPERIMENTS = {
    "w1": 2.0,
    "w2": 3.0,
    "w3": 5.29,
}


def validate_weighted_result(data, weight):

    validate_result(
        data,
        "v1",
        DEFAULT_PARAMS,
    )

    assert data["positive_class_weight"] == weight


def run_experiment(experiment, weight):

    experiment_id = f"v1_{experiment}"

    output_path = RESULT_DIR / (
        f"{experiment_id}_training.json"
    )

    print("\n" + "=" * 60)
    print("Experiment:", experiment_id)
    print("Positive class weight:", weight)

    if output_path.exists():

        existing = json.loads(
            output_path.read_text()
        )

        validate_weighted_result(
            existing,
            weight,
        )

        print("SKIP: Existing successful experiment")

        return existing

    payload = {
        **BASE_CONFIG,
        "feature_set": "v1",
        "hyperparameters": DEFAULT_PARAMS,
        "positive_class_weight": weight,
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

    validate_weighted_result(result, weight)

    temp_path = output_path.with_suffix(".tmp")

    temp_path.write_text(
        json.dumps(result, indent=2)
    )

    temp_path.replace(output_path)

    print(f"PASS: {experiment_id}")
    print(
        f"Elapsed: "
        f"{time.perf_counter() - start:.2f} seconds"
    )

    print("Run ID:", result["run_id"])
    print("Artifact:", result["artifact_uri"])

    for metric in [
        "roc_auc",
        "average_precision",
        "accuracy",
        "precision",
        "recall",
        "f1",
    ]:

        print(
            f"{metric}: "
            f"{result['metrics'][metric]:.4f}"
        )

    print("Saved:", output_path)

    return result


def main():

    results = []

    start = time.perf_counter()

    for experiment, weight in EXPERIMENTS.items():

        result = run_experiment(
            experiment,
            weight,
        )

        results.append(result)

    assert len(results) == 3

    assert len({
        result["run_id"] for result in results
    }) == 3

    print("\n" + "=" * 60)
    print("ALL CLASS WEIGHTING EXPERIMENTS COMPLETE")
    print("Successful experiments:", len(results))

    print(
        f"Total elapsed: "
        f"{(time.perf_counter() - start) / 60:.2f} minutes"
    )


if __name__ == "__main__":
    main()
