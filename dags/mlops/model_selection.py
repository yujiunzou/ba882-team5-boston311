"""
Model selection for Boston 311 overdue prediction.

Rank successful models using validation risk-ranking metrics.

Policy v2 prioritizes average precision, followed by ROC-AUC
and F1. All candidates must use the same validation dataset.
Selection does not imply deployment approval.
"""

import math


SELECTION_METRICS = (
    "average_precision",
    "roc_auc",
    "f1",
)

SELECTION_POLICY_VERSION = "v2"


def validate_training_results(results):

    results = list(results)

    if not results:
        raise ValueError("No training results provided")

    run_ids = set()

    for result in results:

        if result.get("status") != "success":
            raise ValueError("Training run was not successful")

        if result.get("metadata_registered") is not True:
            raise ValueError("Training metadata is missing")

        for field in (
            "run_id",
            "dataset_id",
            "dataset_fingerprint",
            "model_type",
            "artifact_uri",
            "feature_set",
        ):
            if not result.get(field):
                raise ValueError(f"Missing field: {field}")

        run_id = result["run_id"]

        if run_id in run_ids:
            raise ValueError(f"Duplicate run ID: {run_id}")

        run_ids.add(run_id)

        metrics = result.get("metrics")

        if not isinstance(metrics, dict):
            raise ValueError("Missing validation metrics")

        for metric in SELECTION_METRICS:

            value = metrics.get(metric)

            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(
                    f"Invalid metric: {metric}"
                )

    for field in (
        "dataset_id",
        "dataset_fingerprint",
        "feature_set",
        "training_scope",
        "training_records",
        "validation_records",
    ):

        if any(
            result.get(field) is None
            for result in results
        ):
            raise ValueError(f"Missing field: {field}")

        values = {
            result[field]
            for result in results
        }

        if len(values) != 1:
            raise ValueError(
                f"Inconsistent training datasets: {field}"
            )

    return results


def select_best_model(results):

    results = validate_training_results(results)

    ranked = sorted(
        results,
        key=lambda result: (
            *(
                -result["metrics"][metric]
                for metric in SELECTION_METRICS
            ),
            result["run_id"],
        ),
    )

    rankings = []

    for rank, result in enumerate(ranked, start=1):

        rankings.append({
            "rank": rank,
            "run_id": result["run_id"],
            "model_type": result["model_type"],
            "f1": result["metrics"]["f1"],
            "average_precision": result["metrics"][
                "average_precision"
            ],
            "roc_auc": result["metrics"]["roc_auc"],
        })

    winner = ranked[0]

    return {
        "selection_policy_version": SELECTION_POLICY_VERSION,
        "primary_metric": SELECTION_METRICS[0],
        "secondary_metrics": list(
            SELECTION_METRICS[1:]
        ),
        "selected_run_id": winner["run_id"],
        "selected_model_type": winner["model_type"],
        "selected_model": winner,
        "rankings": rankings,
        "candidate_count": len(results),
        "selection_reason": (
            "Highest validation average precision, with "
            "ROC-AUC and F1 as secondary ranking metrics. "
            "Prioritizes overdue-risk ranking for operational "
            "resource allocation. Selection does not imply "
            "production deployment approval."
        ),
    }
