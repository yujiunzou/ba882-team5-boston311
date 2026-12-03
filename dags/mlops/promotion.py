"""Pure promotion gate shared by orchestration tests and the Airflow DAG."""

import math


def valid_metric(value):
    """Validate numeric evaluation metrics without coercion."""
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and 0.0 <= value <= 1.0
    )


def parse_threshold(value):
    """Accept numeric thresholds and environment variable strings."""
    if type(value) not in (int, float, str):
        return None

    try:
        threshold = float(value)
    except (TypeError, ValueError, OverflowError):
        return None

    if not math.isfinite(threshold):
        return None

    if not 0.0 <= threshold <= 1.0:
        return None

    return threshold


def evaluate_promotion_gate(run, thresholds):
    """Return an allow/deny decision with reasons; deny by default."""
    reasons = []

    if run.get("independent_evaluation_status") != "success":
        reasons.append("independent evaluation is not successful")

    evaluator = run.get("independent_evaluator")

    if (
        not isinstance(evaluator, str)
        or not evaluator.strip()
        or evaluator.strip().lower() == "ml-train-model"
    ):
        reasons.append(
            "evaluator is missing or is the training service"
        )

    if run.get("promotion_approved") is not True:
        reasons.append("explicit promotion approval is missing")

    metrics = run.get("test_metrics")
    required = ("f1", "roc_auc", "average_precision")

    if not isinstance(metrics, dict):
        reasons.append("independent test metrics are missing")

    for metric in required:

        threshold = parse_threshold(
            thresholds.get(metric)
        )

        value = (
            metrics.get(metric)
            if isinstance(metrics, dict)
            else None
        )

        if (
            threshold is None
            or not valid_metric(value)
            or value < threshold
        ):
            reasons.append(
                f"{metric} does not meet a configured threshold"
            )

    return {
        "allowed": not reasons,
        "reasons": reasons,
    }
