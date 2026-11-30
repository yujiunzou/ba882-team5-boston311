"""Pure promotion gate shared by orchestration tests and the Airflow DAG."""


def evaluate_promotion_gate(run, thresholds):
    """Return an allow/deny decision with reasons; deny by default."""
    reasons = []
    if run.get("independent_evaluation_status") != "success":
        reasons.append("independent evaluation is not successful")
    evaluator = run.get("independent_evaluator")
    if not evaluator or evaluator == "ml-train-model":
        reasons.append("evaluator is missing or is the training service")
    if run.get("promotion_approved") is not True:
        reasons.append("explicit promotion approval is missing")

    metrics = run.get("test_metrics")
    required = ("f1", "roc_auc", "average_precision")
    if not isinstance(metrics, dict):
        reasons.append("independent test metrics are missing")
    for metric in required:
        threshold = thresholds.get(metric)
        value = metrics.get(metric) if isinstance(metrics, dict) else None
        try:
            metric_value = float(value)
            minimum = float(threshold)
            valid = 0.0 <= metric_value <= 1.0 and 0.0 <= minimum <= 1.0 and metric_value >= minimum
        except (TypeError, ValueError):
            valid = False
        if not valid:
            reasons.append(f"{metric} does not meet a configured threshold")
    return {"allowed": not reasons, "reasons": reasons}
