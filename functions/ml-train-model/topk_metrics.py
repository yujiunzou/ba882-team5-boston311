"""Operational risk-ranking metrics for Boston 311."""

from math import ceil

import numpy as np
import pandas as pd


TOP_PERCENTAGES = (5, 10, 20)


def evaluate_topk(
    y_true,
    probabilities,
    service_request_keys,
):
    """Evaluate ranked cases at fixed operational capacities."""

    labels = np.asarray(y_true)
    scores = np.asarray(probabilities, dtype=float)
    keys = pd.Series(
        list(service_request_keys),
        dtype="string",
    )

    if labels.ndim != 1 or scores.ndim != 1:
        raise ValueError("Labels and scores must be one-dimensional")

    if not (
        len(labels) == len(scores) == len(keys)
    ):
        raise ValueError("Top-K input lengths do not match")

    if len(labels) == 0:
        raise ValueError("Top-K dataset is empty")

    if keys.isna().any():
        raise ValueError("Missing service request keys")

    if keys.str.strip().eq("").any():
        raise ValueError("Empty service request keys")

    if keys.duplicated().any():
        raise ValueError("Duplicate service request keys")

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Invalid binary labels")

    if not np.isfinite(scores).all():
        raise ValueError("Non-finite probabilities")

    if not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Probabilities must be between 0 and 1")

    ranked = pd.DataFrame({
        "service_request_key": keys,
        "actual": labels.astype(int),
        "probability": scores,
    }).sort_values(
        ["probability", "service_request_key"],
        ascending=[False, True],
        kind="mergesort",
    )

    total_cases = len(ranked)
    total_overdue = int(ranked["actual"].sum())

    if total_overdue == 0:
        raise ValueError("Top-K evaluation requires positive cases")

    base_rate = total_overdue / total_cases

    metrics = {
        "topk_policy_version": "v1",
        "topk_total_cases": int(total_cases),
        "topk_total_overdue": total_overdue,
        "topk_base_rate": float(base_rate),
    }

    for pct in TOP_PERCENTAGES:

        k = ceil(total_cases * pct / 100)

        selected = ranked.head(k)

        found_overdue = int(
            selected["actual"].sum()
        )

        precision = found_overdue / k
        recall = found_overdue / total_overdue
        lift = precision / base_rate

        metrics.update({
            f"top_{pct}_selected_cases": int(k),
            f"top_{pct}_true_positives": found_overdue,
            f"precision_at_{pct}pct": float(precision),
            f"recall_at_{pct}pct": float(recall),
            f"lift_at_{pct}pct": float(lift),
        })

    return metrics
