"""
Evaluate the frozen final model on the held-out test cohort.

No retraining, threshold optimization, or model selection
is performed in this script.
"""

import json
import hashlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from google.cloud import bigquery
from google.cloud import bigquery_storage

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from evaluate_feature_sets import (
    OUTPUT_DIR,
    load_model,
)

from evaluate_thresholds import (
    PROJECT_ID,
    DATASET,
    LOCATION,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)


CONFIG_PATH = (
    OUTPUT_DIR / "final_model_config.json"
)

RESULT_PATH = (
    OUTPUT_DIR / "final_test_evaluation.json"
)

COMPARISON_PATH = (
    OUTPUT_DIR / "final_validation_test_comparison.csv"
)

FEATURE_TABLE = "service_request_features"


# ==================================================
# 1. Load frozen model configuration
# ==================================================

def load_configuration():

    config = json.loads(
        CONFIG_PATH.read_text()
    )

    assert config["selection_status"] == "frozen"

    assert config["experiment_id"] == "v1_w2"

    assert config["model_type"] == "gradient_boosting"

    assert config["training_scope"] == "combined"

    assert config["feature_set"] == "v1"

    assert config["positive_class_weight"] == 3.0

    assert config["classification_threshold"] == 0.45

    assert config["feature_columns"] == list(FEATURE_COLUMNS)

    assert config["run_id"] == (
        "09459683-d3f3-47a2-810b-47e1fef0c820"
    )

    return config


# ==================================================
# 2. Load held-out test dataset
# ==================================================

def load_test_dataset(config):

    test = config["test_definition"]

    feature_sql = ",\n".join(
        config["feature_columns"]
    )

    query = f"""
        SELECT
            service_request_key,
            {feature_sql},
            {TARGET_COLUMN}

        FROM
            `{PROJECT_ID}.{DATASET}.{FEATURE_TABLE}`

        WHERE
            is_training_eligible = TRUE
            AND is_closed = TRUE
            AND source_system = @source_system
            AND opened_date >= @opened_date_start
            AND opened_date <= @opened_date_end
            AND closed_at < @closed_at_before

        ORDER BY service_request_key
    """

    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter(
                "source_system",
                "STRING",
                test["source_system"],
            ),
            bigquery.ScalarQueryParameter(
                "opened_date_start",
                "DATE",
                test["opened_date_start"],
            ),
            bigquery.ScalarQueryParameter(
                "opened_date_end",
                "DATE",
                test["opened_date_end_inclusive"],
            ),
            bigquery.ScalarQueryParameter(
                "closed_at_before",
                "DATETIME",
                test["closed_at_before"],
            ),
        ]
    )

    client = bigquery.Client(
        project=PROJECT_ID,
        location=LOCATION,
    )

    job = client.query(
        query,
        job_config=job_config,
        location=LOCATION,
    )

    print("BigQuery job ID:", job.job_id)

    with bigquery_storage.BigQueryReadClient() as storage_client:

        dataframe = job.to_dataframe(
            bqstorage_client=storage_client,
        )

    assert len(dataframe) == test["expected_records"]

    assert dataframe["service_request_key"].notna().all()

    assert dataframe["service_request_key"].is_unique

    assert dataframe[TARGET_COLUMN].notna().all()

    y = dataframe[TARGET_COLUMN].astype(int)

    assert set(y.unique()) == {0, 1}

    assert int(y.sum()) == (
        test["expected_positive_records"]
    )

    X = dataframe[
        config["feature_columns"]
    ].copy()

    dataset_hash = hashlib.sha256(
        dataframe.to_json(
            orient="records",
            date_format="iso",
            double_precision=15,
        ).encode("utf-8")
    ).hexdigest()

    print("Test records:", len(X))
    print("Positive records:", int(y.sum()))
    print("Negative records:", int((y == 0).sum()))
    print(f"Positive rate: {y.mean():.4%}")

    print("PASS: Held-out dataset verified")

    return X, y, job.job_id, dataset_hash


# ==================================================
# 3. Evaluate frozen model
# ==================================================

def evaluate_test_model(config, X, y):

    model = load_model(
        config["artifact_uri"]
    )

    assert list(model.feature_names_in_) == (
        config["feature_columns"]
    )

    assert list(model.classes_) == [0, 1]

    actual_params = (
        model.named_steps["model"].get_params()
    )

    for key, value in config["hyperparameters"].items():

        assert actual_params[key] == value, key

    assert actual_params["random_state"] == 42

    print("PASS: Model artifact verified")

    threshold = config[
        "classification_threshold"
    ]

    probabilities = model.predict_proba(X)[:, 1]

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1],
    ).ravel()

    metrics = {
        "roc_auc": float(
            roc_auc_score(y, probabilities)
        ),
        "average_precision": float(
            average_precision_score(y, probabilities)
        ),
        "accuracy": float(
            accuracy_score(y, predictions)
        ),
        "precision": float(
            precision_score(
                y,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y,
                predictions,
                zero_division=0,
            )
        ),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "flagged_records": int(predictions.sum()),
        "flagged_rate": float(predictions.mean()),
    }

    assert tn + fp + fn + tp == len(y)

    assert fn + tp == int(y.sum())

    assert fp + tp == int(predictions.sum())

    return metrics


# ==================================================
# 4. Validation vs. test comparison
# ==================================================

def compare_results(config, test_metrics):

    validation_metrics = (
        config["validation_metrics"]
    )

    rows = []

    for metric in [
        "roc_auc",
        "average_precision",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "flagged_rate",
    ]:

        validation = validation_metrics[metric]

        test = test_metrics[metric]

        rows.append({
            "metric": metric,
            "validation": validation,
            "test": test,
            "absolute_change": test - validation,
        })

    return pd.DataFrame(rows)


# ==================================================
# 5. Main evaluation
# ==================================================

def main():

    if RESULT_PATH.exists() or COMPARISON_PATH.exists():

        raise FileExistsError(
            "Final test evaluation output already exists. "
            "Inspect existing results before rerunning."
        )

    config = load_configuration()

    print("FINAL HELD-OUT TEST EVALUATION")

    print("Experiment:", config["experiment_id"])
    print("Run ID:", config["run_id"])
    print("Feature set:", config["feature_set"])
    print("Class weight:", config["positive_class_weight"])

    print(
        "Frozen threshold:",
        config["classification_threshold"],
    )

    print("\nLoading held-out test dataset")

    X, y, job_id, dataset_hash = (
        load_test_dataset(config)
    )

    print("\nEvaluating frozen model")

    metrics = evaluate_test_model(
        config,
        X,
        y,
    )

    comparison = compare_results(
        config,
        metrics,
    )

    result = {
        "evaluation_status": "success",
        "evaluated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "experiment_id": config["experiment_id"],
        "run_id": config["run_id"],
        "artifact_uri": config["artifact_uri"],
        "model_type": config["model_type"],
        "feature_set": config["feature_set"],
        "training_scope": config["training_scope"],
        "feature_columns": config["feature_columns"],
        "hyperparameters": config["hyperparameters"],
        "positive_class_weight": 3.0,
        "classification_threshold": 0.45,
        "test_definition": config["test_definition"],
        "test_records": int(len(y)),
        "test_positive_records": int(y.sum()),
        "test_negative_records": int((y == 0).sum()),
        "test_overdue_rate": float(y.mean()),
        "bigquery_job_id": job_id,
        "test_dataset_sha256": dataset_hash,
        "frozen_config_sha256": hashlib.sha256(
            CONFIG_PATH.read_bytes()
        ).hexdigest(),
        "validation_metrics": config["validation_metrics"],
        "test_metrics": metrics,
        "baseline_metrics": {
            "always_non_overdue_accuracy": float(
                (y == 0).mean()
            ),
            "always_non_overdue_recall": 0.0,
            "always_non_overdue_f1": 0.0,
            "constant_score_roc_auc": 0.5,
            "constant_score_average_precision": float(
                y.mean()
            ),
        },
    }

    with RESULT_PATH.open("x") as f:

        json.dump(result, f, indent=2)

    comparison.to_csv(
        COMPARISON_PATH,
        index=False,
        mode="x",
    )

    print("\nFINAL TEST METRICS")

    print(json.dumps(metrics, indent=2))

    print("\nVALIDATION VS TEST")

    print(
        comparison.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nNAIVE BASELINE COMPARISON")

    print(
        json.dumps(
            result["baseline_metrics"],
            indent=2,
        )
    )

    print("\nPASS: Final held-out test evaluation complete")

    print("Saved:", RESULT_PATH)
    print("Saved:", COMPARISON_PATH)


if __name__ == "__main__":

    main()
