"""
Post-test descriptive diagnostics.

The frozen model and classification threshold remain unchanged.
No model tuning or selection is performed.
"""

import hashlib
import json

import numpy as np
import pandas as pd

from google.cloud import bigquery
from google.cloud import bigquery_storage

from evaluate_feature_sets import (
    OUTPUT_DIR,
    load_model,
    load_validation_dataset,
)

from evaluate_final_model import (
    load_configuration,
    load_test_dataset,
)

from evaluate_thresholds import (
    PROJECT_ID,
    DATASET,
    LOCATION,
)

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# ==================================================
# 1. Load training service type coverage
# ==================================================

def load_training_coverage():

    query = f"""
        SELECT
            service_type,
            COUNTIF(
                source_system = 'legacy'
            ) AS legacy_train,
            COUNTIF(
                source_system = 'new'
            ) AS new_train

        FROM
            `{PROJECT_ID}.{DATASET}.service_request_features`

        WHERE
            is_training_eligible = TRUE
            AND is_closed = TRUE
            AND opened_date < DATE '2026-06-01'
            AND closed_at < DATETIME '2026-07-01 00:00:00'
            AND opened_date <= DATE_SUB(
                DATE '2026-07-01',
                INTERVAL CASE
                    WHEN source_system = 'legacy'
                    THEN 60
                    ELSE 30
                END DAY
            )

        GROUP BY service_type
    """

    client = bigquery.Client(
        project=PROJECT_ID,
        location=LOCATION,
    )

    job = client.query(query)

    with bigquery_storage.BigQueryReadClient() as storage_client:

        coverage = job.to_dataframe(
            bqstorage_client=storage_client,
        )

    assert coverage["legacy_train"].sum() == 492581

    assert coverage["new_train"].sum() == 11071

    return coverage


# ==================================================
# 2. Generate frozen predictions
# ==================================================

def generate_predictions(model, X, y, threshold):

    X = X.reset_index(drop=True)

    y = y.reset_index(drop=True)

    df = X.copy()

    df["actual"] = y.astype(int)

    df["score"] = model.predict_proba(X)[:, 1]

    df["predicted"] = (
        df["score"] >= threshold
    ).astype(int)

    assert np.isfinite(df["score"]).all()

    return df


# ==================================================
# 3. Prediction score distribution
# ==================================================

def summarize_scores(df, split):

    scores = df["score"]

    return {
        "dataset_split": split,
        "records": len(df),
        "actual_overdue_rate": df["actual"].mean(),
        "flagged_rate": df["predicted"].mean(),
        "mean_score": scores.mean(),
        "std_score": scores.std(),
        "p10": scores.quantile(0.10),
        "p25": scores.quantile(0.25),
        "median": scores.median(),
        "p75": scores.quantile(0.75),
        "p90": scores.quantile(0.90),
        "mean_positive_score": df.loc[
            df["actual"] == 1, "score"
        ].mean(),
        "mean_negative_score": df.loc[
            df["actual"] == 0, "score"
        ].mean(),
    }


# ==================================================
# 4. Assign training coverage groups
# ==================================================

def assign_coverage(df, coverage):

    df = df.merge(
        coverage,
        on="service_type",
        how="left",
        validate="many_to_one",
    )

    columns = ["legacy_train", "new_train"]

    df[columns] = df[columns].fillna(0)

    df["coverage_group"] = np.select(
        [
            (df["legacy_train"] == 0)
            & (df["new_train"] == 0),
            df["new_train"] == 0,
            df["legacy_train"] == 0,
        ],
        [
            "Completely unseen",
            "Legacy only",
            "New only",
        ],
        default="Both systems",
    )

    return df


# ==================================================
# 5. Group-level classification performance
# ==================================================

def summarize_groups(df, group_column):

    rows = []

    total_fp = int(
        (
            (df["actual"] == 0)
            & (df["predicted"] == 1)
        ).sum()
    )

    for name, group in df.groupby(group_column):

        y = group["actual"]

        pred = group["predicted"]

        tn, fp, fn, tp = confusion_matrix(
            y,
            pred,
            labels=[0, 1],
        ).ravel()

        rows.append({
            group_column: name,
            "records": len(group),
            "actual_overdue": int(y.sum()),
            "actual_overdue_rate": float(y.mean()),
            "mean_score": float(group["score"].mean()),
            "flagged_records": int(pred.sum()),
            "flagged_rate": float(pred.mean()),
            "precision": precision_score(
                y, pred, zero_division=0
            ),
            "recall": recall_score(
                y, pred, zero_division=0
            ),
            "f1": f1_score(
                y, pred, zero_division=0
            ),
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
            "false_positive_rate": (
                fp / (fp + tn)
                if fp + tn > 0 else np.nan
            ),
            "false_positive_share": (
                fp / total_fp
                if total_fp > 0 else np.nan
            ),
        })

    return pd.DataFrame(rows).sort_values(
        "false_positive",
        ascending=False,
    )


# ==================================================
# 6. Main diagnostics
# ==================================================

def main():

    config = load_configuration()

    previous_result = json.loads(
        (
            OUTPUT_DIR
            / "final_test_evaluation.json"
        ).read_text()
    )

    config_hash = hashlib.sha256(
        (
            OUTPUT_DIR
            / "final_model_config.json"
        ).read_bytes()
    ).hexdigest()

    assert config_hash == (
        previous_result["frozen_config_sha256"]
    )

    threshold = config["classification_threshold"]

    assert threshold == 0.45

    print("Loading frozen model")

    model = load_model(config["artifact_uri"])

    assert list(model.feature_names_in_) == (
        config["feature_columns"]
    )

    assert list(model.classes_) == [0, 1]

    print("Loading validation dataset")

    validation_df, y_validation = (
        load_validation_dataset()
    )

    X_validation = validation_df[
        config["feature_columns"]
    ]

    print("Loading test dataset")

    X_test, y_test, _, dataset_hash = (
        load_test_dataset(config)
    )

    assert dataset_hash == (
        previous_result["test_dataset_sha256"]
    )

    print("PASS: Test dataset fingerprint verified")

    validation = generate_predictions(
        model,
        X_validation,
        y_validation,
        threshold,
    )

    test = generate_predictions(
        model,
        X_test,
        y_test,
        threshold,
    )

    # Verify predictions against original evaluation.

    tn, fp, fn, tp = confusion_matrix(
        test["actual"],
        test["predicted"],
        labels=[0, 1],
    ).ravel()

    expected = previous_result["test_metrics"]

    assert int(tn) == expected["true_negative"]
    assert int(fp) == expected["false_positive"]
    assert int(fn) == expected["false_negative"]
    assert int(tp) == expected["true_positive"]

    assert np.isclose(
        validation["predicted"].mean(),
        config["validation_metrics"]["flagged_rate"],
    )

    print("PASS: Frozen predictions reproduced")

    score_summary = pd.DataFrame([
        summarize_scores(validation, "validation"),
        summarize_scores(test, "test"),
    ])

    print("Loading training service type coverage")

    coverage = load_training_coverage()

    test = assign_coverage(test, coverage)

    validation = assign_coverage(
        validation, coverage
    )

    coverage_summary = summarize_groups(
        test, "coverage_group"
    )

    validation_coverage_summary = summarize_groups(
        validation, "coverage_group"
    )

    category_summary = summarize_groups(
        test, "service_category"
    )

    type_summary = summarize_groups(
        test, "service_type"
    )

    assert len(test) == 9891

    assert len(validation) == 25549

    assert (
        test["coverage_group"] == "Completely unseen"
    ).sum() == 7476

    # Check actual fitted encoder vocabulary.

    preprocessor = model.named_steps["preprocessor"]

    encoder_verified = False

    for name, transformer, columns in (
        preprocessor.transformers_
    ):

        if "service_type" not in columns:
            continue

        if not hasattr(transformer, "named_steps"):
            continue

        for step in transformer.named_steps.values():

            if hasattr(step, "categories_"):

                index = list(columns).index(
                    "service_type"
                )

                known_types = set(
                    step.categories_[index]
                )

                encoder_unseen = (
                    ~test["service_type"].isin(
                        known_types
                    )
                )

                assert (
                    encoder_unseen
                    == (
                        test["coverage_group"]
                        == "Completely unseen"
                    )
                ).all()

                encoder_verified = True

    assert encoder_verified, (
        "Could not verify service type vocabulary "
        "against fitted encoder"
    )

    print("PASS: Fitted encoder vocabulary verified")

    outputs = {
        "diagnostic_score_distribution.csv":
            score_summary,
        "diagnostic_test_coverage.csv":
            coverage_summary,
        "diagnostic_validation_coverage.csv":
            validation_coverage_summary,
        "diagnostic_test_category.csv":
            category_summary,
        "diagnostic_test_service_type.csv":
            type_summary,
    }

    for filename, dataframe in outputs.items():

        dataframe.to_csv(
            OUTPUT_DIR / filename,
            index=False,
        )

    display_columns = [
        "records",
        "actual_overdue_rate",
        "mean_score",
        "flagged_rate",
        "precision",
        "recall",
        "false_positive",
        "false_positive_rate",
        "false_positive_share",
    ]

    print("\nPREDICTION SCORE DISTRIBUTION")

    print(score_summary.round(4).to_string(index=False))

    print("\nVALIDATION COVERAGE PERFORMANCE")

    print(
        validation_coverage_summary[
            ["coverage_group"] + display_columns
        ].round(4).to_string(index=False)
    )

    print("\nTEST COVERAGE PERFORMANCE")

    print(
        coverage_summary[
            ["coverage_group"] + display_columns
        ].round(4).to_string(index=False)
    )

    print("\nTEST SERVICE CATEGORY PERFORMANCE")

    print(
        category_summary[
            ["service_category"] + display_columns
        ].round(4).to_string(index=False)
    )

    print("\nTOP 15 SERVICE TYPES BY FALSE POSITIVES")

    print(
        type_summary[
            ["service_type"] + display_columns
        ].head(15).round(4).to_string(index=False)
    )

    print("\nPASS: Post-test diagnostics complete")

    for filename in outputs:
        print("Saved:", OUTPUT_DIR / filename)


if __name__ == "__main__":

    main()
