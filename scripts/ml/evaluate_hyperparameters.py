"""
Evaluate trained Gradient Boosting hyperparameter experiments.

Uses the original validation dataset and searches thresholds
from 0.01 to 0.99 without retraining any models.

The held-out test dataset is not accessed.
"""

import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from evaluate_feature_sets import (
    FEATURE_SETS,
    OUTPUT_DIR,
    MODEL_TYPE,
    TRAINING_SCOPE,
    load_validation_dataset,
    load_model,
)

from train_hyperparameter_experiments import (
    DEFAULT_PARAMS,
    EXPERIMENTS,
    validate_result,
)


# ==================================================
# 1. Experiment configuration
# ==================================================

CANDIDATE_FEATURE_SETS = ["v1", "v2_a"]

THRESHOLDS = [
    i / 100 for i in range(1, 100)
]


# ==================================================
# 2. Load experiment metadata
# ==================================================

def load_experiments():

    models = []

    for feature_set in CANDIDATE_FEATURE_SETS:

        for experiment, overrides in EXPERIMENTS.items():

            experiment_id = f"{feature_set}_{experiment}"

            path = OUTPUT_DIR / (
                f"{experiment_id}_training.json"
            )

            metadata = json.loads(path.read_text())

            expected_params = {
                **DEFAULT_PARAMS,
                **overrides,
            }

            validate_result(
                metadata,
                feature_set,
                expected_params,
            )

            assert (
                metadata["feature_columns"]
                == FEATURE_SETS[feature_set]
            )

            metadata["experiment"] = experiment
            metadata["experiment_id"] = experiment_id

            models.append(metadata)

    assert len(models) == 10

    assert len({
        model["run_id"] for model in models
    }) == 10

    return models


# ==================================================
# 3. Evaluate individual model
# ==================================================

def evaluate_model(metadata, dataframe, y):

    feature_columns = metadata["feature_columns"]

    X = dataframe[feature_columns].copy()

    pipeline = load_model(
        metadata["artifact_uri"]
    )

    assert (
        list(pipeline.feature_names_in_)
        == feature_columns
    )

    assert list(pipeline.classes_) == [0, 1]

    # Verify actual trained model parameters.

    model = pipeline.named_steps["model"]

    model_params = model.get_params()

    for name, value in metadata["hyperparameters"].items():

        assert model_params[name] == value, (
            f"Hyperparameter mismatch: "
            f"{metadata['experiment_id']} {name}"
        )

    # Generate probabilities only once per model.

    probabilities = pipeline.predict_proba(X)[:, 1]

    roc_auc = roc_auc_score(y, probabilities)

    average_precision = average_precision_score(
        y,
        probabilities,
    )

    results = []

    for threshold in THRESHOLDS:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y,
            predictions,
            labels=[0, 1],
        ).ravel()

        result = {
            "experiment_id": metadata["experiment_id"],
            "experiment": metadata["experiment"],
            "feature_set": metadata["feature_set"],
            "feature_count": len(feature_columns),
            "model_type": MODEL_TYPE,
            "training_scope": TRAINING_SCOPE,
            "run_id": metadata["run_id"],
            "artifact_uri": metadata["artifact_uri"],
            **metadata["hyperparameters"],
            "threshold": threshold,
            "roc_auc": float(roc_auc),
            "average_precision": float(average_precision),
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
            "flagged_requests": int(predictions.sum()),
            "flagged_rate": float(predictions.mean()),
        }

        results.append(result)

    del pipeline

    return results


# ==================================================
# 4. Validate metric reproducibility
# ==================================================

def verify_training_metrics(results_df, models):

    metrics = [
        "roc_auc",
        "average_precision",
        "accuracy",
        "precision",
        "recall",
        "f1",
    ]

    for metadata in models:

        default = results_df[
            (
                results_df["experiment_id"]
                == metadata["experiment_id"]
            )
            & (results_df["threshold"] == 0.50)
        ].iloc[0]

        for metric in metrics:

            assert np.isclose(
                default[metric],
                metadata["metrics"][metric],
                atol=1e-6,
                rtol=0,
            ), (
                f"Metric mismatch: "
                f"{metadata['experiment_id']} {metric}"
            )

    print("\nPASS: All training metrics reproduced.")


# ==================================================
# 5. Compare against optimized baselines
# ==================================================

def compare_baselines(best_results):

    baseline_path = (
        OUTPUT_DIR / "best_feature_sets_fine.csv"
    )

    baselines = pd.read_csv(baseline_path)

    baselines = baselines[
        baselines["feature_set"].isin(
            CANDIDATE_FEATURE_SETS
        )
    ].copy()

    assert len(baselines) == 2

    baselines["experiment"] = "baseline"

    baselines["experiment_id"] = (
        baselines["feature_set"] + "_baseline"
    )

    for name, value in DEFAULT_PARAMS.items():

        baselines[name] = value

    comparison = pd.concat(
        [baselines, best_results],
        ignore_index=True,
    )

    baseline_f1 = baselines.set_index(
        "feature_set"
    )["f1"].to_dict()

    comparison["baseline_f1"] = (
        comparison["feature_set"].map(baseline_f1)
    )

    comparison["f1_improvement"] = (
        comparison["f1"]
        - comparison["baseline_f1"]
    )

    comparison = comparison.sort_values(
        ["f1", "roc_auc"],
        ascending=[False, False],
    )

    assert len(comparison) == 12

    return comparison


# ==================================================
# 6. Main evaluation
# ==================================================

def main():

    models = load_experiments()

    print("Loading shared validation dataset...")

    dataframe, y = load_validation_dataset()

    all_results = []

    for metadata in models:

        print("\n" + "=" * 60)

        print(
            "Evaluating:",
            metadata["experiment_id"],
        )

        print("Run ID:", metadata["run_id"])

        print(
            "Hyperparameters:",
            metadata["hyperparameters"],
        )

        results = evaluate_model(
            metadata,
            dataframe,
            y,
        )

        assert len(results) == 99

        all_results.extend(results)

        print(
            f"Completed {len(results)} thresholds."
        )

    results_df = pd.DataFrame(all_results)

    assert len(results_df) == 990

    verify_training_metrics(results_df, models)

    best_indices = results_df.groupby(
        "experiment_id"
    )["f1"].idxmax()

    best_results = results_df.loc[
        best_indices
    ].sort_values(
        "f1",
        ascending=False,
    )

    comparison = compare_baselines(best_results)

    display_columns = [
        "experiment_id",
        "threshold",
        "roc_auc",
        "average_precision",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "flagged_rate",
    ]

    print("\n===== DEFAULT THRESHOLD RESULTS =====")

    print(
        results_df[
            results_df["threshold"] == 0.50
        ][display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n===== BEST THRESHOLD PER EXPERIMENT =====")

    print(
        best_results[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n===== FINAL BASELINE COMPARISON =====")

    print(
        comparison[
            display_columns + ["f1_improvement"]
        ]
        .round(4)
        .to_string(index=False)
    )

    results_df.to_csv(
        OUTPUT_DIR
        / "hyperparameter_threshold_evaluation.csv",
        index=False,
    )

    best_results.to_csv(
        OUTPUT_DIR
        / "best_hyperparameter_experiments.csv",
        index=False,
    )

    comparison.to_csv(
        OUTPUT_DIR
        / "hyperparameter_baseline_comparison.csv",
        index=False,
    )

    print("\n===== EVALUATION COMPLETE =====")

    print("Total models:", len(models))

    print(
        "Total threshold combinations:",
        len(results_df),
    )

    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
