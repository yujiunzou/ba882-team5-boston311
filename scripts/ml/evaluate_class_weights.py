"""
Evaluate class weighting experiments using the same
validation dataset and fine-grained threshold grid
as previous model optimization experiments.
"""

import json

import numpy as np
import pandas as pd

from evaluate_feature_sets import (
    OUTPUT_DIR,
    load_validation_dataset,
)

from evaluate_hyperparameters import (
    evaluate_model,
    verify_training_metrics,
)

from train_class_weight_experiments import (
    EXPERIMENTS,
    validate_weighted_result,
)


def load_experiments():

    experiments = []

    for experiment, weight in EXPERIMENTS.items():

        experiment_id = f"v1_{experiment}"

        path = OUTPUT_DIR / (
            f"{experiment_id}_training.json"
        )

        metadata = json.loads(path.read_text())

        validate_weighted_result(
            metadata,
            weight,
        )

        metadata["experiment"] = experiment
        metadata["experiment_id"] = experiment_id

        experiments.append(metadata)

    assert len(experiments) == 3

    assert len({
        item["run_id"] for item in experiments
    }) == 3

    return experiments


def compare_baselines(best_weights):

    baseline = pd.read_csv(
        OUTPUT_DIR / "best_feature_sets_fine.csv"
    )

    baseline = baseline[
        baseline["feature_set"].isin([
            "v1",
            "v2_a",
        ])
    ].copy()

    baseline["experiment_id"] = (
        baseline["feature_set"] + "_baseline"
    )

    baseline["positive_class_weight"] = 1.0

    assert len(baseline) == 2

    baseline_f1 = baseline.loc[
        baseline["feature_set"] == "v1",
        "f1",
    ].iloc[0]

    comparison = pd.concat(
        [baseline, best_weights],
        ignore_index=True,
        sort=False,
    )

    comparison["f1_improvement"] = (
        comparison["f1"] - baseline_f1
    )

    comparison = comparison.sort_values(
        ["f1", "roc_auc"],
        ascending=[False, False],
    ).reset_index(drop=True)

    comparison["rank"] = comparison.index + 1

    return comparison


def main():

    metadata_list = load_experiments()

    print("Loading shared validation dataset")

    dataframe, y = load_validation_dataset()

    all_results = []

    for metadata in metadata_list:

        experiment_id = metadata["experiment_id"]

        print("\nEvaluating:", experiment_id)

        results = pd.DataFrame(
            evaluate_model(
                metadata,
                dataframe,
                y,
            )
        )

        results["positive_class_weight"] = (
            metadata["positive_class_weight"]
        )

        assert len(results) == 99

        assert np.allclose(
            sorted(results["threshold"]),
            np.arange(1, 100) / 100,
        )

        all_results.append(results)

    evaluation = pd.concat(
        all_results,
        ignore_index=True,
    )

    assert len(evaluation) == 297

    verify_training_metrics(
        evaluation,
        metadata_list,
    )

    print(
        "\nPASS: Reproduced all training metrics "
        "at threshold 0.50"
    )

    best_weights = (
        evaluation.sort_values(
            ["f1", "roc_auc", "threshold"],
            ascending=[False, False, True],
        )
        .drop_duplicates("experiment_id")
        .reset_index(drop=True)
    )

    assert len(best_weights) == 3

    comparison = compare_baselines(
        best_weights
    )

    evaluation.to_csv(
        OUTPUT_DIR /
        "class_weight_threshold_evaluation.csv",
        index=False,
    )

    best_weights.to_csv(
        OUTPUT_DIR /
        "best_class_weight_experiments.csv",
        index=False,
    )

    comparison.to_csv(
        OUTPUT_DIR /
        "class_weight_baseline_comparison.csv",
        index=False,
    )

    columns = [
        "experiment_id",
        "positive_class_weight",
        "threshold",
        "roc_auc",
        "average_precision",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "flagged_rate",
    ]

    print("\nDEFAULT THRESHOLD RESULTS")

    print(
        evaluation.loc[
            np.isclose(
                evaluation["threshold"],
                0.50,
            ),
            columns,
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nBEST CLASS WEIGHT RESULTS")

    print(
        best_weights[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nBASELINE COMPARISON")

    print(
        comparison[
            [
                "rank",
                *columns,
                "f1_improvement",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nPASS: 297 threshold evaluations complete")

    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
