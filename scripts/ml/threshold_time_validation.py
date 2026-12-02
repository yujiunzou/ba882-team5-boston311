from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "scripts" / "ml" / "results"

MONTHS = [
    "july", "august", "september",
    "october", "november"
]

SELECTION_MONTHS = [
    "july", "august", "september"
]

TEST_MONTHS = ["october", "november"]

EXPECTED_CASES = {
    "july": 5739,
    "august": 5892,
    "september": 7829,
    "october": 9625,
    "november": 8300,
}

def read_csv(path):
    return pd.read_csv(
        path,
        dtype={"service_request_key": "string"}
    )

models = {
    "GB Monthly": read_csv(
        FOLDER / "monthly_gb_predictions.csv"
    )
}

for variant, name in [
    ("v1", "CatBoost V1 Monthly"),
    ("weighted", "CatBoost Weighted Monthly")
]:
    frames = []

    for month in MONTHS:
        file = FOLDER / (
            f"monthly_catboost_{variant}_"
            f"{month}_predictions.csv"
        )
        frames.append(read_csv(file))

    models[name] = pd.concat(
        frames, ignore_index=True
    )

# Verify identical cases and labels.
baseline = models["GB Monthly"][
    ["service_request_key", "month", "actual"]
].set_index("service_request_key").sort_index()

assert len(baseline) == 37385
assert baseline.index.is_unique

for name, df in models.items():
    assert len(df) == 37385
    assert df["service_request_key"].is_unique

    counts = df["month"].value_counts()
    for month, n in EXPECTED_CASES.items():
        assert counts.get(month, 0) == n

    check = df[
        ["service_request_key", "month", "actual"]
    ].set_index("service_request_key").sort_index()

    pd.testing.assert_frame_equal(
        baseline,
        check,
        check_dtype=False
    )

print("ALL MODEL DATASETS MATCH!")

def metrics(df, threshold):
    y = df["actual"].astype(int).to_numpy()
    scores = df["probability"].astype(float).to_numpy()
    pred = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "F1": f1_score(y, pred, zero_division=0),
        "Precision": precision_score(
            y, pred, zero_division=0
        ),
        "Recall": recall_score(
            y, pred, zero_division=0
        ),
        "FPR": fp / (fp + tn),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
    }

thresholds = np.round(
    np.arange(0.20, 0.801, 0.025), 3
)

results = []

for name, df in models.items():
    selection = df[
        df["month"].isin(SELECTION_MONTHS)
    ].copy()

    test = df[
        df["month"].isin(TEST_MONTHS)
    ].copy()

    assert len(selection) == 19460
    assert len(test) == 17925

    # Select threshold using July-September only.
    scores = []

    for threshold in thresholds:
        result = metrics(selection, threshold)
        scores.append({
            "threshold": float(threshold),
            "selection_f1": result["F1"],
        })

    tuning = pd.DataFrame(scores)

    # Prefer the threshold closest to 0.45
    # if selection F1 scores are tied.
    tuning["distance"] = abs(
        tuning["threshold"] - 0.45
    )

    best = tuning.sort_values(
        ["selection_f1", "distance"],
        ascending=[False, True]
    ).iloc[0]

    best_threshold = float(best["threshold"])

    print(f"\n=== {name} ===")
    print("Selected threshold:", best_threshold)
    print(
        "July-Sep selection F1:",
        round(best["selection_f1"], 4)
    )

    for threshold_type, threshold in [
        ("Original 0.45", 0.45),
        ("Tuned", best_threshold)
    ]:
        overall = metrics(test, threshold)

        print(
            f"\n{threshold_type}: "
            f"Oct-Nov F1 = {overall['F1']:.4f}"
        )
        print(
            f"Precision={overall['Precision']:.4f}, "
            f"Recall={overall['Recall']:.4f}, "
            f"FPR={overall['FPR']:.2%}"
        )

        for month in TEST_MONTHS:
            subset = test[test["month"] == month]
            month_result = metrics(
                subset, threshold
            )

            print(
                f"  {month}: "
                f"F1={month_result['F1']:.4f}"
            )

        results.append({
            "Model": name,
            "Threshold_Type": threshold_type,
            "Threshold": threshold,
            "Selection_F1": metrics(
                selection, threshold
            )["F1"],
            "Test_Cases": len(test),
            **overall
        })

summary = pd.DataFrame(results)

print("\n=== FINAL THRESHOLD COMPARISON ===")
print(
    summary[
        [
            "Model",
            "Threshold_Type",
            "Threshold",
            "F1",
            "Precision",
            "Recall",
            "FPR"
        ]
    ].round(4).to_string(index=False)
)

output = (
    FOLDER / "threshold_time_validation.csv"
)

summary.to_csv(output, index=False)

print("\nSaved:", output)
print("THRESHOLD VALIDATION COMPLETED!")
