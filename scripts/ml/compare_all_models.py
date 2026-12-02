from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "scripts" / "ml" / "results"

MONTHS = [
    "july",
    "august",
    "september",
    "october",
    "november",
]

EXPECTED = {
    "july": 5739,
    "august": 5892,
    "september": 7829,
    "october": 9625,
    "november": 8300,
}

def read_predictions(path):
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(
        path,
        dtype={"service_request_key": "string"}
    )

    required = [
        "service_request_key",
        "month",
        "actual",
        "probability",
        "predicted",
    ]

    assert set(required).issubset(df.columns), path

    df = df.copy()

    for col in ["actual", "predicted", "probability"]:
        df[col] = pd.to_numeric(df[col], errors="raise")

    assert not df[required].isna().any().any()
    assert df["service_request_key"].is_unique
    assert df["actual"].isin([0, 1]).all()
    assert df["predicted"].isin([0, 1]).all()
    assert df["probability"].between(0, 1).all()

    return df

def load_monthly_catboost(variant):
    frames = []

    for month in MONTHS:
        filename = (
            f"monthly_catboost_{variant}_"
            f"{month}_predictions.csv"
        )

        df = read_predictions(FOLDER / filename)

        assert len(df) == EXPECTED[month]
        assert (df["month"] == month).all()

        frames.append(df)

    return pd.concat(frames, ignore_index=True)

# Load all five model strategies
models = {
    "GB Fixed": read_predictions(
        FOLDER / "fixed_gb_predictions.csv"
    ),
    "GB Monthly": read_predictions(
        FOLDER / "monthly_gb_predictions.csv"
    ),
    "CatBoost Fixed": read_predictions(
        FOLDER / "fixed_catboost_predictions.csv"
    ),
    "CatBoost V1 Monthly": load_monthly_catboost("v1"),
    "CatBoost Weighted Monthly": load_monthly_catboost(
        "weighted"
    ),
}

# Verify identical cases and ground-truth labels
baseline = models["GB Fixed"][
    ["service_request_key", "month", "actual"]
].copy()

for name, df in models.items():
    assert len(df) == 37385, (
        f"{name}: unexpected case count {len(df)}"
    )

    assert df["service_request_key"].is_unique

    monthly_counts = df["month"].value_counts()

    for month, expected in EXPECTED.items():
        assert monthly_counts.get(month, 0) == expected, (
            f"{name}: incorrect {month} count"
        )

    check = baseline.merge(
        df[["service_request_key", "month", "actual"]],
        on="service_request_key",
        suffixes=("_base", "_model"),
        validate="one_to_one",
    )

    assert len(check) == 37385
    assert (
        check["month_base"] == check["month_model"]
    ).all()
    assert (
        check["actual_base"] == check["actual_model"]
    ).all()

    print(f"{name}: 37385 cases verified")

print("\nALL MODEL DATASETS MATCH!")

def calculate_metrics(df):
    y = df["actual"].astype(int)
    pred = df["predicted"].astype(int)
    prob = df["probability"].astype(float)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "F1": round(f1_score(y, pred), 4),
        "Precision": round(
            precision_score(y, pred, zero_division=0), 4
        ),
        "Recall": round(
            recall_score(y, pred, zero_division=0), 4
        ),
        "AP": round(
            average_precision_score(y, prob), 4
        ),
        "ROC_AUC": round(
            roc_auc_score(y, prob), 4
        ),
        "FPR": round(fp / (fp + tn), 4),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
    }

overall_rows = []
monthly_rows = []

for name, df in models.items():
    metrics = calculate_metrics(df)

    monthly_f1s = []

    for month in MONTHS:
        subset = df[df["month"] == month]

        month_metrics = calculate_metrics(subset)
        monthly_f1s.append(month_metrics["F1"])

        monthly_rows.append({
            "Model": name,
            "Month": month,
            **month_metrics,
        })

    overall_rows.append({
        "Model": name,
        "Cases": len(df),
        **metrics,
        "Avg_Monthly_F1": round(
            sum(monthly_f1s) / len(monthly_f1s), 4
        ),
    })

overall = pd.DataFrame(overall_rows)
monthly = pd.DataFrame(monthly_rows)

print("\n=== FINAL OVERALL MODEL COMPARISON ===")

cols = [
    "Model",
    "F1",
    "Avg_Monthly_F1",
    "AP",
    "Precision",
    "Recall",
    "ROC_AUC",
    "FPR",
]

print(overall[cols].to_string(index=False))

print("\n=== MONTHLY F1 COMPARISON ===")

pivot = monthly.pivot(
    index="Month",
    columns="Model",
    values="F1",
)

print(pivot.reindex(MONTHS).to_string())

print("\n=== CONFUSION MATRICES ===")

print(
    overall[
        ["Model", "TP", "FP", "FN", "TN"]
    ].to_string(index=False)
)

overall_file = FOLDER / "final_model_comparison.csv"
monthly_file = FOLDER / "final_monthly_comparison.csv"

overall.to_csv(overall_file, index=False)
monthly.to_csv(monthly_file, index=False)

print("\nSaved:", overall_file)
print("Saved:", monthly_file)
print("\nFINAL COMPARISON COMPLETED!")
