import sys
from pathlib import Path

import pandas as pd
from google.cloud import bigquery
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(
    0, str(ROOT / "functions" / "ml-train-model")
)
import main as ml

FEATURES = ml.FEATURE_SETS["v1"]

# recent_end, test_start, test_end,
# test_close_cutoff, expected_train, expected_test
MONTHS = {
    "july": (
        "2026-07-01", "2026-07-01",
        "2026-07-16", "2026-08-01",
        503652, 5739
    ),
    "august": (
        "2026-08-01", "2026-08-01",
        "2026-08-16", "2026-09-01",
        514803, 5892
    ),
    "september": (
        "2026-09-01", "2026-09-01",
        "2026-09-16", "2026-10-01",
        528426, 7829
    ),
    "october": (
        "2026-10-01", "2026-10-01",
        "2026-10-24", "2026-11-01",
        542610, 9625
    ),
    "november": (
        "2026-10-28", "2026-11-01",
        "2026-11-16", "2026-12-01",
        554998, 8300
    ),
}

month = sys.argv[1].lower() if len(sys.argv) > 1 else "july"

if month not in MONTHS:
    raise SystemExit(
        f"Choose one of: {', '.join(MONTHS)}"
    )

(
    recent_end,
    test_start,
    test_end,
    test_close_cutoff,
    expected_train,
    expected_test,
) = MONTHS[month]

config = {
    "project_id": "ba882-team5-project",
    "feature_dataset": "boston311_janice_dev",
    "feature_table": "service_request_features",
    "location": "us-central1",
    "training_scope": "combined",
    "feature_columns": FEATURES,
}

print("Loading historical training data...", flush=True)

history = ml.load_dataset(config)

original = history[
    history["dataset_split"] == "train"
].copy()

assert len(original) == 503652

client = bigquery.Client(
    project=config["project_id"],
    location=config["location"]
)

columns = ", ".join(FEATURES)

query = f"""
SELECT
    service_request_key,
    {columns},
    overdue_label,
    CASE
        WHEN opened_date < DATE '{recent_end}'
        THEN 'recent'
        ELSE 'test'
    END AS cohort
FROM
    `ba882-team5-project.boston311_janice_dev.service_request_features`
WHERE
    source_system = 'new'
    AND is_training_eligible = TRUE
    AND is_closed = TRUE
    AND (
        (
            opened_date >= DATE '2026-07-01'
            AND opened_date < DATE '{recent_end}'
            AND closed_at < DATETIME '{test_start}'
        )
        OR
        (
            opened_date >= DATE '{test_start}'
            AND opened_date < DATE '{test_end}'
            AND closed_at < DATETIME '{test_close_cutoff}'
        )
    )
"""

data = client.query(query).result().to_dataframe(
    create_bqstorage_client=True
)

recent = data[data["cohort"] == "recent"].copy()
test = data[data["cohort"] == "test"].copy()

train = pd.concat(
    [original, recent],
    ignore_index=True
)

train = train.sort_values(
    "service_request_key"
).reset_index(drop=True)

test = test.sort_values(
    "service_request_key"
).reset_index(drop=True)

print(f"\n=== {month.upper()} DATASET ===")
print("Historical:", len(original))
print("Recent:", len(recent))
print("Training:", len(train))
print("Evaluation:", len(test))

assert len(train) == expected_train
assert len(test) == expected_test
assert train["service_request_key"].is_unique
assert test["service_request_key"].is_unique
assert not test["service_request_key"].isin(
    train["service_request_key"]
).any()

X_train = train[FEATURES].copy()
X_test = test[FEATURES].copy()

y_train = train["overdue_label"].astype(int)
y_test = test["overdue_label"].astype(int)

print("\nTraining Janice Gradient Boosting...", flush=True)

pipeline = ml.build_pipeline(
    "gradient_boosting",
    FEATURES,
    {}
)

pipeline = ml.train_model(
    pipeline,
    X_train,
    y_train,
    positive_class_weight=3.0
)

prob = pipeline.predict_proba(X_test)[:, 1]
pred = (prob >= 0.45).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test, pred, labels=[0, 1]
).ravel()

print(f"\n=== JANICE {month.upper()} RESULTS ===")
print("f1:", round(f1_score(y_test, pred), 4))
print("precision:", round(
    precision_score(y_test, pred, zero_division=0), 4
))
print("recall:", round(
    recall_score(y_test, pred, zero_division=0), 4
))
print("average_precision:", round(
    average_precision_score(y_test, prob), 4
))
print("roc_auc:", round(
    roc_auc_score(y_test, prob), 4
))
print("false_alarm_rate:", f"{fp/(fp+tn):.2%}")

print("\n=== CONFUSION MATRIX ===")
print(f"TP={tp} FP={fp} FN={fn} TN={tn}")

print("\nJanice monthly backtest completed!")


# Save individual predictions for pooled evaluation
output_dir = ROOT / "scripts" / "ml" / "results"
output_dir.mkdir(parents=True, exist_ok=True)

output = output_dir / f"monthly_gb_{month}_predictions.csv"

predictions = pd.DataFrame({
    "service_request_key": test["service_request_key"].to_numpy(),
    "month": month,
    "actual": y_test.to_numpy(),
    "probability": prob,
    "predicted": pred,
    "model": "gradient_boosting",
    "training_mode": "monthly",
})

predictions.to_csv(output, index=False)

print("Predictions saved to:", output)
