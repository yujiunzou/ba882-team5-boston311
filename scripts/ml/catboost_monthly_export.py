import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from google.cloud import bigquery
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    average_precision_score, roc_auc_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "functions" / "ml-train-model"))
import main as ml

# month: (recent_end, test_start, test_end, close_cutoff,
#         expected_training, expected_testing)
MONTHS = {
    "july": (
        "2026-07-01", "2026-07-01", "2026-07-16",
        "2026-08-01", 503652, 5739
    ),
    "august": (
        "2026-08-01", "2026-08-01", "2026-08-16",
        "2026-09-01", 514803, 5892
    ),
    "september": (
        "2026-09-01", "2026-09-01", "2026-09-16",
        "2026-10-01", 528426, 7829
    ),
    "october": (
        "2026-10-01", "2026-10-01", "2026-10-24",
        "2026-11-01", 542610, 9625
    ),
    "november": (
        "2026-10-28", "2026-11-01", "2026-11-16",
        "2026-12-01", 554998, 8300
    ),
}

if len(sys.argv) != 3:
    raise SystemExit(
        "Usage: python catboost_monthly_export.py "
        "<month> <v1|weighted>"
    )

month = sys.argv[1].lower()
variant = sys.argv[2].lower()

if month not in MONTHS:
    raise SystemExit(f"Invalid month: {month}")

if variant not in ("v1", "weighted"):
    raise SystemExit("Variant must be v1 or weighted")

(
    recent_end, test_start, test_end, close_cutoff,
    expected_train, expected_test
) = MONTHS[month]

FEATURES = ml.FEATURE_SETS["v1"]

config = {
    "project_id": "ba882-team5-project",
    "feature_dataset": "boston311_janice_dev",
    "feature_table": "service_request_features",
    "location": "us-central1",
    "training_scope": "combined",
    "feature_columns": FEATURES,
}

print(f"\n=== {month.upper()} / {variant.upper()} ===")

# Original historical training data
history = ml.load_dataset(config)
original = history[
    history["dataset_split"] == "train"
].copy()

assert len(original) == 503652
original["cohort"] = "historical"

# Recent training + monthly evaluation
client = bigquery.Client(
    project=config["project_id"],
    location=config["location"]
)

columns = ", ".join(FEATURES)

query = f"""
SELECT
    service_request_key,
    opened_date,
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
            AND closed_at < DATETIME '{close_cutoff}'
        )
    )
"""

data = client.query(query).result().to_dataframe(
    create_bqstorage_client=True
)

recent = data[data["cohort"] == "recent"].copy()
test = data[data["cohort"] == "test"].copy()

train = pd.concat(
    [original, recent], ignore_index=True
)

train = train.sort_values(
    "service_request_key"
).reset_index(drop=True)

test = test.sort_values(
    "service_request_key"
).reset_index(drop=True)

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

def prepare_features(df):
    X = df[FEATURES].copy()

    for col in FEATURES:
        X[col] = (
            X[col].fillna("(unknown)").astype(str)
        )

    return X

X_train = prepare_features(train)
X_test = prepare_features(test)

y_train = train["overdue_label"].astype(int)
y_test = test["overdue_label"].astype(int)

model = CatBoostClassifier(
    iterations=300,
    depth=6,
    learning_rate=0.05,
    loss_function="Logloss",
    class_weights=[1.0, 3.0],
    cat_features=FEATURES,
    random_seed=42,
    thread_count=2,
    verbose=False,
    allow_writing_files=False,
)

print("\nTraining CatBoost...", flush=True)

if variant == "weighted":
    sample_weights = np.where(
        train["cohort"].eq("recent"),
        3.0,
        1.0
    )
    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weights
    )
else:
    model.fit(X_train, y_train)

prob = model.predict_proba(X_test)[:, 1]
pred = (prob >= 0.45).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test, pred, labels=[0, 1]
).ravel()

print(f"\n=== {month.upper()} {variant.upper()} RESULTS ===")
print("f1:", round(f1_score(y_test, pred), 4))
print("precision:", round(
    precision_score(y_test, pred), 4
))
print("recall:", round(
    recall_score(y_test, pred), 4
))
print("average_precision:", round(
    average_precision_score(y_test, prob), 4
))
print("roc_auc:", round(
    roc_auc_score(y_test, prob), 4
))
print("false_alarm_rate:", f"{fp/(fp+tn):.2%}")
print(f"TP={tp} FP={fp} FN={fn} TN={tn}")

# Save individual prediction results
output_dir = ROOT / "scripts" / "ml" / "results"
output_dir.mkdir(parents=True, exist_ok=True)

predictions = pd.DataFrame({
    "service_request_key":
        test["service_request_key"].to_numpy(),
    "month": month,
    "actual": y_test.to_numpy(),
    "probability": prob,
    "predicted": pred,
    "model": f"catboost_{variant}",
    "training_mode": "monthly",
})

# Verify the exact same evaluation cases and labels
gb_file = (
    output_dir /
    f"monthly_gb_{month}_predictions.csv"
)

gb = pd.read_csv(gb_file)

left = predictions[
    ["service_request_key", "actual"]
].copy()
right = gb[
    ["service_request_key", "actual"]
].copy()

left["service_request_key"] = (
    left["service_request_key"].astype(str)
)
right["service_request_key"] = (
    right["service_request_key"].astype(str)
)

comparison = left.merge(
    right,
    on="service_request_key",
    suffixes=("_cat", "_gb"),
    validate="one_to_one",
)

assert len(comparison) == expected_test
assert (
    comparison["actual_cat"]
    == comparison["actual_gb"]
).all()

output = (
    output_dir /
    f"monthly_catboost_{variant}_{month}_predictions.csv"
)

predictions.to_csv(output, index=False)

print("\n=== PREDICTION EXPORT ===")
print("Saved:", output)
print("Matches Monthly GB: YES")
